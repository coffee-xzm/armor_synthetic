#include "dualpose_detector.hpp"
#include "hikrobot_camera.hpp"
#include "video_recorder.hpp"

#include <opencv2/core/persistence.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_stop{false};

void handle_sigint(int) {
    g_stop = true;
}

struct Options {
    fs::path config_path = "deploy/config/deploy.json";
    fs::path video_path;
    bool use_camera = false;
    bool middle_clip = false;
    bool show = true;
    bool save_raw = false;
    bool no_record = false;
    double seconds = 0.0;
    std::uint64_t max_frames = 0;
    fs::path out_path;
    fs::path out_raw_path;

    // Optional overrides
    std::string model_path;
    std::string device;
    std::string infer_mode;
    float conf = -1.0f;
    int my_color = -1;
    double exposure_ms = -1.0;
    double gain = -1.0;
    std::string vid_pid;
};

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " [options]\n"
        << "  --config <path>       JSON config (default: deploy/config/deploy.json)\n"
        << "  --video <path>        Offline video input\n"
        << "  --camera              Use live Hikrobot USB camera\n"
        << "  --exposure <ms>       Override Hikrobot exposure_ms (default from config: 1.8)\n"
        << "  --gain <val>          Override Hikrobot gain (default from config: 45)\n"
        << "  --vid-pid <vid:pid>   Override Hikrobot vid_pid (default from config: 2bdf:0001)\n"
        << "  --model <xml>         Override OpenVINO .xml model path\n"
        << "  --device CPU|GPU      Override OpenVINO device\n"
        << "  --infer sync|async    Override infer mode\n"
        << "  --conf <float>        Override confidence threshold\n"
        << "  --my-color 0|1|2      0=red(skip red), 1=blue(skip blue), 2=all\n"
        << "  --seconds <sec>       Record/process at most N seconds\n"
        << "  --middle              For video mode with --seconds, take middle clip (SZU style)\n"
        << "  --max-frames <N>      Record/process at most N frames\n"
        << "  --out <path.avi|mp4>  Output annotated video path (default: .avi MJPG)\n"
        << "  --out-raw <path>      Also save raw unannotated video\n"
        << "  --no-record           Disable video recording (lowest live latency)\n"
        << "  --no-show             Disable OpenCV preview window\n"
        << "  -h, --help            Show this help\n";
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--config") opt.config_path = need("--config");
        else if (arg == "--video") opt.video_path = need("--video");
        else if (arg == "--camera") opt.use_camera = true;
        else if (arg == "--exposure") opt.exposure_ms = std::stod(need("--exposure"));
        else if (arg == "--gain") opt.gain = std::stod(need("--gain"));
        else if (arg == "--vid-pid") opt.vid_pid = need("--vid-pid");
        else if (arg == "--model") opt.model_path = need("--model");
        else if (arg == "--device") opt.device = need("--device");
        else if (arg == "--infer") opt.infer_mode = need("--infer");
        else if (arg == "--conf") opt.conf = std::stof(need("--conf"));
        else if (arg == "--my-color") opt.my_color = std::stoi(need("--my-color"));
        else if (arg == "--seconds") opt.seconds = std::stod(need("--seconds"));
        else if (arg == "--middle") opt.middle_clip = true;
        else if (arg == "--max-frames") opt.max_frames = std::stoull(need("--max-frames"));
        else if (arg == "--out") opt.out_path = need("--out");
        else if (arg == "--out-raw") { opt.out_raw_path = need("--out-raw"); opt.save_raw = true; }
        else if (arg == "--no-record") opt.no_record = true;
        else if (arg == "--no-show") opt.show = false;
        else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); std::exit(0); }
        else throw std::invalid_argument("Unknown argument: " + arg);
    }
    return opt;
}

template <typename T>
void read_opt(const cv::FileNode& node, const char* key, T& dst) {
    if (!node.empty() && !node[key].empty()) {
        node[key] >> dst;
    }
}

void load_config(const fs::path& config_path,
                 armor_deploy::ModelConfig& mcfg,
                 armor_deploy::CameraConfig& ccfg,
                 fs::path& out_dir,
                 bool& save_raw) {
    cv::FileStorage fs(config_path.string(), cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!fs.isOpened()) {
        throw std::runtime_error("Failed to open config JSON: " + config_path.string());
    }
    const fs::path deploy_root = config_path.parent_path().parent_path();

    const cv::FileNode mnode = fs["model"];
    if (!mnode.empty()) {
        std::string xml;
        read_opt(mnode, "xml", xml);
        if (!xml.empty()) {
            fs::path p(xml);
            mcfg.model_path = p.is_absolute() ? p.string() : (deploy_root / p).string();
        }
        read_opt(mnode, "infer_mode", mcfg.infer_mode);
        read_opt(mnode, "device", mcfg.device);
        read_opt(mnode, "input_size", mcfg.input_size);
        read_opt(mnode, "score_threshold", mcfg.score_threshold);
        read_opt(mnode, "nms_threshold", mcfg.nms_threshold);
        read_opt(mnode, "iomin_threshold", mcfg.iomin_threshold);
        read_opt(mnode, "my_color", mcfg.my_color);
    }

    const cv::FileNode cnode = fs["camera"];
    if (!cnode.empty()) {
        read_opt(cnode, "camera_name", ccfg.camera_name);
        read_opt(cnode, "exposure_ms", ccfg.exposure_ms);
        read_opt(cnode, "gain", ccfg.gain);
        read_opt(cnode, "vid_pid", ccfg.vid_pid);
        read_opt(cnode, "frame_rate", ccfg.frame_rate);
    }

    const cv::FileNode rnode = fs["record"];
    if (!rnode.empty()) {
        std::string od;
        read_opt(rnode, "output_dir", od);
        if (!od.empty()) {
            fs::path p(od);
            out_dir = p.is_absolute() ? p : (deploy_root / p);
        }
        int sr = 0;
        if (!rnode["save_raw"].empty()) {
            rnode["save_raw"] >> sr;
            save_raw = (sr != 0);
        }
    }
}

cv::Scalar color_for_armor(int color_id) {
    switch (color_id) {
        case 0: return cv::Scalar(40, 40, 255);    // red
        case 1: return cv::Scalar(255, 160, 40);   // blue
        case 2: return cv::Scalar(180, 180, 180);  // gray_off
        default: return cv::Scalar(0, 255, 255);
    }
}

void draw_label(cv::Mat& img, const std::string& text, cv::Point origin, double scale = 0.5) {
    int baseline = 0;
    const cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, 1, &baseline);
    origin.x = std::clamp(origin.x, 0, std::max(0, img.cols - sz.width - 8));
    origin.y = std::clamp(origin.y, sz.height + 8, std::max(sz.height + 8, img.rows - baseline - 4));
    const cv::Rect bg(origin.x, origin.y - sz.height - 5, sz.width + 6, sz.height + baseline + 7);
    cv::rectangle(img, bg, cv::Scalar(20, 20, 20), cv::FILLED);
    cv::rectangle(img, bg, cv::Scalar(220, 220, 220), 1);
    cv::putText(img, text, origin + cv::Point(3, -2),
                cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

void draw_armors(cv::Mat& img, const std::vector<armor_deploy::ArmorResult>& results) {
    for (const auto& r : results) {
        if (r.points.size() != 4) continue;
        const cv::Scalar line_color = color_for_armor(r.color_id);
        for (int i = 0; i < 4; ++i) {
            const cv::Point a(cvRound(r.points[i].x), cvRound(r.points[i].y));
            const cv::Point b(cvRound(r.points[(i + 1) % 4].x), cvRound(r.points[(i + 1) % 4].y));
            cv::line(img, a, b, line_color, 2, cv::LINE_AA);
        }
        for (int i = 0; i < 4; ++i) {
            const cv::Point p(cvRound(r.points[i].x), cvRound(r.points[i].y));
            cv::circle(img, p, 3, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA);
            cv::putText(img, std::to_string(i), p + cv::Point(5, -4),
                        cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
        }
        std::ostringstream oss;
        oss << r.color_name << " " << r.class_name << " "
            << std::fixed << std::setprecision(2) << r.score;
        const cv::Point anchor(cvRound(r.points[0].x), cvRound(r.points[0].y) - 10);
        draw_label(img, oss.str(), anchor, 0.48);
    }
}

void draw_hud(cv::Mat& img,
              double fps,
              double infer_ms,
              std::size_t n_dets,
              std::uint64_t frame_idx,
              const std::string& tag) {
    std::ostringstream oss;
    oss << tag << " | f=" << frame_idx
        << " | det=" << n_dets
        << " | " << std::fixed << std::setprecision(1) << infer_ms << "ms"
        << " | " << std::setprecision(1) << fps << "fps";
    const double scale = (img.cols <= 800) ? 0.44 : 0.58;
    draw_label(img, oss.str(), cv::Point(10, 24), scale);
}

cv::VideoWriter open_writer(const fs::path& path, const cv::Size& sz, double fps) {
    if (!path.parent_path().empty()) {
        fs::create_directories(path.parent_path());
    }
    if (!std::isfinite(fps) || fps <= 0.0) fps = 30.0;
    cv::VideoWriter writer(path.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, sz);
    if (!writer.isOpened()) {
        throw std::runtime_error("Failed to open VideoWriter: " + path.string());
    }
    return writer;
}

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = p * (vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = idx - lo;
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

std::string timestamp_tag() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&t, &tm);
    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y%m%d_%H%M%S");
    return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_sigint);

    try {
        Options opt = parse_args(argc, argv);

        armor_deploy::ModelConfig mcfg;
        armor_deploy::CameraConfig ccfg;
        fs::path out_dir = "deploy/outputs";
        bool save_raw = false;
        load_config(opt.config_path, mcfg, ccfg, out_dir, save_raw);

        if (!opt.model_path.empty()) mcfg.model_path = opt.model_path;
        if (!opt.device.empty()) mcfg.device = opt.device;
        if (!opt.infer_mode.empty()) mcfg.infer_mode = opt.infer_mode;
        if (opt.conf >= 0.0f) mcfg.score_threshold = opt.conf;
        if (opt.my_color >= 0) mcfg.my_color = opt.my_color;
        if (opt.exposure_ms > 0.0) ccfg.exposure_ms = opt.exposure_ms;
        if (opt.gain >= 0.0) ccfg.gain = opt.gain;
        if (!opt.vid_pid.empty()) ccfg.vid_pid = opt.vid_pid;
        if (opt.save_raw) save_raw = true;

        if (!opt.use_camera && opt.video_path.empty()) {
            print_usage(argv[0]);
            std::cerr << "\nError: specify either --video <path> or --camera\n";
            return 1;
        }

        if (opt.out_path.empty()) {
            const std::string src_tag = opt.use_camera ? "hikrobot" : opt.video_path.stem().string();
            const std::string model_tag = fs::path(mcfg.model_path).stem().string();
            opt.out_path = out_dir / (src_tag + "_" + model_tag + "_" + timestamp_tag() + ".avi");
        }
        if (save_raw && opt.out_raw_path.empty()) {
            opt.out_raw_path = opt.out_path.parent_path() /
                               (opt.out_path.stem().string() + "_raw.avi");
        }

        armor_deploy::DualPoseDetector detector(mcfg);
        const std::string hud_tag = fs::path(mcfg.model_path).stem().string() + "/" + mcfg.device + "/" + mcfg.infer_mode;

        armor_deploy::VideoRecorder recorder;
        armor_deploy::VideoRecorder raw_recorder;
        std::vector<double> infer_times;
        std::uint64_t submitted = 0;
        std::uint64_t written = 0;
        std::uint64_t total_dets = 0;
        std::uint64_t det_frames = 0;

        const auto t_start = std::chrono::steady_clock::now();
        double smooth_fps = 0.0;
        auto last_out_time = t_start;

        auto emit_frame = [&](armor_deploy::DetectionFrame& out, double fps_hint) {
            const auto now = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(now - last_out_time).count();
            last_out_time = now;
            if (dt > 1e-6) {
                const double inst_fps = 1.0 / dt;
                smooth_fps = (smooth_fps <= 0.0) ? inst_fps : (0.9 * smooth_fps + 0.1 * inst_fps);
            }
            infer_times.push_back(out.infer_ms);
            total_dets += out.results.size();
            if (!out.results.empty()) ++det_frames;

            draw_armors(out.image, out.results);
            draw_hud(out.image, smooth_fps, out.infer_ms, out.results.size(), written + 1, hud_tag);
            if (!opt.no_record) {
                if (!recorder.is_opened()) {
                    recorder.open(opt.out_path, fps_hint);
                }
                recorder.push(out.image, now);
            }
            ++written;

            if (opt.show) {
                cv::imshow("Armor Deploy Test", out.image);
                const int key = cv::waitKey(1);
                if (key == 'q' || key == 'Q' || key == 27) {
                    g_stop = true;
                }
            }
        };

        if (opt.use_camera) {
#ifndef HAVE_HIKROBOT
            throw std::runtime_error(
                "Built without Hikrobot MVS SDK support (HAVE_HIKROBOT not defined).");
#else
            armor_deploy::HikRobotCamera cam(ccfg);
            cv::Mat frame;
            std::chrono::steady_clock::time_point ts;
            while (!g_stop) {
                if (opt.max_frames > 0 && submitted >= opt.max_frames) break;
                if (opt.seconds > 0.0) {
                    const double elapsed = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_start).count();
                    if (elapsed >= opt.seconds) break;
                }
                if (!cam.read(frame, ts, 1000)) {
                    std::cerr << "[main] Waiting for Hikrobot camera frame...\n";
                    continue;
                }
                if (!opt.no_record && save_raw) {
                    if (!raw_recorder.is_opened()) {
                        raw_recorder.open(opt.out_raw_path, 60.0);
                    }
                    raw_recorder.push(frame, ts);
                }
                ++submitted;
                if (auto out = detector.process(frame, mcfg.my_color)) {
                    emit_frame(*out, 60.0);
                }
            }
#endif
        } else {
            cv::VideoCapture cap(opt.video_path.string());
            if (!cap.isOpened()) {
                throw std::runtime_error("Cannot open video: " + opt.video_path.string());
            }
            double fps = cap.get(cv::CAP_PROP_FPS);
            if (!std::isfinite(fps) || fps <= 0.0) fps = 30.0;
            const double frame_count = cap.get(cv::CAP_PROP_FRAME_COUNT);
            std::uint64_t limit = opt.max_frames;
            if (opt.seconds > 0.0) {
                const auto sec_frames = static_cast<std::uint64_t>(std::floor(opt.seconds * fps));
                limit = (limit == 0) ? sec_frames : std::min(limit, sec_frames);
                if (opt.middle_clip && std::isfinite(frame_count) && frame_count > sec_frames) {
                    const double start_f = std::max(0.0, (frame_count - sec_frames) / 2.0);
                    cap.set(cv::CAP_PROP_POS_FRAMES, std::floor(start_f));
                }
            }

            cv::Mat frame;
            while (!g_stop && (limit == 0 || submitted < limit) && cap.read(frame)) {
                if (frame.empty()) break;
                if (!opt.no_record && save_raw) {
                    if (!raw_recorder.is_opened()) {
                        raw_recorder.open(opt.out_raw_path, fps);
                    }
                    raw_recorder.push(frame);
                }
                ++submitted;
                if (auto out = detector.process(frame, mcfg.my_color)) {
                    emit_frame(*out, fps);
                }
            }
            if (auto out = detector.flush(mcfg.my_color)) {
                emit_frame(*out, fps);
            }
        }

        recorder.close();
        raw_recorder.close();

        const double total_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        const double avg_ms = infer_times.empty()
            ? 0.0
            : std::accumulate(infer_times.begin(), infer_times.end(), 0.0) / infer_times.size();
        const double p50_ms = percentile(infer_times, 0.50);
        const double p95_ms = percentile(infer_times, 0.95);
        const double wall_fps = total_s > 1e-6 ? written / total_s : 0.0;

        std::cout << "\n=== Deploy Test Summary ===\n"
                  << "Model:        " << mcfg.model_path << "\n"
                  << "Device/Mode:  " << mcfg.device << " / " << mcfg.infer_mode << "\n"
                  << "Frames:       submitted=" << submitted << ", processed=" << written
                  << ", rec_written=" << recorder.written_frames()
                  << ", rec_dropped=" << recorder.dropped_frames() << "\n"
                  << "Detections:   total=" << total_dets
                  << ", frames_with_det=" << det_frames
                  << " (" << std::fixed << std::setprecision(1)
                  << (written ? (100.0 * det_frames / written) : 0.0) << "%)\n"
                  << "Latency (ms): mean=" << std::setprecision(2) << avg_ms
                  << ", p50=" << p50_ms << ", p95=" << p95_ms << "\n"
                  << "Wall FPS:     " << std::setprecision(1) << wall_fps << "\n";
        if (!opt.no_record) {
            std::cout << "Output video: " << opt.out_path << "\n";
            if (save_raw) {
                std::cout << "Raw video:    " << opt.out_raw_path
                          << " (written=" << raw_recorder.written_frames()
                          << ", dropped=" << raw_recorder.dropped_frames() << ")\n";
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "armor_deploy_test failed: " << e.what() << std::endl;
        return 1;
    }
}
