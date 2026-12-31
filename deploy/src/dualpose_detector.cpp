#include "dualpose_detector.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <openvino/openvino.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace armor_deploy {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::array<const char*, 7> kVehicleNames = {
    "sentry", "no1", "no2", "no3", "no4", "outpost", "base"
};
constexpr std::array<const char*, 3> kColorNames = {
    "red", "blue", "gray"
};

struct LetterboxMeta {
    float scale = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;
    int orig_w = 0;
    int orig_h = 0;
};

struct QueuedFrame {
    cv::Mat image;
    LetterboxMeta meta;
    Clock::time_point submit_time;
};

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Matches Ultralytics LetterBox (fill 114, float dw/dh, rounded new shape).
LetterboxMeta letterbox_bgr(const cv::Mat& src, cv::Mat& dst, int target_size) {
    LetterboxMeta meta;
    meta.orig_w = src.cols;
    meta.orig_h = src.rows;
    const float r = std::min(static_cast<float>(target_size) / src.cols,
                             static_cast<float>(target_size) / src.rows);
    const int nw = std::clamp(static_cast<int>(std::lround(src.cols * r)), 1, target_size);
    const int nh = std::clamp(static_cast<int>(std::lround(src.rows * r)), 1, target_size);
    const float dw = (target_size - nw) / 2.0f;
    const float dh = (target_size - nh) / 2.0f;
    const int left = static_cast<int>(std::lround(dw - 0.1f));
    const int top = static_cast<int>(std::lround(dh - 0.1f));

    if (dst.rows != target_size || dst.cols != target_size || dst.type() != CV_8UC3) {
        dst.create(target_size, target_size, CV_8UC3);
    }
    dst.setTo(cv::Scalar(114, 114, 114));

    cv::Mat resized;
    if (nw == src.cols && nh == src.rows) {
        resized = src;
    } else {
        cv::resize(src, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    }
    resized.copyTo(dst(cv::Rect(left, top, nw, nh)));

    meta.scale = r;
    meta.pad_x = dw;
    meta.pad_y = dh;
    return meta;
}

float box_iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);
    const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    if (inter <= 0.0f) return 0.0f;
    const float ua = a.area() + b.area() - inter;
    return ua > 1e-6f ? inter / ua : 0.0f;
}

float box_iomin(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);
    const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    if (inter <= 0.0f) return 0.0f;
    const float ma = std::min(a.area(), b.area());
    return ma > 1e-6f ? inter / ma : 0.0f;
}

// Decodes legacy DualPoseHead output [1, 26, 8400]:
//   [0..3]   cx, cy, w, h
//   [4..10]  7 vehicle class probabilities (sigmoid)
//   [11..22] 4 keypoints * (x, y, vis_prob) in order [lt, lb, rb, rt]
//   [23..25] 3 color logits (0=red, 1=blue, 2=gray_off)
std::vector<ArmorResult> finish_nms_and_iomin(std::vector<std::pair<ArmorResult, float>>& cands,
                                              const ModelConfig& cfg) {
    if (cands.empty()) return {};

    // Per-class NMS (IoU = cfg.nms_threshold)
    std::vector<std::size_t> order(cands.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return cands[a].second > cands[b].second;
    });

    std::vector<std::size_t> nms_keep;
    nms_keep.reserve(order.size());
    for (std::size_t idx : order) {
        bool suppressed = false;
        for (std::size_t k : nms_keep) {
            if (cands[idx].first.class_id == cands[k].first.class_id &&
                box_iou(cands[idx].first.box, cands[k].first.box) > cfg.nms_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) nms_keep.push_back(idx);
    }

    // Containment suppression (IoMin >= cfg.iomin_threshold), matching recognize_all.py
    std::vector<ArmorResult> results;
    results.reserve(nms_keep.size());
    for (std::size_t idx : nms_keep) {
        bool contained = false;
        for (const auto& kept : results) {
            if (box_iomin(cands[idx].first.box, kept.box) >= cfg.iomin_threshold) {
                contained = true;
                break;
            }
        }
        if (!contained) {
            results.push_back(std::move(cands[idx].first));
        }
    }
    return results;
}

std::vector<ArmorResult> decode_dualpose(const float* data,
                                         std::size_t rows,
                                         std::size_t cols,
                                         const LetterboxMeta& meta,
                                         const ModelConfig& cfg,
                                         int my_color) {
    if (rows < 26 || cols == 0) {
        throw std::runtime_error("Unexpected DualPose output shape rows=" +
                                 std::to_string(rows) + " cols=" + std::to_string(cols));
    }

    std::vector<std::pair<ArmorResult, float>> cands;
    cands.reserve(64);

    for (std::size_t i = 0; i < cols; ++i) {
        int best_cls = 0;
        float best_score = data[4 * cols + i];
        for (int c = 1; c < 7; ++c) {
            const float s = data[(4 + c) * cols + i];
            if (s > best_score) {
                best_score = s;
                best_cls = c;
            }
        }
        if (best_score < cfg.score_threshold) continue;

        int best_col = 0;
        float best_col_logit = data[23 * cols + i];
        for (int c = 1; c < 3; ++c) {
            const float l = data[(23 + c) * cols + i];
            if (l > best_col_logit) {
                best_col_logit = l;
                best_col = c;
            }
        }

        // my_color: 0=red (skip red), 1=blue (skip blue), 2=all
        if (my_color == 0 && best_col == 0) continue;
        if (my_color == 1 && best_col == 1) continue;

        const float cx = data[0 * cols + i];
        const float cy = data[1 * cols + i];
        const float bw = data[2 * cols + i];
        const float bh = data[3 * cols + i];
        const float x1 = (cx - 0.5f * bw - meta.pad_x) / meta.scale;
        const float y1 = (cy - 0.5f * bh - meta.pad_y) / meta.scale;
        const float x2 = (cx + 0.5f * bw - meta.pad_x) / meta.scale;
        const float y2 = (cy + 0.5f * bh - meta.pad_y) / meta.scale;

        ArmorResult r;
        r.box = cv::Rect2f(x1, y1, std::max(0.0f, x2 - x1), std::max(0.0f, y2 - y1));
        r.class_id = best_cls;
        r.color_id = best_col;
        r.score = best_score;
        r.class_name = armor_class_name(best_cls);
        r.color_name = armor_color_name(best_col);
        r.points.resize(4);
        for (int k = 0; k < 4; ++k) {
            const float kx = (data[(11 + k * 3 + 0) * cols + i] - meta.pad_x) / meta.scale;
            const float ky = (data[(11 + k * 3 + 1) * cols + i] - meta.pad_y) / meta.scale;
            r.points[k] = cv::Point2f(kx, ky);
        }
        cands.emplace_back(std::move(r), best_score);
    }

    return finish_nms_and_iomin(cands, cfg);
}

// Decodes quantization-friendly raw12 outputs (3 FPN scales x {box, cls, kpt, col}):
//   box_p{3,4,5}: [1, 64, H, W]  raw DFL logits (4 sides x 16 bins)
//   cls_p{3,4,5}: [1,  7, H, W]  raw logits (or sigmoid probs if cls_is_prob=true)
//   kpt_p{3,4,5}: [1, 12, H, W]  raw (dx, dy, vis_logit) x 4
//   col_p{3,4,5}: [1,  3, H, W]  raw color logits (0=R, 1=B, 2=G)
std::vector<ArmorResult> decode_dualpose_raw12(const std::array<ov::Tensor, 12>& outs,
                                               bool cls_is_prob,
                                               const LetterboxMeta& meta,
                                               const ModelConfig& cfg,
                                               int my_color) {
    constexpr int kRegMax = 16;
    constexpr std::array<float, 3> kStrides = {8.0f, 16.0f, 32.0f};
    const float clamped_thr = std::clamp(cfg.score_threshold, 1e-6f, 1.0f - 1e-6f);
    const float score_gate = cls_is_prob ? cfg.score_threshold
                                         : std::log(clamped_thr / (1.0f - clamped_thr));

    std::vector<std::pair<ArmorResult, float>> cands;
    cands.reserve(64);

    for (std::size_t s = 0; s < 3; ++s) {
        const auto box_shape = outs[4 * s + 0].get_shape();
        const std::size_t gh = box_shape[2];
        const std::size_t gw = box_shape[3];
        const std::size_t hw = gh * gw;
        const float stride = kStrides[s];

        const float* box_p = outs[4 * s + 0].data<const float>();
        const float* cls_p = outs[4 * s + 1].data<const float>();
        const float* kpt_p = outs[4 * s + 2].data<const float>();
        const float* col_p = outs[4 * s + 3].data<const float>();

        for (std::size_t idx = 0; idx < hw; ++idx) {
            int best_cls = 0;
            float best_val = cls_p[idx];
            for (int c = 1; c < 7; ++c) {
                const float v = cls_p[static_cast<std::size_t>(c) * hw + idx];
                if (v > best_val) {
                    best_val = v;
                    best_cls = c;
                }
            }
            if (best_val < score_gate) continue;
            const float best_score = cls_is_prob ? best_val : sigmoid(best_val);

            int best_col = 0;
            float best_col_logit = col_p[idx];
            for (int c = 1; c < 3; ++c) {
                const float l = col_p[static_cast<std::size_t>(c) * hw + idx];
                if (l > best_col_logit) {
                    best_col_logit = l;
                    best_col = c;
                }
            }
            if (my_color == 0 && best_col == 0) continue;
            if (my_color == 1 && best_col == 1) continue;

            // DFL softmax expectation only on surviving anchors.
            std::array<float, 4> dist{};
            for (int side = 0; side < 4; ++side) {
                const std::size_t base_ch = static_cast<std::size_t>(side * kRegMax);
                float max_l = box_p[base_ch * hw + idx];
                for (int b = 1; b < kRegMax; ++b) {
                    const float l = box_p[(base_ch + b) * hw + idx];
                    if (l > max_l) max_l = l;
                }
                float sum_e = 0.0f;
                float exp_w = 0.0f;
                for (int b = 0; b < kRegMax; ++b) {
                    const float e = std::exp(box_p[(base_ch + b) * hw + idx] - max_l);
                    sum_e += e;
                    exp_w += e * static_cast<float>(b);
                }
                dist[static_cast<std::size_t>(side)] = exp_w / std::max(sum_e, 1e-12f);
            }

            const float gx = static_cast<float>(idx % gw);
            const float gy = static_cast<float>(idx / gw);
            const float ax = gx + 0.5f;
            const float ay = gy + 0.5f;
            const float x1 = ((ax - dist[0]) * stride - meta.pad_x) / meta.scale;
            const float y1 = ((ay - dist[1]) * stride - meta.pad_y) / meta.scale;
            const float x2 = ((ax + dist[2]) * stride - meta.pad_x) / meta.scale;
            const float y2 = ((ay + dist[3]) * stride - meta.pad_y) / meta.scale;

            ArmorResult r;
            r.box = cv::Rect2f(x1, y1, std::max(0.0f, x2 - x1), std::max(0.0f, y2 - y1));
            r.class_id = best_cls;
            r.color_id = best_col;
            r.score = best_score;
            r.class_name = armor_class_name(best_cls);
            r.color_name = armor_color_name(best_col);
            r.points.resize(4);
            for (int k = 0; k < 4; ++k) {
                const float dx = kpt_p[static_cast<std::size_t>(k * 3 + 0) * hw + idx];
                const float dy = kpt_p[static_cast<std::size_t>(k * 3 + 1) * hw + idx];
                const float kx = ((dx * 2.0f + gx) * stride - meta.pad_x) / meta.scale;
                const float ky = ((dy * 2.0f + gy) * stride - meta.pad_y) / meta.scale;
                r.points[static_cast<std::size_t>(k)] = cv::Point2f(kx, ky);
            }
            cands.emplace_back(std::move(r), best_score);
        }
    }

    return finish_nms_and_iomin(cands, cfg);
}

}  // namespace

std::string armor_class_name(int class_id) {
    if (class_id >= 0 && class_id < static_cast<int>(kVehicleNames.size())) {
        return kVehicleNames[static_cast<std::size_t>(class_id)];
    }
    return "cls" + std::to_string(class_id);
}

std::string armor_color_name(int color_id) {
    if (color_id >= 0 && color_id < static_cast<int>(kColorNames.size())) {
        return kColorNames[static_cast<std::size_t>(color_id)];
    }
    return "c" + std::to_string(color_id);
}

struct DualPoseDetector::Impl {
    ModelConfig cfg;
    ov::Core core;
    ov::CompiledModel compiled;
    std::array<ov::InferRequest, 2> requests;
    std::array<cv::Mat, 2> canvas;
    std::size_t slot = 0;
    std::size_t delay = 0;
    bool has_pending = false;
    std::size_t out_rows = 0;
    std::size_t out_cols = 0;
    bool is_raw12 = false;
    bool raw12_cls_is_prob = false;
    std::deque<QueuedFrame> queue;

    explicit Impl(const ModelConfig& config) : cfg(config) {
        if (cfg.infer_mode != "sync" && cfg.infer_mode != "async") {
            throw std::invalid_argument("infer_mode must be 'sync' or 'async', got: " + cfg.infer_mode);
        }

        std::shared_ptr<ov::Model> model = core.read_model(cfg.model_path);
        const std::size_t n_out = model->outputs().size();
        if (n_out == 12) {
            is_raw12 = true;
            const auto cls_names = model->outputs()[1].get_names();
            for (const auto& nm : cls_names) {
                if (nm.find("cls_prob") != std::string::npos) {
                    raw12_cls_is_prob = true;
                    break;
                }
            }
        } else if (n_out != 1) {
            throw std::runtime_error("Expected 1 (legacy [1,26,N]) or 12 (raw12) model outputs, got " +
                                     std::to_string(n_out));
        }

        ov::preprocess::PrePostProcessor ppp(model);
        // Same OpenVINO PrePostProcessor pattern as SZU NNdeployment:
        // BGR u8 NHWC -> RGB f32 NCHW / 255
        ppp.input().tensor()
            .set_element_type(ov::element::u8)
            .set_layout("NHWC")
            .set_color_format(ov::preprocess::ColorFormat::BGR);
        ppp.input().preprocess()
            .convert_element_type(ov::element::f32)
            .convert_color(ov::preprocess::ColorFormat::RGB)
            .scale(255.0f);
        ppp.input().model().set_layout("NCHW");
        for (std::size_t i = 0; i < n_out; ++i) {
            ppp.output(i).tensor().set_element_type(ov::element::f32);
        }
        model = ppp.build();

        if (!is_raw12) {
            const auto out_shape = model->output().get_shape();
            if (out_shape.size() != 3 || out_shape[0] != 1) {
                throw std::runtime_error("Expected output shape [1, 26, N]");
            }
            out_rows = out_shape[1];
            out_cols = out_shape[2];
        }

        ov::AnyMap compile_cfg;
        // On CPU with 1-2 requests, LATENCY avoids multi-stream core splitting that inflates frame delay.
        compile_cfg[ov::hint::performance_mode.name()] =
            (cfg.device == "CPU" || cfg.infer_mode == "sync")
                ? ov::hint::PerformanceMode::LATENCY
                : ov::hint::PerformanceMode::THROUGHPUT;
        if (cfg.device == "GPU") {
            compile_cfg["GPU_ENABLE_LOOP_UNROLLING"] = "NO";
            compile_cfg["GPU_HOST_TASK_PRIORITY"] = "HIGH";
        }

        compiled = core.compile_model(model, cfg.device, compile_cfg);
        requests[0] = compiled.create_infer_request();
        requests[1] = compiled.create_infer_request();
        delay = (cfg.infer_mode == "async") ? 1 : 0;

        std::cout << "[DualPoseDetector] Loaded " << cfg.model_path
                  << " | device=" << cfg.device
                  << " | mode=" << cfg.infer_mode
                  << " | input=" << cfg.input_size << "x" << cfg.input_size
                  << (is_raw12
                          ? (std::string(" | layout=raw12(") + (raw12_cls_is_prob ? "cls_prob" : "cls_logit") + ")")
                          : (" | output=[1," + std::to_string(out_rows) + "," + std::to_string(out_cols) + "]"))
                  << " | conf=" << cfg.score_threshold
                  << std::endl;
    }

    void fill_input(std::size_t s, const cv::Mat& image, LetterboxMeta& meta) {
        meta = letterbox_bgr(image, canvas[s], cfg.input_size);
        ov::Tensor tensor(
            ov::element::u8,
            {1, static_cast<std::size_t>(cfg.input_size),
             static_cast<std::size_t>(cfg.input_size), 3},
            canvas[s].data);
        requests[s].set_input_tensor(tensor);
    }

    DetectionFrame collect(std::size_t s, int my_color) {
        requests[s].wait();
        const auto done = Clock::now();
        QueuedFrame qf = std::move(queue.front());
        queue.pop_front();
        const double infer_ms = std::chrono::duration<double, std::milli>(done - qf.submit_time).count();
        std::vector<ArmorResult> results;
        if (is_raw12) {
            std::array<ov::Tensor, 12> outs;
            for (std::size_t i = 0; i < 12; ++i) {
                outs[i] = requests[s].get_output_tensor(i);
            }
            results = decode_dualpose_raw12(outs, raw12_cls_is_prob, qf.meta, cfg, my_color);
        } else {
            const ov::Tensor out_tensor = requests[s].get_output_tensor();
            const float* out_ptr = out_tensor.data<const float>();
            results = decode_dualpose(out_ptr, out_rows, out_cols, qf.meta, cfg, my_color);
        }
        return DetectionFrame{std::move(qf.image), std::move(results), infer_ms};
    }
};

DualPoseDetector::DualPoseDetector(const ModelConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

DualPoseDetector::~DualPoseDetector() noexcept = default;
DualPoseDetector::DualPoseDetector(DualPoseDetector&&) noexcept = default;
DualPoseDetector& DualPoseDetector::operator=(DualPoseDetector&&) noexcept = default;

std::optional<DetectionFrame> DualPoseDetector::process(const cv::Mat& image, int my_color) {
    if (image.empty()) {
        throw std::invalid_argument("DualPoseDetector::process received empty image");
    }

    if (impl_->cfg.infer_mode == "sync") {
        LetterboxMeta meta;
        const auto t0 = Clock::now();
        impl_->fill_input(0, image, meta);
        impl_->queue.push_back({image.clone(), meta, t0});
        impl_->requests[0].infer();
        return impl_->collect(0, my_color);
    }

    // async ping-pong (pipeline_delay = 1)
    const std::size_t cur = impl_->slot;
    const std::size_t prev = 1 - cur;
    LetterboxMeta meta;
    const auto t0 = Clock::now();
    impl_->fill_input(cur, image, meta);
    impl_->queue.push_back({image.clone(), meta, t0});
    impl_->requests[cur].start_async();
    impl_->slot = prev;

    if (!impl_->has_pending) {
        impl_->has_pending = true;
        return std::nullopt;
    }
    return impl_->collect(prev, my_color);
}

std::optional<DetectionFrame> DualPoseDetector::flush(int my_color) {
    if (!impl_->has_pending || impl_->queue.empty()) {
        return std::nullopt;
    }
    const std::size_t prev = 1 - impl_->slot;
    impl_->has_pending = false;
    return impl_->collect(prev, my_color);
}

std::size_t DualPoseDetector::pipeline_delay() const noexcept {
    return impl_->delay;
}

std::string DualPoseDetector::device() const {
    return impl_->cfg.device;
}

std::string DualPoseDetector::infer_mode() const {
    return impl_->cfg.infer_mode;
}

}  // namespace armor_deploy
