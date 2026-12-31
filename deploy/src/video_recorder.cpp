#include "video_recorder.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>

namespace armor_deploy {

VideoRecorder::~VideoRecorder() {
    close();
}

void VideoRecorder::open(const std::filesystem::path& path, double fps) {
    close();
    path_ = path;
    fps_ = (fps > 0.0) ? fps : 30.0;
    if (path_.has_parent_path()) {
        std::filesystem::create_directories(path_.parent_path());
    }
    stop_ = false;
    has_pending_ = false;
    has_last_push_ = false;
    writer_opened_ = false;
    written_frames_ = 0;
    dropped_frames_ = 0;
    configured_ = true;
}

bool VideoRecorder::init_writer(const cv::Size& size) {
    std::string ext = path_.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const int fourcc = (ext == ".mp4")
        ? cv::VideoWriter::fourcc('m', 'p', '4', 'v')
        : cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    if (!writer_.open(path_.string(), fourcc, fps_, size, true)) {
        std::cerr << "[VideoRecorder] Failed to open output video: " << path_ << "\n";
        return false;
    }
    writer_opened_ = true;
    worker_ = std::thread(&VideoRecorder::worker_loop, this);
    return true;
}

void VideoRecorder::push(const cv::Mat& img,
                         std::chrono::steady_clock::time_point timestamp) {
    if (!configured_ || img.empty()) return;

    if (has_last_push_ && fps_ > 0.0) {
        const double dt = std::chrono::duration<double>(timestamp - last_push_time_).count();
        if (dt < (1.0 / fps_)) {
            return;
        }
    }
    last_push_time_ = timestamp;
    has_last_push_ = true;

    if (!writer_opened_) {
        if (!init_writer(img.size())) {
            configured_ = false;
            return;
        }
    }

    // Clone so caller can freely draw HUD/overlays or reuse buffer after push().
    cv::Mat copy = img.clone();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (has_pending_) {
            dropped_frames_.fetch_add(1, std::memory_order_relaxed);
        }
        pending_ = std::move(copy);
        has_pending_ = true;
    }
    cv_.notify_one();
}

void VideoRecorder::worker_loop() {
    while (true) {
        cv::Mat frame;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] { return has_pending_ || stop_.load(); });
            if (!has_pending_ && stop_.load()) {
                break;
            }
            frame = std::move(pending_);
            has_pending_ = false;
        }
        if (!frame.empty()) {
            writer_.write(frame);
            written_frames_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void VideoRecorder::close() {
    if (!configured_ && !writer_opened_) return;
    stop_ = true;
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    if (writer_opened_) {
        writer_.release();
        writer_opened_ = false;
    }
    configured_ = false;
}

}  // namespace armor_deploy
