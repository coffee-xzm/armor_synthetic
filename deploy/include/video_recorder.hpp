#pragma once

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>

namespace armor_deploy {

// Asynchronous video recorder modeled after sp_vision_25/tools/recorder:
// - Background saving thread
// - Size-1 non-blocking overwrite queue (never stalls capture/inference/display)
// - Optional FPS throttling
// - MJPG (.avi) by default for low CPU overhead; mp4v when path ends with .mp4
class VideoRecorder final {
public:
    VideoRecorder() = default;
    ~VideoRecorder();

    VideoRecorder(const VideoRecorder&) = delete;
    VideoRecorder& operator=(const VideoRecorder&) = delete;

    // Open recorder lazily on first frame using path & target fps.
    void open(const std::filesystem::path& path, double fps);

    // Non-blocking push. If the previous frame hasn't been written yet, it is replaced.
    void push(const cv::Mat& img,
              std::chrono::steady_clock::time_point timestamp = std::chrono::steady_clock::now());

    // Stop thread and release writer.
    void close();

    bool is_opened() const noexcept { return configured_; }
    const std::filesystem::path& path() const noexcept { return path_; }
    std::uint64_t written_frames() const noexcept { return written_frames_.load(); }
    std::uint64_t dropped_frames() const noexcept { return dropped_frames_.load(); }

private:
    bool init_writer(const cv::Size& size);
    void worker_loop();

    std::filesystem::path path_;
    double fps_ = 30.0;
    bool configured_ = false;
    bool writer_opened_ = false;
    bool has_last_push_ = false;
    std::chrono::steady_clock::time_point last_push_time_{};

    cv::VideoWriter writer_;
    std::mutex mutex_;
    std::condition_variable cv_;
    cv::Mat pending_;
    bool has_pending_ = false;
    std::atomic<bool> stop_{false};
    std::atomic<std::uint64_t> written_frames_{0};
    std::atomic<std::uint64_t> dropped_frames_{0};
    std::thread worker_;
};

}  // namespace armor_deploy
