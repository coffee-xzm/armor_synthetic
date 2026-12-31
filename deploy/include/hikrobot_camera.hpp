#pragma once

#include <opencv2/core.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

namespace armor_deploy {

struct CameraConfig {
    std::string camera_name = "hikrobot";
    double exposure_ms = 1.8;
    double gain = 45.0;
    std::string vid_pid = "2bdf:0001";
    double frame_rate = 150.0;
};

#ifdef HAVE_HIKROBOT
// Standalone Hikrobot USB camera wrapper matching thirdparty/hikrobot/hikrobot.cpp
// settings (BayerRG8 -> BGR demosaic, manual exposure/gain, auto WB, USB reset).
class HikRobotCamera final {
public:
    explicit HikRobotCamera(const CameraConfig& cfg);
    ~HikRobotCamera();

    HikRobotCamera(const HikRobotCamera&) = delete;
    HikRobotCamera& operator=(const HikRobotCamera&) = delete;

    // Wait up to timeout_ms for a new frame. Returns false on timeout.
    bool read(cv::Mat& img,
              std::chrono::steady_clock::time_point& timestamp,
              int timeout_ms = 1000);

private:
    struct Frame {
        cv::Mat raw;
        unsigned int pixel_type = 0;
        std::chrono::steady_clock::time_point timestamp;
    };

    CameraConfig cfg_;
    int vid_ = -1;
    int pid_ = -1;
    void* handle_ = nullptr;

    std::atomic<bool> stop_{false};
    std::atomic<bool> capturing_{false};
    std::atomic<bool> capture_quit_{false};
    std::thread daemon_thread_;
    std::thread capture_thread_;

    std::mutex mutex_;
    std::condition_variable cv_;
    Frame latest_;
    bool has_frame_ = false;

    void parse_vid_pid(const std::string& vid_pid);
    void reset_usb() const;
    void capture_start();
    void capture_loop();
    void capture_stop();
    void set_float_value(const std::string& name, double value);
    void set_enum_value(const std::string& name, unsigned int value);
};
#endif  // HAVE_HIKROBOT

}  // namespace armor_deploy
