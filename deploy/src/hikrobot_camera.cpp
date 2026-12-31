#include "hikrobot_camera.hpp"

#ifdef HAVE_HIKROBOT

#include "MvCameraControl.h"
#include <libusb-1.0/libusb.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <iostream>
#include <unordered_map>

using namespace std::chrono_literals;

namespace armor_deploy {

HikRobotCamera::HikRobotCamera(const CameraConfig& cfg) : cfg_(cfg) {
    parse_vid_pid(cfg_.vid_pid);
    if (libusb_init(nullptr) != 0) {
        std::cerr << "[HikRobot] Warning: libusb_init failed\n";
    }

    std::cout << "[HikRobot] Starting camera | exposure_ms=" << cfg_.exposure_ms
              << " | gain=" << cfg_.gain
              << " | vid_pid=" << cfg_.vid_pid
              << " | fps=" << cfg_.frame_rate
              << std::endl;

    daemon_thread_ = std::thread([this] {
        capture_start();
        while (!stop_) {
            std::this_thread::sleep_for(100ms);
            if (stop_) break;
            if (capturing_) continue;
            capture_stop();
            reset_usb();
            capture_start();
        }
        capture_stop();
    });
}

HikRobotCamera::~HikRobotCamera() {
    stop_ = true;
    capture_quit_ = true;
    cv_.notify_all();
    if (daemon_thread_.joinable()) {
        daemon_thread_.join();
    }
    libusb_exit(nullptr);
    std::cout << "[HikRobot] Camera closed." << std::endl;
}

bool HikRobotCamera::read(cv::Mat& img,
                          std::chrono::steady_clock::time_point& timestamp,
                          int timeout_ms) {
    static const std::unordered_map<unsigned int, cv::ColorConversionCodes> kBayerToBgr = {
        {static_cast<unsigned int>(PixelType_Gvsp_BayerGR8), cv::COLOR_BayerGR2RGB},
        {static_cast<unsigned int>(PixelType_Gvsp_BayerRG8), cv::COLOR_BayerRG2RGB},
        {static_cast<unsigned int>(PixelType_Gvsp_BayerGB8), cv::COLOR_BayerGB2RGB},
        {static_cast<unsigned int>(PixelType_Gvsp_BayerBG8), cv::COLOR_BayerBG2RGB},
    };

    cv::Mat raw;
    unsigned int pixel_type = 0;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                          [this] { return has_frame_ || stop_; })) {
            return false;
        }
        if (!has_frame_) return false;
        raw = std::move(latest_.raw);
        pixel_type = latest_.pixel_type;
        timestamp = latest_.timestamp;
        has_frame_ = false;
    }

    // Demosaic only the consumed frame so dropped frames cost zero CPU.
    auto it = kBayerToBgr.find(pixel_type);
    if (it != kBayerToBgr.end()) {
        // OpenCV's COLOR_BayerRG2RGB matches HikRobot convention in thirdparty/hikrobot.
        cv::cvtColor(raw, img, it->second);
    } else if (raw.channels() == 1) {
        cv::cvtColor(raw, img, cv::COLOR_GRAY2BGR);
    } else {
        img = std::move(raw);
    }
    return true;
}

void HikRobotCamera::capture_start() {
    capturing_ = false;
    capture_quit_ = false;

    MV_CC_DEVICE_INFO_LIST device_list{};
    unsigned int ret = MV_CC_EnumDevices(MV_USB_DEVICE, &device_list);
    if (ret != MV_OK || device_list.nDeviceNum == 0) {
        std::cerr << "[HikRobot] No USB camera found (ret=0x"
                  << std::hex << ret << std::dec << ")\n";
        return;
    }

    int target_idx = 0;
    for (unsigned int i = 0; i < device_list.nDeviceNum; ++i) {
        const auto* info = device_list.pDeviceInfo[i];
        if (info && info->nTLayerType == MV_USB_DEVICE) {
            const auto& u = info->SpecialInfo.stUsb3VInfo;
            if (vid_ >= 0 && pid_ >= 0 &&
                u.idVendor == static_cast<unsigned short>(vid_) &&
                u.idProduct == static_cast<unsigned short>(pid_)) {
                target_idx = static_cast<int>(i);
                break;
            }
        }
    }

    ret = MV_CC_CreateHandle(&handle_, device_list.pDeviceInfo[target_idx]);
    if (ret != MV_OK) {
        std::cerr << "[HikRobot] MV_CC_CreateHandle failed: 0x" << std::hex << ret << std::dec << "\n";
        handle_ = nullptr;
        return;
    }

    ret = MV_CC_OpenDevice(handle_);
    if (ret != MV_OK) {
        std::cerr << "[HikRobot] MV_CC_OpenDevice failed: 0x" << std::hex << ret << std::dec << "\n";
        MV_CC_DestroyHandle(handle_);
        handle_ = nullptr;
        return;
    }

    // Matches reference config & thirdparty/hikrobot/hikrobot.cpp
    set_enum_value("BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS);
    set_enum_value("ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF);
    set_enum_value("GainAuto", MV_GAIN_MODE_OFF);
    set_enum_value("PixelFormat", PixelType_Gvsp_BayerRG8);
    set_float_value("ExposureTime", cfg_.exposure_ms * 1000.0);
    set_float_value("Gain", cfg_.gain);
    MV_CC_SetFrameRate(handle_, static_cast<float>(cfg_.frame_rate));
    MV_CC_SetImageNodeNum(handle_, 1);  // Keep SDK buffer depth at 1 to minimize stale frame latency.

    ret = MV_CC_StartGrabbing(handle_);
    if (ret != MV_OK) {
        std::cerr << "[HikRobot] MV_CC_StartGrabbing failed: 0x" << std::hex << ret << std::dec << "\n";
        MV_CC_CloseDevice(handle_);
        MV_CC_DestroyHandle(handle_);
        handle_ = nullptr;
        return;
    }

    capture_thread_ = std::thread(&HikRobotCamera::capture_loop, this);
}

void HikRobotCamera::capture_loop() {
    capturing_ = true;
    std::cout << "[HikRobot] Capture started." << std::endl;

    MV_FRAME_OUT raw{};
    while (!capture_quit_ && !stop_) {
        const unsigned int ret = MV_CC_GetImageBuffer(handle_, &raw, 100);
        if (ret != MV_OK) {
            std::cerr << "[HikRobot] MV_CC_GetImageBuffer failed: 0x"
                      << std::hex << ret << std::dec << "\n";
            break;
        }
        const auto ts = std::chrono::steady_clock::now();
        cv::Mat raw_view(cv::Size(raw.stFrameInfo.nWidth, raw.stFrameInfo.nHeight),
                         CV_8U, raw.pBufAddr);
        cv::Mat raw_copy = raw_view.clone();
        const unsigned int pixel_type = static_cast<unsigned int>(raw.stFrameInfo.enPixelType);
        MV_CC_FreeImageBuffer(handle_, &raw);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            latest_ = {std::move(raw_copy), pixel_type, ts};
            has_frame_ = true;
        }
        cv_.notify_one();
    }

    capturing_ = false;
    std::cout << "[HikRobot] Capture stopped." << std::endl;
}

void HikRobotCamera::capture_stop() {
    capture_quit_ = true;
    if (capture_thread_.joinable()) {
        capture_thread_.join();
    }
    if (handle_) {
        MV_CC_StopGrabbing(handle_);
        MV_CC_CloseDevice(handle_);
        MV_CC_DestroyHandle(handle_);
        handle_ = nullptr;
    }
}

void HikRobotCamera::set_float_value(const std::string& name, double value) {
    MVCC_FLOATVALUE range{};
    double target = value;
    if (MV_CC_GetFloatValue(handle_, name.c_str(), &range) == MV_OK && range.fMax > range.fMin) {
        if (target < range.fMin || target > range.fMax) {
            const double clamped = std::clamp(target, static_cast<double>(range.fMin),
                                              static_cast<double>(range.fMax));
            std::cerr << "[HikRobot] " << name << "=" << target
                      << " out of range [" << range.fMin << ", " << range.fMax
                      << "], clamping to " << clamped << "\n";
            target = clamped;
        }
    }
    const unsigned int ret = MV_CC_SetFloatValue(handle_, name.c_str(), static_cast<float>(target));
    if (ret != MV_OK) {
        std::cerr << "[HikRobot] SetFloat(" << name << ", " << target << ") failed: 0x"
                  << std::hex << ret << std::dec << "\n";
    }
}

void HikRobotCamera::set_enum_value(const std::string& name, unsigned int value) {
    const unsigned int ret = MV_CC_SetEnumValue(handle_, name.c_str(), value);
    if (ret != MV_OK) {
        std::cerr << "[HikRobot] SetEnum(" << name << ", " << value << ") failed: 0x"
                  << std::hex << ret << std::dec << "\n";
    }
}

void HikRobotCamera::parse_vid_pid(const std::string& vid_pid) {
    const auto colon = vid_pid.find(':');
    if (colon == std::string::npos) return;
    try {
        vid_ = std::stoi(vid_pid.substr(0, colon), nullptr, 16);
        pid_ = std::stoi(vid_pid.substr(colon + 1), nullptr, 16);
    } catch (...) {
        vid_ = -1;
        pid_ = -1;
    }
}

void HikRobotCamera::reset_usb() const {
    if (vid_ < 0 || pid_ < 0) return;
    libusb_device_handle* dev = libusb_open_device_with_vid_pid(nullptr, vid_, pid_);
    if (!dev) return;
    if (libusb_reset_device(dev) == 0) {
        std::cout << "[HikRobot] USB reset succeeded." << std::endl;
    }
    libusb_close(dev);
}

}  // namespace armor_deploy

#endif  // HAVE_HIKROBOT
