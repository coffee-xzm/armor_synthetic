#pragma once

#include <opencv2/core.hpp>

#include <cstddef>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace armor_deploy {

struct ModelConfig {
    std::string model_path;
    std::string infer_mode = "async";   // "sync" or "async" (ping-pong 2 requests)
    std::string device = "GPU";         // "CPU" or "GPU"
    int input_size = 640;
    float score_threshold = 0.5f;
    float nms_threshold = 0.5f;
    float iomin_threshold = 0.6f;
    int my_color = 2;                   // 0=red, 1=blue, 2=all (offline/test mode)
};

// Matches armor-ulm DualPoseHead encoding:
//   vehicle: {0: sentry, 1: no1, 2: no2, 3: no3, 4: no4, 5: outpost, 6: base}
//   color:   {0: red, 1: blue, 2: gray_off}
//   points:  [lt, lb, rb, rt] (CCW in image coordinates)
struct ArmorResult {
    std::vector<cv::Point2f> points;
    cv::Rect2f box;
    int class_id = -1;
    int color_id = -1;
    float score = 0.0f;
    std::string class_name;
    std::string color_name;
};

struct DetectionFrame {
    cv::Mat image;
    std::vector<ArmorResult> results;
    double infer_ms = 0.0;
};

struct TimingStats {
    double total_ms = 0.0;
    std::size_t frames = 0;
};

// Referencing SZU NNdeployment / NNDetector:
// caches submitted frames in a deque of length pipeline_delay so async
// inference results remain strictly aligned with their source frame.
class DualPoseDetector final {
public:
    explicit DualPoseDetector(const ModelConfig& config);
    ~DualPoseDetector() noexcept;

    DualPoseDetector(const DualPoseDetector&) = delete;
    DualPoseDetector& operator=(const DualPoseDetector&) = delete;
    DualPoseDetector(DualPoseDetector&&) noexcept;
    DualPoseDetector& operator=(DualPoseDetector&&) noexcept;

    // Warm-up frames return std::nullopt when infer_mode == "async".
    std::optional<DetectionFrame> process(const cv::Mat& image, int my_color);

    // Flush any remaining in-flight frame in async mode.
    std::optional<DetectionFrame> flush(int my_color);

    std::size_t pipeline_delay() const noexcept;
    std::string device() const;
    std::string infer_mode() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::string armor_class_name(int class_id);
std::string armor_color_name(int color_id);

}  // namespace armor_deploy
