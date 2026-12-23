#pragma once
#include <cstdint>
#include <vector>
#include <opencv2/core.hpp>
#include <array>
#include <memory>
#include <string>

namespace hailort { class VDevice; }

namespace geonav {

constexpr int kSegClasses = 12;
enum SegClass : uint8_t {
    SEG_BACKGROUND = 0, SEG_PERSON, SEG_BIKE, SEG_CAR, SEG_DRONE, SEG_BOAT,
    SEG_ANIMAL, SEG_OBSTACLE, SEG_CONSTRUCTION, SEG_VEGETATION, SEG_ROAD, SEG_SKY
};
extern const std::array<const char*, kSegClasses> kSegNames;
extern const std::array<cv::Vec3b, kSegClasses> kSegColors;   // BGR

class SceneSegmenter {
public:
    SceneSegmenter();
    ~SceneSegmenter();
    // Creates and owns its own VDevice. Only usable when this is the ONLY
    // model in the process: a Hailo-8 can be held by one VDevice at a time.
    bool open(const std::string& hef_path, std::string& err);
    // Configures the model on a VDevice shared with other models (the
    // HailoRT scheduler time-shares the chip). `device` must outlive this.
    bool open(hailort::VDevice& device, const std::string& hef_path, std::string& err);
    bool isOpen() const;

    // Class labels (CV_8U, same size as input), argmax over 12 classes.
    // Optional: per-class score maps (12 x CV_32F, same size)
    // argmax and better for correlation matching.
    cv::Mat segment(const cv::Mat& bgr, std::vector<cv::Mat>* scores = nullptr);

    // Large images (satellite map): crop tiles of `tile_px`, upscale each to
    // the network input (640) so objects appear at a drone-like scale, keep
    // tile centres (overlap) and stitch.
    cv::Mat segmentTiled(const cv::Mat& bgr, int tile_px, std::vector<cv::Mat>* scores = nullptr);

    double lastInferMs() const { return last_ms_; }

    struct Impl;                    
private:
    std::unique_ptr<Impl> impl_;
    double last_ms_ = 0.0;
};

cv::Mat colorizeLabels(const cv::Mat& labels);
cv::Mat overlayLabels(const cv::Mat& bgr, const cv::Mat& labels, double alpha = 0.45);

} // namespace geonav
