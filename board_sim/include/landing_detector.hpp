#pragma once
// Helipad / Landable YOLO detector on the Hailo-8 (HEF with on-chip NMS).
#include "landing_types.hpp"

#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hailort {
class VDevice;
class InferModel;
class ConfiguredInferModel;
}

namespace landing {

// Configured on the SAME VDevice as the SceneSegmenter: the board has a single
// Hailo-8 and a second VDevice::create() fails with
// HAILO_OUT_OF_PHYSICAL_DEVICES (74). The HailoRT scheduler time-shares it.
class LandingDetector {
public:
    LandingDetector();
    ~LandingDetector();
    LandingDetector(const LandingDetector &) = delete;
    LandingDetector &operator=(const LandingDetector &) = delete;

    // `device` is not owned and must outlive this detector.
    bool open(hailort::VDevice &device, const std::string &hef_path, std::string &error);
    bool isOpen() const;

    // Letterboxed inference; boxes are returned in `bgr` pixel coordinates.
    std::vector<Detection> detect(const cv::Mat &bgr, float threshold, double &infer_ms);

private:
    void close();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace landing
