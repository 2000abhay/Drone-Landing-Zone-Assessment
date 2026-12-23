#include "landing_detector.hpp"

#include <hailo/hailort.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace hailort;

namespace landing {

struct LandingDetector::Impl {
    std::vector<uint8_t> input, output;
    std::shared_ptr<InferModel> model;
    std::unique_ptr<ConfiguredInferModel> configured;
    std::unique_ptr<ConfiguredInferModel::Bindings> bindings;
    std::string input_name, output_name;
    int input_w = 0, input_h = 0;
};

LandingDetector::LandingDetector() = default;
LandingDetector::~LandingDetector() { close(); }

bool LandingDetector::isOpen() const { return impl_ && impl_->configured; }

void LandingDetector::close() {
    if (!impl_) return;
    if (impl_->configured) impl_->configured->shutdown();
    impl_->bindings.reset();
    impl_->configured.reset();
    impl_->model.reset();
    impl_.reset();
    // The VDevice is shared and owned by main(); nothing to release here.
}

bool LandingDetector::open(VDevice &device, const std::string &hef_path, std::string &error) {
    close();
    impl_ = std::make_unique<Impl>();
    auto &d = *impl_;
    auto model = device.create_infer_model(hef_path);
    if (!model) { error = "Detector HEF load failed: " + hef_path; close(); return false; }
    d.model = model.release();

    d.input_name = d.model->get_input_names()[0];
    d.output_name = d.model->get_output_names()[0];
    const auto shape = d.model->input(d.input_name)->shape();
    d.input_w = static_cast<int>(shape.width);
    d.input_h = static_cast<int>(shape.height);

    d.model->output(d.output_name)->set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
    d.model->output(d.output_name)->set_format_order(HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS);

    auto cfg = d.model->configure();
    if (!cfg) { error = "Detector configure failed: " + std::to_string(cfg.status()); close(); return false; }
    d.configured = std::make_unique<ConfiguredInferModel>(cfg.release());
    auto bindings = d.configured->create_bindings();
    if (!bindings) { error = "Detector bindings creation failed"; close(); return false; }
    d.bindings = std::make_unique<ConfiguredInferModel::Bindings>(bindings.release());

    d.input.resize(d.model->input(d.input_name)->get_frame_size());
    d.output.resize(d.model->output(d.output_name)->get_frame_size());
    if (d.input.size() != static_cast<size_t>(d.input_w) * d.input_h * 3) {
        error = "Unexpected detector input size: " + std::to_string(d.input.size()); close(); return false;
    }
    if (d.output.size() < static_cast<size_t>(kDetClasses) * sizeof(float)) {
        error = "Detector output buffer is too small: " + std::to_string(d.output.size()); close(); return false;
    }
    if (d.bindings->input(d.input_name)->set_buffer(MemoryView(d.input.data(), d.input.size())) != HAILO_SUCCESS ||
        d.bindings->output(d.output_name)->set_buffer(MemoryView(d.output.data(), d.output.size())) != HAILO_SUCCESS) {
        error = "Failed to bind detector input/output buffers"; close(); return false;
    }
    std::cout << "[INFO] Landing detector ready: " << hef_path << " | input " << d.input_w << "x"
              << d.input_h << " | output " << d.output.size() << " bytes\n";
    return true;
}

std::vector<Detection> LandingDetector::detect(const cv::Mat &bgr, float threshold, double &infer_ms) {
    std::vector<Detection> detections;
    infer_ms = 0.0;
    if (!isOpen() || bgr.empty()) return detections;
    auto &d = *impl_;

    const float scale = std::min(static_cast<float>(d.input_w) / bgr.cols,
                                 static_cast<float>(d.input_h) / bgr.rows);
    const int rw = std::max(1, static_cast<int>(std::round(bgr.cols * scale)));
    const int rh = std::max(1, static_cast<int>(std::round(bgr.rows * scale)));
    const int pad_x = (d.input_w - rw) / 2;
    const int pad_y = (d.input_h - rh) / 2;
    cv::Mat resized, canvas(d.input_h, d.input_w, CV_8UC3, cv::Scalar(114, 114, 114));
    cv::resize(bgr, resized, cv::Size(rw, rh), 0, 0, cv::INTER_LINEAR);
    resized.copyTo(canvas(cv::Rect(pad_x, pad_y, rw, rh)));
    cv::Mat rgb(d.input_h, d.input_w, CV_8UC3, d.input.data());   // write straight into the input buffer
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);

    const auto start = std::chrono::steady_clock::now();
    const auto status = d.configured->run(*d.bindings, std::chrono::seconds(10));
    infer_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (status != HAILO_SUCCESS)
        throw std::runtime_error("Landing detector inference failed: " + std::to_string(status));

    // HAILO_NMS_BY_CLASS: [class0_count][boxes...][class1_count][boxes...]
    // Each box is [y1, x1, y2, x2, score], normalised to the network input.
    const float *ptr = reinterpret_cast<const float *>(d.output.data());
    const float *end = ptr + d.output.size() / sizeof(float);
    const float max_x = static_cast<float>(bgr.cols - 1), max_y = static_cast<float>(bgr.rows - 1);
    for (int cls = 0; cls < kDetClasses && ptr < end; ++cls) {
        const int count = static_cast<int>(*ptr++);
        if (count < 0 || count > 100 || ptr + static_cast<size_t>(count) * 5 > end)
            throw std::runtime_error("Unexpected detector NMS output layout/count");
        for (int i = 0; i < count; ++i, ptr += 5) {
            if (ptr[4] < threshold) continue;
            const float x1 = std::clamp((ptr[1] * d.input_w - pad_x) / scale, 0.f, max_x);
            const float y1 = std::clamp((ptr[0] * d.input_h - pad_y) / scale, 0.f, max_y);
            const float x2 = std::clamp((ptr[3] * d.input_w - pad_x) / scale, 0.f, max_x);
            const float y2 = std::clamp((ptr[2] * d.input_h - pad_y) / scale, 0.f, max_y);
            if (x2 <= x1 || y2 <= y1) continue;
            Detection det;
            det.class_id = cls;
            det.score = ptr[4];
            det.box = cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
            detections.push_back(det);
        }
    }
    return detections;
}

} // namespace landing
