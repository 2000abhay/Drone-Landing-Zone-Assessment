#include "scene_seg.hpp"
#include <algorithm>
#include <cmath>
#include <hailo/hailort.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cstring>

namespace geonav {

using namespace hailort;

const std::array<const char*, kSegClasses> kSegNames = {
    "background", "person", "bike", "car", "drone", "boat",
    "animal", "obstacle", "construction", "vegetation", "road", "sky"};

const std::array<cv::Vec3b, kSegClasses> kSegColors = {{
    {0, 0, 0}, {0, 0, 255}, {255, 0, 0}, {0, 255, 255}, {255, 0, 255}, {255, 128, 0},
    {0, 128, 255}, {128, 0, 255}, {0, 255, 128}, {0, 180, 0}, {255, 255, 0}, {255, 255, 255}}};

static constexpr int NW = 640, NH = 640, OW = 80, OH = 80; //network and output size

struct SceneSegmenter::Impl {
    // Buffers first: members are destroyed in reverse order and HailoRT must
    // release its bindings before the memory they point to is freed
    // (otherwise the process segfaults on exit).
    std::vector<uint8_t> in, out;
    std::unique_ptr<VDevice> device;
    std::shared_ptr<InferModel> model;
    std::unique_ptr<ConfiguredInferModel> configured;
    std::unique_ptr<ConfiguredInferModel::Bindings> bindings;
    bool out_float = false;
};

SceneSegmenter::SceneSegmenter() : impl_(new Impl) {}
SceneSegmenter::~SceneSegmenter() {
    // explicit, ordered HailoRT teardown (implicit destruction segfaults)
    if (!impl_) return;
    if (impl_->configured) impl_->configured->shutdown();
    impl_->bindings.reset();
    impl_->configured.reset();
    impl_->model.reset();
    (void)impl_->device.release();
}
bool SceneSegmenter::isOpen() const { return impl_->bindings != nullptr; }

/**
 * open
 *
 * @ brief Initializes the Hailo device and loads the scene segmentation model.
 *
 * @ param[in] hef Path to the compiled Hailo Executable Format (HEF) model.
 * @ param[out] err Error message populated when initialization fails.
 *
 * @ details
 * Initializes the Hailo inference pipeline through the following steps:
 *
 * - Creates a Hailo virtual device.
 * - Loads the HEF inference model.
 * - Configures the inference model.
 * - Creates inference bindings.
 * - Retrieves the model input and output tensor information.
 * - Validates the input tensor size against the expected 640x640x3 image.
 * - Validates the output tensor size against the expected 80x80x12
 *   segmentation output.
 *
 * Determines whether the model output uses floating-point or 8-bit
 * data representation.
 *
 * Allocates input and output buffers and binds them to the model tensors.
 *
 * @ return true if the device, model, configuration, bindings, and buffers
 *         are initialized successfully.
 * @ return false if any initialization or tensor validation step fails.
 */

bool SceneSegmenter::open(const std::string& hef, std::string& err) {
    auto dev = VDevice::create();
    if (!dev) { err = "VDevice create failed: " + std::to_string(dev.status()); return false; }
    impl_->device = dev.release();   // owned (released, not destroyed, in dtor)
    return open(*impl_->device, hef, err);
}

// Shared-device variant: several models (e.g. segmentation + landing
// detector) must be configured on ONE VDevice - a second VDevice::create()
// fails with HAILO_OUT_OF_PHYSICAL_DEVICES (74) on a single Hailo-8.
bool SceneSegmenter::open(VDevice& device, const std::string& hef, std::string& err) {
    auto model = device.create_infer_model(hef);
    if (!model) { err = "HEF load failed: " + hef; return false; }
    impl_->model = model.release();
    auto cfg = impl_->model->configure();
    if (!cfg) { err = "HEF configure failed: " + std::to_string(cfg.status()); return false; }
    impl_->configured = std::make_unique<ConfiguredInferModel>(cfg.release());
    auto b = impl_->configured->create_bindings();
    if (!b) { err = "bindings failed"; return false; }
    impl_->bindings = std::make_unique<ConfiguredInferModel::Bindings>(b.release());

    const auto in_name = impl_->model->get_input_names()[0];
    const auto out_name = impl_->model->get_output_names()[0];
    const size_t in_sz = impl_->model->input(in_name)->get_frame_size();
    const size_t out_sz = impl_->model->output(out_name)->get_frame_size();
    if (in_sz != size_t(NW) * NH * 3) { err = "unexpected input size " + std::to_string(in_sz); return false; }
    const size_t n = size_t(OW) * OH * kSegClasses;
    if (out_sz != n && out_sz != n * sizeof(float)) { err = "unexpected output size " + std::to_string(out_sz); return false; }
    impl_->out_float = out_sz != n;
    impl_->in.resize(in_sz);
    impl_->out.resize(out_sz);
    impl_->bindings->input(in_name)->set_buffer(MemoryView(impl_->in.data(), impl_->in.size()));
    impl_->bindings->output(out_name)->set_buffer(MemoryView(impl_->out.data(), impl_->out.size()));
    return true;
}

/**
 * runNet
 *
 * @ brief Executes scene segmentation inference on a single input image.
 *
 * @ param[in] I Internal SceneSegmenter implementation containing the Hailo
 *               device, model, bindings, and inference buffers.
 * @ param[in] bgr Input image in BGR format.
 * @ param[out] scores_full Per-class segmentation score maps resized to
 *                         the original input image dimensions.
 * @ param[out] ms Inference execution time in milliseconds.
 *
 * @ details
 * Prepares the input image for network inference:
 *
 * - Calculates the scaling factor required to fit the image into 640x640.
 * - Resizes the image while preserving its aspect ratio.
 * - Applies letterboxing using a padding value of 114.
 * - Converts the padded image from BGR to RGB.
 * - Copies the image data into the Hailo input buffer.
 *
 * Executes the configured Hailo inference model with a 10-second timeout
 * and measures the inference execution time.
 *
 * Processes the NHWC output tensor of dimensions 80x80x12 into individual
 * floating-point class score planes.
 *
 * Removes the letterbox padding from the output score planes and resizes
 * each class score map to match the original input image dimensions.
 *
 * Supports both floating-point and 8-bit model output representations.
 *
 * @ return true if inference and output processing complete successfully.
 * @ return false if Hailo inference execution fails.
 */

static bool runNet(SceneSegmenter::Impl& I, const cv::Mat& bgr, std::vector<cv::Mat>& scores_full,
                   double& ms)
{
    const float s = std::min(float(NW) / bgr.cols, float(NH) / bgr.rows);
    const int rw = std::max(1, (int)std::lround(bgr.cols * s)), rh = std::max(1, (int)std::lround(bgr.rows * s));
    const int px = (NW - rw) / 2, py = (NH - rh) / 2;
    cv::Mat canvas(NH, NW, CV_8UC3, cv::Scalar(114, 114, 114)), resized, rgb;
    cv::resize(bgr, resized, {rw, rh}, 0, 0, s < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
    resized.copyTo(canvas(cv::Rect(px, py, rw, rh)));
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
    std::memcpy(I.in.data(), rgb.data, I.in.size());

    const auto t0 = std::chrono::steady_clock::now();
    if (I.configured->run(*I.bindings, std::chrono::seconds(10)) != HAILO_SUCCESS) return false;
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // NHWC 80x80x12 -> 12 planes (float), crop letterbox, resize to image
    std::vector<cv::Mat> planes(kSegClasses);
    for (auto& p : planes) p.create(OH, OW, CV_32F);
    for (int y = 0; y < OH; ++y)
        for (int x = 0; x < OW; ++x) {
            const size_t base = (size_t(y) * OW + x) * kSegClasses;
            for (int c = 0; c < kSegClasses; ++c)
                planes[c].at<float>(y, x) = I.out_float
                    ? reinterpret_cast<const float*>(I.out.data())[base + c]
                    : float(I.out[base + c]);
        }
    const double k = double(OW) / NW;
    cv::Rect crop((int)std::floor(px * k), (int)std::floor(py * k),
                  std::max(1, (int)std::ceil(rw * k)), std::max(1, (int)std::ceil(rh * k)));
    crop &= cv::Rect(0, 0, OW, OH);
    scores_full.resize(kSegClasses);
    for (int c = 0; c < kSegClasses; ++c)
        cv::resize(planes[c](crop), scores_full[c], bgr.size(), 0, 0, cv::INTER_LINEAR);
    return true;
}

/**
 * argmaxPlanes
 *
 * @ brief Generates a semantic label map by selecting the highest-scoring class.
 *
 * @ param[in] sc Vector of per-class segmentation score maps.
 *
 * @ details
 * Compares the score at each pixel across all available semantic classes.
 * Selects the class with the highest score and assigns its class index
 * to the corresponding output pixel.
 *
 * Initializes the best-score image using the first class plane and
 * progressively updates the winning score and label for subsequent classes.
 *
 * @ return cv::Mat Single-channel 8-bit semantic label map.
 */

static cv::Mat argmaxPlanes(const std::vector<cv::Mat>& sc) {
    cv::Mat best = sc[0].clone(), lab(sc[0].size(), CV_8U, cv::Scalar(0));
    for (int c = 1; c < (int)sc.size(); ++c) {
        cv::Mat gt = sc[c] > best;
        sc[c].copyTo(best, gt);
        lab.setTo(c, gt);
    }
    return lab;
}

/**
 * segment
 *
 * @ brief Performs semantic segmentation on an input image using the Hailo model.
 *
 * @ param[in] bgr Input image in BGR format.
 * @ param[out] scores Optional pointer to receive per-class segmentation
 *                    score maps at the original image resolution.
 *
 * @ details
 * Supports two execution paths depending on whether the optional score
 * output is requested.
 *
 * **Fast path (scores == nullptr):**
 * - Resizes and letterboxes the input image to 640x640.
 * - Converts the image to RGB and copies it into the Hailo input buffer.
 * - Executes inference and measures execution time.
 * - Computes the winning semantic class directly from the 80x80 output
 *   tensor without generating full-resolution score planes.
 * - Removes the letterbox region and resizes the label map to the
 *   original image dimensions using nearest-neighbour interpolation.
 *
 * **Full score path (scores != nullptr):**
 * - Executes inference through runNet().
 * - Converts the per-class score maps into a semantic label map using
 *   argmaxPlanes().
 * - Moves the full-resolution score maps into the supplied output vector.
 *
 * Updates last_ms_ with the measured inference execution time.
 *
 * @ return cv::Mat Single-channel semantic label map at the input image
 *         resolution. Returns an empty matrix if inference fails.
 */

cv::Mat SceneSegmenter::segment(const cv::Mat& bgr, std::vector<cv::Mat>* scores) {
    if (!scores) {
        // fast path (live): argmax on the 80x80 network output, then a
        // nearest-neighbour upscale - avoids resizing 12 float planes
        const float s = std::min(float(NW) / bgr.cols, float(NH) / bgr.rows);
        const int rw = std::max(1, (int)std::lround(bgr.cols * s)), rh = std::max(1, (int)std::lround(bgr.rows * s));
        const int px = (NW - rw) / 2, py = (NH - rh) / 2;
        cv::Mat canvas(NH, NW, CV_8UC3, cv::Scalar(114, 114, 114)), resized, rgb;
        cv::resize(bgr, resized, {rw, rh}, 0, 0, s < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
        resized.copyTo(canvas(cv::Rect(px, py, rw, rh)));
        cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
        std::memcpy(impl_->in.data(), rgb.data, impl_->in.size());
        const auto t0 = std::chrono::steady_clock::now();
        if (impl_->configured->run(*impl_->bindings, std::chrono::seconds(10)) != HAILO_SUCCESS) return {};
        last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        cv::Mat small(OH, OW, CV_8U);
        for (int y = 0; y < OH; ++y)
            for (int x = 0; x < OW; ++x) {
                const size_t base = (size_t(y) * OW + x) * kSegClasses;
                int best = 0;
                if (impl_->out_float) {
                    const float* p = reinterpret_cast<const float*>(impl_->out.data()) + base;
                    for (int c = 1; c < kSegClasses; ++c) if (p[c] > p[best]) best = c;
                } else {
                    const uint8_t* p = impl_->out.data() + base;
                    for (int c = 1; c < kSegClasses; ++c) if (p[c] > p[best]) best = c;
                }
                small.at<uint8_t>(y, x) = (uint8_t)best;
            }
        const double k = double(OW) / NW;
        cv::Rect crop((int)std::floor(px * k), (int)std::floor(py * k),
                      std::max(1, (int)std::ceil(rw * k)), std::max(1, (int)std::ceil(rh * k)));
        crop &= cv::Rect(0, 0, OW, OH);
        cv::Mat lab;
        cv::resize(small(crop), lab, bgr.size(), 0, 0, cv::INTER_NEAREST);
        return lab;
    }
    std::vector<cv::Mat> sc;
    if (!runNet(*impl_, bgr, sc, last_ms_)) return {};
    cv::Mat lab = argmaxPlanes(sc);
    if (scores) *scores = std::move(sc);
    return lab;
}

/**
 * segmentTiled
 *
 * @ brief Performs semantic segmentation using overlapping image tiles.
 *
 * @ param[in] bgr Input image in BGR format.
 * @ param[in] tile Tile dimensions used for individual inference operations.
 * @ param[out] scores Optional pointer to receive the accumulated per-class
 *                    segmentation score maps.
 *
 * @ details
 * Divides the input image into overlapping tiles to perform segmentation
 * on images larger than the network input resolution.
 *
 * Uses a tile step equal to 75% of the configured tile size, providing
 * approximately 25% overlap between neighbouring tiles.
 *
 * Each tile is processed independently using runNet().
 *
 * To reduce visible seams between neighbouring predictions:
 * - Generates a two-dimensional tent-shaped blending weight.
 * - Gives greater importance to predictions near tile centres.
 * - Accumulates weighted class scores across overlapping regions.
 * - Normalizes the accumulated scores using the corresponding weight sum.
 *
 * Generates the final semantic label map using argmaxPlanes().
 *
 * Updates last_ms_ with the accumulated inference execution time across
 * all processed tiles.
 *
 * @ note The reported execution time is the sum of individual tile
 *       inference times and does not represent total wall-clock duration.
 *
 * @ return cv::Mat Full-resolution semantic label map.
 *         Returns an empty matrix if inference fails for any tile.
 */

cv::Mat SceneSegmenter::segmentTiled(const cv::Mat& bgr, int tile, std::vector<cv::Mat>* scores) {
    const int step = std::max(16, tile * 3 / 4);          // 25% overlap
    std::vector<cv::Mat> acc(kSegClasses), sc;
    for (auto& a : acc) a = cv::Mat::zeros(bgr.size(), CV_32F);
    cv::Mat wsum = cv::Mat::zeros(bgr.size(), CV_32F);

    // weight: tent window so tile centres dominate (no seams)
    cv::Mat w1(1, tile, CV_32F);
    for (int i = 0; i < tile; ++i) w1.at<float>(i) = 1.0f - std::abs((i + 0.5f) / tile * 2.0f - 1.0f) + 0.05f;
    cv::Mat wt = w1.t() * w1;

    std::vector<int> xs, ys;
    for (int x = 0;; x += step) { xs.push_back(std::min(x, std::max(0, bgr.cols - tile))); if (x + tile >= bgr.cols) break; }
    for (int y = 0;; y += step) { ys.push_back(std::min(y, std::max(0, bgr.rows - tile))); if (y + tile >= bgr.rows) break; }
    double ms_sum = 0, ms;
    for (int y : ys)
        for (int x : xs) {
            cv::Rect r(x, y, std::min(tile, bgr.cols - x), std::min(tile, bgr.rows - y));
            if (!runNet(*impl_, bgr(r), sc, ms)) return {};
            ms_sum += ms;
            cv::Mat w = wt(cv::Rect(0, 0, r.width, r.height));
            for (int c = 0; c < kSegClasses; ++c) acc[c](r) += sc[c].mul(w);
            wsum(r) += w;
        }
    for (auto& a : acc) a /= wsum;
    last_ms_ = ms_sum;
    cv::Mat lab = argmaxPlanes(acc);
    if (scores) *scores = std::move(acc);
    return lab;
}

/**
 * colorizeLabels
 *
 * @ brief Converts a semantic label map into a three-channel color image.
 *
 * @ param[in] labels Single-channel semantic segmentation label map.
 *
 * @ details
 * Iterates through the label map and replaces each class index with
 * its corresponding BGR color from the kSegColors lookup table.
 *
 * Class indices exceeding the supported range are clamped to the
 * last available segmentation class.
 *
 * @ return cv::Mat Three-channel BGR visualization of the semantic labels.
 */

cv::Mat colorizeLabels(const cv::Mat& labels) {
    cv::Mat out(labels.size(), CV_8UC3);
    for (int y = 0; y < labels.rows; ++y) {
        const uint8_t* s = labels.ptr<uint8_t>(y);
        cv::Vec3b* d = out.ptr<cv::Vec3b>(y);
        for (int x = 0; x < labels.cols; ++x) d[x] = kSegColors[std::min<int>(s[x], kSegClasses - 1)];
    }
    return out;
}

/**
 * overlayLabels
 *
 * @ brief Blends a colorized semantic segmentation map with the original image.
 *
 * @ param[in] bgr Original input image in BGR format.
 * @ param[in] labels Single-channel semantic segmentation label map.
 * @ param[in] alpha Blending weight applied to the colorized segmentation map.
 *
 * @ details
 * Converts the semantic label map into a color image using colorizeLabels().
 *
 * Blends the original image and the colorized segmentation map using
 * OpenCV addWeighted():
 *
 * - Original image weight: 1.0 - alpha.
 * - Segmentation overlay weight: alpha.
 *
 * This produces a visualization that preserves the original scene while
 * displaying semantic class information.
 *
 * @ return cv::Mat Blended BGR image containing the semantic segmentation overlay.
 */

cv::Mat overlayLabels(const cv::Mat& bgr, const cv::Mat& labels, double alpha) {
    cv::Mat out;
    cv::addWeighted(bgr, 1.0 - alpha, colorizeLabels(labels), alpha, 0, out);
    return out;
}

} // namespace geonav
