// Drone landing-zone assessment on the Hailo-8:
//   scene segmentation + Helipad/Landable detector
//   -> landing_zone_fusion -> landing_zone_assessment -> landing_zone_tracker
//   -> landing_telemetry -> MAVLink (UDP / UART) + annotated video + CSV logs
#include "landing_detector.hpp"
#include "landing_overlay.hpp"
#include "landing_telemetry.hpp"
#include "landing_zone_assessment.hpp"
#include "landing_zone_fusion.hpp"
#include "landing_zone_tracker.hpp"
#include "mavlink/MavlinkManager.hpp"
#include "scene_seg.hpp"

#include <hailo/hailort.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace geonav;
using namespace hailort;

namespace {
std::atomic<bool> g_stop{false};
void onSignal(int) { g_stop = true; }
}

// ======================================================================
// Command line
// ======================================================================
struct Options {
    std::string hef, det_hef, image, camera, video, out = "output";
    // network video in (Gazebo simulation): RTP/H.264 on a UDP port, or a full
    // GStreamer pipeline ending in appsink
    int stream_port = 0;
    std::string gst_in;
    std::string stream_codec = "jpeg";    // jpeg (RTP/JPEG, pt 26) or h264 (RTP/H.264, pt 96)
    std::string gst_decoder = "avdec_h264";   // H.264 decoder element (this board has none)
    // annotated overlay out to the ground computer (RTP/JPEG over UDP)
    std::string view_out;                 // host:port
    bool merge_pad_parts = false;         // join touching Helipad boxes (cross-shaped pads)
    std::string gst_out;                  // full pipeline starting with appsrc
    int max_frames = 0;
    float det_thresh = 0.25f;
    int width = 1280, height = 720;
    double hfov_deg = 70.0;
    double alt_m = -1.0;          // fixed altitude (no MAVLink / truth)
    std::string truth_csv;        // per-frame alt_m / yaw_deg (simulation)
    bool realtime = false;        // pace a video file at its own fps
    bool headless = false;        // camera mode without imshow
    bool record = false;          // camera mode: also write an .avi
    bool mavlink = false;
    landing::MavlinkConfig mav;
};

static void printUsage(const char *program)
{
    std::cout
        << "Usage:\n"
        << "  " << program << " --hef seg.hef --det-hef det.hef --video in.avi --out dir [options]\n"
        << "  " << program << " --hef seg.hef --det-hef det.hef --image in.jpg --out dir [options]\n"
        << "  " << program << " --hef seg.hef --det-hef det.hef --camera /dev/video4 [--width 1280 --height 720]"
        << " [--headless] [--record]\n\n"
        << "Landing options:\n"
        << "  " << program << " --hef seg.hef --det-hef det.hef --stream 5600 [--view-out 192.168.1.76:5601]"
        << "   (RTP video from the Gazebo simulation)\n\n"
        << "  --stream PORT         receive RTP video on UDP PORT\n"
        << "  --stream-codec C      jpeg (RTP/JPEG, payload 26, default) or h264 (payload 96)\n"
        << "  --gst-decoder NAME    H.264 decoder element for --stream-codec h264 (default avdec_h264)\n"
        << "  --gst-in PIPELINE     any GStreamer pipeline ending in appsink (instead of --stream)\n"
        << "  --view-out HOST:PORT  send the annotated overlay as RTP/JPEG to HOST:PORT\n"
        << "  --gst-out PIPELINE    custom output pipeline starting with appsrc (instead of --view-out)\n"
        << "  --det-thresh 0.25     detector score threshold (a lower value also lowers the fusion floor)\n"
        << "  --merge-pad-parts     join touching Helipad boxes into one pad (cross-shaped markings)\n"
        << "  --max-frames N        stop after N frames (video)\n"
        << "  --hfov 70             camera horizontal field of view (deg)\n"
        << "  --alt M               fixed altitude above ground (m) when no other source\n"
        << "  --truth file.csv      per-frame altitude/yaw (columns alt_m, yaw_deg; simulation)\n"
        << "  --realtime            process a video at its own frame rate (telemetry timing)\n"
        << "MAVLink (altitude/yaw from the vehicle override --truth/--alt when received):\n"
        << "  --mavlink [--mavlink-ip 192.168.1.76] [--mavlink-port 14550] [--mavlink-local-port 14551]\n"
        << "  [--mavlink-uart] [--mavlink-device /dev/ttymxc1] [--mavlink-baud 115200] [--mavlink-hz 10]\n"
        << "Outputs (video): <out>/landing_result.avi, <out>/landing_telemetry.csv, <out>/landing_tracks.csv\n";
}

static bool parseArgs(int argc, char **argv, Options &o)
{
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](void) -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char *v = nullptr;
        if (a == "--hef" && (v = next())) o.hef = v;
        else if (a == "--det-hef" && (v = next())) o.det_hef = v;
        else if (a == "--image" && (v = next())) o.image = v;
        else if (a == "--camera" && (v = next())) o.camera = v;
        else if (a == "--video" && (v = next())) o.video = v;
        else if (a == "--out" && (v = next())) o.out = v;
        else if (a == "--max-frames" && (v = next())) o.max_frames = std::stoi(v);
        else if (a == "--det-thresh" && (v = next())) o.det_thresh = std::stof(v);
        else if (a == "--width" && (v = next())) o.width = std::stoi(v);
        else if (a == "--height" && (v = next())) o.height = std::stoi(v);
        else if (a == "--hfov" && (v = next())) o.hfov_deg = std::stod(v);
        else if (a == "--alt" && (v = next())) o.alt_m = std::stod(v);
        else if (a == "--truth" && (v = next())) o.truth_csv = v;
        else if (a == "--stream" && (v = next())) o.stream_port = std::stoi(v);
        else if (a == "--gst-in" && (v = next())) o.gst_in = v;
        else if (a == "--gst-decoder" && (v = next())) o.gst_decoder = v;
        else if (a == "--stream-codec" && (v = next())) o.stream_codec = v;
        else if (a == "--merge-pad-parts") o.merge_pad_parts = true;
        else if (a == "--view-out" && (v = next())) o.view_out = v;
        else if (a == "--gst-out" && (v = next())) o.gst_out = v;
        else if (a == "--realtime") o.realtime = true;
        else if (a == "--headless") o.headless = true;
        else if (a == "--record") o.record = true;
        else if (a == "--mavlink") o.mavlink = true;
        else if (a == "--mavlink-ip" && (v = next())) o.mav.udp_remote_ip = v;
        else if (a == "--mavlink-port" && (v = next())) o.mav.udp_remote_port = static_cast<uint16_t>(std::stoi(v));
        else if (a == "--mavlink-local-port" && (v = next())) o.mav.udp_local_port = static_cast<uint16_t>(std::stoi(v));
        else if (a == "--mavlink-uart") o.mav.enable_uart = true;
        else if (a == "--mavlink-device" && (v = next())) o.mav.uart_device = v;
        else if (a == "--mavlink-baud" && (v = next())) o.mav.uart_baud = std::stoi(v);
        else if (a == "--mavlink-hz" && (v = next())) o.mav.telemetry_hz = static_cast<unsigned>(std::stoi(v));
        else return false;
    }
    if (o.stream_port > 0 && o.gst_in.empty()) {
        const bool h264 = o.stream_codec == "h264";
        o.gst_in = "udpsrc port=" + std::to_string(o.stream_port) + " caps=\"application/x-rtp,media=video," +
                   (h264 ? "encoding-name=H264,payload=96" : "encoding-name=JPEG,payload=26") +
                   ",clock-rate=90000\" ! rtpjitterbuffer latency=50 drop-on-latency=true ! " +
                   (h264 ? "rtph264depay ! h264parse ! " + o.gst_decoder : std::string("rtpjpegdepay ! jpegdec")) +
                   " ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false";
    }
    if (!o.view_out.empty() && o.gst_out.empty()) {
        const auto colon = o.view_out.rfind(':');
        if (colon == std::string::npos) return false;
        o.gst_out = "appsrc ! videoconvert ! video/x-raw,format=I420 ! jpegenc quality=75 ! rtpjpegpay pt=26 ! "
                    "udpsink host=" + o.view_out.substr(0, colon) + " port=" + o.view_out.substr(colon + 1) +
                    " sync=false async=false";
    }
    const int modes = !o.image.empty() + !o.camera.empty() + !o.video.empty() + !o.gst_in.empty();
    return !o.hef.empty() && modes == 1;
}

// ======================================================================
// Per-frame altitude / yaw from a simulation truth CSV (header with alt_m
// and/or yaw_deg columns; row order = frame index)
// ======================================================================
class TruthTable {
public:
    bool load(const std::string &path, std::string &err)
    {
        std::ifstream f(path);
        if (!f) { err = "cannot open " + path; return false; }
        std::string line;
        if (!std::getline(f, line)) { err = "empty " + path; return false; }
        const auto header = split(line);
        int ia = -1, iy = -1;
        for (int i = 0; i < static_cast<int>(header.size()); ++i) {
            if (header[i] == "alt_m") ia = i;
            if (header[i] == "yaw_deg") iy = i;
        }
        if (ia < 0 && iy < 0) { err = "no alt_m / yaw_deg column in " + path; return false; }
        while (std::getline(f, line)) {
            const auto cols = split(line);
            Row r;
            if (ia >= 0 && ia < static_cast<int>(cols.size())) { r.alt = std::stod(cols[ia]); r.has_alt = true; }
            if (iy >= 0 && iy < static_cast<int>(cols.size())) { r.yaw = std::stod(cols[iy]); r.has_yaw = true; }
            rows_.push_back(r);
        }
        return !rows_.empty();
    }
    bool get(size_t frame, landing::VehicleState &vs) const
    {
        if (frame >= rows_.size()) return false;
        const Row &r = rows_[frame];
        if (r.has_alt) { vs.altitude_valid = true; vs.altitude_m = r.alt; vs.altitude_source = "truth_csv"; }
        if (r.has_yaw) { vs.yaw_valid = true; vs.yaw_deg = r.yaw; }
        return r.has_alt || r.has_yaw;
    }
    size_t size() const { return rows_.size(); }

private:
    struct Row { bool has_alt = false, has_yaw = false; double alt = 0, yaw = 0; };
    static std::vector<std::string> split(const std::string &s)
    {
        std::vector<std::string> out;
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ',')) out.push_back(tok);
        return out;
    }
    std::vector<Row> rows_;
};

// ======================================================================
// Landing pipeline: one call per frame
// ======================================================================
class LandingPipeline {
public:
    struct Result {
        cv::Mat labels, annotated;
        std::vector<landing::Detection> detections;
        landing::FusionResult fusion;
        landing::LandingTelemetry telemetry;
    };

    LandingPipeline(SceneSegmenter &seg, landing::LandingDetector *det, const Options &opt,
                    landing::MavlinkManager *mav)
        : seg_(seg), det_(det), opt_(opt), mav_(mav), fusion_(fusionConfig(opt)) {}

    static landing::FusionConfig fusionConfig(const Options &opt)
    {
        landing::FusionConfig c;
        c.min_detection_score = std::min(c.min_detection_score, opt.det_thresh);
        c.merge_pad_parts = opt.merge_pad_parts;
        return c;
    }

    bool loadTruth(std::string &err)
    {
        if (opt_.truth_csv.empty()) return true;
        if (!truth_.load(opt_.truth_csv, err)) return false;
        std::cout << "[INFO] Truth file: " << opt_.truth_csv << " (" << truth_.size() << " rows)\n";
        return true;
    }

    landing::VehicleState vehicleState(uint32_t frame) const
    {
        landing::VehicleState vs;
        if (opt_.alt_m > 0) { vs.altitude_valid = true; vs.altitude_m = opt_.alt_m; vs.altitude_source = "fixed"; }
        truth_.get(frame, vs);
        landing::MavlinkVehicleState mv;
        if (mav_ && mav_->running() && mav_->vehicleState(mv, std::chrono::milliseconds(1000))) {
            if (mv.altitude_valid) { vs.altitude_valid = true; vs.altitude_m = mv.altitude_m; vs.altitude_source = mv.altitude_source; }
            if (mv.yaw_valid) { vs.yaw_valid = true; vs.yaw_deg = mv.yaw_deg; }
        }
        return vs;
    }

    // Operator commands from MAVLink.
    void handleCommands()
    {
        if (!mav_ || !mav_->running()) return;
        landing::MavlinkCommand c;
        while (mav_->tryPopCommand(c)) {
            std::printf("[MAVLINK] command %s p1=%.2f from sys=%u comp=%u\n", landing::toString(c.id),
                        c.params[0], c.source_system, c.source_component);
            switch (c.id) {
                case landing::MavlinkAppCommand::APP_START: paused_ = false; abort_ = false; break;
                case landing::MavlinkAppCommand::APP_STOP: paused_ = true; break;
                case landing::MavlinkAppCommand::SELECT_TARGET:
                    tracker_.forceTarget(static_cast<int>(std::lround(c.params[0]))); break;
                case landing::MavlinkAppCommand::ABORT_LANDING: abort_ = true; break;
                case landing::MavlinkAppCommand::RESET_TRACKER: tracker_.reset(); telemetry_gen_.reset(); break;
                case landing::MavlinkAppCommand::APP_PING: mav_->sendStatusText("LZ pong", 6 /*INFO*/); break;
            }
        }
    }

    Result process(const cv::Mat &frame, uint32_t index, double time_s)
    {
        Result r;
        handleCommands();
        const auto t0 = std::chrono::steady_clock::now();
        r.labels = seg_.segment(frame);
        if (r.labels.empty()) throw std::runtime_error("segmentation failed");
        double det_ms = 0.0;
        if (det_ && det_->isOpen()) r.detections = det_->detect(frame, opt_.det_thresh, det_ms);
        const auto t1 = std::chrono::steady_clock::now();

        landing::CameraModel cam;
        cam.width = frame.cols;
        cam.height = frame.rows;
        cam.hfov_deg = opt_.hfov_deg;
        telemetry_gen_.setCamera(cam);
        const landing::VehicleState vs = vehicleState(index);
        const double gsd = vs.altitude_valid ? cam.gsd(vs.altitude_m) : 0.0;

        r.fusion = fusion_.fuse(r.labels, r.detections, gsd, frame);
        assessor_.assess(r.fusion.candidates, gsd);
        tracker_.update(r.fusion.candidates, frame.size());
        const landing::LandingTrack *target = tracker_.selectTarget();
        r.telemetry = telemetry_gen_.update(index, time_s, target, tracker_,
                                            static_cast<int>(r.fusion.candidates.size()), vs, paused_, abort_);
        const auto t2 = std::chrono::steady_clock::now();
        r.telemetry.seg_ms = seg_.lastInferMs();
        r.telemetry.det_ms = det_ms;
        r.telemetry.post_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const double frame_ms = std::chrono::duration<double, std::milli>(t2 - t0).count() + last_render_ms_;
        fps_ema_ = fps_ema_ <= 0 ? 1000.0 / frame_ms : 0.9 * fps_ema_ + 0.1 * 1000.0 / frame_ms;
        r.telemetry.fps = fps_ema_;

        std::string change;
        if (telemetry_gen_.popStateChange(change)) {
            std::printf("[STATE] frame %u: %s | %s\n", index, change.c_str(), r.telemetry.statusLine().c_str());
            if (mav_ && mav_->running())
                mav_->sendStatusText(change, r.telemetry.state == landing::LandingState::ABORT ? 4 /*WARNING*/ : 6 /*INFO*/);
        }
        if (mav_ && mav_->running()) mav_->publish(r.telemetry);

        landing::OverlayInfo info;
        if (mav_ && mav_->running()) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "MAVLink UDP -> %s:%u  tx %llu  rx %llu%s",
                          mav_->config().udp_remote_ip.c_str(), mav_->config().udp_remote_port,
                          static_cast<unsigned long long>(mav_->packetsSent()),
                          static_cast<unsigned long long>(mav_->packetsReceived()),
                          paused_ ? "  [PAUSED]" : abort_ ? "  [ABORT CMD]" : "");
            info.link_text = buf;
        } else {
            info.link_text = "MAVLink off";
        }
        info.source_text = source_text_ + "  alt src: " + vs.altitude_source;
        r.annotated = landing::renderLandingOverlay(frame, r.labels, r.detections, r.fusion, tracker_.tracks(),
                                                    r.telemetry, cam, info);
        last_render_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
        return r;
    }

    const landing::LandingZoneTracker &tracker() const { return tracker_; }
    void setSourceText(const std::string &s) { source_text_ = s; }

private:
    SceneSegmenter &seg_;
    landing::LandingDetector *det_;
    const Options &opt_;
    landing::MavlinkManager *mav_;
    TruthTable truth_;
    landing::LandingZoneFusion fusion_;
    landing::LandingZoneAssessor assessor_;
    landing::LandingZoneTracker tracker_;
    landing::LandingTelemetryGenerator telemetry_gen_;
    bool paused_ = false, abort_ = false;
    double fps_ema_ = 0.0, last_render_ms_ = 0.0;
    std::string source_text_;
};

// ======================================================================
// CSV logs
// ======================================================================
static void writeTelemetryHeader(std::FILE *f)
{
    std::fprintf(f, "frame,time_s,alt_m,yaw_deg,state,target_id,target_src,safety,reasons,score,coasting,"
                    "dx_px,dy_px,angle_x_deg,angle_y_deg,fwd_m,right_m,dist_m,bearing_deg,north_m,east_m,"
                    "clear_m,aligned,vx_mps,vy_mps,vz_mps,n_det,n_cand,n_tracks,n_confirmed,seg_ms,det_ms,post_ms\n");
}

static void writeTelemetryRow(std::FILE *f, const LandingPipeline::Result &r)
{
    const auto &t = r.telemetry;
    std::fprintf(f, "%u,%.3f,%.2f,%.2f,%s,%d,%s,%s,%s,%.3f,%d,%.1f,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f,%.3f,%.3f,"
                    "%.2f,%d,%.2f,%.2f,%.2f,%zu,%d,%d,%d,%.1f,%.1f,%.1f\n",
                 t.frame, t.time_s, t.altitude_valid ? t.altitude_m : -1.0, t.yaw_valid ? t.yaw_deg : -1.0,
                 landing::toString(t.state), t.target_valid ? t.target_id : 0,
                 t.target_valid ? landing::toString(t.target_source) : "",
                 t.target_valid ? landing::toString(t.target_status) : "",
                 t.target_valid ? landing::reasonsToString(t.target_reasons).c_str() : "", t.target_score,
                 t.target_coasting ? 1 : 0, t.dx_px, t.dy_px, t.angle_x_rad * 180 / M_PI, t.angle_y_rad * 180 / M_PI,
                 t.forward_m, t.right_m, t.horizontal_m, t.bearing_deg, t.north_m, t.east_m, t.clear_radius_m,
                 t.aligned ? 1 : 0, t.vx_mps, t.vy_mps, t.vz_mps, r.detections.size(), t.n_candidates, t.n_tracks,
                 t.n_confirmed, t.seg_ms, t.det_ms, t.post_ms);
}

static void writeTracks(std::FILE *f, uint32_t frame, const landing::LandingZoneTracker &tracker, int target_id)
{
    for (const auto &t : tracker.tracks())
        std::fprintf(f, "%u,%d,%d,%s,%d,%d,%.1f,%.1f,%.1f,%.1f,%.3f,%.3f,%s,%s\n", frame, t.id,
                     t.id == target_id ? 1 : 0, landing::toString(t.source), t.confirmed ? 1 : 0, t.matched ? 1 : 0,
                     t.center.x, t.center.y, t.box.width, t.box.height, t.score_ema, t.last.det_score,
                     landing::toString(t.last.status), landing::reasonsToString(t.last.reasons).c_str());
}

// ======================================================================
// Legacy segmentation-only helpers (image mode outputs)
// ======================================================================
static void printClassStatistics(const cv::Mat &labels)
{
    static const std::array<const char *, 12> names = {
        "background",
        "person",
        "bike",
        "car",
        "drone",
        "boat",
        "animal",
        "obstacle",
        "construction",
        "vegetation",
        "road",
        "sky"};

    std::array<uint64_t, 12> counts = {};
    const uint64_t total = labels.total();

    for (int y = 0; y < labels.rows; ++y)
    {
        const uint8_t *row = labels.ptr<uint8_t>(y);

        for (int x = 0; x < labels.cols; ++x)
        {
            if (row[x] < counts.size())
                counts[row[x]]++;
        }
    }

    std::cout << "\n------ SEGMENTATION CLASS STATISTICS ------\n";

    for (size_t i = 0; i < counts.size(); ++i)
    {
        const double percentage =
            100.0 * counts[i] / total;

        std::cout << std::setw(2) << i
                  << " | " << std::setw(14) << std::left << names[i]
                  << " | " << std::setw(10) << std::right << counts[i]
                  << " | " << std::fixed << std::setprecision(2)
                  << percentage << "%\n";
    }

    std::cout << "-------------------------------------------\n";
}

struct LandingRegion
{
    int id;
    int area;
    cv::Rect boundingBox;
    cv::Point2d centroid;
};

static void generateLandingMasks(
    const cv::Mat &labels,
    cv::Mat &candidateMask,
    cv::Mat &blockedMask,
    cv::Mat &unknownMask)
{
    candidateMask = cv::Mat::zeros(labels.size(), CV_8UC1);
    blockedMask = cv::Mat::zeros(labels.size(), CV_8UC1);
    unknownMask = cv::Mat::zeros(labels.size(), CV_8UC1);

    for (int y = 0; y < labels.rows; ++y)
    {
        const uint8_t *src = labels.ptr<uint8_t>(y);

        uint8_t *candidate = candidateMask.ptr<uint8_t>(y);
        uint8_t *blocked = blockedMask.ptr<uint8_t>(y);
        uint8_t *unknown = unknownMask.ptr<uint8_t>(y);

        for (int x = 0; x < labels.cols; ++x)
        {
            const uint8_t classId = src[x];

            if (classId == 10)
            {
                candidate[x] = 255;
            }
            else if (classId >= 1 && classId <= 8)
            {
                blocked[x] = 255;
            }
            else
            {
                unknown[x] = 255;
            }
        }
    }
}

static std::vector<LandingRegion> analyzeCandidateRegions(
    const cv::Mat &candidateMask,
    cv::Mat &visualization)
{
    cv::Mat componentLabels;
    cv::Mat stats;
    cv::Mat centroids;

    const int count = cv::connectedComponentsWithStats(
        candidateMask,
        componentLabels,
        stats,
        centroids,
        8,
        CV_32S);

    std::vector<LandingRegion> regions;

    visualization = cv::Mat::zeros(
        candidateMask.size(), CV_8UC3);

    visualization.setTo(
        cv::Scalar(0, 255, 0), candidateMask);

    std::cout << "\n------ LANDING CANDIDATE REGIONS ------\n";

    for (int i = 1; i < count; ++i)
    {
        LandingRegion region;

        region.id = i;
        region.area = stats.at<int>(
            i, cv::CC_STAT_AREA);

        region.boundingBox = cv::Rect(
            stats.at<int>(i, cv::CC_STAT_LEFT),
            stats.at<int>(i, cv::CC_STAT_TOP),
            stats.at<int>(i, cv::CC_STAT_WIDTH),
            stats.at<int>(i, cv::CC_STAT_HEIGHT));

        region.centroid = cv::Point2d(
            centroids.at<double>(i, 0),
            centroids.at<double>(i, 1));

        regions.push_back(region);

        cv::rectangle(
            visualization,
            region.boundingBox,
            cv::Scalar(255, 0, 0),
            2);

        cv::circle(
            visualization,
            region.centroid,
            5,
            cv::Scalar(0, 0, 255),
            -1);

        std::cout
            << "Region: " << region.id
            << " | Area: " << region.area
            << " pixels | Bounding box: "
            << region.boundingBox.width << "x"
            << region.boundingBox.height
            << " | Centroid: ("
            << region.centroid.x << ", "
            << region.centroid.y << ")\n";
    }

    std::cout
        << "Total candidate regions: "
        << regions.size() << '\n';

    std::cout << "---------------------------------------\n";

    return regions;
}

static cv::Mat filterCandidateMask(
    const cv::Mat &candidateMask,
    int minArea = 2000,
    int closingKernelSize = 5)
{
    cv::Mat closedMask;

    cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(closingKernelSize, closingKernelSize));

    cv::morphologyEx(
        candidateMask,
        closedMask,
        cv::MORPH_CLOSE,
        kernel);

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;

    const int count = cv::connectedComponentsWithStats(
        closedMask,
        labels,
        stats,
        centroids,
        8,
        CV_32S);

    cv::Mat filtered = cv::Mat::zeros(
        candidateMask.size(), CV_8UC1);

    const int width = candidateMask.cols;
    const int height = candidateMask.rows;

    std::cout << "\n------ FILTERED CANDIDATES ------\n";

    for (int i = 1; i < count; ++i)
    {
        const int area = stats.at<int>(
            i, cv::CC_STAT_AREA);

        const int x = stats.at<int>(
            i, cv::CC_STAT_LEFT);

        const int y = stats.at<int>(
            i, cv::CC_STAT_TOP);

        const int w = stats.at<int>(
            i, cv::CC_STAT_WIDTH);

        const int h = stats.at<int>(
            i, cv::CC_STAT_HEIGHT);

        if (area < minArea)
            continue;

        const bool touchesBoundary =
            (x == 0 || y == 0 ||
             x + w >= width ||
             y + h >= height);

        if (touchesBoundary)
        {
            std::cout << "Rejected boundary component: "
                      << i << ", area=" << area << '\n';
            continue;
        }

        filtered.setTo(255, labels == i);

        std::cout << "Accepted component: " << i
                  << ", area=" << area
                  << ", bbox=" << w << "x" << h
                  << ", centroid=("
                  << centroids.at<double>(i, 0)
                  << ", "
                  << centroids.at<double>(i, 1)
                  << ")\n";
    }

    std::cout << "--------------------------------\n";

    return filtered;
}

// ======================================================================
// Modes
// ======================================================================
static int runVideoFile(const Options &opt, LandingPipeline &pipe)
{
    cv::VideoCapture cap(opt.video);
    if (!cap.isOpened()) {
        std::cerr << "[ERROR] Cannot open video: " << opt.video << '\n';
        return 1;
    }
    const double fps = cap.get(cv::CAP_PROP_FPS) > 0 ? cap.get(cv::CAP_PROP_FPS) : 10.0;
    const int total = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    std::cout << "[INFO] Video: " << opt.video << " | " << cap.get(cv::CAP_PROP_FRAME_WIDTH) << "x"
              << cap.get(cv::CAP_PROP_FRAME_HEIGHT) << " @ " << fps << " fps | " << total << " frames\n";
    pipe.setSourceText(std::filesystem::path(opt.video).filename().string());

    const std::string out_video = opt.out + "/landing_result.avi";
    const std::string out_csv = opt.out + "/landing_telemetry.csv";
    const std::string out_tracks = opt.out + "/landing_tracks.csv";
    std::FILE *csv = std::fopen(out_csv.c_str(), "w");
    std::FILE *tcsv = std::fopen(out_tracks.c_str(), "w");
    if (!csv || !tcsv) {
        std::cerr << "[ERROR] Cannot write logs in " << opt.out << '\n';
        if (csv) std::fclose(csv);
        if (tcsv) std::fclose(tcsv);
        return 1;
    }
    writeTelemetryHeader(csv);
    std::fprintf(tcsv, "frame,track_id,is_target,source,confirmed,matched,cx,cy,w,h,score_ema,det_score,status,reasons\n");

    cv::VideoWriter writer;
    cv::Mat frame;
    uint32_t n = 0;
    std::map<std::string, int> state_frames;
    double seg_sum = 0, det_sum = 0, post_sum = 0;
    const auto t_start = std::chrono::steady_clock::now();
    while (!g_stop && (opt.max_frames <= 0 || static_cast<int>(n) < opt.max_frames) && cap.read(frame) &&
           !frame.empty()) {
        if (opt.realtime) {
            const auto due = t_start + std::chrono::duration<double>(n / fps);
            std::this_thread::sleep_until(due);
        }
        LandingPipeline::Result r = pipe.process(frame, n, n / fps);
        if (!writer.isOpened() &&
            !writer.open(out_video, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, r.annotated.size())) {
            std::cerr << "[ERROR] Cannot write " << out_video << '\n';
            break;
        }
        writer.write(r.annotated);
        writeTelemetryRow(csv, r);
        writeTracks(tcsv, n, pipe.tracker(), r.telemetry.target_valid ? r.telemetry.target_id : 0);
        ++state_frames[landing::toString(r.telemetry.state)];
        seg_sum += r.telemetry.seg_ms;
        det_sum += r.telemetry.det_ms;
        post_sum += r.telemetry.post_ms;
        ++n;
        if (n % 25 == 0)
            std::cout << "[INFO] " << n << "/" << total << "  " << r.telemetry.statusLine() << '\n' << std::flush;
    }
    std::fclose(csv);
    std::fclose(tcsv);
    writer.release();
    if (n == 0) {
        std::cerr << "[ERROR] No frames processed.\n";
        return 1;
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << std::fixed << std::setprecision(1) << "[RESULT] Frames: " << n << " in " << wall << " s ("
              << n / wall << " fps wall-clock incl. decode/render/encode)\n"
              << "[RESULT] Avg seg " << seg_sum / n << " ms | det " << det_sum / n << " ms | fusion+assess+track+telemetry "
              << post_sum / n << " ms\n[RESULT] Frames per landing state:";
    for (const auto &kv : state_frames) std::cout << ' ' << kv.first << '=' << kv.second;
    std::cout << "\n[RESULT] Saved: " << out_video << ", " << out_csv << ", " << out_tracks << '\n';
    return 0;
}

static int runImage(const Options &opt, SceneSegmenter &segmenter, LandingPipeline &pipe)
{
    cv::Mat image = cv::imread(opt.image, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "[ERROR] Cannot read image: " << opt.image << '\n';
        return 1;
    }
    std::cout << "[INFO] Image: " << image.cols << "x" << image.rows << '\n';
    pipe.setSourceText(std::filesystem::path(opt.image).filename().string());
    LandingPipeline::Result r = pipe.process(image, 0, 0.0);
    const cv::Mat &labels = r.labels;

    // legacy segmentation-only outputs
    cv::Mat candidateMask, blockedMask, unknownMask, regionVisualization;
    generateLandingMasks(labels, candidateMask, blockedMask, unknownMask);
    analyzeCandidateRegions(candidateMask, regionVisualization);
    cv::Mat filteredCandidateMask = filterCandidateMask(candidateMask, 2000, 5);
    printClassStatistics(labels);

    std::cout << "\n------ FUSED LANDING CANDIDATES ------\n";
    for (const auto &c : r.fusion.candidates)
        std::printf("%-9s det %.2f  centre (%.0f, %.0f)  clear %.0f px  score %.2f  %s  [%s]\n",
                    landing::toString(c.source), c.det_score, c.center.x, c.center.y, c.clear_radius_px, c.score,
                    landing::toString(c.status), landing::reasonsToString(c.reasons).c_str());
    std::cout << "[RESULT] " << r.telemetry.statusLine() << '\n';

    const bool ok = cv::imwrite(opt.out + "/filtered_candidates.png", filteredCandidateMask) &&
                    cv::imwrite(opt.out + "/candidate_mask.png", candidateMask) &&
                    cv::imwrite(opt.out + "/blocked_mask.png", blockedMask) &&
                    cv::imwrite(opt.out + "/unknown_mask.png", unknownMask) &&
                    cv::imwrite(opt.out + "/landing_regions.png", regionVisualization) &&
                    cv::imwrite(opt.out + "/class_ids.png", labels) &&
                    cv::imwrite(opt.out + "/segmentation.png", colorizeLabels(labels)) &&
                    cv::imwrite(opt.out + "/overlay.png", overlayLabels(image, labels)) &&
                    cv::imwrite(opt.out + "/landing_overlay.png", r.annotated);
    if (!ok) {
        std::cerr << "[ERROR] Failed to save output images in " << opt.out << '\n';
        return 1;
    }
    std::cout << "[RESULT] Seg " << segmenter.lastInferMs() << " ms | det " << r.telemetry.det_ms
              << " ms | detections " << r.detections.size() << "\n[RESULT] Saved results in: " << opt.out << '\n';
    return 0;
}

static int runCamera(const Options &opt, LandingPipeline &pipe)
{
    const bool network = !opt.gst_in.empty();
    cv::VideoCapture camera;
    if (network) {
        std::cout << "[INFO] GStreamer input: " << opt.gst_in << '\n';
        camera.open(opt.gst_in, cv::CAP_GSTREAMER);
    } else {
        camera.open(opt.camera, cv::CAP_V4L2);
    }
    if (!camera.isOpened()) {
        std::cerr << "[ERROR] Cannot open " << (network ? "stream: " + opt.gst_in : "camera: " + opt.camera) << '\n';
        return 1;
    }
    if (!network) {
        camera.set(cv::CAP_PROP_FRAME_WIDTH, opt.width);
        camera.set(cv::CAP_PROP_FRAME_HEIGHT, opt.height);
    }
    const std::string source = network ? (opt.stream_port > 0 ? "udp:" + std::to_string(opt.stream_port) : "gst") : opt.camera;
    pipe.setSourceText(source);
    std::cout << "[INFO] Video source started: " << source << (opt.headless ? " (headless)" : " | press q/ESC to exit")
              << '\n';
    cv::VideoWriter view;   // annotated overlay to the ground computer
    if (!opt.gst_out.empty()) std::cout << "[INFO] Overlay output: " << opt.gst_out << '\n';

    std::FILE *csv = std::fopen((opt.out + "/landing_telemetry.csv").c_str(), "w");
    if (csv) writeTelemetryHeader(csv);
    cv::VideoWriter writer;
    cv::Mat frame;
    uint32_t n = 0;
    const auto t_start = std::chrono::steady_clock::now();
    while (!g_stop) {
        if (!camera.read(frame) || frame.empty()) {
            if (!network) {
                std::cerr << "[WARNING] Camera frame unavailable.\n";
                break;
            }
            // a network stream stalls when the simulation pauses: keep waiting
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        LandingPipeline::Result r = pipe.process(frame, n, t);
        if (csv) writeTelemetryRow(csv, r);
        if (!opt.gst_out.empty()) {
            if (!view.isOpened() &&
                !view.open(opt.gst_out, cv::CAP_GSTREAMER, 0, 15.0, r.annotated.size(), true))
                std::cerr << "[WARNING] Cannot open overlay output pipeline\n";
            if (view.isOpened()) view.write(r.annotated);
        }
        if (opt.record) {
            if (!writer.isOpened())
                writer.open(opt.out + "/landing_live.avi", cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 10.0,
                            r.annotated.size());
            if (writer.isOpened()) writer.write(r.annotated);
        }
        if (n % 25 == 0) std::cout << "[INFO] " << r.telemetry.statusLine() << '\n' << std::flush;
        ++n;
        if (!opt.headless) {
            cv::imshow("Landing zone", r.annotated);
            const int key = cv::waitKey(1);
            if (key == 'q' || key == 27) break;
        }
    }
    if (csv) std::fclose(csv);
    writer.release();
    view.release();
    camera.release();
    if (!opt.headless) cv::destroyAllWindows();
    return 0;
}

int main(int argc, char **argv)
{
    Options opt;
    try {
        if (!parseArgs(argc, argv, opt)) {
            printUsage(argv[0]);
            return 1;
        }
    } catch (const std::exception &e) {
        std::cerr << "[ERROR] Bad argument: " << e.what() << '\n';
        printUsage(argv[0]);
        return 1;
    }
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);
    std::filesystem::create_directories(opt.out);

    // ONE VDevice for both models (a Hailo-8 can only be claimed by one
    // VDevice). It is intentionally never destroyed: HailoRT 4.24 segfaults in
    // ~VDevice() on this board, so process exit frees it.
    auto vdeviceResult = VDevice::create();
    if (!vdeviceResult) {
        std::cerr << "[ERROR] Hailo VDevice creation failed: " << vdeviceResult.status()
                  << " (is another process using the Hailo device?)\n";
        return 1;
    }
    VDevice *vdevice = vdeviceResult.release().release();

    SceneSegmenter segmenter;
    landing::LandingDetector detector;
    std::string error;
    std::cout << "[INFO] Loading HEF: " << opt.hef << '\n';
    if (!segmenter.open(*vdevice, opt.hef, error)) {
        std::cerr << "[ERROR] Hailo initialisation failed: " << error << '\n';
        return 1;
    }
    std::cout << "[INFO] Hailo segmentation model ready.\n";
    if (!opt.det_hef.empty()) {
        if (!detector.open(*vdevice, opt.det_hef, error)) {
            std::cerr << "[ERROR] Landing detector initialisation failed: " << error << '\n';
            return 1;
        }
    } else {
        std::cout << "[WARNING] --det-hef not supplied; segmentation-only landing zones.\n";
    }

    landing::MavlinkManager mavlink;
    if (opt.mavlink) {
        if (!mavlink.start(opt.mav, error)) {
            std::cerr << "[WARNING] MAVLink not started: " << error << '\n';
        } else {
            std::printf("[INFO] MAVLink started: UDP -> %s:%u, RX port %u%s, %u Hz\n", opt.mav.udp_remote_ip.c_str(),
                        opt.mav.udp_remote_port, opt.mav.udp_local_port,
                        opt.mav.enable_uart ? (", UART " + opt.mav.uart_device).c_str() : "", opt.mav.telemetry_hz);
            mavlink.sendStatusText("LZ assessment online", 6);
        }
    }

    LandingPipeline pipe(segmenter, opt.det_hef.empty() ? nullptr : &detector, opt, &mavlink);
    if (!pipe.loadTruth(error)) {
        std::cerr << "[ERROR] Truth file: " << error << '\n';
        return 1;
    }

    int rc = 0;
    try {
        if (!opt.video.empty()) rc = runVideoFile(opt, pipe);
        else if (!opt.image.empty()) rc = runImage(opt, segmenter, pipe);
        else rc = runCamera(opt, pipe);
    } catch (const std::exception &e) {
        std::cerr << "[ERROR] " << e.what() << '\n';
        rc = 1;
    }
    if (mavlink.running()) {
        mavlink.sendStatusText("LZ assessment stopped", 5);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));   // let the last packets out
    }
    mavlink.stop();
    return rc;
}
