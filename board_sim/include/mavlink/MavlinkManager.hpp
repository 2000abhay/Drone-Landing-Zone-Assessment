#pragma once
// MAVLink 2 transport for the landing-zone pipeline (same design as
// sample_code/visual_based_navigation/include/mavlink/MavlinkManager.hpp):
// asynchronous TX/RX threads, UDP to a ground computer, optional UART.
//
// TX: HEARTBEAT 1 Hz; LANDING_TARGET + NAMED_VALUE_FLOAT/INT at telemetry_hz;
//     STATUSTEXT on landing-state changes.
// RX: COMMAND_LONG application commands (acknowledged, queued), and vehicle
//     state for metric output: GLOBAL_POSITION_INT / DISTANCE_SENSOR
//     (altitude), ATTITUDE (yaw).
#include "landing_telemetry.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

namespace landing {

struct MavlinkConfig {
    // UDP: the board sends to the computer and listens on udp_local_port.
    bool enable_udp = true;
    std::string udp_remote_ip = "192.168.1.76";
    uint16_t udp_remote_port = 14550;
    uint16_t udp_local_port = 14551;

    // UART stays disabled until the physical connection is made.
    bool enable_uart = false;
    std::string uart_device = "/dev/ttymxc1";
    int uart_baud = 115200;

    uint8_t system_id = 191;
    uint8_t component_id = 191;
    unsigned telemetry_hz = 10;
};

// Application commands carried in COMMAND_LONG (no flight-control effect by
// themselves; the application decides what to do after popping them).
enum class MavlinkAppCommand : uint16_t {
    APP_START = 0,       // MAV_CMD_USER_1 (31010): enable landing guidance
    APP_STOP = 1,        // MAV_CMD_USER_2 (31011): pause guidance (state HOLD)
    SELECT_TARGET = 2,   // MAV_CMD_USER_3 (31012): param1 = track id, 0 = auto
    ABORT_LANDING = 3,   // MAV_CMD_USER_4 (31013): force ABORT until APP_START
    RESET_TRACKER = 4,   // MAV_CMD_USER_5 (31014): drop all tracks / target
    APP_PING = 5         // 31015 (app-private; MAVLink has no MAV_CMD_USER_6)
};
const char *toString(MavlinkAppCommand c);

struct MavlinkCommand {
    MavlinkAppCommand id = MavlinkAppCommand::APP_PING;
    std::array<float, 7> params{};
    uint8_t source_system = 0;
    uint8_t source_component = 0;
};

// Vehicle state received over MAVLink (valid flags + age).
struct MavlinkVehicleState {
    bool altitude_valid = false;
    double altitude_m = 0.0;
    std::string altitude_source;
    std::chrono::steady_clock::time_point altitude_time{};
    bool yaw_valid = false;
    double yaw_deg = 0.0;
    std::chrono::steady_clock::time_point yaw_time{};
};

class MavlinkManager {
public:
    MavlinkManager() = default;
    ~MavlinkManager();
    MavlinkManager(const MavlinkManager &) = delete;
    MavlinkManager &operator=(const MavlinkManager &) = delete;

    bool start(const MavlinkConfig &config, std::string &error);
    void stop();
    bool running() const { return running_.load(); }
    const MavlinkConfig &config() const { return config_; }

    void publish(const LandingTelemetry &telemetry);
    void sendStatusText(const std::string &text, uint8_t severity /* MAV_SEVERITY */);
    bool tryPopCommand(MavlinkCommand &command);
    // Latest vehicle state no older than max_age.
    bool vehicleState(MavlinkVehicleState &out, std::chrono::milliseconds max_age) const;

    uint64_t packetsSent() const { return packets_sent_.load(); }
    uint64_t packetsReceived() const { return packets_received_.load(); }

private:
    void txLoop();
    void rxLoop();
    void sendTelemetry(const LandingTelemetry &telemetry);
    void sendHeartbeat();
    void sendToAll(const void *message);
    void sendMessage(const void *message, int channel);
    void handleMessage(const void *message, int source_channel);
    bool openUdp(std::string &error);
    bool openUart(std::string &error);
    void closeTransports();

    MavlinkConfig config_;
    std::atomic<bool> running_{false};
    int udp_fd_ = -1;
    int uart_fd_ = -1;
    std::thread tx_thread_;
    std::thread rx_thread_;

    std::mutex telemetry_mutex_;
    LandingTelemetry latest_{};
    bool have_telemetry_ = false;

    std::mutex command_mutex_;
    std::deque<MavlinkCommand> commands_;

    mutable std::mutex vehicle_mutex_;
    MavlinkVehicleState vehicle_{};

    std::mutex send_mutex_;
    std::chrono::steady_clock::time_point start_time_{};
    std::atomic<uint64_t> packets_sent_{0};
    std::atomic<uint64_t> packets_received_{0};
};

} // namespace landing
