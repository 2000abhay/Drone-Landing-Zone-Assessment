#include "mavlink/MavlinkManager.hpp"

#include <common/mavlink.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>

namespace landing {
namespace {
constexpr uint8_t kUdpChannel = MAVLINK_COMM_0;
constexpr uint8_t kUartChannel = MAVLINK_COMM_1;
// MAVLink defines only MAV_CMD_USER_1..5 (31010-31014). APP_PING uses the next
// ID in the same range; it is application-private, not part of the standard.
constexpr uint16_t kMavCmdAppPing = 31015;

speed_t baudConstant(int baud) {
    switch (baud) {
        case 9600: return B9600;
        case 19200: return B19200;
        case 38400: return B38400;
        case 57600: return B57600;
        case 115200: return B115200;
#ifdef B230400
        case 230400: return B230400;
#endif
#ifdef B460800
        case 460800: return B460800;
#endif
#ifdef B921600
        case 921600: return B921600;
#endif
        default: return 0;
    }
}

uint32_t bootMs(const std::chrono::steady_clock::time_point &start) {
    return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count());
}

bool mavToAppCommand(uint16_t command, MavlinkAppCommand &out) {
    switch (command) {
        case MAV_CMD_USER_1: out = MavlinkAppCommand::APP_START; return true;
        case MAV_CMD_USER_2: out = MavlinkAppCommand::APP_STOP; return true;
        case MAV_CMD_USER_3: out = MavlinkAppCommand::SELECT_TARGET; return true;
        case MAV_CMD_USER_4: out = MavlinkAppCommand::ABORT_LANDING; return true;
        case MAV_CMD_USER_5: out = MavlinkAppCommand::RESET_TRACKER; return true;
        case kMavCmdAppPing: out = MavlinkAppCommand::APP_PING; return true;
        default: return false;
    }
}
} // namespace

const char *toString(MavlinkAppCommand c) {
    switch (c) {
        case MavlinkAppCommand::APP_START: return "APP_START";
        case MavlinkAppCommand::APP_STOP: return "APP_STOP";
        case MavlinkAppCommand::SELECT_TARGET: return "SELECT_TARGET";
        case MavlinkAppCommand::ABORT_LANDING: return "ABORT_LANDING";
        case MavlinkAppCommand::RESET_TRACKER: return "RESET_TRACKER";
        case MavlinkAppCommand::APP_PING: return "APP_PING";
    }
    return "?";
}

MavlinkManager::~MavlinkManager() { stop(); }

bool MavlinkManager::start(const MavlinkConfig &config, std::string &error) {
    if (running_) return true;
    config_ = config;
    if (!config_.enable_udp && !config_.enable_uart) {
        error = "MAVLink has no enabled transport";
        return false;
    }
    if (config_.enable_udp && !openUdp(error)) { closeTransports(); return false; }
    if (config_.enable_uart && !openUart(error)) { closeTransports(); return false; }
    start_time_ = std::chrono::steady_clock::now();
    running_ = true;
    tx_thread_ = std::thread(&MavlinkManager::txLoop, this);
    rx_thread_ = std::thread(&MavlinkManager::rxLoop, this);
    return true;
}

void MavlinkManager::stop() {
    if (!running_.exchange(false)) {
        closeTransports();
        return;
    }
    if (tx_thread_.joinable()) tx_thread_.join();
    if (rx_thread_.joinable()) rx_thread_.join();
    closeTransports();
}

bool MavlinkManager::openUdp(std::string &error) {
    udp_fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (udp_fd_ < 0) {
        error = std::string("UDP socket: ") + std::strerror(errno);
        return false;
    }
    in_addr probe{};
    if (::inet_pton(AF_INET, config_.udp_remote_ip.c_str(), &probe) != 1) {
        error = "Invalid UDP remote IP: " + config_.udp_remote_ip;
        return false;
    }
    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_port = htons(config_.udp_local_port);
    local.sin_addr.s_addr = htonl(INADDR_ANY);
    if (::bind(udp_fd_, reinterpret_cast<sockaddr *>(&local), sizeof(local)) < 0) {
        error = std::string("UDP bind: ") + std::strerror(errno);
        return false;
    }
    return true;
}

bool MavlinkManager::openUart(std::string &error) {
    const speed_t speed = baudConstant(config_.uart_baud);
    if (!speed) {
        error = "Unsupported UART baud rate: " + std::to_string(config_.uart_baud);
        return false;
    }
    uart_fd_ = ::open(config_.uart_device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (uart_fd_ < 0) {
        error = "Open " + config_.uart_device + ": " + std::strerror(errno);
        return false;
    }
    termios tio{};
    if (tcgetattr(uart_fd_, &tio) != 0) {
        error = std::string("tcgetattr: ") + std::strerror(errno);
        return false;
    }
    cfmakeraw(&tio);
    cfsetispeed(&tio, speed);
    cfsetospeed(&tio, speed);
    tio.c_cflag |= (CLOCAL | CREAD | CS8);
    tio.c_cflag &= ~(PARENB | CSTOPB | CRTSCTS);
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;
    if (tcsetattr(uart_fd_, TCSANOW, &tio) != 0) {
        error = std::string("tcsetattr: ") + std::strerror(errno);
        return false;
    }
    return true;
}

void MavlinkManager::closeTransports() {
    if (udp_fd_ >= 0) { ::close(udp_fd_); udp_fd_ = -1; }
    if (uart_fd_ >= 0) { ::close(uart_fd_); uart_fd_ = -1; }
}

void MavlinkManager::publish(const LandingTelemetry &telemetry) {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    latest_ = telemetry;
    have_telemetry_ = true;
}

bool MavlinkManager::tryPopCommand(MavlinkCommand &command) {
    std::lock_guard<std::mutex> lock(command_mutex_);
    if (commands_.empty()) return false;
    command = commands_.front();
    commands_.pop_front();
    return true;
}

bool MavlinkManager::vehicleState(MavlinkVehicleState &out, std::chrono::milliseconds max_age) const {
    std::lock_guard<std::mutex> lock(vehicle_mutex_);
    out = vehicle_;
    const auto now = std::chrono::steady_clock::now();
    if (out.altitude_valid && now - out.altitude_time > max_age) out.altitude_valid = false;
    if (out.yaw_valid && now - out.yaw_time > max_age) out.yaw_valid = false;
    return out.altitude_valid || out.yaw_valid;
}

void MavlinkManager::txLoop() {
    const unsigned hz = std::max(1u, config_.telemetry_hz);
    const auto period = std::chrono::milliseconds(std::max(1u, 1000u / hz));
    auto next_heartbeat = std::chrono::steady_clock::now();
    while (running_) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= next_heartbeat) {
            sendHeartbeat();
            next_heartbeat = now + std::chrono::seconds(1);
        }
        LandingTelemetry snapshot;
        bool have = false;
        {
            std::lock_guard<std::mutex> lock(telemetry_mutex_);
            snapshot = latest_;
            have = have_telemetry_;
        }
        if (have) sendTelemetry(snapshot);
        std::this_thread::sleep_for(period);
    }
}

void MavlinkManager::rxLoop() {
    mavlink_message_t udp_message{};
    mavlink_message_t uart_message{};
    mavlink_status_t udp_status{};
    mavlink_status_t uart_status{};
    uint8_t buffer[512];

    while (running_) {
        fd_set readfds;
        FD_ZERO(&readfds);
        int maxfd = -1;
        if (udp_fd_ >= 0) { FD_SET(udp_fd_, &readfds); maxfd = std::max(maxfd, udp_fd_); }
        if (uart_fd_ >= 0) { FD_SET(uart_fd_, &readfds); maxfd = std::max(maxfd, uart_fd_); }
        if (maxfd < 0) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); continue; }
        timeval timeout{};
        timeout.tv_usec = 100000;
        const int ready = ::select(maxfd + 1, &readfds, nullptr, nullptr, &timeout);
        if (ready <= 0) continue;

        if (udp_fd_ >= 0 && FD_ISSET(udp_fd_, &readfds)) {
            sockaddr_in peer{};
            socklen_t peer_len = sizeof(peer);
            const ssize_t n = ::recvfrom(udp_fd_, buffer, sizeof(buffer), 0,
                                         reinterpret_cast<sockaddr *>(&peer), &peer_len);
            if (n > 0) {
                // Only accept UDP traffic from the configured ground computer,
                // not arbitrary hosts on the LAN.
                in_addr expected{};
                const bool valid_peer = ::inet_pton(AF_INET, config_.udp_remote_ip.c_str(), &expected) == 1 &&
                                        peer.sin_addr.s_addr == expected.s_addr;
                if (valid_peer)
                    for (ssize_t i = 0; i < n; ++i)
                        if (mavlink_parse_char(kUdpChannel, buffer[i], &udp_message, &udp_status))
                            handleMessage(&udp_message, kUdpChannel);
            }
        }
        if (uart_fd_ >= 0 && FD_ISSET(uart_fd_, &readfds)) {
            const ssize_t n = ::read(uart_fd_, buffer, sizeof(buffer));
            if (n > 0)
                for (ssize_t i = 0; i < n; ++i)
                    if (mavlink_parse_char(kUartChannel, buffer[i], &uart_message, &uart_status))
                        handleMessage(&uart_message, kUartChannel);
        }
    }
}

void MavlinkManager::sendMessage(const void *opaque, int channel) {
    const auto *msg = static_cast<const mavlink_message_t *>(opaque);
    uint8_t bytes[MAVLINK_MAX_PACKET_LEN];
    const uint16_t length = mavlink_msg_to_send_buffer(bytes, msg);
    std::lock_guard<std::mutex> lock(send_mutex_);

    if (channel == kUdpChannel && udp_fd_ >= 0) {
        sockaddr_in remote{};
        remote.sin_family = AF_INET;
        remote.sin_port = htons(config_.udp_remote_port);
        if (::inet_pton(AF_INET, config_.udp_remote_ip.c_str(), &remote.sin_addr) == 1 &&
            ::sendto(udp_fd_, bytes, length, 0, reinterpret_cast<sockaddr *>(&remote), sizeof(remote)) == length)
            ++packets_sent_;
    } else if (channel == kUartChannel && uart_fd_ >= 0) {
        size_t offset = 0;
        while (offset < length && running_) {
            const ssize_t n = ::write(uart_fd_, bytes + offset, length - offset);
            if (n > 0) offset += static_cast<size_t>(n);
            else if (errno == EINTR) continue;
            else break;   // non-blocking UART: do not stall the vision thread
        }
        if (offset == length) ++packets_sent_;
    }
}

void MavlinkManager::sendToAll(const void *message) {
    if (config_.enable_udp) sendMessage(message, kUdpChannel);
    if (config_.enable_uart) sendMessage(message, kUartChannel);
}

void MavlinkManager::sendHeartbeat() {
    mavlink_message_t msg{};
    mavlink_msg_heartbeat_pack(config_.system_id, config_.component_id, &msg,
                               MAV_TYPE_ONBOARD_CONTROLLER, MAV_AUTOPILOT_INVALID, 0, 0, MAV_STATE_ACTIVE);
    sendToAll(&msg);
}

void MavlinkManager::sendStatusText(const std::string &text, uint8_t severity) {
    if (!running_) return;
    mavlink_message_t msg{};
    char buf[MAVLINK_MSG_STATUSTEXT_FIELD_TEXT_LEN + 1] = {};
    std::strncpy(buf, text.c_str(), MAVLINK_MSG_STATUSTEXT_FIELD_TEXT_LEN);
    mavlink_msg_statustext_pack(config_.system_id, config_.component_id, &msg, severity, buf, 0, 0);
    sendToAll(&msg);
}

void MavlinkManager::sendTelemetry(const LandingTelemetry &t) {
    const uint32_t ms = bootMs(start_time_);
    auto sendFloat = [&](const char *name, double value) {
        mavlink_message_t msg{};
        char padded[MAVLINK_MSG_NAMED_VALUE_FLOAT_FIELD_NAME_LEN] = {};   // pack copies all 10 bytes
        std::memcpy(padded, name, std::min(std::strlen(name), sizeof(padded)));
        mavlink_msg_named_value_float_pack(config_.system_id, config_.component_id, &msg, ms, padded,
                                           static_cast<float>(value));
        sendToAll(&msg);
    };
    auto sendInt = [&](const char *name, int32_t value) {
        mavlink_message_t msg{};
        char padded[MAVLINK_MSG_NAMED_VALUE_INT_FIELD_NAME_LEN] = {};
        std::memcpy(padded, name, std::min(std::strlen(name), sizeof(padded)));
        mavlink_msg_named_value_int_pack(config_.system_id, config_.component_id, &msg, ms, padded, value);
        sendToAll(&msg);
    };

    // Standard precision-landing message (consumed by PX4 / ArduPilot when the
    // UART link to the autopilot is enabled). Body FRD: x forward, y right,
    // z down (= altitude above the pad).
    if (t.target_valid && !t.target_coasting) {
        mavlink_message_t msg{};
        const float q[4] = {1.f, 0.f, 0.f, 0.f};
        const uint64_t usec = static_cast<uint64_t>(ms) * 1000ull;
        mavlink_msg_landing_target_pack(
            config_.system_id, config_.component_id, &msg, usec, static_cast<uint8_t>(t.target_id & 0xFF),
            MAV_FRAME_BODY_FRD, static_cast<float>(t.angle_x_rad), static_cast<float>(t.angle_y_rad),
            static_cast<float>(t.metric_valid ? t.los_m : 0.0), static_cast<float>(t.size_x_rad),
            static_cast<float>(t.size_y_rad), static_cast<float>(t.forward_m), static_cast<float>(t.right_m),
            static_cast<float>(t.altitude_valid ? t.altitude_m : 0.0), q,
            t.target_source == CandidateSource::HELIPAD ? LANDING_TARGET_TYPE_VISION_FIDUCIAL
                                                         : LANDING_TARGET_TYPE_VISION_OTHER,
            t.metric_valid ? 1 : 0);
        sendToAll(&msg);
    }

    sendInt("LZ_STATE", static_cast<int32_t>(t.state));
    sendInt("LZ_TGT_ID", t.target_valid ? t.target_id : 0);
    sendInt("LZ_TGT_SRC", t.target_valid ? static_cast<int32_t>(t.target_source) : -1);
    sendInt("LZ_SAFETY", t.target_valid ? static_cast<int32_t>(t.target_status) : 0);
    sendInt("LZ_REASONS", static_cast<int32_t>(t.target_reasons));
    sendInt("LZ_ALIGNED", t.aligned ? 1 : 0);
    sendInt("LZ_NCAND", t.n_candidates);
    sendInt("LZ_NTRACK", t.n_confirmed);
    sendInt("LZ_FRAME", static_cast<int32_t>(t.frame));
    sendFloat("LZ_SCORE", t.target_valid ? t.target_score : 0.0);
    sendFloat("LZ_DX_PX", t.target_valid ? t.dx_px : 0.0);
    sendFloat("LZ_DY_PX", t.target_valid ? t.dy_px : 0.0);
    sendFloat("LZ_FWD_M", t.target_valid && t.metric_valid ? t.forward_m : 0.0);
    sendFloat("LZ_RIGHT_M", t.target_valid && t.metric_valid ? t.right_m : 0.0);
    sendFloat("LZ_DIST_M", t.target_valid && t.metric_valid ? t.horizontal_m : -1.0);
    sendFloat("LZ_BRG_DEG", t.target_valid && t.metric_valid ? t.bearing_deg : 0.0);
    sendFloat("LZ_NORTH_M", t.target_valid && t.ned_valid ? t.north_m : 0.0);
    sendFloat("LZ_EAST_M", t.target_valid && t.ned_valid ? t.east_m : 0.0);
    sendFloat("LZ_CLEAR_M", t.target_valid ? t.clear_radius_m : 0.0);
    sendFloat("LZ_ALT_M", t.altitude_valid ? t.altitude_m : -1.0);
    sendFloat("LZ_VX", t.vx_mps);
    sendFloat("LZ_VY", t.vy_mps);
    sendFloat("LZ_VZ", t.vz_mps);
    sendFloat("LZ_FPS", t.fps);
}

void MavlinkManager::handleMessage(const void *opaque, int source_channel) {
    const auto &msg = *static_cast<const mavlink_message_t *>(opaque);
    ++packets_received_;
    const auto now = std::chrono::steady_clock::now();

    switch (msg.msgid) {
        case MAVLINK_MSG_ID_GLOBAL_POSITION_INT: {
            mavlink_global_position_int_t p{};
            mavlink_msg_global_position_int_decode(&msg, &p);
            std::lock_guard<std::mutex> lock(vehicle_mutex_);
            // a rangefinder reading (DISTANCE_SENSOR) is preferred when fresh
            const bool range_fresh = vehicle_.altitude_valid && vehicle_.altitude_source == "rangefinder" &&
                                     now - vehicle_.altitude_time < std::chrono::milliseconds(500);
            if (!range_fresh) {
                vehicle_.altitude_valid = true;
                vehicle_.altitude_m = p.relative_alt / 1000.0;
                vehicle_.altitude_source = "mavlink_rel_alt";
                vehicle_.altitude_time = now;
            }
            if (p.hdg != UINT16_MAX) {
                vehicle_.yaw_valid = true;
                vehicle_.yaw_deg = p.hdg / 100.0;
                vehicle_.yaw_time = now;
            }
            return;
        }
        case MAVLINK_MSG_ID_DISTANCE_SENSOR: {
            mavlink_distance_sensor_t d{};
            mavlink_msg_distance_sensor_decode(&msg, &d);
            if (d.orientation != MAV_SENSOR_ROTATION_PITCH_270) return;   // downward only
            if (d.current_distance < d.min_distance || d.current_distance > d.max_distance) return;
            std::lock_guard<std::mutex> lock(vehicle_mutex_);
            vehicle_.altitude_valid = true;
            vehicle_.altitude_m = d.current_distance / 100.0;
            vehicle_.altitude_source = "rangefinder";
            vehicle_.altitude_time = now;
            return;
        }
        case MAVLINK_MSG_ID_ATTITUDE: {
            mavlink_attitude_t a{};
            mavlink_msg_attitude_decode(&msg, &a);
            std::lock_guard<std::mutex> lock(vehicle_mutex_);
            vehicle_.yaw_valid = true;
            vehicle_.yaw_deg = std::fmod(a.yaw * 180.0 / M_PI + 360.0, 360.0);
            vehicle_.yaw_time = now;
            return;
        }
        case MAVLINK_MSG_ID_COMMAND_LONG: break;
        default: return;
    }

    mavlink_command_long_t incoming{};
    mavlink_msg_command_long_decode(&msg, &incoming);
    if (incoming.target_system != 0 && incoming.target_system != config_.system_id) return;
    if (incoming.target_component != 0 && incoming.target_component != config_.component_id) return;

    MavlinkAppCommand app_command{};
    const bool supported = mavToAppCommand(incoming.command, app_command);
    mavlink_message_t ack{};
    mavlink_msg_command_ack_pack(config_.system_id, config_.component_id, &ack, incoming.command,
                                 supported ? MAV_RESULT_ACCEPTED : MAV_RESULT_UNSUPPORTED, 0, 0, msg.sysid,
                                 msg.compid);
    sendMessage(&ack, source_channel);
    if (!supported) return;

    MavlinkCommand command;
    command.id = app_command;
    command.params = {incoming.param1, incoming.param2, incoming.param3, incoming.param4,
                      incoming.param5, incoming.param6, incoming.param7};
    command.source_system = msg.sysid;
    command.source_component = msg.compid;
    std::lock_guard<std::mutex> lock(command_mutex_);
    if (commands_.size() >= 32) commands_.pop_front();
    commands_.push_back(command);
}

} // namespace landing
