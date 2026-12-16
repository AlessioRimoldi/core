#include "parol6_hardware_interface/parol6_backend.hpp"

#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#include "parol6_hardware_interface/protocol.hpp"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace parol6_hardware_interface {

// ---------------------------------------------------------------------------
// Construction / Destruction
// ---------------------------------------------------------------------------

Parol6Backend::Parol6Backend() : logger_(rclcpp::get_logger("parol6_backend")) {
    // Precompute steps_per_radian for each joint
    for (size_t i = 0; i < kNumJoints; ++i) {
        steps_per_rad_[i] = (kStepsPerRev * kGearRatios[i]) / (2.0 * M_PI);
    }
}

Parol6Backend::~Parol6Backend() {
    close_serial();
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

hardware_interface::CallbackReturn Parol6Backend::init(const hardware_interface::HardwareInfo& info,
                                                       rclcpp::Node::SharedPtr node) {
    node_ = node;

    // Get serial port from hardware parameters
    if (info.hardware_parameters.count("serial_port") == 0) {
        RCLCPP_ERROR(logger_, "Missing 'serial_port' hardware parameter");
        return hardware_interface::CallbackReturn::ERROR;
    }
    serial_port_ = info.hardware_parameters.at("serial_port");

    if (info.hardware_parameters.count("baudrate")) {
        baudrate_ = std::stoi(info.hardware_parameters.at("baudrate"));
    }

    if (info.hardware_parameters.count("home_on_activate")) {
        home_on_activate_ = info.hardware_parameters.at("home_on_activate") == "true";
    }
    if (info.hardware_parameters.count("max_missed_replies")) {
        max_missed_replies_ = std::max(1, std::stoi(info.hardware_parameters.at("max_missed_replies")));
    }

    // Store joint names from hardware info
    for (const auto& joint : info.joints) {
        joint_names_.push_back(joint.name);
    }
    if (joint_names_.size() != kNumJoints) {
        RCLCPP_ERROR(logger_, "Expected %zu joints, got %zu", kNumJoints, joint_names_.size());
        return hardware_interface::CallbackReturn::ERROR;
    }
    // Gear ratios and the firmware's J1-J6 are matched to joints by position: the order must be right.
    for (size_t i = 0; i < kNumJoints; ++i) {
        if (joint_names_[i] != kJointNames[i]) {
            RCLCPP_ERROR(logger_, "Joint %zu is '%s', expected '%s' (the backend maps joints by order)", i,
                         joint_names_[i].c_str(), kJointNames[i]);
            return hardware_interface::CallbackReturn::ERROR;
        }
    }

    RCLCPP_INFO(logger_, "PAROL6 backend initialized (port=%s, baud=%d, home_on_activate=%s)", serial_port_.c_str(),
                baudrate_, home_on_activate_ ? "true" : "false");
    return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn Parol6Backend::activate() {
    using std::chrono_literals::operator""ms;
    using std::chrono_literals::operator""s;
    fault_.clear();
    missed_replies_ = 0;
    io_error_ = false;

    // Open serial port
    if (!open_serial(serial_port_, baudrate_)) {
        RCLCPP_ERROR(logger_, "Failed to open serial port %s", serial_port_.c_str());
        return hardware_interface::CallbackReturn::ERROR;
    }
    RCLCPP_INFO(logger_, "Serial port %s opened at %d baud", serial_port_.c_str(), baudrate_);

    std::array<int, kNumJoints> zeros{};
    RobotState response{};

    // Read the status first: never enable the drives with the E-stop pressed or a drive error standing.
    if (!send_and_receive(zeros, zeros, CMD_DUMMY, response)) {
        RCLCPP_ERROR(logger_, "No reply from the PAROL6 board on %s", serial_port_.c_str());
        close_serial();
        return hardware_interface::CallbackReturn::ERROR;
    }
    if (const auto f = board_fault(response); !f.empty()) {
        RCLCPP_ERROR(logger_, "Not enabling the arm: %s", f.c_str());
        close_serial();
        return hardware_interface::CallbackReturn::ERROR;
    }

    // Send ENABLE command
    if (!send_and_receive(zeros, zeros, CMD_ENABLE, response)) {
        RCLCPP_WARN(logger_, "Failed to send ENABLE command, retrying...");
        std::this_thread::sleep_for(100ms);
        if (!send_and_receive(zeros, zeros, CMD_ENABLE, response)) {
            RCLCPP_ERROR(logger_, "Failed to send ENABLE command after retry");
            disable_and_close();
            return hardware_interface::CallbackReturn::ERROR;
        }
    }
    enabled_ = true;
    RCLCPP_INFO(logger_, "Robot enabled");

    if (home_on_activate_) {
        RCLCPP_INFO(logger_, "Homing (home_on_activate is true)...");
        if (!send_and_receive(zeros, zeros, CMD_HOME, response)) {
            RCLCPP_ERROR(logger_, "Failed to send HOME command");
            disable_and_close();
            return hardware_interface::CallbackReturn::ERROR;
        }
        // The reply to HOME can still carry the homed bits of an earlier homing. Homing counts as done
        // only after it has been seen to start (a joint unhomed or moving), and once every joint is
        // homed and has stood still for kStill replies in a row.
        constexpr auto kStartTimeout = 10s;
        constexpr auto kTimeout = 60s;
        constexpr int kStill = 20;  // ~0.2 s at 10 ms per reply
        const auto start = std::chrono::steady_clock::now();
        bool started = false;
        int still = 0;
        while (true) {
            const auto elapsed = std::chrono::steady_clock::now() - start;
            if (elapsed > kTimeout || (!started && elapsed > kStartTimeout)) {
                RCLCPP_ERROR(logger_, "Homing %s (homed_bits=0x%02X)",
                             started ? "did not finish within 60 s" : "did not start within 10 s", response.homed_bits);
                disable_and_close();
                return hardware_interface::CallbackReturn::ERROR;
            }
            std::this_thread::sleep_for(10ms);
            if (!send_and_receive(zeros, zeros, CMD_DUMMY, response)) {
                RCLCPP_WARN_THROTTLE(logger_, *node_->get_clock(), 5000, "Serial communication error during homing");
                still = 0;
                continue;
            }
            if (const auto f = board_fault(response); !f.empty()) {
                RCLCPP_ERROR(logger_, "Homing stopped: %s", f.c_str());
                disable_and_close();
                return hardware_interface::CallbackReturn::ERROR;
            }
            const bool homed = protocol::all_joints_homed(response.homed_bits);
            const bool moving =
                std::any_of(response.speeds.begin(), response.speeds.end(), [](int s) { return s != 0; });
            started = started || !homed || moving;
            still = (started && homed && !moving) ? still + 1 : 0;
            if (still >= kStill) break;
            RCLCPP_INFO_THROTTLE(logger_, *node_->get_clock(), 2000, "Homing in progress... (homed_bits=0x%02X)",
                                 response.homed_bits);
        }
        RCLCPP_INFO(logger_, "Homing complete - all joints homed");
    } else if (!protocol::all_joints_homed(response.homed_bits)) {
        RCLCPP_ERROR(logger_,
                     "The arm is not homed (homed_bits=0x%02X). Launch with home_on_activate:=true to home it first.",
                     response.homed_bits);
        disable_and_close();
        return hardware_interface::CallbackReturn::ERROR;
    }

    {
        std::lock_guard<std::mutex> lock(state_mu_);
        latest_state_ = response;
    }
    return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn Parol6Backend::deactivate() {
    disable_and_close();
    {
        // Jazzy still calls read() on an inactive component: don't serve the last pose as current.
        std::lock_guard<std::mutex> lock(state_mu_);
        latest_state_.valid = false;
    }
    RCLCPP_INFO(logger_, "PAROL6 backend deactivated");
    return hardware_interface::CallbackReturn::SUCCESS;
}

void Parol6Backend::disable_and_close() {
    if (serial_fd_ >= 0 && !io_error_) {
        std::array<int, kNumJoints> zeros{};
        RobotState response{};
        send_and_receive(zeros, zeros, CMD_DISABLE, response);
    }
    enabled_ = false;
    close_serial();
}

void Parol6Backend::set_fault(const std::string& reason) {
    if (!fault_.empty()) return;
    fault_ = reason;
    RCLCPP_FATAL(logger_, "PAROL6 fault: %s. Disabling the arm.", reason.c_str());
    if (serial_fd_ >= 0 && !io_error_) {
        std::array<int, kNumJoints> zeros{};
        RobotState response{};
        send_and_receive(zeros, zeros, CMD_DISABLE, response);
    }
    enabled_ = false;
}

std::string Parol6Backend::board_fault(const RobotState& s) {
    char buf[96];
    // The firmware only reports the E-stop; the PC must disable the drives (upstream commander: 102).
    if (protocol::estop_pressed(s.io_bits)) return "E-stop pressed";
    if (const uint8_t e = protocol::joint_errors(s.position_error_bits)) {
        std::snprintf(buf, sizeof(buf), "position error (joint bits 0x%02X, joint 1 = 0x80)", e);
        return buf;
    }
    if (const uint8_t e = protocol::joint_errors(s.temp_error_bits)) {
        std::snprintf(buf, sizeof(buf), "temperature error (joint bits 0x%02X, joint 1 = 0x80)", e);
        return buf;
    }
    return {};
}

// ---------------------------------------------------------------------------
// Read / Write
// ---------------------------------------------------------------------------

bool Parol6Backend::read(std::vector<common::MotorState>& states) {
    std::lock_guard<std::mutex> lock(state_mu_);
    if (!latest_state_.valid) return false;

    states.resize(kNumJoints);
    for (size_t i = 0; i < kNumJoints; ++i) {
        states[i].q = steps_to_rad(latest_state_.positions[i], i);
        states[i].dq = steps_per_s_to_rad_per_s(latest_state_.speeds[i], i);
        states[i].tau = 0.0;  // PAROL6 uses stepper motors — no torque feedback
        states[i].status = 0;
    }
    return true;
}

void Parol6Backend::write(const std::vector<common::MotorCommand>& commands) {
    if (serial_fd_ < 0 || !enabled_ || !fault_.empty()) return;

    // A joint without an enabled command holds where it is (a zero would send it to the firmware's zero).
    std::array<int, kNumJoints> pos_steps{};
    std::array<int, kNumJoints> speed_steps{};
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        pos_steps = latest_state_.positions;
    }

    for (size_t i = 0; i < kNumJoints && i < commands.size(); ++i) {
        if (!commands[i].enabled) continue;
        if (!std::isfinite(commands[i].q) || !std::isfinite(commands[i].dq)) {
            set_fault("non-finite command for " + joint_names_[i]);
            return;
        }
        pos_steps[i] = rad_to_steps(commands[i].q, i);
        speed_steps[i] = rad_per_s_to_steps_per_s(commands[i].dq, i);
    }

    RobotState response{};
    if (send_and_receive(pos_steps, speed_steps, CMD_GO_TO_POSITION, response)) {
        missed_replies_ = 0;
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            latest_state_ = response;
        }
        if (const auto f = board_fault(response); !f.empty()) {
            set_fault(f);
        }
        return;
    }
    if (io_error_ || ++missed_replies_ >= max_missed_replies_) {
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            latest_state_.valid = false;
        }
        set_fault(io_error_ ? std::string("serial I/O error (device unplugged?)")
                            : "no reply from the board in " + std::to_string(missed_replies_) + " cycles");
        return;
    }
    RCLCPP_WARN_THROTTLE(logger_, *node_->get_clock(), 5000, "No reply from the board (%d in a row)", missed_replies_);
}

// ---------------------------------------------------------------------------
// Serial port management
// ---------------------------------------------------------------------------

bool Parol6Backend::open_serial(const std::string& port, int baudrate) {
    serial_fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (serial_fd_ < 0) {
        RCLCPP_ERROR(logger_, "Cannot open %s: %s", port.c_str(), strerror(errno));
        return false;
    }

    // The port stays non-blocking: reads and writes wait with poll() and a timeout, so a board that stops
    // answering (or a full output buffer) can never block the control loop.

    struct termios tty {};
    if (tcgetattr(serial_fd_, &tty) != 0) {
        RCLCPP_ERROR(logger_, "tcgetattr failed: %s", strerror(errno));
        close_serial();
        return false;
    }

    // Map baudrate to termios constant
    speed_t baud;
    switch (baudrate) {
        case 3000000:
            baud = B3000000;
            break;
        case 2000000:
            baud = B2000000;
            break;
        case 1000000:
            baud = B1000000;
            break;
        case 115200:
            baud = B115200;
            break;
        default:
            RCLCPP_ERROR(logger_, "Unsupported baudrate: %d", baudrate);
            close_serial();
            return false;
    }

    // Configure: 8N1, raw mode, no flow control
    cfmakeraw(&tty);
    cfsetispeed(&tty, baud);
    cfsetospeed(&tty, baud);

    tty.c_cflag |= (CLOCAL | CREAD);  // Enable receiver, local mode
    tty.c_cflag &= ~CSTOPB;           // 1 stop bit
    tty.c_cflag &= ~CRTSCTS;          // No hardware flow control
    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 1;  // 100ms inter-character timeout

    tcflush(serial_fd_, TCIOFLUSH);
    if (tcsetattr(serial_fd_, TCSANOW, &tty) != 0) {
        RCLCPP_ERROR(logger_, "tcsetattr failed: %s", strerror(errno));
        close_serial();
        return false;
    }

    return true;
}

void Parol6Backend::close_serial() {
    if (serial_fd_ >= 0) {
        ::close(serial_fd_);
        serial_fd_ = -1;
    }
}

// ---------------------------------------------------------------------------
// Protocol: send command + receive response
// ---------------------------------------------------------------------------

bool Parol6Backend::send_and_receive(const std::array<int, kNumJoints>& positions,
                                     const std::array<int, kNumJoints>& speeds, uint8_t command, RobotState& response) {
    // Build packet: start(3) + len(1) + payload(52) = 56 bytes total
    // Payload: joints(18) + speeds(18) + command(1) + affected(1) + inout(1) +
    //          timeout(1) + gripper(8) + crc(1) + end(2) = 52
    uint8_t packet[56];
    size_t idx = 0;

    // Start bytes
    packet[idx++] = protocol::kStartByte;
    packet[idx++] = protocol::kStartByte;
    packet[idx++] = protocol::kStartByte;

    // Length
    packet[idx++] = INPUT_PACKET_LEN;

    // Joint positions (6 x 3 bytes)
    for (size_t j = 0; j < kNumJoints; ++j) {
        protocol::int_to_3bytes(positions[j], &packet[idx]);
        idx += 3;
    }

    // Joint speeds (6 x 3 bytes)
    for (size_t j = 0; j < kNumJoints; ++j) {
        protocol::int_to_3bytes(speeds[j], &packet[idx]);
        idx += 3;
    }

    // Command
    packet[idx++] = command;

    // Affected_joint (all joints affected)
    packet[idx++] = 0xFF;

    // InOut (no outputs set)
    packet[idx++] = 0x00;

    // Timeout
    packet[idx++] = 0x00;

    // Gripper position (2 bytes)
    packet[idx++] = 0x00;
    packet[idx++] = 0x00;

    // Gripper speed (2 bytes)
    packet[idx++] = 0x00;
    packet[idx++] = 0x00;

    // Gripper current (2 bytes)
    packet[idx++] = 0x00;
    packet[idx++] = 0x00;

    // Gripper command
    packet[idx++] = 0x00;

    // Gripper mode
    packet[idx++] = 0x00;

    // Gripper ID
    packet[idx++] = 0x00;

    // CRC byte (not validated by firmware)
    packet[idx++] = 0x00;

    // End bytes
    packet[idx++] = protocol::kEndByte1;
    packet[idx++] = protocol::kEndByte2;

    // Drop anything still in the input buffer (a reply that came after an earlier timeout), so the
    // reply read below belongs to this request.
    tcflush(serial_fd_, TCIFLUSH);

    // Send
    if (!write_bytes(packet, idx, 20)) {
        return false;
    }

    // Receive response
    std::vector<uint8_t> resp_payload;
    if (!read_response_packet(resp_payload, 100)) {
        return false;
    }

    // Position data (6 x 3 bytes)
    for (size_t j = 0; j < kNumJoints; ++j) {
        response.positions[j] = protocol::bytes3_to_int(&resp_payload[j * 3]);
    }

    // Speed data (6 x 3 bytes, offset 18)
    for (size_t j = 0; j < kNumJoints; ++j) {
        response.speeds[j] = protocol::bytes3_to_int(&resp_payload[18 + j * 3]);
    }

    // Status bytes
    response.homed_bits = resp_payload[36];
    response.io_bits = resp_payload[37];
    response.temp_error_bits = resp_payload[38];
    response.position_error_bits = resp_payload[39];
    response.timing_data = bytes2_to_int(&resp_payload[40]);
    response.valid = true;

    return true;
}

// ---------------------------------------------------------------------------
// Low-level serial I/O
// ---------------------------------------------------------------------------

bool Parol6Backend::write_bytes(const uint8_t* data, size_t len, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    size_t written = 0;
    while (written < len) {
        const ssize_t n = ::write(serial_fd_, data + written, len - written);
        if (n > 0) {
            written += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
            io_error_ = true;
            RCLCPP_ERROR(logger_, "Serial write error: %s", strerror(errno));
            return false;
        }
        // The output buffer is full: wait for it to drain, but never block the control loop for long.
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (remaining <= 0) {
            RCLCPP_WARN_THROTTLE(logger_, *node_->get_clock(), 5000, "Serial write timed out");
            return false;
        }
        struct pollfd pfd {};
        pfd.fd = serial_fd_;
        pfd.events = POLLOUT;
        if (poll(&pfd, 1, static_cast<int>(remaining)) < 0 && errno != EINTR) {
            io_error_ = true;
            return false;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            io_error_ = true;
            return false;
        }
    }
    return true;
}

bool Parol6Backend::read_response_packet(std::vector<uint8_t>& payload, int timeout_ms) {
    payload.clear();
    protocol::PacketParser parser;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    while (true) {
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (remaining <= 0) break;

        struct pollfd pfd {};
        pfd.fd = serial_fd_;
        pfd.events = POLLIN;
        const int ret = poll(&pfd, 1, static_cast<int>(remaining));
        if (ret < 0 && errno == EINTR) continue;
        if (ret <= 0) break;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            io_error_ = true;
            return false;
        }

        uint8_t buf[64];
        const ssize_t n = ::read(serial_fd_, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            io_error_ = true;
            RCLCPP_ERROR(logger_, "Serial read error: %s", strerror(errno));
            return false;
        }
        if (n == 0) {  // readable but nothing to read: the device hung up
            io_error_ = true;
            return false;
        }
        for (ssize_t k = 0; k < n; ++k) {
            if (parser.feed(buf[k])) {
                payload = parser.payload();
                return true;
            }
        }
    }
    if (parser.bad_frames() > 0) {
        RCLCPP_WARN_THROTTLE(logger_, *node_->get_clock(), 5000, "Dropped %zu malformed frame(s) from the board",
                             parser.bad_frames());
    }
    return false;
}

// ---------------------------------------------------------------------------
// Unit conversion
// ---------------------------------------------------------------------------

int Parol6Backend::rad_to_steps(double rad, size_t joint_idx) const {
    if (joint_idx >= kNumJoints) return 0;
    return protocol::to_steps(rad, steps_per_rad_[joint_idx]);
}

double Parol6Backend::steps_to_rad(int steps, size_t joint_idx) const {
    if (joint_idx >= kNumJoints) return 0.0;
    return static_cast<double>(steps) / steps_per_rad_[joint_idx];
}

int Parol6Backend::rad_per_s_to_steps_per_s(double rad_s, size_t joint_idx) const {
    if (joint_idx >= kNumJoints) return 0;
    return protocol::to_steps(rad_s, steps_per_rad_[joint_idx]);
}

double Parol6Backend::steps_per_s_to_rad_per_s(int steps_s, size_t joint_idx) const {
    if (joint_idx >= kNumJoints) return 0.0;
    return static_cast<double>(steps_s) / steps_per_rad_[joint_idx];
}

// ---------------------------------------------------------------------------
// Byte encoding helpers (3-byte fields and status bits: protocol.hpp)
// ---------------------------------------------------------------------------

void Parol6Backend::int_to_2bytes(int value, uint8_t* buf) {
    buf[0] = static_cast<uint8_t>((value >> 8) & 0xFF);
    buf[1] = static_cast<uint8_t>(value & 0xFF);
}

int Parol6Backend::bytes2_to_int(const uint8_t* buf) {
    return (static_cast<int>(buf[0]) << 8) | static_cast<int>(buf[1]);
}

}  // namespace parol6_hardware_interface
