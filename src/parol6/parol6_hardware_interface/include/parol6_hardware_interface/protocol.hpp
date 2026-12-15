#pragma once

// PAROL6 serial protocol: framing, field encoding and status bits, without ROS or I/O so it can be
// unit-tested. Layout from the Source-Robotics firmware (PAROL6 control board, main.cpp Pack_data /
// Unpack_data) and commander (PAROL-commander-software, PAROL6_ROBOT.py).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace parol6_hardware_interface::protocol {

constexpr uint8_t kStartByte = 0xFF;  // every frame starts with three of these, then a length byte
constexpr uint8_t kEndByte1 = 0x01;
constexpr uint8_t kEndByte2 = 0x02;

// Bytes after the length byte in a robot -> PC frame: data (53), CRC (1, a constant that nobody
// checks) and the two end bytes.
constexpr uint8_t kResponseLength = 56;

// Status bytes (homed, temperature error, position error): joint 1 is bit 7 ... joint 6 is bit 2;
// bits 1 and 0 are padding, always 1.
constexpr uint8_t kJointBits = 0xFC;
// IO byte: IN1 bit 7, IN2 bit 6, OUT1 bit 5, OUT2 bit 4, E-stop bit 3 (the raw input pin, low while
// the E-stop is pressed, as the upstream commander reads it), bits 2-0 padding.
constexpr uint8_t kEstopBit = 0x08;

// Largest magnitude a signed 24-bit field holds.
constexpr int kMax24 = (1 << 23) - 1;

inline bool all_joints_homed(uint8_t homed_bits) {
    return (homed_bits & kJointBits) == kJointBits;
}
inline bool estop_pressed(uint8_t io_bits) {
    return (io_bits & kEstopBit) == 0;
}
// The joint bits of a temperature- or position-error byte (padding removed); non-zero means an error.
inline uint8_t joint_errors(uint8_t error_bits) {
    return error_bits & kJointBits;
}

// Big-endian signed 24-bit encoding.
inline void int_to_3bytes(int value, uint8_t* buf) {
    buf[0] = static_cast<uint8_t>((value >> 16) & 0xFF);
    buf[1] = static_cast<uint8_t>((value >> 8) & 0xFF);
    buf[2] = static_cast<uint8_t>(value & 0xFF);
}

inline int bytes3_to_int(const uint8_t* buf) {
    int value = (static_cast<int>(buf[0]) << 16) | (static_cast<int>(buf[1]) << 8) | static_cast<int>(buf[2]);
    if (value & 0x800000) value |= ~0xFFFFFF;  // sign-extend from 24 bits
    return value;
}

// A joint value (rad or rad/s) in motor steps (or steps/s). The value must be finite (the hardware
// interface rejects anything else); the result saturates at the 24-bit field's range instead of
// wrapping round to the opposite sign.
inline int to_steps(double value, double steps_per_rad) {
    const double steps = std::round(value * steps_per_rad);
    if (steps > kMax24) return kMax24;
    if (steps < -kMax24) return -kMax24;
    return static_cast<int>(steps);
}

// Reads robot -> PC frames one byte at a time. Accepts only frames of the expected length that end
// in the two end bytes; anything else is dropped and counted, and the parser looks for the next
// three start bytes.
class PacketParser {
 public:
    // Returns true when `byte` completes a frame; payload() then holds the kResponseLength bytes
    // after the length byte (end bytes included).
    bool feed(uint8_t byte) {
        switch (state_) {
            case State::kSync1:
                if (byte == kStartByte) state_ = State::kSync2;
                break;
            case State::kSync2:
                state_ = byte == kStartByte ? State::kSync3 : State::kSync1;
                break;
            case State::kSync3:
                state_ = byte == kStartByte ? State::kLength : State::kSync1;
                break;
            case State::kLength:
                if (byte == kStartByte) break;  // more start bytes: still in the preamble
                if (byte != kResponseLength) {
                    ++bad_frames_;
                    state_ = State::kSync1;
                    break;
                }
                payload_.clear();
                state_ = State::kData;
                break;
            case State::kData:
                payload_.push_back(byte);
                if (payload_.size() == kResponseLength) {
                    state_ = State::kSync1;
                    if (payload_[kResponseLength - 2] == kEndByte1 && payload_[kResponseLength - 1] == kEndByte2) {
                        return true;
                    }
                    ++bad_frames_;
                }
                break;
        }
        return false;
    }

    void reset() {
        state_ = State::kSync1;
        payload_.clear();
    }

    const std::vector<uint8_t>& payload() const { return payload_; }
    size_t bad_frames() const { return bad_frames_; }

 private:
    enum class State { kSync1, kSync2, kSync3, kLength, kData };
    State state_{State::kSync1};
    std::vector<uint8_t> payload_;
    size_t bad_frames_{0};
};

}  // namespace parol6_hardware_interface::protocol
