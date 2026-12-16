// Serial protocol: field encoding, step conversion, frame parsing and status bits.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "parol6_hardware_interface/protocol.hpp"

using parol6_hardware_interface::protocol::all_joints_homed;
using parol6_hardware_interface::protocol::bytes3_to_int;
using parol6_hardware_interface::protocol::estop_pressed;
using parol6_hardware_interface::protocol::int_to_3bytes;
using parol6_hardware_interface::protocol::joint_errors;
using parol6_hardware_interface::protocol::kEndByte1;
using parol6_hardware_interface::protocol::kEndByte2;
using parol6_hardware_interface::protocol::kMax24;
using parol6_hardware_interface::protocol::kResponseLength;
using parol6_hardware_interface::protocol::kStartByte;
using parol6_hardware_interface::protocol::PacketParser;
using parol6_hardware_interface::protocol::to_steps;

namespace {

// A well-formed robot -> PC frame: start bytes, length, 53 data bytes, CRC, end bytes.
std::vector<uint8_t> frame(uint8_t fill = 0x11) {
    std::vector<uint8_t> f = {kStartByte, kStartByte, kStartByte, kResponseLength};
    for (int i = 0; i < kResponseLength - 2; ++i) f.push_back(fill);
    f.push_back(kEndByte1);
    f.push_back(kEndByte2);
    return f;
}

int frames_in(PacketParser& p, const std::vector<uint8_t>& bytes) {
    int n = 0;
    for (uint8_t b : bytes) n += p.feed(b) ? 1 : 0;
    return n;
}

}  // namespace

TEST(Protocol, ThreeByteFieldsRoundTrip) {
    for (int v : {0, 1, -1, 10186, -10186, kMax24, -kMax24}) {
        uint8_t buf[3];
        int_to_3bytes(v, buf);
        EXPECT_EQ(bytes3_to_int(buf), v);
    }
}

TEST(Protocol, StepsSaturateInsteadOfWrapping) {
    const double steps_per_rad = 6400.0 * 6.4 / (2.0 * M_PI);  // J1
    EXPECT_EQ(to_steps(0.5, steps_per_rad), static_cast<int>(std::round(0.5 * steps_per_rad)));
    // 1300 rad used to wrap to bytes 81 50 3A, which reads back as a large negative position.
    EXPECT_EQ(to_steps(1300.0, steps_per_rad), kMax24);
    EXPECT_EQ(to_steps(-1300.0, steps_per_rad), -kMax24);
    uint8_t buf[3];
    int_to_3bytes(to_steps(1300.0, steps_per_rad), buf);
    EXPECT_GT(bytes3_to_int(buf), 0);
}

TEST(Protocol, ParserAcceptsAWellFormedFrame) {
    PacketParser p;
    EXPECT_EQ(frames_in(p, frame()), 1);
    ASSERT_EQ(p.payload().size(), kResponseLength);
    EXPECT_EQ(p.payload()[0], 0x11);
    EXPECT_EQ(p.payload()[kResponseLength - 1], kEndByte2);
    EXPECT_EQ(p.bad_frames(), 0u);
}

TEST(Protocol, ParserSurvivesAZeroLengthByte) {
    // FF FF FF 00 ... used to resize the payload to 0 and then write payload[0] (a crash).
    PacketParser p;
    std::vector<uint8_t> bytes = {kStartByte, kStartByte, kStartByte, 0x00, 0x12, 0x34};
    EXPECT_EQ(frames_in(p, bytes), 0);
    EXPECT_EQ(p.bad_frames(), 1u);
    EXPECT_EQ(frames_in(p, frame()), 1);  // and still reads the next good frame
}

TEST(Protocol, ParserRejectsWrongLengthsAndEndBytes) {
    PacketParser p;
    auto short_frame = frame();
    short_frame[3] = 20;  // a length the board never sends
    EXPECT_EQ(frames_in(p, short_frame), 0);
    auto bad_end = frame();
    bad_end.back() = 0x07;
    EXPECT_EQ(frames_in(p, bad_end), 0);
    EXPECT_GE(p.bad_frames(), 2u);
    EXPECT_EQ(frames_in(p, frame()), 1);
}

TEST(Protocol, ParserResyncsAfterATruncatedFrameAndExtraStartBytes) {
    PacketParser p;
    auto cut = frame();
    cut.resize(20);
    std::vector<uint8_t> bytes(cut);
    bytes.push_back(kStartByte);  // a fourth start byte before the real frame
    auto good = frame(0x22);
    bytes.insert(bytes.end(), good.begin(), good.end());
    // The truncated frame swallows bytes of the next one, so the parser may lose that one, but it must
    // never accept a frame with wrong end bytes and must read the frame after it.
    int n = frames_in(p, bytes);
    n += frames_in(p, frame(0x33));
    EXPECT_GE(n, 1);
    EXPECT_EQ(p.payload()[0], 0x33);
}

TEST(Protocol, ParserNeverCrashesOnRandomBytes) {
    PacketParser p;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> coin(0, 9);
    for (int i = 0; i < 200000; ++i) {
        // Bias towards start bytes and zero, so the length and data states are visited often.
        const int c = coin(rng);
        const uint8_t b = c < 3 ? kStartByte : (c == 3 ? 0x00 : static_cast<uint8_t>(byte(rng)));
        if (p.feed(b)) {
            ASSERT_EQ(p.payload().size(), kResponseLength);
            ASSERT_EQ(p.payload()[kResponseLength - 2], kEndByte1);
            ASSERT_EQ(p.payload()[kResponseLength - 1], kEndByte2);
        }
    }
}

TEST(Protocol, StatusBits) {
    // Homed: joint 1 = bit 7 ... joint 6 = bit 2; bits 1-0 are padding ones.
    EXPECT_TRUE(all_joints_homed(0xFF));
    EXPECT_TRUE(all_joints_homed(0xFC));
    EXPECT_FALSE(all_joints_homed(0x7F));  // joint 1 not homed
    EXPECT_FALSE(all_joints_homed(0xFB));  // joint 6 not homed
    // E-stop: bit 3 of the IO byte, low while pressed.
    EXPECT_FALSE(estop_pressed(0xFF));
    EXPECT_TRUE(estop_pressed(0xF7));
    // Error bytes: the padding ones are not errors.
    EXPECT_EQ(joint_errors(0x03), 0);
    EXPECT_EQ(joint_errors(0x83), 0x80);
}
