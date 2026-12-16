// Command limits: URDF limits reach the hardware info, commands are clamped, non-finite ones caught.

#include <gtest/gtest.h>

#include <limits>
#include <string>

#include "hardware_interface/component_parser.hpp"
#include "parol6_hardware_interface/command_limits.hpp"

using parol6_hardware_interface::all_finite;
using parol6_hardware_interface::clamp_command;
using parol6_hardware_interface::JointLimit;
using parol6_hardware_interface::make_joint_limit;
using parol6_hardware_interface::tighten_position;

namespace {

// Two joints shaped like the PAROL6's: a revolute shoulder and a continuous wrist, with a
// ros2_control block like the one parol6.launch.py writes (no min/max on the command interfaces).
const char* kUrdf = R"(<?xml version="1.0"?>
<robot name="test">
  <link name="world"/><link name="a"/><link name="b"/>
  <joint name="shoulder_joint" type="revolute">
    <parent link="world"/><child link="a"/><axis xyz="0 0 1"/>
    <limit lower="-0.98" upper="1" effort="300" velocity="3"/>
  </joint>
  <joint name="wrist_3_joint" type="continuous">
    <parent link="a"/><child link="b"/><axis xyz="0 0 1"/>
    <limit lower="-3.1" upper="3.1" effort="300" velocity="3"/>
  </joint>
  <ros2_control name="parol6_hardware" type="system">
    <hardware><plugin>parol6_hardware_interface/Parol6HardwareInterface</plugin></hardware>
    <joint name="shoulder_joint">
      <command_interface name="position"/><command_interface name="velocity"/>
      <state_interface name="position"/>
    </joint>
    <joint name="wrist_3_joint">
      <command_interface name="position"/><command_interface name="velocity"/>
      <state_interface name="position"/>
    </joint>
  </ros2_control>
</robot>)";

}  // namespace

TEST(CommandLimits, UrdfLimitsReachTheHardwareInfo) {
    const auto infos = hardware_interface::parse_control_resources_from_urdf(kUrdf);
    ASSERT_EQ(infos.size(), 1u);
    const auto& limits = infos[0].limits;
    ASSERT_TRUE(limits.count("shoulder_joint"));
    const auto& s = limits.at("shoulder_joint");
    EXPECT_TRUE(s.has_position_limits);
    EXPECT_DOUBLE_EQ(s.min_position, -0.98);
    EXPECT_DOUBLE_EQ(s.max_position, 1.0);
    EXPECT_TRUE(s.has_velocity_limits);
    EXPECT_DOUBLE_EQ(s.max_velocity, 3.0);
    // A continuous joint has no position limits in ros2_control: the interface's fallback applies.
    ASSERT_TRUE(limits.count("wrist_3_joint"));
    EXPECT_FALSE(limits.at("wrist_3_joint").has_position_limits);
}

TEST(CommandLimits, OutOfRangeCommandsAreClamped) {
    const JointLimit shoulder = make_joint_limit(true, -0.98, 1.0, true, 3.0, 3.1);
    double q = 1.5, dq = -7.0;  // 1.5 rad on J2 used to go out as 30,558 steps
    clamp_command(q, dq, shoulder);
    EXPECT_DOUBLE_EQ(q, 1.0);
    EXPECT_DOUBLE_EQ(dq, -3.0);

    const JointLimit wrist = make_joint_limit(false, 0.0, 0.0, false, 0.0, 3.1);
    q = 7.0;
    dq = 1.0;
    clamp_command(q, dq, wrist);
    EXPECT_DOUBLE_EQ(q, 3.1);
    EXPECT_DOUBLE_EQ(dq, 1.0);
}

TEST(CommandLimits, InterfaceRangeOnlyNarrows) {
    JointLimit lim = make_joint_limit(true, -0.98, 1.0, false, 0.0, 3.1);
    tighten_position(lim, -2.0, 0.5);
    EXPECT_DOUBLE_EQ(lim.min_q, -0.98);
    EXPECT_DOUBLE_EQ(lim.max_q, 0.5);
}

TEST(CommandLimits, NonFiniteCommandsAreCaught) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(all_finite({0.0, -1.0, 1e300}));
    EXPECT_FALSE(all_finite({0.0, inf}));
    EXPECT_FALSE(all_finite({-inf}));
    EXPECT_FALSE(all_finite({std::numeric_limits<double>::quiet_NaN()}));
}
