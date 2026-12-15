#pragma once

// Per-joint command limits and checks for the PAROL6 hardware interface, kept free of ROS types so
// they can be unit-tested.

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>

namespace parol6_hardware_interface {

struct JointLimit {
    double min_q = -std::numeric_limits<double>::infinity();  // rad
    double max_q = std::numeric_limits<double>::infinity();
    double max_dq = std::numeric_limits<double>::infinity();  // rad/s, symmetric
};

// Limits of one joint from its URDF <limit> (as ros2_control parses it). A joint without position
// limits (a continuous joint) gets +-continuous_limit_rad, so no command is ever unbounded.
inline JointLimit make_joint_limit(bool has_position_limits, double min_position, double max_position,
                                   bool has_velocity_limits, double max_velocity, double continuous_limit_rad) {
    JointLimit lim;
    if (has_position_limits) {
        lim.min_q = min_position;
        lim.max_q = max_position;
    } else {
        lim.min_q = -continuous_limit_rad;
        lim.max_q = continuous_limit_rad;
    }
    if (has_velocity_limits) lim.max_dq = std::abs(max_velocity);
    return lim;
}

// Narrows `lim` to an optional [lo, hi] range from the <command_interface> min/max parameters.
inline void tighten_position(JointLimit& lim, double lo, double hi) {
    lim.min_q = std::max(lim.min_q, lo);
    lim.max_q = std::min(lim.max_q, hi);
}

inline void tighten_velocity(JointLimit& lim, double lo, double hi) {
    lim.max_dq = std::min(lim.max_dq, std::max(std::abs(lo), std::abs(hi)));
}

inline bool all_finite(std::initializer_list<double> values) {
    return std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
}

// Clamps a finite position and velocity command to the joint's limits.
inline void clamp_command(double& q, double& dq, const JointLimit& lim) {
    q = std::clamp(q, lim.min_q, lim.max_q);
    dq = std::clamp(dq, -lim.max_dq, lim.max_dq);
}

}  // namespace parol6_hardware_interface
