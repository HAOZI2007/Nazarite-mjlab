#include "deployment/safety_monitor.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nazarite::deployment {

him::RobotState limit_policy_feedback(const him::RobotState& state, const Config& config) {
  auto limited = state;
  for (std::size_t i = 0; i < 12; ++i) {
    if (!std::isfinite(state.joint_position_rad[i]) || !std::isfinite(state.joint_velocity_rad_s[i])) {
      throw std::runtime_error("nonfinite joint feedback at ID " + std::to_string(i));
    }
    limited.joint_position_rad[i] = std::clamp(state.joint_position_rad[i],
                                             config.joint_lower[i], config.joint_upper[i]);
    limited.joint_velocity_rad_s[i] = std::clamp(state.joint_velocity_rad_s[i],
                                               -config.max_joint_speed, config.max_joint_speed);
  }
  return limited;
}

SafetyStatus SafetyMonitor::check(const State& state, const Output& previous, double now) {
  SafetyStatus status;
  const auto& robot = state.robot;
  const auto& q = robot.quaternion_body_to_world_wxyz;
  double norm = 0;
  for (float v : q) {
    if (!std::isfinite(v)) throw std::runtime_error("invalid IMU quaternion");
    norm += double(v) * v;
  }
  if (norm < 0.81 || norm > 1.21) throw std::runtime_error("invalid IMU quaternion norm");
  for (float v : robot.angular_velocity_rad_s) {
    if (!std::isfinite(v)) throw std::runtime_error("nonfinite IMU gyro");
  }
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  status.roll_rad = std::atan2(2 * (w * x + y * z), norm - 2 * (x * x + y * y));
  status.pitch_rad = std::asin(std::clamp(2 * (w * y - z * x) / norm, -1.0, 1.0));
  const std::array<float, 2> angles{status.roll_rad, status.pitch_rad};
  const std::array<float, 2> limits{config_.max_roll, config_.max_pitch};
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const bool exceeded = std::abs(angles[axis]) > limits[axis];
    auto& history = tilt_history_[axis];
    history.push_back(exceeded);
    tilt_counts_[axis] += exceeded;
    if (history.size() > static_cast<std::size_t>(config_.tilt_window_samples)) {
      tilt_counts_[axis] -= history.front();
      history.pop_front();
    }
    const bool warning = tilt_counts_[axis] >= config_.tilt_trigger_samples;
    if (axis == 0) status.roll_warning = warning;
    else status.pitch_warning = warning;
  }
  for (std::size_t i = 0; i < 12; ++i) {
    const float position = robot.joint_position_rad[i];
    const float speed = robot.joint_velocity_rad_s[i];
    if (!std::isfinite(position) || !std::isfinite(speed)) {
      throw std::runtime_error("nonfinite joint feedback at ID " + std::to_string(i) +
          " q_rad=" + std::to_string(position) + " dq_rad_s=" + std::to_string(speed));
    }
    status.joint_angle_warning[i] = position < config_.joint_lower[i] - config_.joint_limit_slack ||
                                    position > config_.joint_upper[i] + config_.joint_limit_slack;
    status.joint_speed_warning[i] = std::abs(speed) > config_.max_joint_speed;
    const float torque = state.motors.feedback[i].torque_nm;
    if (!std::isfinite(torque)) throw std::runtime_error("nonfinite motor torque at ID " + std::to_string(i));
    status.feedback_torque_warning[i] = std::abs(torque) > config_.max_torque;
    if (previous.enabled && previous.kp[i] > 0) {
      status.tracking_error[i] = previous.target[i] - position;
      if (std::abs(status.tracking_error[i]) > config_.max_tracking_error) {
        if (tracking_since_[i] < 0) tracking_since_[i] = now;
        status.tracking_seconds[i] = now - tracking_since_[i];
        status.tracking_warning[i] = now - tracking_since_[i] >= config_.tracking_warn_seconds;
        continue;
      }
    }
    tracking_since_[i] = -1;
  }
  return status;
}

}  // namespace nazarite::deployment
