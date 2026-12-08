#pragma once

#include <array>
#include <cstddef>
#include "deployment/xz2_profile.hpp"

namespace nazarite::him {

constexpr std::size_t kActionDim = 12;
constexpr std::size_t kFrameDim = 47;
constexpr std::size_t kHistorySize = 6;
constexpr std::size_t kObservationDim = kFrameDim * kHistorySize;

struct RobotState {
  std::array<float, 3> angular_velocity_rad_s{};
  std::array<float, 4> quaternion_body_to_world_wxyz{1, 0, 0, 0};
  std::array<float, 12> joint_position_rad{};
  std::array<float, 12> joint_velocity_rad_s{};
};

struct JointTargets {
  std::array<float, 12> requested_position_rad{};
  std::array<float, 12> position_rad{};
  std::array<bool, 12> range_limited{};
  std::array<float, 12> kp{};
  std::array<float, 12> kd{};
};

class HimObservation {
 public:
  explicit HimObservation(
      std::array<float, 12> default_position = xz2_config::kDefaultJointPosition,
      std::array<float, 12> action_offset = xz2_config::kActionOffset,
      std::array<float, 12> action_scale = xz2_config::kActionScale,
      std::array<float, 12> joint_lower = xz2_config::kJointLower,
      std::array<float, 12> joint_upper = xz2_config::kJointUpper,
      float control_dt = 0.02F, float phase_period = 0.6F);
  void reset();
  // command = {vx [m/s], vy [m/s], yaw_rate [rad/s]}, each in [-1,1].
  // Physical command values are copied to the observation without rescaling.
  std::array<float, kObservationDim> build(
      const RobotState& state, const std::array<float, 3>& command,
      const std::array<float, 12>& previous_action);
  void advance();
  const std::array<float, 12>& action_offset() const noexcept;
  const std::array<float, 12>& action_scale() const noexcept;
  const std::array<float, 12>& default_joint_position() const noexcept;
  // Convert actions and clamp position requests to the XML joint limits.
  JointTargets targets(const std::array<float, 12>& raw_action) const;

 private:
  std::array<float, 12> default_position_;
  std::array<float, 12> action_offset_;
  std::array<float, 12> action_scale_;
  std::array<float, 12> joint_lower_;
  std::array<float, 12> joint_upper_;
  float control_dt_;
  float phase_period_;
  std::array<std::array<float, kFrameDim>, kHistorySize> history_{};
  float phase_{0};
  bool initialized_{false};
};

}  // namespace nazarite::him
