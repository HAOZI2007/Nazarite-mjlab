#pragma once

#include "deployment/types.hpp"

#include <filesystem>

namespace nazarite::deployment {

class Calibration {
 public:
  static Calibration load(const std::filesystem::path& path);
  static Calibration identity_for_mock();
  void resolve_angle_branch(std::size_t i, float encoder, float lower, float upper);
  bool angle_branch_resolved(std::size_t i) const;
  int angle_branch_turns(std::size_t i) const;
  float joint_position(std::size_t i, float encoder) const;
  float joint_velocity(std::size_t i, float encoder_speed) const;
  float encoder_target(std::size_t i, float joint) const;

 private:
  std::array<int, 12> sign_{};
  Joints offset_{};
  std::array<int, 12> branch_turns_{};
  std::array<bool, 12> branch_resolved_{};
};

motor::MotorCommands motor_commands(const Output& output, const Calibration& calibration);

}  // namespace nazarite::deployment
