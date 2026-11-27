#pragma once

#include "deployment/types.hpp"

#include <filesystem>

namespace nazarite::xz1::deployment {

class Calibration {
 public:
  static Calibration load(const std::filesystem::path& path);
  static Calibration identity_for_mock();
  float joint_position(std::size_t i, float encoder) const;
  float joint_velocity(std::size_t i, float encoder_speed) const;
  float encoder_target(std::size_t i, float joint) const;

 private:
  std::array<int, 12> sign_{};
  Joints offset_{};
};

motor::MotorCommands motor_commands(const Output& output, const Calibration& calibration);

}  // namespace nazarite::xz1::deployment
