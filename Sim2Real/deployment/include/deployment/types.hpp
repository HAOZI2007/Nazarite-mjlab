#pragma once

#include "him/xz1_him.hpp"
#include "motor_control/async_motor_system.hpp"

#include <array>
#include <chrono>
#include <string>

namespace nazarite::xz1::deployment {

using Clock = std::chrono::steady_clock;
using Joints = std::array<float, 12>;
using Observation = std::array<float, him::kObservationDim>;

struct Input {
  std::array<float, 3> velocity{};  // vx [m/s], vy [m/s], yaw_rate [rad/s].
  bool stand{false};
  bool policy{false};
  bool stop{false};
};

struct State {
  him::RobotState robot;
  motor::AsyncSystemSnapshot motors;
  bool ready{false};
  Clock::time_point imu_time{};
  std::string error;
};

enum class Stage { Waiting, GainRamp, Standing, Settling, Ready, Blending, Policy };
const char* stage_name(Stage stage);

struct Output {
  Stage stage{Stage::Waiting};
  bool enabled{false};
  Joints target{};  // XML joint coordinates, never raw encoder coordinates.
  Joints kp{};
  Joints kd{};
  Joints action{};
  std::array<float, 3> command{};  // Applied vx [m/s], vy [m/s], yaw_rate [rad/s].
  double inference_ms{0};
};

}  // namespace nazarite::xz1::deployment
