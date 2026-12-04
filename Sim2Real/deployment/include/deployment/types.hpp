#pragma once

#include "deployment/him.hpp"
#include "imu/dm_imu.hpp"
#include "motor_control/async_motor_system.hpp"
#include "remote_controler/evdev_gamepad.hpp"

#include <array>
#include <chrono>
#include <string>

namespace nazarite::deployment {

namespace him = nazarite::him;
namespace motor = nazarite::xz1::motor;
namespace imu = nazarite::xz1::imu;
namespace controller = nazarite::xz1::controller;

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

}  // namespace nazarite::deployment
