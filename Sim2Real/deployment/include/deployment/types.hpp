#pragma once

#include "deployment/him.hpp"
#include "imu/dm_imu.hpp"
#include "motor_control/async_motor_system.hpp"
#include "remote_control/evdev_gamepad.hpp"

#include <array>
#include <chrono>
#include <string>

namespace nazarite::deployment {

namespace him = nazarite::him;
namespace motor = nazarite::hardware::motor;
namespace imu = nazarite::hardware::imu;
namespace controller = nazarite::hardware::controller;

using Clock = std::chrono::steady_clock;
using Joints = std::array<float, 12>;
using Observation = std::array<float, him::kObservationDim>;

struct Input {
  std::array<float, 3> velocity{};  // vx [m/s], vy [m/s], yaw_rate [rad/s].
  bool stand{false};
  bool policy{false};
  bool down{false};
  bool damping{false};
  bool stop{false};
};

struct State {
  him::RobotState robot;
  motor::AsyncSystemSnapshot motors;
  bool ready{false};
  Clock::time_point imu_time{};
  std::string error;
};

enum class Stage { Waiting, GainRamp, Standing, Settling, Ready, Blending, Policy, Lowering, Damping };
const char* stage_name(Stage stage);

struct SafetyStatus {
  float roll_rad{0};
  float pitch_rad{0};
  bool roll_warning{false};
  bool pitch_warning{false};
  std::array<bool, 12> joint_angle_warning{};
  std::array<bool, 12> joint_speed_warning{};
  std::array<bool, 12> feedback_torque_warning{};
  bool stand_blocked{false};  // Stand request ignored while joints are moving.
  Joints tracking_error{};  // Previous applied target minus current feedback.
  Joints tracking_seconds{};
  std::array<bool, 12> tracking_warning{};
};

struct Output {
  Stage stage{Stage::Waiting};
  bool enabled{false};
  Joints target{};  // XML joint coordinates, never raw encoder coordinates.
  Joints requested_target{};  // Before range limiting/blending/slew limiting.
  std::array<bool, 12> range_limited{};
  std::array<bool, 12> slew_limited{};
  Joints kp{};
  Joints kd{};
  Joints estimated_pd_torque{};  // At current raw feedback, output-axis N*m.
  std::array<bool, 12> estimated_torque_warning{};
  Joints action{};
  std::array<float, 3> command{};  // Applied vx [m/s], vy [m/s], yaw_rate [rad/s].
  double inference_ms{0};
  SafetyStatus safety;
};

}  // namespace nazarite::deployment
