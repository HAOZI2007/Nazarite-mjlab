#pragma once

#include "deployment/types.hpp"
#include "deployment/xz2_profile.hpp"

#include <filesystem>

namespace nazarite::deployment {

struct Config {
  std::string robot{"xz2"};
  float control_dt{0.02F};
  float phase_period{0.6F};
  Joints default_joint_position{him::xz2_config::kDefaultJointPosition};
  Joints action_offset{him::xz2_config::kActionOffset};
  Joints action_scale{him::xz2_config::kActionScale};
  Joints kp{him::xz2_config::kKp};
  Joints kd{him::xz2_config::kKd};
  // Runtime gains; kp/kd above remain the ONNX training contract.
  Joints motor_kp{him::xz2_config::kKp};
  Joints motor_kd{him::xz2_config::kKd};
  Joints joint_lower{him::xz2_config::kJointLower};
  Joints joint_upper{him::xz2_config::kJointUpper};
  std::filesystem::path model;
  std::filesystem::path calibration;
  std::filesystem::path log;
  motor::LegDevices ports{"/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyUSB2", "/dev/ttyUSB3"};
  int motor_baud{6000000};
  int motor_timeout_ms{5};
  std::string imu_device{"/dev/ttyUSB4"};
  int imu_baud{921600};
  float gyro_scale{0.017453292519943295F};
  std::array<float, 4> sensor_to_body{1, 0, 0, 0};
  bool quaternion_inverse{false};
  std::string gamepad{"none"};
  controller::GamepadButtons gamepad_buttons;
  // Absolute limits: vx [m/s], vy [m/s], yaw_rate [rad/s].
  std::array<float, 3> max_command{1.0F, 1.0F, 1.0F};
  float command_slew{0.5F};  // vx/vy [m/s^2], yaw_rate [rad/s^2].

  // Commanded standing pose, including the training servo's static compensation.
  Joints stand_target{him::xz2_config::kStandTarget};
  Joints stand_expected{him::xz2_config::kDefaultJointPosition};
  double stand_min_seconds{3};
  float stand_speed{0.5F};
  float stand_acceleration{1};
  double gain_seconds{1.5};
  float initial_gain_scale{0.1F};
  float kp_scale{1};
  float kd_scale{1};
  double settle_seconds{1};
  double settle_timeout{15};
  float settle_position{0.05F};
  float settle_speed{0.1F};
  double blend_seconds{1.5};
  float handover_max_delta{0.5F};  // Legacy config compatibility; blend/slew limits now apply.
  double down_min_seconds{3};
  float down_speed{1};
  float down_acceleration{1};
  float damping_kd{1.8F};

  double startup_timeout{5};
  int feedback_max_age_ms{60};
  int imu_max_age_ms{50};
  int max_cycle_gap_ms{60};
  int max_consecutive_overruns{3};
  int tilt_window_samples{10};
  int tilt_trigger_samples{5};
  float max_roll{1.04719755F};
  float max_pitch{1.04719755F};
  float max_joint_speed{15};  // Feedback warning, policy input clamp, target slew upper bound.
  float max_target_speed{10};
  bool tracking_error_enabled{false};  // Legacy key, no longer enables STOP.
  float max_tracking_error{0.6F};
  double tracking_warn_seconds{0.2};
  float joint_limit_slack{0.05F};
  float max_torque{31.7F};  // Torque warning threshold only; no STOP or gain reduction.
  float max_driver_temp{70};
  float max_winding_temp{90};
};

Config load_config(const std::filesystem::path& path);
void validate_config(const Config& config);

}  // namespace nazarite::deployment
