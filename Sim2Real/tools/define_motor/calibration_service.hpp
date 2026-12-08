#pragma once

#include "../../hardware/motor_control/async_motor_system.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace nazarite::tools::motor_calibration {

namespace motor = nazarite::hardware::motor;

struct MotorView {
  bool has_feedback{false};
  float live_angle_rad{0.0F};
  float angle_rad{0.0F};
  float speed_rad_s{0.0F};
  float torque_nm{0.0F};
  bool warning{false};
  bool error{false};
  bool stale{true};
  bool frozen{false};
};

using XmlAngles = std::array<std::optional<double>, motor::kMotorCount>;
using MotorDirections = std::array<std::optional<int>, motor::kMotorCount>;

struct GeneratedCalibration {
  std::string filename;
  std::string content;
};

class MotorCalibrationService {
 public:
  MotorCalibrationService(const motor::LegDevices& devices, int baud,
                           bool mock, std::string output_dir);
  ~MotorCalibrationService();

  MotorCalibrationService(const MotorCalibrationService&) = delete;
  MotorCalibrationService& operator=(const MotorCalibrationService&) = delete;

  std::array<MotorView, motor::kMotorCount> snapshot() const;
  bool mock_mode() const { return mock_; }
  void set_frozen(std::size_t motor_id, bool frozen);
  GeneratedCalibration generate(const XmlAngles& xml_angles,
                                const MotorDirections& directions);

 private:
  void poll_leg(std::size_t leg) noexcept;

  std::array<std::unique_ptr<motor::Connection>, motor::kLegCount> connections_{};
  std::array<std::thread, motor::kLegCount> workers_{};
  std::atomic<bool> stopping_{false};
  bool mock_{false};
  std::string output_dir_;
  mutable std::mutex state_mutex_;
  std::array<motor::Feedback, motor::kMotorCount> feedback_{};
  std::array<bool, motor::kMotorCount> has_feedback_{};
  std::array<std::chrono::steady_clock::time_point, motor::kMotorCount>
      feedback_time_{};
  std::array<std::optional<float>, motor::kMotorCount> frozen_angles_{};
  std::chrono::steady_clock::time_point mock_started_{};
};

}  // namespace nazarite::tools::motor_calibration
