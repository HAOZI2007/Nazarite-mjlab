#pragma once

#include "../../xz1/motor_control/async_motor_system.hpp"

#include <array>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace nazarite::xz1::calibration {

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

using XmlAngles = std::array<std::optional<double>, motor::kXz1MotorCount>;
using MotorDirections = std::array<std::optional<int>, motor::kXz1MotorCount>;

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

  std::array<MotorView, motor::kXz1MotorCount> snapshot() const;
  bool mock_mode() const { return mock_; }
  void set_frozen(std::size_t motor_id, bool frozen);
  GeneratedCalibration generate(const XmlAngles& xml_angles,
                                const MotorDirections& directions);

 private:
  std::unique_ptr<motor::AsyncMotorSystem> bus_;
  bool mock_{false};
  std::string output_dir_;
  mutable std::mutex freeze_mutex_;
  std::array<std::optional<float>, motor::kXz1MotorCount> frozen_angles_{};
  std::chrono::steady_clock::time_point mock_started_{};
};

}  // namespace nazarite::xz1::calibration
