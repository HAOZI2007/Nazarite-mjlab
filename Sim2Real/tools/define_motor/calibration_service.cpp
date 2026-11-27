#include "calibration_service.hpp"

#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace nazarite::xz1::calibration {
namespace {
constexpr double kPi = 3.14159265358979323846;

std::string timestamp() {
  const auto now = std::chrono::system_clock::now();
  const auto time = std::chrono::system_clock::to_time_t(now);
  std::tm local{};
  localtime_r(&time, &local);
  std::ostringstream output;
  output << std::put_time(&local, "%Y%m%d_%H%M%S");
  return output.str();
}

std::string optional_value(const std::optional<double>& value) {
  if (!value) return "null";
  std::ostringstream output;
  output << std::fixed << std::setprecision(9) << *value;
  return output.str();
}
}  // namespace

MotorCalibrationService::MotorCalibrationService(
    const motor::LegDevices& devices, int baud, bool mock,
    std::string output_dir)
    : mock_(mock), output_dir_(std::move(output_dir)) {
  if (output_dir_.empty()) throw std::invalid_argument("output directory is empty");
  std::filesystem::create_directories(output_dir_);
  mock_started_ = std::chrono::steady_clock::now();
  if (!mock_) bus_ = std::make_unique<motor::AsyncMotorSystem>(
      devices, baud, motor::kActionIndexMotorIds, 20);
}

MotorCalibrationService::~MotorCalibrationService() = default;

std::array<MotorView, motor::kXz1MotorCount>
MotorCalibrationService::snapshot() const {
  std::array<MotorView, motor::kXz1MotorCount> result{};
  if (mock_) {
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - mock_started_).count();
    for (std::size_t id = 0; id < result.size(); ++id) {
      result[id].has_feedback = true;
      result[id].live_angle_rad = static_cast<float>(0.05 * id + 0.01 * seconds);
      result[id].angle_rad = result[id].live_angle_rad;
      result[id].speed_rad_s = 0.0F;
      result[id].stale = false;
    }
  } else {
    const auto state = bus_->snapshot();
    const auto now = std::chrono::steady_clock::now();
    for (std::size_t id = 0; id < result.size(); ++id) {
      result[id].has_feedback = state.has_feedback[id];
      if (!result[id].has_feedback) continue;
      const auto& feedback = state.feedback[id];
      result[id].live_angle_rad = feedback.position_rad;
      result[id].angle_rad = feedback.position_rad;
      result[id].speed_rad_s = feedback.speed_rad_s;
      result[id].torque_nm = feedback.torque_nm;
      result[id].warning = feedback.warning != 0;
      result[id].error = feedback.error != 0;
      result[id].stale = now - state.feedback_time[id] >
                         std::chrono::milliseconds(150);
    }
  }
  {
    std::lock_guard<std::mutex> lock(freeze_mutex_);
    for (std::size_t id = 0; id < result.size(); ++id) {
      if (frozen_angles_[id]) {
        result[id].angle_rad = *frozen_angles_[id];
        result[id].frozen = true;
      }
    }
  }
  return result;
}

void MotorCalibrationService::set_frozen(std::size_t motor_id, bool frozen) {
  if (motor_id >= motor::kXz1MotorCount) {
    throw std::out_of_range("motor ID outside 0-11");
  }
  if (!frozen) {
    std::lock_guard<std::mutex> lock(freeze_mutex_);
    frozen_angles_[motor_id].reset();
    return;
  }

  const auto state = snapshot();
  const auto& motor_view = state[motor_id];
  if (!motor_view.has_feedback || motor_view.stale || motor_view.error ||
      motor_view.warning) {
    throw std::runtime_error("cannot freeze motor ID " + std::to_string(motor_id) +
                             ": fresh, healthy feedback is required");
  }
  std::lock_guard<std::mutex> lock(freeze_mutex_);
  if (!frozen_angles_[motor_id]) {
    frozen_angles_[motor_id] = motor_view.live_angle_rad;
  }
}

GeneratedCalibration MotorCalibrationService::generate(
    const XmlAngles& xml_angles, const MotorDirections& directions) {
  const auto feedback = snapshot();
  for (std::size_t id = 0; id < feedback.size(); ++id) {
    if ((!feedback[id].frozen &&
         (!feedback[id].has_feedback || feedback[id].stale || feedback[id].error ||
          feedback[id].warning)) ||
        (!feedback[id].frozen && !std::isfinite(feedback[id].live_angle_rad))) {
      throw std::runtime_error("feedback for motor ID " + std::to_string(id) +
                               " is unavailable, stale, or reports a fault");
    }
    if (xml_angles[id] && !std::isfinite(*xml_angles[id])) {
      throw std::invalid_argument("XML angle is not finite for motor ID " +
                                  std::to_string(id));
    }
    if (directions[id] && *directions[id] != 1 && *directions[id] != -1) {
      throw std::invalid_argument("direction must be +1 or -1 for motor ID " +
                                  std::to_string(id));
    }
    if (xml_angles[id] && !directions[id]) {
      throw std::invalid_argument("select direction (+1/-1) for motor ID " +
                                  std::to_string(id));
    }
    if (xml_angles[id] && !feedback[id].frozen) {
      throw std::runtime_error("freeze motor ID " + std::to_string(id) +
                               " before generating its offset");
    }
  }

  std::ostringstream content;
  content << "# XZ1 IM6014 motor calibration\n"
          << "# format_version: 2\n"
          << "# offset convention: xml_angle_rad = sign * feedback_angle_rad + offset_rad\n"
          << "# motor target: feedback_target_rad = sign * (xml_target_rad - offset_rad)\n"
          << "# velocity convention: xml_velocity_rad_s = sign * feedback_velocity_rad_s\n"
          << "# sign: +1 same direction as XML joint; -1 opposite; null uncalibrated\n"
          << "# null means no XML angle was entered; no offset is generated\n"
          << "# id sign feedback_angle_rad xml_angle_rad offset_rad feedback_angle_deg "
             "xml_angle_deg offset_deg source\n";
  for (std::size_t id = 0; id < feedback.size(); ++id) {
    const double measured = feedback[id].angle_rad;
    const auto xml = xml_angles[id];
    const auto offset = xml ? std::optional<double>(*xml - *directions[id] * measured)
                            : std::nullopt;
    const auto measured_deg = measured * 180.0 / kPi;
    const auto xml_deg = xml ? std::optional<double>(*xml * 180.0 / kPi) : std::nullopt;
    const auto offset_deg = offset ? std::optional<double>(*offset * 180.0 / kPi)
                                   : std::nullopt;
    content << id << ' ' << (directions[id] ? std::to_string(*directions[id]) : "null")
            << ' ' << std::fixed << std::setprecision(9) << measured << ' '
            << optional_value(xml) << ' ' << optional_value(offset) << ' '
            << measured_deg << ' ' << optional_value(xml_deg) << ' '
            << optional_value(offset_deg) << ' '
            << (feedback[id].frozen ? "frozen" : "live") << '\n';
  }

  GeneratedCalibration result;
  result.filename = "motor_offsets_" + timestamp() + ".txt";
  result.content = content.str();
  std::ofstream file(std::filesystem::path(output_dir_) / result.filename,
                     std::ios::binary | std::ios::trunc);
  if (!file) throw std::runtime_error("cannot create calibration output file");
  file << result.content;
  if (!file) throw std::runtime_error("cannot write calibration output file");
  return result;
}

}  // namespace nazarite::xz1::calibration
