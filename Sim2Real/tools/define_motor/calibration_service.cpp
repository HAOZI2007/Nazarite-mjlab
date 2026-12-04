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
#include <thread>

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
  if (!mock_) {
    for (std::size_t leg = 0; leg < motor::kXz1LegCount; ++leg) {
      if (devices[leg].empty()) continue;
      connections_[leg] = std::make_unique<motor::Connection>(
          devices[leg], baud, static_cast<std::uint8_t>(leg * motor::kMotorsPerLeg), 20);
    }
    for (std::size_t leg = 0; leg < motor::kXz1LegCount; ++leg) {
      if (connections_[leg]) workers_[leg] = std::thread(&MotorCalibrationService::poll_leg, this, leg);
    }
  }
}

MotorCalibrationService::~MotorCalibrationService() {
  stopping_.store(true);
  for (auto& worker : workers_) {
    if (worker.joinable()) worker.join();
  }
}

void MotorCalibrationService::poll_leg(std::size_t leg) noexcept {
  auto next_cycle = std::chrono::steady_clock::now();
  while (!stopping_.load()) {
    for (std::size_t offset = 0; offset < motor::kMotorsPerLeg; ++offset) {
      if (stopping_.load()) return;
      const auto id = leg * motor::kMotorsPerLeg + offset;
      motor::Command command{};
      command.motor_id = static_cast<std::uint8_t>(id);
      try {
        const auto value = connections_[leg]->transact(command);
        std::lock_guard<std::mutex> lock(state_mutex_);
        feedback_[id] = value;
        has_feedback_[id] = true;
        feedback_time_[id] = std::chrono::steady_clock::now();
      } catch (...) {
        // A missing or faulty motor must not stop polling the other IDs.
      }
    }
    next_cycle += std::chrono::milliseconds(20);
    std::this_thread::sleep_until(next_cycle);
    if (next_cycle < std::chrono::steady_clock::now()) {
      next_cycle = std::chrono::steady_clock::now();
    }
  }
}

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
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (std::size_t id = 0; id < result.size(); ++id) {
      result[id].has_feedback = has_feedback_[id];
      if (!result[id].has_feedback) continue;
      const auto& feedback = feedback_[id];
      result[id].live_angle_rad = feedback.position_rad;
      result[id].angle_rad = feedback.position_rad;
      result[id].speed_rad_s = feedback.speed_rad_s;
      result[id].torque_nm = feedback.torque_nm;
      result[id].warning = feedback.warning != 0;
      result[id].error = feedback.error != 0;
      result[id].stale = now - feedback_time_[id] >
                         std::chrono::milliseconds(150);
    }
  }
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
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
    std::lock_guard<std::mutex> lock(state_mutex_);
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
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (!frozen_angles_[motor_id]) {
    frozen_angles_[motor_id] = motor_view.live_angle_rad;
  }
}

GeneratedCalibration MotorCalibrationService::generate(
    const XmlAngles& xml_angles, const MotorDirections& directions) {
  const auto feedback = snapshot();
  bool any_angle = false;
  for (std::size_t id = 0; id < feedback.size(); ++id) {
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
    if (xml_angles[id]) {
      any_angle = true;
      if (!feedback[id].frozen &&
          (!feedback[id].has_feedback || feedback[id].stale || feedback[id].error ||
           feedback[id].warning)) {
        throw std::runtime_error("motor ID " + std::to_string(id) +
                                 " needs fresh, healthy feedback");
      }
      if (!feedback[id].frozen) {
        throw std::runtime_error("freeze motor ID " + std::to_string(id) +
                                 " before generating its offset");
      }
    }
  }
  if (!any_angle) throw std::invalid_argument("enter at least one XML angle to calibrate");

  std::ostringstream content;
  content << "# XZ1 IM6014 motor calibration\n"
          << "# format_version: 2\n"
          << "# offset convention: xml_angle_rad = sign * feedback_angle_rad + offset_rad\n"
          << "# motor target: feedback_target_rad = sign * (xml_target_rad - offset_rad)\n"
          << "# velocity convention: xml_velocity_rad_s = sign * feedback_velocity_rad_s\n"
          << "# sign: +1 same direction as XML joint; -1 opposite; null uncalibrated\n"
          << "# uncalibrated IDs are exported as null in every data column\n"
          << "# id sign feedback_angle_rad xml_angle_rad offset_rad feedback_angle_deg "
             "xml_angle_deg offset_deg source\n";
  for (std::size_t id = 0; id < feedback.size(); ++id) {
    const auto xml = xml_angles[id];
    if (!xml) {
      content << id << " null null null null null null null null\n";
      continue;
    }
    const double measured = feedback[id].angle_rad;
    const auto offset = *xml - *directions[id] * measured;
    const auto measured_deg = measured * 180.0 / kPi;
    const double xml_deg = *xml * 180.0 / kPi;
    const double offset_deg = offset * 180.0 / kPi;
    content << id << ' ' << *directions[id]
            << ' ' << std::fixed << std::setprecision(9) << measured << ' '
            << optional_value(xml) << ' ' << offset << ' '
            << measured_deg << ' ' << xml_deg << ' '
            << offset_deg << " frozen\n";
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
