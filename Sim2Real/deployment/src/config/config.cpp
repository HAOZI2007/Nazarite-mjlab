#include "deployment/config.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace nazarite::deployment {
namespace {
std::string trim(const std::string& text) {
  const auto begin = text.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) return {};
  return text.substr(begin, text.find_last_not_of(" \t\r\n") - begin + 1);
}
double number(const std::string& text) {
  std::size_t used = 0;
  const double result = std::stod(text, &used);
  if (used != text.size() || !std::isfinite(result)) {
    throw std::invalid_argument("expected a finite number: " + text);
  }
  return result;
}
template <std::size_t N>
void vector(const std::string& text, std::array<float, N>& destination) {
  std::istringstream stream(text);
  std::string part;
  std::size_t index = 0;
  while (std::getline(stream, part, ',')) {
    if (index >= N) throw std::invalid_argument("too many array values");
    destination[index++] = static_cast<float>(number(trim(part)));
  }
  if (index != N || text.back() == ',') throw std::invalid_argument("wrong array length");
}
}  // namespace

Config load_config(const std::filesystem::path& path) {
  Config c;
  std::optional<float> legacy_tilt;
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open config: " + path.string());
  const auto parent = std::filesystem::absolute(path).parent_path();
  const auto resolve = [&](const std::string& text) {
    const std::filesystem::path value(text);
    return (value.is_absolute() ? value : parent / value).lexically_normal();
  };
  c.model = resolve("../models/xz2_him.onnx");
  c.calibration = resolve("../calibration/motor_offsets.txt");
  c.log = resolve("../output/control.csv");
  using Setter = std::function<void(const std::string&)>;
  std::map<std::string, Setter> setters;
  const auto scalar = [&](const char* key, auto& field) {
    setters[key] = [&field](const std::string& value) {
      const double parsed = number(value);
      using T = std::decay_t<decltype(field)>;
      if constexpr (std::is_integral_v<T>) {
        if (parsed != std::trunc(parsed) || parsed < 0 || parsed > std::numeric_limits<T>::max()) {
          throw std::invalid_argument("expected a nonnegative integer");
        }
      }
      field = static_cast<T>(parsed);
    };
  };
  setters["model"] = [&](const auto& v) { c.model = resolve(v); };
  setters["robot"] = [&](const auto& value) {
    if (value != "xz2") throw std::invalid_argument("this deployment build supports robot=xz2 only");
    c.robot = value;
  };
  setters["calibration"] = [&](const auto& v) { c.calibration = resolve(v); };
  setters["log"] = [&](const auto& v) { c.log = resolve(v); };
  for (std::size_t leg = 0; leg < 4; ++leg) {
    setters["motor.port" + std::to_string(leg)] = [&, leg](const auto& v) { c.ports[leg] = v; };
  }
  setters["imu.device"] = [&](const auto& v) { c.imu_device = v; };
  setters["gamepad.device"] = [&](const auto& v) { c.gamepad = v; };
  scalar("gamepad.button_stand", c.gamepad_buttons.stand);
  scalar("gamepad.button_policy", c.gamepad_buttons.policy);
  scalar("gamepad.button_stop", c.gamepad_buttons.stop);
  scalar("gamepad.button_back", c.gamepad_buttons.back);
  scalar("gamepad.button_down", c.gamepad_buttons.down);
  scalar("gamepad.button_damping", c.gamepad_buttons.damping);
  setters["motor.kp"] = [&](const auto& v) { vector(v, c.motor_kp); };
  setters["motor.kd"] = [&](const auto& v) { vector(v, c.motor_kd); };
  setters["imu.sensor_to_body_wxyz"] = [&](const auto& v) { vector(v, c.sensor_to_body); };
  setters["command.max"] = [&](const auto& v) { vector(v, c.max_command); };
  setters["stand.target"] = [&](const auto& v) { vector(v, c.stand_target); };
  setters["stand.expected_pose"] = [&](const auto& v) { vector(v, c.stand_expected); };
  setters["imu.quaternion_inverse"] = [&](const auto& v) {
    if (v != "true" && v != "false") throw std::invalid_argument("expected true/false");
    c.quaternion_inverse = v == "true";
  };
  scalar("motor.baud", c.motor_baud);
  scalar("motor.response_timeout_ms", c.motor_timeout_ms);
  scalar("imu.baud", c.imu_baud);
  scalar("imu.gyro_scale", c.gyro_scale);
  scalar("command.slew", c.command_slew);
  scalar("stand.min_seconds", c.stand_min_seconds);
  scalar("stand.max_speed", c.stand_speed);
  scalar("stand.max_acceleration", c.stand_acceleration);
  scalar("stand.gain_seconds", c.gain_seconds);
  scalar("stand.initial_gain_scale", c.initial_gain_scale);
  scalar("motor.kp_scale", c.kp_scale);
  scalar("motor.kd_scale", c.kd_scale);
  scalar("stand.settle_seconds", c.settle_seconds);
  scalar("stand.settle_timeout", c.settle_timeout);
  scalar("stand.position_tolerance", c.settle_position);
  scalar("stand.speed_tolerance", c.settle_speed);
  scalar("policy.blend_seconds", c.blend_seconds);
  scalar("policy.max_initial_delta", c.handover_max_delta);
  scalar("down.min_seconds", c.down_min_seconds);
  scalar("down.max_speed", c.down_speed);
  scalar("down.max_acceleration", c.down_acceleration);
  scalar("damping.kd", c.damping_kd);
  scalar("safety.startup_timeout", c.startup_timeout);
  scalar("safety.feedback_max_age_ms", c.feedback_max_age_ms);
  scalar("safety.imu_max_age_ms", c.imu_max_age_ms);
  scalar("safety.max_cycle_gap_ms", c.max_cycle_gap_ms);
  scalar("safety.max_consecutive_overruns", c.max_consecutive_overruns);
  scalar("safety.tilt_window_samples", c.tilt_window_samples);
  scalar("safety.tilt_trigger_samples", c.tilt_trigger_samples);
  setters["safety.max_tilt_rad"] = [&](const auto& v) { legacy_tilt = static_cast<float>(number(v)); };
  scalar("safety.max_roll_rad", c.max_roll);
  scalar("safety.max_pitch_rad", c.max_pitch);
  scalar("safety.max_joint_speed", c.max_joint_speed);
  scalar("safety.max_target_speed", c.max_target_speed);
  setters["safety.tracking_error_enabled"] = [&](const auto& v) {
    if (v != "true" && v != "false") throw std::invalid_argument("expected true/false");
    c.tracking_error_enabled = v == "true";
  };
  scalar("safety.max_tracking_error", c.max_tracking_error);
  scalar("safety.tracking_warn_seconds", c.tracking_warn_seconds);
  scalar("safety.joint_limit_slack", c.joint_limit_slack);
  scalar("safety.max_torque_nm", c.max_torque);
  scalar("safety.max_driver_temp_c", c.max_driver_temp);
  scalar("safety.max_winding_temp_c", c.max_winding_temp);

  std::string line;
  std::set<std::string> seen;
  int line_number = 0;
  while (std::getline(file, line)) {
    ++line_number;
    line = trim(line.substr(0, line.find('#')));
    if (line.empty()) continue;
    const auto equal = line.find('=');
    const auto key = trim(line.substr(0, equal));
    if (equal == std::string::npos || !setters.count(key) || !seen.insert(key).second) {
      throw std::invalid_argument("unknown, duplicate or malformed config key at line " +
                                  std::to_string(line_number) + ": " + key);
    }
    const auto value = trim(line.substr(equal + 1));
    if (value.empty()) throw std::invalid_argument("empty config value: " + key);
    try { setters.at(key)(value); }
    catch (const std::exception& e) { throw std::invalid_argument(key + ": " + e.what()); }
  }
  if (legacy_tilt) {
    if (!std::isfinite(*legacy_tilt) || *legacy_tilt <= 0 || *legacy_tilt > 1.5F) {
      throw std::invalid_argument("invalid legacy safety.max_tilt_rad");
    }
    if (!seen.count("safety.max_roll_rad")) c.max_roll = *legacy_tilt;
    if (!seen.count("safety.max_pitch_rad")) c.max_pitch = *legacy_tilt;
  }
  validate_config(c);
  return c;
}

void validate_config(const Config& c) {
  c.gamepad_buttons.validate();
  const auto positive = [](double value) { return std::isfinite(value) && value > 0; };
  for (double value : {c.stand_min_seconds, double(c.stand_speed), double(c.stand_acceleration),
       c.gain_seconds, double(c.kp_scale), double(c.kd_scale), c.settle_seconds,
       c.settle_timeout, double(c.settle_position), double(c.settle_speed),
       c.blend_seconds, double(c.handover_max_delta), c.startup_timeout,
       double(c.max_roll), double(c.max_pitch), double(c.max_joint_speed), double(c.max_target_speed),
       double(c.max_tracking_error), double(c.max_torque), double(c.max_driver_temp),
       double(c.max_winding_temp), double(c.gyro_scale), double(c.command_slew),
       c.down_min_seconds, double(c.down_speed), double(c.down_acceleration),
       double(c.damping_kd), c.tracking_warn_seconds}) {
    if (!positive(value)) throw std::invalid_argument("config limits/times must be finite and positive");
  }
  if (c.motor_baud != 6000000 && c.motor_baud != 4000000) {
    throw std::invalid_argument("motor.baud must be 6000000 or 4000000");
  }
  if (c.motor_timeout_ms < 1 || c.motor_timeout_ms > 20 || c.imu_baud != 921600 ||
      c.feedback_max_age_ms < 20 || c.feedback_max_age_ms > 100 ||
      c.imu_max_age_ms < 10 || c.imu_max_age_ms > 100 ||
      c.max_cycle_gap_ms < 20 || c.max_cycle_gap_ms > 100 ||
      c.max_consecutive_overruns < 1 || c.max_consecutive_overruns > 10 ||
      c.tilt_window_samples < 1 || c.tilt_window_samples > 100 ||
      c.tilt_trigger_samples < 1 || c.tilt_trigger_samples > c.tilt_window_samples ||
      c.initial_gain_scale <= 0 ||
      c.initial_gain_scale > 1 || !std::isfinite(c.initial_gain_scale) ||
      c.max_roll > 1.5F || c.max_pitch > 1.5F || c.joint_limit_slack < 0 || c.joint_limit_slack > 0.2F ||
      !std::isfinite(c.joint_limit_slack)) {
    throw std::invalid_argument("config value exceeds supported range; see README");
  }
  float norm = 0;
  for (float v : c.sensor_to_body) norm += v * v;
  if (!std::isfinite(norm) || std::abs(norm - 1) > 0.02F) {
    throw std::invalid_argument("imu.sensor_to_body_wxyz must be a unit quaternion");
  }
  for (float v : c.max_command) {
    if (!std::isfinite(v) || v < 0 || v > 1) throw std::invalid_argument("command.max outside [0,1]");
  }
  std::set<std::string> devices;
  for (const auto& port : c.ports) {
    if (port.empty() || !devices.insert(port).second) {
      throw std::invalid_argument("four different motor ports are required");
    }
  }
  if (c.imu_device.empty() || devices.count(c.imu_device) || c.gamepad.empty()) {
    throw std::invalid_argument("IMU/gamepad path invalid or shared with motor port");
  }
  for (std::size_t i = 0; i < 12; ++i) {
    const float kp = c.motor_kp[i] * c.kp_scale;
    const float kd = c.motor_kd[i] * c.kd_scale;
    if (!positive(kp) || !positive(kd)) throw std::invalid_argument("motor gains must be positive and finite");
    // Validate the final gains against the actual IM6014 wire format before IO.
    (void)motor::position_command(static_cast<std::uint8_t>(i), 0, kp, kd);
    (void)motor::velocity_command(static_cast<std::uint8_t>(i), 0, c.damping_kd);
    if (!std::isfinite(c.stand_target[i]) || c.stand_target[i] < c.joint_lower[i] ||
        c.stand_target[i] > c.joint_upper[i] ||
        !std::isfinite(c.stand_expected[i]) || c.stand_expected[i] < c.joint_lower[i] ||
        c.stand_expected[i] > c.joint_upper[i]) {
      throw std::invalid_argument("stand.target outside XML joint limits at index " + std::to_string(i));
    }
  }
}

}  // namespace nazarite::deployment
