#include "motor_control/async_motor_system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
namespace motor = nazarite::hardware::motor;
using Clock = std::chrono::steady_clock;
constexpr std::size_t kJoints = motor::kMotorCount;
constexpr double kTwoPi = 6.28318530717958647692;
constexpr std::array<const char*, kJoints> kJointNames{
    "FL_hip_joint",   "FL_thigh_joint", "FL_shank_joint",
    "FR_hip_joint",   "FR_thigh_joint", "FR_shank_joint",
    "RR_hip_joint",   "RR_thigh_joint", "RR_shank_joint",
    "RL_hip_joint",   "RL_thigh_joint", "RL_shank_joint"};
std::atomic<bool> interrupted{false};

struct Config {
  motor::LegDevices ports{};
  int baud{6000000};
  int response_timeout_ms{3};
  int period_ms{5};
  int stale_target_ms{25};
  int max_feedback_age_ms{10};
  int max_cycle_jitter_ms{1};
  int max_driver_temp_c{70};
  int max_winding_temp_c{90};
  std::string calibration_file;
  motor::MotorIdMap motor_ids{motor::kActionIndexMotorIds};
  std::array<float, kJoints> kp{};
  std::array<float, kJoints> kd{};
  std::array<float, kJoints> lower{};
  std::array<float, kJoints> upper{};
  float max_joint_speed{10};
  float max_target_speed{8};
  float max_tracking_error{0.4F};
  float max_feedback_torque{25};
  float start_tolerance{0.12F};
  double preposition_min_seconds{3.0};
  double preposition_max_speed{0.5};
  double preposition_max_acceleration{1.0};
  double preposition_gain_seconds{1.5};
  float preposition_initial_gain_scale{0.1F};
  double preposition_settle_seconds{1.0};
  double preposition_settle_timeout{15.0};
  float preposition_position_tolerance{0.05F};
  float preposition_speed_tolerance{0.1F};
  float preposition_start_angle_margin{0.35F};
};

struct Calibration {
  std::array<int, kJoints> sign{};
  std::array<float, kJoints> offset{};
  std::array<int, kJoints> branch_turns{};
  std::array<bool, kJoints> branch_resolved{};

  void resolve_angle_branch(std::size_t i, float encoder, float lower, float upper) {
    if (!std::isfinite(encoder) || lower >= upper) {
      throw std::invalid_argument("invalid feedback or joint range resolving angle branch");
    }
    const double calibrated = sign.at(i) * static_cast<double>(encoder) + offset.at(i);
    const double first_value = std::ceil((calibrated - (upper + 1e-4)) / kTwoPi);
    const double last_value = std::floor((calibrated - (lower - 1e-4)) / kTwoPi);
    if (!std::isfinite(first_value) || !std::isfinite(last_value) ||
        first_value < std::numeric_limits<int>::min() ||
        last_value > std::numeric_limits<int>::max()) {
      throw std::runtime_error("angle branch turn count out of range for ID " +
                               std::to_string(i));
    }
    const int first = static_cast<int>(first_value);
    const int last = static_cast<int>(last_value);
    if (first < last) {
      throw std::runtime_error("multiple 2pi-equivalent angles lie within joint range for ID " +
                               std::to_string(i));
    }
    int turns = first;
    if (first > last) {
      const double center_turns =
          (calibrated - (static_cast<double>(lower) + upper) / 2) / kTwoPi;
      const double nearest = std::round(center_turns);
      if (std::abs(std::abs(center_turns - nearest) - 0.5) < 1e-4 / kTwoPi ||
          nearest < std::numeric_limits<int>::min() ||
          nearest > std::numeric_limits<int>::max()) {
        throw std::runtime_error("ambiguous/out-of-range angle branch for ID " +
                                 std::to_string(i));
      }
      turns = static_cast<int>(nearest);
    }
    branch_turns[i] = turns;
    branch_resolved[i] = true;
  }

  float position(std::size_t i, float motor_position) const {
    if (!branch_resolved.at(i)) throw std::logic_error("angle branch is unresolved");
    return sign[i] * motor_position + offset[i] -
           static_cast<float>(kTwoPi * branch_turns[i]);
  }
  float velocity(std::size_t i, float motor_velocity) const {
    return sign[i] * motor_velocity;
  }
  float target(std::size_t i, float xml_position) const {
    if (!branch_resolved.at(i)) throw std::logic_error("angle branch is unresolved");
    return sign[i] * (xml_position + static_cast<float>(kTwoPi * branch_turns[i]) - offset[i]);
  }
};

struct TargetRow {
  double time_s{};
  std::array<float, kJoints> position{};
};

std::string trim(const std::string& value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

double number(const std::string& value) {
  std::size_t used = 0;
  const double result = std::stod(value, &used);
  if (used != value.size() || !std::isfinite(result)) {
    throw std::invalid_argument("expected finite number: " + value);
  }
  return result;
}

template <std::size_t N>
std::array<float, N> float_array(const std::string& value) {
  std::array<float, N> result{};
  std::istringstream stream(value);
  std::string part;
  std::size_t index = 0;
  while (std::getline(stream, part, ',')) {
    if (index == N) throw std::invalid_argument("too many array values");
    result[index++] = static_cast<float>(number(trim(part)));
  }
  if (index != N || value.empty() || value.back() == ',') {
    throw std::invalid_argument("wrong array length");
  }
  return result;
}

Config load_config(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open collector config: " + path.string());
  Config config;
  const auto parent = std::filesystem::absolute(path).parent_path();
  std::map<std::string, std::string> values;
  std::string line;
  while (std::getline(input, line)) {
    line = trim(line.substr(0, line.find('#')));
    if (line.empty()) continue;
    const auto equal = line.find('=');
    if (equal == std::string::npos) throw std::invalid_argument("invalid config line: " + line);
    const auto key = trim(line.substr(0, equal));
    const auto value = trim(line.substr(equal + 1));
    if (value.empty() || !values.emplace(key, value).second) {
      throw std::invalid_argument("empty or duplicate config key: " + key);
    }
  }
  const auto take = [&](const std::string& key) -> std::string {
    const auto found = values.find(key);
    if (found == values.end()) throw std::invalid_argument("missing config key: " + key);
    return found->second;
  };
  const auto scalar = [&](const std::string& key, auto& field) {
    field = static_cast<std::decay_t<decltype(field)>>(number(take(key)));
  };
  for (std::size_t leg = 0; leg < 4; ++leg) {
    config.ports[leg] = take("motor.port" + std::to_string(leg));
  }
  config.calibration_file = take("calibration.file");
  std::filesystem::path calibration(config.calibration_file);
  if (calibration.is_relative()) config.calibration_file = (parent / calibration).lexically_normal();
  const auto layout = take("motor.id_layout");
  if (layout == "per-leg") config.motor_ids = motor::kPerLegMotorIds;
  else if (layout != "action") throw std::invalid_argument("motor.id_layout must be action or per-leg");
  scalar("motor.baud", config.baud);
  scalar("motor.response_timeout_ms", config.response_timeout_ms);
  scalar("motor.control_period_ms", config.period_ms);
  scalar("motor.stale_target_after_ms", config.stale_target_ms);
  scalar("safety.max_feedback_age_ms", config.max_feedback_age_ms);
  scalar("safety.max_cycle_jitter_ms", config.max_cycle_jitter_ms);
  scalar("safety.max_joint_speed_rad_s", config.max_joint_speed);
  scalar("safety.max_target_speed_rad_s", config.max_target_speed);
  scalar("safety.max_tracking_error_rad", config.max_tracking_error);
  scalar("safety.max_feedback_torque_nm", config.max_feedback_torque);
  scalar("safety.max_driver_temp_c", config.max_driver_temp_c);
  scalar("safety.max_winding_temp_c", config.max_winding_temp_c);
  scalar("safety.start_tolerance_rad", config.start_tolerance);
  const auto optional_scalar = [&](const std::string& key, auto& field) {
    const auto found = values.find(key);
    if (found != values.end()) {
      field = static_cast<std::decay_t<decltype(field)>>(number(found->second));
      values.erase(found);
    }
  };
  optional_scalar("preposition.min_seconds", config.preposition_min_seconds);
  optional_scalar("preposition.max_speed_rad_s", config.preposition_max_speed);
  optional_scalar("preposition.max_acceleration_rad_s2", config.preposition_max_acceleration);
  optional_scalar("preposition.gain_seconds", config.preposition_gain_seconds);
  optional_scalar("preposition.initial_gain_scale", config.preposition_initial_gain_scale);
  optional_scalar("preposition.settle_seconds", config.preposition_settle_seconds);
  optional_scalar("preposition.settle_timeout_seconds", config.preposition_settle_timeout);
  optional_scalar("preposition.position_tolerance_rad", config.preposition_position_tolerance);
  optional_scalar("preposition.speed_tolerance_rad_s", config.preposition_speed_tolerance);
  optional_scalar("preposition.start_angle_margin_rad", config.preposition_start_angle_margin);
  config.kp = float_array<kJoints>(take("motor.kp"));
  config.kd = float_array<kJoints>(take("motor.kd"));
  config.lower = float_array<kJoints>(take("joint.lower"));
  config.upper = float_array<kJoints>(take("joint.upper"));
  if (config.period_ms != 5) {
    throw std::invalid_argument(
        "this collector currently requires a 5 ms motor cycle");
  }
  if (config.preposition_min_seconds < 0 || config.preposition_max_speed <= 0 ||
      config.preposition_max_acceleration <= 0 || config.preposition_gain_seconds < 0 ||
      config.preposition_initial_gain_scale <= 0 ||
      config.preposition_initial_gain_scale > 1 || config.preposition_settle_seconds < 0 ||
      config.preposition_settle_timeout <= 0 || config.preposition_position_tolerance <= 0 ||
      config.preposition_speed_tolerance < 0 || config.preposition_start_angle_margin < 0 ||
      config.preposition_start_angle_margin > 0.5F) {
    throw std::invalid_argument("invalid preposition settings");
  }
  if (config.response_timeout_ms < 1 || config.response_timeout_ms > config.period_ms ||
      config.stale_target_ms < 2 * config.period_ms || config.max_feedback_age_ms < 1 ||
      config.max_cycle_jitter_ms < 0) {
    throw std::invalid_argument("invalid motor timing limits in collector config");
  }
  for (std::size_t i = 0; i < kJoints; ++i) {
    if (config.lower[i] >= config.upper[i] || config.kp[i] <= 0 || config.kd[i] < 0) {
      throw std::invalid_argument("invalid joint range or PD gain at index " + std::to_string(i));
    }
  }
  return config;
}

Calibration load_calibration(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open calibration file: " + path.string());
  Calibration result;
  std::array<bool, kJoints> seen{};
  bool version = false;
  std::string line;
  while (std::getline(input, line)) {
    if (trim(line) == "# format_version: 2") version = true;
    line = trim(line);
    if (line.empty() || line.front() == '#') continue;
    std::istringstream row(line);
    int id = -1;
    std::string direction, motor_q, xml_q, offset, motor_deg, xml_deg, offset_deg, source, extra;
    if (!(row >> id >> direction >> motor_q >> xml_q >> offset >> motor_deg >> xml_deg >> offset_deg >> source) ||
        row >> extra || id < 0 || id >= static_cast<int>(kJoints) || seen[id] ||
        (direction != "1" && direction != "+1" && direction != "-1") || source != "frozen") {
      throw std::invalid_argument("invalid calibration row: " + line);
    }
    const int sign = direction == "-1" ? -1 : 1;
    const double measured = number(motor_q);
    const double xml = number(xml_q);
    const double bias = number(offset);
    const double to_degrees = 180.0 / 3.14159265358979323846;
    if (std::abs(xml - (sign * measured + bias)) > 1e-5 ||
        std::abs(number(motor_deg) - measured * to_degrees) > 1e-4 ||
        std::abs(number(xml_deg) - xml * to_degrees) > 1e-4 ||
        std::abs(number(offset_deg) - bias * to_degrees) > 1e-4) {
      throw std::invalid_argument("inconsistent calibration values for motor " + std::to_string(id));
    }
    result.sign[id] = sign;
    result.offset[id] = static_cast<float>(bias);
    seen[id] = true;
  }
  if (!version || !std::all_of(seen.begin(), seen.end(), [](bool value) { return value; })) {
    throw std::invalid_argument("calibration must be frozen format v2 with IDs 0 through 11");
  }
  return result;
}

std::vector<std::string> csv_fields(const std::string& line) {
  std::vector<std::string> fields;
  std::istringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) fields.push_back(trim(field));
  if (!line.empty() && line.back() == ',') fields.emplace_back();
  return fields;
}

std::vector<TargetRow> load_targets(const std::filesystem::path& path,
                                    const Config& config) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open target trajectory: " + path.string());
  std::string line;
  if (!std::getline(input, line)) throw std::invalid_argument("target CSV is empty");
  const auto header = csv_fields(line);
  if (header.size() != kJoints + 1 || header[0] != "time_s") {
    throw std::invalid_argument("target CSV header must be time_s followed by the 12 XZ2 joint names");
  }
  for (std::size_t i = 0; i < kJoints; ++i) {
    if (header[i + 1] != kJointNames[i]) throw std::invalid_argument("target CSV joint order mismatch");
  }
  std::vector<TargetRow> rows;
  while (std::getline(input, line)) {
    if (trim(line).empty()) continue;
    const auto fields = csv_fields(line);
    if (fields.size() != kJoints + 1) throw std::invalid_argument("target CSV row has wrong column count");
    TargetRow row;
    row.time_s = number(fields[0]);
    for (std::size_t i = 0; i < kJoints; ++i) {
      row.position[i] = static_cast<float>(number(fields[i + 1]));
      if (row.position[i] < config.lower[i] || row.position[i] > config.upper[i]) {
        throw std::invalid_argument("target outside configured joint limits at row " + std::to_string(rows.size()));
      }
    }
    if (!rows.empty()) {
      const double dt = row.time_s - rows.back().time_s;
      if (std::abs(dt - config.period_ms / 1000.0) > 1e-7) {
        throw std::invalid_argument("target CSV timestep must equal motor.control_period_ms");
      }
    } else if (std::abs(row.time_s) > 1e-9) {
      throw std::invalid_argument("target CSV must start at time zero");
    }
    rows.push_back(row);
  }
  if (rows.size() < 2) throw std::invalid_argument("target CSV needs at least two samples");
  for (std::size_t row = 1; row < rows.size(); ++row) {
    for (std::size_t joint = 0; joint < kJoints; ++joint) {
      const float speed = std::abs(rows[row].position[joint] - rows[row - 1].position[joint]) /
                          static_cast<float>(config.period_ms) * 1000.0F;
      if (speed > config.max_target_speed) {
        throw std::invalid_argument("target trajectory exceeds safety.max_target_speed_rad_s; "
                                    "lower chirp frequency or amplitude");
      }
    }
  }
  return rows;
}

void check_feedback(const motor::AsyncSystemSnapshot& state, const Config& config,
                    const Calibration& calibration, double now_s,
                    const std::array<float, kJoints>* previous_target,
                    const std::array<float, kJoints>* preposition_start = nullptr) {
  if (state.faulted || !state.running) {
    throw std::runtime_error("motor communication fault: " + state.last_error);
  }
  const auto now = Clock::now();
  for (std::size_t i = 0; i < kJoints; ++i) {
    if (!state.has_feedback[i] ||
        now - state.feedback_time[i] > std::chrono::milliseconds(config.max_feedback_age_ms)) {
      throw std::runtime_error("missing/stale IM6014 feedback at ID " + std::to_string(i));
    }
    const auto& feedback = state.feedback[i];
    if (feedback.error || feedback.warning || feedback.timeout_triggered ||
        feedback.driver_temp_c >= config.max_driver_temp_c ||
        feedback.winding_temp_c >= config.max_winding_temp_c ||
        std::abs(feedback.torque_nm) >= config.max_feedback_torque) {
      throw std::runtime_error("motor fault, warning, torque, or temperature limit at ID " +
                               std::to_string(i));
    }
    const float q = calibration.position(i, feedback.position_rad);
    const float dq = calibration.velocity(i, feedback.speed_rad_s);
    if (q < config.lower[i] || q > config.upper[i]) {
      bool allowed_start_excursion = false;
      if (preposition_start) {
        const float initial = preposition_start->at(i);
        if (initial < config.lower[i] && initial >= config.lower[i] - config.preposition_start_angle_margin) {
          allowed_start_excursion = q < config.lower[i] && q >= initial - 0.02F;
        } else if (initial > config.upper[i] &&
                   initial <= config.upper[i] + config.preposition_start_angle_margin) {
          allowed_start_excursion = q > config.upper[i] && q <= initial + 0.02F;
        }
      }
      if (!allowed_start_excursion) {
        std::ostringstream message;
        message << std::fixed << std::setprecision(3)
                << "joint angle outside configured limits: joint=" << kJointNames[i]
                << " id=" << i << " xml_q=" << q << " range=[" << config.lower[i]
                << ", " << config.upper[i] << "] raw_motor_q="
                << feedback.position_rad << " resolved_turns=" << calibration.branch_turns[i];
        throw std::runtime_error(message.str());
      }
    }
    if (std::abs(dq) > config.max_joint_speed) {
      std::ostringstream message;
      message << std::fixed << std::setprecision(3)
              << "joint speed exceeds safety limit: joint=" << kJointNames[i]
              << " id=" << i << " measured=" << dq << " rad/s limit=+/-"
              << config.max_joint_speed << " rad/s";
      throw std::runtime_error(message.str());
    }
    if (previous_target &&
        std::abs(q - previous_target->at(i)) > config.max_tracking_error) {
      throw std::runtime_error("joint tracking error limit at ID " + std::to_string(i));
    }
  }
  (void)now_s;
}

motor::MotorCommands commands_for(const std::array<float, kJoints>& position,
                                  const Config& config, const Calibration& calibration,
                                  float gain_scale = 1.0F) {
  motor::MotorCommands commands{};
  for (std::size_t i = 0; i < kJoints; ++i) {
    commands[i] = motor::position_command(
        config.motor_ids[i], calibration.target(i, position[i]),
        config.kp[i] * gain_scale, config.kd[i] * gain_scale);
  }
  return commands;
}

float smoothstep(double value) {
  const double u = std::clamp(value, 0.0, 1.0);
  return static_cast<float>(u * u * (3.0 - 2.0 * u));
}

std::array<float, kJoints> measured_positions(
    const motor::AsyncSystemSnapshot& state, const Config& config,
    const Calibration& calibration) {
  std::array<float, kJoints> result{};
  for (std::size_t i = 0; i < kJoints; ++i) {
    result[i] = calibration.position(i, state.feedback[i].position_rad);
    if (result[i] < config.lower[i] - config.preposition_start_angle_margin ||
        result[i] > config.upper[i] + config.preposition_start_angle_margin) {
      std::ostringstream message;
      message << std::fixed << std::setprecision(3)
              << "starting angle is beyond preposition margin: joint=" << kJointNames[i]
              << " id=" << i << " xml_q=" << result[i] << " allowed=["
              << config.lower[i] - config.preposition_start_angle_margin << ", "
              << config.upper[i] + config.preposition_start_angle_margin << "]";
      throw std::runtime_error(message.str());
    }
  }
  return result;
}

void write_header(std::ofstream& output) {
  output << "time_s";
  for (const char* prefix : {"target_", "measured_", "velocity_", "torque_", "voltage_", "feedback_age_ms_"}) {
    for (const char* joint : kJointNames) output << ',' << prefix << joint;
  }
  for (const char* prefix : {"driver_temp_c_", "winding_temp_c_"}) {
    for (const char* joint : kJointNames) output << ',' << prefix << joint;
  }
  output << ",cycle_jitter_ms";
  for (const char* joint : kJointNames) output << ",kp_" << joint;
  for (const char* joint : kJointNames) output << ",kd_" << joint;
  output << '\n';
}

void write_row(std::ofstream& output, double time_s, double jitter_ms,
               const TargetRow& target, const motor::AsyncSystemSnapshot& state,
               const Config& config, const Calibration& calibration) {
  output << std::setprecision(10) << time_s;
  for (float q : target.position) output << ',' << q;
  for (std::size_t i = 0; i < kJoints; ++i) {
    output << ',' << calibration.position(i, state.feedback[i].position_rad);
  }
  for (std::size_t i = 0; i < kJoints; ++i) {
    output << ',' << calibration.velocity(i, state.feedback[i].speed_rad_s);
  }
  for (std::size_t i = 0; i < kJoints; ++i) output << ',' << state.feedback[i].torque_nm;
  for (std::size_t i = 0; i < kJoints; ++i) output << ',' << state.feedback[i].voltage_v;
  const auto now = Clock::now();
  for (std::size_t i = 0; i < kJoints; ++i) {
    const double age = std::chrono::duration<double, std::milli>(now - state.feedback_time[i]).count();
    output << ',' << age;
  }
  for (const auto& feedback : state.feedback) output << ',' << int(feedback.driver_temp_c);
  for (const auto& feedback : state.feedback) output << ',' << int(feedback.winding_temp_c);
  output << ',' << jitter_ms;
  for (float gain : config.kp) output << ',' << gain;
  for (float gain : config.kd) output << ',' << gain;
  output << '\n';
  if (!output) throw std::runtime_error("failed writing collector CSV");
}

void wait_for_fresh_round(motor::AsyncMotorSystem& system,
                          const motor::AsyncSystemSnapshot& previous,
                          int timeout_ms) {
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  while (Clock::now() < deadline) {
    if (interrupted) throw std::runtime_error("interrupted by operator");
    const auto state = system.snapshot();
    if (state.faulted || !state.running) throw std::runtime_error("motor communication fault: " + state.last_error);
    bool fresh = true;
    for (std::size_t leg = 0; leg < motor::kLegCount; ++leg) {
      fresh = fresh && state.completed_leg_cycles[leg] > previous.completed_leg_cycles[leg];
    }
    if (fresh) return;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  throw std::runtime_error("timed out waiting for a fresh feedback round from all legs");
}

std::array<Clock::time_point, motor::kLegCount> leg_feedback_times(
    const motor::AsyncSystemSnapshot& state) {
  std::array<Clock::time_point, motor::kLegCount> result{};
  for (std::size_t leg = 0; leg < motor::kLegCount; ++leg) {
    const auto first = leg * motor::kMotorsPerLeg;
    // Each UART polls motors in order; the third response marks a completed sweep.
    result[leg] = state.feedback_time[first + motor::kMotorsPerLeg - 1];
  }
  return result;
}

void preposition(motor::AsyncMotorSystem& system, const Config& config,
                 const Calibration& calibration, const TargetRow& first_target,
                 motor::AsyncSystemSnapshot& state) {
  const auto start = measured_positions(state, config, calibration);
  auto previous_target = start;
  auto previous_cycles = state;
  check_feedback(state, config, calibration, 0, nullptr, &start);
  for (std::size_t i = 0; i < kJoints; ++i) {
    if (start[i] < config.lower[i] || start[i] > config.upper[i]) {
      std::cout << "Preposition will return " << kJointNames[i] << " from " << start[i]
                << " rad into its configured joint range.\n";
    }
  }

  std::cout << "Prepositioning to chirp start pose with ramped gains and joint speed <= "
            << config.preposition_max_speed << " rad/s. Keep the robot supported.\n";
  const auto gain_start = Clock::now();
  while (std::chrono::duration<double>(Clock::now() - gain_start).count() <
         config.preposition_gain_seconds) {
    wait_for_fresh_round(system, previous_cycles, 2 * config.period_ms);
    state = system.snapshot();
    check_feedback(state, config, calibration, 0, &previous_target, &start);
    const double elapsed = std::chrono::duration<double>(Clock::now() - gain_start).count();
    const float scale = config.preposition_initial_gain_scale +
        (1.0F - config.preposition_initial_gain_scale) *
            smoothstep(elapsed / config.preposition_gain_seconds);
    system.submit_commands(commands_for(start, config, calibration, scale));
    previous_target = start;
    previous_cycles = state;
  }

  double max_distance = 0;
  for (std::size_t i = 0; i < kJoints; ++i) {
    max_distance = std::max(max_distance,
                            std::abs(double(first_target.position[i] - start[i])));
  }
  const double ramp_seconds = std::max(
      {config.preposition_min_seconds,
       1.5 * max_distance / config.preposition_max_speed,
       std::sqrt(6.0 * max_distance / config.preposition_max_acceleration)});
  std::cout << "Preposition max joint travel=" << max_distance << " rad, ramp="
            << ramp_seconds << " s.\n";
  const auto ramp_start = Clock::now();
  while (std::chrono::duration<double>(Clock::now() - ramp_start).count() < ramp_seconds) {
    wait_for_fresh_round(system, previous_cycles, 2 * config.period_ms);
    state = system.snapshot();
    const double elapsed = std::chrono::duration<double>(Clock::now() - ramp_start).count();
    check_feedback(state, config, calibration, elapsed, &previous_target, &start);
    const float blend = smoothstep(elapsed / ramp_seconds);
    std::array<float, kJoints> position{};
    for (std::size_t i = 0; i < kJoints; ++i) {
      position[i] = start[i] + blend * (first_target.position[i] - start[i]);
    }
    system.submit_commands(commands_for(position, config, calibration));
    previous_target = position;
    previous_cycles = state;
  }
  system.submit_commands(commands_for(first_target.position, config, calibration));
  previous_target = first_target.position;

  std::cout << "Preposition target reached; waiting for stable joint feedback.\n";
  const auto settle_start = Clock::now();
  auto next_status = settle_start + std::chrono::seconds(1);
  Clock::time_point stable_start{};
  while (std::chrono::duration<double>(Clock::now() - settle_start).count() <
         config.preposition_settle_timeout) {
    wait_for_fresh_round(system, previous_cycles, 2 * config.period_ms);
    state = system.snapshot();
    const double elapsed = std::chrono::duration<double>(Clock::now() - settle_start).count();
    check_feedback(state, config, calibration, elapsed, &previous_target, &start);
    system.submit_commands(commands_for(first_target.position, config, calibration));
    previous_cycles = state;

    bool settled = true;
    for (std::size_t i = 0; i < kJoints; ++i) {
      const float q = calibration.position(i, state.feedback[i].position_rad);
      const float dq = calibration.velocity(i, state.feedback[i].speed_rad_s);
      settled = settled &&
          std::abs(q - first_target.position[i]) <= config.preposition_position_tolerance &&
          std::abs(dq) <= config.preposition_speed_tolerance;
    }
    if (!settled) {
      stable_start = Clock::time_point{};
    } else if (stable_start == Clock::time_point{}) {
      stable_start = Clock::now();
    } else if (std::chrono::duration<double>(Clock::now() - stable_start).count() >=
               config.preposition_settle_seconds) {
      std::cout << "Preposition complete; starting chirp recording.\n";
      return;
    }
    if (Clock::now() >= next_status) {
      std::ostringstream status;
      status << "settle=" << std::fixed << std::setprecision(1) << elapsed << " s";
      for (std::size_t i = 0; i < kJoints; ++i) {
        const float q = calibration.position(i, state.feedback[i].position_rad);
        const float dq = calibration.velocity(i, state.feedback[i].speed_rad_s);
        const float error = q - first_target.position[i];
        if (std::abs(error) > config.preposition_position_tolerance ||
            std::abs(dq) > config.preposition_speed_tolerance) {
          status << " " << kJointNames[i] << "(pos_err=" << error
                 << " rad, speed=" << dq << " rad/s)";
        }
      }
      std::cout << status.str() << '\n';
      next_status = Clock::now() + std::chrono::seconds(1);
    }
  }
  std::ostringstream message;
  message << std::fixed << std::setprecision(3)
          << "robot did not settle at chirp start pose within "
          << config.preposition_settle_timeout << " s; tolerance is +/-"
          << config.preposition_position_tolerance << " rad and +/-"
          << config.preposition_speed_tolerance << " rad/s; final readings:";
  for (std::size_t i = 0; i < kJoints; ++i) {
    const float q = calibration.position(i, state.feedback[i].position_rad);
    const float dq = calibration.velocity(i, state.feedback[i].speed_rad_s);
    const float error = q - first_target.position[i];
    if (std::abs(error) > config.preposition_position_tolerance ||
        std::abs(dq) > config.preposition_speed_tolerance) {
      message << " " << kJointNames[i] << "(q=" << q << ", target="
              << first_target.position[i] << ", pos_err=" << error
              << " rad, speed=" << dq << " rad/s)";
    }
  }
  throw std::runtime_error(message.str());
}

void collect(const Config& config, Calibration calibration,
             const std::vector<TargetRow>& targets,
             const std::filesystem::path& output_path) {
  if (std::filesystem::exists(output_path)) {
    throw std::runtime_error("refusing to overwrite existing log: " + output_path.string());
  }
  motor::AsyncMotorSystem system(config.ports, config.baud, config.motor_ids,
      config.response_timeout_ms, std::chrono::milliseconds(config.period_ms),
      std::chrono::milliseconds(config.stale_target_ms));
  const auto startup_deadline = Clock::now() + std::chrono::seconds(3);
  motor::AsyncSystemSnapshot state;
  while (Clock::now() < startup_deadline) {
    state = system.snapshot();
    if (state.faulted || !state.running) throw std::runtime_error("motor communication fault: " + state.last_error);
    if (std::all_of(state.has_feedback.begin(), state.has_feedback.end(), [](bool v) { return v; })) break;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  if (!std::all_of(state.has_feedback.begin(), state.has_feedback.end(), [](bool v) { return v; })) {
    throw std::runtime_error("did not receive feedback from all 12 IM6014 motors");
  }
  for (std::size_t i = 0; i < kJoints; ++i) {
    calibration.resolve_angle_branch(i, state.feedback[i].position_rad,
                                     config.lower[i], config.upper[i]);
  }
  for (std::size_t i = 0; i < kJoints; ++i) {
    if (calibration.branch_turns[i] != 0) {
      std::cout << "Resolved " << kJointNames[i] << " angle branch by "
                << calibration.branch_turns[i] << " full turn(s).\n";
    }
  }
  preposition(system, config, calibration, targets.front(), state);

  if (!output_path.parent_path().empty()) std::filesystem::create_directories(output_path.parent_path());
  std::ofstream output(output_path, std::ios::out | std::ios::trunc);
  if (!output) throw std::runtime_error("cannot create output CSV: " + output_path.string());
  struct StopOnExit {
    motor::AsyncMotorSystem& system;
    ~StopOnExit() { system.stop(); }
  } stop_on_exit{system};
  write_header(output);

  const auto before_barrier = state;
  wait_for_fresh_round(system, before_barrier, 2 * config.period_ms);
  state = system.snapshot();
  check_feedback(state, config, calibration, 0, nullptr);
  auto previous_cycles = state;
  auto previous_target = targets.front().position;
  auto previous_leg_times = leg_feedback_times(state);
  std::cout << "Starting collection with " << targets.size() << " samples at "
            << config.period_ms << " ms. Ctrl+C sends STOP.\n";
  for (std::size_t sample = 0; sample < targets.size(); ++sample) {
    if (interrupted) throw std::runtime_error("interrupted by operator");
    if (sample > 0) {
      wait_for_fresh_round(system, previous_cycles, 2 * config.period_ms);
      state = system.snapshot();
    }
    const auto current_leg_times = leg_feedback_times(state);
    double jitter_ms = 0;
    double worst_interval_ms = config.period_ms;
    std::size_t worst_leg = 0;
    for (std::size_t leg = 0; sample > 0 && leg < motor::kLegCount; ++leg) {
      const double interval_ms = std::chrono::duration<double, std::milli>(
                                     current_leg_times[leg] - previous_leg_times[leg])
                                     .count();
      const double leg_jitter_ms = interval_ms - config.period_ms;
      if (std::abs(leg_jitter_ms) > std::abs(jitter_ms)) {
        jitter_ms = leg_jitter_ms;
        worst_interval_ms = interval_ms;
        worst_leg = leg;
      }
    }
    if (sample > 0 && std::abs(jitter_ms) > config.max_cycle_jitter_ms) {
      std::ostringstream message;
      message << std::fixed << std::setprecision(3)
              << "motor feedback cycle jitter exceeded configured limit at sample "
              << sample + 1 << ": leg=" << worst_leg << " interval="
              << worst_interval_ms << " ms, jitter=" << jitter_ms
              << " ms, limit=+/-" << config.max_cycle_jitter_ms << " ms";
      throw std::runtime_error(message.str());
    }
    check_feedback(state, config, calibration, targets[sample].time_s, &previous_target);
    write_row(output, targets[sample].time_s, jitter_ms, targets[sample], state,
              config, calibration);
    system.submit_commands(commands_for(targets[sample].position, config, calibration));
    previous_target = targets[sample].position;
    previous_cycles = state;
    previous_leg_times = current_leg_times;
    if (sample % 200 == 0 || sample + 1 == targets.size()) {
      std::cout << "sample=" << sample + 1 << '/' << targets.size()
                << " t=" << targets[sample].time_s << " s\n";
    }
  }
  system.stop();
  output.flush();
  if (!output) throw std::runtime_error("failed flushing collector CSV");
  std::cout << "Saved " << targets.size() << " samples to " << output_path << '\n';
}

void preview(const Config& config, const std::vector<TargetRow>& targets) {
  double max_speed = 0;
  for (std::size_t i = 1; i < targets.size(); ++i) {
    for (std::size_t j = 0; j < kJoints; ++j) {
      max_speed = std::max(max_speed,
          std::abs(double(targets[i].position[j] - targets[i - 1].position[j])) * 1000.0 /
          config.period_ms);
    }
  }
  std::cout << "Validated " << targets.size() << " targets, duration="
            << targets.back().time_s << " s, period=" << config.period_ms
            << " ms, peak sampled target speed=" << max_speed << " rad/s.\n"
            << "Preview mode does not open or command motor devices.\n";
}

void timing_probe(const Config& config, int duration_s) {
  if (duration_s < 1 || duration_s > 30) {
    throw std::invalid_argument("timing probe duration must be between 1 and 30 s");
  }
  if (std::any_of(config.ports.begin(), config.ports.end(),
                  [](const std::string& port) { return port.empty(); })) {
    throw std::invalid_argument("5 ms timing probe requires all four motor ports");
  }

  motor::AsyncMotorSystem system(
      config.ports, config.baud, config.motor_ids, config.response_timeout_ms,
      std::chrono::milliseconds(config.period_ms),
      std::chrono::milliseconds(config.stale_target_ms));
  const auto startup_deadline = Clock::now() + std::chrono::seconds(3);
  motor::AsyncSystemSnapshot state;
  while (Clock::now() < startup_deadline) {
    if (interrupted) throw std::runtime_error("interrupted by operator");
    state = system.snapshot();
    if (state.faulted || !state.running) {
      throw std::runtime_error("motor communication fault: " + state.last_error);
    }
    if (std::all_of(state.has_feedback.begin(), state.has_feedback.end(),
                    [](bool value) { return value; })) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (!std::all_of(state.has_feedback.begin(), state.has_feedback.end(),
                   [](bool value) { return value; })) {
    throw std::runtime_error("timing probe received no feedback from all 12 motors");
  }

  // AsyncMotorSystem starts with disabled commands. This probe polls feedback
  // only and never submits an enabled position or velocity command.
  const auto initial_cycles = state.completed_leg_cycles;
  const auto initial_missed = state.missed_deadlines;
  std::array<double, motor::kLegCount> max_work_ms{};
  const auto start = Clock::now();
  const auto end = start + std::chrono::seconds(duration_s);
  while (Clock::now() < end) {
    if (interrupted) throw std::runtime_error("interrupted by operator");
    state = system.snapshot();
    if (state.faulted || !state.running) {
      throw std::runtime_error("motor communication fault: " + state.last_error);
    }
    for (std::size_t leg = 0; leg < motor::kLegCount; ++leg) {
      max_work_ms[leg] = std::max(max_work_ms[leg], state.last_leg_work_ms[leg]);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  state = system.snapshot();
  const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
  system.stop();

  bool passed = true;
  std::cout << std::fixed << std::setprecision(2)
            << "disabled-command timing probe requested_hz=200 elapsed_s=" << elapsed
            << '\n';
  for (std::size_t leg = 0; leg < motor::kLegCount; ++leg) {
    const auto cycles = state.completed_leg_cycles[leg] - initial_cycles[leg];
    const double rate = static_cast<double>(cycles) / elapsed;
    const auto missed = state.missed_deadlines[leg] - initial_missed[leg];
    const double max_sweep_ms = max_work_ms[leg];
    std::cout << "leg=" << leg << " cycles=" << cycles << " rate_hz=" << rate
              << " missed_deadlines=" << missed
              << " max_serial_sweep_ms=" << max_sweep_ms << '\n';
    passed = passed && rate >= 198.0 && missed == 0 &&
             max_sweep_ms < config.period_ms;
  }
  std::cout << "5ms timing result: " << (passed ? "PASS" : "FAIL")
            << "; STOP sent, no enabled commands were issued.\n";
  if (!passed) {
    throw std::runtime_error("IM6014 bus did not sustain the 5 ms cycle");
  }
}

void on_signal(int) { interrupted = true; }

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc >= 3 && std::string(argv[1]) == "--probe") {
      if (argc > 4) {
        throw std::invalid_argument("usage: real2sim_collector --probe CONFIG [DURATION_S]");
      }
      const auto config = load_config(argv[2]);
      const double requested_duration = argc == 4 ? number(argv[3]) : 5.0;
      if (std::floor(requested_duration) != requested_duration) {
        throw std::invalid_argument(
            "timing probe duration must be a whole number of seconds");
      }
      const int duration_s = static_cast<int>(requested_duration);
      std::signal(SIGINT, on_signal);
      std::signal(SIGTERM, on_signal);
      timing_probe(config, duration_s);
      return 0;
    }
    if (argc < 4 || argc > 5) {
      std::cerr << "Usage: real2sim_collector --preview CONFIG TARGET.csv\n"
                   "       real2sim_collector --probe CONFIG [DURATION_S]\n"
                   "       real2sim_collector --run CONFIG TARGET.csv OUTPUT.csv\n";
      return 2;
    }
    const std::string mode = argv[1];
    if (mode != "--preview" && mode != "--run") {
      throw std::invalid_argument("select --preview or --run");
    }
    const auto config = load_config(argv[2]);
    const auto targets = load_targets(argv[3], config);
    if (mode == "--preview") {
      preview(config, targets);
      return 0;
    }
    if (argc != 5) throw std::invalid_argument("--run requires OUTPUT.csv");
    const auto calibration = load_calibration(config.calibration_file);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    collect(config, calibration, targets, argv[4]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Real2Sim collector: " << error.what() << '\n';
    return 1;
  }
}
