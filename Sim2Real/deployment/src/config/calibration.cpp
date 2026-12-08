#include "deployment/calibration.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace nazarite::deployment {
namespace {
constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kBranchTolerance = 1e-4;

double finite_number(const std::string& value) {
  std::size_t used = 0;
  const double parsed = std::stod(value, &used);
  if (used != value.size() || !std::isfinite(parsed)) {
    throw std::invalid_argument("calibration contains non-finite or invalid number");
  }
  return parsed;
}
}  // namespace

Calibration Calibration::identity_for_mock() {
  Calibration result;
  result.sign_.fill(1);
  result.branch_resolved_.fill(true);
  return result;
}

Calibration Calibration::load(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open calibration: " + path.string());
  Calibration result;
  std::array<bool, 12> seen{};
  bool version = false;
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line.front() == '#') {
      if (line == "# format_version: 2") version = true;
      continue;
    }
    std::istringstream fields(line);
    int id;
    std::string sign, measured, xml, offset, measured_deg, xml_deg, offset_deg, source, extra;
    if (!(fields >> id >> sign >> measured >> xml >> offset >> measured_deg >>
          xml_deg >> offset_deg >> source) || fields >> extra || id < 0 || id > 11 || seen[id]) {
      throw std::invalid_argument("invalid/duplicate calibration row: " + line);
    }
    if ((sign != "1" && sign != "+1" && sign != "-1") || source != "frozen") {
      throw std::invalid_argument("each ID needs sign +/-1, filled XML angle and frozen feedback");
    }
    const int direction = sign == "-1" ? -1 : 1;
    const double bias = finite_number(offset);
    const double encoder = finite_number(measured);
    const double angle = finite_number(xml);
    constexpr double to_degrees = 180.0 / 3.14159265358979323846;
    if (std::abs(angle - (direction * encoder + bias)) > 1e-5 ||
        std::abs(finite_number(measured_deg) - encoder * to_degrees) > 1e-4 ||
        std::abs(finite_number(xml_deg) - angle * to_degrees) > 1e-4 ||
        std::abs(finite_number(offset_deg) - bias * to_degrees) > 1e-4 ||
        std::abs(bias) > 30000) {
      throw std::invalid_argument("calibration units/formula inconsistent for ID " + std::to_string(id));
    }
    seen[id] = true;
    result.sign_[id] = direction;
    result.offset_[id] = static_cast<float>(bias);
  }
  if (!version) throw std::invalid_argument("calibration needs format_version: 2 from define_motor");
  for (std::size_t i = 0; i < 12; ++i) {
    if (!seen[i]) throw std::invalid_argument("missing calibration for motor ID " + std::to_string(i));
  }
  return result;
}

void Calibration::resolve_angle_branch(std::size_t i, float encoder, float lower, float upper) {
  if (branch_resolved_.at(i)) return;
  if (!std::isfinite(encoder) || !std::isfinite(lower) || !std::isfinite(upper) || lower >= upper) {
    throw std::invalid_argument("invalid feedback or XML range while resolving angle branch for ID " +
                                std::to_string(i));
  }

  const double calibrated = sign_.at(i) * static_cast<double>(encoder) + offset_.at(i);
  const double first_value =
      std::ceil((calibrated - (static_cast<double>(upper) + kBranchTolerance)) / kTwoPi);
  const double last_value =
      std::floor((calibrated - (static_cast<double>(lower) - kBranchTolerance)) / kTwoPi);
  if (!std::isfinite(first_value) || !std::isfinite(last_value) ||
      first_value < std::numeric_limits<int>::min() ||
      last_value > std::numeric_limits<int>::max()) {
    throw std::runtime_error("angle branch turn count out of range for ID " + std::to_string(i));
  }
  const auto first = static_cast<int>(first_value);
  const auto last = static_cast<int>(last_value);
  if (first < last) {
    throw std::runtime_error(std::string("multiple 2pi-equivalent calibrated angles lie within XML range for ID ") +
                             std::to_string(i) + " (calibrated=" + std::to_string(calibrated) +
                             ", range=" + std::to_string(lower) + ".." + std::to_string(upper) + ")");
  }
  // No equivalent angle is in range: retain the nearest branch and let the
  // monitor warn about the real excursion. Do not clamp the encoder reference.
  int turns = first;
  if (first > last) {
    const double center_turns = (calibrated - (double(lower) + upper) / 2) / kTwoPi;
    const double nearest = std::round(center_turns);
    if (std::abs(std::abs(center_turns - nearest) - 0.5) < kBranchTolerance / kTwoPi) {
      throw std::runtime_error("ambiguous nearest angle branch for ID " + std::to_string(i));
    }
    if (nearest < std::numeric_limits<int>::min() || nearest > std::numeric_limits<int>::max()) {
      throw std::runtime_error("angle branch turn count out of range for ID " + std::to_string(i));
    }
    turns = static_cast<int>(nearest);
  }
  branch_turns_[i] = turns;
  branch_resolved_[i] = true;
}

bool Calibration::angle_branch_resolved(std::size_t i) const {
  return branch_resolved_.at(i);
}

int Calibration::angle_branch_turns(std::size_t i) const {
  if (!branch_resolved_.at(i)) {
    throw std::logic_error("angle branch has not been resolved for ID " + std::to_string(i));
  }
  return branch_turns_.at(i);
}

float Calibration::joint_position(std::size_t i, float encoder) const {
  if (!branch_resolved_.at(i)) {
    throw std::logic_error("angle branch has not been resolved for ID " + std::to_string(i));
  }
  return sign_.at(i) * encoder + offset_.at(i) -
         static_cast<float>(kTwoPi * branch_turns_.at(i));
}
float Calibration::joint_velocity(std::size_t i, float encoder_speed) const {
  return sign_.at(i) * encoder_speed;
}
float Calibration::encoder_target(std::size_t i, float joint) const {
  if (!branch_resolved_.at(i)) {
    throw std::logic_error("angle branch has not been resolved for ID " + std::to_string(i));
  }
  return sign_.at(i) * (joint + static_cast<float>(kTwoPi * branch_turns_.at(i)) - offset_.at(i));
}

motor::MotorCommands motor_commands(const Output& output, const Calibration& calibration) {
  motor::MotorCommands commands{};
  for (std::size_t i = 0; i < 12; ++i) {
    commands[i].motor_id = static_cast<std::uint8_t>(i);
    if (output.enabled) {
      commands[i] = motor::position_command(static_cast<std::uint8_t>(i),
          calibration.encoder_target(i, output.target[i]), output.kp[i], output.kd[i]);
    }
  }
  return commands;
}

}  // namespace nazarite::deployment
