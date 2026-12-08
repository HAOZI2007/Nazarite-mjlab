#include "deployment/torque_monitor.hpp"

#include <cmath>
#include <stdexcept>

namespace nazarite::deployment {

void monitor_pd_effort(const State& state, Output& out, const Config& config) {
  if (!out.enabled) return;
  for (std::size_t i = 0; i < 12; ++i) {
    const double error = double(out.target[i]) - state.robot.joint_position_rad[i];
    const double speed = state.robot.joint_velocity_rad_s[i];
    const double estimated = double(out.kp[i]) * error - double(out.kd[i]) * speed;
    out.estimated_pd_torque[i] = static_cast<float>(estimated);
    if (!std::isfinite(out.target[i]) || !std::isfinite(out.estimated_pd_torque[i])) {
      throw std::runtime_error("nonfinite PD effort at ID " + std::to_string(i));
    }
    out.estimated_torque_warning[i] = std::abs(estimated) > config.max_torque;
  }
}

}  // namespace nazarite::deployment
