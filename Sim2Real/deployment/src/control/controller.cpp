#include "deployment/controller.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nazarite::deployment {
namespace {
bool finite(float value) { return std::isfinite(value); }
}  // namespace

const char* stage_name(Stage stage) {
  switch (stage) {
    case Stage::Waiting: return "waiting";
    case Stage::GainRamp: return "gain_ramp";
    case Stage::Standing: return "standing";
    case Stage::Settling: return "settling";
    case Stage::Ready: return "ready";
    case Stage::Blending: return "blending";
    case Stage::Policy: return "policy";
  }
  return "unknown";
}

Controller::Controller(Config config, Inference inference)
    : config_(std::move(config)), inference_(std::move(inference)),
      observation_(config_.default_joint_position, config_.action_offset,
                   config_.action_scale, config_.joint_lower, config_.joint_upper,
                   config_.control_dt, config_.phase_period) {
  validate_config(config_);
}

void Controller::enter(Stage stage, double now) {
  stage_ = stage;
  entered_ = now;
  stable_since_ = -1;
}

void Controller::check_state(const State& state) const {
  const auto& robot = state.robot;
  double norm = 0;
  for (float q : robot.quaternion_body_to_world_wxyz) {
    if (!finite(q)) throw std::runtime_error("invalid IMU quaternion");
    norm += q * q;
  }
  if (norm < 0.81 || norm > 1.21) throw std::runtime_error("invalid IMU quaternion norm");
  const auto& q = robot.quaternion_body_to_world_wxyz;
  const double cos_tilt = 1 - 2 * (q[1] * q[1] + q[2] * q[2]) / norm;
  if (cos_tilt < std::cos(config_.max_tilt)) throw std::runtime_error("body tilt limit exceeded");
  for (std::size_t i = 0; i < 12; ++i) {
    const float position = robot.joint_position_rad[i];
    const float speed = robot.joint_velocity_rad_s[i];
    if (!finite(position) || !finite(speed) || std::abs(speed) > config_.max_joint_speed ||
        position < config_.joint_lower[i] - config_.joint_limit_slack ||
        position > config_.joint_upper[i] + config_.joint_limit_slack) {
      throw std::runtime_error("joint feedback outside limits at ID " + std::to_string(i));
    }
    if (previous_.enabled &&
        std::abs(previous_.target[i] - position) > config_.max_tracking_error) {
      throw std::runtime_error("joint tracking error at ID " + std::to_string(i));
    }
  }
}

void Controller::check_output(const State& state, const Output& out) const {
  if (!out.enabled) return;
  for (std::size_t i = 0; i < 12; ++i) {
    if (!finite(out.target[i]) || out.target[i] < config_.joint_lower[i] ||
        out.target[i] > config_.joint_upper[i]) {
      throw std::runtime_error("target outside XML limits at ID " + std::to_string(i));
    }
    if (previous_.enabled &&
        std::abs(out.target[i] - previous_.target[i]) >
            config_.max_target_speed * config_.control_dt + 1e-5) {
      throw std::runtime_error("target slew limit exceeded at ID " + std::to_string(i));
    }
    // A host-side guard on ideal PD effort; not a hardware torque clamp.
    const float expected_torque = out.kp[i] * (out.target[i] - state.robot.joint_position_rad[i])
                                 - out.kd[i] * state.robot.joint_velocity_rad_s[i];
    if (!finite(expected_torque) || std::abs(expected_torque) > config_.max_torque) {
      throw std::runtime_error("estimated PD torque limit at ID " + std::to_string(i));
    }
  }
}

Output Controller::step(const State& state, const Input& input, double now) {
  if (input.stop) throw std::runtime_error("operator STOP");
  if (!std::isfinite(now) || now < last_time_) throw std::runtime_error("invalid control clock");
  if (last_time_ >= 0 && now - last_time_ > config_.max_cycle_gap_ms / 1000.0) {
    throw std::runtime_error("control cycle gap exceeded");
  }
  last_time_ = now;
  if (!state.error.empty()) throw std::runtime_error(state.error);
  if (!state.ready) throw std::runtime_error("complete fresh robot state required");
  check_state(state);
  for (std::size_t i = 0; i < 3; ++i) {
    if (!finite(input.velocity[i]) || std::abs(input.velocity[i]) > config_.max_command[i] + 1e-5) {
      throw std::runtime_error("operator velocity outside configured limits");
    }
  }
  const bool neutral = std::all_of(input.velocity.begin(), input.velocity.end(),
                                   [](float v) { return std::abs(v) < 0.02F; });
  if (stage_ == Stage::Waiting && input.stand) {
    if (!neutral) throw std::runtime_error("center sticks before standing");
    start_ = state.robot.joint_position_rad;
    for (std::size_t i = 0; i < 12; ++i) {
      if (std::abs(state.robot.joint_velocity_rad_s[i]) > config_.settle_speed ||
          start_[i] < config_.joint_lower[i] || start_[i] > config_.joint_upper[i]) {
        throw std::runtime_error("standing requires stationary joints within XML limits");
      }
    }
    trajectory_.emplace(start_, config_.stand_target, config_.stand_min_seconds,
                        config_.stand_speed, config_.stand_acceleration);
    enter(Stage::GainRamp, now);
  }
  if (stage_ == Stage::GainRamp && now - entered_ >= config_.gain_seconds) {
    enter(Stage::Standing, now);
  }
  if (stage_ == Stage::Standing && now - entered_ >= trajectory_->seconds()) {
    enter(Stage::Settling, now);
  }
  if (stage_ == Stage::Settling) {
    bool settled = true;
    for (std::size_t i = 0; i < 12; ++i) {
      settled = settled && std::abs(state.robot.joint_position_rad[i] - config_.stand_expected[i])
                            <= config_.settle_position &&
                            std::abs(state.robot.joint_velocity_rad_s[i]) <= config_.settle_speed;
    }
    if (!settled) stable_since_ = -1;
    else if (stable_since_ < 0) stable_since_ = now;
    if (stable_since_ >= 0 && now - stable_since_ >= config_.settle_seconds) {
      observation_.reset();
      enter(Stage::Ready, now);
    } else if (now - entered_ > config_.settle_timeout) {
      throw std::runtime_error("standing did not settle before timeout");
    }
  }
  const bool handover = stage_ == Stage::Ready && input.policy;
  if (handover) {
    if (!neutral) throw std::runtime_error("center sticks before HIM handover");
    enter(Stage::Blending, now);
  }

  Output out;
  out.stage = stage_;
  out.enabled = stage_ != Stage::Waiting;
  float gain = 1;
  if (stage_ == Stage::Waiting) out.target = state.robot.joint_position_rad;
  else if (stage_ == Stage::GainRamp) {
    out.target = start_;
    gain = config_.initial_gain_scale + (1 - config_.initial_gain_scale) *
                                      smoothstep((now - entered_) / config_.gain_seconds);
  } else if (stage_ == Stage::Standing) out.target = trajectory_->sample(now - entered_);
  else out.target = config_.stand_target;

  if (stage_ == Stage::Ready) {
    for (std::size_t i = 0; i < 12; ++i) {
      previous_action_[i] = std::clamp((out.target[i] - config_.action_offset[i]) /
                                      config_.action_scale[i], -10.0F, 10.0F);
    }
    (void)observation_.build(state.robot, {0, 0, 0}, previous_action_);
  }
  if (stage_ == Stage::Blending || stage_ == Stage::Policy) {
    if (handover) {
      for (std::size_t i = 0; i < 12; ++i) {
        previous_action_[i] = (config_.stand_target[i] - config_.action_offset[i]) /
                              config_.action_scale[i];
      }
    }
    for (std::size_t i = 0; i < 3; ++i) {
      // Keep zero command throughout handover; ramp user command afterwards.
      const float requested = stage_ == Stage::Policy ? input.velocity[i] : 0;
      const float step = config_.command_slew * config_.control_dt;
      command_[i] += std::clamp(requested - command_[i], -step, step);
    }
    const auto obs = observation_.build(state.robot, command_, previous_action_);
    const auto begin = Clock::now();
    const auto raw = inference_(obs);
    out.inference_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    const auto desired = observation_.targets(raw);
    const double alpha = stage_ == Stage::Policy ? 1 : smoothstep((now - entered_) / config_.blend_seconds);
    for (std::size_t i = 0; i < 12; ++i) {
      if (handover && std::abs(desired.position_rad[i] - config_.stand_target[i]) > config_.handover_max_delta) {
        throw std::runtime_error("first policy target too far from standing pose at ID " + std::to_string(i));
      }
      out.target[i] = config_.stand_target[i] + alpha * (desired.position_rad[i] - config_.stand_target[i]);
    }
    observation_.advance();
    if (stage_ == Stage::Blending && now - entered_ >= config_.blend_seconds) {
      enter(Stage::Policy, now);
      out.stage = stage_;
    }
  }
  for (std::size_t i = 0; i < 12; ++i) {
    out.kp[i] = config_.kp[i] * config_.kp_scale * gain;
    out.kd[i] = config_.kd[i] * config_.kd_scale * gain;
    out.action[i] = std::clamp((out.target[i] - config_.action_offset[i]) /
                              config_.action_scale[i], -10.0F, 10.0F);
  }
  out.command = command_;
  check_output(state, out);
  previous_ = out;
  previous_action_ = out.action;
  return out;
}

}  // namespace nazarite::deployment
