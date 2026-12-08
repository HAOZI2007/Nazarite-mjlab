#include "deployment/controller.hpp"
#include "deployment/torque_monitor.hpp"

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
    case Stage::Lowering: return "lowering";
    case Stage::Damping: return "damping";
  }
  return "unknown";
}

Controller::Controller(Config config, Inference inference)
    : config_(std::move(config)), safety_(config_), inference_(std::move(inference)),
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

void Controller::limit_target(Output& out) const {
  if (!out.enabled || out.stage == Stage::Damping) return;
  const float max_step = std::min(config_.max_target_speed, config_.max_joint_speed) * config_.control_dt;
  for (std::size_t i = 0; i < 12; ++i) {
    if (!finite(out.target[i])) {
      throw std::runtime_error("nonfinite target at ID " + std::to_string(i));
    }
    const float bounded = std::clamp(out.target[i], config_.joint_lower[i], config_.joint_upper[i]);
    out.range_limited[i] = out.range_limited[i] || bounded != out.target[i];
    out.target[i] = bounded;
    if (previous_.enabled && previous_.stage != Stage::Damping) {
      const float limited = std::clamp(bounded, previous_.target[i] - max_step,
                                     previous_.target[i] + max_step);
      out.slew_limited[i] = limited != bounded;
      out.target[i] = std::clamp(limited, config_.joint_lower[i], config_.joint_upper[i]);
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
  auto safety = safety_.check(state, previous_, now);
  auto velocity = input.velocity;
  for (std::size_t i = 0; i < 3; ++i) {
    if (!finite(velocity[i])) throw std::runtime_error("nonfinite operator velocity");
    velocity[i] = std::clamp(velocity[i], -config_.max_command[i], config_.max_command[i]);
  }
  const bool neutral = std::all_of(velocity.begin(), velocity.end(),
                                   [](float v) { return std::abs(v) < 0.02F; });
  const auto policy_state = limit_policy_feedback(state.robot, config_);
  // Explicit priority: STOP above, then damping, down, stand, policy.
  if (input.damping && stage_ != Stage::Waiting) {
    command_.fill(0);
    observation_.reset();
    enter(Stage::Damping, now);
  } else if (input.down && has_down_pose_ && stage_ != Stage::Waiting &&
             stage_ != Stage::Damping && stage_ != Stage::Lowering) {
    command_.fill(0);
    observation_.reset();
    trajectory_.emplace(state.robot.joint_position_rad, down_pose_, config_.down_min_seconds,
                        config_.down_speed, config_.down_acceleration);
    enter(Stage::Lowering, now);
  } else if (!input.damping && !input.down &&
             (stage_ == Stage::Waiting || stage_ == Stage::Damping) && input.stand) {
    if (!neutral) throw std::runtime_error("center sticks before standing");
    safety.stand_blocked = std::any_of(state.robot.joint_velocity_rad_s.begin(),
        state.robot.joint_velocity_rad_s.end(),
        [&](float v) { return std::abs(v) > config_.settle_speed; });
    if (!safety.stand_blocked) {
      start_ = policy_state.joint_position_rad;
      if (!has_down_pose_) {
        down_pose_ = start_;
        has_down_pose_ = true;
      }
      command_.fill(0);
      observation_.reset();
      trajectory_.emplace(start_, config_.stand_target, config_.stand_min_seconds,
                          config_.stand_speed, config_.stand_acceleration);
      enter(Stage::GainRamp, now);
    }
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
  if (stage_ == Stage::Lowering && now - entered_ >= trajectory_->seconds()) {
    bool target_finished = true;
    for (std::size_t i = 0; i < 12; ++i) {
      target_finished = target_finished && std::abs(previous_.target[i] - down_pose_[i]) < 1e-5F;
    }
    if (target_finished) enter(Stage::Damping, now);
  }
  const bool handover = stage_ == Stage::Ready && input.policy && !input.down && !input.damping;
  if (handover) {
    if (!neutral) throw std::runtime_error("center sticks before HIM handover");
    enter(Stage::Blending, now);
  }

  Output out;
  out.safety = safety;
  out.stage = stage_;
  out.enabled = stage_ != Stage::Waiting;
  float gain = 1;
  if (stage_ == Stage::Waiting || stage_ == Stage::Damping) out.target = state.robot.joint_position_rad;
  else if (stage_ == Stage::GainRamp) {
    out.target = start_;
    gain = config_.initial_gain_scale + (1 - config_.initial_gain_scale) *
                                      smoothstep((now - entered_) / config_.gain_seconds);
  } else if (stage_ == Stage::Standing || stage_ == Stage::Lowering) out.target = trajectory_->sample(now - entered_);
  else out.target = config_.stand_target;
  out.requested_target = out.target;

  if (stage_ == Stage::Ready) {
    for (std::size_t i = 0; i < 12; ++i) {
      previous_action_[i] = std::clamp((out.target[i] - config_.action_offset[i]) /
                                      config_.action_scale[i], -10.0F, 10.0F);
    }
    (void)observation_.build(policy_state, {0, 0, 0}, previous_action_);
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
      const float requested = stage_ == Stage::Policy ? velocity[i] : 0;
      const float step = config_.command_slew * config_.control_dt;
      command_[i] += std::clamp(requested - command_[i], -step, step);
    }
    const auto obs = observation_.build(policy_state, command_, previous_action_);
    const auto begin = Clock::now();
    const auto raw = inference_(obs);
    out.inference_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    const auto desired = observation_.targets(raw);
    out.requested_target = desired.requested_position_rad;
    out.range_limited = desired.range_limited;
    const double alpha = stage_ == Stage::Policy ? 1 : smoothstep((now - entered_) / config_.blend_seconds);
    for (std::size_t i = 0; i < 12; ++i) {
      out.target[i] = config_.stand_target[i] + alpha * (desired.position_rad[i] - config_.stand_target[i]);
    }
    observation_.advance();
    if (stage_ == Stage::Blending && now - entered_ >= config_.blend_seconds) {
      enter(Stage::Policy, now);
      out.stage = stage_;
    }
  }
  limit_target(out);
  for (std::size_t i = 0; i < 12; ++i) {
    out.kp[i] = stage_ == Stage::Damping ? 0 : config_.motor_kp[i] * config_.kp_scale * gain;
    out.kd[i] = stage_ == Stage::Damping ? config_.damping_kd : config_.motor_kd[i] * config_.kd_scale * gain;
    out.action[i] = std::clamp((out.target[i] - config_.action_offset[i]) /
                              config_.action_scale[i], -10.0F, 10.0F);
  }
  out.command = command_;
  monitor_pd_effort(state, out, config_);
  previous_ = out;
  previous_action_ = out.action;
  return out;
}

}  // namespace nazarite::deployment
