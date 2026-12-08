#pragma once

#include "deployment/config.hpp"

#include <deque>

namespace nazarite::deployment {

// Clamp only the policy's copy. Raw feedback remains available for diagnostics
// and the independent torque check; clipping cannot limit physical motion.
him::RobotState limit_policy_feedback(const him::RobotState& state, const Config& config);

// Stateful sensor checks and tracking diagnostics, independent of IO and FSM.
class SafetyMonitor {
 public:
  explicit SafetyMonitor(const Config& config) : config_(config) {
    tracking_since_.fill(-1);
  }
  SafetyStatus check(const State& state, const Output& previous, double now);

 private:
  Config config_;
  std::array<std::deque<bool>, 2> tilt_history_;
  std::array<int, 2> tilt_counts_{};
  std::array<double, 12> tracking_since_{};
};

}  // namespace nazarite::deployment
