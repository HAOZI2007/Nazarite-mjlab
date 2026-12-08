#pragma once

#include "deployment/config.hpp"
#include "deployment/trajectory.hpp"
#include "deployment/safety_monitor.hpp"

#include <functional>
#include <optional>

namespace nazarite::deployment {

// Pure control logic: no serial ports, sleeping, terminal reads or file writes.
class Controller {
 public:
  using Inference = std::function<Joints(const Observation&)>;
  Controller(Config config, Inference inference);
  Output step(const State& state, const Input& input, double seconds);
  Stage stage() const { return stage_; }

 private:
  void enter(Stage stage, double now);
  void limit_target(Output& output) const;

  Config config_;
  SafetyMonitor safety_;
  Inference inference_;
  him::HimObservation observation_;
  Stage stage_{Stage::Waiting};
  double entered_{0};
  double stable_since_{-1};
  double last_time_{-1};
  Joints start_{};
  Joints previous_action_{};
  Output previous_;
  std::array<float, 3> command_{};
  Joints down_pose_{};
  bool has_down_pose_{false};
  std::optional<StandTrajectory> trajectory_;
};

}  // namespace nazarite::deployment
