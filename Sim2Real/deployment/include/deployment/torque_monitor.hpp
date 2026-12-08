#pragma once

#include "deployment/config.hpp"

namespace nazarite::deployment {

// Diagnostic only: never changes targets or gains. Invalid arithmetic remains
// fatal; finite torque excursions are warnings, not motor torque clamps.
void monitor_pd_effort(const State& state, Output& output, const Config& config);

}  // namespace nazarite::deployment
