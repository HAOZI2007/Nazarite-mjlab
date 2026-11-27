#pragma once

#include "deployment/types.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nazarite::xz1::deployment {

inline double smoothstep(double u) {
  u = std::clamp(u, 0.0, 1.0);
  return u * u * u * (10 + u * (-15 + 6 * u));
}

// Synchronized fifth-order motion with zero endpoint speed and acceleration.
class StandTrajectory {
 public:
  StandTrajectory(const Joints& from, const Joints& to, double min_seconds,
                  double max_speed, double max_acceleration)
      : from_(from), to_(to), seconds_(min_seconds) {
    if (!std::isfinite(min_seconds) || min_seconds <= 0 ||
        !std::isfinite(max_speed) || max_speed <= 0 ||
        !std::isfinite(max_acceleration) || max_acceleration <= 0) {
      throw std::invalid_argument("invalid trajectory limits");
    }
    for (std::size_t i = 0; i < 12; ++i) {
      if (!std::isfinite(from[i]) || !std::isfinite(to[i])) {
        throw std::invalid_argument("invalid trajectory angle");
      }
      const double distance = std::abs(double(to[i]) - from[i]);
      // max s'(u)=1.875; max |s''(u)|=10/sqrt(3).
      seconds_ = std::max({seconds_, 1.875 * distance / max_speed,
                          std::sqrt((10 / std::sqrt(3.0)) * distance / max_acceleration)});
    }
  }
  double seconds() const { return seconds_; }
  Joints sample(double elapsed) const {
    if (!std::isfinite(elapsed)) throw std::invalid_argument("invalid trajectory time");
    const double s = smoothstep(elapsed / seconds_);
    Joints result{};
    for (std::size_t i = 0; i < 12; ++i) result[i] = from_[i] + (to_[i] - from_[i]) * s;
    return result;
  }

 private:
  Joints from_, to_;
  double seconds_;
};

}  // namespace nazarite::xz1::deployment
