#pragma once

#include "deployment/calibration.hpp"
#include "deployment/config.hpp"

#include <memory>

namespace nazarite::deployment {

class RobotIO {
 public:
  virtual ~RobotIO() = default;
  virtual State read() = 0;
  virtual void write(const Output& output) = 0;
  virtual void stop() noexcept = 0;
};

// Mock uses a simple position follower, not robot dynamics or a stability test.
std::unique_ptr<RobotIO> make_mock_io(const Config& config);
std::unique_ptr<RobotIO> make_hardware_io(const Config& config,
                                        const Calibration& calibration,
                                        bool actuate);

}  // namespace nazarite::deployment
