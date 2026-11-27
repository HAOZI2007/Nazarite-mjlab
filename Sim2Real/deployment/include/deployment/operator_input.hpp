#pragma once

#include "deployment/config.hpp"
#include "remote_controler/evdev_gamepad.hpp"

#include <memory>
#include <termios.h>

namespace nazarite::xz1::deployment {

class OperatorInput {
 public:
  OperatorInput(const Config& config, bool mock);
  ~OperatorInput();
  Input poll();
  bool available() const { return terminal_ || bool(pad_); }

 private:
  bool terminal_{false};
  termios saved_{};
  std::unique_ptr<controller::EvdevGamepad> pad_;
};

}  // namespace nazarite::xz1::deployment
