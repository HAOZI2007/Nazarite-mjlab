#include "deployment/operator_input.hpp"

#include <cerrno>
#include <iostream>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>

namespace nazarite::deployment {

OperatorInput::OperatorInput(const Config& config, bool mock) {
  if (!mock && config.gamepad != "none") {
    pad_ = std::make_unique<controller::EvdevGamepad>(config.gamepad,
        config.max_command[0], config.max_command[1], config.max_command[2],
        0.08F, config.gamepad_buttons);
    std::cout << "gamepad=" << config.gamepad
              << " stand_code=" << config.gamepad_buttons.stand
              << " policy_code=" << config.gamepad_buttons.policy
              << " stop_code=" << config.gamepad_buttons.stop
              << " back_code=" << config.gamepad_buttons.back
              << " down_code=" << config.gamepad_buttons.down
              << " damping_code=" << config.gamepad_buttons.damping << '\n';
  } else if (!mock) {
    std::cout << "gamepad disabled: gamepad.device=none; keyboard only\n";
  }
  if (::isatty(STDIN_FILENO)) {
    if (::tcgetattr(STDIN_FILENO, &saved_) != 0) throw std::runtime_error("cannot read terminal settings");
    auto raw = saved_;
    raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) throw std::runtime_error("cannot set terminal mode");
    terminal_ = true;
  }
}

OperatorInput::~OperatorInput() {
  if (terminal_) ::tcsetattr(STDIN_FILENO, TCSANOW, &saved_);
}

Input OperatorInput::poll() {
  Input result;
  if (pad_) {
    const auto command = pad_->poll();
    result.velocity = {command.vx, command.vy, command.yaw_rate};
    result.stand = command.reset_requested;
    result.policy = command.policy_requested;
    result.stop = command.stop_requested;
    result.down = command.down_requested;
    result.damping = command.damping_requested;
  }
  if (terminal_) {
    pollfd watch{STDIN_FILENO, POLLIN, 0};
    if (::poll(&watch, 1, 0) > 0) {
      if (watch.revents & (POLLHUP | POLLERR | POLLNVAL)) {
        throw std::runtime_error("operator terminal disconnected");
      }
      char keys[32];
      const auto count = ::read(STDIN_FILENO, keys, sizeof(keys));
      if (count < 0 && errno != EINTR && errno != EAGAIN) throw std::runtime_error("terminal read failed");
      for (ssize_t i = 0; i < count; ++i) {
        if (keys[i] == '1') result.stand = true;
        if (keys[i] == '2') result.policy = true;
        if (keys[i] == '3') result.down = true;
        if (keys[i] == '4') result.damping = true;
        if (keys[i] == 'q' || keys[i] == 'Q' || keys[i] == ' ' || keys[i] == 27) result.stop = true;
      }
    }
  }
  return result;
}

}  // namespace nazarite::deployment
