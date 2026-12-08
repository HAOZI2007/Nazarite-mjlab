#pragma once

#include <cstdint>
#include <linux/input-event-codes.h>
#include <string>
#include <vector>

namespace nazarite::hardware::controller {

struct TwistCommand {
  float vx{0};        // Forward linear velocity [m/s].
  float vy{0};        // Lateral linear velocity [m/s].
  float yaw_rate{0};  // Angular velocity about body Z [rad/s].
  bool reset_requested{false};
  bool policy_requested{false};
  bool stop_requested{false};
  bool down_requested{false};
  bool damping_requested{false};
};

struct GamepadButtons {
  int stand{BTN_WEST};
  int policy{BTN_NORTH};
  int stop{BTN_EAST};
  int back{BTN_SELECT};
  int down{BTN_SOUTH};
  int damping{BTN_TR};
  void validate() const;
  void apply(TwistCommand& command, int code, int value) const;
};

struct ButtonEvent {
  int code;
  int value;
};

std::vector<std::string> list_gamepads();

class EvdevGamepad {
 public:
  // Stick axes in [-1,1] scale to vx/vy [m/s] and yaw_rate [rad/s].
  EvdevGamepad(const std::string& path, float max_vx = 1.0F,
               float max_vy = 1.0F, float max_yaw = 1.0F,
               float deadzone = 0.08F, GamepadButtons buttons = {},
               bool trace_buttons = false);
  ~EvdevGamepad();
  EvdevGamepad(const EvdevGamepad&) = delete;
  EvdevGamepad& operator=(const EvdevGamepad&) = delete;
  TwistCommand poll();
  const std::string& path() const noexcept { return path_; }
  // Raw EV_KEY events from the last poll, enabled only by diagnostic tools.
  const std::vector<ButtonEvent>& button_events() const noexcept { return button_events_; }

 private:
  int fd_{-1};
  std::string path_;
  GamepadButtons buttons_;
  bool trace_buttons_;
  std::vector<ButtonEvent> button_events_;
  float max_vx_, max_vy_, max_yaw_, deadzone_;
  int axis_vx_{-1}, axis_vy_{-1}, axis_yaw_{-1};
  int min_vx_{0}, max_axis_vx_{0}, min_vy_{0}, max_axis_vy_{0},
      min_yaw_{0}, max_axis_yaw_{0};
  int value_vx_{0}, value_vy_{0}, value_yaw_{0};
};

}  // namespace nazarite::hardware::controller
