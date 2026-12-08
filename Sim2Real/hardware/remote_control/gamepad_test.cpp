#include "evdev_gamepad.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <thread>

int main(int argc, char** argv) {
  try {
    std::string path;
    bool buttons_only = false;
    if (argc == 2 && std::string(argv[1]) == "--list") {
      for (const auto& item : nazarite::hardware::controller::list_gamepads()) {
        std::cout << item << '\n';
      }
      return 0;
    }
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--buttons") buttons_only = true;
      else if (arg.rfind("--", 0) == 0 || !path.empty()) {
        std::cerr << "Usage: " << argv[0] << " [--list | [event-path] [--buttons]]\n";
        return 2;
      } else path = arg;
    }
    if (path.empty()) {
      const auto paths = nazarite::hardware::controller::list_gamepads();
      if (paths.size() != 1) {
        std::cerr << "Found " << paths.size() << " gamepad candidates; run " << argv[0]
                  << " --list and pass one event path.\n";
        return 2;
      }
      path = paths.front();
    }
    nazarite::hardware::controller::EvdevGamepad pad(path, 1, 1, 1, 0.08F, {}, true);
    std::cout << "device=" << path << "; read-only gamepad test; no motors opened\n"
              << "Press physical X, Y, B, Back, A, RB; note code when value=1.\n"
              << "Default codes: stand=308 policy=307 stop=305 back=314 down=304 damping=311\n";
    if (!buttons_only) std::cout << "vx_m_s,vy_m_s,yaw_rate_rad_s,stand,policy,stop,down,damping\n";
    std::cout << std::flush;
    while (true) {
      const auto cmd = pad.poll();
      for (const auto& event : pad.button_events()) {
        std::cout << "button code=" << event.code << " value=" << event.value << '\n';
      }
      if (!buttons_only || !pad.button_events().empty()) {
        std::cout << "command=" << cmd.vx << ',' << cmd.vy << ',' << cmd.yaw_rate
                  << " stand=" << cmd.reset_requested << " policy=" << cmd.policy_requested
                  << " stop=" << cmd.stop_requested << " down=" << cmd.down_requested
                  << " damping=" << cmd.damping_requested << std::endl;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  } catch (const std::exception& error) {
    std::cerr << "gamepad error: " << error.what() << '\n';
    return 1;
  }
}
