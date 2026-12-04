#include "deployment/calibration.hpp"
#include "deployment/controller.hpp"
#include "deployment/robot_io.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace d = nazarite::deployment;
namespace h = nazarite::him;
namespace {
void check(bool value, const char* text) { if (!value) throw std::runtime_error(text); }
template <class F>
void rejects(F action, const std::string& reason) {
  try { action(); }
  catch (const std::exception& error) {
    if (std::string(error.what()).find(reason) != std::string::npos) return;
    throw std::runtime_error("unexpected rejection: " + std::string(error.what()));
  }
  throw std::runtime_error("expected rejection: " + reason);
}
d::State good_state() {
  d::State result;
  result.ready = true;
  result.robot.joint_position_rad = h::xz2_config::kActionOffset;
  return result;
}

void trajectory_test() {
  const d::Joints from = h::xz2_config::kDefaultJointPosition;
  auto to = from;
  to[0] += 0.7F;
  to[3] -= 0.3F;
  d::StandTrajectory path(from, to, 0.2, 0.4, 0.6);
  check(path.sample(-1) == from && path.sample(path.seconds() + 1) == to, "trajectory endpoints");
  auto previous = from;
  double previous_speed = 0;
  constexpr double dt = 0.001;
  for (double t = dt; t < path.seconds(); t += dt) {
    const auto q = path.sample(t);
    const double speed = (q[0] - previous[0]) / dt;
    check(speed >= -1e-5 && speed <= 0.4001, "trajectory speed bound");
    check(std::abs(speed - previous_speed) / dt < 0.7, "trajectory acceleration bound");
    check(std::abs((q[0] - from[0]) / 0.7 - (q[3] - from[3]) / -0.3) < 1e-5,
          "all joints must share trajectory progress");
    previous = q;
    previous_speed = speed;
  }
}

void calibration_test(const std::filesystem::path& directory) {
  const auto path = directory / "motor.txt";
  std::ofstream file(path);
  file << "# format_version: 2\n" << std::fixed << std::setprecision(9);
  for (int i = 0; i < 12; ++i) {
    const int sign = i % 2 ? -1 : 1;
    const double encoder = 0.5, xml = 0.2, bias = xml - sign * encoder;
    constexpr double deg = 180.0 / 3.14159265358979323846;
    file << i << ' ' << sign << ' ' << encoder << ' ' << xml << ' ' << bias << ' '
         << encoder * deg << ' ' << xml * deg << ' ' << bias * deg << " frozen\n";
  }
  file.close();
  const auto calibration = d::Calibration::load(path);
  for (std::size_t i = 0; i < 12; ++i) {
    check(std::abs(calibration.joint_position(i, 0.5F) - 0.2F) < 1e-6F, "calibration forward");
    check(std::abs(calibration.encoder_target(i, 0.2F) - 0.5F) < 1e-6F, "calibration inverse");
    check(calibration.joint_velocity(i, 2) == (i % 2 ? -2 : 2), "velocity direction");
  }
  d::Output output;
  output.target.fill(0.2F);
  output.kp.fill(10);
  output.kd.fill(0.5F);
  auto commands = d::motor_commands(output, calibration);
  for (const auto& c : commands) check(!c.enabled && c.kp_nm_rad == 0, "STOP is disabled");
  output.enabled = true;
  commands = d::motor_commands(output, calibration);
  check(commands[1].enabled && commands[1].timeout_protection &&
        std::abs(commands[1].position_rad - 0.5F) < 1e-6F, "enabled target conversion");
  std::ifstream source(path);
  std::stringstream text;
  text << source.rdbuf();
  auto bad = text.str();
  bad.replace(bad.find("frozen"), 6, "live");
  std::ofstream(path) << bad;
  rejects([&] { d::Calibration::load(path); }, "frozen");
  std::ofstream(path) << "# format_version: 2\n";
  rejects([&] { d::Calibration::load(path); }, "missing calibration");
}

void controller_test() {
  d::Config config;
  config.gain_seconds = 0.1;
  config.stand_min_seconds = 0.2;
  config.settle_seconds = 0.1;
  config.blend_seconds = 0.1;
  config.stand_speed = 2;
  config.stand_acceleration = 10;
  config.stand_expected = config.stand_target;  // Unloaded mock feedback.
  auto io = d::make_mock_io(config);
  int inference_count = 0;
  d::Observation last_observation{};
  d::Joints action{};
  d::Controller controller(config, [&](const d::Observation& obs) {
    ++inference_count;
    last_observation = obs;
    return action;
  });
  d::Output output;
  for (int tick = 0; tick < 150; ++tick) {
    d::Input input;
    if (tick == 1) input.stand = true;
    if (controller.stage() == d::Stage::Ready) input.policy = true;
    if (controller.stage() == d::Stage::Policy) input.velocity[0] = 0.2F;
    const auto state = io->read();
    output = controller.step(state, input, tick * 0.02);
    if (tick == 0) check(!output.enabled, "must start disabled");
    if (tick == 1) check(output.target == state.robot.joint_position_rad &&
                         output.kp[0] < h::xz2_config::kKp[0], "capture current position at reduced gain");
    io->write(output);
  }
  check(controller.stage() == d::Stage::Policy && inference_count > 20, "complete startup to policy");
  check(last_observation[5] == -1 && last_observation[6] > 0,
        "gravity and user velocity reach policy input");
  check(output.target == config.stand_target, "zero action maps to compensated stance");
  check(std::abs(last_observation[11 + 2] - (config.stand_target[2] - h::xz2_config::kDefaultJointPosition[2]))
        < 1e-5F, "observation reference differs from command offset");
  check(last_observation[35] == 0 && last_observation[47 + 35] == 0, "last action history");
  action[0] = 1;
  rejects([&] { controller.step(io->read(), {}, 3.0); }, "slew");

  d::Controller waiting(config, [](const auto&) { return d::Joints{}; });
  auto state = good_state();
  auto tilted = state;
  tilted.robot.quaternion_body_to_world_wxyz = {0.7071068F, 0.7071068F, 0, 0};
  rejects([&] { waiting.step(tilted, {}, 0); }, "tilt");
  state.robot.joint_position_rad[0] = 2;
  rejects([&] { waiting.step(state, {}, 0); }, "feedback outside");
  state = good_state();
  state.ready = false;
  rejects([&] { waiting.step(state, {}, 0); }, "fresh");
  state = good_state();
  d::Input start;
  start.stand = true;
  start.velocity[0] = 0.2F;
  rejects([&] { waiting.step(state, start, 0); }, "center sticks");
  start.velocity.fill(0);
  (void)waiting.step(state, start, 0);
  state.robot.joint_position_rad[0] += 0.7F;
  rejects([&] { waiting.step(state, {}, 0.02); }, "tracking");
  rejects([&] { waiting.step(good_state(), {}, 1); }, "cycle gap");
  d::Input stop;
  stop.stop = true;
  rejects([&] { waiting.step(good_state(), stop, 1); }, "STOP");

  // Under load the measured equilibrium need not equal the commanded target.
  config.stand_expected = h::xz2_config::kDefaultJointPosition;
  d::Controller loaded(config, [](const auto&) { return d::Joints{}; });
  state = good_state();
  for (int tick = 0; tick < 40; ++tick) {
    if (tick > 15) state.robot.joint_position_rad = config.stand_expected;
    (void)loaded.step(state, tick == 0 ? start : d::Input{}, tick * 0.02);
  }
  check(loaded.stage() == d::Stage::Ready, "settle uses expected feedback pose, not compensated target");
}

void config_test(const std::filesystem::path& directory) {
  const auto path = directory / "test.conf";
  std::ofstream(path) << "model = ../policy.onnx\nstand.max_speed = 0.4\nmotor.baud = 6000000\n";
  const auto config = d::load_config(path);
  check(config.robot == "xz2" && config.joint_upper[2] < -0.68F &&
        config.action_offset[0] < 0, "XZ2 profile defaults and limits");
  check(config.model == directory.parent_path() / "policy.onnx", "config-relative model path");
  check(config.stand_speed == 0.4F, "config numeric field");
  std::ofstream(path) << "stand.max_speed = nan\n";
  rejects([&] { d::load_config(path); }, "finite");
  std::ofstream(path) << "motor.baud = 6000000.5\n";
  rejects([&] { d::load_config(path); }, "integer");
  std::ofstream(path) << "stand.max_speeed = 1\n";
  rejects([&] { d::load_config(path); }, "unknown");
  std::ofstream(path) << "stand.max_speed = 1\nstand.max_speed = 2\n";
  rejects([&] { d::load_config(path); }, "duplicate");
}
}  // namespace

int main() {
  const auto directory = std::filesystem::temp_directory_path() /
      ("xz2_runtime_" + std::to_string(d::Clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(directory);
  try {
    trajectory_test();
    calibration_test(directory);
    controller_test();
    config_test(directory);
    std::filesystem::remove_all(directory);
    std::cout << "trajectory, calibration, startup, policy history and fault guards passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::filesystem::remove_all(directory);
    std::cerr << e.what() << '\n';
    return 1;
  }
}
