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
  auto calibration = d::Calibration::load(path);
  for (std::size_t i = 0; i < 12; ++i) {
    calibration.resolve_angle_branch(i, 0.5F, -1.0F, 1.0F);
  }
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

  auto wrapped = d::Calibration::load(path);
  constexpr float two_pi = 6.28318530717958647692F;
  wrapped.resolve_angle_branch(0, 0.5F + two_pi, -1.0F, 1.0F);
  check(wrapped.angle_branch_turns(0) == 1 &&
        std::abs(wrapped.joint_position(0, 0.5F + two_pi) - 0.2F) < 1e-5F,
        "resolve one extra encoder revolution to the unique XML branch");
  check(std::abs(wrapped.encoder_target(0, 0.2F) - (0.5F + two_pi)) < 1e-5F,
        "inverse target conversion preserves the selected encoder branch");
  rejects([&] { wrapped.resolve_angle_branch(1, 0.5F, -7.0F, 7.0F); },
          "multiple 2pi-equivalent");
  wrapped.resolve_angle_branch(2, 104.0F, -1.0F, 1.0F);
  check(wrapped.joint_position(2, 104.0F) < -1.0F &&
        std::abs(wrapped.encoder_target(2, wrapped.joint_position(2, 104.0F)) - 104.0F) < 1e-4F,
        "out-of-range nearest branch preserves real feedback and inverse mapping");
  auto near_bound = d::Calibration::load(path);
  near_bound.resolve_angle_branch(0, 1.5F + two_pi, -1, 1);
  check(near_bound.angle_branch_turns(0) == 1 &&
        std::abs(near_bound.joint_position(0, 1.5F + two_pi) - 1.2F) < 1e-5F,
        "outside branch is not clamped to fake an in-range measurement");
  rejects([&] { near_bound.resolve_angle_branch(2, float(3.141592653589793 + 0.3), -1, 1); },
          "ambiguous nearest");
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
  config.tracking_error_enabled = true;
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
  const auto limited = controller.step(io->read(), {}, 3.0);
  check(limited.enabled && limited.slew_limited[0] &&
        std::abs(limited.target[0] - output.target[0] - config.max_target_speed * config.control_dt) < 1e-6F,
        "fast target requests are rate limited without stopping");

  auto immediate_tilt_config = config;
  immediate_tilt_config.tilt_window_samples = 1;
  immediate_tilt_config.tilt_trigger_samples = 1;
  d::Controller waiting(immediate_tilt_config, [](const auto&) { return d::Joints{}; });
  auto state = good_state();
  auto tilted = state;
  tilted.robot.quaternion_body_to_world_wxyz = {0.7071068F, 0.7071068F, 0, 0};
  check(waiting.step(tilted, {}, 0).safety.roll_warning, "tilt warns without STOP");

  d::Controller repeated_tilt(config, [](const auto&) { return d::Joints{}; });
  for (int tick = 0; tick < config.tilt_trigger_samples - 1; ++tick) {
    (void)repeated_tilt.step(tilted, {}, tick * config.control_dt);
  }
  check(repeated_tilt.step(tilted, {}, (config.tilt_trigger_samples - 1) * config.control_dt)
            .safety.roll_warning, "persistent tilt warns without STOP");
  d::Controller transient_tilt(config, [](const auto&) { return d::Joints{}; });
  (void)transient_tilt.step(tilted, {}, 0);
  for (int tick = 1; tick < config.tilt_trigger_samples; ++tick) {
    (void)transient_tilt.step(state, {}, tick * config.control_dt);
  }
  check(transient_tilt.stage() == d::Stage::Waiting,
        "one transient tilt sample must not trip the window guard");
  state.robot.joint_position_rad[0] = 2;
  check(waiting.step(state, {}, 0).safety.joint_angle_warning[0], "feedback angle warns without STOP");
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
  check(waiting.step(state, {}, 0.02).enabled,
        "legacy tracking flag cannot turn lag into an immediate STOP");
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
  check(!config.tracking_error_enabled, "legacy tracking flag defaults to false");
  std::ofstream(path) << "safety.tracking_error_enabled = false\n";
  check(!d::load_config(path).tracking_error_enabled, "legacy false flag can be read");
  std::ofstream(path) << "safety.tracking_error_enabled = true\n";
  check(d::load_config(path).tracking_error_enabled, "legacy true flag can be read without restoring STOP");
  std::ofstream(path) << "safety.tracking_error_enabled = 0\n";
  rejects([&] { d::load_config(path); }, "true/false");
  std::ofstream(path) << "gamepad.button_stand = 304\ngamepad.button_policy = 305\n"
                        "gamepad.button_stop = 306\ngamepad.button_back = 315\n"
                        "gamepad.button_down = 308\ngamepad.button_damping = 311\n";
  const auto mapped = d::load_config(path);
  check(mapped.gamepad_buttons.stand == 304 && mapped.gamepad_buttons.policy == 305 &&
        mapped.gamepad_buttons.stop == 306 && mapped.gamepad_buttons.back == 315,
        "custom gamepad key codes must reach deployment config");
  std::ofstream(path) << "gamepad.button_stand = 305\n";
  rejects([&] { d::load_config(path); }, "distinct");
  std::ofstream(path) << "gamepad.button_stop = 9999\n";
  rejects([&] { d::load_config(path); }, "KEY_MAX");
  std::ofstream(path) << "gamepad.button_policy = 307.5\n";
  rejects([&] { d::load_config(path); }, "integer");
  std::ofstream(path) << "stand.max_speed = nan\n";
  rejects([&] { d::load_config(path); }, "finite");
  std::ofstream(path) << "motor.baud = 6000000.5\n";
  rejects([&] { d::load_config(path); }, "integer");
  std::ofstream(path) << "stand.max_speeed = 1\n";
  rejects([&] { d::load_config(path); }, "unknown");
  std::ofstream(path) << "stand.max_speed = 1\nstand.max_speed = 2\n";
  rejects([&] { d::load_config(path); }, "duplicate");

  std::ofstream(path) << "motor.kp_scale = 1.1\nmotor.kd_scale = 1.05\n"
                        "safety.max_tilt_rad = 0.8\nsafety.max_pitch_rad = 1.1\n";
  const auto tuned = d::load_config(path);
  check(tuned.kp == h::xz2_config::kKp && tuned.kd == h::xz2_config::kKd &&
        tuned.kp_scale == 1.1F && tuned.kd_scale == 1.05F,
        "runtime gains can increase without changing the training contract");
  check(tuned.max_roll == 0.8F && tuned.max_pitch == 1.1F,
        "legacy tilt initializes missing axis limits only");
  std::ofstream(path) << "safety.max_pitch_rad = 1.1\nsafety.max_tilt_rad = 0.8\n";
  check(d::load_config(path).max_pitch == 1.1F, "legacy alias is independent of file order");
  std::ofstream(path) << "motor.kp = 38,38,40,38,38,40,38,38,40,38,38,40\n";
  check(d::load_config(path).motor_kp[2] == 40, "per-joint runtime PD configuration");
  std::ofstream(path) << "motor.kp_scale = 1000\n";
  rejects([&] { d::load_config(path); }, "protocol range");
  std::ofstream(path) << "damping.kd = 0\n";
  rejects([&] { d::load_config(path); }, "positive");
  std::ofstream(path) << "safety.max_roll_rad = 1.6\n";
  rejects([&] { d::load_config(path); }, "supported range");
}

void optional_tracking_guard_test() {
  d::Config config;
  config.tracking_error_enabled = false;
  config.gain_seconds = 0.02;
  d::Input start;
  start.stand = true;
  auto state = good_state();
  auto lagging = state;
  lagging.robot.joint_position_rad[0] += 0.7F;
  const auto infer = [](const auto&) { return d::Joints{}; };
  d::Controller allowed(config, infer);
  (void)allowed.step(state, start, 0);
  const auto output = allowed.step(lagging, {}, 0.02);
  check(output.enabled && output.kp[0] == config.kp[0] &&
        std::abs(output.target[0] - lagging.robot.joint_position_rad[0]) > 0.6F,
        "disabled tracking guard allows lag at full gain within other limits");

  d::Controller torque(config, infer);
  (void)torque.step(state, start, 0);
  auto moving = lagging;
  moving.robot.joint_velocity_rad_s[0] = 10;
  const auto torque_output = torque.step(moving, {}, 0.02);
  check(torque_output.enabled && torque_output.estimated_torque_warning[0] &&
        std::abs(torque_output.estimated_pd_torque[0]) > config.max_torque &&
        torque_output.kp[0] == config.motor_kp[0] && torque_output.kd[0] == config.motor_kd[0],
        "estimated torque excursion warns without STOP or changing PD");

  d::Controller limits(config, infer);
  (void)limits.step(state, start, 0);
  auto outside = state;
  outside.robot.joint_position_rad[4] = config.joint_upper[4] + 0.1F;
  check(limits.step(outside, {}, 0.02).safety.joint_angle_warning[4], "angle excursion is warning-only");

  d::Controller speed(config, infer);
  (void)speed.step(state, start, 0);
  auto fast = state;
  fast.robot.joint_velocity_rad_s[0] = config.max_joint_speed + 1;
  check(speed.step(fast, {}, 0.02).safety.joint_speed_warning[0], "speed excursion is warning-only");

  d::Controller stop(config, infer);
  (void)stop.step(state, start, 0);
  d::Input emergency;
  emergency.stop = true;
  rejects([&] { stop.step(lagging, emergency, 0.02); }, "STOP");
}

void policy_limiting_test() {
  d::Config config;
  config.gain_seconds = 0.02;
  config.stand_min_seconds = 0.02;
  config.settle_seconds = 0.02;
  config.blend_seconds = 0.02;
  config.stand_expected = config.stand_target;
  config.max_target_speed = 2;
  config.max_joint_speed = 1;  // A lower motor-speed setting also caps target slew.
  auto state = good_state();
  d::Joints raw{};
  raw[4] = 10;  // A large first policy request is blended/limited rather than rejected.
  d::Observation observation{};
  d::Controller controller(config, [&](const auto& obs) {
    observation = obs;
    return raw;
  });
  int tick = 0;
  d::Output previous;
  const auto step = [&](d::Input input = {}) {
    const auto out = controller.step(state, input, tick++ * double(config.control_dt));
    for (std::size_t i = 0; i < 12; ++i) {
      check(out.target[i] >= config.joint_lower[i] && out.target[i] <= config.joint_upper[i],
            "every applied target stays within XML limits");
      if (previous.enabled) {
        check(std::abs(out.target[i] - previous.target[i]) <=
                  std::min(config.max_target_speed, config.max_joint_speed) * config.control_dt + 1e-6F,
              "every applied target respects the speed bound");
      }
    }
    // Perfect follower isolates request limiting from physical PD saturation.
    state.robot.joint_position_rad = out.target;
    previous = out;
    return out;
  };
  for (int i = 0; i < 100 && controller.stage() != d::Stage::Policy; ++i) {
    d::Input input;
    input.stand = tick == 0;
    input.policy = controller.stage() == d::Stage::Ready;
    (void)step(input);
  }
  check(controller.stage() == d::Stage::Policy, "limiting test reached policy");

  raw[4] = 10;  // FR thigh requests past the 90-degree upper limit.
  auto out = step();
  check(out.enabled && out.range_limited[4] && out.slew_limited[4] &&
        out.requested_target[4] > config.joint_upper[4],
        "out-of-range request continues with visible range and slew limiting");
  const float applied_action = out.action[4];
  out = step();
  check(std::abs(observation[35 + 4] - applied_action) < 1e-6F && applied_action != raw[4],
        "history contains the previously applied action after limiting");
  for (int i = 0; i < 50; ++i) out = step();
  check(out.target[4] == config.joint_upper[4] && out.range_limited[4] && !out.slew_limited[4],
        "sustained request stays at the bound and remains logged");
  state.robot.joint_position_rad[4] = config.joint_upper[4] + 0.06F;
  state.robot.joint_velocity_rad_s[4] = -config.max_joint_speed - 1;
  d::Input command;
  command.velocity = {2, -2, 2};
  out = step(command);
  check(out.safety.joint_angle_warning[4] && out.safety.joint_speed_warning[4] &&
        std::abs(observation[11 + 4] - (config.joint_upper[4] - config.default_joint_position[4])) < 1e-6F &&
        observation[23 + 4] == -config.max_joint_speed,
        "policy receives bounded feedback while raw excursions are reported");
  state.robot.joint_velocity_rad_s.fill(0);
  raw[4] = -10;
  out = step();
  check(out.slew_limited[4], "reversal is rate limited");
  for (int i = 0; i < 200; ++i) out = step();
  check(out.target[4] == config.joint_lower[4] && out.range_limited[4],
        "lower bound is enforced too");

  raw[4] = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { step(); }, "finite");
  raw[4] = 0;
  d::Input stop;
  stop.stop = true;
  rejects([&] { step(stop); }, "STOP");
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
    optional_tracking_guard_test();
    policy_limiting_test();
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
