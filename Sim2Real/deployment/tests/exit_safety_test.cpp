#include "deployment/calibration.hpp"
#include "deployment/controller.hpp"
#include "deployment/torque_monitor.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace d = nazarite::deployment;
namespace {
void check(bool value, const char* reason) { if (!value) throw std::runtime_error(reason); }
template <class F> void rejects(F f, const std::string& reason) {
  try { f(); }
  catch (const std::exception& e) {
    if (std::string(e.what()).find(reason) != std::string::npos) return;
    throw;
  }
  throw std::runtime_error("expected rejection: " + reason);
}
d::State state() {
  d::State s;
  s.ready = true;
  s.robot.joint_position_rad = d::Config{}.stand_target;
  return s;
}
std::array<float, 4> quaternion(double roll, double pitch, double yaw = 0) {
  const double cr = std::cos(roll / 2), sr = std::sin(roll / 2);
  const double cp = std::cos(pitch / 2), sp = std::sin(pitch / 2);
  const double cy = std::cos(yaw / 2), sy = std::sin(yaw / 2);
  return {float(cr * cp * cy + sr * sp * sy), float(sr * cp * cy - cr * sp * sy),
          float(cr * sp * cy + sr * cp * sy), float(cr * cp * sy - sr * sp * cy)};
}

void attitude_test() {
  d::Config c;
  c.max_roll = 0.5F;
  c.max_pitch = 1.0F;
  c.tilt_window_samples = 4;
  c.tilt_trigger_samples = 3;
  d::SafetyMonitor monitor(c);
  auto s = state();
  // Combined tilt exceeds the old 60-degree criterion, but each axis is valid.
  check(std::cos(0.49) * std::cos(0.99) < 0.5, "test pose exceeds old combined tilt");
  s.robot.quaternion_body_to_world_wxyz = quaternion(0.49, 0.99, 2.2);
  for (int i = 0; i < 20; ++i) {
    const auto status = monitor.check(s, {}, i * 0.02);
    check(std::abs(status.roll_rad - 0.49F) < 1e-5 &&
          std::abs(status.pitch_rad - 0.99F) < 1e-5, "body roll/pitch extraction ignores yaw");
  }
  d::SafetyMonitor independent(c);
  for (int i = 0; i < 4; ++i) {
    s.robot.quaternion_body_to_world_wxyz = i % 2 ? quaternion(0, -1.1) : quaternion(-0.6, 0);
    (void)independent.check(s, {}, i * 0.02);
  }
  s.robot.quaternion_body_to_world_wxyz = quaternion(0.6, 0);
  (void)independent.check(s, {}, 0.08);
  check(independent.check(s, {}, 0.10).roll_warning, "roll window warns without stopping");

  d::SafetyMonitor pitch(c);
  s.robot.quaternion_body_to_world_wxyz = quaternion(0, 1.1);
  (void)pitch.check(s, {}, 0);
  (void)pitch.check(s, {}, 0.02);
  check(pitch.check(s, {}, 0.04).pitch_warning, "pitch window warns without stopping");
  d::SafetyMonitor upside_down(c);
  s.robot.quaternion_body_to_world_wxyz = {0, 1, 0, 0};
  (void)upside_down.check(s, {}, 0);
  (void)upside_down.check(s, {}, 0.02);
  check(upside_down.check(s, {}, 0.04).roll_warning, "inverted body warns without stopping");
  s.robot.quaternion_body_to_world_wxyz = quaternion(0, 0);
  for (int tick = 3; tick < 7; ++tick) {
    const auto status = upside_down.check(s, {}, tick * 0.02);
    if (tick == 6) check(!status.roll_warning && !status.pitch_warning, "window warnings recover");
  }
}

void feedback_limiting_test() {
  d::Config c;
  auto s = state();
  s.robot.joint_position_rad[3] = c.joint_lower[3] - 0.2F;
  s.robot.joint_position_rad[8] = c.joint_upper[8] + 0.2F;
  s.robot.joint_velocity_rad_s[3] = -c.max_joint_speed - 2;
  s.robot.joint_velocity_rad_s[8] = c.max_joint_speed + 2;
  d::SafetyMonitor monitor(c);
  const auto status = monitor.check(s, {}, 0);
  check(status.joint_angle_warning[3] && status.joint_angle_warning[8] &&
        status.joint_speed_warning[3] && status.joint_speed_warning[8],
        "finite feedback excursions warn without stopping");
  const auto policy = d::limit_policy_feedback(s.robot, c);
  check(policy.joint_position_rad[3] == c.joint_lower[3] &&
        policy.joint_position_rad[8] == c.joint_upper[8] &&
        policy.joint_velocity_rad_s[3] == -c.max_joint_speed &&
        policy.joint_velocity_rad_s[8] == c.max_joint_speed,
        "both signs of policy feedback are clipped");
  check(s.robot.joint_velocity_rad_s[8] > c.max_joint_speed &&
        s.robot.joint_position_rad[8] > c.joint_upper[8], "raw measurements remain unmodified");
  d::Controller controller(c, [](const auto&) { return d::Joints{}; });
  d::Input start;
  start.stand = true;
  const auto blocked = controller.step(s, start, 0);
  check(blocked.safety.stand_blocked && !blocked.enabled, "moving stand request is ignored without STOP");
  s.robot.joint_velocity_rad_s.fill(0);
  const auto accepted = controller.step(s, start, 0.02);
  check(accepted.enabled && accepted.target[3] == c.joint_lower[3] &&
        accepted.target[8] == c.joint_upper[8], "outside starting pose commands only in-range targets");
  s.robot.joint_position_rad[0] = std::numeric_limits<float>::infinity();
  rejects([&] { monitor.check(s, {}, 0.04); }, "nonfinite");
  rejects([&] { d::limit_policy_feedback(s.robot, c); }, "nonfinite");
}

void tracking_test() {
  d::Config c;
  c.tracking_error_enabled = true;  // Legacy flags do not restore a STOP.
  c.max_tracking_error = 0.6F;
  c.tracking_warn_seconds = 0.2;
  d::SafetyMonitor monitor(c);
  auto s = state();
  d::Output previous;
  previous.enabled = true;
  previous.target = s.robot.joint_position_rad;
  previous.kp = c.motor_kp;
  previous.target[8] += 0.7F;
  check(!monitor.check(s, previous, 0).tracking_warning[8], "transient lag does not warn");
  auto status = monitor.check(s, previous, 0.21);
  check(status.tracking_warning[8] && std::abs(status.tracking_error[8] - 0.7F) < 1e-6F,
        "sustained lag is reported without throwing");
  previous.target[8] -= 0.7F;
  check(!monitor.check(s, previous, 0.23).tracking_warning[8], "warning recovers when error recovers");
  previous.target[8] += 0.7F;
  check(!monitor.check(s, previous, 0.25).tracking_warning[8], "duration resets on recovery");
  previous.kp.fill(0);
  check(!monitor.check(s, previous, 0.6).tracking_warning[8], "damping has no position tracking requirement");
  s.robot.angular_velocity_rad_s[0] = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { monitor.check(s, previous, 0.62); }, "gyro");
}

void torque_warning_test() {
  d::Config c;
  auto s = state();
  d::SafetyMonitor monitor(c);
  d::Output out;
  out.enabled = true;
  out.target = s.robot.joint_position_rad;
  out.kp = c.motor_kp;
  out.kd = c.motor_kd;
  out.target[2] -= 1.2F;
  out.target[5] += 1.2F;
  s.motors.feedback[2].torque_nm = -40;
  s.motors.feedback[5].torque_nm = 40;
  const auto kp = out.kp, kd = out.kd, target = out.target;
  out.safety = monitor.check(s, {}, 0);
  d::monitor_pd_effort(s, out, c);
  check(out.enabled && out.estimated_torque_warning[2] && out.estimated_torque_warning[5] &&
        out.safety.feedback_torque_warning[2] && out.safety.feedback_torque_warning[5],
        "positive and negative effort excursions are nonfatal warnings");
  check(out.kp == kp && out.kd == kd && out.target == target &&
        out.estimated_pd_torque[2] < -c.max_torque && out.estimated_pd_torque[5] > c.max_torque &&
        s.motors.feedback[2].torque_nm == -40 && s.motors.feedback[5].torque_nm == 40,
        "diagnostics never reduce gains, change targets or fake measured torque");
  const auto cal = d::Calibration::identity_for_mock();
  const auto commands = d::motor_commands(out, cal);
  check(commands[2].enabled && commands[2].kp_nm_rad == kp[2] && commands[2].kd_nm_per_rad_s == kd[2],
        "motor commands retain configured PD despite warnings");
  out.target = s.robot.joint_position_rad;
  s.motors.feedback[2].torque_nm = 0;
  s.motors.feedback[5].torque_nm = 0;
  out.safety = monitor.check(s, {}, 0.02);
  d::monitor_pd_effort(s, out, c);
  check(!out.estimated_torque_warning[2] && !out.safety.feedback_torque_warning[2],
        "torque warnings recover");
  out.stage = d::Stage::Damping;
  out.kp.fill(0);
  out.kd.fill(c.damping_kd);
  s.robot.joint_velocity_rad_s[2] = 25;
  d::monitor_pd_effort(s, out, c);
  check(out.estimated_torque_warning[2] && out.kp[2] == 0 && out.kd[2] == c.damping_kd,
        "damping effort excursions do not reduce D or stop");
  s.motors.feedback[2].torque_nm = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { monitor.check(s, {}, 0.04); }, "nonfinite motor torque");
  out.target[2] = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { d::monitor_pd_effort(s, out, c); }, "nonfinite PD effort");
}

void exit_test() {
  d::Config c;
  c.gain_seconds = 0.04;
  c.stand_min_seconds = 0.1;
  c.settle_seconds = 0.04;
  c.blend_seconds = 0.04;
  c.stand_speed = 2;
  c.stand_acceleration = 10;
  c.stand_expected = c.stand_target;
  c.down_min_seconds = 0.1;
  c.down_speed = 2;
  c.down_acceleration = 10;
  c.kp_scale = 1.1F;
  c.kd_scale = 1.05F;
  c.motor_kp[8] = 40;
  auto s = state();
  s.robot.joint_position_rad[2] -= 0.3F;
  const auto initial = s.robot.joint_position_rad;
  int inference_count = 0, tick = 0;
  d::Controller controller(c, [&](const auto&) { ++inference_count; return d::Joints{}; });
  d::Output previous;
  const auto step = [&](d::Input input = {}) {
    const auto out = controller.step(s, input, tick++ * double(c.control_dt));
    if (out.enabled && out.stage != d::Stage::Damping && previous.enabled &&
        previous.stage != d::Stage::Damping) {
      for (std::size_t i = 0; i < 12; ++i) {
        check(std::abs(out.target[i] - previous.target[i]) <= c.max_target_speed * c.control_dt + 1e-5F,
              "exit targets respect slew limits");
      }
    }
    s.robot.joint_position_rad = out.target;
    previous = out;
    return out;
  };
  d::Input down;
  down.down = true;
  check(!step(down).enabled, "down before standing never enables motors");
  d::Input damping;
  damping.damping = true;
  check(!step(damping).enabled, "damping in waiting never enables motors");
  d::Input start;
  start.stand = true;
  (void)step(start);
  for (int i = 0; i < 200 && controller.stage() != d::Stage::Ready; ++i) (void)step();
  check(controller.stage() == d::Stage::Ready, "standing completes");
  d::Input policy;
  policy.policy = true;
  (void)step(policy);
  for (int i = 0; i < 5; ++i) (void)step();
  check(controller.stage() == d::Stage::Policy, "HIM starts");
  check(std::abs(previous.kp[8] - 44) < 1e-5F && std::abs(previous.kd[8] - 1.89F) < 1e-5F,
        "runtime PD is used in both standing and policy");
  const int before_exit = inference_count;
  check(step(down).stage == d::Stage::Lowering, "normal exit starts lowering");
  for (int i = 0; i < 200 && controller.stage() != d::Stage::Damping; ++i) (void)step();
  check(controller.stage() == d::Stage::Damping && inference_count == before_exit,
        "lowering stops HIM and ends in damping");
  for (std::size_t i = 0; i < 12; ++i) {
    check(std::abs(previous.target[i] - initial[i]) < 1e-5F && previous.kp[i] == 0 &&
          previous.kd[i] == c.damping_kd, "returns to captured pose, then drops stiffness");
  }
  auto cal = d::Calibration::identity_for_mock();
  const auto commands = d::motor_commands(previous, cal);
  for (const auto& cmd : commands) {
    check(cmd.enabled && cmd.timeout_protection && cmd.kp_nm_rad == 0 &&
          cmd.speed_rad_s == 0 && cmd.torque_nm == 0 && cmd.kd_nm_per_rad_s == c.damping_kd,
          "damping wire commands preserve watchdog and zero position stiffness");
  }
  check(step(policy).stage == d::Stage::Damping, "Y cannot directly resume HIM from damping");
  check(step(start).stage == d::Stage::GainRamp, "X restarts standing from damping");
  d::Input simultaneous = start;
  simultaneous.damping = true;
  simultaneous.policy = true;
  simultaneous.down = true;
  check(step(simultaneous).stage == d::Stage::Damping, "damping dominates motion requests");
  simultaneous.stop = true;
  rejects([&] { step(simultaneous); }, "STOP");
}
}  // namespace

int main() {
  try {
    attitude_test();
    feedback_limiting_test();
    tracking_test();
    torque_warning_test();
    exit_test();
    std::cout << "attitude windows, tracking warnings and exit states passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
