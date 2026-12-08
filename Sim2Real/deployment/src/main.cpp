#include "deployment/calibration.hpp"
#include "deployment/controller.hpp"
#include "deployment/operator_input.hpp"
#include "deployment/robot_io.hpp"
#include "deployment/telemetry.hpp"
#include "deployment/onnx_policy.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#ifndef XZ2_DEPLOYMENT_CONFIG
#define XZ2_DEPLOYMENT_CONFIG "configs/xz2_him.conf"
#endif

namespace {
volatile std::sig_atomic_t interrupted = 0;
void on_signal(int) { interrupted = 1; }

struct StopGuard {
  nazarite::deployment::RobotIO& robot;
  ~StopGuard() { robot.stop(); }
};

struct Options {
  std::filesystem::path config{XZ2_DEPLOYMENT_CONFIG};
  std::filesystem::path model;
  std::string mode;
  bool auto_start{false};
  double seconds{0};
};

void help() {
  std::cout << "Usage: xz2_him_deploy --mock|--dry-run|--diagnose|--run|--check [options]\n"
            << "  --config PATH     Hardware/startup/safety configuration\n"
            << "  --model PATH      Override ONNX model (relative to current directory)\n"
            << "  --seconds N       Stop after N seconds; default 0 means until STOP\n"
            << "  --auto-start      Mock only: exercise standing and HIM automatically\n"
            << "--mock: synthetic sensors and motor follower, real ONNX inference\n"
            << "--dry-run: real sensors and inference; motors receive STOP frames only\n"
            << "--diagnose: read real sensors, infer once, report every joint target; no position commands\n"
            << "--run: real motors; waits for operator before enabling\n"
            << "--check: validate config/model/calibration; never open devices\n"
            << "Keys: 1=stand, 2=HIM (after ready), 3=lie down, 4=damping, space/q/Esc=STOP and exit\n"
            << "Gamepad: X=stand, Y=HIM, A=lie down, RB=damping, B/Back=STOP (configurable codes).\n"
            << "Damping stays enabled with Kp=0; it does not support body weight. Ctrl+C sends STOP.\n";
}

Options options(int argc, char** argv) {
  Options result;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--mock" || arg == "--dry-run" || arg == "--diagnose" ||
        arg == "--run" || arg == "--check") {
      if (!result.mode.empty()) throw std::invalid_argument("select exactly one mode");
      result.mode = arg;
    } else if (arg == "--auto-start") result.auto_start = true;
    else if (arg == "--config" || arg == "--model" || arg == "--seconds") {
      if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
      if (arg == "--config") result.config = argv[i];
      else if (arg == "--model") result.model = std::filesystem::absolute(argv[i]);
      else {
        std::size_t used = 0;
        const std::string text = argv[i];
        result.seconds = std::stod(text, &used);
        if (used != text.size() || !std::isfinite(result.seconds) || result.seconds <= 0) {
          throw std::invalid_argument("--seconds must be positive and finite");
        }
      }
    } else throw std::invalid_argument("unknown option: " + arg);
  }
  if (result.mode.empty()) throw std::invalid_argument("select --mock, --dry-run, --diagnose, --run or --check");
  if (result.auto_start && result.mode != "--mock") throw std::invalid_argument("--auto-start is mock only");
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  namespace d = nazarite::deployment;
  namespace h = nazarite::him;
  if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) { help(); return 0; }
  std::unique_ptr<d::RobotIO> robot;
  try {
    const auto args = options(argc, argv);
    auto config = d::load_config(args.config);
    if (!args.model.empty()) config.model = args.model;
    const bool mock = args.mode == "--mock";
    const bool dry_run = args.mode == "--dry-run";
    const bool diagnose = args.mode == "--diagnose";
    std::cout << "mode=" << args.mode << " control_hz=50 model=" << config.model
              << "\nconfig=" << std::filesystem::absolute(args.config)
              << "\nlog=" << config.log << '\n';
    std::cout << "tracking_error=warning_only threshold_rad=" << config.max_tracking_error
              << " duration_seconds=" << config.tracking_warn_seconds << '\n';
    std::cout << "attitude=warning_only joint_feedback=warning_only policy_feedback=clamped"
              << " feedback_speed_limit_rad_s=" << config.max_joint_speed << '\n';
    std::cout << "estimated_pd_torque=warning_only feedback_torque=warning_only"
              << " threshold_nm=" << config.max_torque << " torque_gain_reduction=none\n";
    if (config.tracking_error_enabled) {
      std::cout << "legacy safety.tracking_error_enabled=true ignored: tracking is warning-only\n";
    }
    std::cout << "attitude_limits_rad roll=" << config.max_roll << " pitch=" << config.max_pitch
              << " window=" << config.tilt_window_samples << " trigger=" << config.tilt_trigger_samples << '\n';
    std::cout << "runtime_kp=";
    for (float v : config.motor_kp) std::cout << v * config.kp_scale << ' ';
    std::cout << "\nruntime_kd=";
    for (float v : config.motor_kd) std::cout << v * config.kd_scale << ' ';
    std::cout << "\ndamping_kd=" << config.damping_kd << '\n';
    std::cout << "policy_targets=XML_clamp target_slew=rate_limit max_rad_s="
              << config.max_target_speed << '\n';
    h::OnnxPolicy policy(config.model.string(), config.default_joint_position,
                         config.action_scale, config.kp, config.kd, config.robot);
    d::Calibration calibration = mock ? d::Calibration::identity_for_mock()
                                     : d::Calibration::load(config.calibration);
    h::HimObservation warmup(config.default_joint_position, config.action_offset,
                             config.action_scale, config.joint_lower, config.joint_upper,
                             config.control_dt, config.phase_period);
    h::RobotState rest;
    rest.joint_position_rad = config.default_joint_position;
    const auto rest_observation = warmup.build(rest, {0, 0, 0}, {});
    for (int i = 0; i < 100; ++i) (void)policy.infer(rest_observation);
    if (args.mode == "--check") {
      std::cout << "config, 12-motor calibration, ONNX metadata and warmup: OK; no devices opened\n";
      return 0;
    }
    d::OperatorInput operator_input(config, mock);
    if (args.mode == "--run" && !operator_input.available()) {
      throw std::runtime_error("--run requires an interactive terminal or configured gamepad");
    }
    d::Telemetry telemetry(config.log);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    robot = mock ? d::make_mock_io(config) : d::make_hardware_io(config, calibration,
                                                                  !dry_run && !diagnose);
    StopGuard stop_guard{*robot};  // Runs before telemetry teardown on every exit.

    const auto startup = d::Clock::now();
    while (true) {
      const auto state = robot->read();
      if (!state.error.empty()) throw std::runtime_error(state.error);
      if (state.ready) break;
      if (interrupted || operator_input.poll().stop) { robot->stop(); return 0; }
      if (std::chrono::duration<double>(d::Clock::now() - startup).count() > config.startup_timeout) {
        throw std::runtime_error("startup timed out: need fresh feedback from all 12 motors and IMU");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    if (diagnose) {
      const auto state = robot->read();
      if (!state.error.empty()) throw std::runtime_error(state.error);
      if (!state.ready) throw std::runtime_error("fresh feedback from all motors and IMU is required");
      h::HimObservation observation(config.default_joint_position, config.action_offset,
                                    config.action_scale, config.joint_lower, config.joint_upper,
                                    config.control_dt, config.phase_period);
      const auto input = observation.build(d::limit_policy_feedback(state.robot, config), {0, 0, 0}, {});
      const auto action = policy.infer(input);
      constexpr std::array<const char*, 12> names{
          "FL_hip", "FL_thigh", "FL_shank", "FR_hip", "FR_thigh", "FR_shank",
          "RR_hip", "RR_thigh", "RR_shank", "RL_hip", "RL_thigh", "RL_shank"};
      bool any_violation = false;
      std::cout << "read-only one-step HIM diagnostic; no motor position targets sent\n"
                << "ID joint q_feedback_rad q_feedback_deg policy_action target_rad target_deg "
                   "xml_min_rad xml_max_rad feedback_check target_check\n";
      for (std::size_t i = 0; i < action.size(); ++i) {
        const float q = state.robot.joint_position_rad[i];
        const float target = config.action_offset[i] + config.action_scale[i] * action[i];
        const bool feedback_bad = q < config.joint_lower[i] || q > config.joint_upper[i];
        const bool target_bad = target < config.joint_lower[i] || target > config.joint_upper[i];
        any_violation = any_violation || feedback_bad || target_bad;
        std::cout << i << ' ' << names[i] << ' ' << q << ' ' << q * 180.0F / 3.14159265F
                  << ' ' << action[i] << ' ' << target << ' ' << target * 180.0F / 3.14159265F
                  << ' ' << config.joint_lower[i] << ' ' << config.joint_upper[i]
                  << ' ' << (feedback_bad ? "OUT_OF_RANGE" : "OK")
                  << ' ' << (target_bad ? "OUT_OF_RANGE" : "OK") << '\n';
      }
      robot->stop();
      std::cout << (any_violation ? "diagnostic found range violation\n"
                                  : "all feedback and one-step targets are within XML limits\n");
      return any_violation ? 2 : 0;
    }

    auto control_config = config;
    if (mock) {
      // Mock has no weight/contact forces, so its feedback settles at the
      // commanded target instead of the loaded training equilibrium pose.
      control_config.stand_expected = config.stand_target;
      std::cout << "mock: unloaded position follower; settle reference uses stand.target\n";
    }
    d::Controller controller(control_config, [&](const d::Observation& obs) { return policy.infer(obs); });
    h::HimObservation shadow_observation(config.default_joint_position, config.action_offset,
                                         config.action_scale, config.joint_lower,
                                         config.joint_upper, config.control_dt,
                                         config.phase_period);
    d::Joints shadow_action{};
    std::cout << (dry_run ? "STOP-only shadow inference; no motor enables.\n" :
        "Waiting: 1/X=stand; after ready 2/Y=HIM; 3/A=lie down; 4/RB=damping; space/q/B/Back=STOP.\n");
    const auto begin = d::Clock::now();
    auto next = begin;
    constexpr auto period = std::chrono::milliseconds(20);
    std::uint64_t cycles = 0, overruns = 0;
    int consecutive = 0;
    double total_work = 0, max_work = 0, last_seconds = -1;
    std::vector<double> inference_times;
    inference_times.reserve(30000);
    bool auto_stand = false;
    bool auto_policy = false;
    while (!interrupted) {
      const auto tick = d::Clock::now();
      const double elapsed = std::chrono::duration<double>(tick - begin).count();
      if (args.seconds > 0 && elapsed >= args.seconds) break;
      auto input = operator_input.poll();
      if (input.stop) break;
      if (args.auto_start && !auto_stand) { input.stand = true; auto_stand = true; }
      if (args.auto_start && controller.stage() == d::Stage::Ready && !auto_policy) {
        input.policy = true; auto_policy = true;
      }
      const auto state = robot->read();
      d::Output output;
      if (dry_run) {
        // Reuse all state guards without simulating a standing trajectory on a
        // stationary real robot. Only the hypothetical policy targets are logged.
        d::Input idle;
        const auto checked = controller.step(state, idle, elapsed);
        const auto obs = shadow_observation.build(d::limit_policy_feedback(state.robot, config),
                                                  input.velocity, shadow_action);
        const auto started = d::Clock::now();
        shadow_action = policy.infer(obs);
        output = d::Output{};
        output.safety = checked.safety;
        output.stage = d::Stage::Policy;
        output.command = input.velocity;
        const auto targets = shadow_observation.targets(shadow_action);
        output.target = targets.position_rad;
        output.requested_target = targets.requested_position_rad;
        output.range_limited = targets.range_limited;
        for (std::size_t i = 0; i < shadow_action.size(); ++i) {
          shadow_action[i] = std::clamp((output.target[i] - config.action_offset[i]) /
                                       config.action_scale[i], -10.0F, 10.0F);
        }
        output.action = shadow_action;
        output.inference_ms = std::chrono::duration<double, std::milli>(d::Clock::now() - started).count();
        shadow_observation.advance();
      } else output = controller.step(state, input, elapsed);

      // A long inference must not refresh the motor watchdog with an old state.
      const auto before_write = d::Clock::now();
      if (before_write - tick >= period ||
          (last_seconds >= 0 && elapsed - last_seconds > config.max_cycle_gap_ms / 1000.0)) {
        throw std::runtime_error("cycle exceeded 20 ms before command submission");
      }
      if (interrupted) break;
      if (!mock) {
        if (before_write - state.imu_time > std::chrono::milliseconds(config.imu_max_age_ms)) {
          throw std::runtime_error("IMU expired during control calculation");
        }
        for (const auto& stamp : state.motors.feedback_time) {
          if (before_write - stamp > std::chrono::milliseconds(config.feedback_max_age_ms)) {
            throw std::runtime_error("motor feedback expired during control calculation");
          }
        }
      }
      if (telemetry.failed()) throw std::runtime_error("telemetry writer failed");
      robot->write(output);
      const double work = std::chrono::duration<double, std::milli>(d::Clock::now() - tick).count();
      total_work += work;
      max_work = std::max(max_work, work);
      ++cycles;
      last_seconds = elapsed;
      if (output.stage == d::Stage::Blending || output.stage == d::Stage::Policy) {
        if (inference_times.size() < 30000) inference_times.push_back(output.inference_ms);
      }
      telemetry.push({elapsed, work, state, output});
      next += period;
      const auto done = d::Clock::now();
      if (done > next) {
        ++overruns;
        if (++consecutive >= config.max_consecutive_overruns) throw std::runtime_error("repeated deadline overruns");
        // Never execute catch-up bursts. Start a fresh period after this miss.
        next = done + period;
      } else consecutive = 0;
      std::this_thread::sleep_until(next);
    }
    robot->stop();  // STOP before joining/flushing the telemetry writer.
    const double wall = std::chrono::duration<double>(d::Clock::now() - begin).count();
    std::sort(inference_times.begin(), inference_times.end());
    const double p95 = inference_times.empty() ? 0 : inference_times[(inference_times.size() - 1) * 95 / 100];
    std::cout << std::fixed << std::setprecision(4)
              << "STOP completed; cycles=" << cycles << " actual_hz=" << cycles / wall
              << " mean_work_ms=" << (cycles ? total_work / cycles : 0)
              << " max_work_ms=" << max_work << " inference_p95_ms=" << p95
              << " overruns=" << overruns << " dropped_logs=" << telemetry.dropped() << '\n';
    return 0;
  } catch (const std::exception& e) {
    if (robot) robot->stop();
    std::cerr << "deployment stopped: " << e.what() << '\n';
    return 1;
  }
}
