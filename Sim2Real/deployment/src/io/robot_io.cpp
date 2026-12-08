#include "deployment/robot_io.hpp"
#include "imu/dm_imu.hpp"

#include <atomic>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

namespace nazarite::deployment {
namespace {
std::uint64_t monotonic_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return std::uint64_t(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

class ImuWorker {
 public:
  explicit ImuWorker(const Config& config)
      : config_(config), serial_(config.imu_device, config.imu_baud, config.gyro_scale),
        thread_(&ImuWorker::run, this) {}
  ~ImuWorker() { stop_ = true; if (thread_.joinable()) thread_.join(); }

  void fill(State& state) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!error_.empty()) { state.error = error_; return; }
    if (!valid_) { state.ready = false; return; }
    state.robot.angular_velocity_rad_s = latest_.angular_velocity_rad_s;
    state.robot.quaternion_body_to_world_wxyz = latest_.quaternion_body_to_world_wxyz;
    state.imu_time = sample_time_;
    if (Clock::now() - sample_time_ > std::chrono::milliseconds(config_.imu_max_age_ms)) {
      state.ready = false;
    }
  }

 private:
  void run() noexcept {
    try {
      while (!stop_) {
        auto sample = serial_.read_sample(100);
        if (config_.quaternion_inverse) {
          for (std::size_t i = 1; i < 4; ++i) sample.quaternion_body_to_world_wxyz[i] *= -1;
        }
        sample = imu::transform_to_body(sample, config_.sensor_to_body);
        const auto now_ns = monotonic_ns();
        if (!sample.has_angular_velocity || !sample.has_quaternion || sample.timestamp_ns > now_ns) {
          throw std::runtime_error("incomplete IMU sample");
        }
        const auto age = std::chrono::nanoseconds(now_ns - sample.timestamp_ns);
        std::lock_guard<std::mutex> lock(mutex_);
        latest_ = sample;
        sample_time_ = Clock::now() - age;
        valid_ = true;
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_ = std::string("IMU: ") + e.what();
    }
  }

  Config config_;
  imu::DmImuSerial serial_;
  std::atomic<bool> stop_{false};
  mutable std::mutex mutex_;
  imu::ImuSample latest_;
  Clock::time_point sample_time_{};
  bool valid_{false};
  std::string error_;
  std::thread thread_;  // Started only after every shared member is initialized.
};

void check_devices(const Config& config, bool actuate) {
  std::set<std::filesystem::path> resolved;
  for (const auto& port : config.ports) {
    const auto device = std::filesystem::canonical(port);
    if (!resolved.insert(device).second) throw std::runtime_error("motor ports refer to the same device");
    const auto latency = std::filesystem::path("/sys/bus/usb-serial/devices") /
                         device.filename() / "latency_timer";
    std::ifstream file(latency);
    int ms = 0;
    if (file >> ms) {
      std::cout << "USB " << device << " latency_timer_ms=" << ms << '\n';
      if (ms > 1 && actuate) {
        throw std::runtime_error("set " + latency.string() + " to 1 ms before --run");
      }
    }
  }
  if (resolved.count(std::filesystem::canonical(config.imu_device))) {
    throw std::runtime_error("IMU and motor port refer to the same device");
  }
}

class HardwareIO final : public RobotIO {
 public:
  HardwareIO(Config config, Calibration calibration, bool actuate)
      : config_(std::move(config)), calibration_(calibration), actuate_(actuate) {
    check_devices(config_, actuate_);
    bus_ = std::make_unique<motor::AsyncMotorSystem>(config_.ports, config_.motor_baud,
        motor::kActionIndexMotorIds, config_.motor_timeout_ms);
    imu_ = std::make_unique<ImuWorker>(config_);
  }
  ~HardwareIO() override { stop(); }

  State read() override {
    State result;
    result.ready = true;
    result.motors = bus_->snapshot();
    if (result.motors.faulted || !result.motors.running) {
      result.error = "motor bus: " + result.motors.last_error;
      return result;
    }
    const auto now = Clock::now();
    for (std::size_t i = 0; i < 12; ++i) {
      if (!result.motors.has_feedback[i] ||
          now - result.motors.feedback_time[i] > std::chrono::milliseconds(config_.feedback_max_age_ms)) {
        result.ready = false;
        continue;
      }
      const auto& f = result.motors.feedback[i];
      if (!calibration_.angle_branch_resolved(i)) {
        calibration_.resolve_angle_branch(i, f.position_rad,
                                          config_.joint_lower[i], config_.joint_upper[i]);
        std::cout << "angle_branch id=" << i << " turns="
                  << calibration_.angle_branch_turns(i) << " q_rad="
                  << calibration_.joint_position(i, f.position_rad) << '\n';
      }
      if (f.error || f.warning || (f.enabled && f.timeout_triggered) ||
          !std::isfinite(f.torque_nm) ||
          f.driver_temp_c > config_.max_driver_temp || f.winding_temp_c > config_.max_winding_temp) {
        result.error = "motor fault/warning/invalid torque/temperature at ID " + std::to_string(i);
      }
      result.robot.joint_position_rad[i] = calibration_.joint_position(i, f.position_rad);
      result.robot.joint_velocity_rad_s[i] = calibration_.joint_velocity(i, f.speed_rad_s);
    }
    imu_->fill(result);
    return result;
  }

  void write(const Output& output) override {
    auto actual = output;
    actual.enabled = actuate_ && output.enabled;
    bus_->submit_commands(motor_commands(actual, calibration_));
  }

  void stop() noexcept override { if (bus_) bus_->stop(); }

 private:
  Config config_;
  Calibration calibration_;
  bool actuate_;
  std::unique_ptr<motor::AsyncMotorSystem> bus_;
  std::unique_ptr<ImuWorker> imu_;
};

class MockIO final : public RobotIO {
 public:
  explicit MockIO(const Config& config) : config_(config) {
    robot_.joint_position_rad = config_.default_joint_position;
  }
  State read() override {
    State result;
    result.ready = true;
    result.robot = robot_;
    result.imu_time = Clock::now();
    result.motors.running = true;
    result.motors.active_legs.fill(true);
    result.motors.has_feedback.fill(true);
    result.motors.feedback_time.fill(Clock::now());
    return result;
  }
  void write(const Output& output) override {
    for (std::size_t i = 0; i < 12; ++i) {
      // A small follower lag avoids instantaneous position jumps in software
      // tests. There are still no contacts, gravity dynamics or body motion.
      const float increment = output.enabled ?
          0.2F * (output.target[i] - robot_.joint_position_rad[i]) : 0;
      robot_.joint_velocity_rad_s[i] = increment / config_.control_dt;
      robot_.joint_position_rad[i] += increment;
    }
  }
  void stop() noexcept override { robot_.joint_velocity_rad_s.fill(0); }

 private:
  Config config_;
  him::RobotState robot_;
};
}  // namespace

std::unique_ptr<RobotIO> make_mock_io(const Config& config) {
  return std::make_unique<MockIO>(config);
}
std::unique_ptr<RobotIO> make_hardware_io(const Config& config,
                                       const Calibration& calibration, bool actuate) {
  return std::make_unique<HardwareIO>(config, calibration, actuate);
}

}  // namespace nazarite::deployment
