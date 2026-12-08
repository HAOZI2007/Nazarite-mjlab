#include "deployment/telemetry.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace nazarite::deployment {

Telemetry::Telemetry(const std::filesystem::path& path) {
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
  file_.open(path, std::ios::out | std::ios::trunc);
  if (!file_) throw std::runtime_error("cannot open telemetry: " + path.string());
  file_ << "seconds,stage,enabled,work_ms,inference_ms,vx_m_s,vy_m_s,yaw_rate_rad_s,imu_age_ms"
           ",gyro_x,gyro_y,gyro_z,qw,qx,qy,qz,gravity_x,gravity_y,gravity_z";
  for (int i = 0; i < 12; ++i) {
    file_ << ",q" << i << ",dq" << i << ",target" << i << ",action" << i
          << ",kp" << i << ",kd" << i << ",torque" << i << ",age_ms" << i
          << ",motor_q" << i;
  }
  for (int leg = 0; leg < 4; ++leg) file_ << ",serial_ms" << leg << ",missed" << leg;
  for (int i = 0; i < 12; ++i) {
    file_ << ",requested_target" << i << ",range_limited" << i << ",slew_limited" << i;
  }
  file_ << ",roll_rad,pitch_rad";
  for (int i = 0; i < 12; ++i) {
    file_ << ",tracking_error" << i << ",tracking_seconds" << i << ",tracking_warning" << i;
  }
  file_ << ",roll_warning,pitch_warning,stand_blocked";
  for (int i = 0; i < 12; ++i) {
    file_ << ",joint_angle_warning" << i << ",joint_speed_warning" << i;
  }
  for (int i = 0; i < 12; ++i) {
    file_ << ",estimated_pd_torque" << i << ",estimated_torque_warning" << i
          << ",feedback_torque_warning" << i;
  }
  file_ << '\n' << std::fixed << std::setprecision(6);
  thread_ = std::thread(&Telemetry::run, this);
}

Telemetry::~Telemetry() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void Telemetry::push(Record record) {
  std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
  if (!lock || queue_.size() >= 512) { ++dropped_; return; }
  queue_.push_back(std::move(record));
  wake_.notify_one();
}

void Telemetry::run() noexcept {
  try {
    double last_print = -1;
    Stage last_stage = Stage::Waiting;
    std::array<bool, 12> last_warning{};
    std::array<bool, 12> last_angle_warning{}, last_speed_warning{};
    std::array<bool, 12> last_estimated_torque_warning{}, last_feedback_torque_warning{};
    bool last_roll_warning = false, last_pitch_warning = false, last_stand_blocked = false;
    while (true) {
      Record row;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (queue_.empty() && stopping_) break;
        row = std::move(queue_.front());
        queue_.pop_front();
      }
      const auto& o = row.output;
      const auto age = [&](Clock::time_point stamp) {
        return std::chrono::duration<double, std::milli>(row.recorded_at - stamp).count();
      };
      file_ << row.seconds << ',' << stage_name(o.stage) << ',' << o.enabled << ','
            << row.work_ms << ',' << o.inference_ms << ',' << o.command[0] << ','
            << o.command[1] << ',' << o.command[2] << ',' << age(row.state.imu_time);
      for (float v : row.state.robot.angular_velocity_rad_s) file_ << ',' << v;
      const auto& q = row.state.robot.quaternion_body_to_world_wxyz;
      double norm = 0;
      for (float v : q) { file_ << ',' << v; norm += v * v; }
      file_ << ',' << 2 * (q[0] * q[2] - q[1] * q[3]) / norm
            << ',' << -2 * (q[2] * q[3] + q[0] * q[1]) / norm
            << ',' << 2 * (q[1] * q[1] + q[2] * q[2]) / norm - 1;
      for (std::size_t i = 0; i < 12; ++i) {
        file_ << ',' << row.state.robot.joint_position_rad[i] << ','
              << row.state.robot.joint_velocity_rad_s[i] << ',' << o.target[i]
              << ',' << o.action[i] << ',' << o.kp[i] << ',' << o.kd[i]
              << ',' << row.state.motors.feedback[i].torque_nm
              << ',' << age(row.state.motors.feedback_time[i])
              << ',' << row.state.motors.feedback[i].position_rad;
      }
      for (std::size_t leg = 0; leg < 4; ++leg) {
        file_ << ',' << row.state.motors.last_leg_work_ms[leg]
              << ',' << row.state.motors.missed_deadlines[leg];
      }
      unsigned range_mask = 0, slew_mask = 0;
      for (std::size_t i = 0; i < 12; ++i) {
        file_ << ',' << o.requested_target[i] << ',' << o.range_limited[i] << ',' << o.slew_limited[i];
        if (o.range_limited[i]) range_mask |= 1U << i;
        if (o.slew_limited[i]) slew_mask |= 1U << i;
      }
      file_ << ',' << o.safety.roll_rad << ',' << o.safety.pitch_rad;
      for (std::size_t i = 0; i < 12; ++i) {
        file_ << ',' << o.safety.tracking_error[i] << ',' << o.safety.tracking_seconds[i]
              << ',' << o.safety.tracking_warning[i];
        if (o.safety.tracking_warning[i] != last_warning[i]) {
          std::cout << "tracking_" << (o.safety.tracking_warning[i] ? "warning" : "recovered")
                    << " id=" << i << " error_rad=" << o.safety.tracking_error[i]
                    << " duration_seconds=" << o.safety.tracking_seconds[i]
                    << " t=" << row.seconds << '\n';
        }
      }
      last_warning = o.safety.tracking_warning;
      const auto report = [&](const char* name, bool warning, bool previous, float value) {
        if (warning != previous) {
          std::cout << name << (warning ? "_warning" : "_recovered")
                    << " value_rad=" << value << " t=" << row.seconds << '\n';
        }
      };
      file_ << ',' << o.safety.roll_warning << ',' << o.safety.pitch_warning
            << ',' << o.safety.stand_blocked;
      report("roll", o.safety.roll_warning, last_roll_warning, o.safety.roll_rad);
      report("pitch", o.safety.pitch_warning, last_pitch_warning, o.safety.pitch_rad);
      last_roll_warning = o.safety.roll_warning;
      last_pitch_warning = o.safety.pitch_warning;
      if (o.safety.stand_blocked && !last_stand_blocked) {
        std::cout << "stand_request_ignored: joints are moving; retry X when stationary\n";
      }
      last_stand_blocked = o.safety.stand_blocked;
      for (std::size_t i = 0; i < 12; ++i) {
        file_ << ',' << o.safety.joint_angle_warning[i] << ',' << o.safety.joint_speed_warning[i];
        if (o.safety.joint_angle_warning[i] != last_angle_warning[i]) {
          std::cout << "joint_angle_" << (o.safety.joint_angle_warning[i] ? "warning" : "recovered")
                    << " id=" << i << " q_rad=" << row.state.robot.joint_position_rad[i]
                    << " t=" << row.seconds << '\n';
        }
        if (o.safety.joint_speed_warning[i] != last_speed_warning[i]) {
          std::cout << "joint_speed_" << (o.safety.joint_speed_warning[i] ? "warning" : "recovered")
                    << " id=" << i << " dq_rad_s=" << row.state.robot.joint_velocity_rad_s[i]
                    << " t=" << row.seconds << '\n';
        }
      }
      last_angle_warning = o.safety.joint_angle_warning;
      last_speed_warning = o.safety.joint_speed_warning;
      for (std::size_t i = 0; i < 12; ++i) {
        file_ << ',' << o.estimated_pd_torque[i] << ',' << o.estimated_torque_warning[i]
              << ',' << o.safety.feedback_torque_warning[i];
        if (o.estimated_torque_warning[i] != last_estimated_torque_warning[i]) {
          std::cout << "estimated_torque_" << (o.estimated_torque_warning[i] ? "warning" : "recovered")
                    << " id=" << i << " torque_nm=" << o.estimated_pd_torque[i]
                    << " t=" << row.seconds << '\n';
        }
        if (o.safety.feedback_torque_warning[i] != last_feedback_torque_warning[i]) {
          std::cout << "feedback_torque_" << (o.safety.feedback_torque_warning[i] ? "warning" : "recovered")
                    << " id=" << i << " torque_nm=" << row.state.motors.feedback[i].torque_nm
                    << " t=" << row.seconds << '\n';
        }
      }
      last_estimated_torque_warning = o.estimated_torque_warning;
      last_feedback_torque_warning = o.safety.feedback_torque_warning;
      file_ << '\n';
      if (row.seconds - last_print >= 1 || o.stage != last_stage) {
        std::cout << std::fixed << std::setprecision(3)
                  << "t=" << row.seconds << " stage=" << stage_name(o.stage)
                  << " motor_enabled=" << o.enabled << " work_ms=" << row.work_ms
                  << " inference_ms=" << o.inference_ms
                  << " range_limit_mask=" << range_mask << " slew_limit_mask=" << slew_mask << '\n';
        file_.flush();
        last_print = row.seconds;
        last_stage = o.stage;
      }
      if (!file_) throw std::runtime_error("telemetry write failed");
    }
    file_.flush();
    if (!file_) failed_ = true;
  } catch (...) { failed_ = true; }
}

}  // namespace nazarite::deployment
