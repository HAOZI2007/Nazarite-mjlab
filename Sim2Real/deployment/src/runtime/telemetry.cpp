#include "deployment/telemetry.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace nazarite::xz1::deployment {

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
      file_ << '\n';
      if (row.seconds - last_print >= 1 || o.stage != last_stage) {
        std::cout << std::fixed << std::setprecision(3)
                  << "t=" << row.seconds << " stage=" << stage_name(o.stage)
                  << " motor_enabled=" << o.enabled << " work_ms=" << row.work_ms
                  << " inference_ms=" << o.inference_ms << '\n';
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

}  // namespace nazarite::xz1::deployment
