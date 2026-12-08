#pragma once

#include "calibration_service.hpp"

#include <csignal>
#include <string>

namespace nazarite::tools::motor_calibration {

class HttpServer {
 public:
  HttpServer(MotorCalibrationService& service, std::string web_root, int port,
             volatile std::sig_atomic_t* stop_flag);
  int run();

 private:
  void handle_client(int client_fd);
  MotorCalibrationService& service_;
  std::string web_root_;
  int port_{0};
  volatile std::sig_atomic_t* stop_flag_{nullptr};
};

}  // namespace nazarite::tools::motor_calibration
