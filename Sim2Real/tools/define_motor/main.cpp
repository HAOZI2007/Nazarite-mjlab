#include "http_server.hpp"

#include <csignal>
#include <iostream>
#include <stdexcept>
#include <string>

#ifndef DEFINE_MOTOR_WEB_ROOT
#define DEFINE_MOTOR_WEB_ROOT "web"
#endif

namespace {
volatile std::sig_atomic_t stop_requested = 0;
void handle_signal(int) { stop_requested = 1; }

void print_help(const char* program) {
  std::cout << "Usage: " << program
            << " [--port 8080] [--baud 6000000] [--output-dir .]"
               " [--web-root PATH] [--mock] PORT0 PORT1 PORT2 PORT3\n"
            << "PORT0..PORT3 are the four USB-RS485 channels in FL, FR, RR, RL order.\n"
            << "Motor IDs are global 0..11: each channel carries three consecutive IDs.\n"
            << "--mock starts without serial ports so the web UI can be checked safely.\n";
}

int parse_int(const std::string& text, const char* name) {
  std::size_t used = 0;
  const auto value = std::stoi(text, &used);
  if (used != text.size()) throw std::invalid_argument(std::string("invalid ") + name);
  return value;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    int port = 8080;
    int baud = 6000000;
    bool mock = false;
    std::string output_dir = ".";
    std::string web_root = DEFINE_MOTOR_WEB_ROOT;
    nazarite::hardware::motor::LegDevices devices{};
    int device_count = 0;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--help") {
        print_help(argv[0]);
        return 0;
      } else if (arg == "--mock") {
        mock = true;
      } else if (arg == "--port" || arg == "--baud" || arg == "--output-dir" ||
                 arg == "--web-root") {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
        const std::string value = argv[++i];
        if (arg == "--port") port = parse_int(value, "port");
        else if (arg == "--baud") baud = parse_int(value, "baud");
        else if (arg == "--output-dir") output_dir = value;
        else web_root = value;
      } else if (!arg.empty() && arg[0] == '-') {
        throw std::invalid_argument("unknown option: " + arg);
      } else if (device_count < 4) {
        devices[device_count++] = arg;
      } else {
        throw std::invalid_argument("expected exactly four serial devices");
      }
    }
    if (!mock && device_count != 4) {
      throw std::invalid_argument("four serial devices are required unless --mock is used");
    }
    if (baud != 4000000 && baud != 6000000) {
      throw std::invalid_argument("baud must be 4000000 or 6000000");
    }
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    nazarite::tools::motor_calibration::MotorCalibrationService service(
        devices, baud, mock, output_dir);
    nazarite::tools::motor_calibration::HttpServer server(service, web_root, port,
                                                   &stop_requested);
    return server.run();
  } catch (const std::exception& error) {
    std::cerr << "motor calibration failed: " << error.what() << '\n';
    return 1;
  }
}
