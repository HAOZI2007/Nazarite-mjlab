#include "calibration_service.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

int main() {
  namespace calibration = nazarite::tools::motor_calibration;
  namespace motor = nazarite::hardware::motor;
  const auto output_dir = std::filesystem::temp_directory_path() /
      ("motor_calibration_test_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));

  try {
    calibration::MotorCalibrationService service({}, 6000000, true,
                                                  output_dir.string());
    service.set_frozen(0, true);
    service.set_frozen(1, true);
    const auto before = service.snapshot();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto frozen = service.snapshot();
    if (!frozen[0].frozen ||
        frozen[0].angle_rad != before[0].angle_rad ||
        std::abs(frozen[0].live_angle_rad - before[0].live_angle_rad) < 5e-4F) {
      throw std::runtime_error("freeze must latch the displayed feedback angle");
    }

    calibration::XmlAngles xml_angles{};
    calibration::MotorDirections directions{};
    xml_angles[0] = 0.2;
    xml_angles[1] = -0.3;
    directions[0] = 1;
    directions[1] = -1;
    const auto generated = service.generate(xml_angles, directions);
    std::istringstream exported(generated.content);
    std::string line;
    std::size_t count = 0;
    while (std::getline(exported, line)) {
      if (line.empty() || line.front() == '#') continue;
      std::istringstream fields(line);
      std::size_t id;
      std::string sign, measured, xml, offset, measured_deg, xml_deg, offset_deg, source;
      if (!(fields >> id >> sign >> measured >> xml >> offset >> measured_deg >>
            xml_deg >> offset_deg >> source) || id != count++) {
        throw std::runtime_error("invalid calibration export columns");
      }
      if (id < 2) {
        const int direction = std::stoi(sign);
        const double bias = std::stod(offset);
        const double measured_rad = std::stod(measured);
        const double measured_degrees = std::stod(measured_deg);
        if (direction != *directions[id] || source != "frozen" ||
            std::abs(measured_rad - before[id].angle_rad) > 1e-8 ||
            std::abs(direction * measured_rad + bias - *xml_angles[id]) > 1e-8 ||
            std::abs(direction * (*xml_angles[id] - bias) - measured_rad) > 1e-8 ||
            std::abs(measured_degrees - measured_rad * 180.0 / 3.14159265358979323846) > 1e-6 ||
            std::abs(std::stod(offset_deg) - bias * 180.0 / 3.14159265358979323846) > 1e-6) {
          throw std::runtime_error("export must map both motor directions to XML and back");
        }
      } else if (sign != "null" || measured != "null" || xml != "null" || offset != "null" ||
                 measured_deg != "null" || xml_deg != "null" || offset_deg != "null" ||
                 source != "null") {
        throw std::runtime_error("uncalibrated motor rows must export null");
      }
    }
    if (count != motor::kMotorCount) throw std::runtime_error("export needs all IDs");
    if (!std::filesystem::exists(output_dir / generated.filename)) {
      throw std::runtime_error("generated file must be saved to output directory");
    }
    const auto must_reject = [&]() {
      bool rejected = false;
      try {
        (void)service.generate(xml_angles, directions);
      } catch (const std::exception&) {
        rejected = true;
      }
      if (!rejected) throw std::runtime_error("invalid calibration must be rejected");
    };
    directions[1].reset();
    must_reject();
    directions[1] = 0;
    must_reject();
    directions[1] = 2;
    must_reject();
    directions[1] = -1;
    xml_angles[1] = std::numeric_limits<double>::quiet_NaN();
    must_reject();
    xml_angles[1] = -0.3;

    // A direction correction uses the same raw frozen measurement.
    directions[1] = 1;
    const auto corrected = service.generate(xml_angles, directions);
    if (corrected.content == generated.content ||
        service.snapshot()[1].angle_rad != before[1].angle_rad) {
      throw std::runtime_error("changing direction must preserve frozen raw feedback");
    }

    service.set_frozen(0, false);
    const auto live = service.snapshot();
    if (live[0].frozen ||
        std::abs(live[0].angle_rad - live[0].live_angle_rad) > 1e-6F) {
      throw std::runtime_error("unfreeze must restore live feedback");
    }
    bool rejected = false;
    try {
      (void)service.generate(xml_angles, directions);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    if (!rejected) {
      throw std::runtime_error("offset generation must require frozen feedback");
    }

    std::filesystem::remove_all(output_dir);
    std::cout << "Motor calibration freeze tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::filesystem::remove_all(output_dir);
    std::cerr << "Motor calibration freeze test failed: " << error.what() << '\n';
    return 1;
  }
}
