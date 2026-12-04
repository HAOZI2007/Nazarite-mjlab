#pragma once

#include "deployment/him.hpp"
#include "deployment/xz2_profile.hpp"

#ifdef XZ2_HAS_ONNXRUNTIME
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <string>

namespace nazarite::him {
class OnnxPolicy {
 public:
  explicit OnnxPolicy(const std::string& model_path,
                      const std::array<float, 12>& default_position = xz2_config::kDefaultJointPosition,
                      const std::array<float, 12>& action_scale = xz2_config::kActionScale,
                      const std::array<float, 12>& kp = xz2_config::kKp,
                      const std::array<float, 12>& kd = xz2_config::kKd,
                      const std::string& robot_name = "xz2");
  std::array<float, kActionDim> infer(
      const std::array<float, kObservationDim>& observation);

 private:
  Ort::Env env_;
  Ort::SessionOptions options_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_;
  std::string output_name_;
};
}  // namespace nazarite::him
#endif
