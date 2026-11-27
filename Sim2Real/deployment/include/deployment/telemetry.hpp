#pragma once

#include "deployment/types.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

namespace nazarite::xz1::deployment {

struct Record {
  double seconds{0};
  double work_ms{0};
  State state;
  Output output;
  Clock::time_point recorded_at{Clock::now()};
};

// Disk and console writes stay off the control loop. The bounded queue drops
// telemetry rather than blocking control when a storage device is slow.
class Telemetry {
 public:
  explicit Telemetry(const std::filesystem::path& path);
  ~Telemetry();
  void push(Record record);
  bool failed() const { return failed_; }
  std::uint64_t dropped() const { return dropped_; }

 private:
  void run() noexcept;
  std::ofstream file_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<Record> queue_;
  bool stopping_{false};
  std::atomic<bool> failed_{false};
  std::atomic<std::uint64_t> dropped_{0};
  std::thread thread_;
};

}  // namespace nazarite::xz1::deployment
