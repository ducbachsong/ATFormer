// KernelRunResult.h: what one run of a kernel gives back, for the dictionary's fields that are known only after it.
#ifndef TUNER_STRUCTURES_RUN_KERNEL_RUN_RESULT_H
#define TUNER_STRUCTURES_RUN_KERNEL_RUN_RESULT_H

#include <cstddef>
#include <string>

#include "../Enums.h"

namespace tuner {

/// What one run of a kernel gives back.
class KernelRunResult {
 private:
  RunStatus status_ = RunStatus::not_run;  // How the run ended; not_run until it runs.
  double milliseconds_ = 0.0;  // How long the run took on the GPU; 0 when it did not run.
  double tflops_ = 0.0;  // Trillions of operations a second the run reached.
  // The GPU's state right after the run, as NVML reads it; known only for a run that ran.
  bool has_gpu_state_ = false;  // Whether the numbers below and the throttle reason were read.
  double sm_clock_mhz_ = 0.0;  // The SMs' clock.
  double memory_clock_mhz_ = 0.0;  // The memory's clock.
  double power_watts_ = 0.0;  // The power the GPU drew.
  double power_cap_watts_ = 0.0;  // The power the GPU may draw at most.
  double temperature_celsius_ = 0.0;  // The GPU's temperature.
  std::string throttle_reason_;  // Why the GPU held its clocks back, the worst reason, as dictionary.json names it.

 public:
  RunStatus get_status() const { return status_; }
  void set_status(RunStatus status) { status_ = status; }
  double get_milliseconds() const { return milliseconds_; }
  void set_milliseconds(double milliseconds) { milliseconds_ = milliseconds; }
  double get_tflops() const { return tflops_; }
  void set_tflops(double tflops) { tflops_ = tflops; }
  bool has_gpu_state() const { return has_gpu_state_; }
  void set_has_gpu_state(bool has_gpu_state) { has_gpu_state_ = has_gpu_state; }
  double get_sm_clock_mhz() const { return sm_clock_mhz_; }
  void set_sm_clock_mhz(double sm_clock_mhz) { sm_clock_mhz_ = sm_clock_mhz; }
  double get_memory_clock_mhz() const { return memory_clock_mhz_; }
  void set_memory_clock_mhz(double memory_clock_mhz) { memory_clock_mhz_ = memory_clock_mhz; }
  double get_power_watts() const { return power_watts_; }
  void set_power_watts(double power_watts) { power_watts_ = power_watts; }
  double get_power_cap_watts() const { return power_cap_watts_; }
  void set_power_cap_watts(double power_cap_watts) { power_cap_watts_ = power_cap_watts; }
  double get_temperature_celsius() const { return temperature_celsius_; }
  void set_temperature_celsius(double temperature_celsius) { temperature_celsius_ = temperature_celsius; }
  const std::string& get_throttle_reason() const { return throttle_reason_; }
  void set_throttle_reason(const std::string& throttle_reason) { throttle_reason_ = throttle_reason; }

  /// Returns whether the kernel ran to the end, so its numbers can be used.
  bool has_run() const {
    const RunStatus status = get_status();
    return status == RunStatus::ran;
  }

  /// Returns whether the setting failed through its own fault: its copy could not be built, or it crashed the GPU, hung
  /// or could not launch. Such a setting is trained on with 0 TFLOP/s, while one that ran too slow is skipped.
  bool has_failed() const {
    const RunStatus status = get_status();
    return status == RunStatus::compile_failed || status == RunStatus::launch_failed || status == RunStatus::crashed;
  }

  /// Adds the run's speed from its milliseconds: the tflops it reached. A run that did not run keeps it at 0.
  ///
  ///   m   the output's rows
  ///   n   the output's columns
  ///   k   the length of each sum
  void set_speed(std::size_t m, std::size_t n, std::size_t k) {
    const bool ran = has_run();
    if (!ran) return;
    const double milliseconds = get_milliseconds();
    const double tflops = compute_tflops(m, n, k, milliseconds);
    set_tflops(tflops);
  }

  /// Returns how many TFLOP/s a product of these sizes ran at in this time.
  ///
  ///   m              the output's rows
  ///   n              the output's columns
  ///   k              the length of each sum
  ///   milliseconds   how long the product took
  static double compute_tflops(double m, double n, double k, double milliseconds) {
    // A product of these sizes does 2 x m x n x k operations: one multiply and one add for each.
    return 2.0 * m * n * k / (milliseconds * 1e-3) / 1e12;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_RUN_KERNEL_RUN_RESULT_H
