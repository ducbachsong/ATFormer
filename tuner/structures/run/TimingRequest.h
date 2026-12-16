// TimingRequest.h: what the training program asks its timing worker to time: one setting, and how many runs to give it.
#ifndef TUNER_STRUCTURES_RUN_TIMING_REQUEST_H
#define TUNER_STRUCTURES_RUN_TIMING_REQUEST_H

#include "KernelSetting.h"

namespace tuner {

/// One setting for the timing worker to time, and how many runs to give it.
class TimingRequest {
 private:
  int warmup_run_count_ = 0;  // Runs before the timed ones, not counted.
  int timed_run_count_ = 0;  // Runs whose mean is the setting's time.
  KernelSetting kernel_setting_;  // The setting to time, one value for each knob in the settings file's order.

 public:
  int get_warmup_run_count() const { return warmup_run_count_; }
  void set_warmup_run_count(int warmup_run_count) { warmup_run_count_ = warmup_run_count; }
  int get_timed_run_count() const { return timed_run_count_; }
  void set_timed_run_count(int timed_run_count) { timed_run_count_ = timed_run_count; }
  const KernelSetting& get_kernel_setting() const { return kernel_setting_; }
  void set_kernel_setting(const KernelSetting& kernel_setting) { kernel_setting_ = kernel_setting; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_RUN_TIMING_REQUEST_H
