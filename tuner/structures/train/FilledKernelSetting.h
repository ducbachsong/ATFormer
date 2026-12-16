// FilledKernelSetting.h: a setting whose hidden knobs the model fills in, one at a time, and the order it filled them.
#ifndef TUNER_STRUCTURES_TRAIN_FILLED_KERNEL_SETTING_H
#define TUNER_STRUCTURES_TRAIN_FILLED_KERNEL_SETTING_H

#include <string>
#include <vector>

#include "../run/KernelSetting.h"

namespace tuner {

/// A setting the model fills in: its knobs' values, the knobs still hidden, and the knobs it filled, in the order it
/// filled them. GRPO trains each choice on the row as it stood when the model made it, which that order gives back.
class FilledKernelSetting {
 private:
  KernelSetting kernel_setting_;  // A value for every knob; a hidden knob's value is a stand-in until it is filled.
  std::vector<std::string> hidden_knob_names_;  // The knobs still hidden, which the model has yet to fill in.
  std::vector<std::string> filled_knob_names_;  // The knobs the model filled in, in the order it filled them.

 public:
  const KernelSetting& get_kernel_setting() const { return kernel_setting_; }
  void set_kernel_setting(const KernelSetting& kernel_setting) { kernel_setting_ = kernel_setting; }
  const std::vector<std::string>& get_hidden_knob_names() const { return hidden_knob_names_; }
  void set_hidden_knob_names(const std::vector<std::string>& hidden_knob_names) { hidden_knob_names_ = hidden_knob_names; }
  const std::vector<std::string>& get_filled_knob_names() const { return filled_knob_names_; }
  void set_filled_knob_names(const std::vector<std::string>& filled_knob_names) { filled_knob_names_ = filled_knob_names; }
  void add_filled_knob_name(const std::string& filled_knob_name) { filled_knob_names_.push_back(filled_knob_name); }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TRAIN_FILLED_KERNEL_SETTING_H
