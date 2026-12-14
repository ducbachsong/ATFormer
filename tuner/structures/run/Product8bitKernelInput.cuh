// Product8bitKernelInput.cuh: what an 8-bit product runs on: its sizes, its kernel's entry and its compiled knobs.
#ifndef TUNER_STRUCTURES_RUN_PRODUCT_8BIT_KERNEL_INPUT_CUH
#define TUNER_STRUCTURES_RUN_PRODUCT_8BIT_KERNEL_INPUT_CUH

#include <cstddef>
#include <string>
#include <vector>

namespace tuner {

/// What an 8-bit product runs on: its sizes, its kernel's entry and its compiled knobs. Entry is the kernel's own entry
/// structure, which kernels_build_config.json names: it holds the kernel's tensors, made once at the largest sizes, and
/// its launched knobs.
template <typename Entry>
class Product8bitKernelInput {
 private:
  std::size_t m_ = 0;  // The output's rows in this run; the tensors were made at the largest m of any run.
  std::size_t n_ = 0;  // The output's columns in this run; the tensors were made at the largest n.
  std::size_t k_ = 0;  // The length of each sum in this run; the tensors were made at the largest k.
  Entry entry_;  // The kernel's tensors at the largest sizes, made once, and its launched knobs.
  std::vector<std::string> compiled_knob_names_;  // The compiled knobs' names, in kernels_build_config.json's order.
  std::vector<int> compiled_values_;  // This run's value of each compiled knob, in the same order: it picks the copy.

 public:
  std::size_t get_m() const { return m_; }
  void set_m(std::size_t m) { m_ = m; }
  std::size_t get_n() const { return n_; }
  void set_n(std::size_t n) { n_ = n; }
  std::size_t get_k() const { return k_; }
  void set_k(std::size_t k) { k_ = k; }
  const Entry& get_entry() const { return entry_; }
  void set_entry(const Entry& entry) { entry_ = entry; }
  const std::vector<std::string>& get_compiled_knob_names() const { return compiled_knob_names_; }
  void set_compiled_knob_names(const std::vector<std::string>& compiled_knob_names) { compiled_knob_names_ = compiled_knob_names; }
  const std::vector<int>& get_compiled_values() const { return compiled_values_; }
  void set_compiled_values(const std::vector<int>& compiled_values) { compiled_values_ = compiled_values; }
  int get_compiled_value(std::size_t knob_index) const { return compiled_values_[knob_index]; }
  void set_compiled_value(std::size_t knob_index, int compiled_value) { compiled_values_[knob_index] = compiled_value; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_RUN_PRODUCT_8BIT_KERNEL_INPUT_CUH
