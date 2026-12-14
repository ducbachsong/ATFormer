// attention_output_8bit_baseline_run.cuh: how to time attention_output_8bit_baseline through its entry: make the
// entry once at the largest sizes, then for each setting view it at the setting's sizes and time the entry function.
// Each kernel has a run file of its own, named for it, because each kernel's inputs differ; the builder finds it by the
// kernel's name and puts the kernel's file in front of it, with its entry function (KERNEL_FUNCTION) and its entry
// structure (KERNEL_ENTRY) as macros, as kernels_build_config.json names them.
//
// The file has two parts. The first says what is particular to this kernel: what its input holds, how its entry is
// made, which knobs are its sizes and how its entry is viewed at a setting's sizes. The second is the same in every run
// file: it loads a setting's knobs, finds the copy built for the compiled knobs and times it. A new kernel's run file
// starts as a copy of this one, with only the first part changed.
//
// The compiled knobs are a list, in kernels_build_config.json's order, and the entry sets its own launched knobs. The
// kernel's kernel_copy.cu, which the build writes, is built with this file once for each combination of the compiled
// knobs, which the build gives as KNOB_ macros.
#ifndef TUNER_KERNEL_RUNS_ATTENTION_OUTPUT_8BIT_BASELINE_RUN_CUH
#define TUNER_KERNEL_RUNS_ATTENTION_OUTPUT_8BIT_BASELINE_RUN_CUH

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "../../common/tensor.cuh"
#include "../config.h"
#include "../timing.cuh"
#include "../structures/Error.h"
#include "../structures/run/KernelRunResult.h"
#include "../structures/run/Product8bitKernelInput.cuh"

namespace tuner {

// ── particular to this kernel ────────────────────────────────────────────────────────────────────────────────────────

/// The kernel's entry structure, as kernels_build_config.json names it.
using KernelEntry = KERNEL_ENTRY;

/// What the kernel runs on: its sizes, its entry and its compiled knobs.
using KernelInput = Product8bitKernelInput<KernelEntry>;

inline KernelInput init_kernel_input(std::size_t m, std::size_t n, std::size_t k, const std::vector<std::string>& compiled_knob_names);
inline bool set_kernel_size(KernelInput& kernel_input, const std::string& knob_name, int knob_value);
inline KernelEntry make_kernel_entry_view(const KernelInput& kernel_input);

// ── the same in every run file ───────────────────────────────────────────────────────────────────────────────────────

/// One compiled copy of the kernel: its entry function, built for one set of compiled knobs.
using KernelCopy = void (*)(const KernelEntry& entry);

inline void set_kernel_setting(KernelInput& kernel_input, const std::vector<std::string>& knob_names, const std::vector<int>& knob_values);
inline void set_kernel_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value);
inline bool set_compiled_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value);
inline bool set_launched_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value);
inline KernelRunResult run_kernel_once(const KernelInput& kernel_input);
inline std::map<std::vector<int>, KernelCopy>& kernel_copies();
template <int... COMPILED_VALUES>
bool add_kernel_copy();

// ── particular to this kernel ────────────────────────────────────────────────────────────────────────────────────────

/// The init phase: makes the kernel's entry on the GPU once, at the largest sizes any run takes; the entry makes the
/// kernel's tensors and does what must come before the timed call. The knobs are left for each run to set.
///
///   m                     the output's rows; the largest of any run
///   n                     the output's columns; the largest of any run
///   k                     the length of each sum; the largest of any run
///   compiled_knob_names   the kernel's compiled knobs' names, in kernels_build_config.json's order
inline KernelInput init_kernel_input(std::size_t m, std::size_t n, std::size_t k, const std::vector<std::string>& compiled_knob_names) {
  // The same seed every time, so the entry's random values are the same for every program that times this kernel.
  Tensor::manual_seed(input_seed);
  const KernelEntry kernel_entry(m, n, k);

  KernelInput kernel_input;
  kernel_input.set_m(m);
  kernel_input.set_n(n);
  kernel_input.set_k(k);
  kernel_input.set_entry(kernel_entry);
  const std::vector<int> compiled_values(compiled_knob_names.size(), 0);
  kernel_input.set_compiled_knob_names(compiled_knob_names);
  kernel_input.set_compiled_values(compiled_values);
  return kernel_input;
}

/// Sets one of the kernel's sizes by its name, and says whether the knob is one of them.
///
///   kernel_input   what the kernel runs on; the size changes
///   knob_name      the knob's name
///   knob_value     its value
inline bool set_kernel_size(KernelInput& kernel_input, const std::string& knob_name, int knob_value) {
  if (knob_name == m_knob_name) {
    kernel_input.set_m(knob_value);
    return true;
  }
  if (knob_name == n_knob_name) {
    kernel_input.set_n(knob_value);
    return true;
  }
  if (knob_name == k_knob_name) {
    kernel_input.set_k(knob_value);
    return true;
  }
  return false;
}

/// Returns the entry viewed at this run's sizes: the first values of the tensors made at the largest sizes, with
/// nothing made or copied.
///
///   kernel_input   what the kernel runs on, for its sizes and its entry
inline KernelEntry make_kernel_entry_view(const KernelInput& kernel_input) {
  const std::size_t m = kernel_input.get_m();
  const std::size_t n = kernel_input.get_n();
  const std::size_t k = kernel_input.get_k();
  const KernelEntry& largest_entry = kernel_input.get_entry();
  return largest_entry.make_view(m, n, k);
}

// ── the same in every run file ───────────────────────────────────────────────────────────────────────────────────────

/// Puts one setting into the kernel's input: its sizes and every knob. The entry stays as init_kernel_input made it,
/// at the largest sizes: each run reads only the part its sizes need, so a new shape makes nothing.
///
///   kernel_input   what the kernel runs on; it changes
///   knob_names     the knobs' names, as the settings file's first line gives them
///   knob_values    the setting's values, in the same order
inline void set_kernel_setting(KernelInput& kernel_input, const std::vector<std::string>& knob_names, const std::vector<int>& knob_values) {
  for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
    const std::string& knob_name = knob_names[knob_index];
    const int knob_value = knob_values[knob_index];
    set_kernel_knob(kernel_input, knob_name, knob_value);
  }
}

/// Sets one of the kernel's knobs by its name: a size, a compiled knob or a launched knob.
///
///   kernel_input   what the kernel runs on; the knob changes
///   knob_name      the knob's name
///   knob_value     its value
inline void set_kernel_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value) {
  const bool is_size = set_kernel_size(kernel_input, knob_name, knob_value);
  if (is_size) return;
  const bool is_compiled_knob = set_compiled_knob(kernel_input, knob_name, knob_value);
  if (is_compiled_knob) return;
  const bool is_launched_knob = set_launched_knob(kernel_input, knob_name, knob_value);
  if (!is_launched_knob) throw Error(error_message::unknown_value, knob_name);
}

/// Sets a compiled knob by its name, and says whether the knob is one of the kernel's compiled knobs.
///
///   kernel_input   what the kernel runs on; the knob changes
///   knob_name      the knob's name
///   knob_value     its value
inline bool set_compiled_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value) {
  const std::vector<std::string>& compiled_knob_names = kernel_input.get_compiled_knob_names();
  for (std::size_t knob_index = 0; knob_index < compiled_knob_names.size(); ++knob_index) {
    const std::string& compiled_knob_name = compiled_knob_names[knob_index];
    if (compiled_knob_name != knob_name) continue;
    kernel_input.set_compiled_value(knob_index, knob_value);
    return true;
  }
  return false;
}

/// Sets a launched knob by its name, and says whether the knob is one of the kernel's launched knobs: the entry knows
/// its own.
///
///   kernel_input   what the kernel runs on; the knob changes in its entry
///   knob_name      the knob's name
///   knob_value     its value
inline bool set_launched_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value) {
  KernelEntry kernel_entry = kernel_input.get_entry();
  const bool is_launched_knob = kernel_entry.set_launched_knob(knob_name, knob_value);
  kernel_input.set_entry(kernel_entry);
  return is_launched_knob;
}

/// The run phase: launches the kernel once, with the copy built for kernel_input's compiled knobs and its launched
/// knobs, and returns how the run ended and the milliseconds the kernel took on the GPU.
///
///   kernel_input   what the kernel runs on; the kernel writes its output
inline KernelRunResult run_kernel_once(const KernelInput& kernel_input) {
  // The view is made before the timing starts, so the timing counts only the entry function.
  const KernelEntry entry = make_kernel_entry_view(kernel_input);

  // The compiled knobs' values, in kernels_build_config.json's order, find the copy built for them.
  const std::vector<int>& compiled_values = kernel_input.get_compiled_values();
  const std::map<std::vector<int>, KernelCopy>& kernel_copy_table = kernel_copies();
  const KernelCopy kernel_copy = kernel_copy_table.at(compiled_values);

  const auto launch = [&]() { kernel_copy(entry); };
  return time_kernel_launch(launch);
}

/// Returns the table of the kernel's compiled copies, each found by its compiled knobs' values in
/// kernels_build_config.json's order.
inline std::map<std::vector<int>, KernelCopy>& kernel_copies() {
  // One table for the whole program: an inline function's static is shared by every file that includes this one, so
  // each copy, built in its own object file, adds itself to the same table.
  static std::map<std::vector<int>, KernelCopy> copies;
  return copies;
}

/// Adds the copy of the kernel built for these compiled knobs' values, in kernels_build_config.json's order, to the
/// table of copies. Returns true, so the kernel's kernel_copy.cu, which build_kernel.cpp writes, can call it when the
/// program starts by keeping its result.
template <int... COMPILED_VALUES>
bool add_kernel_copy() {
  // A template, so it is compiled only in kernel_copy.cu, where the KNOB_ macros give its values; it takes any number
  // of them, so it fits every kernel's compiled knobs.
  std::map<std::vector<int>, KernelCopy>& kernel_copy_table = kernel_copies();
  const std::vector<int> compiled_values = {COMPILED_VALUES...};
  const KernelCopy kernel_copy = &KERNEL_FUNCTION<COMPILED_VALUES...>;
  kernel_copy_table[compiled_values] = kernel_copy;
  return true;
}

}  // namespace tuner

#endif  // TUNER_KERNEL_RUNS_ATTENTION_OUTPUT_8BIT_BASELINE_RUN_CUH
