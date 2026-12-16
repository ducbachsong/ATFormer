// time_kernel_settings.cu: the timing program, which the training program runs as its timing worker, linked with
// every built copy of one kernel. The build puts the kernel's file and its run file in front of this file (the kernel's
// flags), which give KernelInput and the functions that time one setting, so it times whichever kernel config.h's
// built_kernel_name names.
//
// It makes the kernel's inputs once, at the largest shape any setting takes, and says it is ready. Then it reads one
// request a line from its standard input, a setting and how many runs to give it, times the setting, reads the GPU's
// state through NVML, and writes how its run ended as one line to its standard output, until its input ends. A run
// that breaks the CUDA context leaves nothing more to time in this process, so the worker answers crashed and exits,
// and the training program starts a new one.
//
// The profile worker runs this same program under Nsight Compute, which profiles only the kernels run between
// cudaProfilerStart and cudaProfilerStop: a setting's runs, after an empty marker kernel that tells the setting's
// kernels apart from the setting's before. A copy's first, untimed run stays outside, so it is not profiled.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <unistd.h>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <nvml.h>

#include "../tuner/config.h"
#include "../tuner/cuda_error.h"
#include "../tuner/gpu_state.h"
#include "../tuner/timing.cuh"
#include "../tuner/timing_worker.h"
#include "../tuner/structures/Enums.h"
#include "../tuner/structures/Error.h"
#include "../tuner/structures/build/CompiledKnob.h"
#include "../tuner/structures/build/KernelBuildConfig.h"
#include "../tuner/structures/build/Knob.h"
#include "../tuner/structures/run/KernelRunResult.h"
#include "../tuner/structures/run/KernelSetting.h"
#include "../tuner/structures/run/TimingRequest.h"

namespace tuner {

// The calls that can fail, named in their errors.
constexpr const char* dup_call_name = "dup";
constexpr const char* profiler_start_name = "cudaProfilerStart";
constexpr const char* marker_launch_name = "mark_setting_kernel";

int move_standard_output_to_replies();
std::vector<int> make_largest_shape(const KernelBuildConfig& kernel_build_config);
KernelRunResult time_requested_setting(KernelInput& kernel_input, const std::vector<std::string>& knob_names, const TimingRequest& timing_request, std::set<std::vector<int>>& loaded_compiled_values);
KernelRunResult run_profiled_part(KernelInput& kernel_input, const TimingRequest& timing_request);
__global__ void mark_setting_kernel();
bool is_cuda_context_broken();

}  // namespace tuner

int main() {
  using namespace tuner;
  try {
    const int reply_descriptor = move_standard_output_to_replies();
    const std::string settings_path = KernelSetting::make_settings_path(built_kernel_name);
    const std::vector<std::string> knob_names = KernelSetting::get_all_knob_names(settings_path);

    // The kernel's inputs, made once at the largest shape any setting takes; each run reads only the part its shape
    // needs.
    const KernelBuildConfig kernel_build_config = KernelBuildConfig::read_kernel_build_config(built_kernel_name);
    const std::vector<int> largest_shape = make_largest_shape(kernel_build_config);
    const std::size_t largest_m = static_cast<std::size_t>(largest_shape[0]);
    const std::size_t largest_n = static_cast<std::size_t>(largest_shape[1]);
    const std::size_t largest_k = static_cast<std::size_t>(largest_shape[2]);
    const std::vector<std::string> compiled_knob_names = CompiledKnob::get_compiled_knob_names(kernel_build_config);
    KernelInput kernel_input = init_kernel_input(largest_m, largest_n, largest_k, compiled_knob_names);
    const nvmlDevice_t nvml_device = open_nvml_device();
    write_line(reply_descriptor, worker_ready_text);

    // The copies this process has run, by their compiled knobs' values.
    std::set<std::vector<int>> loaded_compiled_values;
    std::string request_line;
    while (std::getline(std::cin, request_line)) {
      const TimingRequest timing_request = read_timing_request(request_line);
      KernelRunResult kernel_run_result = time_requested_setting(kernel_input, knob_names, timing_request, loaded_compiled_values);
      // A run that crashed the GPU breaks the CUDA context: every later CUDA call fails, so nothing more can be timed
      // here.
      const bool is_context_broken = is_cuda_context_broken();
      if (is_context_broken) kernel_run_result.set_status(RunStatus::crashed);
      // The GPU's state right after the runs, while it still is what the runs met.
      const bool ran = kernel_run_result.has_run();
      if (ran) add_gpu_state(kernel_run_result, nvml_device);
      const std::string reply_line = make_timing_reply_line(kernel_run_result);
      write_line(reply_descriptor, reply_line);
      // At once, without freeing the GPU memory: with the context broken, each free would only fail.
      if (is_context_broken) std::_Exit(EXIT_FAILURE);
    }
    nvmlShutdown();
  } catch (const std::exception& error) {
    const char* message = error.what();
    const Error tuner_error(message);
    tuner_error.print();
    // Not EXIT_FAILURE, with which a crash can end the program: this one tells the training program to stop.
    return worker_error_exit_code;
  }
  return EXIT_SUCCESS;
}

namespace tuner {

/// Returns a descriptor of its own for the answers, the pipe the training program reads, and points standard output at
/// standard error, so nothing else this program or the kernel prints can land among the answers.
int move_standard_output_to_replies() {
  const int reply_descriptor = dup(STDOUT_FILENO);
  if (reply_descriptor < 0) throw Error(error_message::command_failed, dup_call_name);
  dup2(STDERR_FILENO, STDOUT_FILENO);
  return reply_descriptor;
}

/// Returns the largest shape any setting takes, its m, n and k in that order: each size knob's largest value in
/// data_set_config.json. The validation shape's sizes lie between each list's smallest and largest, so it fits too.
///
///   kernel_build_config   the kernel, for its size knobs' lists of values
std::vector<int> make_largest_shape(const KernelBuildConfig& kernel_build_config) {
  int m = 0;
  int n = 0;
  int k = 0;
  const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
  for (const Knob& knob : knobs) {
    const std::string& knob_name = knob.get_name();
    const bool is_size = KernelSetting::is_shape_knob(knob_name);
    if (!is_size) continue;
    const std::vector<int>& listed_sizes = knob.get_values();
    const auto largest_place = std::max_element(listed_sizes.begin(), listed_sizes.end());
    const int largest_size = *largest_place;
    if (knob_name == m_knob_name) m = largest_size;
    if (knob_name == n_knob_name) n = largest_size;
    if (knob_name == k_knob_name) k = largest_size;
  }
  const std::vector<int> largest_shape = {m, n, k};
  return largest_shape;
}

/// Times one requested setting and returns how its run ended, with its milliseconds and TFLOP/s when it ran.
///
///   kernel_input             what the kernel runs on; it takes the setting's sizes and knobs
///   knob_names               the knobs' names, as the settings file's first line gives them
///   timing_request           the setting and how many runs to give it
///   loaded_compiled_values   the copies this process has run, by their compiled knobs' values; the setting's is added
KernelRunResult time_requested_setting(KernelInput& kernel_input, const std::vector<std::string>& knob_names, const TimingRequest& timing_request, std::set<std::vector<int>>& loaded_compiled_values) {
  const KernelSetting& kernel_setting = timing_request.get_kernel_setting();
  const std::vector<int>& knob_values = kernel_setting.get_knob_values();
  set_kernel_setting(kernel_input, knob_names, knob_values);

  // A copy's first launch in a process loads its code onto the GPU, which its time would count, so the first setting
  // on each copy runs it once untimed first.
  const std::vector<int>& compiled_values = kernel_input.get_compiled_values();
  const bool is_loaded = loaded_compiled_values.count(compiled_values) > 0;
  if (!is_loaded) {
    const KernelRunResult load_result = run_kernel_once(kernel_input);
    const bool load_ran = load_result.has_run();
    if (!load_ran) return load_result;
    loaded_compiled_values.insert(compiled_values);
  }

  KernelRunResult kernel_run_result = run_profiled_part(kernel_input, timing_request);
  const std::size_t m = kernel_input.get_m();
  const std::size_t n = kernel_input.get_n();
  const std::size_t k = kernel_input.get_k();
  kernel_run_result.set_speed(m, n, k);
  return kernel_run_result;
}

/// Runs the setting as many times as the request asks, between cudaProfilerStart and cudaProfilerStop, after the marker
/// kernel, and returns how its runs ended. Without a profiler the two calls do nothing.
///
///   kernel_input     what the kernel runs on, set to the setting
///   timing_request   how many runs to give the setting
KernelRunResult run_profiled_part(KernelInput& kernel_input, const TimingRequest& timing_request) {
  const cudaError_t start_result = cudaProfilerStart();
  check_cuda(start_result, profiler_start_name);
  mark_setting_kernel<<<1, 1>>>();
  const cudaError_t marker_result = cudaGetLastError();
  check_cuda(marker_result, marker_launch_name);
  const int warmup_run_count = timing_request.get_warmup_run_count();
  const int timed_run_count = timing_request.get_timed_run_count();
  const KernelRunResult kernel_run_result = run_kernel_several_times(kernel_input, warmup_run_count, timed_run_count);
  // A run that crashed the GPU makes this call fail as well. Its result is not checked: an error here would end the
  // worker as an error of its own and stop the training, while main finds the crash next and answers crashed.
  cudaProfilerStop();
  return kernel_run_result;
}

/// Does nothing. Nsight Compute lists the kernels it profiles in the order they ran, and this one, run before each
/// setting's runs, marks where the setting's kernels start: setting_marker_kernel_name in config.h is its name.
__global__ void mark_setting_kernel() {}

/// Returns whether the process's CUDA context is broken. A launch error of the usual kind is cleared when it is read,
/// but one from a kernel that crashed, such as an illegal instruction, stays: waiting for the GPU then still fails.
bool is_cuda_context_broken() {
  const cudaError_t context_status = cudaDeviceSynchronize();
  return context_status != cudaSuccess;
}

}  // namespace tuner
