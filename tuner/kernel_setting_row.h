// kernel_setting_row.h: gathers everything known about one setting into its row, by dictionary.json's names. Once the
// setting is timed: how its run ended and the GPU's state after it, what ptxas reported for its copy, the numbers
// worked out from its shape and the GPU, and the GPU's own numbers. Once it is profiled: what Nsight Compute measured
// for its longest kernel, and what follows from that, such as how many of its blocks an SM runs at once.
#ifndef TUNER_KERNEL_SETTING_ROW_H
#define TUNER_KERNEL_SETTING_ROW_H

#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "compile_log.h"
#include "config.h"
#include "timing_worker.h"
#include "structures/Enums.h"
#include "structures/Error.h"
#include "structures/build/CompiledFunction.h"
#include "structures/build/KernelBuildConfig.h"
#include "structures/build/KernelObjectFile.h"
#include "structures/run/KernelRunResult.h"
#include "structures/run/KernelSetting.h"
#include "structures/run/KernelSettingRow.h"
#include "structures/run/ProfileConfig.h"

namespace tuner {

// A matrix product of m x n x k does one multiply and one add for each of its m x n x k steps.
constexpr double operations_per_multiply_add = 2.0;
constexpr double whole_percent = 100.0;

KernelSettingRow make_kernel_setting_row(const KernelSetting& kernel_setting, const KernelRunResult& kernel_run_result, const KernelBuildConfig& kernel_build_config, const std::vector<std::string>& knob_names, const std::vector<std::size_t>& compiled_knob_places, const std::map<std::string, double>& machine_numbers, const std::string& build_folder = default_build_folder);
void add_run_fields(KernelSettingRow& kernel_setting_row, const KernelRunResult& kernel_run_result);
void add_gpu_state_fields(KernelSettingRow& kernel_setting_row, const KernelRunResult& kernel_run_result);
void add_compile_numbers(KernelSettingRow& kernel_setting_row, const std::string& log_path, const std::string& main_kernel_name);
void add_derived_numbers(KernelSettingRow& kernel_setting_row, const KernelBuildConfig& kernel_build_config, const std::vector<int>& shape, const std::map<std::string, double>& machine_numbers);
void add_machine_numbers(KernelSettingRow& kernel_setting_row, const std::map<std::string, double>& machine_numbers);
void add_profile_fields(KernelSettingRow& kernel_setting_row, const std::map<std::string, double>& metric_values, const ProfileConfig& profile_config);
void add_profile_numbers(KernelSettingRow& kernel_setting_row, const std::map<std::string, double>& metric_values, const ProfileConfig& profile_config);
void add_occupancy_fields(KernelSettingRow& kernel_setting_row, const std::map<std::string, double>& metric_values, const ProfileConfig& profile_config);
void add_last_wave_number(KernelSettingRow& kernel_setting_row);
void add_shared_bytes_number(KernelSettingRow& kernel_setting_row);

/// Returns a timed setting's row: the setting, how its run ended, the GPU's state after it, its copy's compile numbers,
/// the numbers worked out from its shape, and the GPU's numbers. Its profile is added later, by add_profile_fields.
///
///   kernel_setting         the setting
///   kernel_run_result      how its run ended, as the timing worker answered
///   kernel_build_config    the kernel, for its main function's name and the bytes of its values
///   knob_names             the knobs' names, in the order the setting gives their values
///   compiled_knob_places   where each compiled knob's value sits in the setting
///   machine_numbers        the GPU's numbers, as read_machine_numbers gives them
///   build_folder           where the build put each kernel's folder; default_build_folder when not given
inline KernelSettingRow make_kernel_setting_row(const KernelSetting& kernel_setting, const KernelRunResult& kernel_run_result, const KernelBuildConfig& kernel_build_config, const std::vector<std::string>& knob_names, const std::vector<std::size_t>& compiled_knob_places, const std::map<std::string, double>& machine_numbers, const std::string& build_folder) {
  KernelSettingRow kernel_setting_row;
  kernel_setting_row.set_kernel_setting(kernel_setting);
  add_run_fields(kernel_setting_row, kernel_run_result);
  add_gpu_state_fields(kernel_setting_row, kernel_run_result);
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::vector<int> compiled_values = kernel_setting.make_compiled_values(compiled_knob_places);
  const std::string log_path = KernelObjectFile::make_log_path(kernel_name, compiled_values, build_folder);
  const std::string& main_kernel_name = kernel_build_config.get_main_kernel();
  // A copy that did not build has no report from ptxas.
  const RunStatus status = kernel_run_result.get_status();
  const bool is_built = status != RunStatus::compile_failed;
  if (is_built) add_compile_numbers(kernel_setting_row, log_path, main_kernel_name);
  const std::vector<int> shape = kernel_setting.make_shape(knob_names);
  add_derived_numbers(kernel_setting_row, kernel_build_config, shape, machine_numbers);
  add_machine_numbers(kernel_setting_row, machine_numbers);
  return kernel_setting_row;
}

/// Adds how the run ended: its status and, when it ran, its milliseconds and TFLOP/s. A setting that failed did no
/// work, so its TFLOP/s is 0 and it has no milliseconds: the model learns to rank it below every setting that ran.
///
///   kernel_setting_row   the setting's row; written
///   kernel_run_result    how its run ended
inline void add_run_fields(KernelSettingRow& kernel_setting_row, const KernelRunResult& kernel_run_result) {
  const RunStatus status = kernel_run_result.get_status();
  const std::string status_text = make_status_text(status);
  kernel_setting_row.set_category_value(status_key, status_text);
  const bool ran = kernel_run_result.has_run();
  if (!ran) {
    kernel_setting_row.set_number_value(tflops_key, 0.0);
    return;
  }
  const double milliseconds = kernel_run_result.get_milliseconds();
  const double tflops = kernel_run_result.get_tflops();
  kernel_setting_row.set_number_value(milliseconds_key, milliseconds);
  kernel_setting_row.set_number_value(tflops_key, tflops);
}

/// Adds the GPU's state after the run, when the timing worker read it.
///
///   kernel_setting_row   the setting's row; written
///   kernel_run_result    how its run ended, with the GPU's state when it was read
inline void add_gpu_state_fields(KernelSettingRow& kernel_setting_row, const KernelRunResult& kernel_run_result) {
  const bool has_gpu_state = kernel_run_result.has_gpu_state();
  if (!has_gpu_state) return;
  const double sm_clock_mhz = kernel_run_result.get_sm_clock_mhz();
  const double memory_clock_mhz = kernel_run_result.get_memory_clock_mhz();
  const double power_watts = kernel_run_result.get_power_watts();
  const double power_cap_watts = kernel_run_result.get_power_cap_watts();
  const double temperature_celsius = kernel_run_result.get_temperature_celsius();
  const std::string& throttle_reason = kernel_run_result.get_throttle_reason();
  kernel_setting_row.set_number_value(sm_clock_mhz_key, sm_clock_mhz);
  kernel_setting_row.set_number_value(memory_clock_mhz_key, memory_clock_mhz);
  kernel_setting_row.set_number_value(power_watts_key, power_watts);
  kernel_setting_row.set_number_value(power_cap_watts_key, power_cap_watts);
  kernel_setting_row.set_number_value(temperature_celsius_key, temperature_celsius);
  kernel_setting_row.set_category_value(throttle_reason_key, throttle_reason);
}

/// Adds what ptxas reported for the copy's main kernel function, the one kernels_build_config.json names. Throws
/// not_found when the copy's log does not report it: the log is missing, or the name is wrong.
///
///   kernel_setting_row   the setting's row; written
///   log_path             the log of a copy that built, as KernelObjectFile's make_log_path gives it
///   main_kernel_name     the main function's name, as kernels_build_config.json gives it
inline void add_compile_numbers(KernelSettingRow& kernel_setting_row, const std::string& log_path, const std::string& main_kernel_name) {
  const std::vector<CompiledFunction> compiled_functions = read_compiled_functions(log_path);
  const std::optional<CompiledFunction> main_compiled_function = find_main_compiled_function(compiled_functions, main_kernel_name);
  if (!main_compiled_function.has_value()) throw Error(error_message::not_found, main_kernel_name, log_path);
  const CompiledFunction& compiled_function = main_compiled_function.value();
  const double registers_per_thread = compiled_function.get_registers_per_thread();
  const double spill_store_bytes = compiled_function.get_spill_store_bytes();
  const double spill_load_bytes = compiled_function.get_spill_load_bytes();
  const double stack_frame_bytes = compiled_function.get_stack_frame_bytes();
  const double static_shared_bytes = compiled_function.get_static_shared_bytes();
  kernel_setting_row.set_number_value(registers_per_thread_key, registers_per_thread);
  kernel_setting_row.set_number_value(spill_store_bytes_key, spill_store_bytes);
  kernel_setting_row.set_number_value(spill_load_bytes_key, spill_load_bytes);
  kernel_setting_row.set_number_value(local_memory_bytes_per_thread_key, stack_frame_bytes);
  kernel_setting_row.set_number_value(static_shared_bytes_per_block_key, static_shared_bytes);
}

/// Adds the numbers worked out from the shape: the product's operations, the fewest bytes it must move (each input
/// read once and the output moved once), their ratio, and whether that ratio leaves the product bound by the tensor
/// cores or by the memory, as the roofline model says: by the tensor cores when it is at least the ratio of the GPU's
/// FP8 peak to its bandwidth.
///
///   kernel_setting_row    the setting's row; written
///   kernel_build_config   the kernel, for the bytes of its values
///   shape                 the setting's m, n and k, in that order
///   machine_numbers       the GPU's numbers, as read_machine_numbers gives them
inline void add_derived_numbers(KernelSettingRow& kernel_setting_row, const KernelBuildConfig& kernel_build_config, const std::vector<int>& shape, const std::map<std::string, double>& machine_numbers) {
  const double m = shape[0];
  const double n = shape[1];
  const double k = shape[2];
  const double input_value_bytes = kernel_build_config.get_input_value_bytes();
  const double output_value_bytes = kernel_build_config.get_output_value_bytes();
  const double flops = operations_per_multiply_add * m * n * k;
  const double minimum_bytes = (m * k + n * k) * input_value_bytes + m * n * output_value_bytes;
  const double arithmetic_intensity = flops / minimum_bytes;
  const double peak_fp8_tflops = machine_numbers.at(peak_fp8_tflops_key);
  const double peak_bandwidth_gigabytes_per_second = machine_numbers.at(peak_bandwidth_gigabytes_per_second_key);
  const double ridge_intensity = peak_fp8_tflops * operations_per_teraoperation / (peak_bandwidth_gigabytes_per_second * bytes_per_gigabyte);
  const bool is_compute_bound = arithmetic_intensity >= ridge_intensity;
  const char* roofline_bound_text = is_compute_bound ? compute_bound_text : memory_bound_text;
  kernel_setting_row.set_number_value(flops_key, flops);
  kernel_setting_row.set_number_value(minimum_bytes_key, minimum_bytes);
  kernel_setting_row.set_number_value(arithmetic_intensity_key, arithmetic_intensity);
  kernel_setting_row.set_category_value(roofline_bound_key, roofline_bound_text);
}

/// Adds the GPU's numbers, the same in every row of a run.
///
///   kernel_setting_row   the setting's row; written
///   machine_numbers      the GPU's numbers, as read_machine_numbers gives them
inline void add_machine_numbers(KernelSettingRow& kernel_setting_row, const std::map<std::string, double>& machine_numbers) {
  for (const auto& machine_number_entry : machine_numbers) {
    const std::string& number_name = machine_number_entry.first;
    const double number_value = machine_number_entry.second;
    kernel_setting_row.set_number_value(number_name, number_value);
  }
}

/// Adds what Nsight Compute measured for the setting's longest kernel, and what follows from it. A setting that was
/// not profiled has no metrics, and gets none of these fields.
///
///   kernel_setting_row   the setting's row, made by make_kernel_setting_row; written
///   metric_values        its longest kernel's metrics by name, as read_setting_metric_values gives them
///   profile_config       which metric each number is read from
inline void add_profile_fields(KernelSettingRow& kernel_setting_row, const std::map<std::string, double>& metric_values, const ProfileConfig& profile_config) {
  if (metric_values.empty()) return;
  add_profile_numbers(kernel_setting_row, metric_values, profile_config);
  add_occupancy_fields(kernel_setting_row, metric_values, profile_config);
  add_last_wave_number(kernel_setting_row);
  add_shared_bytes_number(kernel_setting_row);
}

/// Adds each number profile_config.json names, its metrics added up. A number with a metric Nsight Compute did not
/// give is left out.
///
///   kernel_setting_row   the setting's row; written
///   metric_values        its longest kernel's metrics by name
///   profile_config       which metrics each number is read from
inline void add_profile_numbers(KernelSettingRow& kernel_setting_row, const std::map<std::string, double>& metric_values, const ProfileConfig& profile_config) {
  const std::map<std::string, std::vector<std::string>>& number_metrics = profile_config.get_number_metrics();
  for (const auto& number_entry : number_metrics) {
    const std::string& number_name = number_entry.first;
    const std::vector<std::string>& metric_names = number_entry.second;
    double number_value = 0.0;
    bool has_every_metric = true;
    for (const std::string& metric_name : metric_names) {
      const bool has_metric = metric_values.count(metric_name) > 0;
      if (!has_metric) {
        has_every_metric = false;
        break;
      }
      number_value += metric_values.at(metric_name);
    }
    if (has_every_metric) kernel_setting_row.set_number_value(number_name, number_value);
  }
}

/// Adds how many of the kernel's blocks an SM runs at once, the fewest any of its resources allows, which resource that
/// is, and how many blocks the whole GPU runs at once. Of two resources that allow as few, the first by name is kept.
///
///   kernel_setting_row   the setting's row, with the GPU's SM count; written
///   metric_values        its longest kernel's metrics by name
///   profile_config       which metric each resource's limit is read from
inline void add_occupancy_fields(KernelSettingRow& kernel_setting_row, const std::map<std::string, double>& metric_values, const ProfileConfig& profile_config) {
  const std::map<std::string, std::string>& occupancy_limit_metrics = profile_config.get_occupancy_limit_metrics();
  std::string limiting_resource;
  double blocks_per_sm = 0.0;
  for (const auto& occupancy_limit_entry : occupancy_limit_metrics) {
    const std::string& resource_name = occupancy_limit_entry.first;
    const std::string& metric_name = occupancy_limit_entry.second;
    const bool has_metric = metric_values.count(metric_name) > 0;
    if (!has_metric) continue;
    const double resource_blocks = metric_values.at(metric_name);
    const bool is_first = limiting_resource.empty();
    const bool is_fewer = is_first || resource_blocks < blocks_per_sm;
    if (!is_fewer) continue;
    limiting_resource = resource_name;
    blocks_per_sm = resource_blocks;
  }
  if (limiting_resource.empty()) return;
  kernel_setting_row.set_number_value(blocks_per_sm_key, blocks_per_sm);
  kernel_setting_row.set_category_value(occupancy_limit_key, limiting_resource);
  const bool has_sm_count = kernel_setting_row.has_number_value(sm_count_key);
  if (!has_sm_count) return;
  const double sm_count = kernel_setting_row.get_number_value(sm_count_key);
  kernel_setting_row.set_number_value(blocks_at_once_key, blocks_per_sm * sm_count);
}

/// Adds how full the last wave of blocks is, in percent: a launch of 2.25 waves leaves its last wave a quarter full, and
/// the SMs idle for the rest of it. A whole number of waves fills the last one.
///
///   kernel_setting_row   the setting's row, with its waves; written
inline void add_last_wave_number(KernelSettingRow& kernel_setting_row) {
  const bool has_waves = kernel_setting_row.has_number_value(waves_key);
  if (!has_waves) return;
  const double waves = kernel_setting_row.get_number_value(waves_key);
  const double whole_waves = std::floor(waves);
  const double last_wave_share = waves - whole_waves;
  const bool is_last_wave_full = last_wave_share == 0.0;
  const double last_wave_full_percent = is_last_wave_full ? whole_percent : last_wave_share * whole_percent;
  kernel_setting_row.set_number_value(last_wave_full_percent_key, last_wave_full_percent);
}

/// Adds the shared memory each block takes in all: what the code declares, from ptxas, and what the launch asks for,
/// from Nsight Compute.
///
///   kernel_setting_row   the setting's row, with both parts when they are known; written
inline void add_shared_bytes_number(KernelSettingRow& kernel_setting_row) {
  const bool has_static_shared_bytes = kernel_setting_row.has_number_value(static_shared_bytes_per_block_key);
  const bool has_dynamic_shared_bytes = kernel_setting_row.has_number_value(dynamic_shared_bytes_per_block_key);
  if (!has_static_shared_bytes || !has_dynamic_shared_bytes) return;
  const double static_shared_bytes = kernel_setting_row.get_number_value(static_shared_bytes_per_block_key);
  const double dynamic_shared_bytes = kernel_setting_row.get_number_value(dynamic_shared_bytes_per_block_key);
  kernel_setting_row.set_number_value(shared_bytes_per_block_key, static_shared_bytes + dynamic_shared_bytes);
}

}  // namespace tuner

#endif  // TUNER_KERNEL_SETTING_ROW_H
