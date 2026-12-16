// KernelObjectFile.h: one built copy of a kernel, the object file nvcc made for one combination of its compiled knobs.
#ifndef TUNER_STRUCTURES_BUILD_KERNEL_OBJECT_FILE_H
#define TUNER_STRUCTURES_BUILD_KERNEL_OBJECT_FILE_H

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../../config.h"
#include "../run/KernelRunResult.h"
#include "KernelCopyBuildResult.h"

namespace tuner {

/// One built copy of a kernel: the compiled knobs' values it is built for, the nvcc command that builds it, where
/// its object file is, how long its build took and how it ended.
class KernelObjectFile {
 private:
  std::vector<int> compiled_values_;  // One value for each compiled knob, in kernels_build_config.json's order.
  std::string command_;  // The nvcc command that builds it.
  std::string path_;  // The object file nvcc wrote.
  double build_seconds_ = 0.0;  // How long nvcc took to build it, whether the build succeeded or not.
  // How its build ended: compile_failed when nvcc could not build it. A failed build is kept, because the model learns
  // from it which settings cannot be built.
  KernelRunResult kernel_run_result_;

 public:
  const std::vector<int>& get_compiled_values() const { return compiled_values_; }
  void set_compiled_values(const std::vector<int>& compiled_values) { compiled_values_ = compiled_values; }
  const std::string& get_command() const { return command_; }
  void set_command(const std::string& command) { command_ = command; }
  const std::string& get_path() const { return path_; }
  void set_path(const std::string& path) { path_ = path; }
  double get_build_seconds() const { return build_seconds_; }
  void set_build_seconds(double build_seconds) { build_seconds_ = build_seconds; }
  const KernelRunResult& get_kernel_run_result() const { return kernel_run_result_; }
  void set_kernel_run_result(const KernelRunResult& kernel_run_result) { kernel_run_result_ = kernel_run_result; }

  /// Returns the nvcc commands of the copies, in their order.
  ///
  ///   kernel_object_files   the copies of a kernel
  static std::vector<std::string> get_all_commands(const std::vector<KernelObjectFile>& kernel_object_files) {
    std::vector<std::string> commands;
    for (const KernelObjectFile& kernel_object_file : kernel_object_files) {
      const std::string& command = kernel_object_file.get_command();
      commands.push_back(command);
    }
    return commands;
  }

  /// Runs every copy's nvcc command, as many at once as there are workers, and returns how each build ended, in the
  /// commands' order. As each command ends, on_copy_built is given how it ended, one call at a time.
  ///
  ///   commands        the nvcc commands, one for each copy
  ///   on_copy_built   called as each command ends, with how it ended and how far the whole build has come
  ///   workers         how many commands run at once; cpu_count() when not given
  static std::vector<KernelCopyBuildResult> run_commands_in_parallel(const std::vector<std::string>& commands, const std::function<void(const KernelCopyBuildResult&)>& on_copy_built, std::size_t workers = cpu_count()) {
    const std::size_t command_count = commands.size();
    std::vector<KernelCopyBuildResult> kernel_copy_build_results(command_count);
    // The next command no worker has taken yet: each worker takes one, runs it, then takes the next.
    std::atomic<std::size_t> next_index(0);
    // The count of finished commands, and on_copy_built, are shared by the workers: one worker at a time holds them,
    // so the count goes up in order and what on_copy_built prints is never mixed with another worker's lines.
    std::mutex finished_mutex;
    std::size_t finished_count = 0;
    const std::chrono::steady_clock::time_point build_start_time = std::chrono::steady_clock::now();
    const auto work = [&]() {
      for (std::size_t index = next_index++; index < command_count; index = next_index++) {
        const std::string& command = commands[index];
        const char* command_text = command.c_str();
        const std::chrono::steady_clock::time_point command_start_time = std::chrono::steady_clock::now();
        const int exit_code = std::system(command_text);
        const std::chrono::steady_clock::time_point command_end_time = std::chrono::steady_clock::now();
        const std::chrono::duration<double> build_duration = command_end_time - command_start_time;
        const std::chrono::duration<double> elapsed_duration = command_end_time - build_start_time;
        const double build_seconds = build_duration.count();
        const double elapsed_seconds = elapsed_duration.count();

        const std::lock_guard<std::mutex> finished_lock(finished_mutex);
        ++finished_count;
        KernelCopyBuildResult kernel_copy_build_result;
        kernel_copy_build_result.set_copy_index(index);
        kernel_copy_build_result.set_exit_code(exit_code);
        kernel_copy_build_result.set_build_seconds(build_seconds);
        kernel_copy_build_result.set_finished_count(finished_count);
        kernel_copy_build_result.set_copy_count(command_count);
        kernel_copy_build_result.set_elapsed_seconds(elapsed_seconds);
        kernel_copy_build_results[index] = kernel_copy_build_result;
        on_copy_built(kernel_copy_build_result);
      }
    };

    // More workers than commands would only start threads with nothing to do.
    const std::size_t thread_count = std::min(workers, command_count);
    std::vector<std::thread> threads;
    for (std::size_t thread_index = 0; thread_index < thread_count; ++thread_index) threads.emplace_back(work);
    for (std::thread& thread : threads) thread.join();
    return kernel_copy_build_results;
  }

  /// Returns how many commands the machine can run at once: its CPU cores, counting each hardware thread.
  static std::size_t cpu_count() {
    // The standard library gives 0 when it cannot tell; one at a time still works.
    const std::size_t count = std::thread::hardware_concurrency();
    return count == 0 ? 1 : count;
  }

  /// Returns the file name, without its extension, that a copy's object file and log share: its compiled knobs' values
  /// joined by "_".
  ///
  ///   compiled_values   one value for each compiled knob
  static std::string make_file_stem_from_compiled_values(const std::vector<int>& compiled_values) {
    std::string file_stem;
    for (std::size_t index = 0; index < compiled_values.size(); ++index) {
      const std::string separator = index == 0 ? "" : "_";
      const int compiled_value = compiled_values[index];
      const std::string value_text = std::to_string(compiled_value);
      file_stem += separator + value_text;
    }
    return file_stem;
  }

  /// Returns the path of a copy's log, everything nvcc and ptxas printed while building it, in the kernel's folder.
  ///
  ///   kernel_name       the kernel's name in kernels_build_config.json
  ///   compiled_values   one value for each compiled knob, which name the copy
  ///   build_folder      where the build puts each kernel's folder; default_build_folder when not given
  static std::string make_log_path(const std::string& kernel_name, const std::vector<int>& compiled_values, const std::string& build_folder = default_build_folder) {
    const std::string file_stem = make_file_stem_from_compiled_values(compiled_values);
    return build_folder + "/" + kernel_name + "/" + file_stem + log_extension;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_BUILD_KERNEL_OBJECT_FILE_H
