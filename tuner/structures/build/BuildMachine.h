// BuildMachine.h: the machine a kernel is built on, as the builder reads it before it starts: its CPU, its memory, the
// free space on its disk and its nvcc.
#ifndef TUNER_STRUCTURES_BUILD_BUILD_MACHINE_H
#define TUNER_STRUCTURES_BUILD_BUILD_MACHINE_H

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <system_error>

#include "../../config.h"
#include "KernelObjectFile.h"

namespace tuner {

/// The machine a kernel is built on: its CPU, its memory, the free space on its disk and its nvcc.
class BuildMachine {
 private:
  std::string cpu_model_;  // The CPU's name, as Linux gives it; empty when it cannot be read.
  std::size_t cpu_core_count_ = 0;  // The CPU's physical cores; 0 when they cannot be counted.
  std::size_t cpu_thread_count_ = 0;  // The CPU's hardware threads: how many copies build at once.
  double memory_gigabytes_ = 0.0;  // All the machine's memory; 0 when it cannot be read.
  double available_memory_gigabytes_ = 0.0;  // The memory free for new programs, the nvcc commands among them.
  double free_disk_gigabytes_ = 0.0;  // The free space on the disk the build writes to; 0 when it cannot be read.
  std::string nvcc_version_;  // nvcc's release, as nvcc prints it; empty when nvcc is not found.

 public:
  const std::string& get_cpu_model() const { return cpu_model_; }
  void set_cpu_model(const std::string& cpu_model) { cpu_model_ = cpu_model; }
  std::size_t get_cpu_core_count() const { return cpu_core_count_; }
  void set_cpu_core_count(std::size_t cpu_core_count) { cpu_core_count_ = cpu_core_count; }
  std::size_t get_cpu_thread_count() const { return cpu_thread_count_; }
  void set_cpu_thread_count(std::size_t cpu_thread_count) { cpu_thread_count_ = cpu_thread_count; }
  double get_memory_gigabytes() const { return memory_gigabytes_; }
  void set_memory_gigabytes(double memory_gigabytes) { memory_gigabytes_ = memory_gigabytes; }
  double get_available_memory_gigabytes() const { return available_memory_gigabytes_; }
  void set_available_memory_gigabytes(double available_memory_gigabytes) { available_memory_gigabytes_ = available_memory_gigabytes; }
  double get_free_disk_gigabytes() const { return free_disk_gigabytes_; }
  void set_free_disk_gigabytes(double free_disk_gigabytes) { free_disk_gigabytes_ = free_disk_gigabytes; }
  const std::string& get_nvcc_version() const { return nvcc_version_; }
  void set_nvcc_version(const std::string& nvcc_version) { nvcc_version_ = nvcc_version; }

  /// Returns the machine the program runs on, read from Linux's /proc files, the disk and nvcc. What cannot be read is
  /// left empty or 0.
  ///
  ///   build_folder   the folder the build writes to, for its disk's free space; default_build_folder when not given
  static BuildMachine read_build_machine(const std::string& build_folder = default_build_folder) {
    const std::string cpu_model = read_cpu_info_value(cpu_model_key);
    const std::size_t cpu_core_count = count_cpu_cores();
    const std::size_t cpu_thread_count = KernelObjectFile::cpu_count();
    const double memory_gigabytes = read_memory_gigabytes(memory_total_key);
    const double available_memory_gigabytes = read_memory_gigabytes(memory_available_key);
    const double free_disk_gigabytes = measure_free_disk_gigabytes(build_folder);
    const std::string nvcc_version = read_nvcc_version();

    BuildMachine build_machine;
    build_machine.set_cpu_model(cpu_model);
    build_machine.set_cpu_core_count(cpu_core_count);
    build_machine.set_cpu_thread_count(cpu_thread_count);
    build_machine.set_memory_gigabytes(memory_gigabytes);
    build_machine.set_available_memory_gigabytes(available_memory_gigabytes);
    build_machine.set_free_disk_gigabytes(free_disk_gigabytes);
    build_machine.set_nvcc_version(nvcc_version);
    return build_machine;
  }

  /// Returns the value of the first line of /proc/cpuinfo with this key; empty when there is none.
  ///
  ///   key   the text before the line's colon
  static std::string read_cpu_info_value(const std::string& key) {
    std::ifstream cpu_info_file(cpu_info_path);
    std::string line;
    while (std::getline(cpu_info_file, line)) {
      const std::string line_key = read_info_key(line);
      if (line_key == key) return read_info_value(line);
    }
    return "";
  }

  /// Returns how many physical cores /proc/cpuinfo lists; 0 when it lists none.
  static std::size_t count_cpu_cores() {
    // Each hardware thread has a block of lines, and a core's threads share its package and core ids: one core is one
    // pair of them, however many threads it runs.
    std::ifstream cpu_info_file(cpu_info_path);
    std::set<std::string> core_names;
    std::string package_id;
    std::string line;
    while (std::getline(cpu_info_file, line)) {
      const std::string line_key = read_info_key(line);
      if (line_key == cpu_package_key) package_id = read_info_value(line);
      if (line_key != cpu_core_key) continue;
      const std::string core_id = read_info_value(line);
      const std::string core_name = package_id + ':' + core_id;
      core_names.insert(core_name);
    }
    return core_names.size();
  }

  /// Returns one of /proc/meminfo's amounts, in gigabytes; 0 when the file has no line with this key.
  ///
  ///   key   the text before the line's colon
  static double read_memory_gigabytes(const std::string& key) {
    std::ifstream memory_info_file(memory_info_path);
    std::string line;
    while (std::getline(memory_info_file, line)) {
      const std::string line_key = read_info_key(line);
      if (line_key != key) continue;
      // The value is a number of kilobytes, then its unit: std::stod reads the number and stops at the unit.
      const std::string value = read_info_value(line);
      const double kilobytes = std::stod(value);
      return kilobytes * bytes_per_memory_info_kilobyte / bytes_per_gigabyte;
    }
    return 0.0;
  }

  /// Returns the free space, in gigabytes, on the disk the build folder is on; 0 when it cannot be read.
  ///
  ///   build_folder   the folder the build writes to
  static double measure_free_disk_gigabytes(const std::string& build_folder) {
    // The build folder may not be made yet, but the folder it goes in is, on the same disk.
    const std::filesystem::path build_path = std::filesystem::absolute(build_folder);
    const std::filesystem::path parent_path = build_path.parent_path();
    std::error_code space_error;
    const std::filesystem::space_info space = std::filesystem::space(parent_path, space_error);
    if (space_error) return 0.0;
    const double free_bytes = static_cast<double>(space.available);
    return free_bytes / bytes_per_gigabyte;
  }

  /// Returns nvcc's release, from the line of its version that names it; empty when nvcc is not found.
  static std::string read_nvcc_version() {
    std::ostringstream command;
    command << nvcc_path << ' ' << version_flag << ' ' << errors_discarded_redirect;
    const std::string command_text = command.str();
    const char* command_chars = command_text.c_str();
    FILE* nvcc_output = popen(command_chars, "r");
    if (nvcc_output == nullptr) return "";
    std::string nvcc_version;
    char line_chars[256];
    while (std::fgets(line_chars, sizeof(line_chars), nvcc_output) != nullptr) {
      const std::string line = line_chars;
      const std::size_t release_position = line.find(nvcc_release_word);
      if (release_position == std::string::npos) continue;
      const std::string release_text = line.substr(release_position);
      nvcc_version = trim(release_text);
    }
    pclose(nvcc_output);
    return nvcc_version;
  }

  /// Returns the key of a line of a /proc file: the text before its colon, without the spaces around it.
  ///
  ///   line   the line
  static std::string read_info_key(const std::string& line) {
    const std::size_t colon_position = line.find(':');
    if (colon_position == std::string::npos) return "";
    const std::string key_text = line.substr(0, colon_position);
    return trim(key_text);
  }

  /// Returns the value of a line of a /proc file: the text after its colon, without the spaces around it.
  ///
  ///   line   the line
  static std::string read_info_value(const std::string& line) {
    const std::size_t colon_position = line.find(':');
    if (colon_position == std::string::npos) return "";
    const std::string value_text = line.substr(colon_position + 1);
    return trim(value_text);
  }

  /// Returns the text without the spaces, tabs and line ends at its start and its end.
  ///
  ///   text   the text
  static std::string trim(const std::string& text) {
    const char* blank_chars = " \t\r\n";
    const std::size_t first_position = text.find_first_not_of(blank_chars);
    if (first_position == std::string::npos) return "";
    const std::size_t last_position = text.find_last_not_of(blank_chars);
    return text.substr(first_position, last_position - first_position + 1);
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_BUILD_BUILD_MACHINE_H
