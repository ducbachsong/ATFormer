// kernel_profile.h: how a setting is profiled with Nsight Compute, and how what it measured is read back. The profile
// worker is ncu running the timing program: ncu profiles every kernel the timing program runs between
// cudaProfilerStart and cudaProfilerStop, and writes one CSV line for each into a log in the kernel's folder, in the
// order they ran. Before each setting's runs, the timing program runs an empty marker kernel, so the lines between
// one marker and the next are one setting's kernels; the setting's numbers are those of its longest kernel, the one
// that does the work.
#ifndef TUNER_KERNEL_PROFILE_H
#define TUNER_KERNEL_PROFILE_H

#include <cstddef>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "config.h"
#include "structures/run/ProfileConfig.h"

namespace tuner {

std::vector<std::string> make_profile_command(const std::string& timing_program_path, const ProfileConfig& profile_config, const std::string& log_path);
std::string make_profile_log_path(const std::string& kernel_name, const std::string& build_folder = default_build_folder);
std::string join_metric_names(const std::vector<std::string>& metric_names);
std::vector<std::map<std::string, double>> read_setting_metric_values(const std::string& log_path, const ProfileConfig& profile_config);
std::vector<std::vector<std::map<std::string, double>>> read_setting_kernels(std::ifstream& log_file);
std::map<std::string, double> find_longest_kernel(const std::vector<std::map<std::string, double>>& kernel_metric_values, const std::string& duration_metric);
std::vector<std::string> split_csv_line(const std::string& line);
std::map<std::string, double> read_metric_values(const std::vector<std::string>& column_names, const std::vector<std::string>& cells);
std::optional<double> read_metric_number(const std::string& cell);

/// Returns the profile worker's command: ncu, its flags, then the timing program. ncu profiles only between
/// cudaProfilerStart and cudaProfilerStop, leaves the clocks free as the timing does, and writes the metrics as CSV, in
/// base units, into the log.
///
///   timing_program_path   the timing program, as make_timing_program_path gives it
///   profile_config        the metrics to measure
///   log_path              where ncu writes its CSV, as make_profile_log_path gives it
inline std::vector<std::string> make_profile_command(const std::string& timing_program_path, const ProfileConfig& profile_config, const std::string& log_path) {
  const std::vector<std::string> metric_names = profile_config.list_metric_names();
  const std::string metrics_text = join_metric_names(metric_names);
  const std::vector<std::string> command = {ncu_path, ncu_profile_from_start_flag, ncu_off_text, ncu_clock_control_flag, ncu_clock_control_none_text, ncu_metrics_flag, metrics_text, ncu_csv_flag, ncu_page_flag, ncu_raw_page_text, ncu_units_flag, ncu_base_units_text, ncu_log_file_flag, log_path, timing_program_path};
  return command;
}

/// Returns the path of the profile worker's log, in the kernel's folder.
///
///   kernel_name    the kernel's name in kernels_build_config.json
///   build_folder   where the build puts each kernel's folder; default_build_folder when not given
inline std::string make_profile_log_path(const std::string& kernel_name, const std::string& build_folder) {
  return build_folder + "/" + kernel_name + "/" + profile_log_file_name;
}

/// Returns the metrics' names as ncu's --metrics takes them: apart by commas.
///
///   metric_names   the metrics
inline std::string join_metric_names(const std::vector<std::string>& metric_names) {
  std::string metrics_text;
  for (std::size_t metric_index = 0; metric_index < metric_names.size(); ++metric_index) {
    const std::string& metric_name = metric_names[metric_index];
    if (metric_index > 0) metrics_text += ",";
    metrics_text += metric_name;
  }
  return metrics_text;
}

/// Returns each profiled setting's metrics, in the order the settings ran: the metrics of its longest kernel, by the
/// metric's name, or none for a setting with no kernel profiled. A log that cannot be read gives no setting.
///
///   log_path         ncu's CSV, as make_profile_log_path gives it
///   profile_config   the metrics measured, for the metric of a kernel's time
inline std::vector<std::map<std::string, double>> read_setting_metric_values(const std::string& log_path, const ProfileConfig& profile_config) {
  std::vector<std::map<std::string, double>> setting_metric_values;
  std::ifstream log_file(log_path);
  if (!log_file) return setting_metric_values;
  const std::vector<std::vector<std::map<std::string, double>>> setting_kernels = read_setting_kernels(log_file);
  const std::string& duration_metric = profile_config.get_duration_metric();
  for (const std::vector<std::map<std::string, double>>& kernel_metric_values : setting_kernels) {
    const std::map<std::string, double> longest_kernel_metric_values = find_longest_kernel(kernel_metric_values, duration_metric);
    setting_metric_values.push_back(longest_kernel_metric_values);
  }
  return setting_metric_values;
}

/// Returns each setting's kernels, each kernel's metrics by name, from ncu's CSV: a marker kernel starts a setting, and
/// every kernel after it, up to the next marker, is the setting's. Lines before the CSV's header, ncu's own messages,
/// and its line of units, which has no kernel's ID, are left out.
///
///   log_file   ncu's CSV, open at its start
inline std::vector<std::vector<std::map<std::string, double>>> read_setting_kernels(std::ifstream& log_file) {
  std::vector<std::vector<std::map<std::string, double>>> setting_kernels;
  std::vector<std::string> column_names;
  std::size_t kernel_name_column = 0;
  std::string line;
  while (std::getline(log_file, line)) {
    const std::vector<std::string> cells = split_csv_line(line);
    if (cells.empty()) continue;
    const bool is_header = cells[0] == profile_id_column_text;
    if (is_header) {
      column_names = cells;
      for (std::size_t column = 0; column < column_names.size(); ++column) {
        const std::string& column_name = column_names[column];
        if (column_name == profile_kernel_name_column_text) kernel_name_column = column;
      }
      continue;
    }
    const bool is_kernel_line = !column_names.empty() && cells.size() == column_names.size();
    if (!is_kernel_line) continue;
    const std::optional<double> kernel_id = read_metric_number(cells[0]);
    if (!kernel_id.has_value()) continue;
    const std::string& kernel_name = cells[kernel_name_column];
    const bool is_marker = kernel_name.find(setting_marker_kernel_name) != std::string::npos;
    if (is_marker) {
      const std::vector<std::map<std::string, double>> no_kernels;
      setting_kernels.push_back(no_kernels);
      continue;
    }
    // A kernel before the first marker belongs to no setting.
    if (setting_kernels.empty()) continue;
    const std::map<std::string, double> metric_values = read_metric_values(column_names, cells);
    std::vector<std::map<std::string, double>>& kernel_metric_values = setting_kernels.back();
    kernel_metric_values.push_back(metric_values);
  }
  return setting_kernels;
}

/// Returns the metrics of the kernel that ran longest, or none when there is no kernel or none has its time.
///
///   kernel_metric_values   one setting's kernels, each its metrics by name
///   duration_metric        the metric of a kernel's time
inline std::map<std::string, double> find_longest_kernel(const std::vector<std::map<std::string, double>>& kernel_metric_values, const std::string& duration_metric) {
  std::map<std::string, double> longest_kernel_metric_values;
  double longest_duration = -1.0;
  for (const std::map<std::string, double>& metric_values : kernel_metric_values) {
    const bool has_duration = metric_values.count(duration_metric) > 0;
    if (!has_duration) continue;
    const double duration = metric_values.at(duration_metric);
    if (duration <= longest_duration) continue;
    longest_duration = duration;
    longest_kernel_metric_values = metric_values;
  }
  return longest_kernel_metric_values;
}

/// Returns one CSV line's cells, without their quotes. A comma inside quotes is part of its cell, and two quotes inside
/// quotes are one quote.
///
///   line   the line
inline std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> cells;
  std::string cell;
  bool is_inside_quotes = false;
  for (std::size_t place = 0; place < line.size(); ++place) {
    const char letter = line[place];
    const bool is_quote = letter == '"';
    const bool is_doubled_quote = is_inside_quotes && is_quote && place + 1 < line.size() && line[place + 1] == '"';
    if (is_doubled_quote) {
      cell += '"';
      ++place;
      continue;
    }
    if (is_quote) {
      is_inside_quotes = !is_inside_quotes;
      continue;
    }
    const bool is_separator = letter == ',' && !is_inside_quotes;
    if (is_separator) {
      cells.push_back(cell);
      cell.clear();
      continue;
    }
    // A file written on Windows ends each line with a carriage return.
    if (letter == '\r') continue;
    cell += letter;
  }
  if (!line.empty()) cells.push_back(cell);
  return cells;
}

/// Returns a kernel's metrics by name: every column whose cell is a number.
///
///   column_names   the CSV header's cells
///   cells          the kernel's line's cells, in the same order
inline std::map<std::string, double> read_metric_values(const std::vector<std::string>& column_names, const std::vector<std::string>& cells) {
  std::map<std::string, double> metric_values;
  for (std::size_t column = 0; column < column_names.size(); ++column) {
    const std::string& cell = cells[column];
    const std::optional<double> metric_number = read_metric_number(cell);
    if (!metric_number.has_value()) continue;
    const std::string& column_name = column_names[column];
    metric_values[column_name] = metric_number.value();
  }
  return metric_values;
}

/// Returns the number a cell holds, its thousands' commas dropped, or none when the cell is not a whole number, as
/// ncu's "n/a" is not.
///
///   cell   the cell, without its quotes
inline std::optional<double> read_metric_number(const std::string& cell) {
  std::string number_text;
  for (const char letter : cell) {
    if (letter != ',') number_text += letter;
  }
  if (number_text.empty()) return std::nullopt;
  std::istringstream number_stream(number_text);
  double number = 0.0;
  number_stream >> number;
  const bool is_number = !number_stream.fail() && number_stream.eof();
  if (!is_number) return std::nullopt;
  return number;
}

}  // namespace tuner

#endif  // TUNER_KERNEL_PROFILE_H
