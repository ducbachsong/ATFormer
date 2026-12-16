// KernelSetting.h: one setting of a kernel, one value for each of its knobs.
#ifndef TUNER_STRUCTURES_RUN_KERNEL_SETTING_H
#define TUNER_STRUCTURES_RUN_KERNEL_SETTING_H

#include <cstddef>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../../config.h"
#include "../Error.h"

namespace tuner {

/// One setting of a kernel: one value for each of its knobs.
class KernelSetting {
 private:
  std::vector<int> knob_values_;  // One value for each knob, in kernels_build_config.json's order.

 public:
  const std::vector<int>& get_knob_values() const { return knob_values_; }
  void set_knob_values(const std::vector<int>& knob_values) { knob_values_ = knob_values; }

  /// Returns the same setting at another shape: its m, n and k replaced, every other knob kept.
  ///
  ///   knob_names   the knobs' names, in the order the setting gives their values
  ///   shape        the new m, n and k, in that order
  KernelSetting make_setting_at_shape(const std::vector<std::string>& knob_names, const std::vector<int>& shape) const {
    std::vector<int> knob_values = get_knob_values();
    for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
      const std::string& knob_name = knob_names[knob_index];
      if (knob_name == m_knob_name) knob_values[knob_index] = shape[0];
      if (knob_name == n_knob_name) knob_values[knob_index] = shape[1];
      if (knob_name == k_knob_name) knob_values[knob_index] = shape[2];
    }
    KernelSetting kernel_setting;
    kernel_setting.set_knob_values(knob_values);
    return kernel_setting;
  }

  /// Returns the setting's shape: its m, n and k, in that order.
  ///
  ///   knob_names   the knobs' names, in the order the setting gives their values
  std::vector<int> make_shape(const std::vector<std::string>& knob_names) const {
    const std::vector<int>& knob_values = get_knob_values();
    int m = 0;
    int n = 0;
    int k = 0;
    for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
      const std::string& knob_name = knob_names[knob_index];
      const int knob_value = knob_values[knob_index];
      if (knob_name == m_knob_name) m = knob_value;
      if (knob_name == n_knob_name) n = knob_value;
      if (knob_name == k_knob_name) k = knob_value;
    }
    const std::vector<int> shape = {m, n, k};
    return shape;
  }

  /// Returns the setting's compiled knobs' values, in kernels_build_config.json's order: they name the copy it runs on.
  ///
  ///   compiled_knob_places   where each compiled knob's value sits in the setting, as find_compiled_knob_places gives
  ///                          them
  std::vector<int> make_compiled_values(const std::vector<std::size_t>& compiled_knob_places) const {
    const std::vector<int>& knob_values = get_knob_values();
    std::vector<int> compiled_values;
    for (const std::size_t compiled_knob_place : compiled_knob_places) {
      const int compiled_value = knob_values[compiled_knob_place];
      compiled_values.push_back(compiled_value);
    }
    return compiled_values;
  }

  /// Returns whether a knob is one of the sizes, m, n or k, which together make the shape.
  ///
  ///   knob_name   the knob's name
  static bool is_shape_knob(const std::string& knob_name) {
    return knob_name == m_knob_name || knob_name == n_knob_name || knob_name == k_knob_name;
  }

  /// Returns the path of a kernel's settings file, its data set: the kernel's name in the data set's folder.
  ///
  ///   kernel_name   the kernel's name in kernels_build_config.json
  ///   folder        the data set's folder; default_data_set_folder when not given
  static std::string make_settings_path(const std::string& kernel_name, const std::string& folder = default_data_set_folder) {
    return folder + "/" + kernel_name + kernel_settings_extension;
  }

  /// Returns the knobs' names from a settings file's first line, in the order its settings give their values.
  ///
  ///   settings_path   the settings file to read
  static std::vector<std::string> get_all_knob_names(const std::string& settings_path) {
    std::ifstream settings_file(settings_path);
    if (!settings_file) throw Error(error_message::cannot_open, settings_path);
    std::string names_line;
    std::getline(settings_file, names_line);

    std::stringstream names_stream(names_line);
    std::vector<std::string> knob_names;
    std::string knob_name;
    while (std::getline(names_stream, knob_name, ',')) {
      knob_names.push_back(knob_name);
    }
    return knob_names;
  }

  /// Returns a settings file opened for take_next_settings, past its first line of names.
  ///
  ///   settings_path   the settings file to open: a first line of names, then one setting a line
  static std::ifstream open_settings_file(const std::string& settings_path) {
    std::ifstream settings_file(settings_path);
    if (!settings_file) throw Error(error_message::cannot_open, settings_path);
    std::string names_line;
    std::getline(settings_file, names_line);
    return settings_file;
  }

  /// Returns the file's next count settings, or the ones left when fewer are. The file stays where they end, so the
  /// next call reads on from there, and only the settings asked for are ever held.
  ///
  ///   settings_file   the settings file, as open_settings_file opens it; it moves past the settings read
  ///   count           how many to take
  static std::vector<KernelSetting> take_next_settings(std::ifstream& settings_file, std::size_t count) {
    std::vector<KernelSetting> next_kernel_settings;
    std::string line;
    while (next_kernel_settings.size() < count && std::getline(settings_file, line)) {
      const KernelSetting kernel_setting = read_kernel_setting(line);
      next_kernel_settings.push_back(kernel_setting);
    }
    return next_kernel_settings;
  }

  /// Returns the setting one line of a settings file holds: its values apart by commas.
  ///
  ///   line   the line, without its end
  static KernelSetting read_kernel_setting(const std::string& line) {
    std::stringstream line_stream(line);
    std::vector<int> knob_values;
    std::string value_text;
    while (std::getline(line_stream, value_text, ',')) {
      const int knob_value = std::stoi(value_text);
      knob_values.push_back(knob_value);
    }
    KernelSetting kernel_setting;
    kernel_setting.set_knob_values(knob_values);
    return kernel_setting;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_RUN_KERNEL_SETTING_H
