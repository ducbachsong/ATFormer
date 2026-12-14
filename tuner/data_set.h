// data_set.h: writes a kernel's data set of settings from data_set_config.json to a CSV file named for the kernel:
// data_set_settings different combinations of its knobs' values, each knob's value picked at random by its
// probability.
//
// A setting is everything a run of the kernel is given except its matrices, which can be made from it: one value for
// each knob, its sizes m, n and k among them, in kernels_build_config.json's order.
#ifndef TUNER_DATA_SET_H
#define TUNER_DATA_SET_H

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "config.h"
#include "structures/Error.h"
#include "structures/build/KernelBuildConfig.h"
#include "structures/build/Knob.h"
#include "structures/run/KernelSetting.h"

namespace tuner {

inline std::string write_kernel_settings(const KernelBuildConfig& kernel_build_config, const std::string& folder = default_data_set_folder);
inline void write_knob_names(std::ofstream& file, const std::vector<Knob>& knobs);
inline std::size_t count_combinations(const std::vector<Knob>& knobs);
inline std::vector<std::discrete_distribution<std::size_t>> make_value_index_distributions(const std::vector<Knob>& knobs);
inline std::vector<std::size_t> pick_value_indexes(std::vector<std::discrete_distribution<std::size_t>>& value_index_distributions, std::mt19937_64& setting_generator);
inline std::size_t make_combination_number(const std::vector<Knob>& knobs, const std::vector<std::size_t>& value_indexes);
inline void write_setting(std::ofstream& file, const std::vector<Knob>& knobs, const std::vector<std::size_t>& value_indexes);

/// Writes data_set_settings settings of the kernel, or all of them when it has fewer, to a CSV file named for it, and
/// returns the file's path. The file holds a first line of the knobs' names, then one setting a line, its values apart
/// by commas.
///
///   kernel_build_config   the kernel, for its name, its knobs and their lists of values
///   folder                where to save the file; default_data_set_folder when not given
inline std::string write_kernel_settings(const KernelBuildConfig& kernel_build_config, const std::string& folder) {
  std::filesystem::create_directories(folder);
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::string path = KernelSetting::make_settings_path(kernel_name, folder);
  std::ofstream file(path);
  if (!file) throw Error(error_message::cannot_open, path);

  const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
  write_knob_names(file, knobs);
  const std::size_t combination_count = count_combinations(knobs);
  const std::size_t setting_count = std::min(data_set_settings, combination_count);
  // The settings are picked at random, so the tuner can read them one row after another and still get a fair sample
  // of every knob. The generator starts from a new seed each run, so each data set is a new pick; with build_mode
  // data_set, the build that follows makes the copies its settings use. Each combination is known by its number, so
  // one picked twice is left out the second time.
  std::vector<std::discrete_distribution<std::size_t>> value_index_distributions = make_value_index_distributions(knobs);
  std::unordered_set<std::size_t> written_combinations;
  std::random_device seed_source;
  const unsigned setting_seed = seed_source();
  std::mt19937_64 setting_generator(setting_seed);
  while (written_combinations.size() < setting_count) {
    const std::vector<std::size_t> value_indexes = pick_value_indexes(value_index_distributions, setting_generator);
    const std::size_t combination_number = make_combination_number(knobs, value_indexes);
    const bool is_written = written_combinations.count(combination_number) > 0;
    if (is_written) continue;
    written_combinations.insert(combination_number);
    write_setting(file, knobs, value_indexes);
  }
  return path;
}

/// Writes the file's first line: the knobs' names, apart by commas.
///
///   file    the settings file being written
///   knobs   the kernel's knobs, in kernels_build_config.json's order
inline void write_knob_names(std::ofstream& file, const std::vector<Knob>& knobs) {
  for (std::size_t knob_index = 0; knob_index < knobs.size(); ++knob_index) {
    const Knob& knob = knobs[knob_index];
    const std::string& knob_name = knob.get_name();
    if (knob_index > 0) file << ",";
    file << knob_name;
  }
  file << "\n";
}

/// Returns how many combinations of the knobs' values there are: the product of their lists' lengths.
///
///   knobs   the kernel's knobs
inline std::size_t count_combinations(const std::vector<Knob>& knobs) {
  std::size_t combination_count = 1;
  for (const Knob& knob : knobs) {
    const std::vector<int>& knob_values = knob.get_values();
    combination_count *= knob_values.size();
  }
  return combination_count;
}

/// Returns, for each knob, the distribution that picks a place in its list of values by the values' probabilities.
///
///   knobs   the kernel's knobs
inline std::vector<std::discrete_distribution<std::size_t>> make_value_index_distributions(const std::vector<Knob>& knobs) {
  std::vector<std::discrete_distribution<std::size_t>> value_index_distributions;
  for (const Knob& knob : knobs) {
    const std::discrete_distribution<std::size_t> value_index_distribution = knob.make_value_index_distribution();
    value_index_distributions.push_back(value_index_distribution);
  }
  return value_index_distributions;
}

/// Returns a random setting as each knob's place in its list of values. Each knob's place is picked on its own, by its
/// values' probabilities.
///
///   value_index_distributions   each knob's distribution, as make_value_index_distributions makes them; they move on
///   setting_generator           the random generator; it moves on
inline std::vector<std::size_t> pick_value_indexes(std::vector<std::discrete_distribution<std::size_t>>& value_index_distributions, std::mt19937_64& setting_generator) {
  std::vector<std::size_t> value_indexes;
  for (std::discrete_distribution<std::size_t>& value_index_distribution : value_index_distributions) {
    const std::size_t value_index = value_index_distribution(setting_generator);
    value_indexes.push_back(value_index);
  }
  return value_indexes;
}

/// Returns a combination's own number, from 0 to count_combinations - 1: its knobs' places read as the digits of one
/// number, each knob's digit counting up to its list's length.
///
///   knobs           the kernel's knobs
///   value_indexes   each knob's place in its list of values
inline std::size_t make_combination_number(const std::vector<Knob>& knobs, const std::vector<std::size_t>& value_indexes) {
  std::size_t combination_number = 0;
  for (std::size_t knob_index = 0; knob_index < knobs.size(); ++knob_index) {
    const Knob& knob = knobs[knob_index];
    const std::vector<int>& knob_values = knob.get_values();
    const std::size_t value_index = value_indexes[knob_index];
    combination_number = combination_number * knob_values.size() + value_index;
  }
  return combination_number;
}

/// Writes one setting as a line: each knob's value, apart by commas.
///
///   file            the settings file being written
///   knobs           the kernel's knobs
///   value_indexes   each knob's place in its list of values
inline void write_setting(std::ofstream& file, const std::vector<Knob>& knobs, const std::vector<std::size_t>& value_indexes) {
  for (std::size_t knob_index = 0; knob_index < knobs.size(); ++knob_index) {
    const Knob& knob = knobs[knob_index];
    const std::vector<int>& knob_values = knob.get_values();
    const std::size_t value_index = value_indexes[knob_index];
    const int knob_value = knob_values[value_index];
    if (knob_index > 0) file << ",";
    file << knob_value;
  }
  file << "\n";
}

}  // namespace tuner

#endif  // TUNER_DATA_SET_H
