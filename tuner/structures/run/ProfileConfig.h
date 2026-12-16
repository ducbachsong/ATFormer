// ProfileConfig.h: what profile_config.json says about profiling a setting with Nsight Compute: which metric each of
// dictionary.json's profiled numbers is read from, and the reading of that file.
#ifndef TUNER_STRUCTURES_RUN_PROFILE_CONFIG_H
#define TUNER_STRUCTURES_RUN_PROFILE_CONFIG_H

#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "../../config.h"
#include "../../../third_party/json.hpp"
#include "../Error.h"

namespace tuner {

/// The metrics a setting is profiled for: for each profiled number, the metrics added up into it; for each resource
/// that limits how many blocks an SM runs at once, the metric of that limit; and the metric of a kernel's time.
class ProfileConfig {
 private:
  std::map<std::string, std::vector<std::string>> number_metrics_;  // Each number's metrics, by its dictionary name.
  std::map<std::string, std::string> occupancy_limit_metrics_;  // Each limit's metric, by its occupancy_limit name.
  std::string duration_metric_;  // The metric of a kernel's time on the GPU.

 public:
  const std::map<std::string, std::vector<std::string>>& get_number_metrics() const { return number_metrics_; }
  void set_number_metrics(const std::map<std::string, std::vector<std::string>>& number_metrics) { number_metrics_ = number_metrics; }
  const std::map<std::string, std::string>& get_occupancy_limit_metrics() const { return occupancy_limit_metrics_; }
  void set_occupancy_limit_metrics(const std::map<std::string, std::string>& occupancy_limit_metrics) { occupancy_limit_metrics_ = occupancy_limit_metrics; }
  const std::string& get_duration_metric() const { return duration_metric_; }
  void set_duration_metric(const std::string& duration_metric) { duration_metric_ = duration_metric; }

  /// Returns every metric the profile needs, each once, for Nsight Compute's --metrics.
  std::vector<std::string> list_metric_names() const {
    std::vector<std::string> metric_names;
    const std::string& duration_metric = get_duration_metric();
    metric_names.push_back(duration_metric);
    const std::map<std::string, std::string>& occupancy_limit_metrics = get_occupancy_limit_metrics();
    for (const auto& occupancy_limit_entry : occupancy_limit_metrics) {
      const std::string& metric_name = occupancy_limit_entry.second;
      metric_names.push_back(metric_name);
    }
    const std::map<std::string, std::vector<std::string>>& number_metrics = get_number_metrics();
    for (const auto& number_entry : number_metrics) {
      const std::vector<std::string>& number_metric_names = number_entry.second;
      for (const std::string& metric_name : number_metric_names) metric_names.push_back(metric_name);
    }
    return metric_names;
  }

  /// Returns profile_config.json as a ProfileConfig.
  ///
  ///   path   the profile_config.json to read; default_profile_config_path when not given
  static ProfileConfig read_profile_config(const std::string& path = default_profile_config_path) {
    std::ifstream file(path);
    if (!file) throw Error(error_message::cannot_open, path);
    const nlohmann::ordered_json document = nlohmann::ordered_json::parse(file);
    const nlohmann::ordered_json& duration_json = document.at(profile_duration_key);
    const std::string duration_metric = duration_json.get<std::string>();
    const nlohmann::ordered_json& occupancy_limits_json = document.at(profile_occupancy_limits_key);
    const std::map<std::string, std::string> occupancy_limit_metrics = occupancy_limits_json.get<std::map<std::string, std::string>>();
    const nlohmann::ordered_json& numbers_json = document.at(profile_numbers_key);
    const std::map<std::string, std::vector<std::string>> number_metrics = numbers_json.get<std::map<std::string, std::vector<std::string>>>();
    ProfileConfig profile_config;
    profile_config.set_duration_metric(duration_metric);
    profile_config.set_occupancy_limit_metrics(occupancy_limit_metrics);
    profile_config.set_number_metrics(number_metrics);
    return profile_config;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_RUN_PROFILE_CONFIG_H
