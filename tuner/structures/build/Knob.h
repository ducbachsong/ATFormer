// Knob.h: one knob of a kernel, the values to try for it, whether it is compiled or launched, and each value's chance
// of being picked.
#ifndef TUNER_STRUCTURES_BUILD_KNOB_H
#define TUNER_STRUCTURES_BUILD_KNOB_H

#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "../Enums.h"

namespace tuner {

/// One knob: the values to try for it and whether it is compiled or launched.
class Knob {
 private:
  std::string name_;  // The knob's name.
  std::vector<int> values_;  // The values to try for it.
  RunType run_type_ = RunType::compiled;  // Whether it is compiled or launched.

 public:
  const std::string& get_name() const { return name_; }
  void set_name(const std::string& name) { name_ = name; }
  const std::vector<int>& get_values() const { return values_; }
  void set_values(const std::vector<int>& values) { values_ = values; }
  RunType get_run_type() const { return run_type_; }
  void set_run_type(RunType run_type) { run_type_ = run_type; }

  /// Returns each of the knob's values' chance of being picked: a Gaussian over the values' places in its list,
  /// centered on the list's middle, with the places' own spread. A knob with one value always gets it.
  std::vector<double> compute_value_probabilities() const {
    const std::size_t value_count = values_.size();
    // The Gaussian is over the values' places, not the values: each list is already spread evenly, the sizes in log2
    // and the other knobs in order, and some lists hold 0, which log2 cannot take.
    double place_sum = 0.0;
    for (std::size_t value_index = 0; value_index < value_count; ++value_index) place_sum += static_cast<double>(value_index);
    const double place_mean = place_sum / static_cast<double>(value_count);
    double squared_distance_sum = 0.0;
    for (std::size_t value_index = 0; value_index < value_count; ++value_index) {
      const double distance = static_cast<double>(value_index) - place_mean;
      squared_distance_sum += distance * distance;
    }
    const double place_spread = std::sqrt(squared_distance_sum / static_cast<double>(value_count));

    // A list of one value has no spread: its one value is always picked.
    std::vector<double> value_probabilities;
    if (place_spread == 0.0) {
      value_probabilities.push_back(1.0);
      return value_probabilities;
    }
    std::vector<double> densities;
    double density_sum = 0.0;
    for (std::size_t value_index = 0; value_index < value_count; ++value_index) {
      const double distance_in_spreads = (static_cast<double>(value_index) - place_mean) / place_spread;
      const double density = std::exp(-0.5 * distance_in_spreads * distance_in_spreads);
      densities.push_back(density);
      density_sum += density;
    }
    // Dividing by the densities' sum makes them add up to 1, so each is its value's chance; it also stands in for the
    // Gaussian's own scale factor, which would divide out here.
    for (const double density : densities) value_probabilities.push_back(density / density_sum);
    return value_probabilities;
  }

  /// Returns the distribution that picks a place in the knob's list of values by the values' probabilities.
  std::discrete_distribution<std::size_t> make_value_index_distribution() const {
    const std::vector<double> value_probabilities = compute_value_probabilities();
    const std::discrete_distribution<std::size_t> value_index_distribution(value_probabilities.begin(), value_probabilities.end());
    return value_index_distribution;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_BUILD_KNOB_H
