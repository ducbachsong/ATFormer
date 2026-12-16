// KnobDistribution.h: the model's chances for each value of one hidden knob of one setting.
#ifndef TUNER_STRUCTURES_TRAIN_KNOB_DISTRIBUTION_H
#define TUNER_STRUCTURES_TRAIN_KNOB_DISTRIBUTION_H

#include <string>
#include <vector>

namespace tuner {

/// The model's chances for each value of one hidden knob: the softmax of the knob's values' logits at its token.
class KnobDistribution {
 private:
  std::string knob_name_;  // The hidden knob.
  int first_category_row_ = 0;  // The category head's row of the knob's first value.
  std::vector<double> probabilities_;  // Each value's chance, in the category head's order; together they make 1.

 public:
  const std::string& get_knob_name() const { return knob_name_; }
  void set_knob_name(const std::string& knob_name) { knob_name_ = knob_name; }
  int get_first_category_row() const { return first_category_row_; }
  void set_first_category_row(int first_category_row) { first_category_row_ = first_category_row; }
  const std::vector<double>& get_probabilities() const { return probabilities_; }
  void set_probabilities(const std::vector<double>& probabilities) { probabilities_ = probabilities; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TRAIN_KNOB_DISTRIBUTION_H
