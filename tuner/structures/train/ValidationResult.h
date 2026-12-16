// ValidationResult.h: what one validation gives, printed to watch how fast the settings the model writes run at
// shapes it never trained on.
#ifndef TUNER_STRUCTURES_TRAIN_VALIDATION_RESULT_H
#define TUNER_STRUCTURES_TRAIN_VALIDATION_RESULT_H

namespace tuner {

/// What one validation gives: how close to the FP8 peak the settings the model writes for the validation shapes run.
class ValidationResult {
 private:
  float picked_peak_percent_ = 0.0f;  // The percent of the peak the model's settings reach, the mean over the shapes.

 public:
  float get_picked_peak_percent() const { return picked_peak_percent_; }
  void set_picked_peak_percent(float picked_peak_percent) { picked_peak_percent_ = picked_peak_percent; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TRAIN_VALIDATION_RESULT_H
