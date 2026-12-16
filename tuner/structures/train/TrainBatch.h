// TrainBatch.h: one batch of settings for one training step, laid out as the cost model reads it.
#ifndef TUNER_STRUCTURES_TRAIN_TRAIN_BATCH_H
#define TUNER_STRUCTURES_TRAIN_TRAIN_BATCH_H

#include <vector>

namespace tuner {

/// One batch of settings: batch_settings rows of tokens, one setting after another, and what the loss compares the
/// model's predictions with. Below, tokens is a row's tokens.
class TrainBatch {
 private:
  std::vector<int> token_ids_;  // {settings x tokens}: each token's id.
  std::vector<float> token_values_;  // {settings x tokens}: each token's value, in the same order.
  std::vector<float> real_values_;  // {settings x tokens}: each hidden number's normalized real value, 0 elsewhere.
  std::vector<float> value_loss_scales_;  // {settings x tokens}: each hidden number's loss scale, 0 elsewhere.
  std::vector<int> real_category_rows_;  // {settings x tokens}: each hidden category's real value's row, 0 elsewhere.
  std::vector<float> category_loss_scales_;  // {settings x tokens}: each hidden category's loss scale, 0 elsewhere.
  std::vector<double> real_tflops_;  // {settings}: each setting's real TFLOP/s, 0 for a setting that failed.

 public:
  const std::vector<int>& get_token_ids() const { return token_ids_; }
  void set_token_ids(const std::vector<int>& token_ids) { token_ids_ = token_ids; }
  const std::vector<float>& get_token_values() const { return token_values_; }
  void set_token_values(const std::vector<float>& token_values) { token_values_ = token_values; }
  const std::vector<float>& get_real_values() const { return real_values_; }
  void set_real_values(const std::vector<float>& real_values) { real_values_ = real_values; }
  const std::vector<float>& get_value_loss_scales() const { return value_loss_scales_; }
  void set_value_loss_scales(const std::vector<float>& value_loss_scales) { value_loss_scales_ = value_loss_scales; }
  const std::vector<int>& get_real_category_rows() const { return real_category_rows_; }
  void set_real_category_rows(const std::vector<int>& real_category_rows) { real_category_rows_ = real_category_rows; }
  const std::vector<float>& get_category_loss_scales() const { return category_loss_scales_; }
  void set_category_loss_scales(const std::vector<float>& category_loss_scales) { category_loss_scales_ = category_loss_scales; }
  const std::vector<double>& get_real_tflops() const { return real_tflops_; }
  void set_real_tflops(const std::vector<double>& real_tflops) { real_tflops_ = real_tflops; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TRAIN_TRAIN_BATCH_H
