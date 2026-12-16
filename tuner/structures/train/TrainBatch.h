// TrainBatch.h: one batch of rows for one forward, laid out as the cost model reads it.
#ifndef TUNER_STRUCTURES_TRAIN_TRAIN_BATCH_H
#define TUNER_STRUCTURES_TRAIN_TRAIN_BATCH_H

#include <vector>

namespace tuner {

/// One batch of rows of tokens, one row after another, and at each hidden knob what the loss compares the model's
/// choice with. Below, tokens is a row's tokens.
class TrainBatch {
 private:
  std::vector<int> token_ids_;  // {rows x tokens}: each token's id.
  std::vector<float> token_values_;  // {rows x tokens}: each token's value, in the same order.
  std::vector<int> real_category_rows_;  // {rows x tokens}: each hidden knob's real value's row, 0 elsewhere.
  std::vector<int> first_category_rows_;  // {rows x tokens}: each hidden knob's first value's row, 0 elsewhere.
  std::vector<int> category_row_counts_;  // {rows x tokens}: how many values each hidden knob's knob has, 0 elsewhere.
  std::vector<float> category_loss_scales_;  // {rows x tokens}: how much each token's loss counts, 0 at no loss.

 public:
  const std::vector<int>& get_token_ids() const { return token_ids_; }
  void set_token_ids(const std::vector<int>& token_ids) { token_ids_ = token_ids; }
  const std::vector<float>& get_token_values() const { return token_values_; }
  void set_token_values(const std::vector<float>& token_values) { token_values_ = token_values; }
  const std::vector<int>& get_real_category_rows() const { return real_category_rows_; }
  void set_real_category_rows(const std::vector<int>& real_category_rows) { real_category_rows_ = real_category_rows; }
  const std::vector<int>& get_first_category_rows() const { return first_category_rows_; }
  void set_first_category_rows(const std::vector<int>& first_category_rows) { first_category_rows_ = first_category_rows; }
  const std::vector<int>& get_category_row_counts() const { return category_row_counts_; }
  void set_category_row_counts(const std::vector<int>& category_row_counts) { category_row_counts_ = category_row_counts; }
  const std::vector<float>& get_category_loss_scales() const { return category_loss_scales_; }
  void set_category_loss_scales(const std::vector<float>& category_loss_scales) { category_loss_scales_ = category_loss_scales; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TRAIN_TRAIN_BATCH_H
