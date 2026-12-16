// CostModelActivations.cuh: what the cost model's forward writes for one batch of settings and keeps for its backward.
#ifndef TUNER_STRUCTURES_COST_MODEL_COST_MODEL_ACTIVATIONS_CUH
#define TUNER_STRUCTURES_COST_MODEL_COST_MODEL_ACTIVATIONS_CUH

#include <cstddef>
#include <vector>

#include "../../../common/tensor.cuh"
#include "CostModelBlockActivations.cuh"

namespace tuner {

/// What the whole model's forward and loss read, and what the forward keeps for its backward, for one batch of
/// settings, in the order the forward writes it. Below, tokens is a row's tokens and categories the knobs' values.
class CostModelActivations {
 private:
  Tensor token_ids_;  // {settings, tokens} int: the forward's input, each setting's token ids.
  // {settings, tokens} float: the forward's input too, a number's normalized value, 0 for a token whose id says it all.
  Tensor token_values_;
  // The loss's inputs, {settings x tokens} each: at each hidden knob, its real value's row in the category head, the
  // row of its knob's first value, how many values its knob has, and its loss scale; 0 at every other token.
  Tensor real_category_rows_;  // int
  Tensor first_category_rows_;  // int
  Tensor category_row_counts_;  // int
  Tensor category_loss_scales_;  // float
  // {settings, tokens, embedding_dim} bfloat16: each token's row from the table, plus its value times its row of
  // value_weight, the first block's input.
  Tensor tokens_;
  std::vector<CostModelBlockActivations> block_activations_;  // block_count of them: what each block keeps.
  std::vector<Tensor> block_outputs_;  // block_count of them, {settings, tokens, embedding_dim} bfloat16 each.
  Tensor lnf_output_;  // {settings, tokens, embedding_dim} bfloat16: the final layer norm's output.
  Tensor lnf_mean_;  // {settings, tokens} float
  Tensor lnf_rstd_;  // {settings, tokens} float
  Tensor readout_input_;  // {settings x tokens, embedding_dim} bfloat16: the readout's GELU input.
  Tensor readout_hidden_;  // {settings x tokens, embedding_dim} bfloat16: the readout's GELU output.
  Tensor category_logits_;  // {settings x tokens, categories} float: at a hidden knob, its knob's values' logits.

 public:
  const Tensor& get_token_ids() const { return token_ids_; }
  void set_token_ids(const Tensor& token_ids) { token_ids_ = token_ids; }
  const Tensor& get_token_values() const { return token_values_; }
  void set_token_values(const Tensor& token_values) { token_values_ = token_values; }
  const Tensor& get_real_category_rows() const { return real_category_rows_; }
  void set_real_category_rows(const Tensor& real_category_rows) { real_category_rows_ = real_category_rows; }
  const Tensor& get_first_category_rows() const { return first_category_rows_; }
  void set_first_category_rows(const Tensor& first_category_rows) { first_category_rows_ = first_category_rows; }
  const Tensor& get_category_row_counts() const { return category_row_counts_; }
  void set_category_row_counts(const Tensor& category_row_counts) { category_row_counts_ = category_row_counts; }
  const Tensor& get_category_loss_scales() const { return category_loss_scales_; }
  void set_category_loss_scales(const Tensor& category_loss_scales) { category_loss_scales_ = category_loss_scales; }
  const Tensor& get_tokens() const { return tokens_; }
  void set_tokens(const Tensor& tokens) { tokens_ = tokens; }
  const std::vector<CostModelBlockActivations>& get_all_block_activations() const { return block_activations_; }
  void set_all_block_activations(const std::vector<CostModelBlockActivations>& block_activations) { block_activations_ = block_activations; }
  const CostModelBlockActivations& get_block_activations(std::size_t block_index) const { return block_activations_[block_index]; }
  void set_block_activations(std::size_t block_index, const CostModelBlockActivations& block_activations) { block_activations_[block_index] = block_activations; }
  const std::vector<Tensor>& get_block_outputs() const { return block_outputs_; }
  void set_block_outputs(const std::vector<Tensor>& block_outputs) { block_outputs_ = block_outputs; }
  const Tensor& get_block_output(std::size_t block_index) const { return block_outputs_[block_index]; }
  void set_block_output(std::size_t block_index, const Tensor& block_output) { block_outputs_[block_index] = block_output; }
  const Tensor& get_lnf_output() const { return lnf_output_; }
  void set_lnf_output(const Tensor& lnf_output) { lnf_output_ = lnf_output; }
  const Tensor& get_lnf_mean() const { return lnf_mean_; }
  void set_lnf_mean(const Tensor& lnf_mean) { lnf_mean_ = lnf_mean; }
  const Tensor& get_lnf_rstd() const { return lnf_rstd_; }
  void set_lnf_rstd(const Tensor& lnf_rstd) { lnf_rstd_ = lnf_rstd; }
  const Tensor& get_readout_input() const { return readout_input_; }
  void set_readout_input(const Tensor& readout_input) { readout_input_ = readout_input; }
  const Tensor& get_readout_hidden() const { return readout_hidden_; }
  void set_readout_hidden(const Tensor& readout_hidden) { readout_hidden_ = readout_hidden; }
  const Tensor& get_category_logits() const { return category_logits_; }
  void set_category_logits(const Tensor& category_logits) { category_logits_ = category_logits; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_COST_MODEL_ACTIVATIONS_CUH
