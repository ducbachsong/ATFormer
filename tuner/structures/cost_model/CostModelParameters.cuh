// CostModelParameters.cuh: the whole cost model's learned parameters, or their gradients, which have the same shapes.
#ifndef TUNER_STRUCTURES_COST_MODEL_COST_MODEL_PARAMETERS_CUH
#define TUNER_STRUCTURES_COST_MODEL_COST_MODEL_PARAMETERS_CUH

#include <cstddef>
#include <vector>

#include "../../../common/tensor.cuh"
#include "CostModelBlockParameters.cuh"

namespace tuner {

/// The whole cost model's parameters, all bfloat16, in the order a setting passes through them: the embedding table
/// and value_weight, the blocks, the final layer norm, the readout, then the score head and the category head. The
/// gradients have the same shapes, so they are held in one of these too.
class CostModelParameters {
 private:
  Tensor embedding_table_;  // {vocab_size, embedding_dim}: one row for each token id, which no two knobs share.
  // {vocab_size, embedding_dim}: for each token id, the row a number knob's normalized value is multiplied by before it
  // is added to the token's row.
  Tensor value_weight_;
  std::vector<CostModelBlockParameters> blocks_;  // block_count of them, run one after another.
  Tensor lnf_weight_;  // {embedding_dim}: the final layer norm, on every token's row after the last block.
  Tensor lnf_bias_;  // {embedding_dim}
  // The readout, which both heads read: a linear layer with a GELU.
  Tensor readout_weight_;  // {embedding_dim, embedding_dim}
  Tensor readout_bias_;  // {embedding_dim}
  // The score head, which predicts a hidden number: each value times its weight, added up, plus the bias.
  Tensor score_weight_;  // {embedding_dim}
  Tensor score_bias_;  // {4}: only value 0 is used; AdamW steps a tensor 4 values at a time.
  // The category head, which predicts a hidden category: a logit for each value of each hidden category.
  Tensor category_weight_;  // {categories, embedding_dim}
  Tensor category_bias_;  // {categories, rounded up to a multiple of 4}: AdamW steps a tensor 4 values at a time.

 public:
  const Tensor& get_embedding_table() const { return embedding_table_; }
  void set_embedding_table(const Tensor& embedding_table) { embedding_table_ = embedding_table; }
  const Tensor& get_value_weight() const { return value_weight_; }
  void set_value_weight(const Tensor& value_weight) { value_weight_ = value_weight; }
  const std::vector<CostModelBlockParameters>& get_blocks() const { return blocks_; }
  void set_blocks(const std::vector<CostModelBlockParameters>& blocks) { blocks_ = blocks; }
  const CostModelBlockParameters& get_block(std::size_t block_index) const { return blocks_[block_index]; }
  void set_block(std::size_t block_index, const CostModelBlockParameters& block) { blocks_[block_index] = block; }
  const Tensor& get_lnf_weight() const { return lnf_weight_; }
  void set_lnf_weight(const Tensor& lnf_weight) { lnf_weight_ = lnf_weight; }
  const Tensor& get_lnf_bias() const { return lnf_bias_; }
  void set_lnf_bias(const Tensor& lnf_bias) { lnf_bias_ = lnf_bias; }
  const Tensor& get_readout_weight() const { return readout_weight_; }
  void set_readout_weight(const Tensor& readout_weight) { readout_weight_ = readout_weight; }
  const Tensor& get_readout_bias() const { return readout_bias_; }
  void set_readout_bias(const Tensor& readout_bias) { readout_bias_ = readout_bias; }
  const Tensor& get_score_weight() const { return score_weight_; }
  void set_score_weight(const Tensor& score_weight) { score_weight_ = score_weight; }
  const Tensor& get_score_bias() const { return score_bias_; }
  void set_score_bias(const Tensor& score_bias) { score_bias_ = score_bias; }
  const Tensor& get_category_weight() const { return category_weight_; }
  void set_category_weight(const Tensor& category_weight) { category_weight_ = category_weight; }
  const Tensor& get_category_bias() const { return category_bias_; }
  void set_category_bias(const Tensor& category_bias) { category_bias_ = category_bias; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_COST_MODEL_PARAMETERS_CUH
