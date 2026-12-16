// cross_entropy_loss.cuh: the cost model's loss on its hidden knobs, and its gradient: at each token, the negative log
// of the softmax's probability of the knob's real value, times the token's loss scale, added up. The softmax runs only
// over the token's own knob's values, a run of the category head's rows that starts at the token's first category row,
// so the model chooses among the values its knob can take and no others. A token's scale is how much its loss counts;
// a token that is no hidden knob has scale 0 and adds nothing.
//
//     tensor                                     type in memory   shape
//     category_logits, category_logits_grad      float            {settings x tokens, categories}
//     real_category_rows                         int              {settings x tokens}
//     first_category_rows, category_row_counts   int              {settings x tokens}
//     category_loss_scales                       float            {settings x tokens}
//     loss                                       float            {1}
#ifndef CROSS_ENTROPY_LOSS_CUH
#define CROSS_ENTROPY_LOSS_CUH

#include <cfloat>
#include <cstddef>

#include <cuda_runtime.h>

#include "../common/cuda_common.h"
#include "../common/tensor.cuh"

// One block for the whole batch, its threads across the tokens.
constexpr int cross_entropy_loss_threads_per_block = 256;

inline void cross_entropy_loss_forward_backward(const Tensor& loss, const Tensor& category_logits_grad, const Tensor& category_logits, const Tensor& real_category_rows, const Tensor& first_category_rows, const Tensor& category_row_counts, const Tensor& category_loss_scales);
static __global__ void cross_entropy_loss_forward_backward_kernel(float* loss, float* category_logits_grad, const float* category_logits, const int* real_category_rows, const int* first_category_rows, const int* category_row_counts, const float* category_loss_scales, std::size_t token_count, int category_count);

/// Writes the loss and every logit's gradient.
///
///   loss                   {1} float: written
///   category_logits_grad   {settings x tokens, categories} float: written
///   category_logits        {settings x tokens, categories} float
///   real_category_rows     {settings x tokens} int: each hidden knob's real value's row; any where the scale is 0
///   first_category_rows    {settings x tokens} int: the row of the first value of each hidden knob's knob; any where
///                          the scale is 0
///   category_row_counts    {settings x tokens} int: how many values that knob has; any where the scale is 0
///   category_loss_scales   {settings x tokens} float: how much each token's loss counts, 0 at a token with no loss
inline void cross_entropy_loss_forward_backward(const Tensor& loss, const Tensor& category_logits_grad, const Tensor& category_logits, const Tensor& real_category_rows, const Tensor& first_category_rows, const Tensor& category_row_counts, const Tensor& category_loss_scales) {
  const std::size_t token_count = category_logits.size(0);
  const std::size_t category_count = category_logits.size(1);
  float* loss_data = loss.data();
  float* category_logits_grad_data = category_logits_grad.data();
  const float* category_logits_data = category_logits.data();
  const int* real_category_rows_data = real_category_rows.data_ptr<int>();
  const int* first_category_rows_data = first_category_rows.data_ptr<int>();
  const int* category_row_counts_data = category_row_counts.data_ptr<int>();
  const float* category_loss_scales_data = category_loss_scales.data();
  cross_entropy_loss_forward_backward_kernel<<<1, cross_entropy_loss_threads_per_block>>>(loss_data, category_logits_grad_data, category_logits_data, real_category_rows_data, first_category_rows_data, category_row_counts_data, category_loss_scales_data, token_count, static_cast<int>(category_count));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes the loss and the logits' gradients; one block for the whole batch, one thread for each token in turn.
///
///   loss                         {1}: written
///   category_logits_grad         {token_count, category_count}: written
///   category_logits              {token_count, category_count}
///   real_category_rows           {token_count}
///   first_category_rows          {token_count}
///   category_row_counts          {token_count}
///   category_loss_scales         {token_count}
///   token_count, category_count  the sizes
static __global__ void cross_entropy_loss_forward_backward_kernel(float* loss, float* category_logits_grad, const float* category_logits, const int* real_category_rows, const int* first_category_rows, const int* category_row_counts, const float* category_loss_scales, std::size_t token_count, int category_count) {
  //     loss = sum of scale_i (-log softmax(logits_i over its knob's values)[real_i])
  //     d loss / d logit_ij = scale_i (softmax_j - (j == real_i)) for j among its knob's values, and 0 for any other j
  float loss_sum = 0.0f;
  for (std::size_t token_index = threadIdx.x; token_index < token_count; token_index += blockDim.x) {
    const float* logits = category_logits + token_index * category_count;
    float* logits_grad = category_logits_grad + token_index * category_count;
    // Every other knob's values get no gradient from this token, nor does any value at a token with no loss.
    for (int category = 0; category < category_count; ++category) logits_grad[category] = 0.0f;
    const float loss_scale = category_loss_scales[token_index];
    if (loss_scale == 0.0f) continue;
    const int first_category_row = first_category_rows[token_index];
    const int end_category_row = first_category_row + category_row_counts[token_index];
    // The largest logit is taken off each before the exponent, so none overflows.
    float largest_logit = -FLT_MAX;
    for (int category = first_category_row; category < end_category_row; ++category) largest_logit = fmaxf(largest_logit, logits[category]);
    float exponent_sum = 0.0f;
    for (int category = first_category_row; category < end_category_row; ++category) exponent_sum += expf(logits[category] - largest_logit);
    const int real_category_row = real_category_rows[token_index];
    const float real_log_probability = logits[real_category_row] - largest_logit - logf(exponent_sum);
    loss_sum += -loss_scale * real_log_probability;
    for (int category = first_category_row; category < end_category_row; ++category) {
      const float probability = expf(logits[category] - largest_logit) / exponent_sum;
      const float real_probability = category == real_category_row ? 1.0f : 0.0f;
      logits_grad[category] = loss_scale * (probability - real_probability);
    }
  }
  loss_sum = block_reduce_sum(loss_sum);
  if (threadIdx.x == 0) loss[0] = loss_sum;
}

#endif  // CROSS_ENTROPY_LOSS_CUH
