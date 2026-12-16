// category_head.cuh: the cost model's other last step, beside the score head, and its backward. It turns each token's
// readout GELU output into one logit for each value of each hidden category: a sum of each value times the category
// value's row of weights, plus its bias, in float. At a hidden category's token, the softmax of the logits is the
// model's prediction of the category's value; the loss leaves every other token's logits out.
//
// Below, rows is every setting's tokens together, and categories the hidden categories' values, one after another.
//
//     tensor                                       type in memory   shape
//     readout_input, readout_input_grad            bfloat16         {rows, embedding_dim}: the GELU's input
//     readout_hidden                               bfloat16         {rows, embedding_dim}: the GELU's output
//     category_weight, its gradient                bfloat16         {categories, embedding_dim}
//     category_bias, its gradient                  bfloat16         at least {categories}: the first categories used
//     category_logits, category_logits_grad        float            {rows, categories}
#ifndef CATEGORY_HEAD_CUH
#define CATEGORY_HEAD_CUH

#include <cstddef>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../common/cuda_common.h"
#include "../common/tensor.cuh"
#include "gelu.cuh"

// The forward's block size: one warp for each logit.
constexpr int category_head_forward_threads_per_block = 256;
// The input gradient's block size: one thread for each value.
constexpr int category_head_input_grad_threads_per_block = 256;
// The parameter gradients' block size: one block for each weight, its threads across the rows.
constexpr int category_head_weight_grad_threads_per_block = 256;

inline void category_head_forward(const Tensor& category_logits, const Tensor& readout_hidden, const Tensor& category_weight, const Tensor& category_bias);
inline void category_head_backward(const Tensor& readout_input_grad, const Tensor& category_weight_grad, const Tensor& category_bias_grad, const Tensor& category_logits_grad, const Tensor& readout_input, const Tensor& readout_hidden, const Tensor& category_weight);
static __global__ void category_head_forward_kernel(float* category_logits, const nv_bfloat16* readout_hidden, const nv_bfloat16* category_weight, const nv_bfloat16* category_bias, std::size_t rows, int category_count, int embedding_dim);
static __global__ void category_head_input_grad_kernel(nv_bfloat16* readout_input_grad, const float* category_logits_grad, const nv_bfloat16* readout_input, const nv_bfloat16* category_weight, std::size_t rows, int category_count, int embedding_dim);
static __global__ void category_head_weight_grad_kernel(nv_bfloat16* category_weight_grad, nv_bfloat16* category_bias_grad, const float* category_logits_grad, const nv_bfloat16* readout_hidden, std::size_t rows, int category_count, int embedding_dim);

/// Writes each row's logits: its readout_hidden times each category value's row of category_weight, added up, plus the
/// value's bias.
///
///   category_logits   {rows, categories} float: written
///   readout_hidden    {rows, embedding_dim} bfloat16
///   category_weight   {categories, embedding_dim} bfloat16
///   category_bias     bfloat16: its first categories values are read
inline void category_head_forward(const Tensor& category_logits, const Tensor& readout_hidden, const Tensor& category_weight, const Tensor& category_bias) {
  const std::size_t rows = readout_hidden.size(0);
  const std::size_t embedding_dim = readout_hidden.size(1);
  const std::size_t category_count = category_weight.size(0);
  const std::size_t logit_count = rows * category_count;
  const std::size_t logits_per_block = category_head_forward_threads_per_block / HARDWARE_THREADS_PER_WARP;
  const int blocks = static_cast<int>(CEIL_DIV(logit_count, logits_per_block));
  float* category_logits_data = category_logits.data();
  const nv_bfloat16* readout_hidden_data = readout_hidden.data_ptr<nv_bfloat16>();
  const nv_bfloat16* category_weight_data = category_weight.data_ptr<nv_bfloat16>();
  const nv_bfloat16* category_bias_data = category_bias.data_ptr<nv_bfloat16>();
  category_head_forward_kernel<<<blocks, category_head_forward_threads_per_block>>>(category_logits_data, readout_hidden_data, category_weight_data, category_bias_data, rows, static_cast<int>(category_count), static_cast<int>(embedding_dim));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Adds the logits' part of the GELU input's gradient onto readout_input_grad, which the score head wrote, and writes
/// the gradients of category_weight and category_bias over.
///
///   readout_input_grad     {rows, embedding_dim} bfloat16: added onto
///   category_weight_grad   {categories, embedding_dim} bfloat16: written
///   category_bias_grad     bfloat16: its first categories values written
///   category_logits_grad   {rows, categories} float
///   readout_input          {rows, embedding_dim} bfloat16: the GELU's input in the forward
///   readout_hidden         {rows, embedding_dim} bfloat16: the GELU's output in the forward
///   category_weight        {categories, embedding_dim} bfloat16
inline void category_head_backward(const Tensor& readout_input_grad, const Tensor& category_weight_grad, const Tensor& category_bias_grad, const Tensor& category_logits_grad, const Tensor& readout_input, const Tensor& readout_hidden, const Tensor& category_weight) {
  const std::size_t rows = readout_input.size(0);
  const std::size_t embedding_dim = readout_input.size(1);
  const std::size_t category_count = category_weight.size(0);
  nv_bfloat16* readout_input_grad_data = readout_input_grad.data_ptr<nv_bfloat16>();
  nv_bfloat16* category_weight_grad_data = category_weight_grad.data_ptr<nv_bfloat16>();
  nv_bfloat16* category_bias_grad_data = category_bias_grad.data_ptr<nv_bfloat16>();
  const float* category_logits_grad_data = category_logits_grad.data();
  const nv_bfloat16* readout_input_data = readout_input.data_ptr<nv_bfloat16>();
  const nv_bfloat16* readout_hidden_data = readout_hidden.data_ptr<nv_bfloat16>();
  const nv_bfloat16* category_weight_data = category_weight.data_ptr<nv_bfloat16>();

  const std::size_t value_count = readout_input.numel();
  const std::size_t input_grad_threads_per_block = category_head_input_grad_threads_per_block;
  const int input_grad_blocks = static_cast<int>(CEIL_DIV(value_count, input_grad_threads_per_block));
  category_head_input_grad_kernel<<<input_grad_blocks, category_head_input_grad_threads_per_block>>>(readout_input_grad_data, category_logits_grad_data, readout_input_data, category_weight_data, rows, static_cast<int>(category_count), static_cast<int>(embedding_dim));
  const cudaError_t input_grad_status = cudaGetLastError();
  cudaCheck(input_grad_status);

  // One block for each weight, and one more for each category value's bias.
  const int weight_grad_blocks = static_cast<int>(category_count * (embedding_dim + 1));
  category_head_weight_grad_kernel<<<weight_grad_blocks, category_head_weight_grad_threads_per_block>>>(category_weight_grad_data, category_bias_grad_data, category_logits_grad_data, readout_hidden_data, rows, static_cast<int>(category_count), static_cast<int>(embedding_dim));
  const cudaError_t weight_grad_status = cudaGetLastError();
  cudaCheck(weight_grad_status);
}

/// Writes one logit; one warp for each.
///
///   category_logits                   {rows, category_count}: written
///   readout_hidden                    {rows, embedding_dim}
///   category_weight                   {category_count, embedding_dim}
///   category_bias                     its first category_count values are read
///   rows, category_count, embedding_dim   the sizes
static __global__ void category_head_forward_kernel(float* category_logits, const nv_bfloat16* readout_hidden, const nv_bfloat16* category_weight, const nv_bfloat16* category_bias, std::size_t rows, int category_count, int embedding_dim) {
  const int lane = threadIdx.x % HARDWARE_THREADS_PER_WARP;
  const std::size_t logit_index = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / HARDWARE_THREADS_PER_WARP;
  // A whole warp leaves together, so the warp's sum below has every lane.
  if (logit_index >= rows * category_count) return;
  const std::size_t row = logit_index / category_count;
  const int category = static_cast<int>(logit_index % category_count);
  float sum = 0.0f;
  for (int column = lane; column < embedding_dim; column += HARDWARE_THREADS_PER_WARP) {
    const float hidden = __bfloat162float(readout_hidden[row * embedding_dim + column]);
    const float weight = __bfloat162float(category_weight[static_cast<std::size_t>(category) * embedding_dim + column]);
    sum += hidden * weight;
  }
  sum = warp_reduce_sum(sum);
  if (lane == 0) category_logits[logit_index] = sum + __bfloat162float(category_bias[category]);
}

/// Adds one value of the GELU input's gradient: the sum over the category values of category_logits_grad x
/// category_weight, times the GELU's slope at its input; one thread for each value.
///
///   readout_input_grad                {rows, embedding_dim}: added onto
///   category_logits_grad              {rows, category_count}
///   readout_input                     {rows, embedding_dim}
///   category_weight                   {category_count, embedding_dim}
///   rows, category_count, embedding_dim   the sizes
static __global__ void category_head_input_grad_kernel(nv_bfloat16* readout_input_grad, const float* category_logits_grad, const nv_bfloat16* readout_input, const nv_bfloat16* category_weight, std::size_t rows, int category_count, int embedding_dim) {
  const std::size_t value_count = rows * embedding_dim;
  const std::size_t value_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (value_index >= value_count) return;
  const std::size_t row = value_index / embedding_dim;
  const std::size_t column = value_index % embedding_dim;
  float hidden_gradient = 0.0f;
  for (int category = 0; category < category_count; ++category) {
    const float logit_gradient = category_logits_grad[row * category_count + category];
    const float weight = __bfloat162float(category_weight[static_cast<std::size_t>(category) * embedding_dim + column]);
    hidden_gradient += logit_gradient * weight;
  }
  const float slope = gelu_slope(__bfloat162float(readout_input[value_index]));
  const float score_head_part = __bfloat162float(readout_input_grad[value_index]);
  readout_input_grad[value_index] = __float2bfloat16(score_head_part + hidden_gradient * slope);
}

/// Writes one weight's gradient, the sum over the rows of category_logits_grad x readout_hidden, or one bias's, the sum
/// of category_logits_grad; one block for each weight and, after them, one for each bias.
///
///   category_weight_grad              {category_count, embedding_dim}: written
///   category_bias_grad                its first category_count values written
///   category_logits_grad              {rows, category_count}
///   readout_hidden                    {rows, embedding_dim}
///   rows, category_count, embedding_dim   the sizes
static __global__ void category_head_weight_grad_kernel(nv_bfloat16* category_weight_grad, nv_bfloat16* category_bias_grad, const float* category_logits_grad, const nv_bfloat16* readout_hidden, std::size_t rows, int category_count, int embedding_dim) {
  // Each thread takes the rows a fixed stride apart, then the block adds them up in a fixed order: the same bits every
  // run.
  const int weight_count = category_count * embedding_dim;
  const bool is_bias = static_cast<int>(blockIdx.x) >= weight_count;
  const int category = is_bias ? static_cast<int>(blockIdx.x) - weight_count : static_cast<int>(blockIdx.x) / embedding_dim;
  const int column = is_bias ? 0 : static_cast<int>(blockIdx.x) % embedding_dim;
  float sum = 0.0f;
  for (std::size_t row = threadIdx.x; row < rows; row += blockDim.x) {
    const float hidden = is_bias ? 1.0f : __bfloat162float(readout_hidden[row * embedding_dim + column]);
    sum += category_logits_grad[row * category_count + category] * hidden;
  }
  sum = block_reduce_sum(sum);
  if (threadIdx.x != 0) return;
  if (is_bias) {
    category_bias_grad[category] = __float2bfloat16(sum);
  } else {
    category_weight_grad[blockIdx.x] = __float2bfloat16(sum);
  }
}

#endif  // CATEGORY_HEAD_CUH
