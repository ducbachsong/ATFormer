// token_embedding.cuh: the cost model's first step and its backward. The forward writes each setting's tokens: the
// embedding table's row for each of its token ids. A token that is a number, such as a size, has one token id whatever
// its value, and its value, normalized to about -1 to 1, is added to its row times a learned row of its own in
// value_weight. Every value of the number goes through the same two rows, so a value the model never trained on still
// lands between the values beside it. The backward adds the tokens' gradients back up into the table's rows and
// value_weight's rows.
//
//     tensor                                 type in memory   shape
//     token_ids                              int              {settings, tokens}
//     token_values                           float            {settings, tokens}
//     embedding_table, its gradient          bfloat16         {vocab_size, embedding_dim}
//     value_weight, its gradient             bfloat16         {vocab_size, embedding_dim}
//     tokens, tokens_grad                    bfloat16         {settings, tokens, embedding_dim}
#ifndef TOKEN_EMBEDDING_CUH
#define TOKEN_EMBEDDING_CUH

#include <cstddef>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../common/cuda_common.h"
#include "../common/tensor.cuh"

// The forward's block size: one thread for each value of the tokens.
constexpr int token_embedding_forward_threads_per_block = 256;
// The backward's block size: one block for each row, its threads across the row's values.
constexpr int token_embedding_backward_threads_per_block = 128;

inline void token_embedding_forward(const Tensor& tokens, const Tensor& token_ids, const Tensor& token_values, const Tensor& embedding_table, const Tensor& value_weight);
inline void token_embedding_backward(const Tensor& embedding_table_grad, const Tensor& value_weight_grad, const Tensor& tokens_grad, const Tensor& token_ids, const Tensor& token_values);
static __global__ void token_embedding_forward_kernel(nv_bfloat16* tokens, const int* token_ids, const float* token_values, const nv_bfloat16* embedding_table, const nv_bfloat16* value_weight, std::size_t token_count, int embedding_dim);
static __global__ void token_embedding_backward_kernel(nv_bfloat16* embedding_table_grad, nv_bfloat16* value_weight_grad, const nv_bfloat16* tokens_grad, const int* token_ids, const float* token_values, std::size_t token_count, int embedding_dim);

/// Writes each setting's tokens: the table's row for each of its token ids, in the row's order, plus the token's value
/// times its row of value_weight.
///
///   tokens            {settings, tokens, embedding_dim} bfloat16: written
///   token_ids         {settings, tokens} int
///   token_values      {settings, tokens} float: a number's normalized value, 0 for a token whose id says it all
///   embedding_table   {vocab_size, embedding_dim} bfloat16
///   value_weight      {vocab_size, embedding_dim} bfloat16
inline void token_embedding_forward(const Tensor& tokens, const Tensor& token_ids, const Tensor& token_values, const Tensor& embedding_table, const Tensor& value_weight) {
  const std::size_t token_count = token_ids.numel();
  const std::size_t embedding_dim = embedding_table.size(1);
  const std::size_t value_count = tokens.numel();
  const std::size_t threads_per_block = token_embedding_forward_threads_per_block;
  const int blocks = static_cast<int>(CEIL_DIV(value_count, threads_per_block));
  nv_bfloat16* tokens_data = tokens.data_ptr<nv_bfloat16>();
  const int* token_ids_data = token_ids.data_ptr<int>();
  const float* token_values_data = token_values.data();
  const nv_bfloat16* embedding_table_data = embedding_table.data_ptr<nv_bfloat16>();
  const nv_bfloat16* value_weight_data = value_weight.data_ptr<nv_bfloat16>();
  token_embedding_forward_kernel<<<blocks, token_embedding_forward_threads_per_block>>>(tokens_data, token_ids_data, token_values_data, embedding_table_data, value_weight_data, token_count, static_cast<int>(embedding_dim));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes the gradients of the table and value_weight from the tokens' gradients: each table row's is the sum of the
/// gradients of every token that copied it, and each value_weight row's the same sum with each token's gradient times
/// its value. The gradients are written over, not added onto.
///
///   embedding_table_grad   {vocab_size, embedding_dim} bfloat16: written
///   value_weight_grad      {vocab_size, embedding_dim} bfloat16: written
///   tokens_grad            {settings, tokens, embedding_dim} bfloat16
///   token_ids              {settings, tokens} int: the forward's
///   token_values           {settings, tokens} float: the forward's
inline void token_embedding_backward(const Tensor& embedding_table_grad, const Tensor& value_weight_grad, const Tensor& tokens_grad, const Tensor& token_ids, const Tensor& token_values) {
  const std::size_t token_count = token_ids.numel();
  const std::size_t vocab_size = embedding_table_grad.size(0);
  const std::size_t embedding_dim = embedding_table_grad.size(1);
  // One block for each row of the table.
  const int blocks = static_cast<int>(vocab_size);
  nv_bfloat16* embedding_table_grad_data = embedding_table_grad.data_ptr<nv_bfloat16>();
  nv_bfloat16* value_weight_grad_data = value_weight_grad.data_ptr<nv_bfloat16>();
  const nv_bfloat16* tokens_grad_data = tokens_grad.data_ptr<nv_bfloat16>();
  const int* token_ids_data = token_ids.data_ptr<int>();
  const float* token_values_data = token_values.data();
  token_embedding_backward_kernel<<<blocks, token_embedding_backward_threads_per_block>>>(embedding_table_grad_data, value_weight_grad_data, tokens_grad_data, token_ids_data, token_values_data, token_count, static_cast<int>(embedding_dim));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes one value of the tokens: from the table plus the token's value times its row of value_weight; one thread for
/// each value.
///
///   tokens            {token_count, embedding_dim}: written
///   token_ids         {token_count}
///   token_values      {token_count}
///   embedding_table   {vocab_size, embedding_dim}
///   value_weight      {vocab_size, embedding_dim}
///   token_count       every setting's tokens together
///   embedding_dim     the size of a row
static __global__ void token_embedding_forward_kernel(nv_bfloat16* tokens, const int* token_ids, const float* token_values, const nv_bfloat16* embedding_table, const nv_bfloat16* value_weight, std::size_t token_count, int embedding_dim) {
  const std::size_t value_count = token_count * embedding_dim;
  const std::size_t value_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (value_index >= value_count) return;
  const int column = static_cast<int>(value_index % embedding_dim);
  const std::size_t token_index = value_index / embedding_dim;
  // No two tokens of a row share a token id, so the id already says which field the token is: the tokens need no
  // position.
  const int token_id = token_ids[token_index];
  const std::size_t row_index = static_cast<std::size_t>(token_id) * embedding_dim + column;
  const float table_value = __bfloat162float(embedding_table[row_index]);
  const float weight = __bfloat162float(value_weight[row_index]);
  // A token whose id says it all has value 0, so it is its table row alone.
  const float token_value = token_values[token_index];
  tokens[value_index] = __float2bfloat16(table_value + token_value * weight);
}

/// Adds up one row's gradients: a row of the table and the same row of value_weight; one block for each.
///
///   embedding_table_grad   {vocab_size, embedding_dim}: written
///   value_weight_grad      {vocab_size, embedding_dim}: written
///   tokens_grad            {token_count, embedding_dim}
///   token_ids              {token_count}
///   token_values           {token_count}
///   token_count            every setting's tokens together
///   embedding_dim          the size of a row
static __global__ void token_embedding_backward_kernel(nv_bfloat16* embedding_table_grad, nv_bfloat16* value_weight_grad, const nv_bfloat16* tokens_grad, const int* token_ids, const float* token_values, std::size_t token_count, int embedding_dim) {
  // Each thread adds up its values over the tokens in a fixed order, with no atomics, so the same tokens give the same
  // gradient to the last bit.
  const int row = blockIdx.x;
  for (int column = threadIdx.x; column < embedding_dim; column += blockDim.x) {
    float gradient_sum = 0.0f;
    float value_gradient_sum = 0.0f;
    for (std::size_t token_index = 0; token_index < token_count; ++token_index) {
      const int token_id = token_ids[token_index];
      if (token_id != row) continue;
      const std::size_t value_index = token_index * embedding_dim + column;
      const float token_gradient = __bfloat162float(tokens_grad[value_index]);
      const float token_value = token_values[token_index];
      gradient_sum += token_gradient;
      value_gradient_sum += token_gradient * token_value;
    }
    const std::size_t row_index = static_cast<std::size_t>(row) * embedding_dim + column;
    embedding_table_grad[row_index] = __float2bfloat16(gradient_sum);
    value_weight_grad[row_index] = __float2bfloat16(value_gradient_sum);
  }
}

#endif  // TOKEN_EMBEDDING_CUH
