// mse_loss.cuh: the cost model's loss on its hidden numbers, and its gradient: each token's squared difference between
// the predicted score and the real value, times the token's loss scale, added up. A token's scale is its field's
// weight over the batch's count of rows that know the field, so each field's loss is a mean over those rows, and a
// token with no real value, or one that is no hidden number, has scale 0 and adds nothing.
//
//     tensor                                          type in memory   shape
//     scores, scores_grad, real_values, loss_scales   float            {settings x tokens}
//     loss                                            float            {1}
#ifndef MSE_LOSS_CUH
#define MSE_LOSS_CUH

#include <cstddef>

#include <cuda_runtime.h>

#include "../common/cuda_common.h"
#include "../common/tensor.cuh"

// One block for the whole batch, its threads across the tokens.
constexpr int mse_loss_threads_per_block = 256;

inline void mse_loss_forward_backward(const Tensor& loss, const Tensor& scores_grad, const Tensor& scores, const Tensor& real_values, const Tensor& loss_scales);
static __global__ void mse_loss_forward_backward_kernel(float* loss, float* scores_grad, const float* scores, const float* real_values, const float* loss_scales, std::size_t token_count);

/// Writes the loss and every score's gradient. The loss is written over, so it holds this loss alone.
///
///   loss          {1} float: written
///   scores_grad   {settings x tokens} float: written
///   scores        {settings x tokens} float
///   real_values   {settings x tokens} float: each hidden number's real value, normalized
///   loss_scales   {settings x tokens} float: each token's weight over its field's count, 0 at a token with no loss
inline void mse_loss_forward_backward(const Tensor& loss, const Tensor& scores_grad, const Tensor& scores, const Tensor& real_values, const Tensor& loss_scales) {
  const std::size_t token_count = scores.numel();
  float* loss_data = loss.data();
  float* scores_grad_data = scores_grad.data();
  const float* scores_data = scores.data();
  const float* real_values_data = real_values.data();
  const float* loss_scales_data = loss_scales.data();
  mse_loss_forward_backward_kernel<<<1, mse_loss_threads_per_block>>>(loss_data, scores_grad_data, scores_data, real_values_data, loss_scales_data, token_count);
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes the loss and the scores' gradients; one block for the whole batch.
///
///   loss                               {1}: written
///   scores_grad                        {token_count}: written
///   scores, real_values, loss_scales   {token_count}
///   token_count                        every setting's tokens together
static __global__ void mse_loss_forward_backward_kernel(float* loss, float* scores_grad, const float* scores, const float* real_values, const float* loss_scales, std::size_t token_count) {
  //     loss = sum of scale_i (score_i - real_value_i)²
  //     d loss / d score_i = 2 scale_i (score_i - real_value_i)
  float squared_sum = 0.0f;
  for (std::size_t token_index = threadIdx.x; token_index < token_count; token_index += blockDim.x) {
    const float loss_scale = loss_scales[token_index];
    const float difference = scores[token_index] - real_values[token_index];
    squared_sum += loss_scale * difference * difference;
    scores_grad[token_index] = 2.0f * loss_scale * difference;
  }
  squared_sum = block_reduce_sum(squared_sum);
  if (threadIdx.x == 0) loss[0] = squared_sum;
}

#endif  // MSE_LOSS_CUH
