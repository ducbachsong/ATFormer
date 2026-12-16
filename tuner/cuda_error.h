// cuda_error.h: turns a failed CUDA runtime call into the tuner's error, with CUDA's own words for why. The programs
// and headers that call CUDA from the CPU use it, so every CUDA failure reads the same way.
#ifndef TUNER_CUDA_ERROR_H
#define TUNER_CUDA_ERROR_H

#include <cuda_runtime.h>

#include "structures/Error.h"

namespace tuner {

/// Throws when a CUDA call failed, with CUDA's own words for why.
///
///   cuda_result   what the call returned
///   call_name     the call, named in the error
inline void check_cuda(cudaError_t cuda_result, const char* call_name) {
  if (cuda_result == cudaSuccess) return;
  const char* error_text = cudaGetErrorString(cuda_result);
  throw Error(error_message::cuda_failed, call_name, error_text);
}

}  // namespace tuner

#endif  // TUNER_CUDA_ERROR_H
