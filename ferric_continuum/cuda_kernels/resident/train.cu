#include "ferric_continuum/cuda_kernels/resident/train.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include "ferric_continuum/cuda_kernels/common/cuda_check.hh"

namespace {

constexpr unsigned int kThreads = 256;

// A bounded 1D grid works for rectangular matrices, including tall batches.
unsigned int BlocksFor(size_t count) {
  return static_cast<unsigned int>(
      std::min<size_t>(4096, 1 + (count - 1) / kThreads));
}

bool ValidCount(size_t count) {
  return count > 0 && count <= std::numeric_limits<size_t>::max() / sizeof(float);
}

__global__ void Matmul(size_t m, size_t n, size_t k, bool transpose_a,
                       bool transpose_b, const float* a, const float* b, float* c) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m * n;
       i += gridDim.x * blockDim.x) {
    const size_t row = i / n;
    const size_t col = i % n;
    float value = 0.0f;
    for (size_t j = 0; j < k; ++j) {
      value += a[transpose_a ? j * m + row : row * k + j] *
               b[transpose_b ? col * k + j : j * n + col];
    }
    c[i] = value;
  }
}

// One block makes reduction order deterministic and needs no scratch buffer.
// Intended as a small-batch correctness baseline.
__global__ void MeanSquaredError(size_t count, const float* prediction,
                                 const float* target, float* loss, float* gradient) {
  __shared__ float partial[kThreads];
  const float inverse_count = 1.0f / static_cast<float>(count);
  float sum = 0.0f;
  for (size_t i = threadIdx.x; i < count; i += kThreads) {
    const float error = prediction[i] - target[i];
    gradient[i] = (2.0f * inverse_count) * error;
    sum += error * error;
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) *loss = partial[0] * inverse_count;
}

__global__ void Sgd(size_t count, float rate, const float* gradient, float* weights) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    weights[i] -= rate * gradient[i];
  }
}

}  // namespace

extern "C" FerricCudaStatus ferric_cuda_matmul_device_f32(
    int m, int n, int k, int transpose_a, int transpose_b, const float* a,
    const float* b, float* c, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0 || (transpose_a != 0 && transpose_a != 1) ||
      (transpose_b != 0 && transpose_b != 1) || !a || !b || !c) {
    return FERRIC_CUDA_ERR_INVALID_ARG;
  }
  const size_t count = static_cast<size_t>(m) * n;
  Matmul<<<BlocksFor(count), kThreads, 0, stream>>>(m, n, k, transpose_a, transpose_b, a, b, c);
  FERRIC_CUDA_CHECK(cudaGetLastError());
  return FERRIC_CUDA_OK;
}

extern "C" FerricCudaStatus ferric_cuda_mse_device_f32(
    size_t count, const float* prediction, const float* target, float* loss,
    float* d_prediction, cudaStream_t stream) {
  if (!ValidCount(count) || !prediction || !target || !loss || !d_prediction) {
    return FERRIC_CUDA_ERR_INVALID_ARG;
  }
  MeanSquaredError<<<1, kThreads, 0, stream>>>(count, prediction, target, loss, d_prediction);
  FERRIC_CUDA_CHECK(cudaGetLastError());
  return FERRIC_CUDA_OK;
}

extern "C" FerricCudaStatus ferric_cuda_sgd_device_f32(
    size_t count, float learning_rate, const float* gradient, float* weights, cudaStream_t stream) {
  if (!ValidCount(count) || !std::isfinite(learning_rate) || learning_rate < 0.0f ||
      !gradient || !weights) {
    return FERRIC_CUDA_ERR_INVALID_ARG;
  }
  Sgd<<<BlocksFor(count), kThreads, 0, stream>>>(count, learning_rate, gradient, weights);
  FERRIC_CUDA_CHECK(cudaGetLastError());
  return FERRIC_CUDA_OK;
}
