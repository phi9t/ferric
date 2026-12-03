#ifndef FERRIC_CUDA_RESIDENT_TRAIN_H_
#define FERRIC_CUDA_RESIDENT_TRAIN_H_

#include <stddef.h>

#include "ferric/cuda/status.h"

#ifdef __cplusplus
extern "C" {
#endif

struct CUstream_st;

// All pointers refer to contiguous FP32 memory on the current CUDA device.
// Callers own memory, keep it alive through stream completion, and synchronize
// to observe asynchronous execution errors. A null stream uses CUDA's default.
// Entry points enqueue work without allocation, host transfer or synchronization.
// Outputs must be disjoint from inputs and from each other.

// C[m,n] = op(A)[m,k] * op(B)[k,n], row major. A transpose flag of 1
// transposes the stored matrix; 0 uses it directly. Dimensions must be positive.
// For Y=XW, use this same operation for dX=dY W^T and dW=X^T dY.
FerricCudaStatus ferric_cuda_matmul_device_f32(
    int m, int n, int k, int transpose_a, int transpose_b, const float* a,
    const float* b, float* c, struct CUstream_st* stream);

// Computes the mean squared error into a single device float and overwrites
// d_prediction with 2 * (prediction - target) / count. Count must be positive.
FerricCudaStatus ferric_cuda_mse_device_f32(
    size_t count, const float* prediction, const float* target, float* loss,
    float* d_prediction, struct CUstream_st* stream);

// In-place weights[i] -= learning_rate * gradient[i]. Count must be positive
// and the learning rate finite and nonnegative.
FerricCudaStatus ferric_cuda_sgd_device_f32(
    size_t count, float learning_rate, const float* gradient, float* weights,
    struct CUstream_st* stream);

#ifdef __cplusplus
}
#endif

#endif  // FERRIC_CUDA_RESIDENT_TRAIN_H_
