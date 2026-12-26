#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

// Contiguous, disjoint BF16 tensors. Both launches are asynchronous.
// Retain gate and up for backward. No auxiliary activation is saved.
namespace ferric::swiglu {
using BF = __nv_bfloat16;
enum class Variant { standard, clip, softcap };

namespace detail {
constexpr int threads = 256;
inline int blocks(int n) { return 1 + (n - 1) / threads; }

template <typename T, int N>
struct alignas(sizeof(T) * N) Pack {
  T v[N];
};

template <int N, typename T>
__device__ __forceinline__ Pack<T, N> load(const T* p, int i) {
  return reinterpret_cast<const Pack<T, N>*>(p)[i];
}

template <typename T, int N>
__device__ __forceinline__ void store(T* p, int i, Pack<T, N> x) {
  reinterpret_cast<Pack<T, N>*>(p)[i] = x;
}

template <typename... Ptrs>
inline bool vectorizable(int n, Ptrs... p) {
  return n % 4 == 0 && ((reinterpret_cast<std::uintptr_t>(p) | ...) & 7) == 0;
}

struct Term {
  float value, slope;
};

// Differentiating tanh as (1 - tanh^2) loses most of the significant
// digits in saturated lanes. Reuse the symmetric exponential instead.
template <int Scale>
__device__ __forceinline__ Term capped(float x) {
  const float z = x / Scale;
  const float k = expf(-2.f * fabsf(z));
  const float inv = 1.f / (1.f + k);
  return {Scale * tanhf(z), 4.f * k * inv * inv};
}

template <Variant V>
__device__ __forceinline__ Term gate_term(float x) {
  if constexpr (V == Variant::softcap) {
    // The sigmoid receives the original, uncapped gate.
    const float k = expf(-fabsf(x));
    const float inv = 1.f / (1.f + k);
    const float s = x >= 0.f ? inv : k * inv;
    auto cap = capped<4>(x);
    return {cap.value * s, cap.slope * s + cap.value * k * inv * inv};
  } else {
    const float z = V == Variant::clip ? fminf(x, 10.f) : x;
    const float s = 1.f / (1.f + expf(-z));
    const float slope = s * (1.f + z * (1.f - s));
    return {z * s, V == Variant::clip && x > 10.f ? 0.f : slope};
  }
}

template <Variant V>
__device__ __forceinline__ Term up_term(float x) {
  if constexpr (V == Variant::softcap) return capped<25>(x);
  if constexpr (V == Variant::clip)
    return {fminf(10.f, fmaxf(-10.f, x)), fabsf(x) <= 10.f ? 1.f : 0.f};
  return {x, 1.f};
}

template <int N, Variant V>
__global__ void forward_kernel(const BF* gate, const BF* up, BF* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n / N) return;
  auto g = load<N>(gate, i);
  auto u = load<N>(up, i);
  Pack<BF, N> out;
#pragma unroll
  for (int j = 0; j < N; ++j) {
    auto a = gate_term<V>(__bfloat162float(g.v[j]));
    auto b = up_term<V>(__bfloat162float(u.v[j]));
    out.v[j] = __float2bfloat16_rn(a.value * b.value);
  }
  store(y, i, out);
}

template <int N, Variant V>
__global__ void backward_kernel(const BF* gate, const BF* up, const BF* dy,
                                BF* dg, BF* du, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n / N) return;
  auto g = load<N>(gate, i);
  auto u = load<N>(up, i);
  auto d = load<N>(dy, i);
  Pack<BF, N> grad_g, grad_u;
#pragma unroll
  for (int j = 0; j < N; ++j) {
    auto a = gate_term<V>(__bfloat162float(g.v[j]));
    auto b = up_term<V>(__bfloat162float(u.v[j]));
    float h = __bfloat162float(d.v[j]);
    grad_g.v[j] = __float2bfloat16_rn(h * b.value * a.slope);
    grad_u.v[j] = __float2bfloat16_rn(h * a.value * b.slope);
  }
  store(dg, i, grad_g);
  store(du, i, grad_u);
}
}  // namespace detail

template <Variant V = Variant::standard>
inline void forward(const BF* gate, const BF* up, BF* y, int n, cudaStream_t stream) {
  using namespace detail;
  if (n == 0) return;
  if (vectorizable(n, gate, up, y))
    forward_kernel<4, V><<<blocks(n / 4), threads, 0, stream>>>(gate, up, y, n);
  else
    forward_kernel<1, V><<<blocks(n), threads, 0, stream>>>(gate, up, y, n);
}

template <Variant V = Variant::standard>
inline void backward(const BF* gate, const BF* up, const BF* dy, BF* dg, BF* du,
                     int n, cudaStream_t stream) {
  using namespace detail;
  if (n == 0) return;
  if (vectorizable(n, gate, up, dy, dg, du))
    backward_kernel<4, V><<<blocks(n / 4), threads, 0, stream>>>(gate, up, dy, dg, du, n);
  else
    backward_kernel<1, V><<<blocks(n), threads, 0, stream>>>(gate, up, dy, dg, du, n);
}
}  // namespace ferric::swiglu
