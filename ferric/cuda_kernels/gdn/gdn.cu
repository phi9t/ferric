#include "ferric/cuda/gdn.h"

#include <cstddef>
#include <cuda_runtime.h>

#include "ferric/cuda_kernels/gdn/layout.hh"
namespace {
struct Shape {
  int T, H, K, V;
  size_t qn() const { return size_t(T) * H * K; }
  size_t vn() const { return size_t(T) * H * V; }
  size_t hn() const { return size_t(T) * H; }
  size_t sn() const { return size_t(H) * V * K; }
};
__device__ inline size_t qoffset(Shape z, int t, int h, int k) {
  return (size_t(t) * z.H + h) * z.K + k;
}
__device__ inline size_t voffset(Shape z, int t, int h, int v) {
  return (size_t(t) * z.H + h) * z.V + v;
}
__device__ inline size_t soffset(Shape z, int t, int h, int v, int k) {
  return ((size_t(t) * z.H + h) * z.V + v) * z.K + k;
}
template <bool W>
__device__ float sumwarp(float x) {
  if constexpr (W) {
    for (int d = 16; d; d >>= 1)
      x += __shfl_down_sync(0xffffffff, x, d);
    x = __shfl_sync(0xffffffff, x, 0);
  }
  return x;
}
template <bool W>
__global__ void forward(Shape z, const float* q, const float* k, const float* v, const float* b,
                        const float* g, float* tape, float* y) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  int col = W ? id / 32 : id, lane = W ? id % 32 : 0, stride = W ? 32 : 1;
  if (col >= z.H * z.V)
    return;
  int h = col / z.V, vi = col % z.V;
  for (int t = 0; t < z.T; ++t) {
    float dv = expf(g[t * z.H + h]), beta = b[t * z.H + h], mem = 0;
    for (int j = lane; j < z.K; j += stride)
      mem += tape[soffset(z, t, h, vi, j)] * dv * k[qoffset(z, t, h, j)];
    mem = sumwarp<W>(mem);
    float delta = (v[voffset(z, t, h, vi)] - mem) * beta, acc = 0;
    for (int j = lane; j < z.K; j += stride) {
      float s = tape[soffset(z, t, h, vi, j)] * dv + k[qoffset(z, t, h, j)] * delta;
      tape[soffset(z, t + 1, h, vi, j)] = s;
      acc += s * q[qoffset(z, t, h, j)];
    }
    acc = sumwarp<W>(acc);
    if (!lane)
      y[voffset(z, t, h, vi)] = acc;
  }
}
template <bool W>
__global__ void reverse(Shape z, const float* q, const float* k, const float* v, const float* b,
                        const float* g, const float* tape, const float* dy, float* ds, float* pq,
                        float* pk, float* dv, float* pb, float* pg) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  int col = W ? id / 32 : id, lane = W ? id % 32 : 0, stride = W ? 32 : 1;
  if (col >= z.H * z.V)
    return;
  int h = col / z.V, vi = col % z.V;
  for (int t = z.T - 1; t >= 0; --t) {
    const float decay = expf(g[t * z.H + h]), beta = b[t * z.H + h], dyt = dy[voffset(z, t, h, vi)];
    float mem = 0, dd = 0;
    for (int j = lane; j < z.K; j += stride) {
      auto ix = qoffset(z, t, h, j), sx = soffset(z, 0, h, vi, j);
      float old = tape[soffset(z, t, h, vi, j)];
      mem += old * decay * k[ix];
      pq[soffset(z, t, h, vi, j)] = tape[soffset(z, t + 1, h, vi, j)] * dyt;
      float total = ds[sx] + q[ix] * dyt;
      ds[sx] = total;
      dd += total * k[ix];
    }
    mem = sumwarp<W>(mem);
    dd = sumwarp<W>(dd);
    float delta = (v[voffset(z, t, h, vi)] - mem) * beta, dm = -dd * beta, dg = 0;
    if (!lane) {
      dv[voffset(z, t, h, vi)] = -dm;
      pb[voffset(z, t, h, vi)] = dd * (v[voffset(z, t, h, vi)] - mem);
    }
    for (int j = lane; j < z.K; j += stride) {
      auto ix = qoffset(z, t, h, j), sx = soffset(z, 0, h, vi, j);
      float old = tape[soffset(z, t, h, vi, j)], total = ds[sx];
      pk[soffset(z, t, h, vi, j)] = total * delta + old * decay * dm;
      float d = total + k[ix] * dm;
      dg += d * old * decay;
      ds[sx] = d * decay;
    }
    dg = sumwarp<W>(dg);
    if (!lane)
      pg[voffset(z, t, h, vi)] = dg;
  }
}
__global__ void reduce_qk(Shape z, const float* pq, const float* pk, float* dq, float* dk) {
  size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= size_t(z.T) * z.H * z.K)
    return;
  int t = id / (z.H * z.K), h = (id / z.K) % z.H, k = id % z.K;
  float a = 0, b = 0;
  for (int v = 0; v < z.V; ++v) {
    a += pq[soffset(z, t, h, v, k)];
    b += pk[soffset(z, t, h, v, k)];
  }
  dq[id] = a;
  dk[id] = b;
}
__global__ void reduce_scalar(Shape z, const float* pb, const float* pg, float* db, float* dg) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= z.T * z.H)
    return;
  float a = 0, b = 0;
  for (int v = 0; v < z.V; ++v) {
    a += pb[size_t(id) * z.V + v];
    b += pg[size_t(id) * z.V + v];
  }
  db[id] = a;
  dg[id] = b;
}

Shape Convert(FerricGdnShape z) {
  return {z.tokens, z.heads, z.key_dim, z.value_dim};
}
FerricCudaStatus Status(cudaError_t e) {
  return e == cudaSuccess ? FERRIC_CUDA_OK : FERRIC_CUDA_ERR_DEVICE;
}
}  // namespace

extern "C" FerricCudaStatus ferric_gdn_layout(FerricGdnShape z, FerricGdnLayout* out) {
  if (!out || !ferric::cuda_kernels::GdnLayout(z, *out))
    return FERRIC_CUDA_ERR_INVALID_ARG;
  return FERRIC_CUDA_OK;
}
extern "C" FerricCudaStatus ferric_gdn_forward(FerricGdnShape shape, const float* q, const float* k,
                                               const float* v, const float* b, const float* g,
                                               const float* s0, float* tape, size_t tape_n,
                                               float* y, void* stream) {
  FerricGdnLayout layout{};
  if (ferric_gdn_layout(shape, &layout) != FERRIC_CUDA_OK || tape_n < layout.tape || !q || !k ||
      !v || !b || !g || !s0 || !tape || !y)
    return FERRIC_CUDA_ERR_INVALID_ARG;
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  auto z = Convert(shape);
  auto e = cudaMemcpyAsync(tape, s0, layout.state * sizeof(float), cudaMemcpyDeviceToDevice,
                           cuda_stream);
  if (e != cudaSuccess)
    return Status(e);
  int threads = z.H * z.V * 32;
  forward<true><<<(threads + 127) / 128, 128, 0, cuda_stream>>>(z, q, k, v, b, g, tape, y);
  return Status(cudaGetLastError());
}
extern "C" FerricCudaStatus ferric_gdn_backward(
    FerricGdnShape shape, const float* q, const float* k, const float* v, const float* b,
    const float* g, const float* tape, size_t tape_n, const float* dy, const float* ds_final,
    float* ds_initial, float* pq, float* pk, size_t pq_n, float* pb, float* pg, size_t ps_n,
    float* dq, float* dk, float* dv, float* db, float* dg, void* stream) {
  FerricGdnLayout layout{};
  if (ferric_gdn_layout(shape, &layout) != FERRIC_CUDA_OK || tape_n < layout.tape ||
      pq_n < layout.partial_qk || ps_n < layout.partial_scalar || !q || !k || !v || !b || !g ||
      !tape || !dy || !ds_final || !ds_initial || !pq || !pk || !pb || !pg || !dq || !dk || !dv ||
      !db || !dg)
    return FERRIC_CUDA_ERR_INVALID_ARG;
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  auto z = Convert(shape);
  auto e = cudaMemcpyAsync(ds_initial, ds_final, layout.state * sizeof(float),
                           cudaMemcpyDeviceToDevice, cuda_stream);
  if (e != cudaSuccess)
    return Status(e);
  int threads = z.H * z.V * 32;
  reverse<true><<<(threads + 127) / 128, 128, 0, cuda_stream>>>(z, q, k, v, b, g, tape, dy,
                                                                ds_initial, pq, pk, dv, pb, pg);
  if ((e = cudaGetLastError()) != cudaSuccess)
    return Status(e);
  reduce_qk<<<(layout.qk + 127) / 128, 128, 0, cuda_stream>>>(z, pq, pk, dq, dk);
  if ((e = cudaGetLastError()) != cudaSuccess)
    return Status(e);
  reduce_scalar<<<(layout.scalar + 127) / 128, 128, 0, cuda_stream>>>(z, pb, pg, db, dg);
  return Status(cudaGetLastError());
}
