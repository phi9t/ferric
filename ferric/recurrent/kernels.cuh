// The same arithmetic is compiled for the CPU reference and CUDA kernels.
// One CTA per rank. The tiny fixed shapes deliberately favor an auditable VJP.
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#define KERNEL extern "C" __global__
#else
#include <cmath>
#define FN inline
#define KERNEL inline
#endif

namespace recurrent {
constexpr int width = 4, tokens = 4, visits = 2, classes = 5;
enum Offset { Q = 0, K = 16, V = 32, O = 48, R = 64, E = 72, C = 104, weights = 124 };
constexpr int words = 2 + weights;
using Rows = float[tokens][width];

struct Visit {
  Rows a, q, k, v, mixed, h, z, expert;
  float p[tokens][tokens], g[tokens][2];
  float a_scale[tokens], z_scale[tokens];
};
struct State {
  float w[weights];
  float local[words], global[words];
  int routes[visits][tokens];
  Rows x[visits + 1], dx[visits + 1];
  Visit tape[visits];
};

FN void linear(const float* x, const float* w, float* y, int out = width) {
  for (int j = 0; j < out; ++j) {
    float sum = 0;
    for (int i = 0; i < width; ++i) sum += x[i] * w[i * out + j];
    y[j] = sum;
  }
}

// Both adjoints accumulate because projections share inputs and visits share weights.
FN void linear_vjp(const float* x, const float* w, const float* dy,
                   float* dx, float* dw, int out = width) {
  for (int i = 0; i < width; ++i) {
    for (int j = 0; j < out; ++j) {
      dx[i] += dy[j] * w[i * out + j];
      dw[i * out + j] += x[i] * dy[j];
    }
  }
}

FN float dot(const float* a, const float* b, int n = width) {
  float sum = 0;
  for (int i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

FN float rms(const float* x, float* y) {
  const float scale = 1.0f / sqrtf(dot(x, x) / width + 1.0e-5f);
  for (int i = 0; i < width; ++i) y[i] = x[i] * scale;
  return scale;
}

FN void rms_vjp(const float* y, float scale, const float* dy, float* dx) {
  const float mean = dot(y, dy) / width;
  for (int i = 0; i < width; ++i) dx[i] += scale * (dy[i] - mean * y[i]);
}

// Replace logits with probabilities and return the log normalizer.
FN float softmax(float* a, int n) {
  float peak = a[0];
  for (int i = 1; i < n; ++i) peak = fmaxf(peak, a[i]);
  float sum = 0;
  for (int i = 0; i < n; ++i) {
    a[i] = expf(a[i] - peak);
    sum += a[i];
  }
  for (int i = 0; i < n; ++i) a[i] /= sum;
  return peak + logf(sum);
}

FN void softmax_vjp(const float* p, float* dp, int n) {
  const float mean = dot(p, dp, n);
  for (int i = 0; i < n; ++i) dp[i] = p[i] * (dp[i] - mean);
}

KERNEL void moe_forward(State* s, int t) {
  Visit& f = s->tape[t];
  const auto& x = s->x[t];
  const float* w = s->w;
  for (int i = 0; i < tokens; ++i) {
    f.a_scale[i] = rms(x[i], f.a[i]);
    linear(f.a[i], w + Q, f.q[i]);
    linear(f.a[i], w + K, f.k[i]);
    linear(f.a[i], w + V, f.v[i]);
  }
  for (int i = 0; i < tokens; ++i) {
    // Exclusively materialize the prefix. Masked locations have exactly zero mass.
    for (int j = 0; j <= i; ++j) f.p[i][j] = 0.5f * dot(f.q[i], f.k[j]);
    softmax(f.p[i], i + 1);
    for (int d = 0; d < width; ++d) {
      f.mixed[i][d] = 0;
      for (int j = 0; j <= i; ++j) f.mixed[i][d] += f.p[i][j] * f.v[j][d];
    }
    linear(f.mixed[i], w + O, f.h[i]);
    for (int d = 0; d < width; ++d) f.h[i][d] += x[i][d];
    f.z_scale[i] = rms(f.h[i], f.z[i]);
    linear(f.z[i], w + R, f.g[i], 2);
    softmax(f.g[i], 2);
    const int k = f.g[i][1] > f.g[i][0];
    s->routes[t][i] = k;
    linear(f.z[i], w + E + k * width * width, f.expert[i]);
    for (int d = 0; d < width; ++d) {
      f.expert[i][d] = tanhf(f.expert[i][d]);
      s->x[t + 1][i][d] = f.h[i][d] + f.g[i][k] * f.expert[i][d];
    }
  }
}

KERNEL void moe_cross_entropy(State* s, int rank) {
  for (int i = 0; i < words; ++i) s->local[i] = 0;
  for (int i = 0; i < tokens; ++i) {
    float* dx = s->dx[visits][i];
    for (int d = 0; d < width; ++d) dx[d] = 0;
    if (rank == 0 && i == 3) continue;
    const int label = (i + 2 * rank + 1) % classes;
    const float* x = s->x[visits][i];
    float logits[classes];
    linear(x, s->w + C, logits, classes);
    const float chosen = logits[label];
    s->local[0] += softmax(logits, classes) - chosen;
    s->local[1] += 1;
    logits[label] -= 1;
    linear_vjp(x, s->w + C, logits, dx, s->local + 2 + C, classes);
  }
}

KERNEL void moe_backward(State* s, int t) {
  const Visit& f = s->tape[t];
  const float* w = s->w;
  float* dw = s->local + 2;
  Rows dq{}, dk{}, dv{};
  for (int i = 0; i < tokens; ++i) {
    const float* dy = s->dx[t + 1][i];
    float* dx = s->dx[t][i];
    float dz[width]{}, dh[width], du[width], dg[2]{};
    const int k = s->routes[t][i];
    const int offset = E + k * width * width;
    // The selected gate remains differentiable. Its integer choice is fixed.
    dg[k] = dot(dy, f.expert[i]);
    softmax_vjp(f.g[i], dg, 2);
    linear_vjp(f.z[i], w + R, dg, dz, dw + R, 2);
    for (int d = 0; d < width; ++d) {
      dh[d] = dy[d];
      const float y = f.expert[i][d];
      du[d] = dy[d] * f.g[i][k] * (1 - y * y);
    }
    linear_vjp(f.z[i], w + offset, du, dz, dw + offset);
    rms_vjp(f.z[i], f.z_scale[i], dz, dh);
    float dm[width]{}, dp[tokens]{};
    for (int d = 0; d < width; ++d) dx[d] = dh[d];
    linear_vjp(f.mixed[i], w + O, dh, dm, dw + O);
    for (int j = 0; j <= i; ++j) {
      dp[j] = dot(dm, f.v[j]);
      for (int d = 0; d < width; ++d) dv[j][d] += f.p[i][j] * dm[d];
    }
    softmax_vjp(f.p[i], dp, i + 1);
    for (int j = 0; j <= i; ++j) {
      for (int d = 0; d < width; ++d) {
        dq[i][d] += 0.5f * dp[j] * f.k[j][d];
        dk[j][d] += 0.5f * dp[j] * f.q[i][d];
      }
    }
  }
  for (int i = 0; i < tokens; ++i) {
    float da[width]{};
    linear_vjp(f.a[i], w + Q, dq[i], da, dw + Q);
    linear_vjp(f.a[i], w + K, dk[i], da, dw + K);
    linear_vjp(f.a[i], w + V, dv[i], da, dw + V);
    rms_vjp(f.a[i], f.a_scale[i], da, s->dx[t][i]);
  }
}

KERNEL void moe_sgd(State* s, int) {
  if (s->global[1] != 7) return;
#ifdef __CUDACC__
  const int i = threadIdx.x;
  if (i == 0) s->global[0] /= s->global[1];
  if (i < weights) {
#else
  s->global[0] /= s->global[1];
  for (int i = 0; i < weights; ++i) {
#endif
    s->global[2 + i] /= s->global[1];
    s->w[i] -= s->global[2 + i] / 16;
  }
}
}  // namespace recurrent
#undef KERNEL
#undef FN
