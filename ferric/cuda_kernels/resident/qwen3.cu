// Device-only FP32 Qwen3 operations. Shapes are checked by the Rust owner.
// Each kernel has one writer per output element. Leaf gradients accumulate in
// launch order, including the embedding shared by the input and language head.
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int threads = 128;
int blocks(int n) {
  return 1 + (n - 1) / threads;
}
// An unsigned index protects the last partially occupied block at INT_MAX.
__device__ unsigned index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

__global__ void gather(int n, int d, const int* ids, const float* table, float* y) {
  unsigned i = index();
  if (i < n)
    y[i] = table[ids[i / d] * d + i % d];
}

__global__ void gather_grad(int vocab, int d, int time, const int* ids, const float* dy,
                            float* dtable) {
  unsigned i = index();
  if (i >= vocab * d)
    return;
  float sum = 0;
  for (int t = 0; t < time; ++t)
    if (ids[t] == i / d)
      sum += dy[t * d + i % d];
  dtable[i] += sum;
}

// Row-major C = op(A) op(B), including the three orientations of a linear VJP.
__global__ void matmul(int m, int n, int k, bool ta, bool tb, bool add, const float* a,
                       const float* b, float* c) {
  unsigned i = index();
  if (i >= m * n)
    return;
  int row = i / n, col = i % n;
  float sum = 0;
  for (int j = 0; j < k; ++j)
    sum += a[ta ? j * m + row : row * k + j] * b[tb ? col * k + j : j * n + col];
  c[i] = add ? c[i] + sum : sum;
}

__global__ void residual(int n, const float* x, const float* y, float* z) {
  unsigned i = index();
  if (i < n)
    z[i] = x[i] + y[i];
}

__global__ void rms(int rows, int d, const float* x, const float* scale, float* inverse, float* y) {
  unsigned row = index();
  if (row >= rows)
    return;
  float squares = 0;
  for (int j = 0; j < d; ++j)
    squares += x[row * d + j] * x[row * d + j];
  float r = 1.f / sqrtf(squares / d + 1e-6f);
  inverse[row] = r;
  for (int j = 0; j < d; ++j)
    y[row * d + j] = x[row * d + j] * r * scale[j];
}

__global__ void rms_input_grad(int rows, int d, const float* x, const float* g, const float* r,
                               const float* dy, float* dx) {
  unsigned row = index();
  if (row >= rows)
    return;
  float dot = 0;
  for (int j = 0; j < d; ++j)
    dot += dy[row * d + j] * g[j] * x[row * d + j];
  float correction = r[row] * r[row] * dot / d;
  for (int j = 0; j < d; ++j)
    dx[row * d + j] = r[row] * (dy[row * d + j] * g[j] - x[row * d + j] * correction);
}

__global__ void rms_scale_grad(int rows, int d, const float* x, const float* r, const float* dy,
                               float* dg) {
  unsigned j = index();
  if (j >= d)
    return;
  float sum = 0;
  for (int row = 0; row < rows; ++row)
    sum += dy[row * d + j] * x[row * d + j] * r[row];
  dg[j] += sum;
}

__global__ void rotate(int pairs, int heads, int d, int start, float base, int inverse,
                       const float* x, float* y) {
  unsigned i = index();
  if (i >= pairs)
    return;
  int pair = i % (d / 2);
  int pos = start + i / (heads * (d / 2));
  float angle = pos * powf(base, -2.f * pair / d);
  float s = sinf(angle) * (inverse ? -1.f : 1.f), c = cosf(angle);
  y[2 * i] = c * x[2 * i] - s * x[2 * i + 1];
  y[2 * i + 1] = s * x[2 * i] + c * x[2 * i + 1];
}

// Rows are (query token, query head); K,V have kv_heads per token. start
// is the number of cached positions preceding this query chunk.
__global__ void attention(int rows, int total, int start, int hq, int hk, int d, const float* q,
                          const float* k, const float* v, float* p, float* out) {
  unsigned row = index();
  if (row >= rows)
    return;
  int kh = (row % hq) / (hq / hk), visible = start + row / hq + 1;
  float* prob = p + row * total;
  float largest = -INFINITY;
  float scale = 1.f / sqrtf(float(d));
  for (int s = 0; s < visible; ++s) {
    float score = 0;
    for (int j = 0; j < d; ++j)
      score += q[row * d + j] * k[(s * hk + kh) * d + j];
    prob[s] = scale * score;
    largest = fmaxf(largest, prob[s]);
  }
  float sum = 0;
  for (int s = 0; s < visible; ++s)
    sum += (prob[s] = expf(prob[s] - largest));
  for (int s = 0; s < visible; ++s)
    prob[s] /= sum;
  for (int j = 0; j < d; ++j) {
    float value = 0;
    for (int s = 0; s < visible; ++s)
      value += prob[s] * v[(s * hk + kh) * d + j];
    out[row * d + j] = value;
  }
}

// dS = scale P * (dP - sum(P*dP)), dP_s = <dO,V_s>; dQ = dS K.
__global__ void attention_query_grad(int time, int hq, int hk, int d, const float* k,
                                     const float* v, const float* p, const float* dy, float* ds,
                                     float* dq) {
  unsigned row = index();
  if (row >= time * hq)
    return;
  int kh = (row % hq) / (hq / hk), visible = row / hq + 1;
  float mean = 0;
  for (int s = 0; s < visible; ++s) {
    float dp = 0;
    for (int j = 0; j < d; ++j)
      dp += dy[row * d + j] * v[(s * hk + kh) * d + j];
    ds[row * time + s] = dp;
    mean += p[row * time + s] * dp;
  }
  for (int s = 0; s < visible; ++s)
    ds[row * time + s] = p[row * time + s] * (ds[row * time + s] - mean) / sqrtf(float(d));
  for (int j = 0; j < d; ++j) {
    float sum = 0;
    for (int s = 0; s < visible; ++s)
      sum += ds[row * time + s] * k[(s * hk + kh) * d + j];
    dq[row * d + j] = sum;
  }
}

// Each shared K/V element gathers contributions from its query-head group.
__global__ void attention_kv_grad(int time, int hq, int hk, int d, const float* q, const float* p,
                                  const float* ds, const float* dy, float* dk, float* dv) {
  unsigned i = index();
  if (i >= time * hk * d)
    return;
  int s = i / (hk * d), kh = i / d % hk, j = i % d, group = hq / hk;
  float sk = 0, sv = 0;
  for (int t = s; t < time; ++t)
    for (int h = kh * group; h < (kh + 1) * group; ++h) {
      int row = t * hq + h;
      sk += ds[row * time + s] * q[row * d + j];
      sv += p[row * time + s] * dy[row * d + j];
    }
  dk[i] = sk;
  dv[i] = sv;
}

__global__ void swiglu(int n, const float* gate, const float* up, float* y) {
  unsigned i = index();
  if (i < n)
    y[i] = (gate[i] / (1.f + expf(-gate[i]))) * up[i];
}

__global__ void swiglu_grad(int n, const float* gate, const float* up, const float* dy, float* dg,
                            float* du) {
  unsigned i = index();
  if (i >= n)
    return;
  float sigmoid = 1.f / (1.f + expf(-gate[i]));
  dg[i] = dy[i] * up[i] * sigmoid * (1.f + gate[i] * (1.f - sigmoid));
  du[i] = dy[i] * gate[i] * sigmoid;
}

// Log probabilities use a stable FP64 normalization, matching the sampler.
// The VJP of c log p(target) is c(one_hot(target) - p).
__global__ void selected(int time, int vocab, int first, float coefficient, const int* targets,
                         const float* logits, float* logp, float* dz) {
  unsigned row = index();
  if (row >= time)
    return;
  const float* z = logits + row * vocab;
  float* grad = dz ? dz + row * vocab : nullptr;
  if (row < first) {
    if (grad)
      for (int j = 0; j < vocab; ++j)
        grad[j] = 0;
    return;
  }
  double largest = -INFINITY;
  for (int j = 0; j < vocab; ++j)
    largest = fmax(largest, double(z[j]));
  double sum = 0;
  for (int j = 0; j < vocab; ++j)
    sum += exp(double(z[j]) - largest);
  int target = targets[row];
  logp[row - first] = (double(z[target]) - largest) - log(sum);
  if (grad)
    for (int j = 0; j < vocab; ++j)
      grad[j] = coefficient * (double(j == target) - exp(double(z[j]) - largest) / sum);
}

// All one-token actions share this last prompt row. The RLOO weights sum
// to zero, so dL/dz[j] is the sum of the weights for action j. The host
// has combined duplicate IDs. dz starts at zero, including all prompt rows.
__global__ void one_token_rloo(int vocab, int count, int anchor, const int* actions,
                               const double* weights, const float* z, float* scores, float* dz) {
  double largest = -INFINITY;
  for (int j = 0; j < vocab; ++j) {
    if (!isfinite(z[j])) {
      largest = NAN;
      break;
    }
    largest = fmax(largest, double(z[j]));
  }
  double sum = 0;
  for (int j = 0; j < vocab; ++j)
    sum += exp(double(z[j]) - largest);
  const double log_sum = log(sum);

  double objective = 0;
  for (int i = 0; i < count; ++i) {
    const int a = actions[i];
    scores[i] = (double(z[a]) - largest) - log_sum;
    objective += weights[i] * (double(z[a]) - double(z[anchor]));
    dz[a] = float(weights[i]);
  }
  scores[count] = float(objective);
}

__global__ void sample(int vocab, const float* logits, double u, uint32_t* result) {
  double largest = -INFINITY;
  for (int j = 0; j < vocab; ++j)
    largest = fmax(largest, double(logits[j]));
  double total = 0;
  for (int j = 0; j < vocab; ++j)
    total += exp(double(logits[j]) - largest);
  double draw = u * total, running = 0;
  int token = 0;
  for (int j = 0; j < vocab; ++j) {
    double weight = exp(double(logits[j]) - largest);
    running += weight;
    if (weight > 0)
      token = j;
    if (running > draw)
      break;
  }
  result[0] = token;
  result[1] = __float_as_uint(float((double(logits[token]) - largest) - log(total)));
}

__global__ void check_update(int n, float lr, const float* w, const float* g, int* invalid) {
  unsigned i = index();
  if (i < n && !isfinite(w[i] - lr * g[i]))
    atomicExch(invalid, 1);
}

__global__ void update(int n, float lr, float* w, const float* g) {
  unsigned i = index();
  if (i < n)
    w[i] -= lr * g[i];
}
}  // namespace

// The private ABI accepts only checked Rust buffers on the current device.
// All kernels run in issue order on the default CUDA stream.
#define LAUNCH(name, count, ...)                 \
  name<<<blocks(count), threads>>>(__VA_ARGS__); \
  return cudaGetLastError()

extern "C" {
int fr_gather(int n, int d, const int* ids, const float* w, float* y) {
  LAUNCH(gather, n, n, d, ids, w, y);
}
int fr_gather_grad(int v, int d, int t, const int* ids, const float* dy, float* dw) {
  LAUNCH(gather_grad, v * d, v, d, t, ids, dy, dw);
}
int fr_mm(int m, int n, int k, int ta, int tb, int add, const float* a, const float* b, float* c) {
  LAUNCH(matmul, m * n, m, n, k, ta, tb, add, a, b, c);
}
int fr_add(int n, const float* a, const float* b, float* c) {
  LAUNCH(residual, n, n, a, b, c);
}
int fr_rms(int rows, int d, const float* x, const float* g, float* inv, float* y) {
  LAUNCH(rms, rows, rows, d, x, g, inv, y);
}
int fr_rms_dx(int rows, int d, const float* x, const float* g, const float* inv, const float* dy,
              float* dx) {
  LAUNCH(rms_input_grad, rows, rows, d, x, g, inv, dy, dx);
}
int fr_rms_dg(int rows, int d, const float* x, const float* inv, const float* dy, float* dg) {
  LAUNCH(rms_scale_grad, d, rows, d, x, inv, dy, dg);
}
int fr_rotate(int pairs, int h, int d, int start, float base, int inverse, const float* x,
              float* y) {
  LAUNCH(rotate, pairs, pairs, h, d, start, base, inverse, x, y);
}
int fr_attention(int rows, int total, int start, int hq, int hk, int d, const float* q,
                 const float* k, const float* v, float* p, float* a) {
  LAUNCH(attention, rows, rows, total, start, hq, hk, d, q, k, v, p, a);
}
int fr_attn_dq(int t, int hq, int hk, int d, const float* k, const float* v, const float* p,
               const float* dy, float* ds, float* dq) {
  LAUNCH(attention_query_grad, t * hq, t, hq, hk, d, k, v, p, dy, ds, dq);
}
int fr_attn_dkv(int t, int hq, int hk, int d, const float* q, const float* p, const float* ds,
                const float* dy, float* dk, float* dv) {
  LAUNCH(attention_kv_grad, t * hk * d, t, hq, hk, d, q, p, ds, dy, dk, dv);
}
int fr_swiglu(int n, const float* g, const float* u, float* y) {
  LAUNCH(swiglu, n, n, g, u, y);
}
int fr_swiglu_grad(int n, const float* g, const float* u, const float* dy, float* dg, float* du) {
  LAUNCH(swiglu_grad, n, n, g, u, dy, dg, du);
}
int fr_selected(int t, int v, int first, float coeff, const int* targets, const float* z, float* lp,
                float* dz) {
  LAUNCH(selected, t, t, v, first, coeff, targets, z, lp, dz);
}
int fr_one_token_rloo(int vocab, int count, int anchor, const int* actions, const double* weights,
                      const float* z, float* scores, float* dz) {
  one_token_rloo<<<1, 1>>>(vocab, count, anchor, actions, weights, z, scores, dz);
  return cudaGetLastError();
}
int fr_sample(int v, const float* z, double u, uint32_t* result) {
  sample<<<1, 1>>>(v, z, u, result);
  return cudaGetLastError();
}
int fr_check_update(int n, float lr, const float* w, const float* g, int* invalid) {
  LAUNCH(check_update, n, n, lr, w, g, invalid);
}
int fr_update(int n, float lr, float* w, const float* g) {
  LAUNCH(update, n, n, lr, w, g);
}
}
