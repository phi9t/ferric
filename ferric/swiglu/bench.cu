// Native BF16 gated MLP activation and its vector-Jacobian product.
#include "swiglu.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ferric::swiglu;
using namespace ferric::swiglu::detail;

void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct Buffers {
  BF *gate, *up, *dy, *y, *dg, *du;
  float *a, *da;
};

__global__ void prepare(Buffers b, int n, Variant variant) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gate_scale = variant == Variant::softcap ? 4.f : variant == Variant::clip ? 2.f : 1.f;
  const float up_scale = variant == Variant::softcap ? 64.f : variant == Variant::clip ? 8.f : 1.f;
  b.gate[i] = __float2bfloat16_rn(((17LL * i + 3) % 257 - 128) * (gate_scale / 16.f));
  b.up[i] = __float2bfloat16_rn(((43LL * i + 11) % 251 - 125) * (up_scale / 64.f));
  b.dy[i] = __float2bfloat16_rn(((29LL * i + 7) % 241 - 120) / 64.f);
}

// Materialize the gate activation and its incoming gradient in FP32. Keep the vector width,
// arithmetic and rounding points of the two paths the same.
template <int N, int Stage, Variant V>
__global__ void split_kernel(Buffers b, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n / N) return;
  Pack<float, N> tmp;
  Pack<BF, N> out;
  if constexpr (Stage == 0) {
    auto g = load<N>(b.gate, i);
#pragma unroll
    for (int j = 0; j < N; ++j)
      tmp.v[j] = gate_term<V>(__bfloat162float(g.v[j])).value;
    store(b.a, i, tmp);
  } else if constexpr (Stage == 1) {
    auto a = load<N>(b.a, i);
    auto u = load<N>(b.up, i);
#pragma unroll
    for (int j = 0; j < N; ++j)
      out.v[j] = __float2bfloat16_rn(a.v[j] * up_term<V>(__bfloat162float(u.v[j])).value);
    store(b.y, i, out);
  } else if constexpr (Stage == 2) {
    auto a = load<N>(b.a, i);
    auto u = load<N>(b.up, i);
    auto d = load<N>(b.dy, i);
#pragma unroll
    for (int j = 0; j < N; ++j) {
      float h = __bfloat162float(d.v[j]);
      auto factor = up_term<V>(__bfloat162float(u.v[j]));
      tmp.v[j] = h * factor.value;
      out.v[j] = __float2bfloat16_rn(h * a.v[j] * factor.slope);
    }
    store(b.da, i, tmp);
    store(b.du, i, out);
  } else {
    auto g = load<N>(b.gate, i);
    auto da = load<N>(b.da, i);
#pragma unroll
    for (int j = 0; j < N; ++j)
      out.v[j] = __float2bfloat16_rn(da.v[j] * gate_term<V>(__bfloat162float(g.v[j])).slope);
    store(b.dg, i, out);
  }
}

template <int N, Variant V>
void split(Buffers b, int n) {
  int grid = blocks(n / N);
  split_kernel<N, 0, V><<<grid, threads>>>(b, n);
  split_kernel<N, 1, V><<<grid, threads>>>(b, n);
  split_kernel<N, 2, V><<<grid, threads>>>(b, n);
  split_kernel<N, 3, V><<<grid, threads>>>(b, n);
}

template <Variant V>
void train(Buffers b, int n, bool fused) {
  if (fused) {
    forward<V>(b.gate, b.up, b.y, n, nullptr);
    backward<V>(b.gate, b.up, b.dy, b.dg, b.du, n, nullptr);
  } else if (n % 4 == 0) {
    split<4, V>(b, n);
  } else {
    split<1, V>(b, n);
  }
}

struct Errors {
  unsigned max_abs[3], failures;
};

// Check all channels against the double-precision analytic derivative.
// Nonnegative float bit patterns order like unsigned integers.
__global__ void validate(Buffers b, int n, Errors* errors, Variant variant) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned worst[3] = {};
  if (i < n) {
    const double x = __bfloat162float(b.gate[i]), u = __bfloat162float(b.up[i]);
    const double h = __bfloat162float(b.dy[i]);
    double z = x, dz = 1.0, v = u, dv = 1.0;
    if (variant == Variant::clip) {
      z = fmin(x, 10.0);
      dz = x <= 10.0 ? 1.0 : 0.0;
      v = fmin(10.0, fmax(-10.0, u));
      dv = fabs(u) <= 10.0 ? 1.0 : 0.0;
    } else if (variant == Variant::softcap) {
      double t = tanh(x / 4.0), w = tanh(u / 25.0);
      z = 4.0 * t;
      dz = 1.0 - t * t;
      v = 25.0 * w;
      dv = 1.0 - w * w;
    }
    const double s = 1.0 / (1.0 + exp(variant == Variant::clip ? -z : -x));
    const double slope = dz * s + z * s * (1.0 - s) * (variant == Variant::clip ? dz : 1.0);
    const double ref[3] = {z * s * v, h * v * slope, h * z * s * dv};
    const BF actual[] = {b.y[i], b.dg[i], b.du[i]};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      double error = fabs(__bfloat162float(actual[j]) - ref[j]);
      if (!(error <= 2e-6 + 0.004 * fabs(ref[j]))) atomicAdd(&errors->failures, 1u);
      worst[j] = __float_as_uint(static_cast<float>(error));
    }
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    unsigned m = __reduce_max_sync(0xffffffffu, worst[j]);
    if ((threadIdx.x & 31) == 0) atomicMax(&errors->max_abs[j], m);
  }
}

void dump(const std::vector<float>& data) {
  std::cout << '[';
  for (size_t i = 0; i < data.size(); ++i) std::cout << (i ? "," : "") << data[i];
  std::cout << ']';
}

int positive(const char* arg, int limit = INT_MAX) {
  size_t used;
  int value = std::stoi(arg, &used);
  if (arg[used] || value < 1 || value > limit) throw std::invalid_argument("invalid dimension or count");
  return value;
}

void benchmark(int rows, int width, int iterations, int samples, const std::string& variant) {
  Variant v;
  void (*launch)(Buffers, int, bool);
  if (variant == "standard") {
    v = Variant::standard;
    launch = train<Variant::standard>;
  } else if (variant == "clip") {
    v = Variant::clip;
    launch = train<Variant::clip>;
  } else if (variant == "softcap") {
    v = Variant::softcap;
    launch = train<Variant::softcap>;
  } else {
    throw std::invalid_argument("expected standard, clip or softcap");
  }
  const int n = rows * width;
  cudaDeviceProp prop{};
  int runtime, driver;
  check(cudaGetDeviceProperties(&prop, 0));
  check(cudaRuntimeGetVersion(&runtime));
  check(cudaDriverGetVersion(&driver));
  if (prop.major < 8) throw std::runtime_error("BF16 requires SM80 or newer");
  size_t stride = (size_t(n) + 7) / 8 * 8;
  BF* p;
  check(cudaMalloc(&p, stride * 20));
  float* extra = reinterpret_cast<float*>(p + 6 * stride);
  Buffers b{p, p + stride, p + 2 * stride, p + 3 * stride, p + 4 * stride,
            p + 5 * stride, extra, extra + stride};
  Errors* errors;
  check(cudaMalloc(&errors, sizeof(Errors)));
  check(cudaMemset(errors, 0, sizeof(Errors)));
  prepare<<<blocks(n), threads>>>(b, n, v);
  for (bool fused : {false, true}) {
    check(cudaMemset(b.y, 0xff, stride * 14));  // Poison outputs and both FP32 temporaries.
    launch(b, n, fused);
    validate<<<blocks(n), threads>>>(b, n, errors, v);
    check(cudaGetLastError());
    Errors count;
    check(cudaMemcpy(&count, errors, sizeof(count), cudaMemcpyDeviceToHost));
    if (count.failures)
      throw std::runtime_error(std::string(fused ? "fused" : "split") +
                               " mismatch count " + std::to_string(count.failures));
  }
  float maxima[3];
  check(cudaMemcpy(maxima, errors, sizeof(maxima), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 8; ++i) {
    launch(b, n, false);
    launch(b, n, true);
  }
  check(cudaDeviceSynchronize());
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  std::vector<float> timings[2];
  for (int trial = 0; trial < samples; ++trial) {
    for (int j = 0; j < 2; ++j) {
      const int mode = (trial + j) % 2;
      check(cudaEventRecord(start));
      for (int step = 0; step < iterations; ++step) launch(b, n, mode);
      check(cudaGetLastError());
      check(cudaEventRecord(stop));
      check(cudaEventSynchronize(stop));
      float ms;
      check(cudaEventElapsedTime(&ms, start, stop));
      if (!(ms > 0 && std::isfinite(ms))) throw std::runtime_error("invalid sample");
      timings[mode].push_back(ms * 1000 / iterations);
    }
  }
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
  check(cudaFree(errors));
  check(cudaFree(p));
  auto median = [samples](std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return (v[(samples - 1) / 2] + v[samples / 2]) * .5;
  };
  double base = median(timings[0]), fused = median(timings[1]);
  std::cout << std::setprecision(9)
            << R"({"trainer":"ferric","op":"swiglu_fwd_bwd","dtype":"bf16","device":)"
            << std::quoted(prop.name) << R"(,"variant":)" << std::quoted(variant)
            << R"(,"sm":)" << prop.major * 10 + prop.minor
            << R"(,"runtime":)" << runtime << R"(,"driver":)" << driver
            << R"(,"l2_bytes":)" << prop.l2CacheSize
            << R"(,"rows":)" << rows << R"(,"width":)" << width
            << R"(,"vector_lanes":)" << (n % 4 == 0 ? 4 : 1)
            << R"(,"iterations":)" << iterations << R"(,"samples":)" << samples
            << R"(,"base_us":)" << base << R"(,"fused_us":)" << fused
            << R"(,"speedup":)" << base / fused << R"(,"logical_GBps":)" << 16.0 * n / (1000 * fused)
            << R"(,"checked_scalars":)" << 6LL * n
            << R"(,"max_abs":{"y":)" << maxima[0] << R"(,"dg":)" << maxima[1]
            << R"(,"du":)" << maxima[2] << R"(},"base_samples_us":)";
  dump(timings[0]);
  std::cout << R"(,"fused_samples_us":)";
  dump(timings[1]);
  std::cout << "}\n";
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3 || argc > 6)
    throw std::invalid_argument("usage: swiglu ROWS WIDTH[,WIDTH...] [ITERS=40] [SAMPLES=7] [VARIANT=standard]");
  const int rows = positive(argv[1]);
  const int iterations = argc >= 4 ? positive(argv[3], 100000) : 40;
  const int samples = argc >= 5 ? positive(argv[4], 1000) : 7;
  const std::string variant = argc >= 6 ? argv[5] : "standard";
  const std::string widths = argv[2];
  if (widths.empty() || widths.back() == ',') throw std::invalid_argument("invalid widths");
  std::istringstream parts(widths);
  std::vector<int> dims;
  for (std::string part; std::getline(parts, part, ',');)
    dims.push_back(positive(part.c_str(), INT_MAX / rows));
  for (int width : dims) benchmark(rows, width, iterations, samples, variant);
  return 0;
} catch (const std::exception& e) {
  std::cerr << "swiglu: " << e.what() << '\n';
  return 1;
}
