// Standalone parity test, also runnable directly with nvcc.
#include "ferric_continuum/cuda_kernels/resident/train.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "ferric_continuum/cuda_kernels/common/device_buffer.hh"
#include "ferric_continuum/cuda_kernels/common/status.hh"

namespace {

using ferric_continuum::cuda_kernels::DeviceBuffer;
constexpr int kBatch = 37, kInputs = 9, kOutputs = 7;
constexpr int kSteps = 40;
constexpr float kRate = 0.25f;
constexpr int kX = kBatch * kInputs, kY = kBatch * kOutputs, kW = kInputs * kOutputs;

bool Ok(cudaError_t status) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
  return false;
}

bool Ok(FerricCudaStatus status) {
  if (status == FERRIC_CUDA_OK) return true;
  std::fprintf(stderr, "Ferric: %s\n", ferric_continuum::cuda_kernels::StatusName(status));
  return false;
}

struct Data {
  std::vector<float> x = std::vector<float>(kX);
  std::vector<float> target = std::vector<float>(kY);
  std::vector<float> weights = std::vector<float>(kW);

  Data() {
    for (int i = 0; i < kX; ++i) x[i] = ((29 * i * i + 73 * i + 19) % 127 - 63) / 64.0f;
    for (int i = 0; i < kW; ++i) weights[i] = ((13 * i) % 17 - 8) / 80.0f;
    for (int b = 0; b < kBatch; ++b) {
      for (int out = 0; out < kOutputs; ++out) {
        for (int in = 0; in < kInputs; ++in) {
          const float teacher = ((7 * (in * kOutputs + out)) % 19 - 9) / 12.0f;
          target[b * kOutputs + out] += x[b * kInputs + in] * teacher;
        }
      }
    }
  }
};

struct Reference {
  explicit Reference(const Data& data) : w(data.weights.begin(), data.weights.end()) {}
  std::vector<double> w;
  std::vector<double> y = std::vector<double>(kY), dy = std::vector<double>(kY);
  std::vector<double> dx = std::vector<double>(kX), dw = std::vector<double>(kW);
  std::vector<double> losses;

  void Step(const Data& data) {
    std::fill(dw.begin(), dw.end(), 0.0);
    std::fill(dx.begin(), dx.end(), 0.0);
    double loss = 0.0;
    for (int b = 0; b < kBatch; ++b) {
      for (int out = 0; out < kOutputs; ++out) {
        const int i = b * kOutputs + out;
        double value = 0.0;
        for (int in = 0; in < kInputs; ++in) {
          value += data.x[b * kInputs + in] * w[in * kOutputs + out];
        }
        y[i] = value;
        const double error = value - data.target[i];
        loss += error * error;
        dy[i] = 2.0 * error / kY;
        for (int in = 0; in < kInputs; ++in) {
          const int j = in * kOutputs + out;
          dx[b * kInputs + in] += dy[i] * w[j];
          dw[j] += dy[i] * data.x[b * kInputs + in];
        }
      }
    }
    losses.push_back(loss / kY);
    for (int j = 0; j < kW; ++j) w[j] -= kRate * dw[j];
  }
};

struct Device {
  DeviceBuffer<float> x{kX}, target{kY}, w{kW}, y{kY}, dy{kY}, dx{kX}, dw{kW};
  DeviceBuffer<float> losses{kSteps}, yt{kY};

  bool Ready() const {
    return Ok(x.status()) && Ok(target.status()) && Ok(w.status()) && Ok(y.status()) &&
           Ok(dy.status()) && Ok(dx.status()) && Ok(dw.status()) && Ok(losses.status()) &&
           Ok(yt.status());
  }

  bool Step(int step, cudaStream_t stream) {
    return Ok(ferric_cuda_matmul_device_f32(kBatch, kOutputs, kInputs, 0, 0, x.data(),
                                            w.data(), y.data(), stream)) &&
           Ok(ferric_cuda_mse_device_f32(kY, y.data(), target.data(), losses.data() + step,
                                         dy.data(), stream)) &&
           Ok(ferric_cuda_matmul_device_f32(kBatch, kInputs, kOutputs, 0, 1, dy.data(),
                                            w.data(), dx.data(), stream)) &&
           Ok(ferric_cuda_matmul_device_f32(kInputs, kOutputs, kBatch, 1, 0, x.data(),
                                            dy.data(), dw.data(), stream)) &&
           Ok(ferric_cuda_sgd_device_f32(kW, kRate, dw.data(), w.data(), stream));
  }
};

bool Upload(DeviceBuffer<float>& dst, const std::vector<float>& src, cudaStream_t stream) {
  return Ok(cudaMemcpyAsync(dst.data(), src.data(), dst.bytes(), cudaMemcpyHostToDevice, stream));
}

bool Compare(const char* name, const DeviceBuffer<float>& device, const std::vector<double>& expected,
             float* first = nullptr, float* last = nullptr) {
  std::vector<float> got(device.size());
  if (!Ok(cudaMemcpy(got.data(), device.data(), device.bytes(), cudaMemcpyDeviceToHost))) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || std::abs(got[i] - expected[i]) > 2e-6 * (1.0 + std::abs(expected[i]))) {
      std::fprintf(stderr, "%s[%zu]: got %.9g expected %.9g\n", name, i, got[i], expected[i]);
      return false;
    }
  }
  if (first) *first = got.front();
  if (last) *last = got.back();
  return true;
}

bool Run() {
  const Data data;
  Device d;
  cudaStream_t stream = cudaStreamPerThread;
  if (!d.Ready() || !Upload(d.x, data.x, stream) ||
      !Upload(d.target, data.target, stream) || !Upload(d.w, data.weights, stream)) return false;

  // The complete GPU loop uses persistent allocations with no host transfers.
  for (int step = 0; step < kSteps; ++step) {
    if (!d.Step(step, stream)) return false;
  }
  if (!Ok(ferric_cuda_matmul_device_f32(kOutputs, kBatch, kInputs, 1, 1, d.w.data(),
                                        d.x.data(), d.yt.data(), stream))) return false;

  Reference ref(data);
  for (int step = 0; step < kSteps; ++step) ref.Step(data);
  std::vector<double> yt(kY);
  for (int b = 0; b < kBatch; ++b) {
    for (int out = 0; out < kOutputs; ++out) {
      for (int in = 0; in < kInputs; ++in) {
        yt[out * kBatch + b] += ref.w[in * kOutputs + out] * data.x[b * kInputs + in];
      }
    }
  }

  float first_loss, last_loss;
  if (!Ok(cudaStreamSynchronize(stream)) ||
      !Compare("loss", d.losses, ref.losses, &first_loss, &last_loss) ||
      !Compare("W", d.w, ref.w) || !Compare("Y", d.y, ref.y) || !Compare("dY", d.dy, ref.dy) ||
      !Compare("dX", d.dx, ref.dx) || !Compare("dW", d.dw, ref.dw) || !Compare("Y^T", d.yt, yt)) {
    return false;
  }
  if (!(last_loss < 0.25f * first_loss)) return false;
  int index;
  cudaDeviceProp gpu;
  if (!Ok(cudaGetDevice(&index)) || !Ok(cudaGetDeviceProperties(&gpu, index))) return false;
  std::printf("PASS device=%s steps=%d loss_first=%.8f loss_last=%.8f\n",
              gpu.name, kSteps, first_loss, last_loss);
  return true;
}

}  // namespace

int main() { return Run() ? 0 : 1; }
