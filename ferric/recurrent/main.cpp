// Two-rank recurrent MoE numerical contract. Native CPU and NVIDIA driver paths.
#include "kernels.cuh"
#include <dlfcn.h>

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace recurrent;
using std::runtime_error;

void check(int status, const char* operation) {
  if (status) throw runtime_error(std::string(operation) + " returned " + std::to_string(status));
}

int number(const char* arg) {
  int n;
  auto end = arg + std::string_view(arg).size();
  auto result = std::from_chars(arg, end, n);
  if (result.ec != std::errc{} || result.ptr != end || n < 0) throw runtime_error("invalid index");
  return n;
}

const char* required(const char* key) {
  const char* value = std::getenv(key);
  if (!value || !*value) throw runtime_error(std::string("missing ") + key);
  return value;
}

// Load the installed NVIDIA driver / compiler independently. The CPU reference
// requires neither library. Only the compiler subcommand uses NVRTC.
struct Library {
  void* handle;
  explicit Library(const char* path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
    if (!handle) throw runtime_error(dlerror());
  }
  Library(const Library&) = delete;
  ~Library() { dlclose(handle); }
  template <typename Fn>
  Fn symbol(const char* name) const {
    const auto result = reinterpret_cast<Fn>(dlsym(handle, name));
    if (!result) throw runtime_error(dlerror());
    return result;
  }
};

std::string read_file(const char* path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw runtime_error(std::string("cannot read ") + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void compile(const char* source, int architecture, const char* output) {
  Library nvrtc("libnvrtc.so.12");
  using Program = struct _nvrtcProgram*;
  Program program = nullptr;
  const auto text = read_file(source);
  const auto create = nvrtc.symbol<int (*)(Program*, const char*, const char*, int,
                                          const char* const*, const char* const*)>("nvrtcCreateProgram");
  check(create(&program, text.c_str(), "recurrent.cu", 0, nullptr, nullptr), "nvrtcCreateProgram");
  const std::string target = "--gpu-architecture=sm_" + std::to_string(architecture);
  const char* args[] = {"--std=c++17", "--fmad=false", "--generate-line-info", target.c_str()};
  int result = nvrtc.symbol<int (*)(Program, int, const char* const*)>("nvrtcCompileProgram")(
      program, 4, args);
  size_t length = 0;
  check(nvrtc.symbol<int (*)(Program, size_t*)>("nvrtcGetProgramLogSize")(program, &length),
        "nvrtcGetProgramLogSize");
  if (length > 1) {
    std::vector<char> log(length);
    check(nvrtc.symbol<int (*)(Program, char*)>("nvrtcGetProgramLog")(program, log.data()),
          "nvrtcGetProgramLog");
    std::cerr << log.data();
  }
  check(result, "nvrtcCompileProgram");
  check(nvrtc.symbol<int (*)(Program, size_t*)>("nvrtcGetCUBINSize")(program, &length),
        "nvrtcGetCUBINSize");
  if (!length) throw runtime_error("NVRTC produced an empty image");
  std::vector<char> binary(length);
  check(nvrtc.symbol<int (*)(Program, char*)>("nvrtcGetCUBIN")(program, binary.data()), "nvrtcGetCUBIN");
  check(nvrtc.symbol<int (*)(Program*)>("nvrtcDestroyProgram")(&program), "nvrtcDestroyProgram");
  std::ofstream out(output, std::ios::binary);
  out.write(binary.data(), binary.size());
  out.close();
  if (!out) throw runtime_error("cannot write CUDA image");
}

State initial(int rank) {
  if (rank < 0 || rank >= 2) throw runtime_error("expected rank 0 or 1");
  State state{};
  for (int i = 0; i < weights; ++i) state.w[i] = ((17 * i + 3) % 37 - 18) / 64.0f;
  for (int i = 0; i < tokens; ++i)
    for (int j = 0; j < width; ++j)
      state.x[0][i][j] = (((i * width + j + 16 * rank) * 7 + 2) % 23 - 11) / 8.0f;
  return state;
}

struct Record {
  float loss;
  float grad[weights], w[weights];
  int route[visits][tokens];
  struct Span {
    const char* name;
    int visit;
    float duration_us;
  };
  std::array<Span, 2 * visits + 2> kernels;
  void save(const State& state) {
    if (state.global[1] != 7 || !std::isfinite(state.global[0])) throw runtime_error("invalid reduction");
    loss = state.global[0];
    for (int i = 0; i < weights; ++i) {
      grad[i] = state.global[i + 2];
      w[i] = state.w[i];
      if (!std::isfinite(grad[i]) || !std::isfinite(w[i])) throw runtime_error("nonfinite update");
    }
    for (int t = 0; t < visits; ++t)
      for (int i = 0; i < tokens; ++i) route[t][i] = state.routes[t][i];
  }
};
using History = std::array<Record, 3>;

void cpu(int rank, History& history) {
  State pair[2] = {initial(0), initial(1)};
  if (rank >= 2) throw runtime_error("expected rank 0 or 1");
  for (auto& record : history) {
    for (int p = 0; p < 2; ++p) {
      for (int t = 0; t < visits; ++t) moe_forward(&pair[p], t);
      moe_cross_entropy(&pair[p], p);
      for (int t = visits - 1; t >= 0; --t) moe_backward(&pair[p], t);
    }
    for (int i = 0; i < words; ++i)
      pair[0].global[i] = pair[1].global[i] = pair[0].local[i] + pair[1].local[i];
    for (auto& state : pair) moe_sgd(&state, 0);
    record.save(pair[rank]);
  }
}

// NVIDIA driver ABI for Linux x86-64. Retain the primary context so the
// CUDA runtime used by the collective sees the same device allocations.
void gpu(int rank, int ordinal, const char* image, History& history) {
  using DevicePtr = unsigned long long;
  using Context = struct CUctx_st*;
  using Module = struct CUmod_st*;
  using Kernel = struct CUfunc_st*;
  using Stream = struct CUstream_st*;
  using Event = struct CUevent_st*;
  static_assert(sizeof(void*) == sizeof(DevicePtr));
  State state = initial(rank);
  Library cu("libcuda.so.1");
  int device;
  Context context;
  Module module;
  DevicePtr ptr;
  check(cu.symbol<int (*)(unsigned)>("cuInit")(0), "cuInit");
  check(cu.symbol<int (*)(int*, int)>("cuDeviceGet")(&device, ordinal), "cuDeviceGet");
  check(cu.symbol<int (*)(Context*, int)>("cuDevicePrimaryCtxRetain")(&context, device), "cuDevicePrimaryCtxRetain");
  check(cu.symbol<int (*)(Context)>("cuCtxSetCurrent")(context), "cuCtxSetCurrent");
  check(cu.symbol<int (*)(Module*, const char*)>("cuModuleLoad")(&module, image), "cuModuleLoad");
  auto resolve = [&](const char* name) {
    Kernel kernel;
    check(cu.symbol<int (*)(Kernel*, Module, const char*)>("cuModuleGetFunction")(&kernel, module, name), name);
    return kernel;
  };
  const auto forward = resolve("moe_forward"), head = resolve("moe_cross_entropy"),
             backward = resolve("moe_backward"), update = resolve("moe_sgd");
  check(cu.symbol<int (*)(DevicePtr*, size_t)>("cuMemAlloc_v2")(&ptr, sizeof(State)), "cuMemAlloc");
  check(cu.symbol<int (*)(DevicePtr, const void*, size_t)>("cuMemcpyHtoD_v2")(ptr, &state, sizeof(State)), "cuMemcpyHtoD");
  auto read = cu.symbol<int (*)(void*, DevicePtr, size_t)>("cuMemcpyDtoH_v2");
  auto sync = cu.symbol<int (*)()>("cuCtxSynchronize");
  auto create_event = cu.symbol<int (*)(Event*, unsigned)>("cuEventCreate");
  auto record_event = cu.symbol<int (*)(Event, Stream)>("cuEventRecord");
  auto elapsed = cu.symbol<int (*)(float*, Event, Event)>("cuEventElapsedTime");
  auto destroy_event = cu.symbol<int (*)(Event)>("cuEventDestroy_v2");
  struct Pair { Event start, end; };
  std::array<Pair, 2 * visits + 2> events{};
  for (auto& event : events) {
    check(create_event(&event.start, 0), "cuEventCreate");
    check(create_event(&event.end, 0), "cuEventCreate");
  }
  auto launch = cu.symbol<int (*)(Kernel, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                   unsigned, Stream, void**, void**)>("cuLaunchKernel");
  Library collector(required("MOE_COLLECTOR"));
  auto open = collector.symbol<int (*)(int, int, const char*)>("moe_open");
  auto sum = collector.symbol<int (*)(int, void*, void*)>("moe_sum");
  auto close = collector.symbol<int (*)()>("moe_close");
  auto* input = reinterpret_cast<void*>(ptr + offsetof(State, local));
  auto* output = reinterpret_cast<void*>(ptr + offsetof(State, global));
  check(open(rank, ordinal, required("MOE_RENDEZVOUS")), "moe_open");
  for (int step = 0; step < static_cast<int>(history.size()); ++step) {
    size_t count = 0;
    auto run = [&](Kernel kernel, const char* name, int index, int visit, unsigned threads = 1) {
      void* args[] = {&ptr, &index};
      const Pair& event = events.at(count);
      history[step].kernels[count++] = {name, visit, 0};
      check(record_event(event.start, nullptr), "cuEventRecord");
      check(launch(kernel, 1, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr), "cuLaunchKernel");
      check(record_event(event.end, nullptr), "cuEventRecord");
    };
    for (int t = 0; t < visits; ++t) run(forward, "moe_forward", t, t);
    run(head, "moe_cross_entropy", rank, -1);
    for (int t = visits - 1; t >= 0; --t) run(backward, "moe_backward", t, t);
    check(sync(), "producer completion");
    check(sum(step, input, output), "moe_sum");
    run(update, "moe_sgd", 0, -1, weights);
    check(sync(), "optimizer completion");
    for (size_t i = 0; i < count; ++i) {
      float ms;
      check(elapsed(&ms, events[i].start, events[i].end), "cuEventElapsedTime");
      history[step].kernels[i].duration_us = ms * 1000.0f;
    }
    check(read(&state, ptr, offsetof(State, x)), "cuMemcpyDtoH");
    history[step].save(state);
  }
  check(close(), "moe_close");
  for (const auto& event : events) {
    check(destroy_event(event.start), "cuEventDestroy");
    check(destroy_event(event.end), "cuEventDestroy");
  }
  check(cu.symbol<int (*)(DevicePtr)>("cuMemFree_v2")(ptr), "cuMemFree");
  check(cu.symbol<int (*)(Module)>("cuModuleUnload")(module), "cuModuleUnload");
  check(cu.symbol<int (*)(int)>("cuDevicePrimaryCtxRelease_v2")(device), "cuDevicePrimaryCtxRelease");
}

template <typename T, size_t N>
void array(const T (&a)[N]) {
  std::cout << '[';
  for (size_t i = 0; i < N; ++i) std::cout << (i ? "," : "") << a[i];
  std::cout << ']';
}

void report(int rank, bool cuda, const History& history) {
  std::cout << std::setprecision(9)
            << R"({"trainer":"ferric","backend":"native","rank":)" << rank
            << R"(,"device":")" << (cuda ? "cuda" : "cpu") << R"(","steps":[)";
  for (size_t i = 0; i < history.size(); ++i) {
    auto& s = history[i];
    std::cout << (i ? "," : "") << R"({"loss":)" << s.loss << R"(,"grad":)";
    array(s.grad);
    std::cout << R"(,"weight":)";
    array(s.w);
    std::cout << R"(,"routes":[)";
    array(s.route[0]);
    std::cout << ',';
    array(s.route[1]);
    std::cout << ']';
    if (cuda) {
      std::cout << R"(,"cuda":[)";
      for (size_t j = 0; j < s.kernels.size(); ++j) {
        const auto& span = s.kernels[j];
        std::cout << (j ? "," : "") << R"({"name":")" << span.name
                  << R"(","visit":)" << span.visit
                  << R"(,"duration_us":)" << span.duration_us << '}';
      }
      std::cout << ']';
    }
    std::cout << '}';
  }
  std::cout << "]}\n";
}
}  // namespace

int main(int argc, char** argv) try {
  const std::string_view mode = argc > 1 ? argv[1] : "";
  if (mode == "--compile" && argc == 5) {
    compile(argv[2], number(argv[3]), argv[4]);
    return 0;
  }
  if (argc != 3 || (mode != "--cpu" && mode != "--gpu"))
    throw runtime_error("usage: ferric_moe --cpu RANK | --compile kernels.cuh SM out.cubin | --gpu in.cubin");
  const bool cuda = mode == "--gpu";
  const int rank = number(cuda ? required("MOE_RANK") : argv[2]);
  History history{};
  if (cuda) {
    const char* device = std::getenv("MOE_DEVICE");
    gpu(rank, device ? number(device) : 0, argv[2], history);
  } else {
    cpu(rank, history);
  }
  report(rank, cuda, history);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
