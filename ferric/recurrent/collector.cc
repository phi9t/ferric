// One process per GPU. Pinned ABI of the CUDA runtime and stock NCCL 2.x.
// Compile with c++ -O2 -std=c++17 -shared -fPIC collector.cc -ldl -o libobserve.so
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {
using Handle = void*;
struct Unique {
  char data[128];
};
struct Attributes {
  int type, device;
  void *gpu, *cpu;
  char reserved[128];
};
using Clock = std::chrono::steady_clock;
int64_t stamp() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
      .count();
}
Handle openlib(const char* key, const char* normal) {
  const char* path = getenv(key);
  auto h = dlopen(path ? path : normal, RTLD_NOW | RTLD_LOCAL);
  if (!h)
    throw std::runtime_error(dlerror());
  return h;
}
template <class... T>
void call(Handle lib, const char* symbol, T... args) {
  auto f = reinterpret_cast<int (*)(T...)>(dlsym(lib, symbol));
  if (!f)
    throw std::runtime_error(symbol);
  int rc = f(args...);
  if (rc)
    throw std::runtime_error(std::string(symbol) + " rc=" + std::to_string(rc));
}
std::string label(const char* key) {
  auto v = getenv(key);
  if (!v || !v[0] ||
      strspn(v, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.") != strlen(v))
    throw std::runtime_error(key);
  return v;
}
struct State {
  Handle cuda{}, nccl{}, comm{}, stream{}, begin{}, end{}, prev{};
  int rank = -1, dev = -1, seq = 0, version = 0, rt = 0;
  FILE* out{};
  std::string run, trainer;
} s;
#define CUDA(fn, ...) call(s.cuda, #fn, ##__VA_ARGS__)
#define NCCL(fn, ...) call(s.nccl, #fn, ##__VA_ARGS__)
#define ERR                                     \
  catch (const std::exception& e) {             \
    fprintf(stderr, "observe: %s\n", e.what()); \
    return 1;                                   \
  }
void rendezvous(const char* path, Unique& id) {
  if (!path || !*path)
    throw std::runtime_error("missing rendezvous");
  if (s.rank == 0) {
    NCCL(ncclGetUniqueId, &id);
    auto tmp = std::string(path) + ".part";
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0 || write(fd, &id, sizeof(id)) != sizeof(id) || close(fd) ||
        link(tmp.c_str(), path) || unlink(tmp.c_str()))
      throw std::runtime_error("cannot publish unique id, use a new run directory");
  } else {
    auto until = Clock::now() + std::chrono::seconds(120);
    int fd;
    while ((fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)) < 0) {
      if (Clock::now() > until)
        throw std::runtime_error("rendezvous timeout");
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (read(fd, &id, sizeof(id)) != sizeof(id) || close(fd))
      throw std::runtime_error("invalid id");
  }
}
}  // namespace
extern "C" int moe_open(int rank, int device, const char* path) try {
  if (s.rank != -1 || rank < 0 || rank > 1 || device < 0)
    throw std::runtime_error("rank or device");
  s.rank = rank;
  s.dev = device;
  s.run = label("MOE_RUN");
  s.trainer = label("MOE_TRAINER");
  s.cuda = openlib("MOE_CUDART", "libcudart.so.12");
  s.nccl = openlib("MOE_NCCL", "libnccl.so.2");
  CUDA(cudaSetDevice, device);
  CUDA(cudaRuntimeGetVersion, &s.rt);
  NCCL(ncclGetVersion, &s.version);
  if (s.version < 20000 || s.version >= 30000)
    throw std::runtime_error("requires NCCL 2");
  Unique id{};
  rendezvous(path, id);
  NCCL(ncclCommInitRank, &s.comm, 2, id, rank);
  CUDA(cudaStreamCreateWithFlags, &s.stream, 1U);
  for (auto e : {&s.begin, &s.end, &s.prev})
    CUDA(cudaEventCreate, e);
  s.out = fopen((std::string(path) + "." + std::to_string(rank) + ".jsonl").c_str(), "wx");
  if (!s.out)
    throw std::runtime_error("cannot open trace");
  CUDA(cudaEventRecord, s.prev, s.stream);
  return 0;
}
ERR

    extern "C" int
    moe_sum(int step, void* in, void* out) try {
  if (!s.comm || step != s.seq || step >= 3 || !in || !out || in == out)
    throw std::runtime_error("step/buffers");
  CUDA(cudaSetDevice, s.dev);
  for (auto ptr : {in, out}) {
    Attributes a{};
    CUDA(cudaPointerGetAttributes, &a, ptr);
    if (a.type != 2 || a.device != s.dev || a.gpu != ptr)
      throw std::runtime_error("device buffer mismatch");
  }
  CUDA(cudaDeviceSynchronize);
  CUDA(cudaEventRecord, s.begin, s.stream);
  auto t0 = stamp();
  // ncclFloat32 = 7, ncclSum = 0 in the stable public NCCL ABI.
  NCCL(ncclAllReduce, static_cast<const void*>(in), out, size_t(126), 7, 0, s.comm, s.stream);
  auto t1 = stamp();
  CUDA(cudaEventRecord, s.end, s.stream);
  CUDA(cudaEventSynchronize, s.end);
  auto done = stamp();
  float ms = 0, gap = 0;
  CUDA(cudaEventElapsedTime, &ms, s.begin, s.end);
  CUDA(cudaEventElapsedTime, &gap, s.prev, s.begin);
  fprintf(s.out,
          "{\"run\":\"%s\",\"trainer\":\"%s\",\"world\":2,\"rank\":%d,\"device\":%d,\"step\":%d,"
          "\"seq\":%d,"
          "\"op\":\"allreduce\",\"dtype\":\"f32\",\"bytes\":504,\"count\":126,\"host_start_ns\":%"
          "lld,\"host_end_ns\":%lld,"
          "\"sync_end_ns\":%lld,\"cuda_ms\":%.9g,\"compute_ms\":%.9g,\"nccl_version\":%d,\"cuda_"
          "version\":%d}\n",
          s.run.c_str(), s.trainer.c_str(), s.rank, s.dev, step, s.seq, (long long)t0,
          (long long)t1, (long long)done, ms, gap, s.version, s.rt);
  if (fflush(s.out))
    throw std::runtime_error("trace write");
  std::swap(s.prev, s.end);
  ++s.seq;
  return 0;
}
ERR

    extern "C" int
    moe_close() try {
  if (!s.comm)
    return 1;
  CUDA(cudaDeviceSynchronize);
  NCCL(ncclCommDestroy, s.comm);
  for (auto e : {s.begin, s.end, s.prev})
    CUDA(cudaEventDestroy, e);
  CUDA(cudaStreamDestroy, s.stream);
  int rc = fclose(s.out);
  s.comm = nullptr;
  return rc || s.seq != 3;
}
ERR
