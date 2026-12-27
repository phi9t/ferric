#include "ferric/cuda/gdn.h"

#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "ferric/cuda_kernels/gdn/reference.hh"
#define CHECK(x)                    \
  do {                              \
    if (!(x))                       \
      throw std::runtime_error(#x); \
  } while (0)
struct Buffer {
  float* p = nullptr;
  size_t n;
  explicit Buffer(size_t count) : n(count) {
    CHECK(cudaMalloc(&p, n * sizeof(float)) == cudaSuccess);
  }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void put(const std::vector<float>& x) {
    CHECK(x.size() == n);
    CHECK(cudaMemcpy(p, x.data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  void get(std::vector<float>& x, size_t offset = 0) const {
    CHECK(offset + x.size() <= n);
    CHECK(cudaMemcpy(x.data(), p + offset, x.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  }
};
void test(Shape z) {
  FerricGdnShape s{z.T, z.H, z.K, z.V};
  FerricGdnLayout l{};
  CHECK(ferric_gdn_layout(s, &l) == FERRIC_CUDA_OK);
  Buffer q(l.qk), k(l.qk), v(l.value), b(l.scalar), g(l.scalar), s0(l.state), dy(l.value),
      ds(l.state), tape(l.tape), y(l.value), pq(l.partial_qk), pk(l.partial_qk),
      pb(l.partial_scalar), pg(l.partial_scalar), dq(l.qk), dk(l.qk), dv(l.value), db(l.scalar),
      dg(l.scalar), d0(l.state);
  cudaStream_t stream = nullptr;
  CHECK(cudaStreamCreate(&stream) == cudaSuccess);
  std::mt19937 rng(429);
  std::normal_distribution<float> normal(0, .15f);
  std::uniform_real_distribution<float> beta(.1f, .9f), decay(-3.f, -.01f);
  Input in(z);
  for (int step = 0; step < 4; ++step) {
    for (auto* p : {&in.q, &in.k, &in.v, &in.s0, &in.dy, &in.ds})
      for (float& a : *p)
        a = normal(rng);
    for (float& a : in.b)
      a = beta(rng);
    for (float& a : in.g)
      a = decay(rng);
    q.put(in.q);
    k.put(in.k);
    v.put(in.v);
    b.put(in.b);
    g.put(in.g);
    s0.put(in.s0);
    dy.put(in.dy);
    ds.put(in.ds);
    CHECK(ferric_gdn_forward(s, q.p, k.p, v.p, b.p, g.p, s0.p, tape.p, l.tape - 1, y.p, stream) ==
          FERRIC_CUDA_ERR_INVALID_ARG);
    auto forward = [&] {
      CHECK(ferric_gdn_forward(s, q.p, k.p, v.p, b.p, g.p, s0.p, tape.p, l.tape, y.p, stream) ==
            FERRIC_CUDA_OK);
    };
    auto backward = [&] {
      CHECK(ferric_gdn_backward(s, q.p, k.p, v.p, b.p, g.p, tape.p, l.tape, dy.p, ds.p, d0.p, pq.p,
                                pk.p, l.partial_qk, pb.p, pg.p, l.partial_scalar, dq.p, dk.p, dv.p,
                                db.p, dg.p, stream) == FERRIC_CUDA_OK);
    };
    auto get = [&] {
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      Output out(z);
      y.get(out.y);
      tape.get(out.final, z.T * l.state);
      dq.get(out.dq);
      dk.get(out.dk);
      dv.get(out.dv);
      db.get(out.db);
      dg.get(out.dg);
      d0.get(out.ds0);
      return out;
    };
    forward();
    backward();
    auto actual = get(), expected = reference(z, in);
    forward();
    backward();
    auto replay = get();
    auto x = actual.leaves(), ref = expected.leaves(), again = replay.leaves();
    for (size_t i = 0; i < x.size(); ++i) {
      CHECK(relative(*x[i], *ref[i]) < 2e-5);
      CHECK(*x[i] == *again[i]);
    }
  }
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}
int main() try {
  FerricGdnLayout l{};
  CHECK(ferric_gdn_layout({0, 2, 3, 4}, &l) == FERRIC_CUDA_ERR_INVALID_ARG);
  test({7, 3, 13, 5});
  test({13, 4, 64, 32});
  test({128, 32, 128, 128});
  std::cout << "GDN device ABI: 3 shapes x 4 changing forward/reverse, nondefault stream and exact "
               "repeat PASS\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
