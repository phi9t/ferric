#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
struct Shape {
  int T, H, K, V;
  size_t qn() const { return size_t(T) * H * K; }
  size_t vn() const { return size_t(T) * H * V; }
  size_t hn() const { return size_t(T) * H; }
  size_t sn() const { return size_t(H) * V * K; }
  size_t q(int t, int h, int k) const { return (size_t(t) * H + h) * K + k; }
  size_t v(int t, int h, int v) const { return (size_t(t) * H + h) * V + v; }
  size_t x(int t, int h) const { return size_t(t) * H + h; }
  size_t s(int t, int h, int v, int k) const { return ((size_t(t) * H + h) * V + v) * K + k; }
};
struct Input {
  std::vector<float> q, k, v, b, g, s0, dy, ds;
  explicit Input(Shape a)
      : q(a.qn()), k(a.qn()), v(a.vn()), b(a.hn()), g(a.hn()), s0(a.sn()), dy(a.vn()), ds(a.sn()) {}
};
struct Output {
  std::vector<float> y, final, dq, dk, dv, db, dg, ds0;
  explicit Output(Shape a)
      : y(a.vn()),
        final(a.sn()),
        dq(a.qn()),
        dk(a.qn()),
        dv(a.vn()),
        db(a.hn()),
        dg(a.hn()),
        ds0(a.sn()) {}
  std::vector<const std::vector<float>*> leaves() const {
    return {&y, &final, &dq, &dk, &dv, &db, &dg, &ds0};
  }
};
inline Output reference(Shape a, const Input& u) {
  Output r(a);
  std::vector<double> tape((a.T + 1) * a.sn()), dq(a.qn()), dk(a.qn()), db(a.hn()), dg(a.hn()),
      ds(u.ds.begin(), u.ds.end());
  std::copy(u.s0.begin(), u.s0.end(), tape.begin());
  for (int t = 0; t < a.T; ++t)
    for (int h = 0; h < a.H; ++h)
      for (int v = 0; v < a.V; ++v) {
        const double decay = std::exp(double(u.g[a.x(t, h)])), beta = u.b[a.x(t, h)];
        double mem = 0;
        for (int k = 0; k < a.K; ++k)
          mem += tape[a.s(t, h, v, k)] * decay * u.k[a.q(t, h, k)];
        const double delta = (u.v[a.v(t, h, v)] - mem) * beta;
        double y = 0;
        for (int k = 0; k < a.K; ++k) {
          double next = tape[a.s(t, h, v, k)] * decay + u.k[a.q(t, h, k)] * delta;
          tape[a.s(t + 1, h, v, k)] = next;
          y += next * u.q[a.q(t, h, k)];
        }
        r.y[a.v(t, h, v)] = float(y);
      }
  std::copy(tape.begin() + a.T * a.sn(), tape.end(), r.final.begin());
  for (int t = a.T - 1; t >= 0; --t)
    for (int h = 0; h < a.H; ++h)
      for (int v = 0; v < a.V; ++v) {
        const double decay = std::exp(double(u.g[a.x(t, h)])), beta = u.b[a.x(t, h)],
                     dy = u.dy[a.v(t, h, v)];
        double mem = 0, ddelta = 0;
        for (int k = 0; k < a.K; ++k) {
          const auto s = a.s(0, h, v, k), q = a.q(t, h, k);
          mem += tape[a.s(t, h, v, k)] * decay * u.k[q];
          dq[q] += tape[a.s(t + 1, h, v, k)] * dy;
          ds[s] += u.q[q] * dy;
          ddelta += ds[s] * u.k[q];
        }
        double delta = (u.v[a.v(t, h, v)] - mem) * beta, dm = -ddelta * beta;
        r.dv[a.v(t, h, v)] = float(-dm);
        db[a.x(t, h)] += ddelta * (u.v[a.v(t, h, v)] - mem);
        for (int k = 0; k < a.K; ++k) {
          auto s = a.s(0, h, v, k), q = a.q(t, h, k);
          const double old = tape[a.s(t, h, v, k)];
          dk[q] += ds[s] * delta + old * decay * dm;
          double d = ds[s] + u.k[q] * dm;
          dg[a.x(t, h)] += d * old * decay;
          ds[s] = d * decay;
        }
      }
  std::copy(dq.begin(), dq.end(), r.dq.begin());
  std::copy(dk.begin(), dk.end(), r.dk.begin());
  std::copy(db.begin(), db.end(), r.db.begin());
  std::copy(dg.begin(), dg.end(), r.dg.begin());
  std::copy(ds.begin(), ds.end(), r.ds0.begin());
  return r;
}
inline double relative(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size())
    throw std::runtime_error("shape");
  double e = 0, x = 0, y = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
      throw std::runtime_error("nonfinite");
    double d = double(a[i]) - b[i];
    e += d * d;
    x += double(a[i]) * a[i];
    y += double(b[i]) * b[i];
  }
  return std::sqrt(e) / std::max({std::sqrt(x), std::sqrt(y), 1e-20});
}
