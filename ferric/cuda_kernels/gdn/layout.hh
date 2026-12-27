#pragma once
#include "ferric/cuda/gdn.h"

#include <climits>
#include <cstddef>
#include <limits>

namespace ferric::cuda_kernels {
inline bool Product(size_t a, size_t b, size_t& out) {
  if (a && b > std::numeric_limits<size_t>::max() / a)
    return false;
  out = a * b;
  return true;
}
inline bool GdnLayout(FerricGdnShape z, FerricGdnLayout& r) {
  if (z.tokens <= 0 || z.heads <= 0 || z.key_dim <= 0 || z.value_dim <= 0)
    return false;
  size_t cols, threads;
  if (!Product(z.heads, z.value_dim, cols) || !Product(cols, 32, threads) ||
      threads > INT_MAX - 127)
    return false;
  if (!Product(z.tokens, z.heads, r.scalar) || r.scalar > INT_MAX - 127 ||
      !Product(r.scalar, z.key_dim, r.qk) || r.qk > INT_MAX - 127 ||
      !Product(r.scalar, z.value_dim, r.value) || !Product(cols, z.key_dim, r.state) ||
      !Product(size_t(z.tokens) + 1, r.state, r.tape) || !Product(z.tokens, r.state, r.partial_qk))
    return false;
  r.partial_scalar = r.value;
  return r.tape <= std::numeric_limits<size_t>::max() / sizeof(float);
}
}  // namespace ferric::cuda_kernels
