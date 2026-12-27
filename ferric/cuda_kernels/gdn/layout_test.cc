#include "ferric/cuda_kernels/gdn/layout.hh"

#include <cassert>
#include <climits>
int main() {
  using ferric::cuda_kernels::GdnLayout;
  FerricGdnLayout r{};
  assert(GdnLayout({128, 32, 128, 128}, r));
  assert(r.qk == 524288 && r.value == 524288 && r.scalar == 4096);
  assert(r.state == 524288 && r.tape == 67633152 && r.partial_qk == 67108864 &&
         r.partial_scalar == 524288);
  assert(GdnLayout({7, 3, 13, 5}, r));
  assert(r.qk == 273 && r.value == 105 && r.state == 195 && r.tape == 1560);
  assert(!GdnLayout({0, 1, 1, 1}, r));
  assert(!GdnLayout({1, -1, 1, 1}, r));
  assert(!GdnLayout({1, INT_MAX, 1, INT_MAX}, r));
  assert(!GdnLayout({INT_MAX, 1, INT_MAX, 1}, r));
}
