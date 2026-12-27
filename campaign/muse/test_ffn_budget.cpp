#include "ffn_budget.hpp"
#include <cassert>

int main() {
  constexpr std::size_t available512=80000000000ULL-68175877144ULL;
  constexpr std::size_t available1024=80000000000ULL-70051128344ULL;
  assert(feedforward_cache_layers("",52,149946368,available512)==52);
  assert(feedforward_cache_layers("26",52,299892736,available1024)==26);
  try { feedforward_cache_layers("27",52,299892736,available1024); assert(false); }
  catch(const std::runtime_error&) {}
  try { feedforward_cache_layers("26x",52,299892736,available1024); assert(false); }
  catch(const std::invalid_argument&) {}
  try { feedforward_cache_layers("53",52,149946368,available512); assert(false); }
  catch(const std::invalid_argument&) {}
}
