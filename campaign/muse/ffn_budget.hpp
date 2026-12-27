#pragma once

#include <charconv>
#include <cstddef>
#include <stdexcept>
#include <string_view>

inline int feedforward_cache_layers(std::string_view requested, int depth,
                                    std::size_t layer_bytes, std::size_t free_bytes) {
  constexpr std::size_t reserve=2ULL*1024*1024*1024;
  int count=depth;
  if(!requested.empty()) {
    const char* end=requested.data()+requested.size();
    auto parsed=std::from_chars(requested.data(),end,count);
    if(parsed.ec!=std::errc{} || parsed.ptr!=end)
      throw std::invalid_argument("retained layer count must be an integer");
  }
  if(count<1 || count>depth)
    throw std::invalid_argument("retained layer count outside model depth");
  if(layer_bytes==0 || free_bytes<=reserve ||
     std::size_t(count)>(free_bytes-reserve)/layer_bytes)
    throw std::runtime_error("retained workspace needs device headroom");
  return count;
}
