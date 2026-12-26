#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

struct UpdateSpan {
  std::size_t offset;
  std::size_t length;
  std::size_t ending_block;
};

class ActiveSpans {
 public:
  static constexpr std::size_t chunk=32768;
  void add(std::size_t offset,std::size_t length) {
    if (!length) return;
    if (!spans.empty() && spans.back().offset+spans.back().length>offset) {
      throw std::logic_error("active ranges overlap or are unordered");
    }
    std::size_t ending=spans.empty()?0:spans.back().ending_block;
    if (!spans.empty() && spans.back().offset+spans.back().length==offset) {
      auto& tail=spans.back();
      const auto past=(tail.length+chunk-1)/chunk;
      tail.length+=length;
      tail.ending_block=ending-past+(tail.length+chunk-1)/chunk;
    } else {
      spans.push_back({offset,length,ending+(length+chunk-1)/chunk});
    }
  }

  std::vector<UpdateSpan> spans;
};
