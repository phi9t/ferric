#include "active_spans.hpp"

#include <algorithm>
#include <cassert>
#include <random>
#include <vector>

int main() {
  std::mt19937 rng(5789);
  for(int trial=0;trial<500;++trial) {
    ActiveSpans plan;
    std::vector<bool> bitmap(5000);
    std::size_t pos=0;
    while(pos<bitmap.size()) {
      const auto length=std::min<std::size_t>(1+rng()%100,bitmap.size()-pos);
      if(rng()%4==0) {
        plan.add(pos,length);
        std::fill(bitmap.begin()+pos,bitmap.begin()+pos+length,true);
      }
      pos+=length;
    }
    std::size_t blocks=0;
    std::vector<bool> actual(bitmap.size());
    for(const auto& span:plan.spans) {
      assert(span.offset+span.length<=actual.size());
      assert(std::none_of(actual.begin()+span.offset,actual.begin()+span.offset+span.length,
                          [](bool b){return b;}));
      std::fill(actual.begin()+span.offset,actual.begin()+span.offset+span.length,true);
      blocks+=(span.length+ActiveSpans::chunk-1)/ActiveSpans::chunk;
      assert(span.ending_block==blocks);
    }
    assert(actual==bitmap);
  }
}
