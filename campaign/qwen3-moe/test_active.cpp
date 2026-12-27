#include "active_spans.hpp"
#include <cassert>

int main(){
  ActiveSpans p;
  p.add(0,100);
  p.add(100,100);
  p.add(201,32769);
  p.add(32970,0);
  assert(p.spans.size()==2);
  assert(p.spans[0].length==200 && p.spans[0].ending_block==1);
  assert(p.spans[1].length==32769 && p.spans[1].ending_block==3);
  bool caught=false;
  try {p.add(32969,100);} catch(const std::logic_error&) {caught=true;}
  assert(caught);
}
