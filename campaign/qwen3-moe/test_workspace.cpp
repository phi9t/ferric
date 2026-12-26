#include "gradient_workspace.hpp"

#include <array>
#include <cassert>
#include <numeric>

struct Dimensions {
    std::size_t h, f, q, k, d, experts, v;
};

int main() {
    for (const auto& s : std::array<Dimensions, 3>{{
        {2048,768,32,4,128,128,151936},
        {64,64,4,2,32,8,1024},
        {256,256,8,2,64,64,512}
    }}) {
        const std::array<std::size_t,11> layer{{
            s.h,s.h*s.q*s.d,s.h*s.k*s.d,s.h*s.k*s.d,s.d,s.d,
            s.h*s.q*s.d,s.h,s.experts*s.h,s.experts*2*s.f*s.h,s.experts*s.f*s.h
        }};
        const auto layer_size=std::accumulate(layer.begin(),layer.end(),std::size_t{0});
        const auto head_size=s.h+s.h*s.v;
        const auto scratch=layer_workspace_elements(s);
        assert(scratch==std::max(layer_size,head_size));
        std::size_t offset=0;
        for(auto elements:layer) {
            assert(elements>0 && elements<=scratch-offset);
            offset+=elements;
        }
        assert(offset==layer_size);
    }
}
