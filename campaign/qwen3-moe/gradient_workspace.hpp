#pragma once

#include <algorithm>
#include <cstddef>

template<class Shape>
constexpr std::size_t layer_workspace_elements(const Shape& s) {
    const std::size_t h=s.h, f=s.f, e=s.experts;
    const std::size_t attention=2*h*(s.q+s.k)*s.d+2*s.d+2*h;
    const std::size_t experts=e*h*(3*f+1);
    const std::size_t head=std::size_t(s.v)*h+h;
    return std::max(attention+experts,head);
}
