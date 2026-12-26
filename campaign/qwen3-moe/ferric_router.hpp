#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ferric {
struct Route {
    std::vector<int> expert;
    std::vector<float> mass;
    float cutoff;
};

inline Route route(const float* logits, int experts, int topk) {
    if (topk <= 0 || topk >= experts ||
        !std::all_of(logits, logits + experts, [](float x) { return std::isfinite(x); })) {
        throw std::invalid_argument("invalid router row");
    }
    std::vector<int> order(experts);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + topk + 1, order.end(),
                      [logits](int a, int b) {
                          return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
                      });
    Route r{{order.begin(), order.begin() + topk}, std::vector<float>(topk),
            logits[order[topk - 1]] - logits[order[topk]]};
    float total = 0.0f;
    for (int i = 0; i < topk; ++i) {
        r.mass[i] = std::exp(logits[order[i]] - logits[order[0]]);
        total += r.mass[i];
    }
    for (float& p : r.mass) p /= total;
    return r;
}

// Top-k is piecewise constant. The pullback is defined on the selected branch.
inline void router_vjp(const Route& route, const float* dmass, float* dlogits, int experts) {
    std::fill(dlogits, dlogits + experts, 0.0f);
    float mean = std::inner_product(route.mass.begin(), route.mass.end(), dmass, 0.0f);
    for (std::size_t i = 0; i < route.mass.size(); ++i)
        dlogits[route.expert[i]] = route.mass[i] * (dmass[i] - mean);
}
}
