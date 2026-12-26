#include "ferric_router.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

int main() {
    float logits[] = {1.2f, -0.1f, 0.9f, 2.1f, 0.5f};
    float dmass[] = {0.7f, -0.2f, 1.4f}, grad[5] = {};
    auto r = ferric::route(logits, 5, 3);
    assert((r.expert == std::vector<int>{3, 0, 2}));
    auto score = [&] {
        auto trial = ferric::route(logits, 5, 3);
        return std::inner_product(trial.mass.begin(), trial.mass.end(), dmass, 0.0f);
    };
    ferric::router_vjp(r, dmass, grad, 5);
    for (int i = 0; i < 5; ++i) {
        float old = logits[i], eps = 0.001f;
        logits[i] = old + eps;
        float plus = score();
        logits[i] = old - eps;
        float minus = score();
        logits[i] = old;
        assert(std::abs((plus - minus) / (2 * eps) - grad[i]) < 0.00015f);
    }
    assert(grad[1] == 0 && grad[4] == 0);
    const float ties[] = {0, 1, 1, 1, 0};
    r = ferric::route(ties, 5, 2);
    assert((r.expert == std::vector<int>{1, 2}) && r.cutoff == 0 && r.mass[0] == 0.5f);
    logits[0] = std::numeric_limits<float>::infinity();
    try {
        ferric::route(logits, 5, 2);
        return 1;
    } catch (const std::invalid_argument&) {}
}
