#include "kernel.h"
#include <climits>

extern "C" __attribute__((noinline))
std::int64_t cpp_unchecked(const std::int32_t* __restrict a, std::size_t n,
                          Entry* __restrict hi, Entry* __restrict lo) {
    if (n == 0) return 0;
    std::size_t h = 0, l = 0;
    Entry high{INT32_MAX, 0}, low{INT32_MIN, 0};
    std::int32_t prev = a[0], hs = 0, ls = 0;
    std::int64_t range = 0, ans = 0;
    for (size_t j = 1; j < n; ++j) {
        auto x = a[j];
        auto i = static_cast<std::int32_t>(j);
        if (x > prev) {
            lo[l] = low;
            ++l;
            low = {prev, ls};
            ls = i;
            range += (std::int64_t(x) - std::int64_t(prev)) * std::int64_t(i - hs);
            while (high.value < x) {
                range += (std::int64_t(x) - std::int64_t(high.value)) *
                         std::int64_t(hs - high.start);
                hs = high.start;
                --h;
                high = hi[h];
            }
        } else if (x < prev) {
            hi[h] = high;
            ++h;
            high = {prev, hs};
            hs = i;
            range += (std::int64_t(prev) - std::int64_t(x)) * std::int64_t(i - ls);
            while (low.value > x) {
                range += (std::int64_t(low.value) - std::int64_t(x)) *
                         std::int64_t(ls - low.start);
                ls = low.start;
                --l;
                low = lo[l];
            }
        }
        prev = x;
        ans += range;
    }
    return ans;
}
