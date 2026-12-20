#pragma once
#include <cstddef>
#include <cstdint>

struct Entry {
    std::int32_t value;
    std::int32_t start;
};
static_assert(sizeof(Entry) == 8);
using Kernel = std::int64_t (*)(const std::int32_t*, std::size_t, Entry*, Entry*);
extern "C" std::int64_t rust_safe(const std::int32_t*, std::size_t, Entry*, Entry*);
extern "C" std::int64_t rust_unsafe(const std::int32_t*, std::size_t, Entry*, Entry*);
extern "C" std::int64_t cpp_unchecked(const std::int32_t*, std::size_t, Entry*, Entry*);
