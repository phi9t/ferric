#pragma once
#include <cstddef>
#include <cstdint>
struct Metric {std::int64_t sum;std::uint64_t count;};
static_assert(sizeof(Metric)==16);
using Compact=std::size_t(*)(const std::uint32_t*,const std::uint8_t*,std::size_t,std::uint32_t*);
using Reduce=void(*)(const std::int32_t*,const std::uint8_t*,std::size_t,const std::uint32_t*,std::size_t,Metric*);
extern "C" {
std::size_t rust_compact_branchy(const std::uint32_t*,const std::uint8_t*,std::size_t,std::uint32_t*);
std::size_t rust_compact_branchless(const std::uint32_t*,const std::uint8_t*,std::size_t,std::uint32_t*);
std::size_t rust_compact_simd(const std::uint32_t*,const std::uint8_t*,std::size_t,std::uint32_t*);
std::size_t cpp_compact_branchy(const std::uint32_t*,const std::uint8_t*,std::size_t,std::uint32_t*);
std::size_t cpp_compact_simd(const std::uint32_t*,const std::uint8_t*,std::size_t,std::uint32_t*);
void rust_reduce_branchy(const std::int32_t*,const std::uint8_t*,std::size_t,const std::uint32_t*,std::size_t,Metric*);
void rust_reduce_arithmetic(const std::int32_t*,const std::uint8_t*,std::size_t,const std::uint32_t*,std::size_t,Metric*);
void cpp_reduce_branchy(const std::int32_t*,const std::uint8_t*,std::size_t,const std::uint32_t*,std::size_t,Metric*);
void cpp_reduce_arithmetic(const std::int32_t*,const std::uint8_t*,std::size_t,const std::uint32_t*,std::size_t,Metric*);
void rust_reduce_simd(const std::int32_t*,const std::uint8_t*,std::size_t,const std::uint32_t*,std::size_t,Metric*);
void cpp_reduce_simd(const std::int32_t*,const std::uint8_t*,std::size_t,const std::uint32_t*,std::size_t,Metric*);
}
