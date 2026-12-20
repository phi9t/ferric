#include "kernels.h"
#if defined(__x86_64__)
#include <immintrin.h>
#endif
extern "C" __attribute__((noinline))
std::size_t cpp_compact_branchy(const std::uint32_t* __restrict x,const std::uint8_t* __restrict mask,std::size_t n,std::uint32_t* __restrict out){
    size_t c=0;for(size_t i=0;i<n;++i)if(mask[i])out[c++]=x[i];return c;
}
#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
static size_t compact_avx512(const std::uint32_t* x,const std::uint8_t* mask,size_t n,std::uint32_t* out){
    size_t c=0,i=0;
    for(;i+16<=n;i+=16){
        auto bits=_mm_cmpneq_epi8_mask(_mm_loadu_si128((const __m128i*)(mask+i)),_mm_setzero_si128());
        _mm512_mask_compressstoreu_epi32(out+c,bits,_mm512_loadu_si512(x+i));
        c+=__builtin_popcount(bits);
    }
    for(;i<n;++i)if(mask[i])out[c++]=x[i];return c;
}
#endif
extern "C" __attribute__((noinline))
std::size_t cpp_compact_simd(const std::uint32_t* __restrict x,const std::uint8_t* __restrict mask,size_t n,std::uint32_t* __restrict out){
#if defined(__x86_64__)
    if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vl")&&__builtin_cpu_supports("popcnt"))
        return compact_avx512(x,mask,n,out);
#endif
    return cpp_compact_branchy(x,mask,n,out);
}
template<bool Arithmetic> static void reduce(const std::int32_t* __restrict x,const std::uint8_t* __restrict mask,const std::uint32_t* __restrict offsets,size_t segments,Metric* __restrict out){
    for(size_t s=0;s<segments;++s){
        std::int64_t sum=0;std::uint64_t count=0;
        for(size_t i=offsets[s];i<offsets[s+1];++i){
            int keep=mask[i]!=0;
            if constexpr(Arithmetic){sum+=std::int64_t(x[i])*keep;count+=keep;}
            else if(keep){sum+=x[i];++count;}
        }
        out[s]={sum,count};
    }
}
extern "C" __attribute__((noinline))
void cpp_reduce_branchy(const std::int32_t*x,const std::uint8_t*m,size_t,const std::uint32_t*o,size_t s,Metric*y){reduce<false>(x,m,o,s,y);}
extern "C" __attribute__((noinline))
void cpp_reduce_arithmetic(const std::int32_t*x,const std::uint8_t*m,size_t,const std::uint32_t*o,size_t s,Metric*y){reduce<true>(x,m,o,s,y);}
#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
static void reduce_avx512(const std::int32_t*x,const std::uint8_t*mask,const std::uint32_t*offsets,size_t segments,Metric*out){
    for(size_t s=0;s<segments;++s){
        size_t i=offsets[s],r=offsets[s+1];
        __m512i acc0=_mm512_setzero_si512(),acc1=_mm512_setzero_si512();
        std::uint64_t count=0;
        while(i<r){
            size_t rem=(r-i)<16?(r-i):16;
            auto valid=static_cast<__mmask16>((1u<<rem)-1);
            auto m=_mm_maskz_loadu_epi8(valid,mask+i);
            auto bits=_mm_cmpneq_epi8_mask(m,_mm_setzero_si128());
            auto v=_mm512_maskz_loadu_epi32(bits,x+i);
            acc0=_mm512_add_epi64(acc0,_mm512_cvtepi32_epi64(_mm512_castsi512_si256(v)));
            acc1=_mm512_add_epi64(acc1,_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v,1)));
            count+=__builtin_popcount(bits);i+=rem;
        }
        out[s]={_mm512_reduce_add_epi64(_mm512_add_epi64(acc0,acc1)),count};
    }
}
#endif
extern "C" __attribute__((noinline))
void cpp_reduce_simd(const std::int32_t*x,const std::uint8_t*m,size_t n,const std::uint32_t*o,size_t s,Metric*y){
#if defined(__x86_64__)
    if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vl")&&__builtin_cpu_supports("popcnt")){
        reduce_avx512(x,m,o,s,y);return;
    }
#endif
    cpp_reduce_arithmetic(x,m,n,o,s,y);
}
