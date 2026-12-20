#include "kernels.h"
#include "pmu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
#include <sched.h>
volatile std::uint64_t sink=0;
std::uint64_t rng(std::uint64_t&s){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
constexpr std::array<Compact,5> compact{rust_compact_branchy,rust_compact_branchless,rust_compact_simd,cpp_compact_branchy,cpp_compact_simd};
constexpr std::array<const char*,5> cn{"rust_branchy","rust_branchless","rust_avx512","cpp_branchy","cpp_avx512"};
constexpr std::array<Reduce,6> reduce{rust_reduce_branchy,rust_reduce_arithmetic,cpp_reduce_branchy,cpp_reduce_arithmetic,rust_reduce_simd,cpp_reduce_simd};
constexpr std::array<const char*,6> rn{"rust_branchy","rust_arithmetic","cpp_branchy","cpp_arithmetic","rust_avx512","cpp_avx512"};
void record(const char* kernel,const char* variant,size_t n,int density,size_t segment,int round,size_t count,double ns,PmuResult p,int cpu0,int cpu1){
    std::cout<<kernel<<","<<variant<<","<<n<<","<<density<<","<<segment<<","<<round<<","<<count<<","<<ns;
    for(auto v:p.counts)std::cout<<","<<v;
    std::cout<<","<<p.enabled<<","<<p.running<<","<<cpu0<<","<<cpu1<<"\n";
}
template<class F> void measure(F f,const char* kernel,const char* variant,size_t n,int density,size_t segment,int r,size_t reps){
    f(); Pmu pmu; int cpu0=sched_getcpu();auto t0=std::chrono::steady_clock::now();
    pmu.start();for(size_t i=0;i<reps;++i)f();auto p=pmu.stop();
    auto t1=std::chrono::steady_clock::now();int cpu1=sched_getcpu();
    record(kernel,variant,n,density,segment,r,n*reps,std::chrono::duration<double,std::nano>(t1-t0).count()/double(n*reps),p,cpu0,cpu1);
}
void compact_case(size_t n,int density,int rounds,bool verify_only){
    std::uint64_t s=1234567+n+density;
    std::vector<std::uint32_t>x(n),out(n),want;
    std::vector<std::uint8_t>mask(n);
    for(size_t i=0;i<n;++i){x[i]=rng(s);mask[i]=rng(s)%100<unsigned(density)?std::uint8_t(1+(i%255)):0;if(mask[i])want.push_back(x[i]);}
    for(size_t k=0;k<compact.size();++k){
        auto got=compact[k](x.data(),mask.data(),n,out.data());
        if(got!=want.size()||!std::equal(want.begin(),want.end(),out.begin()))throw std::runtime_error(std::string("compact failed ")+cn[k]);
    }
    if(verify_only)return;
    size_t reps=std::max<size_t>(1,16000000/n);
    for(int r=0;r<rounds;++r)for(size_t j=0;j<compact.size();++j){
        size_t k=(r+j)%compact.size();
        auto f=[&]{auto c=compact[k](x.data(),mask.data(),n,out.data());sink=c+(c?out[c-1]:0);};
        measure(f,"compact",cn[k],n,density,0,r,reps);
    }
}
void reduce_case(size_t n,int density,size_t seg,int rounds,bool verify_only){
    std::uint64_t s=7654321+n+density+seg;
    std::vector<std::int32_t>x(n);std::vector<std::uint8_t>mask(n);
    std::vector<std::uint32_t>offsets{0};
    for(size_t i=0;i<n;++i){x[i]=std::int32_t(rng(s)%2000001)-1000000;mask[i]=rng(s)%100<unsigned(density)?std::uint8_t(1+i%255):0;}
    while(offsets.back()<n){size_t count=1+rng(s)%(2*seg);offsets.push_back(std::min<size_t>(n,offsets.back()+count));}
    size_t segments=offsets.size()-1;
    std::vector<Metric>out(segments),want(segments);
    for(size_t j=0;j<segments;++j)for(size_t i=offsets[j];i<offsets[j+1];++i)if(mask[i]){want[j].sum+=x[i];++want[j].count;}
    for(size_t k=0;k<reduce.size();++k){
        reduce[k](x.data(),mask.data(),n,offsets.data(),segments,out.data());
        for(size_t j=0;j<segments;++j)if(out[j].sum!=want[j].sum||out[j].count!=want[j].count)throw std::runtime_error(std::string("reduce failed ")+rn[k]);
    }
    if(verify_only)return;
    size_t reps=std::max<size_t>(1,16000000/n);
    for(int r=0;r<rounds;++r)for(size_t j=0;j<reduce.size();++j){
        size_t k=(r+j)%reduce.size();
        auto f=[&]{reduce[k](x.data(),mask.data(),n,offsets.data(),segments,out.data());sink=out.back().count+std::uint64_t(out.back().sum);};
        measure(f,"segmented_reduce",rn[k],n,density,seg,r,reps);
    }
}
int main(int argc,char**argv){
    int rounds=argc>1?std::stoi(argv[1]):5;
    if(rounds<=0)return 2;
    for(size_t n:{0,1,15,16,17,31,32,33,1000})for(int d:{0,10,50,90,100}){compact_case(n,d,rounds,true);reduce_case(n,d,16,rounds,true);}
    // Empty segments and extreme signed values are valid for ragged evaluation.
    const std::int32_t x[]{INT32_MIN,INT32_MAX,-1};
    const std::uint8_t mask[]{255,1,0};
    const std::uint32_t offsets[]{0,0,2,2,3,3};
    const Metric want[]{{0,0},{-1,2},{0,0},{0,0},{0,0}};
    for(auto f:reduce){Metric got[5]{};f(x,mask,3,offsets,5,got);for(size_t j=0;j<5;++j)
        if(got[j].sum!=want[j].sum||got[j].count!=want[j].count)throw std::runtime_error("empty segment");
        const std::uint32_t z[]{0,0};Metric empty{1,1};f(nullptr,nullptr,0,z,1,&empty);
        if(empty.sum||empty.count)throw std::runtime_error("zero-element reduction");
    }
    std::cerr<<"45 tail/density cases per operation, empty segments and signed extremes; verify every timed input against independent scalar reference\n";
    std::cout<<"kernel,variant,n,density,segment,round,elements,ns_per_element,cycles,instructions,branches,branch_misses,cache_misses,l1d_load_misses,enabled_ns,running_ns,cpu_start,cpu_end\n"<<std::fixed<<std::setprecision(6);
    for(size_t n:{65537,4194304,16777216})for(int d:{10,50,90})compact_case(n,d,rounds,false);
    for(size_t seg:{16,128,1024})for(int d:{10,50,90})reduce_case(4194304,d,seg,rounds,false);
}
