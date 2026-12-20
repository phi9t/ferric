#include "kernel.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#if defined(__x86_64__)
#include <x86intrin.h>
#endif
#if defined(__APPLE__)
#include <pthread.h>
#endif

using I = std::int32_t;
using L = std::int64_t;
constexpr std::array<const char*,3> names{"rust_safe","rust_unsafe","cpp_unchecked"};
constexpr std::array<Kernel,3> kernels{rust_safe,rust_unsafe,cpp_unchecked};
constexpr std::array<const char*,6> distributions{"random","ascending","descending","duplicates","alternating","constant"};
constexpr size_t batch = 64;
volatile std::uint64_t sink = 0;
std::uint64_t rng(std::uint64_t& s) { s ^= s<<13; s ^= s>>7; s ^= s<<17; return s; }
std::vector<I> data(size_t n, size_t k, std::uint64_t& s) {
    std::vector<I> a(n);
    for (size_t i=0; i<n; ++i) {
        switch(k) {
        case 0: a[i]=I(rng(s)%2000000001)-1000000000; break;
        case 1: a[i]=I(i); break;
        case 2: a[i]=-I(i); break;
        case 3: a[i]=I(rng(s)%8)-4; break;
        case 4: a[i]=i%2? -1000000000:1000000000; break;
        default: a[i]=7; break;
        }
    }
    return a;
}
L oracle(const std::vector<I>& a) {
    L ans=0;
    for(size_t i=0; i<a.size(); ++i) {
        I lo=a[i],hi=a[i];
        for(size_t j=i+1; j<a.size(); ++j) {
            lo=std::min(lo,a[j]); hi=std::max(hi,a[j]);
            ans+=L(hi)-L(lo);
        }
    }
    return ans;
}
void verify() {
    std::array<Entry,1000> hi{},lo{};
    size_t cases=0;
    auto check=[&](const std::vector<I>& a) {
        auto want=oracle(a);
        for(size_t k=0;k<kernels.size();++k) {
            auto got=kernels[k](a.data(),a.size(),hi.data(),lo.data());
            if(got!=want) {
                std::cerr<<"FAIL "<<names[k]<<" n="<<a.size()<<" got="<<got<<" want="<<want<<"\n";
                std::exit(2);
            }
        }
        ++cases;
    };
    const I alphabet[]={INT32_MIN,-1,0,1,INT32_MAX};
    size_t count=1;
    for(size_t n=0;n<=7;++n,count*=5) {
        for(size_t code=0;code<count;++code) {
            auto c=code;
            std::vector<I> a(n);
            for(auto& x:a) { x=alphabet[c%5]; c/=5; }
            check(a);
        }
    }
    std::uint64_t seed=123456789;
    for(size_t n:{1,2,7,32,127,1000})
        for(size_t k=0;k<6;++k)
            for(int rep=0;rep<12;++rep) check(data(n,k,seed));
    std::cerr<<"verified "<<cases<<" oracle cases per kernel\n";
}
std::uint64_t ref_ticks() {
#if defined(__x86_64__)
    unsigned aux;
    auto t=__rdtscp(&aux);
    _mm_lfence();
    return t; // invariant reference-clock ticks, NOT core cycles
#else
    return 0;
#endif
}
std::vector<std::vector<I>> inputs(size_t n,size_t k) {
    std::uint64_t seed=999+n*43+k;
    std::vector<std::vector<I>> a;
    for(size_t j=0;j<batch;++j) a.push_back(data(n,k,seed));
    return a;
}
struct Sample { double ns, tsc; };
Sample sample(Kernel f,const std::vector<std::vector<I>>& a,size_t reps) {
    std::array<Entry,1000> hi{},lo{};
    std::uint64_t sum=0;
    auto start=std::chrono::steady_clock::now();
    auto t0=ref_ticks();
    for(size_t i=0;i<reps;++i) {
        const auto& x=a[i%batch];
        sum+=std::uint64_t(f(x.data(),x.size(),hi.data(),lo.data()));
    }
    auto t1=ref_ticks();
    auto stop=std::chrono::steady_clock::now();
    sink=sum;
    auto denom=double(reps)*a[0].size();
    return {std::chrono::duration<double,std::nano>(stop-start).count()/denom, double(t1-t0)/denom};
}
int main(int argc,char**argv) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);
#endif
    std::cout<<std::fixed<<std::setprecision(6);
    if(argc==2 && std::string(argv[1])=="verify") { verify(); return 0; }
    if(argc==6 && std::string(argv[1])=="counter") {
        auto k=std::stoul(argv[2]),n=std::stoul(argv[3]),d=std::stoul(argv[4]);
        auto elements=std::stoull(argv[5]);
        if(k>=3||n==0||n>1000||d>=6||elements<n) return 2;
        auto a=inputs(n,d);
        auto reps=elements/n;
        auto s=sample(kernels[k],a,reps);
        std::cout<<names[k]<<","<<n<<","<<distributions[d]<<","<<reps*n<<","<<s.ns<<","<<s.tsc<<"\n";
        return 0;
    }
    verify();
    size_t elements_per_sample=2000000;
    if(const char* v=std::getenv("ELEMENTS_PER_SAMPLE")) elements_per_sample=std::stoull(v);
    if(elements_per_sample<1000) return 2;
    std::cout<<"n,distribution,variant,round,ns_per_element,reference_ticks_per_element\n";
    for(size_t n:{32,128,1000}) for(size_t k=0;k<6;++k) {
        auto a=inputs(n,k);
        size_t reps=elements_per_sample/n;
        for(auto f:kernels) sample(f,a,100000/n);
        for(int round=0;round<12;++round) {
            // All six order permutations equally represented; reverse every 3 rounds.
            for(int j=0;j<3;++j) {
                auto idx=(round%3+(round/3%2 ? 3-j : j))%3;
                auto s=sample(kernels[idx],a,reps);
                std::cout<<n<<","<<distributions[k]<<","<<names[idx]<<","<<round<<","<<s.ns<<","<<s.tsc<<"\n";
            }
        }
    }
}
