// Host-native PMU experiment. Preserve the preceding three-variant harness.
#include "kernel.h"
#include "../cpu_data_kernels/pmu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <vector>
#include <string>
#include <sched.h>
using I=std::int32_t; using L=std::int64_t;
constexpr size_t max_n=65536;
constexpr std::array<const char*,6> names{"rust_safe","rust_unsafe","cpp_unchecked","rust_packed","rust_twopass","rust_unified"};
constexpr std::array<Kernel,6> kernels{rust_safe,rust_unsafe,cpp_unchecked,rust_packed,rust_twopass,rust_unified};
constexpr std::array<const char*,6> dist{"random","ascending","descending","duplicates","alternating","constant"};
volatile std::uint64_t sink=0;
std::uint64_t rng(std::uint64_t& s){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
std::vector<I> data(size_t n,size_t d,std::uint64_t& s) {
    std::vector<I> a(n);
    for(size_t i=0;i<n;++i) switch(d){
    case 0: a[i]=I(rng(s)%2000000001)-1000000000;break;
    case 1: a[i]=I(i);break;
    case 2: a[i]=-I(i);break;
    case 3: a[i]=I(rng(s)%8)-4;break;
    case 4: a[i]=i%2?-1000000000:1000000000;break;
    default:a[i]=7;break;
    }
    return a;
}
L quadratic(const std::vector<I>& a) {
    L result=0; for(size_t i=0;i<a.size();++i){
        I lo=a[i],hi=a[i];
        for(size_t j=i+1;j<a.size();++j){lo=std::min(lo,a[j]);hi=std::max(hi,a[j]);result+=L(hi)-L(lo);}
    } return result;
}
// Independent contribution formulation, using index stacks and wide arithmetic.
L contribution(const std::vector<I>& a) {
    auto sum=[&](bool max){
        std::vector<size_t> stack;
        __int128 result=0;
        for(size_t r=0;r<=a.size();++r) {
            while(!stack.empty() && (r==a.size() || (max?a[stack.back()]<=a[r]:a[stack.back()]>=a[r]))) {
                auto i=stack.back(); stack.pop_back();
                auto l=stack.empty()?0:stack.back()+1;
                result+=__int128(a[i])*(i+1-l)*(r-i);
            }
            if(r<a.size())stack.push_back(r);
        } return result;
    };
    __int128 x=sum(true)-sum(false);
    if(x<0||x>INT64_MAX) throw std::runtime_error("reference overflow");
    return L(x);
}
void verify(){
    std::vector<Entry> hi(max_n),lo(max_n);
    size_t cases=0;
    auto check=[&](const std::vector<I>&a,L want){
        for(size_t k=0;k<kernels.size();++k) {
            auto got=kernels[k](a.data(),a.size(),hi.data(),lo.data());
            if(got!=want) throw std::runtime_error(std::string(names[k])+" correctness n="+std::to_string(a.size())+" got="+std::to_string(got)+" want="+std::to_string(want));
        }
        ++cases;
    };
    const I alphabet[]={INT32_MIN,-1,0,1,INT32_MAX};
    size_t count=1;
    for(size_t n=0;n<=7;++n,count*=5) for(size_t code=0;code<count;++code){
        auto c=code; std::vector<I>a(n);for(auto&x:a){x=alphabet[c%5];c/=5;}check(a,quadratic(a));
    }
    std::uint64_t seed=123456789;
    for(size_t n:{32,128,1000,4096,65536})for(size_t d=0;d<dist.size();++d)for(int rep=0;rep<4;++rep){
        auto a=data(n,d,seed);auto want=contribution(a);
        if(n<=1000 && want!=quadratic(a))throw std::runtime_error("oracle disagreement");
        check(a,want);
    }
    std::vector<I> extreme(max_n); for(size_t i=0;i<extreme.size();++i)extreme[i]=i%2?INT32_MAX:INT32_MIN;
    check(extreme,contribution(extreme));
    std::cerr<<"verified "<<cases<<" cases per range kernel\n";
}
int main(int argc,char**argv){
    verify(); if(argc>1&&std::string(argv[1])=="verify")return 0;
    size_t elements=argc>1?std::stoull(argv[1]):4000000;
    size_t rounds=argc>2?std::stoull(argv[2]):6;
    if(elements<max_n||rounds==0)return 2;
    std::cout<<"n,distribution,variant,round,elements,ns_per_element,cycles,instructions,branches,branch_misses,cache_misses,l1d_load_misses,enabled_ns,running_ns,cpu_start,cpu_end\n";
    std::cout<<std::fixed<<std::setprecision(6);
    for(size_t n:{1000,4096,65536})for(size_t d=0;d<dist.size();++d){
        std::uint64_t seed=999+n*43+d;
        // Cap the working set at 16 MiB; random inputs are not regenerated while counting.
        size_t batch=std::min<size_t>(64,4194304/n);
        std::vector<std::vector<I>> a; for(size_t j=0;j<batch;++j)a.push_back(data(n,d,seed));
        std::vector<Entry> hi(n),lo(n);
        size_t reps=elements/n;
        auto run=[&](Kernel f,size_t count){
            std::uint64_t sum=0;for(size_t i=0;i<count;++i) sum+=std::uint64_t(f(a[i%batch].data(),n,hi.data(),lo.data()));sink=sum;
        };
        for(size_t r=0;r<rounds;++r)for(size_t j=0;j<kernels.size();++j){
            size_t k=(r+j)%kernels.size();Pmu pmu;run(kernels[k],batch);
            auto cpu0=sched_getcpu();auto t0=std::chrono::steady_clock::now();
            pmu.start();run(kernels[k],reps);auto p=pmu.stop();
            auto t1=std::chrono::steady_clock::now();auto cpu1=sched_getcpu();
            auto count=reps*n;auto ns=std::chrono::duration<double,std::nano>(t1-t0).count()/double(count);
            std::cout<<n<<","<<dist[d]<<","<<names[k]<<","<<r<<","<<count<<","<<ns;
            for(auto v:p.counts)std::cout<<","<<v;
            std::cout<<","<<p.enabled<<","<<p.running<<","<<cpu0<<","<<cpu1<<"\n";
        }
    }
}
