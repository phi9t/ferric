// Independent CUDA / cuBLAS Qwen3 MoE causal LM. Arguments: DATA OUT.
// nvcc --cudart=shared --cudadevrt=none -std=c++17 -O3 -arch=sm_80 -Xcompiler=-pthread native.cu -lcublas -o runner
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include "gradient_workspace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <unistd.h>

using B = __nv_bfloat16;
using Clock = std::chrono::steady_clock;
using std::string;
constexpr int threads = 256;

void ensure(bool test, const string& why) {
  if (!test) throw std::runtime_error(why);
}
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void check(cublasStatus_t e) {
  if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error " + std::to_string(int(e)));
}
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
int blocks(size_t n) { return int((n+threads-1)/threads); }

struct Pool {
  std::vector<void*> owned;
  size_t bytes = 0;
  template<class T=B> T* alloc(size_t n) {
    T* p;
    check(cudaMalloc(&p, n*sizeof(T)));
    bytes += n*sizeof(T);
    owned.push_back(p);
    return p;
  }
  ~Pool() { for (void* p : owned) cudaFree(p); }
};

struct Spec {
  int t,h,f,l,q,k,d,v,experts,topk,steps,warm;
  float lr;
  explicit Spec(const string& path) {
    std::ifstream in(path + "/spec.txt");
    ensure(bool(in >> t >> h >> f >> l >> q >> k >> d >> v >> experts >> topk >> steps >> warm >> lr),
           "bad spec");
    ensure(t>0 && t<=4096 && h>0 && h<=16384 && f>0 && f<=65536 &&
           l>0 && l<=128 && q>0 && k>0 && q%k==0 && q*d<=16384 && experts>topk && experts<=256 && topk>0 && topk<=8 &&
           d>0 && d%2==0 && v>0 && v<=262144 && steps>warm && warm>=0 &&
           lr>0 && std::isfinite(lr), "unsupported dimensions");
  }
};

struct Layer {
  B *n1,*q,*k,*v,*qn,*kn,*o,*n2,*router,*gate_up,*down;
};
struct Weights {
  size_t count=0;
  B *emb,*norm,*head;
  std::vector<Layer> layers;
  explicit Weights(const Spec& s, B* base=nullptr) {
    auto take=[&](size_t n) {
      B* p=base ? base+count : nullptr;
      count+=n;
      return p;
    };
    size_t h=s.h, f=s.f, kv=s.k*s.d;
    emb=take(s.v*h);
    for (int i=0;i<s.l;++i) {
      layers.push_back({take(h),take(h*s.q*s.d),take(kv*h),take(kv*h),take(s.d),
                        take(s.d),take(h*s.q*s.d),take(h),take(s.experts*h),
                        take(s.experts*2*f*h),take(s.experts*h*f)});
    }
    norm=take(h);
    head=take(s.v*h);
  }
};

__device__ __forceinline__ float fp(B x) { return __bfloat162float(x); }
__device__ __forceinline__ B bf(float x) { return __float2bfloat16_rn(x); }

template<bool maximum=false>
__device__ __forceinline__ float reduce(float x) {
  __shared__ float values[threads];
  int i=threadIdx.x;
  values[i]=x;
  __syncthreads();
  for(int n=threads/2;n>0;n/=2) {
    if(i<n) values[i]=maximum? fmaxf(values[i],values[i+n]) : values[i]+values[i+n];
    __syncthreads();
  }
  x=values[0];
  __syncthreads();
  return x;
}

__global__ void gather(const B* table, const int* tokens, B* x, int h) {
  int t=blockIdx.x;
  for(int i=threadIdx.x;i<h;i+=threads) x[t*h+i]=table[tokens[t]*h+i];
}
// Combine duplicate input ids once and in token order, without BF16 atomics.
__global__ void scatter(const B* dx, const int* tokens, B* dt, int t, int h) {
  int row=blockIdx.x, tok=tokens[row];
  for(int i=0;i<row;++i) if(tokens[i]==tok) return;
  for(int c=threadIdx.x;c<h;c+=threads) {
    float val=fp(dx[row*h+c]);
    for(int i=row+1;i<t;++i) if(tokens[i]==tok) val+=fp(dx[i*h+c]);
    dt[tok*h+c]=bf(val);
  }
}
__global__ void add(B* x, const B* y, int n) {
  int i=blockIdx.x*threads+threadIdx.x;
  if(i<n) x[i]=bf(fp(x[i])+fp(y[i]));
}
__global__ void rms(const B* x,const B* w,B* y,int width) {
  int r=blockIdx.x*width;
  float v=0;
  for(int i=threadIdx.x;i<width;i+=threads) {
    float z=fp(x[r+i]); v+=z*z;
  }
  float inv=rsqrtf(reduce(v)/width+1e-6f);
  for(int i=threadIdx.x;i<width;i+=threads)
    y[r+i]=bf(fp(x[r+i])*inv*fp(w[i]));
}
__global__ void drms(const B* x,const B* w,const B* dy,B* dx,float* partial,int width) {
  int r=blockIdx.x*width;
  float v=0,dot=0;
  for(int i=threadIdx.x;i<width;i+=threads) {
    float z=fp(x[r+i]); v+=z*z;
    dot+=z*fp(w[i])*fp(dy[r+i]);
  }
  float inv=rsqrtf(reduce(v)/width+1e-6f);
  float scale=reduce(dot)/width*inv*inv;
  for(int i=threadIdx.x;i<width;i+=threads) {
    float z=fp(x[r+i]),d=fp(dy[r+i]);
    partial[r+i]=d*z*inv;
    dx[r+i]=bf(inv*(fp(w[i])*d-z*scale));
  }
}
__global__ void dscale(const float* partial,B* dw,int rows,int width) {
  int i=blockIdx.x;
  float z=0;
  for(int r=threadIdx.x;r<rows;r+=threads) z+=partial[r*width+i];
  z=reduce(z);
  if(!threadIdx.x) dw[i]=bf(z);
}

__global__ void frequencies(float2* trig,int half) {
  int j=threadIdx.x;
  if(j<half) {
    float theta=float(blockIdx.x)*powf(1e6f,-float(j)/half);
    trig[blockIdx.x*half+j]=make_float2(cosf(theta),sinf(theta));
  }
}
// [T,K,D] -> [Q,T,D], grouping adjacent heads. Q=K for queries and contexts.
// Adjoint sums gradients from repeated heads, then applies the inverse rotation.
template<bool inverse, bool rotate>
__global__ void layout(const B* from,B* to,const float2* trig,int t,int k,int q,int d) {
  int n=blockIdx.x*threads+threadIdx.x, half=d/2;
  int head=n/half%k, token=n/half/k, j=n%half;
  if(token>=t) return;
  int group=q/k, row=(token*k+head)*d+j;
  int col=(head*group*t+token)*d+j;
  float x=0,y=0;
  if(inverse) {
    for(int a=0;a<group;++a) {
      x+=fp(from[col+a*t*d]); y+=fp(from[col+a*t*d+half]);
    }
  } else {
    x=fp(from[row]); y=fp(from[row+half]);
  }
  if(rotate) {
    auto value=trig[token*half+j];
    float c=value.x,s=inverse?-value.y:value.y;
    float first=x*c-y*s;
    y=x*s+y*c; x=first;
  }
  if(inverse) {
    to[row]=bf(x); to[row+half]=bf(y);
  } else {
    for(int a=0;a<group;++a) {
      to[col+a*t*d]=bf(x); to[col+a*t*d+half]=bf(y);
    }
  }
}
__global__ void causal(const B* raw,float* probs,B* p,int t,float scale) {
  int r=blockIdx.x*t,last=blockIdx.x%t;
  float best=-INFINITY;
  for(int j=threadIdx.x;j<=last;j+=threads) best=fmaxf(best,fp(raw[r+j])*scale);
  best=reduce<true>(best);
  float norm=0;
  for(int j=threadIdx.x;j<t;j+=threads) {
    float x=j<=last ? expf(fp(raw[r+j])*scale-best) : 0.f;
    probs[r+j]=x;
    norm+=x;
  }
  norm=reduce(norm);
  for(int j=threadIdx.x;j<t;j+=threads) {
    float v=probs[r+j]/norm;
    probs[r+j]=v; p[r+j]=bf(v);
  }
}
__global__ void dcausal(const float* p,B* dp,int t,float scale) {
  int r=blockIdx.x*t;
  float dot=0;
  for(int j=threadIdx.x;j<t;j+=threads) dot+=p[r+j]*fp(dp[r+j]);
  dot=reduce(dot);
  for(int j=threadIdx.x;j<t;j+=threads) dp[r+j]=bf(scale*p[r+j]*(fp(dp[r+j])-dot));
}
template<bool backward>
__global__ void swiglu(B* g,B* u,B* other,int n) {
  int i=blockIdx.x*threads+threadIdx.x;
  if(i>=n) return;
  float x=fp(g[i]),up=fp(u[i]),s=1.f/(1.f+expf(-x));
  if(backward) {
    float d=fp(other[i]);
    g[i]=bf(d*up*s*(1.f+x*(1.f-s)));
    u[i]=bf(d*x*s);
  } else other[i]=bf(x*s*up);
}
__global__ void cross_entropy(B* logits,const int* ids,float* losses,int t,int v) {
  int r=blockIdx.x*v, label=ids[blockIdx.x+1];
  float m=-INFINITY,z=0;
  for(int j=threadIdx.x;j<v;j+=threads) m=fmaxf(m,fp(logits[r+j]));
  m=reduce<true>(m);
  for(int j=threadIdx.x;j<v;j+=threads) z+=expf(fp(logits[r+j])-m);
  z=reduce(z);
  if(threadIdx.x==0) losses[blockIdx.x]=(m-fp(logits[r+label])+logf(z))/t;
  __syncthreads();
  for(int j=threadIdx.x;j<v;j+=threads)
    logits[r+j]=bf((expf(fp(logits[r+j])-m)/z-(j==label?1.f:0.f))/t);
}
__global__ void loss_sum(float* losses,int t) {
  float x=0;
  for(int i=threadIdx.x;i<t;i+=threads) x+=losses[i];
  x=reduce(x);
  if(!threadIdx.x) losses[0]=x;
}

struct Stats {
  unsigned long long changed;
  unsigned int nonfinite;
  float sumsq;
};
__global__ void sgd(B* w,const B* dw,size_t n,float lr, Stats* stats) {
  float sq=0,changed=0;
  for(size_t i=size_t(blockIdx.x)*threads+threadIdx.x;i<n;i+=size_t(gridDim.x)*threads) {
    float x=fp(w[i]),g=fp(dw[i]);
    B y=bf(x-lr*g);
    if(!isfinite(fp(y)) || !isfinite(g)) atomicExch(&stats->nonfinite,1u);
    sq+=g*g;
    changed+=fp(y)!=x;
    w[i]=y;
  }
  float total=reduce(sq), changes=reduce(changed);
  if(!threadIdx.x) {
    atomicAdd(&stats->sumsq,total);
    atomicAdd(&stats->changed,static_cast<unsigned long long>(changes));
  }
}
__global__ void compare_bits(const B* a,const B* b,size_t n,unsigned int* mismatch) {
  for(size_t i=size_t(blockIdx.x)*threads+threadIdx.x;i<n;i+=size_t(gridDim.x)*threads)
    if(__bfloat16_as_ushort(a[i])!=__bfloat16_as_ushort(b[i])) {
      atomicExch(mismatch,1u); return;
    }
}

#include "experts.cuh"
#include "active_spans.hpp"

__global__ void sgd_active(B* weights,const B* grads,const UpdateSpan* spans,int n,
                           float lr,Stats* stats) {
  int first=0,last=n-1;
  while(first<last) {
    int mid=first+(last-first)/2;
    if(blockIdx.x>=spans[mid].ending_block) first=mid+1;
    else last=mid;
  }
  const auto span=spans[first];
  const size_t prior=first?spans[first-1].ending_block:0;
  const size_t base=(blockIdx.x-prior)*ActiveSpans::chunk;
  const size_t end=base+ActiveSpans::chunk<span.length?base+ActiveSpans::chunk:span.length;
  float sq=0,changed=0;
  for(size_t col=base+threadIdx.x;col<end;col+=threads) {
    const auto pos=span.offset+col;
    float x=fp(weights[pos]),g=fp(grads[pos]);
    B y=bf(x-lr*g);
    if(!isfinite(fp(y))||!isfinite(g)) atomicExch(&stats->nonfinite,1u);
    sq+=g*g;
    changed+=fp(y)!=x;
    weights[pos]=y;
  }
  float sum=reduce(sq),moves=reduce(changed);
  if(!threadIdx.x) {
    atomicAdd(&stats->sumsq,sum);
    atomicAdd(&stats->changed,static_cast<unsigned long long>(moves));
  }
}

struct Matmul {
  cublasHandle_t handle;
  Matmul() {
    check(cublasCreate(&handle));
    check(cublasSetMathMode(handle,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
  }
  ~Matmul() { cublasDestroy(handle); }
  // Row-major out[M,N] = op(a)[M,K] @ op(b)[K,N]. cuBLAS sees transposes.
  void gemm(const B* a,bool ta,const B* b,bool tb,B* out,
            int m,int n,int k,int batch=1,bool add_to=false) {
    const float one=1, beta=add_to?1.f:0.f;
    auto opb=tb?CUBLAS_OP_T:CUBLAS_OP_N, opa=ta?CUBLAS_OP_T:CUBLAS_OP_N;
    if(batch==1) {
      check(cublasGemmEx(handle,opb,opa,n,m,k,&one,b,CUDA_R_16BF,tb?k:n,
                         a,CUDA_R_16BF,ta?m:k,&beta,out,CUDA_R_16BF,n,
                         CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    } else {
      check(cublasGemmStridedBatchedEx(handle,opb,opa,n,m,k,&one,
                b,CUDA_R_16BF,tb?k:n,1LL*k*n,a,CUDA_R_16BF,ta?m:k,1LL*m*k,
                &beta,out,CUDA_R_16BF,n,1LL*m*n,batch,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
  }
  void linear(B* x,B* w,B* y,int t,int in,int out) {
    gemm(x,false,w,true,y,t,out,in);
  }
  void router(B* x,B* w,float* y,int rows,int hidden,int experts) {
    const float one=1, zero=0;
    check(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,experts,rows,hidden,
                       &one,w,CUDA_R_16BF,hidden,x,CUDA_R_16BF,hidden,
                       &zero,y,CUDA_R_32F,experts,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
  }
  void vjp(B* x,B* w,B* dy,B* dx,B* dw,int t,int in,int out,bool accum=false) {
    gemm(dy,true,x,false,dw,out,in,t);
    gemm(dy,false,w,false,dx,t,in,out,1,accum);
  }
};

// Retain exact forward activations. Only the last layer uses the output head.
// Raw projections are kept separately from the rotary per-head buffers.
struct Tape {
  B *input,*normalized,*qr,*kr,*query,*key,*value,*prob,*attention,*residual,*mlp,
    *gate,*up,*product,*output,*packed,*expert_y;
  int *order,*inverse,*routes;
  float* mass;
  std::vector<int> prefix;
  float cutoff_min;
  float* softmax;
  Tape(Pool& pool,const Spec& s,B* x):input(x) {
    int h=s.t*s.h,gqa=s.t*s.q*s.d, n=s.t*s.topk, f=n*s.f;
    prefix.resize(s.experts+1);
    order=pool.alloc<int>(n); inverse=pool.alloc<int>(n);
    routes=pool.alloc<int>(n); mass=pool.alloc<float>(n);
    packed=pool.alloc(size_t(n)*s.h); expert_y=pool.alloc(size_t(n)*s.h);
    size_t scores=size_t(s.q)*s.t*s.t;
    normalized=pool.alloc(h); qr=pool.alloc(gqa); kr=pool.alloc(s.t*s.k*s.d);
    query=pool.alloc(gqa); key=pool.alloc(gqa); value=pool.alloc(gqa);
    prob=pool.alloc(scores); softmax=pool.alloc<float>(scores);
    attention=pool.alloc(gqa); residual=pool.alloc(h);
    mlp=pool.alloc(h); gate=pool.alloc(f); up=pool.alloc(f); product=pool.alloc(f);
    output=pool.alloc(h);
  }
};

// Forward landmarks are recorded after embedding, after each attention and
// MLP, then after LM loss. Backward mirrors this order in reverse.
struct Events {
  std::vector<cudaEvent_t> marks;
  int next=0;
  explicit Events(int layers):marks(4*layers+8) {
    for(auto& e: marks) check(cudaEventCreate(&e));
  }
  ~Events() { for(auto e:marks) cudaEventDestroy(e); }
  void start() { next=0; mark(); }
  void mark() { check(cudaEventRecord(marks.at(next++))); }
  float span(int a,int b) {
    float ms=0;
    check(cudaEventElapsedTime(&ms,marks.at(a),marks.at(b)));
    return ms;
  }
  void write(std::ostream& out,int layers) {
    const int fwd=2*layers+2, bwd=fwd+2*layers+2;
    ensure(next==bwd+2,"incomplete CUDA trace");
    out << ",\"fwd_ms\":" << span(0,fwd)
        << ",\"bwd_ms\":" << span(fwd,bwd)
        << ",\"update_ms\":" << span(bwd,bwd+1)
        << ",\"cuda_ms\":" << span(0,bwd+1)
        << ",\"embedding_fwd_ms\":" << span(0,1)
        << ",\"lm_fwd_ms\":" << span(fwd-1,fwd)
        << ",\"lm_bwd_ms\":" << span(fwd,fwd+1)
        << ",\"embedding_bwd_ms\":" << span(bwd-1,bwd)
        << ",\"layers_ms\":[";
    for(int i=0;i<layers;++i) {
      int a=1+2*i,b=fwd+1+2*(layers-i-1);
      out << (i?",":"") << "{\"index\":" << i
          << ",\"attention_fwd\":" << span(a,a+1)
          << ",\"mlp_fwd\":" << span(a+1,a+2)
          << ",\"mlp_bwd\":" << span(b,b+1)
          << ",\"attention_bwd\":" << span(b+1,b+2) << "}";
    }
    out << "]";
  }
};

struct Network {
  const Spec& s;
  Matmul mm;
  Pool pool;
  size_t params;
  B *flat, *grads;
  Weights w,dw;
  int* ids;
  Stats* stats;
  float2* trig;
  std::vector<Tape> layers;
  B *embedding,*normalized,*logits,*ds,*dx,*buf,*context,*dvalue,*dquery,*dkey,*dz;
  float *tmp,*losses,*route_logits,*unit_mass;
  B *packed_dy,*packed_dx,*droute;
  std::vector<float> host_logits, host_mass;
  std::vector<int> host_order,host_inverse,host_choice,counts;
  Events ev;
  UpdateSpan* update_spans;
  size_t span_capacity;
  bool active_update=false;
  size_t visited_params=0;
  bool layerwise=false;
  static size_t gradient_capacity(const Spec& s,bool streaming) {
    return streaming ? layer_workspace_elements(s) : Weights(s).count;
  }
  explicit Network(const Spec& config,bool streaming=false)
    :s(config),params(Weights(s).count),flat(pool.alloc(params)),
     grads(pool.alloc(gradient_capacity(s,streaming))),
     w(s,flat),dw(s,streaming?nullptr:grads),ev(s.l),layerwise(streaming) {
    int h=s.t*s.h;
    embedding=pool.alloc(h);
    for(int i=0;i<s.l;++i)
      layers.emplace_back(pool,s,i?layers.back().output:embedding);
    normalized=pool.alloc(h);
    logits=pool.alloc(size_t(s.t)*s.v);
    ids=pool.alloc<int>(s.t+1);
    stats=pool.alloc<Stats>(1);
    trig=pool.alloc<float2>(s.t*s.d/2);
    ensure(s.d<=2048,"head dimension too large");
    frequencies<<<s.t,s.d/2>>>(trig,s.d/2);
    ds=pool.alloc(size_t(s.q)*s.t*s.t);
    int qwidth=s.t*s.q*s.d, scratch=std::max(h,qwidth);
    dx=pool.alloc(h); buf=pool.alloc(scratch); context=pool.alloc(scratch);
    dquery=pool.alloc(qwidth); dkey=pool.alloc(qwidth); dvalue=pool.alloc(qwidth);
    int fanout=s.t*s.topk;
    dz=pool.alloc(fanout*s.f);
    tmp=pool.alloc<float>(scratch); losses=pool.alloc<float>(s.t);
    route_logits=pool.alloc<float>(s.t*s.experts);
    droute=pool.alloc(s.t*s.experts);
    packed_dy=pool.alloc(fanout*s.h); packed_dx=pool.alloc(fanout*s.h);
    host_logits.resize(s.t*s.experts);
    host_mass.resize(fanout);
    host_order.resize(fanout); host_inverse.resize(fanout); host_choice.resize(fanout);
    counts.resize(s.experts);
    span_capacity=size_t(s.l)*(2*s.experts+1)+2;
    update_spans=pool.alloc<UpdateSpan>(span_capacity);
    unit_mass=pool.alloc<float>(fanout);
    const std::vector<float> unit(fanout,1.f);
    check(cudaMemcpy(unit_mass,unit.data(),fanout*sizeof(float),cudaMemcpyHostToDevice));
    check(cudaGetLastError());
  }
  void reverse_norm(B* x,B* gamma,B* dy,B* in_grad,B* gamma_grad,int rows,int width) {
    drms<<<rows,threads>>>(x,gamma,dy,in_grad,tmp,width);
    dscale<<<width,threads>>>(tmp,gamma_grad,rows,width);
  }
  template<bool reverse,bool rotate>
  void move_heads(B* from,B* to,int heads) {
    layout<reverse,rotate><<<blocks(s.t*heads*s.d/2),threads>>>(from,to,trig,s.t,heads,s.q,s.d);
  }
  void run_experts(Tape& a, const Layer& p) {
    const int t=s.t,h=s.h,f=s.f,n=t*s.topk,k=s.topk,e=s.experts;
    mm.router(a.mlp,p.router,route_logits,t,h,e);
    check(cudaMemcpy(host_logits.data(),route_logits,size_t(t)*e*sizeof(float),cudaMemcpyDeviceToHost));
    std::fill(counts.begin(),counts.end(),0);
    a.cutoff_min=INFINITY;
    for(int token=0;token<t;++token) {
      auto route=ferric::route(host_logits.data()+token*e,e,k);
      a.cutoff_min=std::min(a.cutoff_min,route.cutoff);
      for(int j=0;j<k;++j) {
        int slot=token*k+j, expert=route.expert[j];
        host_choice[slot]=expert;
        host_mass[slot]=route.mass[j];
        ++counts[expert];
      }
    }
    std::partial_sum(counts.begin(),counts.end(),a.prefix.begin()+1);
    ensure(a.prefix.back()==n,"incorrect MoE route count");
    for(int j=0;j<e;++j) counts[j]=a.prefix[j];
    for(int slot=0;slot<n;++slot) {
      int row=counts[host_choice[slot]]++;
      host_order[row]=slot;
      host_inverse[slot]=row;
    }
    check(cudaMemcpy(a.order,host_order.data(),n*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemcpy(a.inverse,host_inverse.data(),n*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemcpy(a.routes,host_choice.data(),n*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemcpy(a.mass,host_mass.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    pack_experts<<<n,threads>>>(a.mlp,a.order,a.packed,h,k);
    for(int expert=0;expert<e;++expert) {
      int i=a.prefix[expert], count=a.prefix[expert+1]-i;
      if(!count) continue;
      size_t offset=size_t(expert)*2*f*h;
      mm.linear(a.packed+i*h,p.gate_up+offset,a.gate+i*f,count,h,f);
      mm.linear(a.packed+i*h,p.gate_up+offset+f*h,a.up+i*f,count,h,f);
      swiglu<false><<<blocks(count*f),threads>>>(a.gate+i*f,a.up+i*f,a.product+i*f,count*f);
      mm.linear(a.product+i*f,p.down+size_t(expert)*h*f,a.expert_y+i*h,count,f,h);
    }
    combine_experts<<<t,threads>>>(a.expert_y,a.inverse,a.mass,a.output,h,k);
  }
  void reverse_experts(Tape& a,const Layer& p, Layer& g) {
    const int t=s.t,h=s.h,f=s.f,n=t*s.topk,k=s.topk,e=s.experts;
    expert_output_gradient<<<n,threads>>>(dx,a.order,a.mass,packed_dy,h,k);
    router_gradient<<<t,threads>>>(dx,a.expert_y,a.mass,a.inverse,a.routes,droute,h,e,k);
    for(int expert=0;expert<e;++expert) {
      int i=a.prefix[expert], count=a.prefix[expert+1]-i;
      if(!count) continue;
      size_t offset=size_t(expert)*2*f*h, down_offset=size_t(expert)*h*f;
      mm.vjp(a.product+i*f,p.down+down_offset,packed_dy+i*h,dz+i*f,g.down+down_offset,count,f,h);
      swiglu<true><<<blocks(count*f),threads>>>(a.gate+i*f,a.up+i*f,dz+i*f,count*f);
      mm.vjp(a.packed+i*h,p.gate_up+offset,a.gate+i*f,packed_dx+i*h,g.gate_up+offset,count,h,f);
      mm.vjp(a.packed+i*h,p.gate_up+offset+f*h,a.up+i*f,packed_dx+i*h,g.gate_up+offset+f*h,count,h,f,true);
    }
    // Reuse normalized input scratch for the expert contributions and add the router path.
    combine_experts<<<t,threads>>>(packed_dx,a.inverse,unit_mass,buf,h,k);
    mm.vjp(a.mlp,p.router,droute,buf,g.router,t,h,e,true);
  }
  void forward(const int* batch) {
    const int t=s.t,h=s.h,k=s.k,q=s.q,d=s.d;
    const float scale=1.f/std::sqrt(float(d));
    check(cudaMemcpy(ids,batch,sizeof(int)*(t+1),cudaMemcpyHostToDevice));
    gather<<<t,threads>>>(w.emb,ids,embedding,h);
    ev.mark();
    for(int i=0;i<s.l;++i) {
      Layer& p=w.layers[i]; Tape& a=layers[i];
      rms<<<t,threads>>>(a.input,p.n1,a.normalized,h);
      mm.linear(a.normalized,p.q,a.qr,t,h,q*d);
      mm.linear(a.normalized,p.k,a.kr,t,h,k*d);
      mm.linear(a.normalized,p.v,buf,t,h,k*d);
      move_heads<false,false>(buf,a.value,k);
      rms<<<t*q,threads>>>(a.qr,p.qn,buf,d);
      move_heads<false,true>(buf,a.query,q);
      rms<<<t*k,threads>>>(a.kr,p.kn,buf,d);
      move_heads<false,true>(buf,a.key,k);
      mm.gemm(a.query,false,a.key,true,ds,t,t,d,q);
      causal<<<t*q,threads>>>(ds,a.softmax,a.prob,t,scale);
      mm.gemm(a.prob,false,a.value,false,context,t,d,t,q);
      move_heads<true,false>(context,a.attention,q);
      mm.linear(a.attention,p.o,a.residual,t,q*d,h);
      add<<<blocks(t*h),threads>>>(a.residual,a.input,t*h);
      ev.mark();

      rms<<<t,threads>>>(a.residual,p.n2,a.mlp,h);
      run_experts(a,p);
      add<<<blocks(t*h),threads>>>(a.output,a.residual,t*h);
      ev.mark();
    }
    rms<<<t,threads>>>(layers.back().output,w.norm,normalized,h);
    mm.linear(normalized,w.head,logits,t,h,s.v);
    cross_entropy<<<t,threads>>>(logits,ids,losses,t,s.v);
    loss_sum<<<1,threads>>>(losses,t);
    ev.mark();
    check(cudaGetLastError());
  }
  Layer layer_gradients(const Layer& p) {
    auto reuse=[&](B* b){return grads+(b-p.n1);};
    return {reuse(p.n1),reuse(p.q),reuse(p.k),reuse(p.v),reuse(p.qn),reuse(p.kn),
            reuse(p.o),reuse(p.n2),reuse(p.router),reuse(p.gate_up),reuse(p.down)};
  }
  void stream_update(B* base,const ActiveSpans& plan) {
    ensure(plan.spans.size()<=span_capacity && !plan.spans.empty(),"stream update spans");
    check(cudaMemcpy(update_spans,plan.spans.data(),plan.spans.size()*sizeof(UpdateSpan),
                     cudaMemcpyHostToDevice));
    sgd_active<<<plan.spans.back().ending_block,threads>>>(
        base,grads,update_spans,plan.spans.size(),s.lr,stats);
    for(const auto& span:plan.spans) visited_params+=span.length;
  }
  ActiveSpans layer_plan(const Layer& p,const Tape& a) const {
    ActiveSpans plan;
    plan.add(0,p.gate_up-p.n1);
    for(int e=0;e<s.experts;++e)
      if(a.prefix[e]!=a.prefix[e+1])
        plan.add(p.gate_up-p.n1+size_t(e)*2*s.f*s.h,size_t(2)*s.f*s.h);
    for(int e=0;e<s.experts;++e)
      if(a.prefix[e]!=a.prefix[e+1])
        plan.add(p.down-p.n1+size_t(e)*s.f*s.h,size_t(s.f)*s.h);
    return plan;
  }
  void backward() {
    if(!active_update && !layerwise) check(cudaMemsetAsync(grads,0,params*sizeof(B)));
    const int t=s.t,h=s.h,k=s.k,q=s.q,d=s.d;
    const float scale=1.f/std::sqrt(float(d));
    B* head_grad=layerwise?grads+h:dw.head;
    B* norm_grad=layerwise?grads:dw.norm;
    mm.vjp(normalized,w.head,logits,buf,head_grad,t,h,s.v);
    reverse_norm(layers.back().output,w.norm,buf,dx,norm_grad,t,h);
    if(layerwise) {
      check(cudaMemsetAsync(stats,0,sizeof(Stats)));
      visited_params=0;
      ActiveSpans p;
      p.add(0,h+size_t(s.v)*h);
      stream_update(w.norm,p);
    }
    ev.mark();
    for(int i=s.l-1;i>=0;--i) {
      Layer& p=w.layers[i]; Tape& a=layers[i];
      Layer g=layerwise?layer_gradients(p):dw.layers[i];
      reverse_experts(a,p,g);
      reverse_norm(a.residual,p.n2,buf,context,g.n2,t,h);
      add<<<blocks(t*h),threads>>>(dx,context,t*h);
      ev.mark();

      mm.vjp(a.attention,p.o,dx,buf,g.o,t,q*d,h);
      move_heads<false,false>(buf,context,q);
      mm.gemm(a.prob,true,context,false,dvalue,t,d,t,q);
      mm.gemm(context,false,a.value,true,ds,t,t,d,q);
      dcausal<<<t*q,threads>>>(a.softmax,ds,t,scale);
      mm.gemm(ds,false,a.key,false,dquery,t,d,t,q);
      mm.gemm(ds,true,a.query,false,dkey,t,d,t,q);
      move_heads<true,true>(dquery,buf,q);
      reverse_norm(a.qr,p.qn,buf,dquery,g.qn,t*q,d);
      move_heads<true,true>(dkey,buf,k);
      reverse_norm(a.kr,p.kn,buf,dkey,g.kn,t*k,d);
      move_heads<true,false>(dvalue,buf,k);
      mm.vjp(a.normalized,p.q,dquery,context,g.q,t,h,q*d);
      mm.vjp(a.normalized,p.k,dkey,context,g.k,t,h,k*d,true);
      mm.vjp(a.normalized,p.v,buf,context,g.v,t,h,k*d,true);
      reverse_norm(a.input,p.n1,context,buf,g.n1,t,h);
      add<<<blocks(t*h),threads>>>(dx,buf,t*h);
      if(layerwise) stream_update(p.n1,layer_plan(p,a));
      ev.mark();
    }
    B* emb_grad=layerwise?grads:dw.emb;
    check(cudaMemsetAsync(emb_grad,0,size_t(s.v)*h*sizeof(B)));
    scatter<<<t,threads>>>(dx,ids,emb_grad,t,h);
    if(layerwise) {
      ActiveSpans p;
      p.add(0,size_t(s.v)*h);
      stream_update(w.emb,p);
    }
    ev.mark();
    check(cudaGetLastError());
  }
  ActiveSpans span_plan() const {
    ActiveSpans plan;
    const size_t embedding=size_t(s.v)*s.h;
    plan.add(0, embedding);
    for(int i=0;i<s.l;++i) {
      const auto& p=w.layers[i];
      const auto& prefix=layers[i].prefix;
      plan.add(p.n1-flat,p.gate_up-p.n1);
      for(int e=0;e<s.experts;++e)
        if(prefix[e]!=prefix[e+1])
          plan.add(p.gate_up-flat+size_t(e)*2*s.f*s.h,size_t(2)*s.f*s.h);
      for(int e=0;e<s.experts;++e)
        if(prefix[e]!=prefix[e+1])
          plan.add(p.down-flat+size_t(e)*s.f*s.h,size_t(s.f)*s.h);
    }
    plan.add(w.norm-flat,params-(w.norm-flat));
    ensure(plan.spans.size()<=span_capacity,"active span overflow");
    return plan;
  }
  void canonicalize_gradients() {
    size_t first=0;
    for(auto& span:span_plan().spans) {
      if(span.offset>first)
        check(cudaMemsetAsync(grads+first,0,(span.offset-first)*sizeof(B)));
      first=span.offset+span.length;
    }
    ensure(first==params,"active spans must end at parameter high water mark");
  }
  void update() {
    if(layerwise) {ev.mark();return;}
    check(cudaMemsetAsync(stats,0,sizeof(Stats)));
    if(active_update) {
      auto plan=span_plan();
      check(cudaMemcpy(update_spans,plan.spans.data(),plan.spans.size()*sizeof(UpdateSpan),
                       cudaMemcpyHostToDevice));
      sgd_active<<<plan.spans.back().ending_block,threads>>>(
            flat,grads,update_spans,plan.spans.size(),s.lr,stats);
      visited_params=0;
      for(const auto& span:plan.spans) visited_params+=span.length;
    } else {
      sgd<<<65535,threads>>>(flat,grads,params,s.lr,stats);
      visited_params=params;
    }
    ev.mark();
    check(cudaGetLastError());
  }
  float loss() {
    float x;
    check(cudaMemcpy(&x,losses,sizeof(x),cudaMemcpyDeviceToHost));
    ensure(std::isfinite(x),"non-finite loss");
    return x;
  }
  float eval(const int* batch) {
    ev.start();
    forward(batch);
    return loss();
  }
};

// Optional local scratch path. Parallel faults into shared pages avoid
// serializing all writes to one inode through stdio. Keep at most two
// 32 MiB tiles pinned; the file mapping itself is pageable.
struct MappedCheckpoint {
  string temp;
  int fd=-1;
  void* map=MAP_FAILED;
  size_t bytes=0;
  void open(const string& dest,size_t size) {
    temp=dest+".XXXXXX";
    fd=::mkstemp(temp.data());
    if(fd<0) { temp.clear(); throw std::runtime_error("create checkpoint failed"); }
    struct statvfs fs{};
    ensure(::fstatvfs(fd,&fs)==0 && fs.f_frsize>0 &&
           fs.f_bavail>=(size+fs.f_frsize-1)/fs.f_frsize,"insufficient checkpoint space");
    bytes=size;
    ensure(::ftruncate(fd,size)==0,"resize checkpoint failed");
    map=::mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    ensure(map!=MAP_FAILED,"map checkpoint failed");
  }
  void publish(const string& dest) {
    ensure(::msync(map,bytes,MS_SYNC)==0,"flush checkpoint mapping failed");
    ensure(::munmap(map,bytes)==0,"unmap checkpoint failed");
    map=MAP_FAILED;
    ensure(::fsync(fd)==0,"checkpoint sync failed");
    int rc=::close(fd);
    fd=-1;
    ensure(rc==0,"close checkpoint failed");
    ensure(::rename(temp.c_str(),dest.c_str())==0,"publish checkpoint failed");
    temp.clear();
  }
  ~MappedCheckpoint() {
    if(map!=MAP_FAILED) ::munmap(map,bytes);
    if(fd>=0) ::close(fd);
    if(!temp.empty()) ::unlink(temp.c_str());
  }
};

// All workers consume exactly one disjoint stripe per generation. The
// submitter waits for the last stripe before recycling that pinned tile.
struct CheckpointWorkers {
  std::vector<std::thread> team;
  std::mutex lock;
  std::condition_variable ready,finished;
  size_t generation=0,pending=0;
  bool done=false;
  const char* src=nullptr;
  char* dst=nullptr;
  size_t length=0;
  void start() {
    cpu_set_t allowed;
    int n=::sched_getaffinity(0,sizeof(allowed),&allowed)==0 ? CPU_COUNT(&allowed) : 4;
    n=std::max(1,std::min(16,n));
    team.reserve(n);
    for(int rank=0;rank<n;++rank) {
      team.emplace_back([this,rank,n] {
        std::unique_lock<std::mutex> guard(lock);
        size_t seen=0;
        for(;;) {
          ready.wait(guard,[&] { return done || seen!=generation; });
          if(done) return;
          seen=generation;
          const size_t stripe=(length+n-1)/n;
          const size_t begin=std::min(length,stripe*rank);
          const size_t count=std::min(length-begin,stripe);
          guard.unlock();
          if(count) std::memcpy(dst+begin,src+begin,count);
          guard.lock();
          if(--pending==0) finished.notify_one();
        }
      });
    }
  }
  void copy(char* out,const char* in,size_t size) {
    std::unique_lock<std::mutex> guard(lock);
    dst=out; src=in; length=size; ++generation;
    pending=team.size();
    ready.notify_all();
    finished.wait(guard,[&] { return pending==0; });
  }
  ~CheckpointWorkers() {
    { std::lock_guard<std::mutex> guard(lock); done=true; }
    ready.notify_all();
    for(auto& worker:team) worker.join();
  }
};

struct CheckpointStage {
  cudaStream_t stream=nullptr;
  char* host=nullptr;
  ~CheckpointStage() {
    if(stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); }
    if(host) cudaFreeHost(host);
  }
};

void fast_save(const string& path,const B* gpu,size_t count) {
  constexpr size_t tile=32U*1024*1024;
  const size_t size=count*sizeof(B), chunk=std::min(size,tile);
  MappedCheckpoint file;
  file.open(path,size);
  CheckpointStage stage;
  check(cudaStreamCreateWithFlags(&stage.stream,cudaStreamNonBlocking));
  check(cudaMallocHost(&stage.host,2*chunk));
  CheckpointWorkers workers;
  workers.start();
  auto queue=[&](size_t pos,char* slot) {
    check(cudaMemcpyAsync(slot,reinterpret_cast<const char*>(gpu)+pos,
                         std::min(chunk,size-pos),cudaMemcpyDeviceToHost,stage.stream));
  };
  char *current=stage.host,*next=current+chunk;
  queue(0,current);
  for(size_t pos=0;pos<size;pos+=chunk) {
    check(cudaStreamSynchronize(stage.stream));
    if(pos+chunk<size) queue(pos+chunk,next);
    workers.copy(static_cast<char*>(file.map)+pos,current,std::min(chunk,size-pos));
    std::swap(current,next);
  }
  file.publish(path);
}

// Stream a flat image in bounded chunks. Saving fsyncs before publishing.
// Reload into the now-dead gradient bank and compare *all* bits on device.
void transfer(const string& path,B* gpu,size_t count,bool saving) {
  const string file=saving?path+".tmp":path;
  auto* fp=std::fopen(file.c_str(),saving?"wb":"rb");
  ensure(fp!=nullptr,"open "+file);
  constexpr size_t chunk=16U*1024*1024;
  void* host;
  check(cudaMallocHost(&host,chunk*sizeof(B)));
  for(size_t i=0;i<count;i+=chunk) {
    size_t n=std::min(chunk,count-i);
    if(saving) {
      check(cudaMemcpy(host,gpu+i,n*sizeof(B),cudaMemcpyDeviceToHost));
      ensure(std::fwrite(host,sizeof(B),n,fp)==n,"short checkpoint write");
    } else {
      ensure(std::fread(host,sizeof(B),n,fp)==n,"short checkpoint read");
      check(cudaMemcpy(gpu+i,host,n*sizeof(B),cudaMemcpyHostToDevice));
    }
  }
  if(saving) {
    ensure(std::fflush(fp)==0 && fsync(fileno(fp))==0,"checkpoint sync failed");
  } else ensure(std::fgetc(fp)==EOF && std::feof(fp),"unexpected checkpoint size");
  ensure(std::fclose(fp)==0,"close failed");
  check(cudaFreeHost(host));
  if(saving) ensure(std::rename(file.c_str(),path.c_str())==0,"publish failed");
}

void compare_file(const string& path,const B* gpu,size_t count,
                  B* scratch,B* host,size_t chunk,unsigned int* mismatch) {
  std::ifstream file(path,std::ios::binary);
  ensure(bool(file),"open paired expected stream");
  check(cudaMemset(mismatch,0,sizeof(unsigned int)));
  for(size_t i=0;i<count;i+=chunk) {
    size_t n=std::min(chunk,count-i);
    ensure(bool(file.read(reinterpret_cast<char*>(host),n*sizeof(B))),"paired expected short read");
    check(cudaMemcpy(scratch,host,n*sizeof(B),cudaMemcpyHostToDevice));
    compare_bits<<<blocks(n),threads>>>(gpu+i,scratch,n,mismatch);
  }
  unsigned int unmatched=0;
  check(cudaMemcpy(&unmatched,mismatch,sizeof(unmatched),cudaMemcpyDeviceToHost));
  ensure(unmatched==0 && file.peek()==EOF,"paired tensor mismatch");
}

int paired(Network& net,const string& data,const string& out,const std::vector<int>& batches) {
  const auto& s=net.s;
  constexpr size_t chunk=16U*1024*1024;
  B* host;
  check(cudaMallocHost(&host,chunk*sizeof(B)));
  B* scratch=net.pool.alloc(chunk);
  unsigned int* mismatch=net.pool.alloc<unsigned int>(1);
  std::ofstream report(out+"/paired.jsonl");
  ensure(bool(report),"open paired report");
  report<<std::setprecision(12);
  const string weights=out+"/compare_weights.bin",gradients=out+"/compare_gradients.bin";
  ensure(!std::filesystem::exists(weights)&&!std::filesystem::exists(gradients),"paired output exists");
  for(int pair=0;pair<6;++pair) {
    double timings[2]{},fwd_ms[2]{},bwd_ms[2]{},update_ms[2]{},visited[2]{};
    std::vector<float> losses;
    for(int arm=0;arm<2;++arm) {
      int a=(arm+pair)%2;
      net.active_update=a==1;
      transfer(data+"/init.bin",net.flat,net.params,false);
      check(cudaDeviceSynchronize());
      for(int step=0;step<s.steps;++step) {
        auto start=Clock::now();
        net.ev.start();
        net.forward(batches.data()+size_t(step)*(s.t+1));
        net.backward();
        net.update();
        check(cudaDeviceSynchronize());
        const double wall=elapsed(start);
        const float loss=net.loss();
        Stats stats{};
        check(cudaMemcpy(&stats,net.stats,sizeof(stats),cudaMemcpyDeviceToHost));
        ensure(stats.nonfinite==0 && stats.changed>0,"invalid paired update");
        if(arm==0) losses.push_back(loss);
        else ensure(losses[step]==loss,"paired loss mismatch");
        if(step>=s.warm) {
          timings[a]+=wall;
          int fwd=2*s.l+2,bwd=fwd+2*s.l+2;
          fwd_ms[a]+=net.ev.span(0,fwd);bwd_ms[a]+=net.ev.span(fwd,bwd);
          update_ms[a]+=net.ev.span(bwd,bwd+1);
          visited[a]+=net.visited_params;
        }
      }
      if(net.active_update) net.canonicalize_gradients();
      if(arm==0) {
        fast_save(weights,net.flat,net.params);
        fast_save(gradients,net.grads,net.params);
      } else {
        compare_file(weights,net.flat,net.params,scratch,host,chunk,mismatch);
        compare_file(gradients,net.grads,net.params,scratch,host,chunk,mismatch);
        ensure(std::remove(weights.c_str())==0 && std::remove(gradients.c_str())==0,
               "remove paired snapshots");
      }
    }
    const int n=s.steps-s.warm;
    auto print=[&](std::ostream& dst) {
      dst << "{\"pair\":" << pair << ",\"order\":\"" << (pair%2?"BA":"AB") << "\""
          << ",\"control_ms\":" << timings[0]/n << ",\"candidate_ms\":" << timings[1]/n
          << ",\"fwd_ms\":[" << fwd_ms[0]/n << "," << fwd_ms[1]/n << "]"
          << ",\"bwd_ms\":[" << bwd_ms[0]/n << "," << bwd_ms[1]/n << "]"
          << ",\"update_ms\":[" << update_ms[0]/n << "," << update_ms[1]/n << "]"
          << ",\"candidate_fraction\":" << visited[1]/visited[0]
          << ",\"ratio\":" << timings[0]/timings[1]
          << ",\"exact_loss_state_gradient\":true}" << std::endl;
    };
    print(report);
    print(std::cout);
  }
  check(cudaFreeHost(host));
  return 0;
}

int main(int argc,char** argv) try {
  ensure(argc==3,"usage: runner DATA OUT");
  string data=argv[1],out=argv[2];
  Spec s(data);
  std::vector<int> batches(size_t(s.steps+1)*(s.t+1));
  std::ifstream input(data+"/ids.bin",std::ios::binary);
  ensure(bool(input.read(reinterpret_cast<char*>(batches.data()),batches.size()*sizeof(int))),
         "missing or short ids.bin");
  for(int i:batches) ensure(i>=0 && i<s.v,"invalid token");
  check(cudaSetDevice(0));
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop,0));
  ensure(prop.major>=8,"BF16 requires SM80 or later");
  int runtime,blas;
  check(cudaRuntimeGetVersion(&runtime));
  Network net(s,std::getenv("FERRIC_LAYERWISE_SGD")!=nullptr);
  net.active_update=std::getenv("FERRIC_ACTIVE_SGD")!=nullptr;
  check(cublasGetVersion(net.mm.handle,&blas));
  std::cerr << "native " << prop.name << ", " << net.params << " parameters, "
            << net.pool.bytes << " allocated bytes\n";
  if(std::getenv("FERRIC_PAIR_ACTIVE")) {
    ensure(!net.layerwise,"paired full-gradient check requires the resident gradient bank");
    return paired(net,data,out,batches);
  }
  transfer(data+"/init.bin",net.flat,net.params,false);
  std::ofstream trace(out+"/steps.jsonl");
  ensure(bool(trace),"open step trace");
  trace << std::setprecision(12);
  check(cudaDeviceSynchronize());
  auto training_start=Clock::now();
  for(int step=0;step<s.steps;++step) {
    auto start=Clock::now();
    net.ev.start();
    net.forward(batches.data()+size_t(step)*(s.t+1));
    net.backward();
    net.update();
    check(cudaDeviceSynchronize());
    float loss=net.loss();
    Stats update{};
    check(cudaMemcpy(&update,net.stats,sizeof(update),cudaMemcpyDeviceToHost));
    double ms=elapsed(start);
    ensure(update.nonfinite==0 && std::isfinite(update.sumsq) && update.sumsq>0 &&
           update.changed>0 && ms>0,"invalid gradient or update");
    trace << "{\"step\":" << step << ",\"loss\":" << loss
          << ",\"ms\":" << ms << ",\"changed\":" << update.changed
          << ",\"grad_norm\":" << std::sqrt(update.sumsq);
    net.ev.write(trace,s.l);
    trace << ",\"routing\":[";
    for(int layer=0;layer<s.l;++layer){
      const auto& tape=net.layers[layer];
      int largest=0,active=0;
      for(int e=0;e<s.experts;++e) {
        int count=tape.prefix[e+1]-tape.prefix[e];
        largest=std::max(largest,count);
        active+=(count>0);
      }
      trace << (layer?",":"") << "{\"active\":" << active
            << ",\"largest\":" << largest << ",\"cutoff_min\":" << tape.cutoff_min << "}";
    }
    trace << "]";
    trace << ",\"visited_params\":" << net.visited_params;
    trace << "}\n" << std::flush;
    ensure(bool(trace),"write step trace");
  }
  const char* mode=std::getenv("E2E_FAST_SAVE");
  bool pipeline=mode && std::strcmp(mode,"1")==0;
  auto save_start=Clock::now();
  const string pending=out+"/checkpoint.pending", published=out+"/checkpoint";
  ensure(std::filesystem::create_directory(pending), "checkpoint staging already exists");
  if(pipeline) fast_save(pending+"/weights.bin", net.flat,net.params);
  else transfer(pending+"/weights.bin",net.flat,net.params,true);
  std::filesystem::copy_file(data+"/spec.txt",pending+"/spec.txt");
  std::filesystem::copy_file(data+"/case.json",pending+"/case.json");
  std::filesystem::rename(pending,published);
  double checkpoint_ms=elapsed(save_start), train_ms=elapsed(training_start);
  const int* next=batches.data()+size_t(s.steps)*(s.t+1);
  auto verify_start=Clock::now();
  auto next_step=[&] {
    net.ev.start();
    net.forward(next);
    net.backward();
    net.update();
    check(cudaDeviceSynchronize());
    return net.loss();
  };
  float eval_before=next_step();
  transfer(out+"/next_expected.bin",net.flat,net.params,true);
  Spec restored(published);
  ensure(restored.t==s.t && restored.h==s.h && restored.f==s.f && restored.l==s.l
         && restored.q==s.q && restored.k==s.k && restored.d==s.d && restored.v==s.v
         && restored.experts==s.experts && restored.topk==s.topk &&
         restored.steps==s.steps && restored.lr==s.lr,"checkpoint metadata mismatch");
  transfer(published+"/weights.bin",net.flat,net.params,false);
  float eval_after=next_step();
  ensure(eval_before==eval_after,"next-step loss mismatch on reload");
  constexpr size_t chunk=16U*1024*1024;
  B* pinned;
  check(cudaMallocHost(&pinned,chunk*sizeof(B)));
  B* scratch=net.pool.alloc<B>(chunk);
  compare_file(out+"/next_expected.bin",net.flat,net.params,scratch,pinned,chunk,net.pool.alloc<unsigned int>(1));
  check(cudaFreeHost(pinned));
  ensure(std::remove((out+"/next_expected.bin").c_str())==0,"remove temporary next-step comparison");
  double load_ms=elapsed(verify_start);
  std::ofstream report(out+"/run.json");
  report << std::setprecision(12) << "{\"backend\":\"ferric\",\"params\":" << net.params
         << ",\"train_ms\":" << train_ms << ",\"checkpoint_ms\":" << checkpoint_ms
         << ",\"next_step_verification_ms\":" << load_ms << ",\"eval_before\":" << eval_before
         << ",\"eval_after\":" << eval_after << ",\"gpu\":" << std::quoted(prop.name)
         << ",\"version\":" << runtime << ",\"cublas\":" << blas
         << ",\"allocated_bytes\":" << net.pool.bytes << ",\"next_step_bitwise\":true"
         << ",\"gradient_workspace_bytes\":" << sizeof(B)*Network::gradient_capacity(s,net.layerwise)
         << ",\"layerwise\":" << (net.layerwise?"true":"false")
         << ",\"fast_save\":" << (pipeline?"true":"false") << "}\n";
  report.close();
  ensure(bool(report),"write run metadata");
  return 0;
} catch(const std::exception& e) {
  std::cerr << "native: " << e.what() << "\n";
  return 1;
}
