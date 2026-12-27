// Independent CUDA / cuBLAS Qwen3 causal LM. Arguments: DATA OUT.
// nvcc --cudart=shared --cudadevrt=none -std=c++17 -O3 -arch=sm_80 native.cu -lcublas -o runner
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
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
  int t,h,f,l,q,k,d,v,steps,warm;
  float lr;
  explicit Spec(const string& path) {
    std::ifstream in(path + "/spec.txt");
    ensure(bool(in >> t >> h >> f >> l >> q >> k >> d >> v >> steps >> warm >> lr),
           "bad spec");
    ensure(t>0 && t<=4096 && h>0 && h<=16384 && f>0 && f<=65536 &&
           l>0 && l<=128 && q>0 && k>0 && q%k==0 && h==q*d &&
           d>0 && d%2==0 && v>0 && v<=262144 && steps>warm && warm>=0 &&
           lr>0 && std::isfinite(lr), "unsupported dimensions");
  }
};

struct Layer {
  B *n1,*q,*k,*v,*qn,*kn,*o,*n2,*gate,*up,*down;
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
      layers.push_back({take(h),take(h*h),take(kv*h),take(kv*h),take(s.d),
                        take(s.d),take(h*h),take(h),take(f*h),take(f*h),take(h*f)});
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
  void vjp(B* x,B* w,B* dy,B* dx,B* dw,int t,int in,int out,bool accum=false) {
    gemm(dy,true,x,false,dw,out,in,t);
    gemm(dy,false,w,false,dx,t,in,out,1,accum);
  }
};

// Retain exact forward activations. Only the last layer uses the output head.
// Raw projections are kept separately from the rotary per-head buffers.
struct Tape {
  B *input,*normalized,*qr,*kr,*query,*key,*value,*prob,*attention,*residual,*mlp,
    *gate,*up,*product,*output;
  float* softmax;
  Tape(Pool& pool,const Spec& s,B* x):input(x) {
    int h=s.t*s.h,f=s.t*s.f;
    size_t scores=size_t(s.q)*s.t*s.t;
    normalized=pool.alloc(h); qr=pool.alloc(h); kr=pool.alloc(s.t*s.k*s.d);
    query=pool.alloc(h); key=pool.alloc(h); value=pool.alloc(h);
    prob=pool.alloc(scores); softmax=pool.alloc<float>(scores);
    attention=pool.alloc(h); residual=pool.alloc(h);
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
  float *tmp,*losses;
  Events ev;
  explicit Network(const Spec& config)
    :s(config),params(Weights(s).count),flat(pool.alloc(params)),grads(pool.alloc(params)),
     w(s,flat),dw(s,grads),ev(s.l) {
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
    dx=pool.alloc(h); buf=pool.alloc(h); context=pool.alloc(h);
    dquery=pool.alloc(h); dkey=pool.alloc(h); dvalue=pool.alloc(h);
    dz=pool.alloc(s.t*s.f);
    tmp=pool.alloc<float>(h); losses=pool.alloc<float>(s.t);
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
  void forward(const int* batch) {
    const int t=s.t,h=s.h,k=s.k,q=s.q,d=s.d,f=s.f;
    const float scale=1.f/std::sqrt(float(d));
    check(cudaMemcpy(ids,batch,sizeof(int)*(t+1),cudaMemcpyHostToDevice));
    gather<<<t,threads>>>(w.emb,ids,embedding,h);
    ev.mark();
    for(int i=0;i<s.l;++i) {
      Layer& p=w.layers[i]; Tape& a=layers[i];
      rms<<<t,threads>>>(a.input,p.n1,a.normalized,h);
      mm.linear(a.normalized,p.q,a.qr,t,h,h);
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
      mm.linear(a.attention,p.o,a.residual,t,h,h);
      add<<<blocks(t*h),threads>>>(a.residual,a.input,t*h);
      ev.mark();

      rms<<<t,threads>>>(a.residual,p.n2,a.mlp,h);
      mm.linear(a.mlp,p.gate,a.gate,t,h,f);
      mm.linear(a.mlp,p.up,a.up,t,h,f);
      swiglu<false><<<blocks(t*f),threads>>>(a.gate,a.up,a.product,t*f);
      mm.linear(a.product,p.down,a.output,t,f,h);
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
  void backward() {
    const int t=s.t,h=s.h,k=s.k,q=s.q,d=s.d,f=s.f;
    const float scale=1.f/std::sqrt(float(d));
    mm.vjp(normalized,w.head,logits,buf,dw.head,t,h,s.v);
    reverse_norm(layers.back().output,w.norm,buf,dx,dw.norm,t,h);
    ev.mark();
    for(int i=s.l-1;i>=0;--i) {
      Layer& p=w.layers[i]; Layer& g=dw.layers[i]; Tape& a=layers[i];
      mm.vjp(a.product,p.down,dx,dz,g.down,t,f,h);
      swiglu<true><<<blocks(t*f),threads>>>(a.gate,a.up,dz,t*f);
      mm.vjp(a.mlp,p.gate,a.gate,buf,g.gate,t,h,f);
      mm.vjp(a.mlp,p.up,a.up,buf,g.up,t,h,f,true);
      reverse_norm(a.residual,p.n2,buf,context,g.n2,t,h);
      add<<<blocks(t*h),threads>>>(dx,context,t*h);
      ev.mark();

      mm.vjp(a.attention,p.o,dx,buf,g.o,t,h,h);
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
      mm.vjp(a.normalized,p.q,dquery,context,g.q,t,h,h);
      mm.vjp(a.normalized,p.k,dkey,context,g.k,t,h,k*d,true);
      mm.vjp(a.normalized,p.v,buf,context,g.v,t,h,k*d,true);
      reverse_norm(a.input,p.n1,context,buf,g.n1,t,h);
      add<<<blocks(t*h),threads>>>(dx,buf,t*h);
      ev.mark();
    }
    check(cudaMemsetAsync(dw.emb,0,size_t(s.v)*h*sizeof(B)));
    scatter<<<t,threads>>>(dx,ids,dw.emb,t,h);
    ev.mark();
    check(cudaGetLastError());
  }
  void update() {
    check(cudaMemsetAsync(stats,0,sizeof(Stats)));
    sgd<<<65535,threads>>>(flat,grads,params,s.lr,stats);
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

int main(int argc,char** argv) try {
  ensure(argc==3,"usage: runner DATA OUT");
  string data=argv[1],out=argv[2];
  Spec s(data);
  std::vector<int> batches(size_t(s.steps)*(s.t+1));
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
  Network net(s);
  check(cublasGetVersion(net.mm.handle,&blas));
  std::cerr << "native " << prop.name << ", " << net.params << " parameters, "
            << net.pool.bytes << " allocated bytes\n";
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
    trace << "}\n" << std::flush;
    ensure(bool(trace),"write step trace");
  }
  auto save_start=Clock::now();
  transfer(out+"/final.bin",net.flat,net.params,true);
  double checkpoint_ms=elapsed(save_start), train_ms=elapsed(training_start);
  float eval_before=net.eval(batches.data());
  auto load_start=Clock::now();
  transfer(out+"/final.bin",net.grads,net.params,false);
  auto* mismatch=net.pool.alloc<unsigned int>(1);
  check(cudaMemset(mismatch,0,sizeof(unsigned int)));
  compare_bits<<<65535,threads>>>(net.flat,net.grads,net.params,mismatch);
  unsigned int unequal=0;
  check(cudaMemcpy(&unequal,mismatch,sizeof(unequal),cudaMemcpyDeviceToHost));
  ensure(unequal==0,"checkpoint bit mismatch");
  net.w=Weights(s,net.grads);
  double load_ms=elapsed(load_start);
  float eval_after=net.eval(batches.data());
  ensure(eval_before==eval_after,"loss mismatch on reload");
  std::ofstream report(out+"/run.json");
  report << std::setprecision(12) << "{\"backend\":\"ferric\",\"params\":" << net.params
         << ",\"train_ms\":" << train_ms << ",\"checkpoint_ms\":" << checkpoint_ms
         << ",\"reload_verify_ms\":" << load_ms << ",\"eval_before\":" << eval_before
         << ",\"eval_after\":" << eval_after << ",\"gpu\":" << std::quoted(prop.name)
         << ",\"version\":" << runtime << ",\"cublas\":" << blas
         << ",\"allocated_bytes\":" << net.pool.bytes << ",\"bitwise_reload\":true}\n";
  report.close();
  ensure(bool(report),"write run metadata");
  return 0;
} catch(const std::exception& e) {
  std::cerr << "native: " << e.what() << "\n";
  return 1;
}
