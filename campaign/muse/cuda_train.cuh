#pragma once
// Shared CUDA GEMM, timing and bounded checkpoint primitives derived from the Ferric Qwen runner.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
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

#ifdef MUSE_FP32
using B = float;
constexpr auto storage_type = CUDA_R_32F;
constexpr auto compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
#else
using B = __nv_bfloat16;
constexpr auto storage_type = CUDA_R_16BF;
constexpr auto compute_type = CUBLAS_COMPUTE_32F;
#endif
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

__device__ __forceinline__ float fp(B x) { return static_cast<float>(x); }
__device__ __forceinline__ B bf(float x) { return static_cast<B>(x); }

__global__ void initial_weights(B* weights,size_t size,const B* lut,uint64_t seed) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size;i+=size_t(gridDim.x)*blockDim.x) {
    uint64_t z=(uint64_t(i)+seed+1)*0x9e3779b97f4a7c15ULL;
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    z^=z>>31;
    weights[i]=lut[z&65535];
  }
}

__global__ void unit_scale(B* p,int size) {
  int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i<size) p[i]=bf(1.f);
}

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

__global__ void frequencies(float2* trig,int half,float base) {
  int j=threadIdx.x;
  if(j<half) {
    float theta=float(blockIdx.x)*powf(base,-float(j)/half);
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
template<class T>
__global__ void compare_bits(const T* left,const T* right,size_t n,unsigned* mismatch) {
  size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(index<n) {
    const auto* a=reinterpret_cast<const unsigned char*>(left+index);
    const auto* b=reinterpret_cast<const unsigned char*>(right+index);
    for(size_t j=0;j<sizeof(T);++j) {
      if(a[j]!=b[j]) { atomicExch(mismatch,1u); return; }
    }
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
      check(cublasGemmEx(handle,opb,opa,n,m,k,&one,b,storage_type,tb?k:n,
                         a,storage_type,ta?m:k,&beta,out,storage_type,n,
                         compute_type,CUBLAS_GEMM_DEFAULT));
    } else {
      check(cublasGemmStridedBatchedEx(handle,opb,opa,n,m,k,&one,
                b,storage_type,tb?k:n,1LL*k*n,a,storage_type,ta?m:k,1LL*m*k,
                &beta,out,storage_type,n,1LL*m*n,batch,compute_type,CUBLAS_GEMM_DEFAULT));
    }
  }
  void linear(B* x,B* w,B* y,int t,int in,int out) {
    gemm(x,false,w,true,y,t,out,in);
  }
  void router(B* x,B* w,float* y,int rows,int hidden,int experts) {
    const float one=1, zero=0;
    check(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,experts,rows,hidden,
                       &one,w,storage_type,hidden,x,storage_type,hidden,
                       &zero,y,CUDA_R_32F,experts,compute_type,CUBLAS_GEMM_DEFAULT));
  }
  void vjp(B* x,B* w,B* dy,B* dx,B* dw,int t,int in,int out,bool accum=false) {
    gemm(dy,true,x,false,dw,out,in,t);
    gemm(dy,false,w,false,dx,t,in,out,1,accum);
  }
};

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

template<class T>
void fast_save(const string& path,const T* gpu,size_t count) {
  constexpr size_t tile=32U*1024*1024;
  const size_t size=count*sizeof(T), chunk=std::min(size,tile);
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
template<class T>
void transfer(const string& path,T* gpu,size_t count,bool saving) {
  const string file=saving?path+".tmp":path;
  auto* fp=std::fopen(file.c_str(),saving?"wb":"rb");
  ensure(fp!=nullptr,"open "+file);
  constexpr size_t chunk=16U*1024*1024;
  void* host;
  check(cudaMallocHost(&host,chunk*sizeof(T)));
  for(size_t i=0;i<count;i+=chunk) {
    size_t n=std::min(chunk,count-i);
    if(saving) {
      check(cudaMemcpy(host,gpu+i,n*sizeof(T),cudaMemcpyDeviceToHost));
      ensure(std::fwrite(host,sizeof(T),n,fp)==n,"short checkpoint write");
    } else {
      ensure(std::fread(host,sizeof(T),n,fp)==n,"short checkpoint read");
      check(cudaMemcpy(gpu+i,host,n*sizeof(T),cudaMemcpyHostToDevice));
    }
  }
  if(saving) {
    ensure(std::fflush(fp)==0 && fsync(fileno(fp))==0,"checkpoint sync failed");
  } else ensure(std::fgetc(fp)==EOF && std::feof(fp),"unexpected checkpoint size");
  ensure(std::fclose(fp)==0,"close failed");
  check(cudaFreeHost(host));
  if(saving) ensure(std::rename(file.c_str(),path.c_str())==0,"publish failed");
}

template<class T>
void compare_file(const string& path,const T* gpu,size_t count,
                  T* scratch,T* host,size_t chunk,unsigned int* mismatch) {
  std::ifstream file(path,std::ios::binary);
  ensure(bool(file),"open paired expected stream");
  check(cudaMemset(mismatch,0,sizeof(unsigned int)));
  for(size_t i=0;i<count;i+=chunk) {
    size_t n=std::min(chunk,count-i);
    ensure(bool(file.read(reinterpret_cast<char*>(host),n*sizeof(T))),"paired expected short read");
    check(cudaMemcpy(scratch,host,n*sizeof(T),cudaMemcpyHostToDevice));
    compare_bits<<<blocks(n),threads>>>(gpu+i,scratch,n,mismatch);
  }
  unsigned int unmatched=0;
  check(cudaMemcpy(&unmatched,mismatch,sizeof(unmatched),cudaMemcpyDeviceToHost));
  ensure(unmatched==0 && file.peek()==EOF,"paired tensor mismatch");
}

