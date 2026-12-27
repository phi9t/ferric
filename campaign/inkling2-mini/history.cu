// RMS-normalized attention over block history for the recurrent text decoder.
// X [T,B,H] includes the current residual. Q [N,H] is shared across tokens.
// No atomics, hidden workspace allocation or implicit optimizer update.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace {
constexpr int Width = 256;
__device__ float sum_block(float x, float* tmp) {
  int i = threadIdx.x;
  tmp[i] = x;
  __syncthreads();
  for (int d = Width / 2; d; d >>= 1) {
    if (i < d) tmp[i] += tmp[i+d];
    __syncthreads();
  }
  float out = tmp[0];
  __syncthreads();
  return out;
}
__global__ void normalize(int h, const float* x, float* z, float* inv) {
  __shared__ float tmp[Width];
  int row = blockIdx.x, offset = row*h;
  float a = 0;
  for (int i=threadIdx.x; i<h; i+=Width) a += x[offset+i]*x[offset+i];
  float r = rsqrtf(sum_block(a,tmp)/h+1e-6f);
  if (threadIdx.x==0) inv[row]=r;
  for (int i=threadIdx.x; i<h; i+=Width) z[offset+i]=r*x[offset+i];
}
__global__ void mix(int b, int n, int h, const float* z, const float* q,
                    float* p, float* y) {
  __shared__ float tmp[Width], alpha[16];
  int row=blockIdx.x, t=row/n, a=row%n;
  for (int j=0;j<b;++j) {
    float s=0;
    for (int i=threadIdx.x;i<h;i+=Width) s+=q[a*h+i]*z[(t*b+j)*h+i];
    float v=sum_block(s,tmp)*rsqrtf(float(h));
    if (threadIdx.x==0) alpha[j]=v;
  }
  __syncthreads();
  if (threadIdx.x==0) {
    float m=alpha[0], den=0;
    for (int j=1;j<b;++j) m=fmaxf(m,alpha[j]);
    for (int j=0;j<b;++j) { alpha[j]=expf(alpha[j]-m); den+=alpha[j]; }
    for (int j=0;j<b;++j) p[row*b+j]=alpha[j]/=den;
  }
  __syncthreads();
  for (int i=threadIdx.x;i<h;i+=Width) {
    float v=0;
    for (int j=0;j<b;++j) v+=alpha[j]*z[(t*b+j)*h+i];
    y[row*h+i]=v;
  }
}
__global__ void score_vjp(int b,int n,int h,const float* z,const float* p,
                          const float* y,const float* dy,float* ds) {
  __shared__ float tmp[Width];
  int k=blockIdx.x, row=k/b, t=row/n, j=k%b;
  float s=0;
  for (int i=threadIdx.x;i<h;i+=Width)
    s+=dy[row*h+i]*(z[(t*b+j)*h+i]-y[row*h+i]);
  float v=sum_block(s,tmp);
  if (threadIdx.x==0) ds[k]=p[k]*v*rsqrtf(float(h));
}
__global__ void input_vjp(int b,int n,int h,const float* z,const float* inv,
                          const float* q,const float* p,const float* ds,
                          const float* dy,float* dx) {
  __shared__ float tmp[Width];
  int row=blockIdx.x,t=row/b,j=row%b;
  float dot=0;
  for (int i=threadIdx.x;i<h;i+=Width) {
    float dz=0;
    for(int a=0;a<n;++a) {
      int k=(t*n+a)*b+j;
      dz+=p[k]*dy[(t*n+a)*h+i]+ds[k]*q[a*h+i];
    }
    dot+=dz*z[row*h+i];
    dx[row*h+i]=dz;
  }
  float projection=sum_block(dot,tmp)/h;
  for (int i=threadIdx.x;i<h;i+=Width)
    dx[row*h+i]=inv[row]*(dx[row*h+i]-z[row*h+i]*projection);
}
__global__ void query_vjp(int tokens,int b,int n,int h,const float* z,
                          const float* ds,float* dq) {
  int i=blockIdx.x*Width+threadIdx.x;
  if (i>=n*h) return;
  int a=i/h;
  float v=0;
  for(int t=0;t<tokens;++t)
    for(int j=0;j<b;++j) v+=ds[(t*n+a)*b+j]*z[(t*b+j)*h+i%h];
  dq[i]=v;
}
}  // namespace

extern "C" int history_step(int t,int b,int n,int h,const float* x,
    const float* q,const float* dy,float* z,float* inv,float* p,float* ds,
    float* y,float* dx,float* dq,cudaStream_t stream) {
  if (t<=0 || t>1024 || b<=0 || b>16 || n<=0 || n>4 || h<=0 || h>8192 ||
      !x || !q || !dy || !z || !inv || !p || !ds || !y || !dx || !dq)
    return cudaErrorInvalidValue;
  normalize<<<t*b,Width,0,stream>>>(h,x,z,inv);
  mix<<<t*n,Width,0,stream>>>(b,n,h,z,q,p,y);
  score_vjp<<<t*n*b,Width,0,stream>>>(b,n,h,z,p,y,dy,ds);
  input_vjp<<<t*b,Width,0,stream>>>(b,n,h,z,inv,q,p,ds,dy,dx);
  query_vjp<<<(n*h+Width-1)/Width,Width,0,stream>>>(t,b,n,h,z,ds,dq);
  return cudaGetLastError();
}
