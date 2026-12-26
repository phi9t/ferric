#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <cstdio>
#define CUDA(x) do { if((x)!=cudaSuccess) throw std::runtime_error("cuda"); }while(0)
#define BLAS(x) do { if((x)!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublas"); }while(0)
#define KERNEL(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=gridDim.x*blockDim.x)
#define LAUNCH(kernel,n,...) kernel<<<((n)+127)/128,128,0,stream>>>(__VA_ARGS__); CUDA(cudaGetLastError())
struct Buf {
 float *p=nullptr;size_t n;
 explicit Buf(size_t count):n(count){CUDA(cudaMalloc(&p,n*sizeof(float)));}
 ~Buf(){if(p)cudaFree(p);}
 Buf(const Buf&)=delete;Buf& operator=(const Buf&)=delete;
 operator float*()const{return p;}
};
__device__ float sig(float a){return 1.f/(1.f+expf(-a));}
__global__ void gather(const float*table,const int*ids,float*e,int T,int N,int E){KERNEL(T*N*E){e[i]=table[ids[i/E]*E+i%E];}}
__global__ void scatter(const float*de,const int*ids,float*dt,int T,int N,int E,int U){KERNEL(U*E){float s=0;for(int a=0;a<T*N;++a)if(ids[a]==i/E)s+=de[a*E+i%E];dt[i]=s;}}
__global__ void norm(const float*x,const float*w,float*y,float*unit,float*inv,int T,int C,int H){
 KERNEL(T*C){int a=i*H;float s=0;for(int h=0;h<H;++h)s+=x[a+h]*x[a+h];float r=rsqrtf(s/H+1e-6f);inv[i]=r;
 for(int h=0;h<H;++h){int z=a+h;unit[z]=x[z]*r;y[z]=unit[z]*(1+w[z%(C*H)]);}}
}
__global__ void norm_dx(const float*d,const float*w,const float*u,const float*inv,float*dx,int T,int C,int H){
 KERNEL(T*C){int a=i*H;float s=0;for(int h=0;h<H;++h){int z=a+h;s+=d[z]*(1+w[z%(C*H)])*u[z];}
 for(int h=0;h<H;++h){int z=a+h;dx[z]=(d[z]*(1+w[z%(C*H)])-u[z]*s/H)*inv[i];}}
}
__global__ void norm_dw(const float*d,const float*u,float*dw,int T,int D){KERNEL(D){float s=0;for(int t=0;t<T;++t)s+=d[t*D+i]*u[t*D+i];dw[i]=s;}}
__global__ void gate_fwd(const float*k,const float*q,const float*v,float*raw,float*g,float*gg,int T,int C,int H){
 KERNEL(T*C){int t=i/C,a=i*H;float s=0;for(int h=0;h<H;++h)s+=k[a+h]*q[a+h];s*=rsqrtf(float(H));raw[i]=s;float alpha=sig(s==0?0.f:copysignf(sqrtf(fmaxf(fabsf(s),1e-6f)),s));g[i]=alpha;
 for(int h=0;h<H;++h)gg[a+h]=alpha*v[t*H+h];}
}
__global__ void gate_v(const float*d,const float*g,float*dv,int T,int C,int H){
 KERNEL(T*H){int t=i/H,h=i%H;float s=0;for(int c=0;c<C;++c)s+=d[(t*C+c)*H+h]*g[t*C+c];dv[i]=s;}
}
__global__ void gate_qk(const float*d,const float*k,const float*q,const float*v,const float*g,const float*r,float*dk,float*dq,int T,int C,int H){
 KERNEL(T*C){int a=i*H,t=i/C;float s=0;for(int h=0;h<H;++h)s+=d[a+h]*v[t*H+h];float z=r[i],u=g[i];float dr=fabsf(z)>1e-6f?s*u*(1-u)*.5f*rsqrtf(fabsf(z))*rsqrtf(float(H)):0.f;
 for(int h=0;h<H;++h){dk[a+h]=dr*q[a+h];dq[a+h]=dr*k[a+h];}}
}
__global__ void conv_fwd(const float*n,const float*w,const float*gg,float*z,float*y,int T,int D,int K,int dil){
 KERNEL(T*D){int t=i/D,h=i%D;float s=0;for(int k=0;k<K;++k){int p=t-(K-1-k)*dil;if(p>=0)s+=n[p*D+h]*w[h*K+k];}z[i]=s;y[i]=gg[i]+s*sig(s);}
}
__global__ void conv_dz(const float*d,const float*z,float*dz,int n){KERNEL(n){float a=sig(z[i]);dz[i]=d[i]*a*(1+z[i]*(1-a));}}
__global__ void conv_dn(const float*dz,const float*w,float*dn,int T,int D,int K,int dil){KERNEL(T*D){int t=i/D,h=i%D;float s=0;for(int k=0;k<K;++k){int p=t+(K-1-k)*dil;if(p<T)s+=dz[p*D+h]*w[h*K+k];}dn[i]=s;}}
__global__ void conv_dw(const float*dz,const float*n,float*dw,int T,int D,int K,int dil){KERNEL(D*K){int h=i/K,k=i%K,delay=(K-1-k)*dil;float s=0;for(int t=delay;t<T;++t)s+=dz[t*D+h]*n[(t-delay)*D+h];dw[i]=s;}}
__global__ void add(const float*a,const float*b,float*c,int n){KERNEL(n){c[i]=a[i]+b[i];}}
void mm(cublasHandle_t h,const float*a,const float*b,float*c,int m,int n,int k,bool ta=false,bool tb=false,float beta=0.f){
 float alpha=1.f;BLAS(cublasSgemm(h,tb?CUBLAS_OP_T:CUBLAS_OP_N,ta?CUBLAS_OP_T:CUBLAS_OP_N,n,m,k,&alpha,b,tb?k:n,a,ta?m:k,&beta,c,n));
}
// Pure CUDA/cuBLAS implementation. Caller-owned inputs/outputs are device resident;
// this correctness-first prototype allocates its tape per invocation; not the final ABI.
void ple_device(int T,int H,int C,int N,int E,int U,int K,int dil,const float*const*p,const int*ids,const float*dy,float*y,float*const*g,cudaStream_t stream,cublasHandle_t blas){
 int D=C*H,M=N*E;Buf emb(T*M),key0(T*D),key(T*D),ku(T*D),ki(T*C),query(T*D),qu(T*D),qi(T*C),val(T*H),raw(T*C),gate(T*C),gg(T*D),n(T*D),nu(T*D),ni(T*C),z(T*D);
 LAUNCH(gather,T*M,p[1],ids,emb.p,T,N,E);
 mm(blas,emb,p[2],key0,T,D,M,false,true);
 LAUNCH(norm,T*C,key0.p,p[4],key.p,ku.p,ki.p,T,C,H);
 LAUNCH(norm,T*C,p[0],p[5],query.p,qu.p,qi.p,T,C,H);
 mm(blas,emb,p[3],val,T,H,M,false,true);
 LAUNCH(gate_fwd,T*C,key.p,query.p,val.p,raw.p,gate.p,gg.p,T,C,H);
 LAUNCH(norm,T*C,gg.p,p[6],n.p,nu.p,ni.p,T,C,H);
 LAUNCH(conv_fwd,T*D,n.p,p[7],gg.p,z.p,y,T,D,K,dil);
 Buf dz(T*D),dn(T*D),dg0(T*D),dg(T*D),dv(T*H),dk(T*D),dq(T*D),dk0(T*D),de(T*M);
 LAUNCH(conv_dz,T*D,dy,z.p,dz.p,T*D);
 LAUNCH(conv_dn,T*D,dz.p,p[7],dn.p,T,D,K,dil);
 LAUNCH(conv_dw,D*K,dz.p,n.p,g[7],T,D,K,dil);
 LAUNCH(norm_dx,T*C,dn.p,p[6],nu.p,ni.p,dg0.p,T,C,H);
 LAUNCH(norm_dw,D,dn.p,nu.p,g[6],T,D);
 LAUNCH(add,T*D,dy,dg0.p,dg.p,T*D);
 LAUNCH(gate_v,T*H,dg.p,gate.p,dv.p,T,C,H);
 LAUNCH(gate_qk,T*C,dg.p,key.p,query.p,val.p,gate.p,raw.p,dk.p,dq.p,T,C,H);
 LAUNCH(norm_dx,T*C,dk.p,p[4],ku.p,ki.p,dk0.p,T,C,H);
 LAUNCH(norm_dw,D,dk.p,ku.p,g[4],T,D);
 LAUNCH(norm_dx,T*C,dq.p,p[5],qu.p,qi.p,g[0],T,C,H);
 LAUNCH(norm_dw,D,dq.p,qu.p,g[5],T,D);
 mm(blas,dk0,p[2],de,T,M,D);
 mm(blas,dv,p[3],de,T,M,H,false,false,1.f);
 mm(blas,dk0,emb,g[2],D,M,T,true,false);
 mm(blas,dv,emb,g[3],H,M,T,true,false);
 LAUNCH(scatter,U*E,de.p,ids,g[1],T,N,E,U);
 CUDA(cudaStreamSynchronize(stream));
}
// Host-only differential test harness. The training implementation above has no Python,
// JAX or Torch dependencies and no host tensors in its operation sequence.
extern "C" int ferric_ple_test(int T,int H,int C,int N,int E,int U,int K,int dil,const float*const*host,const int*idx,const float*hd,float*hy,float*const*hg){
 cudaStream_t stream=nullptr;cublasHandle_t blas=nullptr;int*ids=nullptr;
 try {
 if(T<1||H<1||C<1||N<1||E<1||U<1||K<1||dil<1)return 2;
 for(int i=0;i<T*N;++i)if(idx[i]<0||idx[i]>=U)return 2;
 CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));BLAS(cublasCreate(&blas));BLAS(cublasSetStream(blas,stream));BLAS(cublasSetMathMode(blas,CUBLAS_PEDANTIC_MATH));
 int D=C*H,M=N*E;size_t sizes[]={size_t(T)*D,size_t(U)*E,size_t(D)*M,size_t(H)*M,size_t(D),size_t(D),size_t(D),size_t(D)*K};
 std::vector<Buf*> ps,gs; // owning buffers cleaned with scope below
 struct Owned{ std::vector<Buf*> v;~Owned(){for(auto b:v)delete b;} } owned;
 const float* p[8];float* g[8];
 for(int i=0;i<8;++i){auto a=new Buf(sizes[i]);owned.v.push_back(a);auto b=new Buf(sizes[i]);owned.v.push_back(b);p[i]=a->p;g[i]=b->p;CUDA(cudaMemcpyAsync(a->p,host[i],sizes[i]*sizeof(float),cudaMemcpyHostToDevice,stream));}
 Buf dy(size_t(T)*D),y(size_t(T)*D);CUDA(cudaMalloc(&ids,size_t(T)*N*sizeof(int)));CUDA(cudaMemcpyAsync(ids,idx,size_t(T)*N*sizeof(int),cudaMemcpyHostToDevice,stream));CUDA(cudaMemcpyAsync(dy.p,hd,dy.n*sizeof(float),cudaMemcpyHostToDevice,stream));
 ple_device(T,H,C,N,E,U,K,dil,p,ids,dy.p,y.p,g,stream,blas);
 CUDA(cudaMemcpyAsync(hy,y.p,y.n*sizeof(float),cudaMemcpyDeviceToHost,stream));
 for(int i=0;i<8;++i)CUDA(cudaMemcpyAsync(hg[i],g[i],sizes[i]*sizeof(float),cudaMemcpyDeviceToHost,stream));
 CUDA(cudaStreamSynchronize(stream));cudaFree(ids);ids=nullptr;cublasDestroy(blas);blas=nullptr;cudaStreamDestroy(stream);return 0;
 }catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());if(ids)cudaFree(ids);if(blas)cublasDestroy(blas);if(stream)cudaStreamDestroy(stream);return 1;}
}
