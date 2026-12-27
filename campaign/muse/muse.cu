// Native CUDA/cuBLAS training for the pinned Muse Glimmer text decoder.
#include "cuda_train.cuh"
#include <fcntl.h>

struct MuseSpec {
  int t,h,f,l,q,k,d,v,window,pad,steps,warm;
  float lr,eps,post_eps,qk,multiplier,cap;
  std::vector<float> theta;

  explicit MuseSpec(const string& path) {
    std::ifstream in(path+"/spec.txt");
    ensure(bool(in>>t>>h>>f>>l>>q>>k>>d>>v>>window>>pad>>steps>>warm>>
                  lr>>eps>>post_eps>>qk>>multiplier>>cap),"invalid Muse spec");
    ensure(t>0 && t<=4096 && l>0 && l<=52 && q>0 && q<=32 &&
           k>0 && q%k==0 && d>0 && d<=128 && d%2==0 &&
           h>0 && h<=6656 && f>0 && f<=19968 && v>0 && v<=202048 &&
           pad>=0 && pad<v && window>0 && warm>=0 && steps>warm &&
           lr>0 && eps>0 && post_eps>0 && qk>0 && multiplier>0 && cap>0,"unsupported Muse spec");
    theta.resize(l);
    for(float& base:theta)
      ensure(bool(in>>base) && (base==0 || base==500000.f),"unsupported rotary configuration");
    string extra;
    ensure(!(in>>extra),"trailing spec data");
  }
};

struct MuseLayer {
  B *input_norm,*after_attention,*before_mlp,*after_mlp;
  B *q,*k,*v,*gate,*o,*gate_mlp,*up,*down;
};

struct MuseWeights {
  size_t count=0;
  B *embedding,*norm,*head;
  std::vector<MuseLayer> layers;

  explicit MuseWeights(const MuseSpec& s,B* flat=nullptr) {
    auto take=[&](size_t n) {
      size_t previous=count;
      count+=n;
      return flat?flat+previous:nullptr;
    };
    size_t h=s.h,f=s.f,q=s.q*s.d,k=s.k*s.d,v=s.v;
    embedding=take(v*h);
    for(int layer=0;layer<s.l;++layer)
      layers.push_back({take(h),take(h),take(h),take(h),take(q*h),take(k*h),take(k*h),
                        take(q*h),take(h*q),take(f*h),take(f*h),take(h*f)});
    norm=take(h);
    head=take(v*h);
  }
};

__global__ void muse_rms(const B* x,const B* gamma,B* y,int width,float eps,float shift,float scale) {
  const size_t row=size_t(blockIdx.x)*width;
  float sum=0;
  for(int j=threadIdx.x;j<width;j+=threads) {
    float val=fp(x[row+j]);
    sum+=val*val;
  }
  float inv=rsqrtf(reduce(sum)/width+eps);
  for(int j=threadIdx.x;j<width;j+=threads) {
    float weight=gamma?fp(gamma[j])+shift:1.f;
    y[row+j]=bf(fp(bf(fp(x[row+j])*inv*weight))*scale);
  }
}

__global__ void muse_drms(const B* x,const B* gamma,const B* dy,B* dx,float* partial,
                          int width,float eps,float shift,float scale) {
  const size_t row=size_t(blockIdx.x)*width;
  float sum=0,dot=0;
  for(int j=threadIdx.x;j<width;j+=threads) {
    float val=fp(x[row+j]),weight=gamma?fp(gamma[j])+shift:1.f;
    sum+=val*val;
    dot+=val*weight*fp(bf(fp(dy[row+j])*scale));
  }
  float inv=rsqrtf(reduce(sum)/width+eps);
  float projection=reduce(dot)*inv*inv/width;
  for(int j=threadIdx.x;j<width;j+=threads) {
    float val=fp(x[row+j]),weight=gamma?fp(gamma[j])+shift:1.f;
    float grad=fp(bf(fp(dy[row+j])*scale));
    if(partial) partial[row+j]=grad*val*inv;
    dx[row+j]=bf(inv*(weight*grad-val*projection));
  }
}

__global__ void window_softmax(const B* src,float* probs,B* dst,int tokens,int window,float scale) {
  int row=blockIdx.x*tokens,last=blockIdx.x%tokens;
  int first=max(0,last-window+1);
  float best=-INFINITY;
  for(int j=first+threadIdx.x;j<=last;j+=threads)
    best=fmaxf(best,fp(bf(fp(src[row+j])*scale)));
  best=reduce<true>(best);
  float sum=0;
  for(int j=threadIdx.x;j<tokens;j+=threads) {
    float p=j>=first && j<=last?expf(fp(bf(fp(src[row+j])*scale))-best):0.f;
    probs[row+j]=p;
    sum+=p;
  }
  sum=reduce(sum);
  for(int j=threadIdx.x;j<tokens;j+=threads) {
    float p=probs[row+j]/sum;
    probs[row+j]=p;
    dst[row+j]=bf(p);
  }
}

__global__ void activate_gate(const B* context,B* gate,B* output,int n) {
  int i=blockIdx.x*threads+threadIdx.x;
  if(i<n) {
    gate[i]=bf(1.f/(1.f+expf(-fp(gate[i]))));
    output[i]=bf(fp(context[i])*fp(gate[i]));
  }
}

__global__ void gate_backward(const B* context,const B* gate,const B* dy,B* dcontext,B* dgate,int n) {
  int i=blockIdx.x*threads+threadIdx.x;
  if(i<n) {
    float g=fp(gate[i]),grad=fp(dy[i]);
    dcontext[i]=bf(grad*g);
    dgate[i]=bf(fp(bf(grad*fp(context[i])))*g*(1.f-g));
  }
}

__global__ void scaled_loss(B* logits,const int* ids,float* losses,int tokens,int vocab,
                             float multiplier,float cap) {
  int row=blockIdx.x*vocab,label=ids[blockIdx.x+1];
  float best=-INFINITY,sum=0;
  for(int j=threadIdx.x;j<vocab;j+=threads) {
    float scaled=fp(bf(fp(logits[row+j])*multiplier));
    B logit=bf(cap*fp(bf(tanhf(fp(bf(scaled/cap))))));
    best=fmaxf(best,fp(logit));
  }
  best=reduce<true>(best);
  for(int j=threadIdx.x;j<vocab;j+=threads) {
    float scaled=fp(bf(fp(logits[row+j])*multiplier));
    B logit=bf(cap*fp(bf(tanhf(fp(bf(scaled/cap))))));
    sum+=expf(fp(logit)-best);
  }
  sum=reduce(sum);
  if(threadIdx.x==0) {
    float scaled=fp(bf(fp(logits[row+label])*multiplier));
    B logit=bf(cap*fp(bf(tanhf(fp(bf(scaled/cap))))));
    losses[blockIdx.x]=(best-fp(logit)+logf(sum))/tokens;
  }
  __syncthreads();
  for(int j=threadIdx.x;j<vocab;j+=threads) {
    float scaled=fp(bf(fp(logits[row+j])*multiplier));
    float tanh_value=fp(bf(tanhf(fp(bf(scaled/cap)))));
    float logit=fp(bf(cap*tanh_value));
    float grad=(expf(logit-best)/sum-(j==label?1.f:0.f))/tokens;
    logits[row+j]=bf(fp(bf(grad))*(1.f-tanh_value*tanh_value)*multiplier);
  }
}

struct MuseTape {
  B *x_norm,*q_raw,*k_raw,*q,*k,*v,*prob,*context,*gate,*gated,*attention;
  B *residual,*mlp_input,*mlp_gate,*up,*product,*mlp_out;
  float* softmax;

  MuseTape(Pool& pool,const MuseSpec& s) {
    int hidden=s.t*s.h, query=s.t*s.q*s.d, key=s.t*s.k*s.d, inner=s.t*s.f;
    size_t scores=size_t(s.q)*s.t*s.t;
    x_norm=pool.alloc(hidden);
    q_raw=pool.alloc(query); k_raw=pool.alloc(key);
    q=pool.alloc(query); k=pool.alloc(query); v=pool.alloc(query);
    prob=pool.alloc(scores); softmax=pool.alloc<float>(scores);
    context=pool.alloc(query); gate=pool.alloc(query); gated=pool.alloc(query);
    attention=pool.alloc(hidden); residual=pool.alloc(hidden); mlp_input=pool.alloc(hidden);
    mlp_gate=pool.alloc(inner); up=pool.alloc(inner); product=pool.alloc(inner);
    mlp_out=pool.alloc(hidden);
  }
};

struct MuseNetwork {
  const MuseSpec& s;
  Pool pool;
  Matmul mm;
  Events trace;
  size_t params;
  B *flat,*gradients;
  MuseWeights w;
  bool audit;
  MuseTape tape;
  std::vector<B*> hidden;
  B *lookup,*final_norm,*logits,*scores,*head_scratch,*head_tmp,*dq,*dk,*dv,*dgate;
  B *dx,*dh,*norm_grad,*df,*replay_output;
  float *rms_partial,*losses;
  float2* rotations;
  int* ids;
  Stats* stats;
  unsigned* saved_mismatch;

  static size_t gradient_elements(const MuseSpec& s,bool audit,size_t params) {
    const size_t hidden=s.h,query=s.q*s.d,key=s.k*s.d,inner=s.f;
    const size_t layer=4*hidden+hidden*(3*query+2*key+3*inner);
    return audit?params:std::max(layer,(size_t(s.v)+1)*hidden);
  }

  MuseNetwork(const MuseSpec& config,bool audit_gradients,bool scratch_only=false)
      :s(config),trace(s.l),params(MuseWeights(s).count),
       flat(pool.alloc(scratch_only?gradient_elements(s,false,params):params)),
       gradients(pool.alloc(gradient_elements(s,audit_gradients,params))),
       w(s,scratch_only?nullptr:flat),audit(audit_gradients),tape(pool,s) {
    const int h=s.t*s.h,q=s.t*s.q*s.d;
    for(int i=0;i<=s.l;++i) hidden.push_back(pool.alloc(h));
    lookup=pool.alloc(h); final_norm=pool.alloc(h); replay_output=pool.alloc(h);
    logits=pool.alloc(size_t(s.t)*s.v);
    scores=pool.alloc(size_t(s.q)*s.t*s.t);
    head_scratch=pool.alloc(q); head_tmp=pool.alloc(q);
    dq=pool.alloc(q); dk=pool.alloc(q); dv=pool.alloc(q); dgate=pool.alloc(q);
    dx=pool.alloc(h); dh=pool.alloc(h); norm_grad=pool.alloc(h); df=pool.alloc(s.t*s.f);
    rms_partial=pool.alloc<float>(std::max(h,q));
    losses=pool.alloc<float>(s.t); ids=pool.alloc<int>(s.t+1); stats=pool.alloc<Stats>(1);
    saved_mismatch=pool.alloc<unsigned>(1);
    rotations=pool.alloc<float2>(s.t*s.d/2);
    frequencies<<<s.t,s.d/2>>>(rotations,s.d/2,500000.f);
    if(!scratch_only) {
      const size_t actual_layer_size=(w.norm-w.layers.front().input_norm)/s.l;
      ensure(actual_layer_size<=gradient_elements(s,audit,params),"gradient slab too small");
    }
    check(cudaGetLastError());
  }

  B* gradient(B* parameter,B* base) {
    return gradients+(parameter-(audit?flat:base));
  }

  void rn(B* x,B* gamma,B* out,int rows,int width,float eps,float shift=0,float scale=1) {
    muse_rms<<<rows,threads>>>(x,gamma,out,width,eps,shift,scale);
  }

  void dn(B* x,B* gamma,B* dy,B* out,B* dgamma,int rows,int width,float eps,
          float shift=0,float scale=1) {
    muse_drms<<<rows,threads>>>(x,gamma,dy,out,dgamma?rms_partial:nullptr,width,eps,shift,scale);
    if(dgamma) dscale<<<width,threads>>>(rms_partial,dgamma,rows,width);
  }

  template<bool reverse>
  void heads(B* from,B* to,int count,bool rope=false) {
    int grid=blocks(s.t*count*s.d/2);
    if(rope) layout<reverse,true><<<grid,threads>>>(from,to,rotations,s.t,count,s.q,s.d);
    else layout<reverse,false><<<grid,threads>>>(from,to,rotations,s.t,count,s.q,s.d);
  }

  void attention(B* x,const MuseLayer& p,bool local) {
    const int t=s.t,h=s.h,q=s.q*s.d,k=s.k*s.d;
    auto& a=tape;
    rn(x,p.input_norm,a.x_norm,t,h,s.eps,1);
    mm.linear(a.x_norm,p.q,a.q_raw,t,h,q);
    mm.linear(a.x_norm,p.k,a.k_raw,t,h,k);
    mm.linear(a.x_norm,p.v,head_scratch,t,h,k);
    heads<false>(head_scratch,a.v,s.k);
    rn(a.q_raw,nullptr,head_scratch,t*s.q,s.d,s.eps,0,s.qk);
    heads<false>(head_scratch,a.q,s.q,local);
    rn(a.k_raw,nullptr,head_scratch,t*s.k,s.d,s.eps);
    heads<false>(head_scratch,a.k,s.k,local);
    mm.gemm(a.q,false,a.k,true,scores,t,t,s.d,s.q);
    window_softmax<<<t*s.q,threads>>>(scores,a.softmax,a.prob,t,local?s.window:t,1.f/sqrtf(s.d));
    mm.gemm(a.prob,false,a.v,false,head_scratch,t,s.d,t,s.q);
    heads<true>(head_scratch,a.context,s.q);
    mm.linear(a.x_norm,p.gate,a.gate,t,h,q);
    activate_gate<<<blocks(t*q),threads>>>(a.context,a.gate,a.gated,t*q);
    mm.linear(a.gated,p.o,a.attention,t,q,h);
    rn(a.attention,p.after_attention,a.residual,t,h,s.post_eps,1);
    add<<<blocks(t*h),threads>>>(a.residual,x,t*h);
  }

  void feedforward(const MuseLayer& p,B* out) {
    const int t=s.t,h=s.h,f=s.f;
    auto& a=tape;
    rn(a.residual,p.before_mlp,a.mlp_input,t,h,s.eps,1);
    mm.linear(a.mlp_input,p.gate_mlp,a.mlp_gate,t,h,f);
    mm.linear(a.mlp_input,p.up,a.up,t,h,f);
    swiglu<false><<<blocks(t*f),threads>>>(a.mlp_gate,a.up,a.product,t*f);
    mm.linear(a.product,p.down,a.mlp_out,t,f,h);
    rn(a.mlp_out,p.after_mlp,out,t,h,s.post_eps,1);
    add<<<blocks(t*h),threads>>>(out,a.residual,t*h);
  }

  void reverse_mlp(const MuseLayer& p) {
    const int t=s.t,h=s.h,f=s.f;
    auto& a=tape;
    auto g=[&](B* leaf){return gradient(leaf,p.input_norm);};
    dn(a.mlp_out,p.after_mlp,dx,dh,g(p.after_mlp),t,h,s.post_eps,1);
    mm.vjp(a.product,p.down,dh,df,g(p.down),t,f,h);
    swiglu<true><<<blocks(t*f),threads>>>(a.mlp_gate,a.up,df,t*f);
    mm.vjp(a.mlp_input,p.gate_mlp,a.mlp_gate,norm_grad,g(p.gate_mlp),t,h,f);
    mm.vjp(a.mlp_input,p.up,a.up,norm_grad,g(p.up),t,h,f,true);
    dn(a.residual,p.before_mlp,norm_grad,dh,g(p.before_mlp),t,h,s.eps,1);
    add<<<blocks(t*h),threads>>>(dx,dh,t*h);
  }

  void reverse_attention(B* x,const MuseLayer& p,bool local) {
    const int t=s.t,h=s.h,q=s.q*s.d,k=s.k*s.d;
    auto& a=tape;
    auto g=[&](B* leaf){return gradient(leaf,p.input_norm);};
    dn(a.attention,p.after_attention,dx,dh,g(p.after_attention),t,h,s.post_eps,1);
    mm.vjp(a.gated,p.o,dh,head_tmp,g(p.o),t,q,h);
    gate_backward<<<blocks(t*q),threads>>>(a.context,a.gate,head_tmp,head_scratch,dgate,t*q);
    heads<false>(head_scratch,head_tmp,s.q);
    mm.gemm(a.prob,true,head_tmp,false,dv,t,s.d,t,s.q);
    mm.gemm(head_tmp,false,a.v,true,scores,t,t,s.d,s.q);
    dcausal<<<t*s.q,threads>>>(a.softmax,scores,t,1.f/sqrtf(s.d));
    mm.gemm(scores,false,a.k,false,dq,t,s.d,t,s.q);
    mm.gemm(scores,true,a.q,false,dk,t,s.d,t,s.q);
    heads<true>(dq,head_scratch,s.q,local);
    dn(a.q_raw,nullptr,head_scratch,dq,nullptr,t*s.q,s.d,s.eps,0,s.qk);
    heads<true>(dk,head_scratch,s.k,local);
    dn(a.k_raw,nullptr,head_scratch,dk,nullptr,t*s.k,s.d,s.eps);
    heads<true>(dv,head_scratch,s.k);
    mm.vjp(a.x_norm,p.q,dq,norm_grad,g(p.q),t,h,q);
    mm.vjp(a.x_norm,p.k,dk,norm_grad,g(p.k),t,h,k,true);
    mm.vjp(a.x_norm,p.v,head_scratch,norm_grad,g(p.v),t,h,k,true);
    mm.vjp(a.x_norm,p.gate,dgate,norm_grad,g(p.gate),t,h,q,true);
    dn(x,p.input_norm,norm_grad,dh,g(p.input_norm),t,h,s.eps,1);
    add<<<blocks(t*h),threads>>>(dx,dh,t*h);
  }

  void update(B* begin,B* end) {
    if(!audit) {
      size_t count=end-begin;
      sgd<<<std::min(blocks(count),65535),threads>>>(begin,gradients,count,s.lr,stats);
    }
  }

  float step(const int* row) {
    const int t=s.t,h=s.h;
    trace.start();
    check(cudaMemcpy(ids,row,(t+1)*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemsetAsync(stats,0,sizeof(Stats)));
    gather<<<t,threads>>>(w.embedding,ids,lookup,h);
    rn(lookup,nullptr,hidden.front(),t,h,s.eps);
    trace.mark();
    for(int i=0;i<s.l;++i) {
      attention(hidden[i],w.layers[i],s.theta[i]>0);
      trace.mark();
      feedforward(w.layers[i],hidden[i+1]);
      trace.mark();
    }
    rn(hidden.back(),w.norm,final_norm,t,h,s.eps);
    mm.linear(final_norm,w.head,logits,t,h,s.v);
    scaled_loss<<<t,threads>>>(logits,ids,losses,t,s.v,s.multiplier,s.cap);
    loss_sum<<<1,threads>>>(losses,t);
    trace.mark();

    mm.vjp(final_norm,w.head,logits,dh,gradient(w.head,w.norm),t,h,s.v);
    dn(hidden.back(),w.norm,dh,dx,gradient(w.norm,w.norm),t,h,s.eps);
    update(w.norm,flat+params);
    trace.mark();
    for(int i=s.l-1;i>=0;--i) {
      const auto& p=w.layers[i];
      // Recompute only this layer's tape, keeping the same saved boundary input.
      attention(hidden[i],p,s.theta[i]>0);
      feedforward(p,replay_output);
      reverse_mlp(p);
      trace.mark();
      reverse_attention(hidden[i],p,s.theta[i]>0);
      update(p.input_norm,i+1<s.l?w.layers[i+1].input_norm:w.norm);
      trace.mark();
    }
    dn(lookup,nullptr,dx,dh,nullptr,t,h,s.eps);
    B* emb_grad=gradient(w.embedding,w.embedding);
    check(cudaMemsetAsync(emb_grad,0,size_t(s.v)*h*sizeof(B)));
    scatter<<<t,threads>>>(dh,ids,emb_grad,t,h);
    check(cudaMemsetAsync(emb_grad+size_t(s.pad)*h,0,h*sizeof(B)));
    update(w.embedding,w.layers.front().input_norm);
    trace.mark();
    if(audit) sgd<<<std::min(blocks(params),65535),threads>>>(flat,gradients,params,s.lr,stats);
    trace.mark();
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    float loss=0;
    check(cudaMemcpy(&loss,losses,sizeof(loss),cudaMemcpyDeviceToHost));
    ensure(std::isfinite(loss),"nonfinite loss");
    return loss;
  }

  void initialize(const string& data) {
    std::ifstream file(data+"/lut.bin",std::ios::binary);
    std::vector<B> host(65536);
    ensure(bool(file.read(reinterpret_cast<char*>(host.data()),host.size()*sizeof(B))) &&
           file.peek()==EOF,"invalid quantile table");
    B* gpu=pool.alloc(host.size());
    check(cudaMemcpy(gpu,host.data(),host.size()*sizeof(B),cudaMemcpyHostToDevice));
    initial_weights<<<4096,threads>>>(flat,params,gpu,321147);
    for(const auto& p:w.layers) check(cudaMemsetAsync(p.input_norm,0,4*s.h*sizeof(B)));
    check(cudaMemsetAsync(w.embedding+size_t(s.pad)*s.h,0,s.h*sizeof(B)));
    unit_scale<<<blocks(s.h),threads>>>(w.norm,s.h);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
  }

  MuseNetwork& engine() { return *this; }
  B* checkpoint_data() { return flat; }
  B* audit_data() { return gradients; }
  static const char* compute() { return sizeof(B)==2?"BF16 matmuls":"FP32 pedantic"; }
  bool uses_retained_tape() const { return false; }
  size_t retained_layers() const { return 0; }
};

string read_all(const string& path) {
  std::ifstream input(path,std::ios::binary);
  ensure(bool(input),"open metadata");
  return {std::istreambuf_iterator<char>(input),{}};
}

void sync_directory(const string& path) {
  int description=open(path.c_str(),O_RDONLY|O_DIRECTORY);
  ensure(description>=0,"open checkpoint directory");
  bool synced=fsync(description)==0;
  bool closed=close(description)==0;
  ensure(synced && closed,"sync checkpoint directory");
}

template<class Network,class Storage>
int train_muse(int argc,char** argv) try {
  ensure(argc==3 || (argc==4 && string(argv[3])=="--audit"),"usage: muse DATA OUT [--audit]");
  const string data=argv[1],out=argv[2];
  const MuseSpec s(data);
  const bool audit=argc==4;
  ensure(!audit || (s.h<=128 && s.l<=4),"full audit requires reduced development geometry");
  std::vector<int> rows(size_t(s.steps+1)*(s.t+1));
  std::ifstream ids_file(data+"/ids.bin",std::ios::binary);
  ensure(bool(ids_file.read(reinterpret_cast<char*>(rows.data()),rows.size()*sizeof(int))) &&
         ids_file.peek()==EOF,"invalid token file");
  for(int token:rows) ensure(token>=0 && token<s.v,"token outside vocabulary");
  ensure(std::filesystem::create_directory(out),"output already exists");
  auto setup=Clock::now();
  check(cudaSetDevice(0));
  cudaDeviceProp gpu{};
  check(cudaGetDeviceProperties(&gpu,0));
  int version,blas;
  check(cudaRuntimeGetVersion(&version));
  Network runner(s,audit);
  auto& net=runner.engine();
  check(cublasGetVersion(net.mm.handle,&blas));
  runner.initialize(data);
  if(audit) transfer(out+"/init.bin",runner.checkpoint_data(),net.params,true);
  std::ofstream trace(out+"/steps.jsonl");
  ensure(bool(trace),"open trace");
  trace<<std::setprecision(12);
  double warm_ms=0;
  auto started=Clock::now();
  for(int i=0;i<s.steps;++i) {
    auto before=Clock::now();
    float loss=runner.step(rows.data()+size_t(i)*(s.t+1));
    double ms=elapsed(before);
    Stats stats;
    check(cudaMemcpy(&stats,net.stats,sizeof(stats),cudaMemcpyDeviceToHost));
    ensure(stats.nonfinite==0 && stats.changed>0 && std::isfinite(stats.sumsq) && stats.sumsq>0,
           "nonfinite or ineffective update");
    trace<<"{\"step\":"<<i<<",\"seconds\":"<<ms/1000<<",\"loss\":"<<loss
         <<",\"changed\":"<<stats.changed;
    net.trace.write(trace,s.l);
    trace<<"}\n"<<std::flush;
    ensure(bool(trace),"write step trace");
    if(i>=s.warm) warm_ms+=ms;
    if(audit) {
      transfer(out+"/grad-"+std::to_string(i)+".bin",runner.audit_data(),net.params,true);
      transfer(out+"/state-"+std::to_string(i)+".bin",runner.checkpoint_data(),net.params,true);
    }
    std::cout<<"step "<<i<<" "<<ms<<" "<<loss<<"\n"<<std::flush;
  }
  auto save_started=Clock::now();
  const string pending=out+"/checkpoint.pending", published=out+"/checkpoint";
  ensure(std::filesystem::create_directory(pending),"checkpoint already staging");
  fast_save(pending+"/weights.bin",runner.checkpoint_data(),net.params);
  std::filesystem::copy_file(data+"/spec.txt",pending+"/spec.txt");
  std::filesystem::copy_file(data+"/case.json",pending+"/case.json");
  for(const auto* leaf:{"spec.txt","case.json"}) {
    auto path=pending+"/"+leaf;
    int fd=open(path.c_str(),O_RDONLY);
    ensure(fd>=0,"open checkpoint metadata");
    bool synced=fsync(fd)==0;
    bool closed=close(fd)==0;
    ensure(synced && closed,"sync checkpoint metadata");
  }
  sync_directory(pending);
  std::filesystem::rename(pending,published);
  sync_directory(out);
  const double checkpoint_ms=elapsed(save_started), committed_ms=elapsed(started);
  const int* next=rows.data()+size_t(s.steps)*(s.t+1);
  float expected=runner.step(next);
  fast_save(out+"/replay-expected.bin",runner.checkpoint_data(),net.params);
  ensure(read_all(published+"/spec.txt")==read_all(data+"/spec.txt") &&
         read_all(published+"/case.json")==read_all(data+"/case.json"),"checkpoint identity changed");
  auto reload_started=Clock::now();
  transfer(published+"/weights.bin",runner.checkpoint_data(),net.params,false);
  double reload_ms=elapsed(reload_started);
  float actual=runner.step(next);
  ensure(expected==actual,"checkpoint next-step loss differs");
  constexpr size_t chunk=16*1024*1024;
  Storage* pinned;
  check(cudaMallocHost(&pinned,chunk*sizeof(Storage)));
  compare_file(out+"/replay-expected.bin",runner.checkpoint_data(),net.params,
               net.pool.template alloc<Storage>(chunk),pinned,chunk,net.saved_mismatch);
  check(cudaFreeHost(pinned));
  ensure(std::remove((out+"/replay-expected.bin").c_str())==0,"remove exact verification snapshot");
  double verified_ms=elapsed(started);
  const auto targets=size_t(s.steps)*s.t;
  std::ofstream output(out+"/run.json");
  output<<std::setprecision(12)<<"{\"backend\":\"Ferric CUDA/cuBLAS\",\"gpu\":"<<std::quoted(gpu.name)
        <<",\"architecture\":\"Muse Glimmer text decoder\",\"layers\":"<<s.l<<",\"parameters\":"<<net.params
        <<",\"dtype\":\""<<(sizeof(Storage)==2?"BF16":"FP32")<<"\",\"compute\":\""<<Network::compute()
        <<"\",\"cuda\":"<<version<<",\"cublas\":"<<blas
        <<",\"retained_feedforward\":"<<(runner.uses_retained_tape()?"true":"false")
        <<",\"retained_layers\":"<<runner.retained_layers()
        <<",\"warm_tokens_s\":"<<1000*s.t*(s.steps-s.warm)/warm_ms
        <<",\"commit_s\":"<<committed_ms/1000<<",\"goodput\":"<<1000*targets/committed_ms
        <<",\"checkpoint_s\":"<<checkpoint_ms/1000<<",\"restore_s\":"<<reload_ms/1000
        <<",\"verified_s\":"<<verified_ms/1000<<",\"verified_goodput\":"<<1000*targets/verified_ms
        <<",\"setup_to_verified_s\":"<<elapsed(setup)/1000<<",\"committed_tokens\":"<<targets
        <<",\"checkpoint_replay_bitwise\":true,\"next_loss\":"<<actual
        <<",\"workspace_bytes\":"<<net.pool.bytes<<"}\n";
  output.close();
  ensure(bool(output),"write results");
  std::cout<<read_all(out+"/run.json");
  return 0;
} catch(const std::exception& error) {
  std::cerr<<"Muse CUDA: "<<error.what()<<"\n";
  return 1;
}

#ifndef MUSE_LIBRARY
int main(int argc,char** argv) {
  return train_muse<MuseNetwork,B>(argc,argv);
}
#endif
