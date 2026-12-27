// BF16 resident storage with FP32 computation and one FP32 layer workspace.
#define MUSE_FP32
#define MUSE_LIBRARY
#include "muse.cu"
#include "ffn_budget.hpp"

using Packed = __nv_bfloat16;

struct FeedforwardTape {
  float *input,*gate,*up,*product,*output;

  FeedforwardTape()=default;

  FeedforwardTape(Pool& pool,const MuseSpec& s)
      :input(pool.alloc(s.t*s.h)),gate(pool.alloc(s.t*s.f)),up(pool.alloc(s.t*s.f)),
       product(pool.alloc(s.t*s.f)),output(pool.alloc(s.t*s.h)) {}

  explicit FeedforwardTape(const MuseTape& tape)
      :input(tape.mlp_input),gate(tape.mlp_gate),up(tape.up),
       product(tape.product),output(tape.mlp_out) {}

  void bind(MuseTape& tape) const {
    tape.mlp_input=input;
    tape.mlp_gate=gate;
    tape.up=up;
    tape.product=product;
    tape.mlp_out=output;
  }
};

struct GradientStream {
  static constexpr size_t chunk=4U*1024*1024;
  std::FILE* file=nullptr;
  float* scratch=nullptr;
  std::vector<float> expected;
  size_t compared=0;
  bool reading;

  GradientStream(const string& path,bool verify):reading(verify) {
    file=std::fopen(path.c_str(),reading?"rb":"wb");
    ensure(file!=nullptr,"open full gradient audit");
    check(cudaMallocHost(&scratch,chunk*sizeof(float)));
    if(reading) expected.resize(chunk);
  }

  ~GradientStream() {
    if(file) std::fclose(file);
    if(scratch) cudaFreeHost(scratch);
  }

  void visit(size_t offset,const float* gpu,size_t count) {
    ensure(::fseeko(file,offset*sizeof(float),SEEK_SET)==0,"seek full gradient audit");
    for(size_t i=0;i<count;i+=chunk) {
      size_t length=std::min(chunk,count-i);
      check(cudaMemcpy(scratch,gpu+i,length*sizeof(float),cudaMemcpyDeviceToHost));
      if(reading) {
        ensure(std::fread(expected.data(),sizeof(float),length,file)==length,"short gradient read");
        ensure(std::memcmp(scratch,expected.data(),length*sizeof(float))==0,
               "retained tape gradient differs");
      } else {
        ensure(std::fwrite(scratch,sizeof(float),length,file)==length,"short gradient write");
      }
      compared+=length;
    }
  }

  void finish(size_t parameters) {
    ensure(compared==parameters,"incomplete gradient audit");
    int status=std::fclose(file);
    file=nullptr;
    ensure(status==0,"close full gradient audit");
  }
};

__global__ void initialize_packed(Packed* model,size_t size,const Packed* quantiles,uint64_t seed) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size;i+=size_t(gridDim.x)*blockDim.x) {
    uint64_t x=(uint64_t(i)+seed+1)*0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    x^=x>>31;
    model[i]=quantiles[x&65535];
  }
}

__global__ void packed_ones(Packed* output,size_t count) {
  size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(index<count) output[index]=__float2bfloat16_rn(1.f);
}

__global__ void unpack_weights(const Packed* source,float* output,size_t count) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x)
    output[i]=__bfloat162float(source[i]);
}

__global__ void gather_packed(const Packed* table,const int* tokens,float* output,int width) {
  const int row=blockIdx.x, token=tokens[row];
  for(int j=threadIdx.x;j<width;j+=threads)
    output[size_t(row)*width+j]=__bfloat162float(table[size_t(token)*width+j]);
}

__global__ void update_packed(Packed* weights,const float* gradients,size_t count,float lr,Stats* stats) {
  float squared=0,changed=0;
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x) {
    const float prev=__bfloat162float(weights[i]),grad=gradients[i];
    Packed next=__float2bfloat16_rn(prev-lr*grad);
    if(!isfinite(grad) || !isfinite(__bfloat162float(next))) atomicExch(&stats->nonfinite,1u);
    squared+=grad*grad;
    changed+=__bfloat162float(next)!=prev;
    weights[i]=next;
  }
  const float sum=reduce(squared),total=reduce(changed);
  if(!threadIdx.x) {
    atomicAdd(&stats->sumsq,sum);
    atomicAdd(&stats->changed,static_cast<unsigned long long>(total));
  }
}

struct CompactMuse {
  const MuseSpec& s;
  MuseNetwork net;
  size_t embedding_size,layer_size,tail_offset;
  Packed* weights;
  float* audit;
  Packed* init_lut=nullptr;
  const FeedforwardTape reusable;
  std::vector<FeedforwardTape> retained;
  GradientStream* streamed_audit=nullptr;
  bool cache_feedforward=false;

  CompactMuse(const MuseSpec& config,bool save_gradients)
      :s(config),net(s,false,true),embedding_size(size_t(s.v)*s.h),
       layer_size(4*size_t(s.h)+size_t(s.h)*(3*s.q*s.d+2*s.k*s.d+3*s.f)),
       tail_offset(embedding_size+s.l*layer_size),weights(net.pool.alloc<Packed>(net.params)),
       audit(save_gradients?net.pool.alloc<float>(net.params):nullptr),reusable(net.tape) {
    ensure(tail_offset+embedding_size+s.h==net.params,"packed layout mismatch");
    cache_feedforward=std::getenv("MUSE_RETAIN_FFN")!=nullptr;
    const bool allocate_tapes=cache_feedforward || std::getenv("MUSE_PAIR_FFN");
    const char* requested=std::getenv("MUSE_FFN_CACHE_LAYERS");
    ensure(!requested || allocate_tapes,"a cache-layer count needs a retained feed-forward path");
    if(allocate_tapes) {
      size_t free=0,total=0;
      check(cudaMemGetInfo(&free,&total));
      const size_t layer_bytes=size_t(s.t)*(2*s.h+3*s.f)*sizeof(float);
      const int count=feedforward_cache_layers(requested?requested:"",s.l,layer_bytes,free);
      for(int i=0;i<count;++i) retained.emplace_back(net.pool,s);
    }
  }

  size_t layer_offset(int index) const { return embedding_size+index*layer_size; }
  static int grid(size_t size) { return std::min(blocks(size),65535); }

  MuseLayer layer_view() {
    float* cursor=net.flat;
    auto take=[&](size_t size) {
      float* start=cursor;
      cursor+=size;
      return start;
    };
    size_t h=s.h,q=s.q*s.d,k=s.k*s.d,f=s.f;
    MuseLayer p{take(h),take(h),take(h),take(h),take(q*h),take(k*h),take(k*h),
                take(q*h),take(h*q),take(f*h),take(f*h),take(h*f)};
    ensure(size_t(cursor-net.flat)==layer_size,"packed layer view mismatch");
    return p;
  }

  void initialize(const string& data) {
    if(!init_lut) {
      std::ifstream file(data+"/lut.bin",std::ios::binary);
      std::vector<Packed> quantiles(65536);
      ensure(bool(file.read(reinterpret_cast<char*>(quantiles.data()),quantiles.size()*sizeof(Packed))) &&
             file.peek()==EOF,"invalid packed quantile table");
      init_lut=net.pool.alloc<Packed>(quantiles.size());
      check(cudaMemcpy(init_lut,quantiles.data(),quantiles.size()*sizeof(Packed),cudaMemcpyHostToDevice));
    }
    initialize_packed<<<4096,threads>>>(weights,net.params,init_lut,321147);
    for(int index=0;index<s.l;++index)
      check(cudaMemsetAsync(weights+layer_offset(index),0,4*s.h*sizeof(Packed)));
    check(cudaMemsetAsync(weights+size_t(s.pad)*s.h,0,s.h*sizeof(Packed)));
    packed_ones<<<blocks(s.h),threads>>>(weights+tail_offset,s.h);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
  }

  bool retains(int layer) const {
    return cache_feedforward && size_t(layer)<retained.size();
  }

  void materialize(size_t offset,size_t count) {
    unpack_weights<<<grid(count),threads>>>(weights+offset,net.flat,count);
  }

  void update(size_t offset,size_t count) {
    if(streamed_audit) streamed_audit->visit(offset,net.gradients,count);
    if(audit)
      check(cudaMemcpyAsync(audit+offset,net.gradients,count*sizeof(float),cudaMemcpyDeviceToDevice));
    update_packed<<<grid(count),threads>>>(weights+offset,net.gradients,count,s.lr,net.stats);
  }

  float step(const int* row) {
    const int tokens=s.t,hidden=s.h;
    const size_t tail_size=embedding_size+hidden;
    const MuseLayer view=layer_view();
    net.trace.start();
    check(cudaMemcpy(net.ids,row,(tokens+1)*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemsetAsync(net.stats,0,sizeof(Stats)));
    gather_packed<<<tokens,threads>>>(weights,net.ids,net.lookup,hidden);
    net.rn(net.lookup,nullptr,net.hidden.front(),tokens,hidden,s.eps);
    net.trace.mark();
    for(int i=0;i<s.l;++i) {
      materialize(layer_offset(i),layer_size);
      net.attention(net.hidden[i],view,s.theta[i]>0);
      net.trace.mark();
      (retains(i)?retained[i]:reusable).bind(net.tape);
      net.feedforward(view,net.hidden[i+1]);
      net.trace.mark();
    }
    materialize(tail_offset,tail_size);
    float* gamma=net.flat;
    float* head=gamma+hidden;
    net.rn(net.hidden.back(),gamma,net.final_norm,tokens,hidden,s.eps);
    net.mm.linear(net.final_norm,head,net.logits,tokens,hidden,s.v);
    scaled_loss<<<tokens,threads>>>(net.logits,net.ids,net.losses,tokens,s.v,s.multiplier,s.cap);
    loss_sum<<<1,threads>>>(net.losses,tokens);
    net.trace.mark();

    net.mm.vjp(net.final_norm,head,net.logits,net.dh,net.gradients+hidden,tokens,hidden,s.v);
    net.dn(net.hidden.back(),gamma,net.dh,net.dx,net.gradients,tokens,hidden,s.eps);
    update(tail_offset,tail_size);
    net.trace.mark();
    for(int i=s.l-1;i>=0;--i) {
      size_t offset=layer_offset(i);
      materialize(offset,layer_size);
      net.attention(net.hidden[i],view,s.theta[i]>0);
      (retains(i)?retained[i]:reusable).bind(net.tape);
      if(!retains(i)) net.feedforward(view,net.replay_output);
      net.reverse_mlp(view);
      net.trace.mark();
      net.reverse_attention(net.hidden[i],view,s.theta[i]>0);
      update(offset,layer_size);
      net.trace.mark();
    }
    net.dn(net.lookup,nullptr,net.dx,net.dh,nullptr,tokens,hidden,s.eps);
    check(cudaMemsetAsync(net.gradients,0,embedding_size*sizeof(float)));
    scatter<<<tokens,threads>>>(net.dh,net.ids,net.gradients,tokens,hidden);
    check(cudaMemsetAsync(net.gradients+size_t(s.pad)*hidden,0,hidden*sizeof(float)));
    update(0,embedding_size);
    net.trace.mark();
    net.trace.mark();
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    float loss=0;
    check(cudaMemcpy(&loss,net.losses,sizeof(loss),cudaMemcpyDeviceToHost));
    ensure(std::isfinite(loss),"nonfinite packed loss");
    return loss;
  }

  MuseNetwork& engine() { return net; }
  Packed* checkpoint_data() { return weights; }
  float* audit_data() { return audit; }
  static const char* compute() { return "FP32 pedantic with BF16 weight storage"; }
  bool uses_retained_tape() const { return cache_feedforward; }
  size_t retained_layers() const { return cache_feedforward?retained.size():0; }
};

int pair_feedforward(const string& data,const string& out) try {
  ensure(std::getenv("MUSE_PAIR_FFN")!=nullptr,"enable paired tape allocation");
  const MuseSpec s(data);
  ensure(s.steps>=10,"paired fixture needs distinct changing rows");
  std::vector<int> rows(size_t(s.steps+1)*(s.t+1));
  std::ifstream input(data+"/ids.bin",std::ios::binary);
  ensure(bool(input.read(reinterpret_cast<char*>(rows.data()),rows.size()*sizeof(int))) &&
         input.peek()==EOF,"invalid paired rows");
  for(int token:rows) ensure(token>=0 && token<s.v,"paired token outside vocabulary");
  ensure(std::filesystem::create_directory(out),"paired output already exists");
  const auto row=[&](int index){return rows.data()+size_t(index)*(s.t+1);};
  CompactMuse model(s,false);
  const auto step_checked=[&](int index) {
    float loss=model.step(row(index));
    Stats stats;
    check(cudaMemcpy(&stats,model.net.stats,sizeof(stats),cudaMemcpyDeviceToHost));
    ensure(stats.nonfinite==0 && stats.changed>0 && std::isfinite(stats.sumsq) && stats.sumsq>0,
           "nonfinite or ineffective paired update");
    return loss;
  };
  std::ofstream pairs(out+"/pairs.jsonl");
  pairs<<std::setprecision(12);
  std::vector<double> scores;
  int wins=0;
  for(int pair=0;pair<6;++pair) {
    std::vector<float> losses[2];
    double measured[2]={};
    for(int trial=0;trial<2;++trial) {
      const int arm=(pair+trial)%2;
      model.cache_feedforward=arm==1;
      model.initialize(data);
      step_checked(pair);
      for(int step=1;step<=2;++step) {
        auto start=Clock::now();
        losses[arm].push_back(step_checked(pair+step));
        measured[arm]+=elapsed(start);
      }
    }
    ensure(losses[0]==losses[1],"paired loss differs");
    const double score=measured[0]/measured[1];
    wins+=score>1;
    scores.push_back(score);
    pairs<<"{\"pair\":"<<pair<<",\"order\":\""<<(pair%2?"BA":"AB")
         <<"\",\"control_ms\":"<<measured[0]/2<<",\"candidate_ms\":"<<measured[1]/2
         <<",\"first_timed_row\":"<<pair+1<<",\"ratio\":"<<score<<",\"loss_exact\":true}\n"<<std::flush;
    std::cout<<"pair "<<pair<<" "<<score<<"\n"<<std::flush;
  }

  const string gradient_path=out+"/gradient-proof.bin",state_path=out+"/state-proof.bin";
  float results[2]={};
  for(int arm=0;arm<2;++arm) {
    model.cache_feedforward=arm==1;
    model.initialize(data);
    step_checked(5);
    step_checked(6);
    GradientStream gradients(gradient_path,arm==1);
    model.streamed_audit=&gradients;
    results[arm]=step_checked(7);
    gradients.finish(model.net.params);
    model.streamed_audit=nullptr;
    if(arm==0) {
      fast_save(state_path,model.weights,model.net.params);
    } else {
      constexpr size_t chunk=16U*1024*1024;
      Packed* pinned;
      check(cudaMallocHost(&pinned,chunk*sizeof(Packed)));
      compare_file(state_path,model.weights,model.net.params,model.net.pool.alloc<Packed>(chunk),
                   pinned,chunk,model.net.saved_mismatch);
      check(cudaFreeHost(pinned));
    }
  }
  ensure(results[0]==results[1],"full audit loss differs");
  ensure(std::remove(gradient_path.c_str())==0 && std::remove(state_path.c_str())==0,
         "remove temporary proof images");
  std::sort(scores.begin(),scores.end());
  const double median=(scores[2]+scores[3])/2;
  std::ofstream report(out+"/pairs.json");
  report<<std::setprecision(12)<<"{\"median_ratio\":"<<median<<",\"wins\":"<<wins
    <<",\"loss_state_gradient_exact\":true,\"gradient_elements\":"<<model.net.params
    <<",\"workspace_bytes\":"<<model.net.pool.bytes
    <<",\"configured_retained_layers\":"<<model.retained.size()
    <<",\"performance_screen\":"<<(median>=1.10 && wins>=5?"true":"false")<<"}\n";
  report.close();
  ensure(bool(report),"write paired summary");
  std::cout<<read_all(out+"/pairs.json");
  return 0;
} catch(const std::exception& error) {
  std::cerr<<"Muse paired CUDA: "<<error.what()<<"\n";
  return 1;
}

int main(int argc,char** argv) {
  if(argc==4 && string(argv[3])=="--pair") return pair_feedforward(argv[1],argv[2]);
  return train_muse<CompactMuse,Packed>(argc,argv);
}
