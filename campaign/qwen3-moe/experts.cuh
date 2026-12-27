#pragma once

#include "ferric_router.hpp"

__global__ void pack_experts(const B* x, const int* permutation, B* packed,
                             int width, int topk) {
  int row=blockIdx.x;
  for(int col=threadIdx.x;col<width;col+=threads)
    packed[row*width+col]=x[(permutation[row]/topk)*width+col];
}

__global__ void combine_experts(const B* packed, const int* inverse, const float* mass,
                                B* out, int width, int topk) {
  int token=blockIdx.x;
  for(int col=threadIdx.x;col<width;col+=threads) {
    float value=0;
    for(int k=0;k<topk;++k) {
      int slot=token*topk+k;
      value+=mass[slot]*fp(packed[inverse[slot]*width+col]);
    }
    out[token*width+col]=bf(value);
  }
}

__global__ void expert_output_gradient(const B* dy, const int* order, const float* mass,
                                       B* dy_packed, int width, int topk) {
  int row=blockIdx.x, slot=order[row];
  for(int col=threadIdx.x;col<width;col+=threads)
    dy_packed[row*width+col]=bf(mass[slot]*fp(dy[(slot/topk)*width+col]));
}

__global__ void router_gradient(const B* dy, const B* expert_y, const float* mass,
                                const int* inverse, const int* selected,
                                B* result, int hidden, int experts, int topk) {
  int token=blockIdx.x;
  for(int e=threadIdx.x;e<experts;e+=threads) result[token*experts+e]=bf(0);
  __syncthreads();
  float derivatives[8],mean=0;
  for(int k=0;k<topk;++k) {
    int slot=token*topk+k;
    float dot=0;
    for(int col=threadIdx.x;col<hidden;col+=threads)
      dot+=fp(dy[token*hidden+col])*fp(expert_y[inverse[slot]*hidden+col]);
    derivatives[k]=reduce(dot);
    mean+=mass[slot]*derivatives[k];
  }
  if(threadIdx.x==0)
    for(int k=0;k<topk;++k) {
      int slot=token*topk+k;
      result[token*experts+selected[slot]]=bf(mass[slot]*(derivatives[k]-mean));
    }
}
