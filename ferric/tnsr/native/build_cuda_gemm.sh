#!/bin/sh
set -eu
: "${CUDA_HOME:?Set CUDA_HOME to a CUDA toolkit with cuBLAS}"
out="${1:-libferric_cuda_gemm.so}"
cc -O3 -fPIC -shared "$(dirname "$0")/cuda_gemm.c" -I"$CUDA_HOME/include" \
    -L"$CUDA_HOME/lib64" -lcublas -lcudart -o "$out"
