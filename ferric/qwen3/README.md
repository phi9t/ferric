# Qwen3 CUDA qualification

Use this independent cuBLAS implementation to cross-check the dense training loop. It runs separately from the Rust trainer. The decoder uses explicit forward and backward kernels and FP32 arithmetic for BF16 SGD. See format.txt for data and weight order.

```sh
nvcc --cudart=shared --cudadevrt=none -std=c++17 -O3 -arch=compute_80 -code=compute_80 ferric/qwen3/train.cu -lcublas -o train
mkdir output
./train DATA output
```

Use the matching Qwen3 data directory from the trainer comparison. Every update emits synchronized step timing, layer events and a gradient norm. Check run.json only after process success. The binary reloads the complete checkpoint, checks every bit and reevaluates the first batch. Warm throughput excludes compilation and I/O. Checkpoint throughput includes the final local save. Small changes, particularly on normalization scales, can vanish on BF16 conversion. Treat this as a numerical experiment until gradient parity is established.
