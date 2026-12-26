# BF16 SwiGLU training primitive

The inputs are contiguous, disjoint gate, up and output-gradient buffers. Rows
are the number of assignments to evaluate, including repeated tokens after
top-k selection. Width is the hidden dimension of one expert. Both passes
operate on the flattened buffer. Two shapes with an equal element count have
the same launch geometry, regardless of the number of experts in a model.

For gate `g`, up `u` and incoming gradient `h`, each variant computes
`y = A(g) B(u)`, `dg = h A'(g) B(u)` and `du = h A(g) B'(u)`.

| Variant | A(g) | B(u) |
| --- | --- | --- |
| standard | SiLU(g) | u |
| clip | SiLU(min(g, 10)) | clamp(u, −10, 10) |
| softcap | 4 tanh(g / 4) sigmoid(g) | 25 tanh(u / 25) |

Clip gradients pass through at equality and vanish beyond the boundary.
Softcap keeps the raw gate inside the sigmoid and differentiates both
factors. The FP32 implementation uses symmetric exponentials for sigmoid
and tanh slopes to preserve gradients in the saturated regions. The FP64
oracle differentiates the corresponding sigmoid and tanh values directly.

Use `ferric::swiglu::forward(g, u, y, n, stream)` before the down projection.
Retain the inputs. After the projection backward pass produces `h`, call
`ferric::swiglu::backward(g, u, h, dg, du, n, stream)`. The two launches use
FP32 arithmetic and round only the final outputs to BF16. Each thread handles
four elements when pointers have eight-byte alignment and the element count
is divisible by four. Otherwise it handles one. The caller provides sizes
between zero and INT_MAX, orders streams and checks CUDA completion. Pass
the same template argument to both launches to override the default,
for example `forward<Variant::clip>` and `backward<Variant::clip>`.

## What fusion saves

The explicit baseline stores A(g) and its incoming adjoint in FP32.
The fused backward pass recomputes A(g) while evaluating its derivative.
Both paths evaluate sigmoid twice per element.

| Per-element operation | Split bytes | Fused bytes |
| --- | ---: | ---: |
| Forward | 6 + 8 | 6 |
| Backward | 14 + 8 | 10 |
| Total global loads and stores | 36 | 16 |
| Auxiliary storage allocated | 8 | 0 |
| Auxiliary storage retained for backward | 4 | 0 |

These counts describe logical memory requests. L2 cache reuse, instruction
scheduling and kernel launches can change the timing ratio relative to
36 / 16. Learned scales, projection GEMMs, routing and communication
require separate tests.

## Run

Use a CUDA toolkit with an architecture target for the selected device. Set
the architecture to sm_80 for A100, sm_90 for H100 or sm_100 for B200. The
benchmark runs on CUDA ordinal zero. Use CUDA_VISIBLE_DEVICES to select it.

```sh
nvcc --cudart=shared --cudadevrt=none -O3 -std=c++17 -arch="${ARCH:-sm_80}" bench.cu -o swiglu
./swiglu 3 257
./swiglu 8192 2048 40 7
./swiglu 1024 1536,2048,2816 20 4 clip
./swiglu 1024 2048 20 4 softcap
```

Arguments are rows, comma-separated widths, iterations per sample, sample
count and variant. The final three default to 40, 7 and standard.
Widths share device initialization. The odd case exercises scalar dispatch. Every run
checks both paths on all three outputs against an independent FP64 analytic
reference with absolute tolerance 2e-6 plus relative tolerance 0.004. The
input values are exactly representable in BF16. At flat index i use
`g = ((17i + 3) % 257 - 128) / 16`, `u = ((43i + 11) % 251 - 125) / 64`
and `h = ((29i + 7) % 241 - 120) / 64`. Scale g and u by 2 and 8 for clip
or 4 and 64 for softcap. At least 257 elements exercise both sides of
each clip boundary, including exact equality.

One JSON line per width reports the maximum absolute errors across both paths and
the CUDA event samples. Each sample is the mean time in microseconds per
forward and backward pair. Eight warmup pairs per variant precede timing.
The variants alternate order between samples. Speedup divides the median
split time by the median fused time. The reported logical GB/s uses the
fused 16 bytes per element. The same buffers are reused, so cache-resident
runs can exceed a device's advertised HBM bandwidth. Validation, allocation
and host transfers are outside the timed interval.
