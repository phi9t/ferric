# CPU data kernels for tensor processing and ML evaluation

Research reference kernels for operations that scale with the number of
tokens/records, rather than arbitrary competitive-programming exercises. They
use the same matched LLVM 22.1.8 toolchains and in-process hardware PMU group
as the subarray range experiment (see ../subarray_ranges/PMU.md).

## Semantics

**Stable compaction**: given a contiguous u32 token/row-ID tensor and u8 mask
(nonzero means retain), write selected values in original order to a
preallocated output of capacity n and return the actual output length. Useful
for attention/token packing, filtering rollout records, validity masks,
dataset ETL, and evaluation candidate filtering. It is not a general
arbitrary-width row copier.

Variants: safe branchy Rust, safe branchless Rust (one store per input then
increment output cursor by the mask predicate), C++ branchy, and matched
Rust/C++ AVX-512 implementations. Vector mask extraction plus
vpcompressd-compressstore and popcnt pack 16 u32 lanes per loop. SIMD uses
localized unsafe intrinsics in Rust, runtime feature dispatch, and a scalar
tail/fallback. The caller's C ABI promises valid nonoverlapping input/output.

**Masked ragged segmented reduction**: given i32 score tensor, u8 mask and
monotonic u32 segment offsets (allow equal adjacent offsets), return per-segment
(sum_i64, count_u64). This is a precise integer proxy for per-example metric,
loss and token-count aggregation, not a floating-point cross-entropy
implementation. The explicit SIMD version masks tail loads, widens i32 to i64
*before* vector accumulation, and counts retained lanes. No reads beyond
segment boundaries, including empty segments and zero-element input.

## Verification / reproduction

45 deterministic tail/density cases per operation, all five compact and six
reduce implementations checked, empty segments and signed extremes checked,
and every full-size benchmark input separately verified against an independent
scalar result. All tests passed on native Sapphire Rapids with AVX-512 enabled.

```sh
CPU=<idle-logical-cpu> RUSTC=/path/to/rustc CXX=/path/to/clangxx \
  ROUNDS=5 ./run.sh build
```

The `pmu.h` group counts only the measured loop, excludes kernel/hypervisor
events and records actual enabled/running time; all final 495 samples had
100% PMU running time and stayed on one pinned CPU. Median relative MAD
across 99 cells: 0.180%. Each sample processes at least ~16M elements through
repeated calls, with warmed, preallocated buffers. Timing includes the
ordinary call, output semantics and sink; excludes generation and verification.

Toolchain: rustc 1.98.1 (48a229cea, LLVM 22.1.8) and conda-forge Clang 22.1.8
(66fb15be8ee4a98395b9e8ea37dbe37fb6109601), native x86-64 optimized -O3,
system C++ headers/linker. `clang-packages.tsv` pins the packages and hashes
actually used. A clang-22 executable from this environment was invoked with
`--driver-mode=g++ --target=x86_64-unknown-linux-gnu --gcc-toolchain=/usr
--sysroot=/`. The environment's lib directory was available to the compiler
at runtime. No privileged installs or system configuration changes. Rust's
LLVM build may carry patches; versions match, not necessarily every pass.

## Stable compaction

n=16,777,216; runtime ns/input token:

| Keep rate | Rust branchy | Rust branchless | Rust AVX-512 | C++ branchy | C++ AVX-512 | Rust SIMD vs scalar |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 1.8273 | 0.6064 | 0.2159 | 1.4618 | 0.2164 | 8.46x |
| 50% | 4.6844 | 0.6335 | 0.3443 | 4.5554 | 0.3442 | 13.60x |
| 90% | 1.7014 | 0.6867 | 0.5675 | 1.3161 | 0.5627 | 3.00x |

50% mask; compare three working-set sizes:

| Input elements | Rust scalar ns/elt | Rust SIMD ns/elt | C++ SIMD ns/elt | Rust speedup |
|---:|---:|---:|---:|---:|
| 65537 | 4.4468 | 0.1053 | 0.1052 | 42.25x |
| 4194304 | 4.6731 | 0.2690 | 0.2692 | 17.37x |
| 16777216 | 4.6844 | 0.3443 | 0.3442 | 13.60x |

For 16.8M inputs at 50% keep rate, Rust scalar retires 8.00 instructions
and ~0.500 branch misses per input; branchless scalar retires 10.00
instructions but almost no branch misses; explicit AVX-512 retires 0.813
instructions/input and near-zero branch misses. This is strong evidence
that removal of unpredictable mask branches and SIMD compaction improve the
kernel, not an inherent language effect. The AVX-512 Rust and C++ code is
near-identical in performance. At 16.8M the ~0.344 ns/input cost is 2.9B
input elements/s; the logical bytes (4 input + 1 mask + 2 expected retained
output bytes) imply ~20 GB/s useful byte rate, **not** measured DRAM bandwidth.
The speedup decreases with working-set size and keep rate as memory traffic
matters more.

## Ragged masked segmented reduction

4,194,304 score elements, 50% keep rate, uniformly jittered lengths from
1..2*nominal (average approximately nominal), ns/input token:

| Nominal segment | Rust scalar | C++ scalar | Rust AVX-512 | C++ AVX-512 | Rust speedup |
|---:|---:|---:|---:|---:|---:|
| 16 | 1.2871 | 1.5792 | 0.4906 | 0.4804 | 2.62x |
| 128 | 0.3121 | 0.3632 | 0.2152 | 0.2167 | 1.45x |
| 1024 | 0.1986 | 0.2136 | 0.1701 | 0.1696 | 1.17x |

The nominal-16 masked-tail Rust variant reduces branch misses/input from
0.1162 to 0.0301 and retired instructions/input from 6.50 to 3.52, with
2.62x speedup. For longer segments both compilers already auto-vectorize
the safe scalar formulations, leaving a smaller advantage for explicit
intrinsics. Both SIMD languages agree closely.

## Research direction

Priority should move toward reusable operators with real downstream use and
large working sets, not a language leaderboard:

1. Prefix scans and parallel stream compaction (ragged tensor/token packing,
   work partitioning, filtering). Measure output density/size and NUMA scaling.
2. Nested/segmented reductions (loss, accuracy, token-level metrics,
   Welford/moments, normalization, segment softmax). Include numerical error
   against FP64 and high-precision references, plus empty segments.
3. Gather/scatter, index selection, sorted grouping/aggregation and histograms
   (MoE routing/token dispatch, embedding lookups, data transformations).
   Sweep skew, locality, collision rates and output cardinality.
4. Top-k and threshold selection, exact stable ties; batched ranking for
   retrieval/eval, beam selection, negative mining.
5. Fused record transforms and parser/filter/dedup pipelines on actual
   evaluation artifacts, with end-to-end bytes/s, latency and exact validation.

Next validate scaling on multiple cores and NUMA nodes, and extend to GPU
scan/compaction and segmented reductions with actual device measurements.
These results are single-core CPU microbenchmarks, synthetic deterministic
inputs, integer metrics (no claim about training/eval end-to-end speed).

## Evidence

`summary.csv` includes all 99 aggregated final cells, median and MAD, PMU
counts per element, and PMU running fraction. The source experiments emit
raw CSV, compiler assembly and toolchain metadata. SHA256 receipts for the
two final runs (raw evidence, not embedded in this public-reference tree):
```
8b1a4aa147221800c99cccbe0a426f6d4c89626044bbf034d448d8744ccb112d  unified-results/pmu.csv
b3d11d557f1ad3b9ace36b7517c758a3a0c23a41887f17f4401e7eb8ff53e284  unified-results/rust.s
65ed839dbee410d402cf6e8e4fd88c33f9f837b1248a1ca8ff2e3bc9be26b99f  unified-results/cpp.s
6c5b783a6f8b27f39868f1a7019889e59ab55cda331cc73d873a5ed5586dad02  unified-results/toolchain.txt
705cacf8fbe64aebe4014b38c7f67f29136c283cc69fa1ac6fd08cc8c22e1a96  data-simd-final/pmu.csv
b844f47f1c74f75b5da185b925974b2e91bf73cd51d61e85fbea23b33f110e85  data-simd-final/rust.s
971d7ef1013246727a07450f60097a2483e11eb0c084cbb5700c46ba6c816a32  data-simd-final/cpp.s
6c5b783a6f8b27f39868f1a7019889e59ab55cda331cc73d873a5ed5586dad02  data-simd-final/toolchain.txt
```
