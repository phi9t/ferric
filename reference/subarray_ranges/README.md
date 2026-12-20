# Subarray ranges: controlled CPU code-generation experiment

This is a host-native microbenchmark of the shared-top monotone-stack algorithm
from the preceding subarray-ranges experiment. It measures a branch-heavy CPU
kernel relevant to irregular systems workloads, not GPU or end-to-end ML speed.

## Algorithm and contract

All three implementations maintain the sum of (max - min) over suffixes ending
at the current position, then accumulate it over the array. The last input is
the common top of both monotone stacks. On a rise, spill the old minimum top,
then update only the maximum groups; on a fall, do the reverse. Equal values
need neither a push nor a pop. Each element can be spilled once and popped once,
so the total work is O(n), with O(n) scratch.

The domain is 0 <= n <= 1000, arbitrary signed i32 values, and exact signed i64
arithmetic. For n=1000, the answer is bounded by
(2^32 - 1) * n * (n - 1) / 2, well within i64.

- `rust_safe`: ordinary safe slice indexing in the kernel.
- `rust_unsafe`: identical macro-expanded kernel except get_unchecked and
  get_unchecked_mut for the scratch stack slots.
- `cpp_unchecked`: equivalent C++ with unrestricted arithmetic in the same
  defined numerical domain and explicit non-aliasing pointer qualifiers.

Both Rust variants use the same unavoidable unsafe C-ABI adapter, which
constructs valid slices of length n from the common harness. The checked core
has no unsafe operations. Spill depth is at most the processed element count;
strict comparisons stop at INT32_MAX/INT32_MIN sentinels, so neither stack can
underflow. Every push stores the previous top before incrementing depth; every
pop reads a previously written slot. The private Rust core also asserts scratch
capacity, which is known at its inlined C-ABI call site.

All kernels receive the same preinitialized 8-byte Entry arrays, identical
inputs, and non-overlapping scratch buffers allocated outside the timed loop.
This deliberately excludes allocation, stack initialization, and FFI
construction overhead unrelated to the hot path (each call still includes
the same ABI boundary). There are no algorithm-specific input copies.

## Reproduce

Run directly in the reference directory. Native compiler selection is
intentional; this is not a hermetic Bazel timing target. The BUILD file exposes
the experiment as a reference artifact without introducing a second Rust crate.

```sh
# Linux: pin a permitted idle logical CPU; choose an installed C++ compiler.
CPU=20 CXX=g++ ELEMENTS_PER_SAMPLE=4000000 ./run.sh build
# macOS: current-thread user-interactive QoS, not hard CPU affinity.
CXX=clang++ ELEMENTS_PER_SAMPLE=4000000 ./run.sh build
# Correctness only after building
build/bench verify
# On a Linux PMU-enabled host, a single long measured workload:
perf stat -e cycles,instructions,branches,branch-misses,cache-misses \
  -- taskset -c 20 build/bench counter 0 1000 0 100000000
# variant 0/1/2; n; distribution 0..5; total elements (rounded down)
```

The script emits raw sample CSV, compiler-generated assembly for each kernel,
toolchain metadata and Linux perf receipts under the ignored build directory.
Unsupported events are explicitly unavailable, not zero. No privileges, system
configuration edits, or special device access are required by the script.

## Verification

Each variant passed 98,088 cases on both architectures: every array of length
0..7 over {INT32_MIN, -1, 0, 1, INT32_MAX}, plus 432 deterministic distribution
cases at sizes 1, 2, 7, 32, 127, 1000. The independent oracle computes the
quadratic sum. The Linux verification also passed with Rust debug assertions
and overflow checks enabled and C++ UBSan enabled (UBSan instruments C++ only).

## Measurement protocol

12 rounds per size/distribution/variant, all six execution orders equally
represented. 64 deterministic arrays per cell, identical seed and data in each
variant. Warm up each variant, then time approximately 4 million elements per
sample. Test n=32,128,1000 and six distributions. Results below are medians
and median absolute deviations (MAD), not confidence intervals. The
`summary.csv` contains all 108 aggregated cells from the longer repeat.

- x86-64: Intel Xeon Platinum 8481C (KVM guest), pinned logical CPU 20, Rust
  1.98.1 / LLVM 22.1.8, GCC 8.3.0.
- arm64: Apple M3 Pro, Rust 1.98.1 / LLVM 22.1.8, Apple Clang 21.0.0.
- -O3 and native CPU targets on both, no LTO across the C ABI, Rust panic=abort.
  Linux uses different compiler backends/versions, so this tests the actual
  toolchains, not a pure language effect. No claim about identical codegen.

## Results: n=1000 (ns/element, median ± MAD)

### x86-64

| Distribution | Safe Rust | Unchecked Rust | C++ |
|---|---:|---:|---:|
| random | 12.717 ± 0.075 | 12.682 ± 0.083 | 11.862 ± 0.118 |
| ascending | 2.139 ± 0.034 | 2.047 ± 0.042 | 2.345 ± 0.045 |
| descending | 2.331 ± 0.077 | 2.070 ± 0.065 | 2.274 ± 0.085 |
| duplicates | 10.968 ± 0.108 | 10.691 ± 0.134 | 10.527 ± 0.175 |
| alternating | 2.227 ± 0.056 | 2.040 ± 0.070 | 2.376 ± 0.069 |
| constant | 1.150 ± 0.046 | 1.225 ± 0.099 | 2.249 ± 0.041 |

Equal-weight geometric mean over all 18 workloads: safe/unchecked Rust
runtime ratio 1.013, safe Rust/C++ 1.007, unchecked Rust/C++ 0.995. Median
relative MAD across the 54 cells was 2.50%. These aggregates depend on the
chosen workload mix. The earlier 2-million-element run gave safe/unchecked/C++
random n=1000 results of 13.750/12.871/12.394 ns/element; the longer repeat
reduced the safe vs unchecked gap. Do not infer a universal speedup.

### Apple Silicon

| Distribution | Safe Rust | Unchecked Rust | C++ |
|---|---:|---:|---:|
| random | 31.297 ± 4.246 | 33.145 ± 3.455 | 32.517 ± 3.627 |
| ascending | 6.563 ± 0.277 | 6.957 ± 0.050 | 6.631 ± 0.231 |
| descending | 7.613 ± 0.180 | 7.972 ± 0.909 | 7.481 ± 0.047 |
| duplicates | 27.450 ± 2.942 | 32.151 ± 1.464 | 29.705 ± 3.806 |
| alternating | 6.794 ± 0.546 | 6.051 ± 0.656 | 6.053 ± 0.779 |
| constant | 6.010 ± 1.013 | 4.928 ± 0.631 | 5.370 ± 0.465 |

Median relative MAD across the 54 cells was 8.23%; some cells were substantially
noisier. Both passes used the same machine but active background workloads
and heterogeneous CPU scheduling were not controlled. In the first pass,
random n=1000 measured 33.514/25.697/23.685 ns/element; in the longer pass,
the ordering reversed. Apple timings are exploratory, not a ranking.

## Assembly analysis

| Architecture | Static instruction count | Conditional branches | Stack bounds-check sites |
|---|---:|---:|---:|
| x86-64 safe Rust | 170 | 13 | 4 |
| x86-64 unchecked Rust | 129 | 9 | 0 |
| x86-64 C++ | 119 | 9 | 0 |
| ARM64 safe Rust | 129 | 13 | 4 |
| ARM64 unchecked Rust | 99 | 9 | 0 |
| ARM64 C++ | 95 | 8 | 0 |

Counts are assembly mnemonics within the compiler-emitted function, excluding
labels, directives and padding; not retired instruction counts. Linux ELF
symbol sizes: safe Rust 658 bytes, unchecked Rust 484 bytes, C++ 427 bytes.
Safe Rust retains push *and* pop bounds checks on both stacks. An x86 pop
contains the extra compare and unsigned conditional jump:

```asm
leaq -1(%r10), %r8
cmpq 8(%rsp), %r8
jae  .LBB0_25       # cold Rust bounds panic
```

Unchecked Rust eliminates the compare/jump. On ARM64 the analogous extra
instructions are `cmp x8, x1` and `b.hs LBB0_25`. Both ARM64 unchecked
kernels use paired stack stores/loads (stp/ldp) and fused integer
multiply-add (madd). All three use scalar loops; the irregular pop chain has
a data-dependent loop-carried dependency. x86 Rust safe also reserves 72
bytes of stack frame and uses more register spills; AArch64 safe saves
64 bytes of register state versus 32 for unchecked/C++.

## Counters and limitations

Linux `perf stat` returned `<not supported>` for core cycles, retired
instructions, branches, branch misses and cache misses in all nine long trials.
The KVM guest has no CPU PMU exposed. Software task-clock and migration counts
were available; all nine CPU migrations and context-switch counts were zero
in both passes. The x86 harness uses RDTSCP + LFENCE to collect invariant
reference-clock ticks, approximately 2.7 GHz here, **not actual core cycles**.
On n=1000 random, the longer timing run measured 34.34/34.24/32.03 reference
ticks per element for safe Rust, unchecked Rust and C++ respectively.

The Mac lacks an available Xcode Instruments counter interface; powermetrics
requires elevated privileges. No PMU results are fabricated. To compare
IPC, branch-miss rate and cache misses, run the same harness on an authorized
PMU-enabled native Linux host. The emitted perf receipts distinguish errors
and missing counters. A native counter-enabled repeat, ideally with matched
LLVM-family compiler versions, remains outstanding.
