# Bare-metal PMU: matched LLVM and candidate schedules

This extends the historical three-variant benchmark in README.md. The original
timings (summary.csv) correspond to the preceding revision and different hosts;
do not mix them with these measurements. The new scratch entries are aligned to
8 bytes (still 8-byte size) so the packed variant may legally view them as u64.

## Domain and verification

The range sum is exact for arbitrary i32 values and n <= 65536. The maximum
answer is (2^32-1) * n * (n-1)/2 <= INT64_MAX on this domain. The new PMU harness
uses the prior shared-top algorithm, safe Rust and unchecked Rust, matched Clang
C++, a safe packed-entry variant, independent extrema passes, and direction-
unified control flow. It compares all six to 97,777 oracle cases per kernel:
all length 0..7 arrays from extreme values, randomized distributions at larger
sizes, and an extreme alternating n=65536 case. An independent contribution
algorithm uses i128 for large-reference arithmetic and is cross-checked with
the quadratic oracle at small sizes. Rust debug assertions and integer-overflow
checks plus C++ UBSan also passed the range correctness suite.

## Measurement

- Native dual-socket Xeon Platinum 8480+ (Sapphire Rapids); one logical CPU
  pinned; no GPU claims, system settings changed, or privileged operations.
- Rust 1.98.1 / LLVM 22.1.8 and Clang 22.1.8 (conda-forge LLVM 22.1.8).
  Exact upstream version match, not identical frontend/LLVM patch sets.
- -O3, native CPU features, separate C ABI translation units; preallocated
  exclusive scratch, setup and warmup outside the counted region.
- Six distributions and n=1000,4096,65536. 64 deterministic arrays per cell,
  approximately 4 million elements per sample, six rotated execution orders.
- Grouped perf_event_open counts: cycles, instructions, branches, branch
  misses, generic cache misses, L1D load misses. No process startup counted.
  All 648 final samples ran at 100% of enabled PMU time on the selected CPU;
  median relative MAD across 108 cells was 0.107%.
- Generic cache events are PMU-defined; they are not DRAM bandwidth counters.
  No claims about exact cache-level bandwidth or energy.

```sh
CPU=<idle-logical-cpu> RUSTC=/path/to/rustc CXX=/path/to/clangxx \
  ELEMENTS=4000000 ROUNDS=6 ./run_pmu.sh build/pmu-run
```

Compare versions and verify `build/pmu-run/toolchain.txt`. The harness is
intentionally a host-native reference, not a hermetic Bazel timing target.
The new CPU data kernel experiment includes its matched compiler package lock.

## Results

n=65,536; distribution labeled "duplicates" uses an 8-value
alphabet, not a fixed duplicate percentage. Medians in ns/element:

| Distribution | Safe Rust | Unchecked Rust | C++ | Packed safe Rust | Two passes | Unified |
|---|---:|---:|---:|---:|---:|---:|
| random | 13.123 | 12.447 | 13.157 | 12.849 | 15.827 | 15.573 |
| ascending | 2.053 | 1.799 | 2.545 | 1.745 | 2.628 | 3.537 |
| descending | 2.252 | 1.975 | 2.627 | 1.998 | 2.576 | 3.931 |
| duplicates | 11.701 | 10.821 | 11.667 | 11.219 | 14.790 | 12.736 |
| alternating | 2.109 | 1.853 | 2.538 | 1.851 | 2.589 | 3.782 |
| constant | 0.876 | 0.877 | 2.575 | 0.685 | 1.811 | 0.731 |

n=65,536 random, measured counters per input element:

| Variant | ns | Cycles | Instructions | Branches | Branch misses |
|---|---:|---:|---:|---:|---:|
| rust_safe | 13.123 | 39.214 | 58.994 | 7.999 | 1.207 |
| rust_unsafe | 12.447 | 37.197 | 50.745 | 5.250 | 1.190 |
| cpp_unchecked | 13.157 | 39.324 | 46.745 | 5.250 | 1.235 |
| rust_packed | 12.849 | 38.402 | 56.243 | 7.499 | 1.199 |
| rust_twopass | 15.827 | 47.306 | 68.995 | 9.999 | 1.548 |
| rust_unified | 15.573 | 46.536 | 90.493 | 9.999 | 1.218 |

The packed safe kernel has a 1.121x equal-weight geometric-mean speedup over
the original safe kernel across all 18 cells (not a universal workload mix).
Unchecked Rust is 1.086x. Packing is only ~1.02x faster on the largest random
input; most benefit is on more regular distributions. Two passes and unified
direction dispatch perform worse overall. The unified path still retires
90.5 instructions per random element versus 59.0 in the baseline, and its
branch misses are not reduced. Rejected candidates are retained as research
evidence, not production recommendations.

This range kernel is branch/control-limited on random arrays, not dominated
by LLC misses. Register pressure and branch scheduling matter more than
removing safety checks indiscriminately. Production recommendation: safe
packed scratch for mixed inputs, profile before using unchecked indexing.
The more important tensor/analysis algorithms are in
../cpu_data_kernels (stable compaction and ragged masked segmented reductions).

All aggregate cells are in pmu-summary.csv (medians of the per-sample ratios).
Raw CSV and assembly are emitted in the ignored build directory and retained
as benchmark evidence; digests in the common CPU data kernel report identify
the exact result bytes. No privileged PMU access was used.
