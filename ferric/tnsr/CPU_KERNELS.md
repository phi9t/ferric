# CPU tensor and evaluation kernels

The kernels live in the modules which consume them, not in a separate
reference implementation tree:

- `ops/indexing.rs`: embedding forward/backward use a contiguous row copy and
  deterministic scatter-add. Parallel scatter balances destination row ranges
  by token frequency; each row has one writer and retains input addition order.
- `ops/scan.rs`: checked exclusive offsets for packed token sequences.
  `bpe::Tokenizer::encode_batch_packed` encodes documents independently and
  packs their tokens in input order. Small batches use a serial offset scan.
- `ops/segmented.rs`: ragged f32 score aggregation into f64 sum and count,
  with optional nonzero byte mask. The CLI's corpus NLL and expected-reward
  evaluation use bounded batches of 64 sequences; per-example and outer
  summation orders are preserved.
- `ops/selection.rs`: deterministic partial selection + sort of retained
  candidates, used by DeepSeek sparse candidate selection, attention index
  selection and MoE routing. Dense top-k rows share the same primitive.
  Sampling behavior is unchanged; no top-k policy is imposed on generation.

Parallel work uses scoped threads and disjoint mutable slices. Default embedding
parallelism is bounded to 8 workers and limited by work size; explicit kernel
interfaces support larger worker counts. This is not a persistent thread pool
or a NUMA-aware allocator. No unsafe indexing or relaxed floating-point
reassociation is required.

## Native experiment, 2026-12-19 (Pacific time)

Intel Xeon Platinum 8480+, two sockets, 56 physical cores per socket,
SMT enabled. Rust 1.98.1 / LLVM 22.1.8; release build
`-C target-cpu=sapphirerapids`. One physical core per worker in the affinity
mask, no SMT siblings used. Local: cores on node 0, memory bound to node 0.
Remote: 8 node-0 cores, memory bound to node 1. Split: 8 cores on each node,
memory interleaved across both. Linux `numactl --show` confirmed the requested
remote and interleaved policies. Threads were allowed to migrate within their
assigned masks, not individually pinned. Shared host; no claim of exclusive
machine isolation or fixed frequency.

Workload: official Qwen3-0.6B Hugging Face checkpoint and public GSM8K test
JSONL. The existing Ferric tokenizer encoded **1,319 examples / 263,442
tokens**, verified against single-text encoding. Ferric itself ran four
pretrained-model forwards, first 8 next-token transitions per example,
producing 32 real full-vocabulary logit rows and 32 selected log-probabilities.
The replay scales by repeating captured values and actual corpus lengths/IDs
rather than generating random data. Scatter source is the exact gradient of
the embedding-only objective 1/2 * ||embedding(ids)||^2; it is not a full
transformer gradient. This is a microkernel replay, not end-to-end model speed,
and the masked segmented API is tested separately from the unmasked replay.

Input SHA-256:
- GSM8K test: `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`
- Qwen3 model.safetensors: `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`
- Qwen3 config.json: `660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd`
- Qwen3 vocab.json: `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910`
- Qwen3 merges.txt: `8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5`

Every replay invocation independently compares the complete output with an
oracle before timing, including a stable full sort for top-k. Times are
median milliseconds of five calls, including allocation and thread creation,
excluding destruction of the returned vector. Linux perf user-only counters
were enabled after setup/oracle/warmup, and disabled after the five calls;
the measured counter region includes output destruction and timing overhead.

| Kernel (input) | 1 local | 2 local | 4 local | 8 local | 16 local | 8 remote | 16 split |
|---|---:|---:|---:|---:|---:|---:|---:|
| scan (2,097,152 lengths) | 1.943 | 1.993 | 1.817 | 2.309 | 3.149 | 2.486 | 3.295 |
| segment (13,087,684 scores) | 7.514 | 3.825 | 2.038 | 1.254 | 1.016 | 1.483 | 1.617 |
| gather (65,536 x 1024) | 99.391 | 51.698 | 27.720 | 15.474 | 13.796 | 17.647 | 29.423 |
| scatter (65,536 x 1024, V=151936) | 34.585 | 28.433 | 21.024 | 16.720 | 12.988 | 17.957 | 16.529 |
| top-k (128 x 151936, k=32) | 59.867 | 30.116 | 15.254 | 7.947 | 4.331 | 8.104 | 8.978–19.711 |

One-core full-sort top-k index baseline: 845.148 ms. The partial-selection
kernel is 14.1x faster on one core (and 195x versus the one-core sort with 16
local cores). This is an algorithm/layout comparison in Rust, not an
independent Rust-vs-C++ result. The two-socket top-k result varied substantially
when repeated, so cross-socket numbers are not a stable scaling guarantee.

### PMU-guided decisions

- Scan: old local-prefix/fix-up algorithm took 2.361 ms at 4 workers and
  4.125 ms at 16. Compute block totals and write final offsets directly instead:
  1.817 and 3.149 ms, respectively. No meaningful large-core gain relative to
  serial, so keep small-batch packing serial. Original 1-to-16 worker IPC
  decreased from 2.62 to 0.75, consistent with extra memory traffic/overhead.
- Segments: 7.4x at 16 workers; aggregate user cycles remain near 114M
  over five calls. Independent per-row FP64 accumulation retains exact order.
- Gather: 7.2x at 16 workers. PMU IPC around 0.54 and flat aggregate cycles
  suggest memory movement dominates; eight local cores are already close
  to the 16-core result. Remote placement is slower.
- Scatter: equal-width vocabulary ownership took 33.513 ms at 8 and
  31.533 ms at 16. Frequency-balanced contiguous ownership reduced that to
  16.720 and 12.988 ms (2.0x/2.4x). A stable CSR grouped-by-row alternative
  took 15.585 and 13.256 ms, not a consistent improvement, so retain the
  simpler balanced buckets. User IPC remained around 0.43–0.45, with about
  19.6M cache misses across five 16-worker calls: more locality work remains.
- Top-k: full sort -> partial select with identical ranking decreased user
  instructions (48.56B -> 4.66B over five one-core calls) and branch misses
  (89.75M -> 0.104M). This is fundamentally less work, not merely faster code
  generation. Dense row parallelism then provides 13.8x intra-socket scaling.

## Reproduce

From repository root, using the official public model files and dataset locally
available (verify hashes above):

```sh
RUSTFLAGS="-C target-cpu=sapphirerapids" cargo build --release -p tnsr --bin cpu_kernel_bench
bin=target/release/cpu_kernel_bench
"$bin" prepare /path/to/Qwen3-0.6B /path/to/test.jsonl /path/to/replay
numactl --physcpubind=0-7 --membind=0 "$bin" run /path/to/replay gather 8 5
```

Kernel arguments: scan, segment, gather, scatter, topk, topk_sort.
For PMU measurement use two private FIFOs; event gating is optional:

```sh
ctl=/path/to/private/ctl
ack=/path/to/private/ack
mkfifo "$ctl" "$ack"
FERRIC_PERF_CTL="$ctl" FERRIC_PERF_ACK="$ack" \
  perf stat --delay=-1 --control="fifo:$ctl,$ack" \
    -e cycles:u,instructions:u,branches:u,branch-misses:u,cache-misses:u \
    -- numactl --physcpubind=0-7 --membind=0 "$bin" run /path/to/replay gather 8 5
rm "$ctl" "$ack"
```

Adjust CPU masks to the host topology and available cores. Large gather/scatter
replay requires a few GiB of memory. Keep raw corpus, checkpoints and replay
out of git. Use `cargo test -p tnsr` for the regular correctness suite.

Qualification: 57 successful configurations, each with five timed calls,
285 hardware-event reads all at least 99.99% scheduled. The final Cargo CPU
suite passed 382 tests. Native tiny-Qwen3 CLI pretrain (5 steps): NLL
3.0371903 -> 1.2563427; held-out RLOO evaluation (10 steps): expected reward
0.2223422 -> 0.8395227, zero max replay log-probability error. Generation
returned the expected repeated target. These are correctness smoke tests,
not a pretrained-model quality claim. Bazel manifests were updated, but
Bazel was not installed on the verification controller.

## Loss, ranking and corpus evaluation

The CPU loss implementation normalizes independent vocabulary rows in scoped
workers. Training retains probabilities for backward. Selected-token scoring
emits one f64 value per row before the existing f32 conversion. The ragged
softmax API returns probabilities and f64 log partitions. Empty and fully
masked segments return zero mass and negative infinity. Wider sparse attention
uses the same in-place segment normalization, with f64 intermediates. This can
change rounding relative to the earlier f32 path. The one-candidate sigmoid
path is unchanged.

Radix selection uses most-significant-byte histograms to narrow the cutoff
and orders the surviving items by descending total float order and increasing
index. Qwen3 inference uses it for the diagnostic top-five logits. This preserves
greedy decoding. Embedding scatter uses stable bucket partition with optional
discarded assignments and frequency-balanced destination ownership.

Run a checkpoint or local HF directory against whitespace-separated token IDs,
one sequence per line. Each row contributes all next-token targets.

```sh
target/release/ferric eval --model "$MODEL" --data "$ROWS" --window 128 --device cpu
python3 ferric/tnsr/tools/numa_eval.py --ferric target/release/ferric \
  --model "$MODEL" --data "$ROWS" --window 128 --nodes 0 1
```

The evaluator reads 64 lines at a time. It reports a parallel target-ID
histogram on large batches, Welford mean and sum of squared deviations (m2),
and the mean of trailing maximum token NLLs. A monotonic deque resets per
sequence and includes short prefixes. The Linux NUMA launcher assigns complete
rows by estimated quadratic attention work and binds a CPU process with its
own model copy to each requested node. Budget one model per active node and
temporary disk space for one copy of the token corpus. The merge accounts for
between-shard variance. This scheduler applies to independent evaluation rows.

### Native measurements

Same host and replay as above. Five-call medians in milliseconds. Each
implementation was checked against an oracle. Additional replay names are
loss, softmax, histogram, radix, rolling, moments and compact. Loss times
measure selected-token log probability scoring, excluding backward. The
softmax replay uses equal-length vocabulary segments, with ragged shapes
covered by tests.

| Work | One core | Eight local cores |
|---|---:|---:|
| Selected log probability, 64 × 151936 | 72.20 | 9.19 |
| Softmax and log partitions, 64 × 151936 | 185.77 | 23.92 |
| Hash counts, 2,097,152 token IDs | 27.21 | 6.36 |
| Radix top-32, 128 × 151936 | 46.28 | 6.30 |
| Partial selection top-32, same sweep | 60.12 | 7.97 |

At eight workers, radix retired 3.47 billion instructions versus 4.66 billion
for partial selection over five calls. Single-core trailing maximum and
streaming moments took 4.71 and 6.98 ms respectively for 1,048,576 replayed
scores. Stable partition took 0.77 ms on 263,442 IDs with a synthetic
eight-bucket key and a dropped ID. The rolling, moments and compact cases are
serial. The top-k workload repeats 32 real logit rows. These timings describe
individual operators.

The one-process and two-node evaluator agreed on token counts and on mean NLL
to within 1e-11 on 800 tiny model rows (2,600 targets) and four Qwen3-0.6B
GSM8K prefixes (32 targets, NLL 6.60433063). These small runs qualify the
merge, without establishing end-to-end scaling or task accuracy.

### Matched compiler cross-check

A separate native C++17 harness used Clang 22.1.8, -O3, Sapphire Rapids,
FP contraction disabled and one set of std::threads per parallel phase.
Rust used LLVM 22.1.8. Full outputs matched on this replay, including a
maximum absolute difference of zero for selected log probabilities.
The C++ harness used calloc for dense gather/scatter outputs, after eager
vector initialization measured 119.0/267.9 ms at eight workers. Timings
include allocation. Differences reflect implementation and library choices,
especially Rust partial selection versus C++ std::nth_element on finite logits.
The experimental C++ harness stays on the benchmark host.

| Eight local workers, ms | Rust | C++ |
|---|---:|---:|
| Scan | 2.35 | 2.37 |
| Segmented sum and count | 1.21 | 1.17 |
| Gather | 15.99 | 15.82 |
| Scatter-add | 16.11 | 15.94 |
| Partial selection | 7.91 | 19.42 |
| Selected log probability | 9.19 | 10.82 |
