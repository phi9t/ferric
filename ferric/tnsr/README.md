# tnsr

`ferric/tnsr` is the monorepo's Bazel-first Rust tensor and
transformer teaching module. It focuses on readable reverse-mode autograd,
activation checkpointing, transformer block mechanics, debug traces, symbolic
scaling reports, and small Qwen3 experiments.

The default build is CPU-only and f32; selected forward kernels can use the
monorepo CUDA path through `//ferric/cuda_kernels` when built with
Bazel `--config=cuda`.

## Build and Test

Start with Bazel. The version is pinned by `.bazelversion` (honored by
`bazelisk`/the launcher), so plain `bazel` avoids host version drift:

```sh
bazel build //ferric/tnsr:tnsr
bazel test //ferric/tnsr:lib_tests
bazel build //ferric/tnsr:tnsr_doc
```

Run the current module behavior suite with:

```sh
bazel test \
  //ferric/tnsr:tnsr_tests \
  //ferric/tnsr:debug_trace_tests \
  //ferric/tnsr:inference_tests \
  //ferric/tnsr:mesh_sim_tests \
  //ferric/tnsr:scaling_tests \
  //ferric/tnsr:scaling_memory_tests \
  //ferric/tnsr:distributed_tests \
  //ferric/tnsr:qwen3_tests \
  //ferric/tnsr:context_parallel_gqa_tests \
  //ferric/tnsr:gqa_verifier_tests \
  //ferric/tnsr:typed_tensor_tests \
  //ferric/tnsr:typed_tensor_compile_tests \
  //ferric/tnsr:playground_cli_tests \
  //ferric/tnsr:lib_tests
```

CUDA forward agreement is separate, opt-in, and requires a CUDA GPU:

```sh
bazel test --config=cuda //ferric/tnsr:cuda_forward_tests
```

Cargo metadata exists for Rust editor tooling and local supplementary checks,
but Bazel is the supported build and verification path.

## Playground

Use `tnsr_demo` when you want a single maintained example that exercises the
current interfaces:

```sh
bazel run //ferric/tnsr:tnsr_demo -- --help
bazel run //ferric/tnsr:tnsr_demo -- \
  --dot /tmp/tnsr/block.dot \
  --trace-json /tmp/tnsr/trace.json
```

The demo runs:

- uncheckpointed tiny transformer forward/backward
- whole-block checkpointing
- selective transformer checkpointing
- DOT graph output
- stable `tnsr.debug_trace` JSON output
- scaling, memory, and distributed parallelism reports

Generated artifacts belong in caller-selected temporary paths such as `/tmp`.
Do not check generated DOT or JSON output into the repo.

## Training Path

Forward ops live under `tnsr::ops`. Each op computes a `TensorValue` first. If
gradient mode is enabled and any input requires gradients, the op creates an
`OpCall` for the output tensor.

`Engine::new()` creates an inert backward/observation owner. Autograd graph
construction does not depend on a debug recorder. Wrap only the forward
execution you want to observe with `Engine::with_recording`:

```rust
use tnsr::autograd::Engine;
use tnsr::ops::{basic, linear};
use tnsr::tensor::{Shape, Tensor, TensorValue};
use tracing::info;

let mut engine = Engine::new();
let x = Tensor::from_value(
    TensorValue::from_vec(Shape(vec![1, 2]), vec![1.0, 2.0]),
    true,
);
let w = Tensor::from_value(
    TensorValue::from_vec(Shape(vec![2, 1]), vec![0.5, -1.5]),
    true,
);
let loss = engine.with_recording(|| {
    let y = linear::linear(&x, &w, "proj");
    basic::sum(&y, "loss")
});
engine.backward(&loss);
info!(trace = %engine.debug.trace_json_pretty(), "completed recorded backward");
```

Recording scopes are nestable and unwind-safe. `backward` installs the
invoking engine's recorder for the reverse pass, including saved-tensor unpack
and checkpoint recomputation. If only gradients are needed, omit
`with_recording`; the producer graph and backward values remain valid.

Backward numerical values are saved through `SavedTensor`:

- `Materialized` stores activation values for backward.
- `Borrowed` keeps parameter references without copying values.
- `Recompute` records checkpoint handles and replays the forward closure on
  first unpack.

## Graph Observation and Debug Trace JSON

Use `GraphObservation::from_outputs(&[&loss])` to verify differentiable graph
structure without inspecting tensor storage or process-global IDs. It visits
caller-ordered roots with declared-input-order DFS and exposes normalized
operation kinds/names, ordered edges, shapes, and roots. Each operation edge is
one `GraphTensor` containing its normalized identity and captured shape.
Producer lookup distinguishes observed leaves, produced tensors, and foreign
tensors; `operation` resolves the returned observation-local index safely.

`DebugRecorder::graph_observation()` uses the same record types for an
explicitly recorded prefix, but preserves recorder insertion order and infers
terminal recorded outputs as roots. The two observations need not compare
equal when independent sibling operations executed in a different order.

`DebugRecorder::trace_json()` exports a stable Rust-owned schema:

- `schema`: currently `tnsr.debug_trace`
- `schema_version`: currently `1`
- `events`: stable event records grouped by trace category
- `forward_ops`: normalized forward op records with shapes and edges
- `saved_sites`: save/unpack records
- `checkpoints`: checkpoint enter/exit/recompute records
- `backward_ops`: reverse-mode operation applications
- `grad_accumulations`: gradient accumulation and leaf-write events

The schema is tested by `//ferric/tnsr:debug_trace_tests`.

## Inference Primitives

Model-agnostic decode helpers live in `tnsr::inference`:

- `RopeConfig` and `apply_rope` rotate raw `[B,T,D]` query/key values by
  absolute token position.
- `KvCache` stores per-sequence key/value prefixes as `[T,D]` buffers.
- `DecodeRequest`, `AttentionStep`, `BatchStats`, and `ContinuousBatcher`
  provide deterministic FIFO batching for prefill/decode work.

These helpers are not a serving stack. Tokenization, sampling policy, network
serving, and optimized multi-head kernels remain outside this module surface.
Qwen3's differentiable paths use `ops::rope`, ordinary `ops::gqa`, and the
separate `ops::context_parallel_gqa` derivation.

## Scaling and Distributed Reports

`tnsr::scaling` turns the reference block into executable estimates:

- `model_stats`: parameter counts for the current `TransformerConfig`
- `op_cost`: FLOPs and activation-byte formulas by op family
- `report`: aggregate transformer scaling report and formatter
- `memory`: training memory, activation checkpointing, KV cache, and ZeRO stage
  estimates
- `roofline`: compute-vs-memory bounds for a named hardware profile
- `sharding`: local algebra for sharded matmul cases
- `distributed`: symbolic DDP/FSDP/TP/PP reports plus single-process
  collective simulations

Distributed reports are estimates and simulations, not runtime distributed
execution. They are verified through `//ferric/tnsr:distributed_tests`.

`SCALING_BOOK_MAP.md` has the longer formula map.

## Qwen3

Qwen3 support is a monorepo extension beyond the small teaching block:

- `//ferric/tnsr:qwen3_demo`
- `//ferric/tnsr:qwen3_generate`
- `//ferric/tnsr:qwen3_op_trace`
- `//ferric/tnsr:qwen3_infer`
- `ferric/tnsr/tools/verify_hf_compat.sh`

Real-weight compatibility checks require a local HuggingFace model directory
and are only required when Qwen3 math, loader, tokenizer, RoPE/GQA behavior, or
logits output changes.

For the semantic-axis tensor layer, explicit ordinary/context-parallel Qwen3
attention paths, and the Wave B/C design constraints, read
[`lessons/0003-typed-transformer-math.md`](../../lessons/0003-typed-transformer-math.md).

## Collective timing simulation

[Replay one ordered collective queue](src/scaling/distributed/README.md) from a native mesh fixture or normalized Torch observations.
