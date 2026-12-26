# Ferric

Ferric is a small native stack for training a dense Qwen3 language model, generating from its weights, and updating those weights from sampled rewards. The Rust `tnsr` crate owns the model, reverse-mode autodiff, optimizer, sampler, and token log-probabilities. One process alternates between inference and learning.

## Run the learning loop

From the repository root, build the CPU reference and create a small token corpus. A fresh run initializes the two-layer, 16-wide Qwen3 fixture with an 11-token vocabulary. Use a local, single-file Hugging Face dense Qwen3 model directory as `--model` to start from compatible weights.

```sh
cargo build --release -p tnsr --bin ferric
f=./target/release/ferric
work=$(mktemp -d)
printf '1 4 7\n2 4 7\n3 4 7\n' > "$work/corpus"
printf '0 4 | 7\n5 4 | 7\n6 4 | 7\n' > "$work/rewards"
printf '8 4 | 7\n9 4 | 7\n' > "$work/heldout"

"$f" pretrain --data "$work/corpus" --steps 5 --lr 0.04 --seed 42 --out "$work/base.st"
"$f" rl --model "$work/base.st" --data "$work/rewards" --eval "$work/heldout" \
  --steps 10 --group-size 12 --lr 0.06 --out "$work/policy.st"
"$f" generate --model "$work/policy.st" --prompt 8,4 --tokens 6 --seed 4721
```

Each command writes one JSON result. Pretraining reports per-token negative log-likelihood. RL reports both sampled training reward and the exact expected reward of the model on the evaluation prompts. In this example, the latter is the probability of producing token 7 averaged over two unseen prefixes ending in token 4. This is a learning-loop fixture.

For Bazel, build `//ferric/tnsr:ferric` and use `bazel-bin/ferric/tnsr/ferric` for the same commands. Both training commands accept a native checkpoint file as `--model` and `--out`. The file contains the config, weights, number of completed updates, and sampler state. Resuming with identical data and hyperparameters continues the row schedule and random stream. An explicit `--seed` starts a new sampling stream.

## How the loop works

| Path | Execution contract |
| --- | --- |
| Pretrain | Read one whitespace-separated token sequence per line, select rows cyclically by update count, predict shifted targets, average cross-entropy over the row, and apply SGD. |
| Generate | Prefill a causal prompt, then append to each layer’s K/V cache. Sample at temperature 1 over the full vocabulary. Optional EOS is included in the completion. |
| Online RL | For each `prompt IDs &#124; answer IDs` row, sample a group at a fixed horizon equal to the supplied answer length. Give one terminal reward for an exact match. Replay sampled tokens under the same policy version and differentiate their summed log-probabilities with a leave-one-out reward baseline. |
| Custom rewards | Use the on-policy group collection and replay API in `tnsr::rl` with your own scalar reward function. Each group shares a prompt and policy version. The loss excludes prompt tokens, includes a sampled EOS, and supports different completion lengths. |
| Resident CUDA | With `--device cuda`, Qwen3 uses device-owned FP32 parameters, K/V caches, activations, gradients and SGD for the entire run. Token IDs enter the device and sampled actions and selected log-probabilities return to the experiment. Weights return to the host when exporting a checkpoint. |

When every response in a group has one token, the same prompt determines every action probability. Ferric combines the leave-one-out weights for repeated token IDs and runs one backward pass for the group. It still checks the recorded log-probability of every draw. Groups with longer responses replay each sampled sequence.

## Accelerated learning and research traces

Build the resident model with the CUDA toolkit. The following commands continue the quick-start experiment on one GPU. Set `FERRIC_CUDA_ARCH` to an nvcc architecture such as `sm_61` for a GTX 1070 Ti when building away from the target card.

```sh
export CUDA_HOME=/path/to/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
cargo build --release -p tnsr --features resident-cuda --bin ferric
"$f" pretrain --device cuda --data "$work/corpus" --steps 5 --lr 0.04 --seed 42 --out "$work/gpu-base.st"
"$f" rl --device cuda --model "$work/gpu-base.st" --data "$work/rewards" --eval "$work/heldout" \
  --steps 10 --group-size 12 --lr 0.06 --out "$work/gpu-policy.st"
"$f" generate --device cuda --model "$work/gpu-policy.st" --prompt 8,4 --tokens 6 --seed 4721
```

Read the dense model from `Qwen3Model::forward` through `Qwen3Block::forward` in `ferric/tnsr/src/qwen3.rs`. The cached equations live in `qwen3_decode.rs`, the typed and context-parallel alternatives under `qwen3/`, and the resident forward and reverse equations in `resident/block.rs`. The CLI selects the execution path before entering the model.

On Linux with a CUDA-capable GPU and a CUDA toolkit containing cuBLAS:

```sh
export CUDA_HOME=/path/to/cuda
ferric/tnsr/native/build_cuda_gemm.sh "$PWD/libferric_cuda_gemm.so"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export FERRIC_GEMM_LIBRARY="$PWD/libferric_cuda_gemm.so"
export FERRIC_GEMM_STATS=1
cargo run --release -p tnsr --example learning_bench -- /path/to/Qwen3-0.6B
```

The benchmark expects the Qwen3-0.6B vocabulary and uses fixed token IDs. The backend shares one row-major GEMM implementation across forward and both VJPs, caches immutable large weight buffers and invalidates them on mutation. It does not keep all activations or optimizer state resident. CUDA backend initialization/execution errors are explicit. Unset `FERRIC_GEMM_LIBRARY` to use the default CPU implementation.

The model and distributed tracing entry points remain unchanged:

```sh
cargo run --release -p tnsr --bin qwen3_op_trace
cargo run --release -p tnsr --bin qwen3_op_trace -- --decode
cargo run --release -p tnsr --bin dtensor_trace_dump
cargo run --release -p tnsr --bin dtensor_trace_dump -- --inject-failure
```

## Verification

The TLC learning model checks cache ownership, policy versions, replay, update and checkpoint ordering. Its verifier also runs ordinary Ferric processes, checks their tensors and random streams, and matches the observed transitions. The host-view Kani harness compiles Ferric's actual allocation and subview code. Run from the repository root with Kani 0.68.0 and the formal Bazel toolchain.

```sh
kani formal/host_view/proof.rs
kani --solver z3 formal/learning/sampler_proof.rs
bash formal/tools/verify_formal_mesh_plan.sh
z3 formal/learning/grouped_rloo.smt2  # Four unsat results
```

```sh
cargo test -p tnsr
python3 ferric/tnsr/tests/ferric_cli_test.py ./target/release/ferric
bazel test //ferric/tnsr:lib_tests //ferric/tnsr:qwen3_decode_tests \
  //ferric/tnsr:rl_tests //ferric/tnsr:ferric_cli_test
```

The CLI regression compares every saved tensor byte after split and uninterrupted runs. The numerical reference builds tiny Hugging Face checkpoints and checks next-token logits, cached action log-probabilities and an optimizer update against independent NumPy math. Run `tools/verify_qwen3_numpy.py --help` from `ferric/tnsr` for its inputs.

See [MISSION.md](MISSION.md) for the release gates and [the tensor crate](ferric/tnsr/README.md) for the existing model and autograd internals.

## Native kernels and optimizer reference

The repository retains its production CUDA kernels and independent C++/FP64
Muon reference. Sandbox isolation and machine orchestration live outside Ferric.

```sh
bazel test //ferric/optimizers/muon:muon_py_test
bazel run //ferric/optimizers/muon:muon_demo
# Requires a CUDA toolkit and GPU. Override CUDA architectures for the device.
bazel test --config=cuda //ferric/cuda_kernels/...
bazel test --config=cuda //ferric/tnsr:cuda_forward_tests //ferric/tnsr:ferric_cli_cuda_test
```

## `tnsr`: Rust transformer inference

`ferric/tnsr` is the Bazel-first Rust tensor/transformer library. On
top of readable reverse-mode autograd and transformer-block mechanics, it ships
a CPU-first (f32) inference path for **Qwen3** and **DeepSeek-V4.1-Flash**. The
DeepSeek work is organized into waves — text (Wave 1), multimodal vision
(Wave 2), DSpark speculative decoding (Wave 3), and cost/perf accounting
(Wave 4) — each verified for numeric parity against the upstream reference.

```bash
# CPU behavior suite
bazel test //ferric/tnsr/...

# DeepSeek-V4.1-Flash inference CLI (text-only by default). `--token-ids` is the
# tokenizer-free isolation surface parity relies on; `--dump-logits` writes the
# last-position logits row as JSON.
bazel run //ferric/tnsr:deepseek_v41_infer -- \
  --model-dir <checkpoint-dir> --token-ids 1,2,3 \
  --max-new-tokens 0 --dump-logits /tmp/logits.json

# Qwen3 inference CLI (same isolation pattern)
bazel run //ferric/tnsr:qwen3_infer -- --help
```

### Parity verifiers

Each DeepSeek-V4.1-Flash wave has a self-contained verifier that builds the
source, runs the Bazel suites, and checks tiny end-to-end logits parity against
an upstream-executed reference. Real 510 GB weights are not shipped, so
real-checkpoint parity reports an explicit **SKIP** (never presented as PASS)
unless `DEEPSEEK_V41_MODEL_DIR`/`MODEL_DIR` points at local weights.

```bash
ferric/tnsr/tools/verify_deepseek_v41_text_compat.sh       # Wave 1
ferric/tnsr/tools/verify_deepseek_v41_multimodal_compat.sh # Wave 2
ferric/tnsr/tools/verify_deepseek_v41_dspark_compat.sh     # Wave 3
ferric/tnsr/tools/verify_deepseek_v41_perf_compat.sh       # Wave 4
```

See `ferric/tnsr/README.md` for the full module tour and
`ferric/tnsr/docs/deepseek_v41/spec.org` for the wave specification.

---

## Repository Layout

```
ferric/
├── cuda_kernels/          # Shared production GEMM / softmax / attention kernels
├── tnsr/                  # Rust tensor/transformer lib + Qwen3/DeepSeek inference
└── optimizers/muon/       # Muon optimizer (pybind11 + numpy)
```

---

## Documentation

- `AGENTS.md` - Research and engineering constraints
- `CXX_ENGINEERING.md` - Native CUDA and C++ reference conventions
- `ENGINEERING.md` - Coding standards and tooling guidance
- `ferric/tnsr/README.md` - `tnsr` module tour (autograd → inference)
- `ferric/tnsr/docs/deepseek_v41/spec.org` - DeepSeek-V4.1-Flash wave spec
- `docs/research/low-precision-numerics-2026-12-06/README.md` - Low-precision numerical experiments (FP8/FP4/BF16)

---

## Repository hygiene (desensitization)

Tracked files must not leak personally- or machine-identifiable data (user
home absolute paths, real usernames, MAC addresses, routable IPv4 literals, or
personal emails). This is enforced by a dependency-free checker:

```
# Scan tracked files, including the checker self-test (exit 1 on findings)
scripts/desensitize.sh

# Auto-fix the safe substitutions (home abspaths -> ${HOME}, pinned bazel
# launcher path -> plain `bazel`), then re-run the scan
python3 tools/desensitize_check.py --fix

# Install local hooks:
# - commit-msg scans commit text
# - pre-commit scans staged content
# - pre-push scans tracked files and outgoing commits
scripts/install-git-hooks.sh
```

The same wrapper runs as the blocking `Desensitize` job on pull requests and
pushes, and PR commits are scanned with `scripts/check-commit-scrub.sh`.
Allowlisted intended-public tokens live in
`tools/desensitize_allowlist.txt`.

---

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.

---

**Ferric** — *Forging performance through parallelism and precision.*

## Recurrent training

[Executable design](design/README.md) and [two-rank CUDA training](ferric/recurrent/README.md) cover the tied Transformer experiment.

## CUDA training operators

The [SwiGLU primitive](ferric/swiglu/README.md) implements three BF16 gates, their backward passes and a paired CUDA event benchmark with an FP64 reference. It is opt-in.
