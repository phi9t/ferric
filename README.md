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

For Bazel, build `//ferric_continuum/tnsr:ferric` and use `bazel-bin/ferric_continuum/tnsr/ferric` for the same commands. Both training commands accept a native checkpoint file as `--model` and `--out`. The file contains the config, weights, number of completed updates, and sampler state. Resuming with identical data and hyperparameters continues the row schedule and random stream. An explicit `--seed` starts a new sampling stream.

## How the loop works

| Path | Execution contract |
| --- | --- |
| Pretrain | Read one whitespace-separated token sequence per line, select rows cyclically by update count, predict shifted targets, average cross-entropy over the row, and apply SGD. |
| Generate | Prefill a causal prompt, then append to each layer’s K/V cache. Sample at temperature 1 over the full vocabulary. Optional EOS is included in the completion. |
| Online RL | For each `prompt IDs &#124; answer IDs` row, sample a group at a fixed horizon equal to the supplied answer length. Give one terminal reward for an exact match. Replay sampled tokens under the same policy version and differentiate their summed log-probabilities with a leave-one-out reward baseline. |
| Custom rewards | Use `tnsr::rl::rollout` and `rloo_loss` with your own scalar verifier. Each group shares a prompt and policy version. The loss excludes prompt tokens, includes a sampled EOS, and supports different completion lengths. |
| CUDA | The separate `cuda_kernels/resident` test holds inputs, weights, gradients and a loss history on one device across 40 linear-regression updates. It is a device-execution milestone. The default learning loop runs on CPU; the optional cuBLAS path below accelerates its forward and backward matrix products. |

## Accelerated learning and research traces

On Linux with a CUDA-capable GPU and a CUDA toolkit containing cuBLAS:

```sh
export CUDA_HOME=/path/to/cuda
ferric_continuum/tnsr/native/build_cuda_gemm.sh "$PWD/libferric_cuda_gemm.so"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export FERRIC_GEMM_LIBRARY="$PWD/libferric_cuda_gemm.so"
export FERRIC_GEMM_STATS=1
cargo run --release -p tnsr --example learning_bench -- /path/to/Qwen3-0.6B
```

The benchmark expects the Qwen3-0.6B vocabulary and uses fixed token IDs. The backend shares one row-major GEMM implementation across forward and both VJPs, caches immutable large weight buffers and invalidates them on mutation. It does not keep all activations or optimizer state resident. CUDA backend initialization/execution errors are explicit. Unset `FERRIC_GEMM_LIBRARY` to use the default CPU implementation.

The model and distributed tracing entry points remain unchanged:

```sh
cargo run --release -p tnsr --bin qwen3_op_trace
cargo run --release -p tnsr --bin dtensor_trace_dump
cargo run --release -p tnsr --bin dtensor_trace_dump -- --inject-failure
```

## Verification

```sh
cargo test -p tnsr
python3 ferric_continuum/tnsr/tests/ferric_cli_test.py ./target/release/ferric
bazel test //ferric_continuum/tnsr:lib_tests //ferric_continuum/tnsr:qwen3_decode_tests \
  //ferric_continuum/tnsr:rl_tests //ferric_continuum/tnsr:ferric_cli_test
```

The CLI regression compares every saved tensor byte after split and uninterrupted runs. The numerical reference builds tiny Hugging Face checkpoints and checks next-token logits, cached action log-probabilities and an optimizer update against independent NumPy math. Run `tools/verify_qwen3_numpy.py --help` from `ferric_continuum/tnsr` for its inputs.

See [MISSION.md](MISSION.md) for the release gates and [the tensor crate](ferric_continuum/tnsr/README.md) for the existing model and autograd internals.

## Other work in this repository

The monorepo also contains the C++/Rust foundation examples, a Muon optimizer prototype, CUDA lessons, DeepSeek experiments, and distributed-training simulations. Their original entry points follow.

## Examples

### Hello World

```bash
bazel run //ferric_continuum/hello:hello_cc
bazel run //ferric_continuum/hello:hello_rs
```

### Foundation Demos

```bash
bazel run //ferric_continuum/foundation:value_semantics_demo_cc
bazel run //ferric_continuum/foundation:value_semantics_demo_rs

bazel run //ferric_continuum/foundation:move_semantics_demo_cc
bazel run //ferric_continuum/foundation:move_semantics_demo_rs

bazel run //ferric_continuum/foundation:parameter_passing_demo_cc
bazel run //ferric_continuum/foundation:parameter_passing_demo_rs

bazel run //ferric_continuum/foundation:smart_pointers_demo_cc
bazel run //ferric_continuum/foundation:smart_pointers_demo_rs

bazel run //ferric_continuum/foundation:constructor_rules_demo_cc
```

### Muon Optimizer (Python + C++)

```bash
# Run the demo
bazel run //ferric_continuum/optimizers/muon:muon_demo

# Run the Python test
bazel test //ferric_continuum/optimizers/muon:muon_py_test
```

### CUDA Gym (opt-in, GPU)

CUDA is disabled by default so CPU-only builds and CI stay hermetic. Enable it
with `--config=cuda` on a machine with a CUDA toolkit and GPU.

**Prerequisites:** a locally-installed CUDA toolkit (auto-detected via
`CUDA_PATH` or `/usr/local/cuda`) and a CUDA-capable GPU to *run* tests/demos.
The default arch list covers Ampere→Blackwell including **sm_100 (B200)**; note
CUDA 13.x dropped Volta (`compute_70`). Trim to your GPU for faster builds, e.g.
`--config=cuda --cuda_archs=compute_100:sm_100`.

```bash
# Shared production kernels / lessons (wildcards work under --config=cuda)
bazel test --config=cuda //ferric_continuum/cuda_kernels/...
bazel test --config=cuda //ferric_continuum/cuda_gym/lessons/...

# Lesson 01 demo
bazel run  --config=cuda //ferric_continuum/cuda_gym/lessons/01_hello_gpu:hello_gpu_demo

# Challenge self-check (green). Student :grade fails until stubs are filled.
bazel test --config=cuda //ferric_continuum/cuda_gym/challenges/vector_add:grade_reference

# tnsr GPU forward (matmul + softmax)
bazel test --config=cuda //ferric_continuum/tnsr:cuda_forward_tests
```

See `ferric_continuum/cuda_gym/README.md` for the full lesson order, challenge
workflow, and architecture flags (`--cuda_archs=...`).

---

## `tnsr`: Rust transformer inference

`ferric_continuum/tnsr` is the Bazel-first Rust tensor/transformer library. On
top of readable reverse-mode autograd and transformer-block mechanics, it ships
a CPU-first (f32) inference path for **Qwen3** and **DeepSeek-V4.1-Flash**. The
DeepSeek work is organized into waves — text (Wave 1), multimodal vision
(Wave 2), DSpark speculative decoding (Wave 3), and cost/perf accounting
(Wave 4) — each verified for numeric parity against the upstream reference.

```bash
# CPU behavior suite
bazel test //ferric_continuum/tnsr/...

# DeepSeek-V4.1-Flash inference CLI (text-only by default). `--token-ids` is the
# tokenizer-free isolation surface parity relies on; `--dump-logits` writes the
# last-position logits row as JSON.
bazel run //ferric_continuum/tnsr:deepseek_v41_infer -- \
  --model-dir <checkpoint-dir> --token-ids 1,2,3 \
  --max-new-tokens 0 --dump-logits /tmp/logits.json

# Qwen3 inference CLI (same isolation pattern)
bazel run //ferric_continuum/tnsr:qwen3_infer -- --help
```

### Parity verifiers

Each DeepSeek-V4.1-Flash wave has a self-contained verifier that builds the
source, runs the Bazel suites, and checks tiny end-to-end logits parity against
an upstream-executed reference. Real 510 GB weights are not shipped, so
real-checkpoint parity reports an explicit **SKIP** (never presented as PASS)
unless `DEEPSEEK_V41_MODEL_DIR`/`MODEL_DIR` points at local weights.

```bash
ferric_continuum/tnsr/tools/verify_deepseek_v41_text_compat.sh       # Wave 1
ferric_continuum/tnsr/tools/verify_deepseek_v41_multimodal_compat.sh # Wave 2
ferric_continuum/tnsr/tools/verify_deepseek_v41_dspark_compat.sh     # Wave 3
ferric_continuum/tnsr/tools/verify_deepseek_v41_perf_compat.sh       # Wave 4
```

See `ferric_continuum/tnsr/README.md` for the full module tour and
`ferric_continuum/tnsr/docs/deepseek_v41/spec.org` for the wave specification.

---

## Repository Layout

```
ferric_continuum/
├── hello/                 # C++/Rust hello world example
├── foundation/            # Core C++/Rust concepts with demos and tests
├── cuda_gym/              # CUDA lessons + graded challenges
├── cuda_kernels/          # Shared production GEMM / softmax / attention kernels
├── tnsr/                  # Rust tensor/transformer lib + Qwen3/DeepSeek inference
└── optimizers/muon/       # Muon optimizer (pybind11 + numpy)
```

---

## Documentation

- `CONSTITUTION.md` - Engineering principles (read before changing code)
- `docs/agents/agentic-engineering.md` - Agentic engineering workflow
- `AGENTS.md` - Agent roadmap and design notes (planned system)
- `CXX_ENGINEERING.md` - C++ engineering fundamentals (short guide)
- `ENGINEERING.md` - Coding standards and tooling guidance
- `ferric_continuum/tnsr/README.md` - `tnsr` module tour (autograd → inference)
- `ferric_continuum/tnsr/docs/deepseek_v41/spec.org` - DeepSeek-V4.1-Flash wave spec
- `ferric_continuum/hello/README.md` - Hello world walkthrough
- `ferric_continuum/foundation/README.md` - Foundation module deep dive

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

**Ferric Continuum** — *Forging performance through parallelism and precision.*
