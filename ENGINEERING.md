# Engineering Ferric

See AGENTS.md for mission and CONSTITUTION.md for repository-wide principles.
See CXX_ENGINEERING.md for native code.

## Mathematical implementation
- Keep tensor axes, shapes, operation ordering and forward/backward derivations
  explicit. Share mechanical infrastructure, not unrelated mathematics.
- Preserve independent CPU and numerical oracle implementations. Never hide
  device fallback, precision conversion or simulation behind execution claims.
- Check gradients, cached/replayed logits, optimizer updates and continuation
  of native checkpoints. Treat a skipped real-checkpoint test as SKIP, not PASS.

## Model readability
- A model's forward path reads in equation order. Concrete structs compose
  explicit attention, normalization, MLP and routing operations.
- Do not introduce framework-controlled forward hooks, generic model factories,
  broad inheritance-like trait hierarchies or variant-selection conditionals in
  the core derivation. Real algorithmic branches and explicit variant types
  are legitimate.
- Keep per-operation forward and VJP implementations local and visible.
  Backend dispatch and dtype/storage policy are infrastructure boundaries.

## Rust
- Use ownership and typed axes to express lifetime and shape contracts. Keep
  unsafe code confined to explicit FFI and storage boundaries.
- Return contextual errors for malformed input. Avoid unwrap on user input.
- Keep tracing and debugging available without changing the mathematical path.
- Use stable rustfmt and focused Clippy checks; inspect warnings, do not use
  blanket suppression. Preserve executable derivations even when repetitive.

## Build and verification
- Mirror crate dependencies in Cargo and Bazel. Use the pinned Bazel toolchain.
- Run cargo test -p tnsr and bazel test //... for CPU checks. CUDA tests require
  the toolkit, matching device architecture and explicit --config=cuda.
- Run formal/tools/verify_formal_mesh_plan.sh for model/trace refinement.
- Keep real workloads, independent NumPy/HF references, and simulated costs
  distinguishable. Benchmark fixed revisions, inputs, hardware and precision.
- Use scripts/format.sh, scripts/lint.sh and scripts/desensitize.sh before
  publication. Do not publish local paths, credentials, or machine metadata.

Insula owns isolation and device projection. Pelagos owns compute portability.
Ferric owns tensor mathematics, model execution, learning, tracing and simulation.
