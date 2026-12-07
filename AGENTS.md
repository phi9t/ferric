# Working on Ferric

Ferric’s primary path is the dense Qwen3 learning loop in `ferric/tnsr`. Use the quick start in `README.md` to exercise a real update and consult `MISSION.md` for the next release gates.

- Keep cached generation, full-sequence replay, and pretraining consistent about token positions, model weights, and log-probabilities.
- Exercise numerical changes through the ordinary `ferric` binary. Compare cached results to dense replay, and use an independent reference for model or gradient math.
- Favor clarity over compactness. Preserve separate, directly readable mathematical implementations (including activation functions and attention mechanisms) when sharing would obscure the derivation, shapes, or gradients. Do not consolidate merely to meet a line-count target. Share mechanical infrastructure only where it simplifies the reader's job.
- Eliminate accidental duplication and unnecessary machinery, not research capabilities. Full model implementations, typed axes, operation tracing, distributed and cost simulation, and independent verification remain first-class; moving code behind feature flags is not a source reduction.
- Preserve existing module entry points. Keep GPU, CPU and simulated results identified by their actual execution paths.
- Keep general-purpose teaching examples and sandbox runners out of Ferric. Execution infrastructure belongs in external runners. The C++ Muon numerical reference is retained.
- Follow the repository’s Bazel conventions and mirror Rust source dependencies in Cargo.

## Model-code design contract

- Model source is an executable mathematical derivation. A reader should follow
  a concrete model's forward computation from input to output in equation order.
- Use concrete model structs and direct composition. Do not introduce a shared
  model inheritance hierarchy, giant generic Transformer factory, registry,
  reflective dispatch, or configuration matrix that selects unrelated models.
- Use configuration for actual dimensions and mathematical constants. Select
  different mathematical mechanisms through explicit named implementations.
  Genuine mathematical branches (causal visibility, routing, sequence bounds)
  are not framework bloat. Keep ordinary, cached, sparse and context-parallel
  attention easy to inspect independently.
- Share tensor storage, device kernels, allocation, communication, and tracing;
  do not hide mathematical steps behind infrastructure. Device/precision
  selection belongs at the execution boundary, not throughout model code.
- Keep one principal Rust crate. Introduce a new abstraction only when a
  concrete use case makes the resulting model code easier to understand.
- Use independent CPU/numerical references to verify accelerated execution.
  Record actual operations and distinguish measurements from simulation.
