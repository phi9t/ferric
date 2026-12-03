# Context Map

## Contexts

- [tnsr](./ferric/tnsr/CONTEXT.md) — tensor execution, autograd,
  transformer models, and parallelism research.

## Relationships

- **tnsr → CUDA kernels**: `tnsr` may use the repository's CUDA kernels as an
  opt-in execution path while retaining its tensor and model semantics.

