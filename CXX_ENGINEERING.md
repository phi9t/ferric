# Native C and C++ engineering

This guide covers CUDA kernels, C ABI glue and the independent C++ Muon
reference. See ENGINEERING.md for shared research and verification principles.

- Prefer direct, readable mathematical loops and explicit layout/stride
  contracts. Validate dimensions, pointer arguments, and dtype at boundaries.
- Use RAII for CUDA allocations and handles. Check CUDA and cuBLAS statuses
  and asynchronous execution failures. Do not silently fall back on errors.
- Keep exported C headers self-contained and usable from Rust FFI; do not
  propagate C++ exceptions or ownership across a C ABI. Use explicit status codes.
- Use C++20 where appropriate, const-correctness, narrow namespaces, and
  explicit resource ownership. Use clang-format for .cc/.hh source.
- Preserve the independent FP64 Muon reference and its numerical tests.
- Compare kernels against independent CPU references. Specify precision,
  shapes, tolerances, synchronization, transfer counts and measured device.
- Preserve GPU-required test tags and opt-in CUDA toolchain configuration.
