# Working on Ferric

Read AGENTS.md and MISSION.md. Keep mathematical derivations explicit and
preserve model, tracing, simulation, and independent verification capabilities.
The native Rust tensor engine is in ferric/tnsr. Actual CUDA kernels
live in ferric/cuda_kernels, and the C++ Muon prototype remains an
independent reference. Use Cargo for CPU tests and Bazel for the complete build
graph and CUDA/formal gates. See README.md for runnable commands.
