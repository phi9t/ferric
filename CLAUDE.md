# Working on Ferric

Read AGENTS.md and MISSION.md. Keep mathematical derivations explicit and
preserve model, tracing, simulation, and independent verification capabilities.
The native Rust tensor engine is in ferric_continuum/tnsr. Actual CUDA kernels
live in ferric_continuum/cuda_kernels, and the C++ Muon prototype remains an
independent reference. Use Cargo for CPU tests and Bazel for the complete build
graph and CUDA/formal gates. See README.md for runnable commands.

<!-- ultron-agentic-workflow:start -->
## Agentic engineering workflow

**Mandatory:** Read and follow `CONSTITUTION.md` before acting. Before planning,
building, fixing, or changing code, read and follow
`docs/agents/agentic-engineering.md`. Direct user instructions and more specific
repository guidance take precedence.
<!-- ultron-agentic-workflow:end -->
