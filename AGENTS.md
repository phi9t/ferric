# Working on Ferric

Ferric’s primary path is the dense Qwen3 learning loop in `ferric_continuum/tnsr`. Use the quick start in `README.md` to exercise a real update and consult `MISSION.md` for the next release gates.

- Keep cached generation, full-sequence replay, and pretraining consistent about token positions, model weights, and log-probabilities.
- Exercise numerical changes through the ordinary `ferric` binary. Compare cached results to dense replay, and use an independent reference for model or gradient math.
- Favor clarity over compactness. Preserve separate, directly readable mathematical implementations (including activation functions and attention mechanisms) when sharing would obscure the derivation, shapes, or gradients. Do not consolidate merely to meet a line-count target. Share mechanical infrastructure only where it simplifies the reader's job.
- Eliminate accidental duplication and unnecessary machinery, not research capabilities. Full model implementations, typed axes, operation tracing, distributed and cost simulation, and independent verification remain first-class; moving code behind feature flags is not a source reduction.
- Preserve existing module entry points. Keep GPU, CPU and simulated results identified by their actual execution paths.
- Keep general-purpose teaching examples and sandbox runners out of Ferric. Insula/Pelagos own execution infrastructure. The C++ Muon numerical reference is retained.
- Follow the repository’s Bazel conventions and mirror Rust source dependencies in Cargo.

## Agent skills

### Issue tracker

Issues and specs are tracked as local org-mode files under `.scratch/`. See `docs/agents/issue-tracker.org`.

### Triage labels

The repo uses the default five Matt Pocock skill triage roles as file-backed status values. See `docs/agents/triage-labels.md`.

### Domain docs

Ferric Continuum is treated as a multi-context repo with a root context map and context-local docs. See `docs/agents/domain.md`.

---

<!-- ultron-agentic-workflow:start -->
## Agentic engineering workflow

**Mandatory:** Read and follow `CONSTITUTION.md` before acting. Before planning,
building, fixing, or changing code, read and follow
`docs/agents/agentic-engineering.md`. Direct user instructions and more specific
repository guidance take precedence.
<!-- ultron-agentic-workflow:end -->
