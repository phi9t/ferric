# Ferric’s research goal

Own enough of model inference and training to inspect a complete online policy update. A researcher should be able to follow a token from a Qwen3 K/V cache, through its sampling probability and reward, to a gradient in the same parameter store and the next checkpoint.

## Design decisions

Ferric excludes general language/CUDA teaching projects and sandbox execution
infrastructure. Preserve research-specific examples, full models and all
verification tools. The C++ Muon prototype remains an independent reference.

- Start with one dense model family and one Rust process. Full-sequence reference execution, cached generation and replay share model parameters. Train tied embedding/output weights as one leaf.
- Keep the first optimizer stateless and the sampler checkpointable. SGD and REINFORCE with a leave-one-out baseline make the update and continuation easy to verify.
- Keep token IDs at the learning boundary. The model loader adapts HF projection and rotary layouts once. Model files hold weights and resumable state. Datasets and reward functions belong to the experiment.
- Retain the CPU FP32 path as the numerical reference when accelerating model execution. Keep the existing full models, operation tracing, distributed simulations and analytical scaling models as first-class research tools. Prefer readable executable derivations over compact code: retain explicit per-activation forward/backward implementations and distinct attention implementations, even where some mathematics is repeated. Remove accidental duplication and infrastructure overhead, not observable behavior, independent verification, or explanatory structure.

## Model source contract

The full model definition is an executable derivation of its mathematics.
Use concrete architecture-specific structs and explicit operation calls,
not a universal Transformer with mode flags, base-model hooks, or template
dispatch. Shape and device policy must remain visible at their proper
boundaries. Separate mathematical variants when doing so improves readability.
The same native parameter store serves training and inference.

## Performance discipline

Use the same model revision, precision, token IDs, hardware and benchmark seam when comparing versions. Report cold and warm prefill separately; measure decode, forward, backward, optimizer and loading individually. Count all source, including new native backend code. Do not report moving a module behind a feature flag as a line-count reduction. Source size is a diagnostic, not an optimization constraint that overrides clarity.

The optional cuBLAS GEMM backend caches immutable FP32 weights, including the tied output embedding. Activations and gradients remain host-resident. The resident FP32 backend owns the complete Qwen3 learning step and exposes kernel counts, transfer bytes, and phase timings through the CLI.

## Release gates

| Milestone | Evidence required |
| --- | --- |
| Native learning loop | On tiny dense Qwen3, show decreasing causal loss, growing held-out expected reward, cached/full-prefix logit parity, and exact checkpoint resume. Check the RLOO gradient by enumerating a small policy. |
| Real-checkpoint inference | Pin an upstream Qwen3-0.6B revision and compare the full vocabulary at identical prompt IDs to an independent reference. Record maximum error, argmax and runtime environment. |
| Device-resident learning | First compare repeated resident matmul, MSE backward and SGD to a CPU reference on physical hardware. Then port an entire Qwen3 block including backward and optimizer, and compare intermediate values, gradients, updates and device-copy counts. |
| Device-resident online RL | Run rollouts and updates from one device-resident policy with versioned caches. Report tokens/s for prefill and decode separately, learning tokens/s, peak bytes and bytes crossing the host boundary per step. |

Promote a new model, optimizer, parallelism mechanism or serving feature when an experiment needs it and the preceding reference can verify it.
