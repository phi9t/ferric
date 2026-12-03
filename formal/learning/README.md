# Qwen3 learning protocol

Run `bazel test --config=formal //formal/learning:learning_loop_tlc_test` or
`bash formal/tools/verify_formal_mesh_plan.sh`. To observe the resident path
with a CUDA-enabled Ferric binary and the same checker, run

```sh
python3 formal/learning/verify.py --java /path/to/java --jar /path/to/tla2tools.jar \
  --ferric /path/to/ferric --device cuda
```

`LearningLoop.tla` explores ordering and rejection at the policy boundary. The
finite instance has two owner identities, versions zero through two, two cache
slots, one or two draws per sample, and a two-residue projection of the sampler.
An update keeps the old cache and rollout reachable. A foreign rollout can also
arrive at the current version. Restore opens a fresh policy and discards scratch
state. Seven injected faults must violate the action safety property.

The executable check starts with an ordinary pretraining checkpoint. It runs
two online updates in one process and as two separate commands for both
one-token and two-token completions. For every
trajectory, it launches a standalone generation from the supplying checkpoint
and the exact SplitMix64 stream offset. It checks completed token IDs, selected
log-probabilities, reward, replay error, the full 64-bit RNG transition, and
bitwise agreement of every named final tensor after restart. The test chooses
the first sampled completion as the exact-match target to exercise a nonzero
online parameter update. A separate invocation attempts to update an exhausted
64-bit version and must leave the previously published checkpoint byte-identical.

The TLC trace bridge constrains sample origin, committed version, projected RNG,
and checkpoint images to the observed values. Prefill and replay are internal
witness steps. One cache represents a member of the group and the sampler action
counts draws across the group. A trace passes only if it reaches its last
observation. Corrupting a rollout version or saved sampler state must produce a
counterexample. The numerical checks and payload comparison run on concrete
values outside TLC. The finite protocol check leaves kernel arithmetic,
arbitrary program executions, filesystem crash semantics, and performance
outside its proof scope.

For a group of one-token actions sharing a prompt, run
`z3 formal/learning/grouped_rloo.smt2` from the repository root. Four
`unsat` results establish the centered leave-one-out coefficient, the prefix
sum invariant, its zero sum at the full group, and the coordinate-wise
gradient reduction with repeated actions. This proof uses exact real
arithmetic. The NumPy oracle checks the implemented FP32 parameter updates.
