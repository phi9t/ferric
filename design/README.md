# Ferric recurrent training contract

[Ferric](ferric.py) is the executable design for the two-rank recurrent
MoE experiment. The transitions define allowed operations. Guards block
unsafe ordering. Invariants check every reachable state, edge and emitted
record in the declared finite domains. A held attempt is terminal.

The native owner checks the eight row-major offsets, one shared parameter
bank, two recorded visits, a 126-float SUM and the lifecycle of the caller's
device buffers. Every increment in the weight version follows completed
communication. Quarantine prevents a failed attempt from reusing its output.

The separate `Replay` owner uses two synthetic rank records for step 1.
It rejects duplicates, negative timings and stale membership. Readiness uses
the larger host or CUDA gap per rank, in local time. This example's release
is 92 µs and the last completion is 102 µs. The residual service is 10 µs.
The longer 15 µs peer event overlaps earlier work. The illustrative tree
charges only levels above the measured pair, at 5 µs and 50 decimal GB/s.
For 430 members its interval is 182.16128 µs. For 220,160 members the interval
is 272.34272 µs. These are conditional model results, with no traffic or
throughput claims about a physical cluster.

The test verifies both roots. To explore the second root, append
`--include design.ferric:Replay` to the Lumos command.

## Check the design

From this project root, point `VIGNETTE_ROOT` at a trusted checkout of
the Vignette language supporting `vignette/entity-v9`. The design uses an
independent Python 3.13 interpreter and has no runtime framework dependency.

```sh
export PYTHONPATH="$PWD:$VIGNETTE_ROOT"
uv run --no-project --managed-python --python 3.13 python -B -m design.verify_ferric
uv run --no-project --managed-python --python 3.13 python -B -m vignette --spec design.ferric:Ferric verify --termination
uv run --no-project --managed-python --python 3.13 python -B -m vignette --spec design.ferric:Ferric lumos ferric.html
```

The checker reads the methods as syntax and never launches training.
A positive result covers the finite choices in this file. Device execution,
backend availability, scalar values and event timestamps require separate
measurement. Recheck the model and the implementation independently.
