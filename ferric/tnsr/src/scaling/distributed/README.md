# Replay a collective queue

Ferric owns the native Rust and C++ training path. The replay tool accepts a
file from a Torch observer or a native model. Neither training runtime has to
link against the other. Keep measurements and raw captures outside the repo.
Only the synthetic fixture belongs here.

Run from the repository root.

```sh
cargo build -p tnsr --bin collective_replay
f=./target/debug/collective_replay
"$f" < ferric/tnsr/src/scaling/distributed/torch-lane.json
"$f" --tiny-lane | "$f"
cargo test -p tnsr --lib scaling::distributed::lane
```

The Bazel target is `//ferric/tnsr:collective_replay`. The first input is a
public Torch-shaped fixture. The second takes an actual group and byte count
from the first replicated all-reduce of Ferric's tiny DTensor simulation.
Both use synthetic timing. Both finish at 200 ns and save 80 ns if the last
producer catches up. Neither command measures a GPU.

## Exchange contract

Pass one JSON object on stdin per ordered, non-streaming queue. Use a common
step-relative time origin. Carry no addresses, host names or external job IDs.
The tool rejects unknown fields. All numeric fields are unsigned integers.

| Field | Meaning |
| --- | --- |
| schema | `tnsr.collective_lane.v1` |
| source, evidence | `torch` or `ferric`, and `synthetic` or `observed` |
| generation, step, group | Execution generation, step and logical communicator label |
| members | Authoritative distinct 32-bit rank IDs, at least two |
| clock_error_ns | Bound on each aligned timestamp's error |
| buckets | Nonempty list in collective submission order |
| seq, op, bytes | Contiguous sequence from any starting index, operation and positive logical payload |
| service_ns | Positive assumed service after rendezvous, provided independently of the arrival times |
| arrivals | Exactly one record per member per bucket |
| rank, producer_ns, issue_ns | Rank, input-ready time and earliest submission time |
| layer, operator, producer_id, collective_id | Optional logical labels for upstream correlation |
| network_ns | Optional independently linked transport duration |

Supported operations are `all_reduce`, `reduce_scatter`, `all_gather` and
`broadcast`. Operation and payload identify work. The caller supplies service
time for that workload and topology. For observed inputs the exporter must
verify the layer, operation, device producer and collective join before
normalization. Reject missing participants, dropped evidence, ambiguous stream
dependencies or mismatched generations. Never use API return as device
readiness. A long collective kernel is insufficient evidence of network delay.
The consumer cannot recover missing provenance from a normalized file.

## Interpretation

For bucket i, release is the latest of input readiness and host issue across
ranks. Start is the later of release and previous finish. Finish adds service.
The output always describes a simulation. It carries input provenance and
reports the maximum linked transport duration only for complete groups.

A unique last arrival must lead its nearest peer by more than twice the clock
error. With exact clocks, move only that producer to the latest peer producer
time. Preserve every host issue, other release and service duration. The
improvement survives each subsequent bucket up to that bucket's queue wait.
A reverse minimum of those waits gives the final queue saving for every
single-producer change in one pass. Ties and nonzero clock error suppress
point gains. Times are nominal for imperfect clocks.

Example: if an earlier bucket occupies the link through 200 ns, speeding up
a producer from 180 to 100 ns saves nothing. Moving a 220 ns producer to
100 ns saves at most 20 ns. A later independent release can hide that too.
Do not sum these interventions or equate a queue saving to a whole-step gain.

This model has linear expected work in participant records. It excludes
pipelined transport chunks, competing queues and downstream compute. A large
participant test measures replay capacity. Validating cluster throughput
requires matching the measured schedule, routing and resource sharing.

