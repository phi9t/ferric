# Two-node NCCL numerical acceptance

This finite reference workload checks two physical hosts with an explicit four
or eight CUDA devices on each. The default remains eight per host and sixteen
distributed ranks. Four per host requires `--gpus-per-node 4` on both the workload
and the report, and proves eight active GPUs across two hosts. It performs real GPU work and NCCL
communication. It makes no bandwidth, training, scheduling or resource-cleanup
claim. The caller allocates resources, supplies an immutable artifact and runtime,
and records both units' exit and cleanup evidence separately.

## Inputs and artifact

Copy this directory as a digest-verified artifact into the runtime. Executable
identity is also computed over contract.py, deadline.py, report.py and workload.py;
every rank records that SHA256, and report.py recomputes it from its own artifact.
No source is downloaded or installed during the workload.

Use Linux with pidfd support (kernel 5.3+), managed Python 3.11+, and a CUDA build
of PyTorch 2.7.1+ with NCCL. The bundle owner must pin uv, Python and dependencies
with a committed lock or a digest-verified offline wheel set.
runtime-requirements.txt states the API floor, not an installation lock.
The loaded dynamic CUDA runtime, CUDA driver and NCCL library versions are queried
through their public version APIs. Keep those shared libraries inside the pinned
runtime/driver projection. The supplied environment must expose exactly the
configured number of GPUs per host. A writable output directory and reachable rendezvous address are
required; no shared filesystem is required.

Before starting managed Python, the caller creates any configured runtime cache
directories, including a custom CUDA_CACHE_PATH, with writable parents. The
caller owns cache placement, capacity and persistence. Keep caches outside the
immutable workload artifact. CUDA documents the cache path and size controls in
[its environment-variable reference](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#env-vars);
that interface does not promise recursive creation of an arbitrary custom path.

## Invocation

Use one caller-owned unit on each host. Supply node ranks 0 and 1 and the same
run ID, artifact, runtime, master address and master port. The following command
runs inside each unit; substitute its node rank and the managed Python path:

~~~sh
timeout --signal=TERM --kill-after=15s 480s \
  /runtime/bin/python -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=8 --node-rank=NODE_RANK \
  --master-addr=MASTER_ADDRESS --master-port=MASTER_PORT \
  --rdzv-conf timeout=120 --max-restarts=0 --monitor-interval=1 \
  /artifact/workload.py --run-id RUN_ID --output /evidence \
  --timeout-seconds 120 --deadline-seconds 240 --elements 4096
~~~

For two groups of four, change Torchrun to `--nproc-per-node=4` and append
`--gpus-per-node 4` to the workload arguments after `/artifact/workload.py`.
Use the same explicit setting on both hosts and on the offline report. No other
geometry is accepted; the workload never infers a smaller run from missing ranks.
Each rank and the report record the configured GPUs per node. A two-host
eight-GPU pass does not establish a sixteen-GPU pass or prove unused inventory.

The workload accepts operation timeouts from 1 through 180 seconds and rank
deadlines from operation timeout + 15 through 600 seconds. The defaults are
120 seconds and 240 seconds. Use the defaults after qualifying the pinned
runtime and its cache state to fit them. The 480-second outer threshold in the
example sends
TERM, followed by KILL after a further 15 seconds.

The outer timeout is mandatory: it covers Torch imports and rendezvous before rank
code starts. Capture GNU timeout in the runtime and retain the external unit
owner's final descendant-cleanup receipt. Both supported geometries require two
distinct physical hosts; a single-host smoke cannot pass this report.

The per-rank deadline uses a separate stdlib process with a pidfd bound to that
rank. The rank requires a ready handshake before CUDA work. The watchdog can stop
a rank even while native code is blocked or holds Python's GIL. Normal completion
destroys the process group, then cancels and reaps the watchdog before publishing
a final passed record. The outer owner still handles the entire process tree.

A runtime that compiles kernels on first use may need a larger finite budget.
For a measured cold-start case, one explicit profile keeps the operation timeout
at 120 seconds, sets --deadline-seconds to 600, and sets the outer timeout to
900s. This fits the rank deadline limit and leaves room for rendezvous and
imports. Record cache state and runtime identity with the attempt; choose the
budget before launching. The selected two-node geometry and all numerical checks
apply. The caller must separately qualify whether its runtime completes within
that budget.

For an initial TCP correctness check, the caller may set NCCL_NET=Socket and, when
needed, NCCL_SOCKET_IFNAME to a verified interface. This does not disable intra-host
GPU peer communication. RDMA is not required, inferred from hardware inventory,
or claimed by a passing TCP run.

## Numerical work and bounds

Each rank performs a 128×128 FP32 matrix multiplication with TF32 disabled.
Rows of A are i+rank+1 and columns of B are j+1, so the exact reference is
128(i+rank+1)(j+1). All values and intermediate sums are exactly representable.

All collective tensors use int64. Every rank checks every output element and an
independent closed-form count/checksum. Let W be the configured world size
(8 or 16), S = W(W-1)/2, and E the elements per rank:

| Operation | Expected result at rank r, element k |
|---|---|
| All-reduce | Wk+S |
| All-gather | Source s contributes 1,000,000s+k |
| Reduce-scatter | W(rE+k)+1,000,000S |
| Broadcast | Rank W-1 supplies 777,777+k to every rank |
| All-to-all | Source s sends 100,000,000s+1,000,000r+k to rank r |

E defaults to 4096 and is limited to 1..65536. Tensor allocation is bounded by
these dimensions; CUDA contexts and NCCL's internal buffers are separate.
Receipts report PyTorch peak allocated/reserved bytes, without presenting those
numbers as total device memory consumption or performance measurements.

## Evidence and offline report

Each node writes under /evidence/RUN_ID:

- rank-NN.claim: exclusive attempt claim; a stale attempt is never overwritten.
- rank-NN.json: atomic progress, failure or final result for that global rank.
- nccl-rank-NN.log: NCCL INFO INIT/NET provenance.
- collectives-verified.json on rank 0: intermediate global numerical verification,
  explicitly not final acceptance or resource-cleanup evidence.

Use a new run ID for a new attempt. Preserve failed attempts.

After both external units have exited, collect their rank JSON files. Supply an
independent neutral document derived from admitted resource claims:

~~~json
{
  "schema": "ferric.expected-gpu-nodes/v1",
  "nodes": [
    {"hostname": "node-a", "boot_id": "BOOT_UUID_A", "gpu_uuids": ["EIGHT_GPU_UUIDS"]},
    {"hostname": "node-b", "boot_id": "BOOT_UUID_B", "gpu_uuids": ["EIGHT_GPU_UUIDS"]}
  ]
}
~~~

Those placeholders must be replaced by two current host/boot identities and
eight actual full GPU UUIDs in each list for the default geometry. For the explicit
four-per-host geometry, each list must contain exactly four full UUIDs. The schema
is unchanged; the explicit report setting supplies the required geometry. The
report checks exact set equality with the admitted claims.

~~~sh
/runtime/bin/python /artifact/report.py \
  --run-id RUN_ID --expected-nodes expected.json \
  --rank-dir collected/node-a/RUN_ID --rank-dir collected/node-b/RUN_ID \
  --expected-network Socket > acceptance.json
~~~

Add `--gpus-per-node 4` for the explicit four-per-host run. Without it, the report
requires all sixteen ranks even if the files describe a valid eight-rank run.

The report uses only the standard library. It exits nonzero for missing,
duplicate, failed or stale ranks; incorrect geometry or values; runtime/source
mismatch; missing observed transport provenance; incomplete process-group/watchdog
teardown; or GPUs differing from admitted claims. It requires every configured
rank's final file: sixteen by default, or eight with the explicit four-per-host
setting. Actual selected transport comes from NCCL's “Using network” log messages,
not from requested environment variables. A report pass covers the workload;
the caller must also verify both external lifecycle receipts.

## Verification

Run the contract tests with Python:

~~~sh
/runtime/bin/python /artifact/test_contract.py
~~~

The repository Bazel target for the same stdlib suite is:

~~~sh
bazel test //reference/nccl_acceptance:contract_test
~~~

They include missing/duplicate ranks and GPUs, claim mismatch, incorrect numeric
results despite passed flags, mixed source/runtime, incomplete teardown, explicit
four-per-host geometry and unchanged strict default, public
report CLI failures, and an actual pidfd-bound deadline against an owned sleeping
process. The real two-node GPU run remains a separate required acceptance proof.

The interface uses the PyTorch 2.7 distributed APIs documented at
https://docs.pytorch.org/docs/2.7/distributed.html . The CPU tests do not emulate
NCCL or stand in for a live run of either supported geometry.
