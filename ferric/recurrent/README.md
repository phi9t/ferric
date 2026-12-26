# Native recurrent MoE parity experiment

Two ranks each process one sequence of four tokens. The first sequence
contributes three labels and the second contributes four. Each valid token
visits the same causal self-attention and top-1 expert parameters twice.
There is a single 124-element parameter vector in row-major projection order
Q, K, V, O, router, expert 0, expert 1, classifier. The width is four, the
router has two outputs and the classifier has five.

Each visit normalizes the input by its RMS, computes single-head causal
attention, and adds the projected attention result to the residual. A second
RMS normalization feeds both the router and selected tanh expert. During
backpropagation the selected gate's probability has a gradient. The discrete
selection has none. Both visits accumulate into the same parameter gradients.
The optimizer divides the aggregated gradient by the seven valid labels and
applies one simultaneous SGD update with learning rate 1/16.

## Build and check the CPU reference

From this directory on Linux with a C++17 compiler, run

```sh
work=$(mktemp -d)
g++ -std=c++17 -O2 -ffp-contract=off main.cpp -ldl -o "$work/ferric_moe"
for rank in 0 1; do
  "$work/ferric_moe" --cpu "$rank" > "$work/cpu-$rank.json"
done
uv run --no-project --python 3.12 verify.py cpu "$work/cpu-0.json" "$work/cpu-1.json"
```

Each CPU invocation simulates the two ranks and reports the requested rank.
The independent test uses only Python's standard library and a serial FP64
forward pass. It checks routes and central differences for every coordinate
at all three steps, reducing the perturbation if it changes a route. The
absolute tolerance is 2e-6. Both CPU and GPU reports include pre-update global
mean loss and gradient, post-update weights and the local routing decisions.

## Run two GPU ranks

Build a device image for the actual GPU architecture. NVRTC 12 and its
builtins must be on the dynamic loader path during compilation. The compiled
image can be transferred to a machine with the corresponding architecture
and a compatible driver. A GPU is unnecessary during compilation.

```sh
sm=90  # H100. Use 80 for A100.
"$work/ferric_moe" --compile kernels.cuh "$sm" "$work/step.cubin"
```

The runtime requires the NVIDIA driver and a shared library selected by
`MOE_COLLECTOR`. Its C interface has three synchronous calls returning
zero on success.

```cpp
int moe_open(int rank, int device, const char* rendezvous_path);
int moe_sum(int step, void* input, void* output);
int moe_close();
```

The two processes must use distinct devices and a fresh shared rendezvous
path. Each call to `moe_sum` performs one sum across two ranks over 126
contiguous FP32 elements in device memory. The first two contain the local
loss sum and label count. The other 124 hold the unnormalized gradient. The
result occupies a separate device buffer. The collector uses the CUDA 12
runtime and stock NCCL 2 shared libraries. Use `MOE_CUDART` and `MOE_NCCL`
to select explicit paths if they are outside the dynamic loader search path.

```sh
: "${MOE_COLLECTOR:?set the shared collector path}"
export MOE_COLLECTOR MOE_RENDEZVOUS="$work/unique-id"
export MOE_TRAINER=ferric MOE_RUN="${work##*/}"
for rank in 0 1; do
  MOE_RANK=$rank MOE_DEVICE=$rank timeout 75s "$work/ferric_moe" --gpu "$work/step.cubin" \
    > "$work/cuda-$rank.json" &
  pid[$rank]=$!
done
wait "${pid[0]}" && wait "${pid[1]}" &&
uv run --no-project --python 3.12 verify.py cuda "$work/cuda-0.json" "$work/cuda-1.json"
```

The Bash example assumes the same two GPUs are visible to both processes.
With one GPU exposed to each process separately, set its local ordinal to 0.
The accelerator path retains all parameters, activations and gradients on
device across steps. Only the per-step report is copied back to the host.

Each GPU step includes six named CUDA event intervals in submission order.
Forward and backward events have a visit number. Cross-entropy and SGD have
visit -1. Event intervals bracket launches on the default stream and can
include scheduling delay. They exclude the separate collective. This tiny
implementation uses one thread for each forward or backward kernel and one
thread per parameter for SGD. It targets numerical and sequencing checks.
Its timings should never calibrate production GEMM throughput.
