# Controlled reference run 001

One H100 80 GB, PyTorch 2.7.1+cu128, seed 123, 460,326 parameters.
256 optimizer updates (128 offline geometry, 128 mixed offline/rolling
with frozen stem and readout). Four 8x8 observation grids, batch 6,
two-view causal chunks; eight separately seeded evaluation batches.
All metrics are from the same held-out generated distribution.

| Evaluation | Combined loss | Depth MAE | Relative translation RMSE |
|---|---:|---:|---:|
| Initial | 4.076309 | 2.163794 | 0.229777 |
| Offline after geometry | 0.012683 | 0.074432 | 0.048391 |
| Rolling before adaptation | 0.012613 | 0.073840 | 0.048257 |
| Offline after adaptation | 0.009307 | 0.061475 | 0.042123 |
| Rolling after adaptation | 0.009273 | 0.061367 | 0.041984 |

Offline permutation equivariance maximum absolute difference: 4.7684e-7.
GPU experiment elapsed time: 7.592 seconds (does not include setup).
Exited successfully; geometry improvement and equivariance assertions passed.

Interpretation: this establishes executable geometry learning and rolling
memory readout compatibility on a small translation-only proxy. It does
not establish that frozen-readout adaptation is better than an equal-compute
control, or that the full Memor architecture is reproduced. Real multiview
perspective data, rotations, independently evaluated baseline, sparse
attention, and longer context are the next gates.

Runtime: use a locked UV environment with compatible CUDA drivers, C++
standard runtime and libgcc. In network-constrained containers, stage the
locked environment with the authorized package mirror or verified wheels
and rebind its interpreter, then run UV offline.
