# Spatial memory controlled reproduction
An independent orthographic procedural multi-view proxy inspired by Keetha et al.,
*Memor: Scaling Flexible Memory Decoding for Spatial Intelligence* (2026),
https://facebookresearch.github.io/memor/. No upstream code, weights or data are copied.

The experiment tests alternating local/global attention, final-layer rolling
history, query-based geometry/translation readout, and frozen-readout adaptation.
The seed fixes training samples; evaluation uses a separate generator seed.
This is not full perspective reconstruction, SE(3), MoBA, metric-scale learning,
DINO initialization, or downstream-transfer replication.

Run: `uv sync --locked --python 3.12.12 && uv run --locked python experiment.py --device cuda`.
Use --device cpu for a small smoke check. The program prints JSON results.
