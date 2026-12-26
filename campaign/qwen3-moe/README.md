# Native Qwen3-30B-A3B full-model experiment
C++/CUDA training implementation and host-side experiment/checking tools.
The layerwise gradient workspace implementation was exercised on B200 for
10 changing 512-target arithmetic updates from BF16 random initialization,
with all update loss and changed-weight counts matching a resident baseline
and an exact checkpoint/reload next-update check. It is a bounded training
experiment, not convergence. The native training program does not depend on
a Python training framework; Python scripts orchestrate and check experiments.
See the driver/testing source for build and execution parameters.
