# Native full Muse primary text decoder
Independent C++/CUDA complete 52-layer decoder, BF16 resident and strict FP32
materialized compute/gradients. Full A100 random-initialization causal-LM SGD
training on changing generated arithmetic token batches and checkpoint replay
was qualified; longer 1024-target partial FFN tape retention was numerically
checked and measured separately. The host budget test enforces exact capacity
bounds. Not a convergence or multimodal run. TF32 variants that violated the
gradient/state or loss gates remain rejected. Python scripts supply fixtures
and independent numerical oracles, not the training runtime.
