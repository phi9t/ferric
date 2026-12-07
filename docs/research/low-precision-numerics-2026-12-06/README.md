# Low-precision numerical research — 2026-12-06

Scope: exploratory literature mining and bounded numerical experiments, not a production precision recipe or convergence claim.

## Environment and method
- **H100:** PyTorch 2.7.1+cu118 (CUDA 11.8).
- **B200:** PyTorch 2.14.0 (CUDA 13).
- Four experiment suites were run (`model-numerics-v1`, `optimization-v1`, `checkpoint-v2`, `gradient-v1`). The gradient suite completed on H100 only; the other three suites completed on both GPUs.
- Pinned fixture manifests live under `fixtures/qwen3/manifest.json` and `fixtures/olmicro/manifest.json` with exact Hugging Face revisions, source URLs, byte ranges, tensor shapes, and SHA-256 digests.
- Native NVFP4 on B200 uses `torch._scaled_mm`; simulated paths use quantize/dequantize with FP32 arithmetic. Host software stacks differ between the two GPUs. References use FP64 arithmetic on published BF16 weights where applicable.

## Primary source pointers
- DeepSeek V3: https://arxiv.org/abs/2412.19437 (FP8 accumulation, fine-grained scaling, appendix B.2 Dgrad)
- Kimi K2: https://arxiv.org/abs/2507.20534 (QK-Clip, Muon)
- Gemma 3: https://arxiv.org/abs/2503.19786 (QAT)
- Qwen3: https://arxiv.org/abs/2505.09388 (QK normalization)
- Olmicro: https://huggingface.co/allenai/olmicro-275m-base
- NVFP4 pretraining: https://arxiv.org/abs/2509.25149
- Quartet II: https://arxiv.org/abs/2601.22813
- Full-Stack FP4: https://arxiv.org/abs/2607.04422
- NVFP4 training ablations: https://arxiv.org/abs/2610.24343

## Findings
- Native exact E4M3 K=32768 accumulation relative L2: H100 fast .00474870, precise .00012704; B200 fast 7.99e-8. Coherent tail stress loses 510 on H100 fast, zero B200; not isolated hardware causality.
- Synthetic top8/256 routing on 1024 held-out tokens: FP4 set mismatch 84.57%; exact reranking 24 candidates 0.39%; 32 candidates zero observed. Uses precomputed reference scores, no measured sparse-kernel speedup. FP8 16 candidates zero observed.
- Tied-weight 32-pass loop: FP4 nearest 25.76% relative error; independently resampled SR 17.49%, versus 8.38% and 12.00% at pass one. Synthetic looped-weight benchmark, not a trained looped model.
- AdamW fixed-gradient replay: FP32 states/params trajectory relative error 2.47e-6; BF16 states/FP32 params .01343; FP32 states/BF16 params .99487; BF16 params with FP32 residual feedback .00299. Naive FP16/FP8/FP4 moments catastrophic under stress.
- Policy KL on synthetic logits: BF16 9.85e-6; FP8 .001658; FP4 .017059 nats/token; 21.58% of FP4 sampled token ratios outside [.8,1.2]. Not an actual policy rollout.
- Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`: first full block, 2x64 synthetic token IDs, 18 tensors (38,277,632 bytes). H100 FP32/BF16/FP8/FP4 output errors 6.79e-7/.003992/.049141/.215643; native B200 FP4 .215643. V and O largest isolated projection effects. 256x injected token-gradient outliers: tensorwise FP8 5.996% zeros vs tokenwise .231%; weak-token mean projection p95 error .03183 vs .02750.
- Olmicro-275M-base revision `04437a6ce781aa9fbd3063f74d372cf7e1999c06`: 28 tensors (22,993,184 bytes), recurrence core, 1024 synthetic tokens. 26.56% of decay coefficients rounded to 1 in BF16, 13.79% FP16. BF16 linear/log/complement decay storage decoded FP32: output relative error .0153900/.00011350/.00021346; B200 independently reproduces. BF16 state casts every 1/16/128/1024: relative output error .014436/.003083/.000790/.000103. Native B200 FP4 projections relative recurrence output error .057569, terminal state .096150.
- Hadamard rotation worsens this synthetic sparse-outlier distribution; conditional transforms merit study. Rounding and scaling geometry must be evaluated against downstream metrics, not just tensor reconstruction.

## Next falsifiable hypotheses
1. Allocate precision using downstream sensitivity and margins (router/indexer candidate recall, measured rerank latency).
2. Preserve recurrent decay coordinate/time constant and state update resolution; compare per-head precision budgets on actual long-context traces and checkpoint ladder.
3. Quantization error correlation in repeated-weight loops; compare fixed quantization vs stochastic or alternating representations at equal cost.
4. Contract-axis-specific Fprop/Dgrad/Wgrad scaling; validate actual token gradients and long-horizon training on Olmicro intermediate checkpoints.
5. Match trainer/rollout forward precision and measure policy KL and clipping artifacts on actual prompts.

## Limits
No full-model language task evaluation, long training convergence, multi-node tests, or speedup claims. No claim of priority or novelty.
