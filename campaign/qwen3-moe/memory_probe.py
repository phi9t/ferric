"""Estimate parameter and scratch allocation from the current native design."""
import json
from contract_moe import FULL

cfg=FULL
shape=cfg.layout()
from math import prod
params=sum(prod(v) for v in shape.values())
per_layer=sum(prod(v) for v in cfg.bank().values())
scratch=max(per_layer,cfg.vocab*cfg.h+cfg.h)
assert params==30532122624
print(json.dumps(dict(integrated_B200_bytes=128747418824,
                      layerwise_gradients_bytes=2*scratch,
                      prior_gradient_bytes=2*params,
                      projected_layerwise_pool_bytes=128747418824-2*params+2*scratch+32*1024**2,
                      cue="Estimate excludes CUDA allocator, driver and cuBLAS workspace.")))
