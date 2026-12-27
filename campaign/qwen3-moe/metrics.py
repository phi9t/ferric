"""Bind native measurements to the exact model and input case."""
import json
import math
from pathlib import Path
from statistics import mean
import sys

from contract_moe import FULL, read_case


def summarize(case,output):
    shape, _, meta=read_case(case)
    run=json.loads((output/"run.json").read_text())
    steps=[json.loads(s) for s in (output/"steps.jsonl").read_text().splitlines()]
    assert len(steps)==meta["steps"] and run["next_step_bitwise"]
    assert run["params"]==sum(math.prod(s) for s in shape.layout().values())
    for i,s in enumerate(steps):
        assert s["step"]==i and all(math.isfinite(s[k]) for k in ("loss","ms","grad_norm"))
        assert s["ms"]>0 and s["changed"]>0 and s["grad_norm"]>0
        assert len(s["routing"])==shape.layers
    assert (output/"checkpoint"/"case.json").read_bytes()==(case/"case.json").read_bytes()
    assert run["eval_before"]==run["eval_after"]
    ms=mean(s["ms"] for s in steps[2:])
    flop=shape.useful_flops(meta["tokens"])
    device=run["gpu"]
    peak=2250 if device=="NVIDIA B200" else (312 if "A100" in device else None)
    return dict(**meta,device=device,backend="Ferric C++/CUDA",parameters=run["params"],
                full_model=shape==FULL,model_flops_per_update=flop,
                mean_warm_ms=ms,steady_tokens_s=1000*meta["tokens"]/ms,
                steady_mfu=None if not peak else 100*flop/(ms*1e9*peak),
                train_wall_seconds=run["train_ms"]/1000,checkpoint_seconds=run["checkpoint_ms"]/1000,
                checkpoint_verification_seconds=run["next_step_verification_ms"]/1000,
                goodput_tokens_s=1000*meta["steps"]*meta["tokens"]/run["train_ms"],
                first_loss=steps[0]["loss"],last_loss=steps[-1]["loss"],
                next_step_bitwise=True,allocated_bytes=run["allocated_bytes"],
                runtime=run["version"],cublas=run["cublas"],
                gradient_workspace_bytes=run["gradient_workspace_bytes"])


if __name__=="__main__":
    print(json.dumps(summarize(*(Path(p) for p in sys.argv[1:])),allow_nan=False))
