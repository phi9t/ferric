"""Translate the shared MoE case into the native driver's binary launch format."""
import sys
from pathlib import Path

from contract_moe import read_case

if __name__=="__main__":
    path=Path(sys.argv[1])
    cfg, ids, meta=read_case(path)
    spec=(meta["tokens"],cfg.h,cfg.f,cfg.layers,cfg.q,cfg.k,cfg.d,cfg.vocab,
          cfg.experts,cfg.topk,meta["steps"],2,meta["lr"])
    (path/"spec.txt").write_text(" ".join(map(str,spec))+"\n")
    ids.tofile(path/"ids.bin")
