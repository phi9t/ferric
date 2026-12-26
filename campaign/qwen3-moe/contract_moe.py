"""Shared model shape, input and checkpoint format for the Qwen3 MoE workers."""
import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np

from contract import bf, make_examples


@dataclass(frozen=True)
class Shape:
    h: int = 2048
    f: int = 768
    q: int = 32
    k: int = 4
    d: int = 128
    layers: int = 48
    experts: int = 128
    topk: int = 8
    vocab: int = 151936
    theta: float = 1e6
    eps: float = 1e-6

    def bank(self):
        return dict(norm1=(self.h,), q=(self.q*self.d, self.h),
                    k=(self.k*self.d, self.h), v=(self.k*self.d, self.h),
                    qnorm=(self.d,), knorm=(self.d,), o=(self.h, self.q*self.d),
                    norm2=(self.h,), router=(self.experts, self.h),
                    gate_up=(self.experts, 2*self.f, self.h),
                    down=(self.experts, self.h, self.f))

    def layout(self):
        result = {"emb": (self.vocab, self.h)}
        result.update({f"{i}.{k}": s for i in range(self.layers) for k, s in self.bank().items()})
        result.update(norm=(self.h,), head=(self.vocab, self.h))
        return result

    def useful_flops(self, tokens):
        dense = 2*self.h*self.d*(self.q+self.k) + self.h*self.experts
        routed = 3*self.h*self.f*self.topk
        return (6*tokens*(self.layers*(dense+routed) + self.vocab*self.h)
                + 6*tokens*(tokens+1)*self.q*self.d*self.layers)


FULL = Shape()
DEV = Shape(64, 64, 4, 2, 32, 2, 8, 2, 1024)


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_case(path):
    meta = json.loads((path/"case.json").read_text())
    cfg = Shape(**meta["shape"])
    rows = np.load(path/"ids.npy", allow_pickle=False)
    if (cfg not in (DEV, FULL) or rows.dtype != np.dtype("<i4") or rows.ndim != 2
        or rows.shape[0] != meta["steps"]+1 or rows.shape[1] != meta["tokens"]+1
        or rows.min() < 0 or rows.max() >= cfg.vocab
        or len({row.tobytes() for row in rows}) != len(rows)
        or hashlib.sha256(rows.tobytes()).hexdigest() != meta["ids_sha256"]
        or not math.isfinite(meta["lr"]) or meta["lr"] <= 0):
        raise ValueError("Invalid MoE case")
    return cfg, rows, meta


def leaf_bits(file, cfg):
    size = sum(math.prod(s) for s in cfg.layout().values())
    if file.stat().st_size != size*2:
        raise ValueError("Wrong checkpoint length")
    with file.open("rb") as stream:
        for name, dims in cfg.layout().items():
            yield name, np.fromfile(stream, dtype="<u2", count=math.prod(dims)).reshape(dims)


def fingerprint(bits):
    return hashlib.sha256(memoryview(np.ascontiguousarray(bits)).cast("B")).hexdigest()


def save_checkpoint(output, cfg, arrays, cursor, meta):
    stage = output.with_name(output.name+".partial")
    if output.exists():
        raise FileExistsError(output)
    stage.mkdir()
    expected = cfg.layout()
    hashes = {}
    with (stage/"weights.bin").open("xb") as stream:
        for name, values in arrays:
            if values.shape != expected[name] or values.dtype != np.dtype("<u2"):
                raise ValueError(name)
            if name in hashes:
                raise ValueError("Duplicate leaf")
            hashes[name] = fingerprint(values)
            values.tofile(stream)
        stream.flush()
        os.fsync(stream.fileno())
    if tuple(expected) != tuple(hashes):
        raise ValueError("Checkpoint order or coverage mismatch")
    write_json(stage/"manifest.json", dict(case=meta, cursor=cursor, tensors=hashes))
    stage.rename(output)
    return hashes


def verify_manifest(path, cursor, meta):
    record = json.loads((path/"manifest.json").read_text())
    if record["cursor"] != cursor or record["case"] != meta:
        raise ValueError("Checkpoint identity mismatch")
    return record["tensors"]


def make_case(out, cfg, tokens, steps, tokenizer, seed):
    out.mkdir()
    total = (tokens+1)*(steps+1)
    ids, encoding = make_examples(total, tokenizer)
    rows = np.asarray(ids, dtype="<i4").reshape(steps+1, tokens+1)
    np.save(out/"ids.npy", rows, allow_pickle=False)
    meta = dict(shape=asdict(cfg), steps=steps, tokens=tokens, lr=.001, seed=seed,
                model="Qwen/Qwen3-30B-A3B" if cfg == FULL else "two-layer development MoE",
                corpus="generated arithmetic", encoding=encoding,
                initialization="PCG64 normal quantiles, standard deviation 0.02, BF16",
                ids_sha256=hashlib.sha256(rows.tobytes()).hexdigest())
    write_json(out/"case.json",meta)
    read_case(out)
    normal = NormalDist(0,.02)
    lut = bf([normal.inv_cdf((i+.5)/65536) for i in range(65536)])
    rng = np.random.default_rng(seed)
    with (out/"init.bin").open("xb") as stream:
        for dims in cfg.layout().values():
            if len(dims)==1:
                np.full(dims, 16256, dtype="<u2").tofile(stream)
            else:
                n = math.prod(dims)
                for start in range(0,n,1<<22):
                    count = min(n-start,1<<22)
                    lut[rng.integers(0,65536,count,dtype=np.uint16)].tofile(stream)
        stream.flush()
        os.fsync(stream.fileno())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--dev",action="store_true")
    parser.add_argument("--steps",type=int,default=10)
    parser.add_argument("--tokens",type=int,default=512)
    parser.add_argument("--tokenizer",type=Path)
    parser.add_argument("--seed",type=int,default=321147)
    args=parser.parse_args()
    if args.steps<3 or args.tokens<=1 or args.tokens>40960:
        parser.error("Require at least three updates, with 2 to 40960 tokens per sequence")
    make_case(args.out, DEV if args.dev else FULL, args.tokens, args.steps, args.tokenizer, args.seed)
