"""Check two saved rank reports against an independent, serial FP64 objective."""

import argparse
import json
import math
from pathlib import Path


def project(x, w, offset, columns=4):
    return [
        math.fsum(x[i] * w[offset + columns * i + j] for i in range(4))
        for j in range(columns)
    ]


def rms(x):
    norm = math.sqrt(math.fsum(t * t for t in x) / 4 + 1e-5)
    return [t / norm for t in x]


def probabilities(scores):
    peak = max(scores)
    numerators = [math.exp(value - peak) for value in scores]
    denom = math.fsum(numerators)
    return [p / denom for p in numerators]


def objective(w):
    losses, paths = [], []
    for rank in range(2):
        paths.append([])
        x = [
            [(((i * 4 + j + rank * 16) * 7 + 2) % 23 - 11) / 8 for j in range(4)]
            for i in range(4)
        ]
        for _ in range(2):
            routes, after = [], []
            paths[rank].append(routes)
            a = [rms(row) for row in x]
            keys = [project(row, w, 16) for row in a]
            values = [project(row, w, 32) for row in a]
            for i, row in enumerate(x):
                q = project(a[i], w, 0)
                p = probabilities(
                    [
                        math.fsum(u * v for u, v in zip(q, k, strict=True)) / 2
                        for k in keys[: i + 1]
                    ]
                )
                context = [math.fsum(v * values[j][c] for j, v in enumerate(p)) for c in range(4)]
                h = [a + b for a, b in zip(row, project(context, w, 48), strict=True)]
                z = rms(h)
                gates = probabilities(project(z, w, 64, 2))
                expert = int(gates[1] > gates[0])
                routes.append(expert)
                delta = project(z, w, 72 + 16 * expert)
                after.append(
                    [u + gates[expert] * math.tanh(v) for u, v in zip(h, delta, strict=True)]
                )
            x = after
        for i, row in enumerate(x[: 3 + rank]):
            p = probabilities(project(row, w, 104, 5))
            losses.append(-math.log(p[(i + 2 * rank + 1) % 5]))
    return math.fsum(losses) / len(losses), paths


def difference(w, index, paths):
    # Differentiate only inside one routing region. Never cross a discrete boundary.
    for h in (1e-5, 1e-6, 1e-7, 1e-8):
        plus, minus = w.copy(), w.copy()
        plus[index] += h
        minus[index] -= h
        a, left = objective(plus)
        b, right = objective(minus)
        if left == right == paths:
            return (a - b) / (2 * h)
    raise ValueError(f"unstable route near coordinate {index}")


def check(reports, device):
    for rank, record in enumerate(reports):
        if (record["trainer"], record["backend"], record["rank"], record["device"]) != (
            "ferric", "native", rank, device
        ) or len(record["steps"]) != 3:
            raise ValueError(f"incorrect rank {rank} identity or history")
    w = [((17 * i + 3) % 37 - 18) / 64 for i in range(124)]
    maxima = dict.fromkeys(("loss", "grad", "weight"), 0.0)
    expected_spans = [
        ("moe_forward", 0), ("moe_forward", 1), ("moe_cross_entropy", -1),
        ("moe_backward", 1), ("moe_backward", 0), ("moe_sgd", -1),
    ]
    for step in range(3):
        loss, paths = objective(w)
        grad = [difference(w, i, paths) for i in range(124)]
        w = [u - v / 16 for u, v in zip(w, grad, strict=True)]
        for rank, record in enumerate(reports):
            s = record["steps"][step]
            if s["routes"] != paths[rank]:
                raise ValueError(f"rank {rank} step {step} changed expert assignments")
            if device == "cuda":
                spans = s["cuda"]
                if [(e["name"], e["visit"]) for e in spans] != expected_spans:
                    raise ValueError("incomplete device event sequence")
                if any(not math.isfinite(e["duration_us"]) or e["duration_us"] < 0 for e in spans):
                    raise ValueError("invalid device duration")
            elif "cuda" in s:
                raise ValueError("CPU record has GPU timings")
            for key, expected in (("loss", [loss]), ("grad", grad), ("weight", w)):
                actual = [s[key]] if key == "loss" else s[key]
                for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                    if type(a) not in (int, float) or not math.isfinite(a) or abs(a - b) > 2e-6:
                        raise ValueError(f"rank {rank} step {step} {key}[{i}] got {a}, expected {b}")
                    maxima[key] = max(maxima[key], abs(a - b))
    return maxima


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("reports", type=Path, nargs=2, metavar="RANK_JSON")
    args = parser.parse_args()
    print(json.dumps(check([json.loads(f.read_text()) for f in args.reports], args.device)))
