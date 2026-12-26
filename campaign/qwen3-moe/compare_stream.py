"""Gate layerwise SGD against resident gradients on the same device and case."""
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    report = json.loads((path / "run.json").read_text())
    rows = [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]
    case = json.loads((path / "checkpoint/case.json").read_text())
    assert len(rows) == case["steps"] and [row["step"] for row in rows] == list(range(len(rows)))
    assert report["next_step_bitwise"]
    checkpoint = path / "checkpoint/weights.bin"
    assert checkpoint.stat().st_size == 2 * report["params"]
    with checkpoint.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return report, [row["loss"] for row in rows], case, digest


if __name__ == "__main__":
    control, candidate = (read(Path(side)) for side in sys.argv[1:])
    a, aloss, acase, adigest = control
    b, bloss, bcase, bdigest = candidate
    assert all(a[key] == b[key] for key in ("version", "gpu", "cublas", "params"))
    assert acase == bcase and not a["layerwise"] and b["layerwise"]
    assert a["gradient_workspace_bytes"] > b["gradient_workspace_bytes"] > 0
    assert aloss == bloss and adigest == bdigest
    print(json.dumps(dict(exact_loss_weights=True, exact_independent_replay=True,
                          saved_workspace_bytes=a["gradient_workspace_bytes"]-b["gradient_workspace_bytes"],
                          development_profile=acase["model"]=="two-layer development MoE",
                          gradient_equivalence_verified=False)))
