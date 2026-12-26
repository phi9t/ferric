"""Check exact parity, alternating order and the matched throughput screen."""
import json
from pathlib import Path
from statistics import median
import sys

rows=[json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines()]
assert len(rows)==6 and [x["order"] for x in rows]==["AB","BA"]*3
assert all(x["exact_loss_state_gradient"] for x in rows)
ratios=[r["ratio"] for r in rows]
wins=sum(r>1 for r in ratios)
result=dict(median_ratio=median(ratios),wins=wins,screen=median(ratios)>=1.10 and wins>=5,
            control_ms=median(x["control_ms"] for x in rows),
            candidate_ms=median(x["candidate_ms"] for x in rows),
            control_update_ms=median(x["update_ms"][0] for x in rows),
            candidate_update_ms=median(x["update_ms"][1] for x in rows),
            candidate_fraction=median(x["candidate_fraction"] for x in rows))
print(json.dumps(result,allow_nan=False))
if not result["screen"]:
    sys.exit(3)
