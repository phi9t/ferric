"""Validate all final rank records without importing Torch."""

import argparse
import json
import sys
from pathlib import Path

_SELF_DIR = str(Path(__file__).resolve().parent)
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)

from contract import DEFAULT_GPUS_PER_NODE, source_identity, validate_results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--expected-nodes", required=True, type=Path)
    parser.add_argument("--rank-dir", action="append", required=True, type=Path)
    parser.add_argument("--expected-network")
    parser.add_argument(
        "--gpus-per-node", type=int, choices=(4, 8), default=DEFAULT_GPUS_PER_NODE
    )
    args = parser.parse_args()
    try:
        records = []
        for directory in args.rank_dir:
            if not directory.is_dir():
                raise ValueError(f"rank directory is missing: {directory}")
            records.extend(
                json.loads(path.read_text())
                for path in sorted(directory.glob("rank-*.json"))
            )
        result = validate_results(
            records,
            run_id=args.run_id,
            source_sha256=source_identity(),
            expected_nodes=json.loads(args.expected_nodes.read_text()),
            expected_network=args.expected_network,
            gpus_per_node=args.gpus_per_node,
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(
            json.dumps(
                {
                    "schema": "ferric.nccl-acceptance/v1",
                    "status": "failed",
                    "run_id": args.run_id,
                    "gpus_per_node": args.gpus_per_node,
                    "error": str(error),
                }
            )
        )
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
