"""Evaluate independent token rows on local NUMA nodes, one model per node."""
import argparse
import contextlib
import collections
import concurrent.futures
import json
import math
import pathlib
import subprocess
import tempfile


def evaluate(args, node, path):
    command = ["numactl", f"--cpunodebind={node}", f"--membind={node}",
               args.ferric, "eval", "--device", "cpu", "--model", args.model,
               "--window", str(args.window), "--data", str(path)]
    return json.loads(subprocess.check_output(command, text=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ferric", default="ferric")
    parser.add_argument("--nodes", type=int, nargs="+", required=True)
    parser.add_argument("--data", required=True, type=pathlib.Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--window", type=int, default=128)
    args = parser.parse_args()
    nodes = args.nodes
    if min(nodes) < 0 or len(set(nodes)) != len(nodes):
        parser.error("NUMA nodes must be distinct and nonnegative")
    with tempfile.TemporaryDirectory() as tmp:
        paths = [pathlib.Path(tmp) / str(node) for node in nodes]
        costs = [0] * len(nodes)
        with contextlib.ExitStack() as stack:
            files = [stack.enter_context(path.open("w")) for path in paths]
            with args.data.open() as data:
                for line in data:
                    size = len(line.split())
                    if size:
                        i = min(range(len(nodes)), key=costs.__getitem__)
                        files[i].write(line)
                        costs[i] += size * size
        if not any(costs):
            parser.error("empty dataset")
        with concurrent.futures.ThreadPoolExecutor(len(nodes)) as pool:
            jobs = [pool.submit(evaluate, args, node, path)
                    for node, path, cost in zip(nodes, paths, costs) if cost]
            results = [job.result() for job in jobs]
    # Merge by valid target count. Include between-shard variance.
    count = sum(r["tokens"] for r in results)
    def average(key):
        return math.fsum(r["tokens"] * r[key] for r in results) / count
    mean = average("mean_nll")
    m2 = math.fsum(r["m2"] + r["tokens"] * (r["mean_nll"] - mean)**2 for r in results)
    hist = collections.Counter()
    for r in results:
        hist.update(r["target_counts"])
    if sum(hist.values()) != count:
        raise ValueError("inconsistent target count")
    print(json.dumps(dict(command="eval", device="cpu", rows=sum(r["rows"] for r in results),
                          tokens=count, mean_nll=mean, m2=m2, target_counts=hist,
                          window=args.window, mean_rolling_max_nll=average("mean_rolling_max_nll"))))


if __name__ == "__main__":
    main()
