"""Exercise the public Ferric CLI. Run: python3 ferric_cli_test.py /path/to/ferric."""

import argparse
import json
from functools import partial
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def call(binary, command, *, device="cpu", env=None, error=None, **flags):
    args = [str(binary), command, "--device", device]
    for name, value in flags.items():
        args.extend(("--" + name.replace("_", "-"), str(value)))
    process = subprocess.run(args, capture_output=True, text=True, check=False, env=env)
    if error is not None:
        assert process.returncode == 2 and error in process.stderr, (args, process)
        assert not process.stdout.strip(), (args, process.stdout)
        return
    assert process.returncode == 0, (args, process.stderr)
    result = json.loads(process.stdout)
    assert result["command"] == command and result["device"] == device, result
    return result


def read_checkpoint(path):
    raw = path.read_bytes()
    size = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8 : 8 + size])
    payload = memoryview(raw)[8 + size :]
    metadata = header.pop("__metadata__")
    tensors = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        assert 0 <= start <= end <= len(payload), name
        assert entry["dtype"] == "F32" and end - start == math.prod(entry["shape"]) * 4, name
        tensors[name] = (entry["dtype"], entry["shape"], payload[start:end])
    return metadata, tensors


def compare_checkpoints(full, resumed, expected_version):
    left_meta, left = read_checkpoint(full)
    right_meta, right = read_checkpoint(resumed)
    # Safetensors permits different header key order and tensor offsets. Compare
    # each serialized training-state value and the raw bytes behind each name.
    assert left_meta == right_meta, (left_meta, right_meta)
    state = json.loads(left_meta["ferric.qwen3.sgd.v1"])
    assert state["policy_version"] == expected_version, state
    assert left and left.keys() == right.keys(), (left.keys(), right.keys())
    for name in left:
        assert left[name] == right[name], f"{full.name} differs from {resumed.name} in {name}"
    return state


def reward_from_generation(run, model, cases):
    # For a one-token exact-match reward, E[R] is p(answer | prompt). Obtain
    # that probability through the generation entry point, independently of
    # the evaluator. Trying seeds locates the answer; its logprob is exact.
    probabilities = []
    for prompt, answer in cases:
        for seed in range(128):
            row = run("generate", model=model, prompt=prompt.replace(" ", ","),
                       tokens=1, seed=seed)
            if row["completion"] == [answer]:
                probabilities.append(math.exp(row["logprobs"][0]))
                break
        else:
            raise AssertionError(f"answer {answer} was never sampled for {prompt}")
    return sum(probabilities) / len(cases)


def write_rewards(path, cases):
    path.write_text("".join(f"{prompt} | {answer}\n" for prompt, answer in cases), encoding="utf-8")


def test_workflow(binary, tmp, device="cpu"):
    run = partial(call, binary, device=device)
    corpus = tmp / "corpus.txt"
    corpus.write_text("1 4 7\n2 4 7\n3 4 7\n", encoding="utf-8")
    train_cases = [("0 4", 7), ("5 4", 7), ("6 4", 7)]
    eval_cases = [("8 4", 7), ("9 4", 7)]
    assert {p for p, _ in train_cases}.isdisjoint(p for p, _ in eval_cases)
    train, evaluation = tmp / "rewards.txt", tmp / "heldout.txt"
    write_rewards(train, train_cases)
    write_rewards(evaluation, eval_cases)

    base, split = tmp / "pretrained.st", tmp / "resumed.st"
    settings = dict(data=corpus, lr=0.04)
    pretrain = run("pretrain", **settings, out=base, steps=5, seed=42)
    run("pretrain", **settings, out=split, steps=2, seed=42)
    run("pretrain", **settings, model=split, out=split, steps=3)
    summary = run("eval", model=base, data=corpus, window=1)
    assert summary["rows"] == 3 and summary["tokens"] == 6
    assert summary["target_counts"] == {"4": 3, "7": 3}
    assert math.isclose(summary["mean_nll"], pretrain["train_nll_after"], abs_tol=1e-6)
    assert summary["mean_rolling_max_nll"] == summary["mean_nll"]
    run("eval", model=base, data=corpus, window=0, error="window must be positive")
    assert pretrain["train_nll_after"] < pretrain["train_nll_before"], pretrain
    pre_state = compare_checkpoints(base, split, expected_version=5)
    assert pre_state["rng_state"] == 42, pre_state

    full = tmp / "reinforced.st"
    settings = dict(data=train, eval=evaluation, group_size=12, lr=0.06)
    rl = run("rl", **settings, model=base, out=full, steps=10)
    first = run("rl", **settings, model=split, out=split, steps=4)
    last = run("rl", **settings, model=split, out=split, steps=6)
    assert rl["reward_split"] == "eval" and rl["groups_with_reward_variation"] > 0, rl
    assert 0 <= rl["max_replay_logp_error"] <= 1e-4, rl
    assert first["expected_reward_after"] == last["expected_reward_before"], (first, last)
    assert last["expected_reward_after"] == rl["expected_reward_after"], (last, rl)
    rl_state = compare_checkpoints(full, split, expected_version=15)
    assert rl_state["rng_state"] != pre_state["rng_state"], (rl_state, pre_state)

    before = reward_from_generation(run, base, eval_cases)
    after = reward_from_generation(run, full, eval_cases)
    assert math.isclose(before, rl["expected_reward_before"], abs_tol=1e-6), (before, rl)
    assert math.isclose(after, rl["expected_reward_after"], abs_tol=1e-6), (after, rl)
    assert after > before + 0.02, (before, after)

    sampling = dict(prompt="8,4", tokens=6, seed=4721)
    output = run("generate", model=full, **sampling)
    assert output == run("generate", model=full, **sampling)
    assert output == run("generate", model=split, **sampling)
    assert output["prompt"] == [8, 4] and output["policy_version"] == 15, output
    assert output["termination"] == "Length" and len(output["completion"]) == 6, output
    assert len(output["logprobs"]) == 6 and all(math.isfinite(x) for x in output["logprobs"]), output
    eos = output["completion"][0]
    stopped = run("generate", model=full, **sampling, eos=eos)
    assert stopped["termination"] == "Eos" and stopped["completion"] == [eos], stopped
    assert stopped["logprobs"] == output["logprobs"][:1], stopped

    # Multi-token actions use a terminal reward and dense replay of the sampled suffix.
    multi = tmp / "multi.txt"
    multi.write_text("8 4 | 7 4\n", encoding="utf-8")
    multi_run = run("rl", model=full, out=tmp / "multi.st", data=multi,
                     steps=2, group_size=4, lr=0.04)
    assert 0 <= multi_run["expected_reward_before"] <= 1 and multi_run["max_replay_logp_error"] <= 1e-4

    if device == "cuda":
        metrics = multi_run["resident_metrics"]
        phases = metrics["phases"]
        assert phases["prefill"]["tokens"] == 2 * 4 * 2, metrics
        assert phases["decode"]["tokens"] == 2 * 4, metrics
        assert phases["sampling"]["tokens"] == phases["replay_backward"]["tokens"] == 2 * 4 * 2, metrics
        for phase in phases.values():
            assert phase["kernel_launches"] > 0 and phase["seconds"] > 0, phase
        for direction in ("h2d", "d2h"):
            assert metrics["mean_" + direction + "_bytes_per_step"] > 0, metrics
            assert sum(p[direction + "_bytes"] for p in phases.values()) == metrics["training_" + direction + "_bytes"]
        assert 0 < metrics["learning_tokens_per_second"] < float("inf"), metrics
        assert metrics["peak_device_allocation_bytes"] > 0, metrics

    # A malformed later row must never destroy a valid in-place input checkpoint.
    original = split.read_bytes()
    if device == "cuda":
        run("rl", model=split, out=split, data=train, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            error="resident CUDA error")
        assert split.read_bytes() == original
    else:
        # Explicit CPU takes precedence over a configured host-GEMM library.
        generation = run("generate", model=full, **sampling,
                         env=dict(os.environ, FERRIC_GEMM_LIBRARY="/missing/ferric-cpu-selection.so"))
        assert generation == output
    malformed = tmp / "invalid.txt"
    malformed.write_text("0 4 | 7\n8 4 | 99\n", encoding="utf-8")
    run("rl", model=split, out=split, data=malformed, steps=2, error="invalid token")
    assert split.read_bytes() == original
    malformed.write_text("0 4 7\n99 4 7\n", encoding="utf-8")
    run("pretrain", model=split, out=split, data=malformed, steps=2, error="invalid token")
    assert split.read_bytes() == original
    print(f"PASS held-out expected reward {before:.6f} -> {after:.6f}, "
          f"pretrain NLL {pretrain['train_nll_before']:.6f} -> {pretrain['train_nll_after']:.6f}, "
          "bitwise pretrain and RLOO resume")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="compiled Ferric CLI executable")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TEST_TMPDIR")) as directory:
        test_workflow(args.binary.resolve(strict=True), Path(directory), args.device)
