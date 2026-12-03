"""Exercise the public Ferric CLI. Run: python3 ferric_cli_test.py /path/to/ferric."""

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def call(binary, command, *, error=None, **flags):
    args = [str(binary), command]
    for name, value in flags.items():
        args.extend(("--" + name.replace("_", "-"), str(value)))
    process = subprocess.run(args, capture_output=True, text=True, check=False)
    if error is not None:
        assert process.returncode == 2 and error in process.stderr, (args, process)
        assert not process.stdout.strip(), (args, process.stdout)
        return
    assert process.returncode == 0, (args, process.stderr)
    result = json.loads(process.stdout)
    assert result["command"] == command, result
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


def reward_from_generation(binary, model, cases):
    # For a one-token exact-match reward, E[R] is p(answer | prompt). Obtain
    # that probability through the generation entry point, independently of
    # the evaluator. Trying seeds locates the answer; its logprob is exact.
    probabilities = []
    for prompt, answer in cases:
        for seed in range(128):
            row = call(binary, "generate", model=model, prompt=prompt.replace(" ", ","),
                       tokens=1, seed=seed)
            if row["completion"] == [answer]:
                probabilities.append(math.exp(row["logprobs"][0]))
                break
        else:
            raise AssertionError(f"answer {answer} was never sampled for {prompt}")
    return sum(probabilities) / len(cases)


def write_rewards(path, cases):
    path.write_text("".join(f"{prompt} | {answer}\n" for prompt, answer in cases), encoding="utf-8")


def test_workflow(binary, tmp):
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
    pretrain = call(binary, "pretrain", **settings, out=base, steps=5, seed=42)
    call(binary, "pretrain", **settings, out=split, steps=2, seed=42)
    call(binary, "pretrain", **settings, model=split, out=split, steps=3)
    assert pretrain["train_nll_after"] < pretrain["train_nll_before"], pretrain
    pre_state = compare_checkpoints(base, split, expected_version=5)
    assert pre_state["rng_state"] == 42, pre_state

    full = tmp / "reinforced.st"
    settings = dict(data=train, eval=evaluation, group_size=12, lr=0.06)
    rl = call(binary, "rl", **settings, model=base, out=full, steps=10)
    first = call(binary, "rl", **settings, model=split, out=split, steps=4)
    last = call(binary, "rl", **settings, model=split, out=split, steps=6)
    assert rl["reward_split"] == "eval" and rl["groups_with_reward_variation"] > 0, rl
    assert 0 <= rl["max_replay_logp_error"] <= 1e-4, rl
    assert first["expected_reward_after"] == last["expected_reward_before"], (first, last)
    assert last["expected_reward_after"] == rl["expected_reward_after"], (last, rl)
    rl_state = compare_checkpoints(full, split, expected_version=15)
    assert rl_state["rng_state"] != pre_state["rng_state"], (rl_state, pre_state)

    before = reward_from_generation(binary, base, eval_cases)
    after = reward_from_generation(binary, full, eval_cases)
    assert math.isclose(before, rl["expected_reward_before"], abs_tol=1e-6), (before, rl)
    assert math.isclose(after, rl["expected_reward_after"], abs_tol=1e-6), (after, rl)
    assert after > before + 0.02, (before, after)

    sampling = dict(prompt="8,4", tokens=6, seed=4721)
    output = call(binary, "generate", model=full, **sampling)
    assert output == call(binary, "generate", model=full, **sampling)
    assert output == call(binary, "generate", model=split, **sampling)
    assert output["prompt"] == [8, 4] and output["policy_version"] == 15, output
    assert output["termination"] == "Length" and len(output["completion"]) == 6, output
    assert len(output["logprobs"]) == 6 and all(math.isfinite(x) for x in output["logprobs"]), output
    eos = output["completion"][0]
    stopped = call(binary, "generate", model=full, **sampling, eos=eos)
    assert stopped["termination"] == "Eos" and stopped["completion"] == [eos], stopped
    assert stopped["logprobs"] == output["logprobs"][:1], stopped

    # Multi-token actions use a terminal reward and dense replay of the sampled suffix.
    multi = tmp / "multi.txt"
    multi.write_text("8 4 | 7 4\n", encoding="utf-8")
    multi_run = call(binary, "rl", model=full, out=tmp / "multi.st", data=multi,
                     steps=2, group_size=4, lr=0.04)
    assert 0 <= multi_run["expected_reward_before"] <= 1 and multi_run["max_replay_logp_error"] <= 1e-4

    # A malformed later row must never destroy a valid in-place input checkpoint.
    original = split.read_bytes()
    malformed = tmp / "invalid.txt"
    malformed.write_text("0 4 | 7\n8 4 | 99\n", encoding="utf-8")
    call(binary, "rl", model=split, out=split, data=malformed, steps=2, error="invalid token")
    assert split.read_bytes() == original
    malformed.write_text("0 4 7\n99 4 7\n", encoding="utf-8")
    call(binary, "pretrain", model=split, out=split, data=malformed, steps=2, error="invalid token")
    assert split.read_bytes() == original
    print(f"PASS held-out expected reward {before:.6f} -> {after:.6f}, "
          f"pretrain NLL {pretrain['train_nll_before']:.6f} -> {pretrain['train_nll_after']:.6f}, "
          "bitwise pretrain and RLOO resume")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="compiled Ferric CLI executable")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TEST_TMPDIR")) as directory:
        test_workflow(args.binary.resolve(strict=True), Path(directory))
