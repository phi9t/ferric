"""Check LearningLoop and refine observations from the ordinary Ferric executable."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

GAMMA = 0x9E3779B97F4A7C15
MODULUS = 1 << 64
GROUP_SIZE = 4


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def checkpoint(path):
    """Read safetensors independently. Compare named tensor bytes despite JSON ordering."""
    data = path.read_bytes()
    header_size, = struct.unpack_from("<Q", data)
    header = json.loads(data[8:8 + header_size])
    state = json.loads(header.pop("__metadata__")["ferric.qwen3.sgd.v1"])
    payload = memoryview(data)[8 + header_size:]
    tensors = {}
    for name, meta in header.items():
        first, end = meta["data_offsets"]
        require(0 <= first <= end <= len(payload), f"invalid tensor offsets for {name}")
        require(meta["dtype"] == "F32" and (end - first) == 4 * math.prod(meta["shape"]),
                f"invalid tensor shape or dtype for {name}")
        tensors[name] = (meta["shape"], hashlib.sha256(payload[first:end]).hexdigest())
    require(tensors, "empty native checkpoint")
    return state, tensors


def execute(binary, device, cmd, **opts):
    args = [str(binary), cmd, "--device", device]
    for key, value in opts.items():
        args.extend(["--" + key.replace("_", "-"), str(value)])
    run = subprocess.run(args, capture_output=True, text=True)
    require(run.returncode == 0, f"{args[1:]} failed\n{run.stderr}")
    report = json.loads(run.stdout)
    require(report["device"] == device, "execution device differs from request")
    events = [json.loads(line) for line in run.stderr.splitlines() if line.startswith("{")]
    return report, events


def rejected_update(binary, device, src, dst, reward):
    """Start at the last u64 version and attempt to replace an existing output."""
    body = src.read_bytes()
    old_size, = struct.unpack_from("<Q", body)
    header = json.loads(body[8:8 + old_size])
    key = "ferric.qwen3.sgd.v1"
    state = json.loads(header["__metadata__"][key])
    state["policy_version"] = MODULUS - 1
    header["__metadata__"][key] = json.dumps(state)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    exhausted = src.with_name("exhausted.st")
    exhausted.write_bytes(struct.pack("<Q", len(encoded)) + encoded + body[8 + old_size:])
    original = dst.read_bytes()
    result = subprocess.run([binary, "rl", "--device", device, "--model", exhausted, "--out", dst,
                             "--data", reward, "--group-size", str(GROUP_SIZE), "--trace", "jsonl"],
                            text=True, capture_output=True)
    require(result.returncode != 0 and "version exhausted" in result.stderr,
            f"expected rejection for exhausted policy version: {result.stderr}")
    require(dst.read_bytes() == original and '"event":"update"' not in result.stderr,
            "rejected update was published")


def comparable(event):
    return {k: event[k] for k in (
        "policy_version_before", "policy_version_after", "rng_state_before",
        "rng_state_after", "trajectories", "rewards", "max_replay_logp_error",
    )}


def exercise(binary, device, directory, horizon):
    corpus = directory / "corpus"
    reward = directory / "reward"
    initial, middle, resumed, together = (directory / f"{key}.st" for key in
                                           ("initial", "middle", "resumed", "together"))
    corpus.write_text("1 2 3 2 1\n")
    pretrain, _ = execute(binary, device, "pretrain", data=corpus, out=initial, seed=42)
    start, original_weights = checkpoint(initial)
    require(start["policy_version"] == pretrain["policy_version"] == 1 and start["rng_state"] == 42,
            "pretraining boundary differs from checkpoint")
    prompt = "1,2"
    generate = {"prompt": prompt, "tokens": horizon}
    first, _ = execute(binary, device, "generate", model=initial, **generate)
    target = first["completion"]
    reward.write_text("1 2 | " + " ".join(map(str, target)) + "\n")
    workload = {"data": reward, "group_size": GROUP_SIZE, "trace": "jsonl"}
    full, two = execute(binary, device, "rl", model=initial, out=together, steps=2, **workload)
    split_events = []
    boundaries = [start]
    for src, dst in ((initial, middle), (middle, resumed)):
        report, events = execute(binary, device, "rl", model=src, out=dst, steps=1, **workload)
        require(len(events) == 1 and events[0]["event"] == "update", "expected one completed group")
        event = events[0]
        split_events.append(event)
        current, _ = checkpoint(src)
        after, _ = checkpoint(dst)
        boundaries.append(after)
        require(report["policy_version"] == after["policy_version"], "reported version differs from disk")
        trajectories = event["trajectories"]
        require(len(trajectories) == len(event["rewards"]) == GROUP_SIZE, "incomplete rollout group")
        require(math.isfinite(event["max_replay_logp_error"]) and 0 <= event["max_replay_logp_error"] <= 1e-4,
                "dense replay disagrees with cached actions")
        rng = current["rng_state"]
        require(rng == event["rng_state_before"], "rollout began at the wrong sampler state")
        for tr, observed_reward in zip(trajectories, event["rewards"]):
            standalone, _ = execute(binary, device, "generate", model=src, seed=rng, **generate)
            require(tr["prompt"] == standalone["prompt"] == [1, 2] and
                    tr["termination"] == standalone["termination"] == "Length" and
                    tr["completion"] == standalone["completion"] and len(tr["completion"]) == horizon,
                    "standalone generation and grouped rollout disagree")
            require(len(tr["behavior_logprobs"]) == len(standalone["logprobs"]) == horizon and
                    all(math.isfinite(x) and abs(x-y) <= 1e-5
                        for x,y in zip(tr["behavior_logprobs"], standalone["logprobs"])),
                    "sampled action log-probabilities differ from standalone generation")
            require(observed_reward == int(tr["completion"] == target), "exact-match reward differs")
            rng = (rng + GAMMA * len(tr["completion"])) % MODULUS
        require(rng == event["rng_state_after"] == after["rng_state"], "wrong 64-bit RNG advance")
    final_state, final_weights = checkpoint(together)
    require((final_state, final_weights) == checkpoint(resumed), "resumed checkpoint differs")
    require(original_weights != checkpoint(middle)[1], "first online update did not change any weight")
    require(full["policy_version"] == final_state["policy_version"], "incorrect final report")
    require([comparable(e) for e in two] == [comparable(e) for e in split_events],
            "uninterrupted and restarted traces differ")
    rejected_update(binary, device, initial, resumed, reward)
    return split_events, boundaries


def check(java, jar, stage, stem, config, expected, needle):
    cfg = stage / f"{stem}.cfg"
    cfg.write_text(config)
    proc = subprocess.run([java, "-Xmx512m", "-XX:+UseParallelGC", "-cp", str(jar), "tlc2.TLC",
                           "-metadir", str(stage / "states"), "-config", cfg.name, stem],
                          cwd=stage, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    require(proc.returncode == expected and needle in proc.stdout, proc.stdout)
    match = re.search(r"(\d+) states generated, (\d+) distinct states found", proc.stdout)
    require(match, proc.stdout)
    print(f"{stage.name}: TLC {proc.returncode}, {match[2]} distinct of {match[1]} generated")


def configuration(max_version, capacity, ring, draws, fault):
    return (f'CONSTANTS MaxVersion = {max_version} Capacity = {capacity} Ring = {ring}\n'
            f'          DrawCounts = {{{", ".join(map(str, draws))}}} Fault = "{fault}"\n')


def bridge(events, checkpoints):
    """Constrain the abstract actions at the observed CLI/checkpoint boundaries.

    A representative cache serves one completion prefix. Internal prefill, replay
    and validation steps are refinement witnesses, not additional runtime events.
    """
    first_rng = checkpoints[0]["rng_state"]

    def projected_rng(state):
        # Invert SplitMix's odd increment, then retain the low four bits of the
        # draw count. exercise() separately checks the exact 64-bit transition.
        return ((state - first_rng) * pow(GAMMA, -1, MODULUS)) % 16

    actions = []
    draws = set()
    for i, event in enumerate(events, start=1):
        before = event["policy_version_before"]
        after = event["policy_version_after"]
        trajectories = event["trajectories"]
        representative = trajectories[0]
        actions.append(f"Open(1) /\\ version = {before} /\\ rng = {projected_rng(event['rng_state_before'])}")
        actions.append(f"UseCache({len(representative['prompt'])})")
        actions.extend("UseCache(1)" for _ in representative["completion"][1:])
        count = sum(len(t["completion"]) for t in trajectories)
        draws.add(count)
        sources = " /\\ ".join(f"group' = <<1,{v}>>" for v in sorted({t["policy_version"] for t in trajectories}))
        actions.append(f"Sample({count}) /\\ {sources} /\\ rng' = {projected_rng(event['rng_state_after'])}")
        actions.extend(["Replay", "Validate(TRUE)", f"Commit /\\ version' = {after}"])
        saved = checkpoints[i]
        actions.append(f"Save /\\ saved' = <<{saved['policy_version']}, {projected_rng(saved['rng_state'])}>>")
        if i < len(events):
            actions.append("Restore")
    cases = "\n       [] ".join(f"pc = {i} -> ({action})" for i, action in enumerate(actions))
    n = len(actions)
    module = f"""------------------------- MODULE Observation -------------------------
EXTENDS LearningLoop
VARIABLE pc
TraceInit == InitAt({checkpoints[0]['policy_version']}, 0) /\\ pc = 0
Advance ==
    /\\ pc < {n} /\\ pc' = pc + 1
    /\\ CASE {cases}
TraceNext == Advance \\/ (pc = {n} /\\ UNCHANGED <<vars,pc>>)
TraceSpec == TraceInit /\\ [][TraceNext]_<<vars,pc>>
TraceConsumed == pc = {n} \\/ ENABLED Advance
======================================================================
"""
    cfg = configuration(checkpoints[-1]["policy_version"], 3, 16, sorted(draws), "none")
    return module, "SPECIFICATION TraceSpec\nINVARIANT TraceConsumed\nPROPERTY Safety\n" + cfg


def run(java, jar, model, binary, device):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for fault in ("none", "foreignCache", "staleCache", "foreignReplay", "staleReplay", "rng", "commit", "save"):
            stage = root / fault
            stage.mkdir()
            shutil.copy(model, stage)
            cfg = "SPECIFICATION Spec\nPROPERTY Safety\n" + configuration(2, 2, 2, [1, 2], fault)
            expected = 0 if fault == "none" else 13
            needle = "No error has been found" if fault == "none" else "Action property Safety is violated"
            check(java, jar, stage, "LearningLoop", cfg, expected, needle)

        for horizon in (1, 2):
            observed_dir = root / f"{device}-h{horizon}"
            observed_dir.mkdir()
            events, checkpoints = exercise(binary, device, observed_dir, horizon)
            for corrupt in ("none", "rollout", "checkpoint"):
                # JSON copy keeps mutations local to this negative control.
                observed = json.loads(json.dumps(events))
                images = json.loads(json.dumps(checkpoints))
                if corrupt == "rollout":
                    observed[1]["trajectories"][0]["policy_version"] -= 1
                if corrupt == "checkpoint":
                    images[1]["rng_state"] ^= 1
                stage = root / f"{device}-h{horizon}-trace-{corrupt}"
                stage.mkdir()
                shutil.copy(model, stage)
                module, config = bridge(observed, images)
                (stage / "Observation.tla").write_text(module)
                expected = 0 if corrupt == "none" else 12
                needle = "No error has been found" if corrupt == "none" else "Invariant TraceConsumed is violated"
                check(java, jar, stage, "Observation", config, expected, needle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", required=True)
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--ferric", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    java = Path(args.java)
    if not java.is_file() and args.java.startswith("external/"):
        java = Path("..") / args.java.removeprefix("external/")
    run(str(java.resolve()), args.jar.resolve(), Path(__file__).with_name("LearningLoop.tla"),
        args.ferric.resolve(), args.device)
