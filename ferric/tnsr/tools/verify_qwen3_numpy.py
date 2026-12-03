#!/usr/bin/env python3
"""Verify HF-layout imports, cached generation, and pretraining and RLOO updates against NumPy.

Run with --ferric path/to/ferric --infer path/to/qwen3_infer. Only NumPy is
required. The HF and native checkpoints live in temporary directories.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


CONFIG = dict(vocab_size=9, num_hidden_layers=1, hidden_size=8, intermediate_size=12,
              num_attention_heads=4, num_key_value_heads=2, head_dim=4, rope_theta=10000.0,
              attention_bias=False)
SEQUENCE = [4, 2, 4, 6, 1, 5]
PROMPT = [4, 2, 4]
SEED = 42
LR = 0.125
LAYER = "model.layers.0."


def make_weights(tied):
    rng = np.random.default_rng(187)
    shapes = {
        "model.embed_tokens.weight": (9, 8), "model.norm.weight": (8,),
        LAYER + "input_layernorm.weight": (8,), LAYER + "post_attention_layernorm.weight": (8,),
        LAYER + "self_attn.q_proj.weight": (16, 8), LAYER + "self_attn.k_proj.weight": (8, 8),
        LAYER + "self_attn.v_proj.weight": (8, 8), LAYER + "self_attn.o_proj.weight": (8, 16),
        LAYER + "self_attn.q_norm.weight": (4,), LAYER + "self_attn.k_norm.weight": (4,),
        LAYER + "mlp.gate_proj.weight": (12, 8), LAYER + "mlp.up_proj.weight": (12, 8),
        LAYER + "mlp.down_proj.weight": (8, 12),
    }
    if not tied:
        shapes["lm_head.weight"] = (9, 8)
    # Round once to the payload's f32 values; the independent model computes in f64.
    return {k: np.asarray(rng.normal(1.0 if len(s) == 1 else 0.0, 0.25, s),
                          dtype="<f4").astype(np.float64) for k, s in shapes.items()}


def write_archive(path, weights):
    header = {}
    payload = bytearray()
    for name, weight in weights.items():
        start = len(payload)
        payload.extend(weight.astype("<f4").tobytes())
        header[name] = dict(dtype="F32", shape=list(weight.shape), data_offsets=[start, len(payload)])
    metadata = json.dumps(header, separators=(",", ":")).encode()
    metadata += b" " * (-len(metadata) % 8)
    path.write_bytes(struct.pack("<Q", len(metadata)) + metadata + payload)


def read_archive(path):
    data = path.read_bytes()
    (size,) = struct.unpack_from("<Q", data)
    header = json.loads(data[8:8 + size])
    result = {}
    for name, desc in header.items():
        if name != "__metadata__":
            assert desc["dtype"] == "F32"
            start, end = desc["data_offsets"]
            result[name] = np.frombuffer(data[8 + size + start:8 + size + end],
                                         dtype="<f4").reshape(desc["shape"])
    return result


def rms(x, gamma):
    return x * gamma / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def rope(x):
    # HF splits a head into first and second halves. Ferric interleaves on import.
    dim = x.shape[-1]
    angles = np.outer(np.arange(x.shape[0]), CONFIG["rope_theta"] ** (-np.arange(0, dim, 2) / dim))
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def logits(weights, ids):
    def w(key):
        return weights[LAYER + key + ".weight"]

    x = weights["model.embed_tokens.weight"][ids]
    norm = rms(x, w("input_layernorm"))
    heads = CONFIG["num_attention_heads"]
    kv = CONFIG["num_key_value_heads"]
    dim = CONFIG["head_dim"]
    project = lambda name, n: (norm @ w("self_attn." + name + "_proj").T).reshape(len(ids), n, dim)
    q = rope(rms(project("q", heads), w("self_attn.q_norm")))
    k = np.repeat(rope(rms(project("k", kv), w("self_attn.k_norm"))), heads // kv, axis=1)
    v = np.repeat(project("v", kv), heads // kv, axis=1)
    scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(dim)
    scores[:, np.triu_indices(len(ids), 1)[0], np.triu_indices(len(ids), 1)[1]] = -np.inf
    masses = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attention = np.einsum("hts,shd->thd", masses / masses.sum(axis=-1, keepdims=True), v)
    x = x + attention.reshape(len(ids), -1) @ w("self_attn.o_proj").T
    norm = rms(x, w("post_attention_layernorm"))
    gate = norm @ w("mlp.gate_proj").T
    x = x + ((gate / (1 + np.exp(-gate))) * (norm @ w("mlp.up_proj").T)) @ w("mlp.down_proj").T
    return rms(x, weights["model.norm.weight"]) @ weights.get("lm_head.weight", weights["model.embed_tokens.weight"]).T


def selected(row, target):
    shifted = row - row.max()
    return shifted[target] - np.log(np.exp(shifted).sum())


def nll(weights):
    pred = logits(weights, SEQUENCE[:-1])
    return -np.mean([selected(row, target) for row, target in zip(pred, SEQUENCE[1:])])


def native_as_hf(native):
    result = {"model.embed_tokens.weight": native["embed_tokens"], "model.norm.weight": native["final_norm"]}
    if "lm_head" in native:
        result["lm_head.weight"] = native["lm_head"].T
    for name in ("input_layernorm", "post_attention_layernorm"):
        result[LAYER + name + ".weight"] = native["layers.0." + name]
    for letter in "qkvo":
        weight = native["layers.0.self_attn.w" + letter].T
        if letter in "qk":
            grouped = weight.reshape(-1, CONFIG["head_dim"], weight.shape[1])
            weight = np.concatenate([grouped[:, ::2, :], grouped[:, 1::2, :]], axis=1).reshape(weight.shape)
        result[LAYER + "self_attn." + letter + "_proj.weight"] = weight
    for letter in "qk":
        scale = native["layers.0.self_attn." + letter + "_norm"]
        result[LAYER + "self_attn." + letter + "_norm.weight"] = np.concatenate([scale[::2], scale[1::2]])
    for name in ("gate_proj", "up_proj", "down_proj"):
        result[LAYER + "mlp." + name + ".weight"] = native["layers.0.mlp." + name].T
    return result


def numerical_gradients(weights, objective=nll):
    eps = 1e-5
    for name, weight in weights.items():
        gradient = np.empty_like(weight)
        for index in np.ndindex(weight.shape):
            before = weight[index]
            weight[index] = before + eps
            plus = objective(weights)
            weight[index] = before - eps
            minus = objective(weights)
            weight[index] = before
            gradient[index] = (plus - minus) / (2 * eps)
        yield name, gradient


def invoke(args):
    done = subprocess.run([str(a) for a in args], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE)
    if done.returncode:
        raise RuntimeError(done.stdout + done.stderr)
    return done.stdout


def gradient_error(weights, checkpoint, objective):
    trained = native_as_hf(read_archive(checkpoint))
    assert trained.keys() == weights.keys()
    errors = []
    for name, expected in numerical_gradients(weights, objective):
        observed = (weights[name] - trained[name]) / LR
        error = float(np.max(np.abs(observed - expected)))
        assert error < 1e-5, (name, error)
        errors.append(error)
    return max(errors)


def verify_rloo(ferric, directory, weights, answer, group_size, device):
    rewards_file = directory / "reward.txt"
    rewards_file.write_text(" ".join(map(str, PROMPT)) + " | " + " ".join(map(str, answer)) + "\n")
    updated = directory / "rl.safetensors"

    def update(count):
        args = [ferric, "rl", "--device", device, "--model", directory, "--data", rewards_file,
                "--out", updated, "--group-size", str(count), "--seed", str(SEED), "--lr", str(LR),
                "--trace", "jsonl"]
        run = subprocess.run(args, capture_output=True, text=True, check=True)
        return json.loads(run.stdout), json.loads(run.stderr)

    result, record = update(group_size)
    samples = record["trajectories"]
    assert len(samples) == group_size
    assert all(tr["policy_version"] == 0 and tr["prompt"] == PROMPT for tr in samples)
    assert all(len(tr["completion"]) == len(tr["behavior_logprobs"]) == len(answer) for tr in samples)
    rewards = np.array([float(tr["completion"] == answer) for tr in samples])
    assert list(rewards) == record["rewards"] and 0 < sum(rewards) < group_size
    assert record["policy_version_after"] == 1 and record["device"] == device
    assert record["max_replay_logp_error"] <= 1e-4

    # Differentiate the individual selected log-probabilities with frozen draws
    # and leave-one-out rewards, even when several draws select the same action.
    factors = [(np.delete(rewards, i).mean() - r) / group_size for i, r in enumerate(rewards)]

    def sample_scores(candidate):
        rows = {}
        for tr in samples:
            history = tuple(PROMPT)
            scores = []
            for action in tr["completion"]:
                if history not in rows:
                    rows[history] = logits(candidate, list(history))[-1]
                scores.append(selected(rows[history], action))
                history += (action,)
            yield scores

    for expected, tr in zip(sample_scores(weights), samples):
        np.testing.assert_allclose(expected, tr["behavior_logprobs"], atol=2e-5, rtol=0)

    def objective(candidate):
        return sum(factor * sum(scores) for factor, scores in zip(factors, sample_scores(candidate)))

    error = gradient_error(weights, updated, objective)
    launches = {}
    if len(answer) == 1:
        actions = [tr["completion"][0] for tr in samples]
        assert actions.count(answer[0]) > 1, actions
        if device == "cuda":
            # A second public update measures how replay work scales at fixed
            # model and prompt. The phase counts actual kernel launches.
            small, _ = update(2)
            assert small["groups_with_reward_variation"] == 1, small
            small_phase = small["resident_metrics"]["phases"]["replay_backward"]
            large_phase = result["resident_metrics"]["phases"]["replay_backward"]
            assert (small_phase["tokens"], large_phase["tokens"]) == (2, group_size)
            launches = {2: small_phase["kernel_launches"], group_size: large_phase["kernel_launches"]}
            assert 0 < launches[2] == launches[group_size], launches
    return error, launches


def verify(ferric, infer, directory, tied, device):
    directory.mkdir()
    weights = make_weights(tied)
    (directory / "config.json").write_text(json.dumps(dict(CONFIG, tie_word_embeddings=tied)))
    (directory / "vocab.json").write_text(json.dumps({chr(97+i): i for i in range(9)}))
    (directory / "merges.txt").write_text("#version: 0.2\n")
    write_archive(directory / "model.safetensors", weights)
    train = directory / "tokens"
    train.write_text(" ".join(map(str, SEQUENCE)) + "\n")

    dump = directory / "logits.json"
    invoke([infer, "--model-dir", directory, "--token-ids", ",".join(map(str, SEQUENCE)),
            "--max-new-tokens", 0, "--dump-logits", dump])
    actual = json.loads(dump.read_text())
    assert actual["token_ids"] == SEQUENCE
    logits_error = np.max(np.abs(np.asarray(actual["logits"]) - logits(weights, SEQUENCE)[-1]))
    assert logits_error < 3e-5, logits_error

    result = json.loads(invoke([ferric, "generate", "--device", device, "--model", directory,
                                "--prompt", ",".join(map(str, PROMPT)), "--tokens", 6, "--seed", SEED]))
    assert result["device"] == device
    sampled = result["completion"]
    assert result["prompt"] == PROMPT
    history = PROMPT[:]
    logp_errors = []
    assert len(result["completion"]) == len(result["logprobs"]) == 6
    for token, behavior in zip(result["completion"], result["logprobs"]):
        logp_errors.append(abs(behavior - selected(logits(weights, history)[-1], token)))
        history.append(token)
    logp_error = max(logp_errors)
    assert logp_error < 2e-5, logp_error

    checkpoint = directory / "trained.safetensors"
    result = json.loads(invoke([ferric, "pretrain", "--device", device, "--model", directory, "--data", train,
                                "--out", checkpoint, "--steps", 1, "--lr", LR]))
    assert abs(nll(weights) - result["train_nll_before"]) < 2e-5
    error = gradient_error(weights, checkpoint, nll)
    multi_error, _ = verify_rloo(ferric, directory, weights, sampled[:2], 4, device)
    one_error, launches = verify_rloo(ferric, directory, weights, sampled[:1], 16, device)
    print(json.dumps(dict(tied=tied, device=device, parameter_count=sum(x.size for x in weights.values()),
                          max_cpu_infer_logit_error=float(logits_error),
                          max_sampled_logp_error=float(logp_error), max_gradient_error=error,
                          max_rloo_gradient_error=multi_error, max_one_token_rloo_gradient_error=one_error,
                          one_token_replay_launches_by_group_size=launches),
                     sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ferric", type=Path, required=True)
    parser.add_argument("--infer", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        for tied in (True, False):
            verify(args.ferric.resolve(), args.infer.resolve(), Path(temp) / str(tied), tied, args.device)


if __name__ == "__main__":
    main()
