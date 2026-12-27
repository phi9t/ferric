"""Build byte-checked Muse training fixtures shared with the other trainers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from muse_data import REVISION, batches, read_config, train_flops

ROWS = "628f70e889087891131c2216717877d10f13709bf9f3a089bb5cb840d00fdcdd"


def make(config_file, output, tokenizer, development, fp32, compact, tokens_override):
    config = read_config(config_file, development)
    tokens, steps = (8, 4) if development else (tokens_override, 10)
    if tokens<2 or tokens>4096:
        raise ValueError("Native token extent outside supported bounds")
    rows = batches(tokenizer, tokens, steps, development)
    encoded = rows.tobytes()
    digest = sha256(encoded).hexdigest()
    if not development and tokens==512 and digest != ROWS:
        raise ValueError("Token fixture differs from the other whole-decoder runs")
    head = (
        tokens, config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"],
        config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"],
        config["vocab_size"], config["sliding_window"], config["pad_token_id"], steps, 2,
        .001, config["rms_norm_eps"], config["post_norm_eps"], config["qk_scale_factor"],
        config["output_multiplier"], config["final_logit_softcapping"],
    )
    for kind, base in zip(config["layer_types"], config["layer_rope_theta"], strict=True):
        if (kind == "sliding_attention") != (base > 0):
            raise ValueError("Native window/rotary manifest mismatch")
    output.mkdir()
    (output/"spec.txt").write_text(" ".join(map(str, (*head, *config["layer_rope_theta"])))+"\n")
    (output/"ids.bin").write_bytes(encoded)
    dist = NormalDist(mu=0, sigma=config["initializer_range"])
    table = np.array([dist.inv_cdf((j+.5)/65536) for j in range(65536)], dtype="<f4")
    if not fp32:
        word = table.view("<u4")
        table = ((word+np.uint32(0x7FFF)+((word>>16)&1))>>16).astype("<u2")
    table.tofile(output/"lut.bin")
    result = dict(
        model="Muse Glimmer 1.5 text decoder", revision=REVISION, development=development,
        rows_sha256=digest, steps=steps, tokens_per_step=tokens, checkpoint_cursor=steps,
        random_init="SplitMix64 with Gaussian quantile lookup", seed=321147,
        optimizer="stateless SGD", dtype="FP32" if fp32 else "BF16",
        gradient_dtype="FP32" if fp32 or compact else "BF16",
        compute_policy="FP32" if fp32 or compact else "BF16",
        token_source="synthetic changing byte rows" if development else "pinned-tokenizer generated arithmetic",
        useful_flops_per_update=train_flops(config, tokens),
    )
    (output/"case.json").write_text(json.dumps(result, allow_nan=False)+"\n")
    print(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--tokens", type=int, default=512)
    precision=parser.add_mutually_exclusive_group()
    precision.add_argument("--fp32", action="store_true")
    precision.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if not args.development and args.tokenizer is None:
        parser.error("Whole-model training requires the pinned tokenizer")
    make(args.config, args.output, args.tokenizer, args.development, args.fp32, args.compact, args.tokens)


if __name__ == "__main__":
    main()
