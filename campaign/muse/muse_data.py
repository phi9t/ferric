"""Pinned Muse Glimmer configuration, input rows and useful FLOP accounting."""

import hashlib
import json
import numpy as np


CONFIG_SHA256 = "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e"


REVISION = "e1a4fc2f5a3efc1f167d4146ce521a2ecf64c48a"


def read_config(path, development):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("Configuration differs from the pinned Muse Glimmer 1.5 snapshot")
    text = json.loads(raw)["text_config"]
    if development:
        text.update(hidden_size=32, intermediate_size=64, head_dim=8,
                    num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=4,
                    layer_types=text["layer_types"][:4], layer_rope_theta=text["layer_rope_theta"][:4],
                    max_position_embeddings=256, sliding_window=4, vocab_size=256,
                    pad_token_id=0, bos_token_id=1, eos_token_id=2)
    text["use_cache"] = False
    return text


def fingerprint(value):
    return hashlib.sha256(memoryview(value).cast("B")).hexdigest()


def train_flops(text, tokens):
    hidden, inner = text["hidden_size"], text["intermediate_size"]
    q, k, d = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    width = text["sliding_window"]
    dense = hidden * d * (3*q + 2*k) + 3*hidden*inner
    total = 6 * tokens * hidden * text["vocab_size"]
    for kind in text["layer_types"]:
        covered = tokens if kind == "full_attention" else min(tokens, width)
        pairs = covered * (covered + 1) // 2 + (tokens-covered) * covered
        total += 6*tokens*dense + 12*q*d*pairs
    return total


def batches(tokenizer_path, tokens, steps, development):
    encoded = []
    if development:
        tokenizer = None
    else:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    counter = 0
    while len(encoded) < (tokens+1) * (steps+1):
        line = f"Sample {counter}: add {counter+17} to {counter*3+9}. Answer: {4*counter+26}.\n"
        values = list(line.encode()) if tokenizer is None else tokenizer.encode(line, add_special_tokens=False).ids
        if not values:
            raise ValueError("Tokenizer emitted no input")
        encoded.extend(values)
        counter += 1
    rows = np.array(encoded[:(tokens+1)*(steps+1)], dtype="<i4").reshape(steps+1, tokens+1)
    if len({r.tobytes() for r in rows}) != len(rows):
        raise ValueError("Duplicate training row")
    return rows


def layout(config):
    h,f,v=config["hidden_size"],config["intermediate_size"],config["vocab_size"]
    d=config["head_dim"]
    q,k=config["num_attention_heads"]*d,config["num_key_value_heads"]*d
    bank={
        "input_layernorm.weight":(h,), "post_attention_layernorm.weight":(h,),
        "pre_feedforward_layernorm.weight":(h,), "post_feedforward_layernorm.weight":(h,),
        "self_attn.q_proj.weight":(q,h), "self_attn.k_proj.weight":(k,h),
        "self_attn.v_proj.weight":(k,h), "self_attn.gate_proj.weight":(q,h),
        "self_attn.o_proj.weight":(h,q), "mlp.gate_proj.weight":(f,h),
        "mlp.up_proj.weight":(f,h), "mlp.down_proj.weight":(h,f),
    }
    fields={"decoder.embed_tokens.weight":(v,h)}
    for layer in range(config["num_hidden_layers"]):
        fields.update({f"decoder.layers.{layer}.{name}":shape for name,shape in sorted(bank.items())})
    fields.update({"decoder.norm.weight":(h,),"head.weight":(v,h)})
    return fields
