"""Compare every native gradient and updated parameter with independent JAX autodiff."""

import argparse
import json
from math import prod
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ludis_muse import loss
from muse_data import layout, read_config

LAYER_ORDER = (
    "input_layernorm.weight", "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.gate_proj.weight", "self_attn.o_proj.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
)


def leaves(config):
    yield "decoder.embed_tokens.weight"
    for index in range(config["num_hidden_layers"]):
        for name in LAYER_ORDER:
            yield f"decoder.layers.{index}.{name}"
    yield "decoder.norm.weight"
    yield "head.weight"


def read_weights(path, shapes, order, dtype):
    flat = np.fromfile(path, dtype=dtype)
    if flat.size != sum(prod(shape) for shape in shapes.values()):
        raise ValueError(f"Invalid native payload length for {path.name}")
    cursor = 0
    result = {}
    for name in order:
        shape = shapes[name]
        end = cursor + prod(shape)
        result[name] = flat[cursor:end].reshape(shape)
        cursor = end
    return result


def relative(left, right):
    a, b = (np.asarray(x, dtype=np.float64) for x in (left, right))
    value = np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-12)
    if not np.isfinite(value):
        raise ValueError("Nonfinite parity result")
    return float(value)


def audit(config_file, fixture, native):
    case = json.loads((fixture/"case.json").read_text())
    config = read_config(config_file, case["development"])
    steps, tokens = case["steps"], case["tokens_per_step"]
    shapes, order = layout(config), list(leaves(config))
    assert len(order) == len(shapes) == 51 and set(order) == shapes.keys()
    dtype = np.dtype(jnp.float32 if case["dtype"] == "FP32" else jnp.bfloat16)
    grad_dtype=np.dtype(jnp.float32 if case.get("gradient_dtype",case["dtype"])=="FP32" else jnp.bfloat16)
    compute_dtype=jnp.float32 if case.get("compute_policy",case["dtype"])=="FP32" else jnp.bfloat16
    rows = np.fromfile(fixture/"ids.bin", dtype="<i4").reshape(steps+1, tokens+1)
    values = read_weights(native/"init.bin",shapes,order,dtype)
    weights = jax.tree.map(jnp.asarray, values)
    log = [json.loads(line) for line in (native/"steps.jsonl").read_text().splitlines()]
    parity = []
    with jax.default_matmul_precision("highest"):
        evaluate = jax.jit(jax.value_and_grad(lambda w, row: loss(config,w,row)))
        for step in range(steps):
            scalar, grad = evaluate(jax.tree.map(lambda p:p.astype(compute_dtype),weights),rows[step:step+1])
            got_grad = read_weights(native/f"grad-{step}.bin",shapes,order,grad_dtype)
            got_state = read_weights(native/f"state-{step}.bin",shapes,order,dtype)
            expected = jax.tree.map(
                lambda p,g:(p.astype(jnp.float32)-.001*g.astype(jnp.float32)).astype(p.dtype),
                weights,grad,
            )
            grad_error = {name:relative(got_grad[name],grad[name]) for name in order}
            state_error = {name:relative(got_state[name],expected[name]) for name in order}
            worst_grad = max(grad_error, key=grad_error.get)
            worst_state = max(state_error, key=state_error.get)
            loss_error = abs(log[step]["loss"]-float(scalar))/abs(float(scalar))
            parity.append(dict(step=step, gradient_relative=grad_error[worst_grad],
                               gradient_name=worst_grad, state_relative=state_error[worst_state],
                               state_name=worst_state, loss_relative=loss_error))
            weights = expected
    result = dict(dtype=case["dtype"], full_model=False, gradients_per_update=len(shapes),
                  sliding_layers=3, global_layers=1, steps=parity,
                  max_gradient_relative=max(p["gradient_relative"] for p in parity),
                  max_state_relative=max(p["state_relative"] for p in parity),
                  max_loss_relative=max(p["loss_relative"] for p in parity))
    result["qualified"] = (result["max_gradient_relative"] <= .02 and
                           result["max_state_relative"] <= .02 and result["max_loss_relative"] <= .003)
    encoded = json.dumps(result,allow_nan=False)+"\n"
    (native/"audit.json").write_text(encoded)
    print(encoded,flush=True)
    if not result["qualified"]:
        raise SystemExit("Independent parity exceeds tolerance")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("fixture",type=Path)
    parser.add_argument("native",type=Path)
    args=parser.parse_args()
    audit(args.config, args.fixture, args.native)
