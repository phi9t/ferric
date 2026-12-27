"""Independent Muse Glimmer attention and decoder equations for JAX."""

import math
from time import perf_counter
import jax
import jax.numpy as jnp


def rms(value, eps, weight=None, centered=False):
    value32 = value.astype(jnp.float32)
    output = value32 * jax.lax.rsqrt(jnp.mean(value32*value32, axis=-1, keepdims=True)+eps)
    if weight is not None:
        output *= weight.astype(jnp.float32) + int(centered)
    return output.astype(value.dtype)


def layer_function(config, index):
    q = config["num_attention_heads"]
    k = config["num_key_value_heads"]
    d = config["head_dim"]
    theta = config["layer_rope_theta"][index]
    local = config["layer_types"][index] == "sliding_attention"
    epsilon = config["rms_norm_eps"]
    post_epsilon = config["post_norm_eps"]

    def rotate(x, position):
        if theta == 0:
            return x
        phase = position[:,None]*theta**(-jnp.arange(0,d,2,dtype=jnp.float32)/d)
        cosine = jnp.cos(phase).astype(x.dtype)[None,None]
        sine = jnp.sin(phase).astype(x.dtype)[None,None]
        left,right = jnp.split(x,2,axis=-1)
        return x*jnp.concatenate((cosine,cosine),axis=-1) + (
            jnp.concatenate((-right,left),axis=-1)*jnp.concatenate((sine,sine),axis=-1))

    def layer(w, value):
        normed = rms(value, epsilon, w["input_layernorm.weight"], centered=True)
        batch, length, _ = normed.shape
        position = jnp.arange(length)
        attn = "self_attn."
        query = (normed @ w[attn+"q_proj.weight"].T).reshape(batch,length,q,d).transpose(0,2,1,3)
        key = (normed @ w[attn+"k_proj.weight"].T).reshape(batch,length,k,d).transpose(0,2,1,3)
        projected = (normed @ w[attn+"v_proj.weight"].T).reshape(batch,length,k,d).transpose(0,2,1,3)
        query = rotate(rms(query,epsilon)*config["qk_scale_factor"],position)
        key = jnp.repeat(rotate(rms(key,epsilon),position),q//k,axis=1)
        projected = jnp.repeat(projected,q//k,axis=1)
        offset = position[:,None]-position[None,:]
        mask = offset>=0
        if local:
            mask &= offset<config["sliding_window"]
        logits = (query @ jnp.swapaxes(key,-1,-2))*math.sqrt(1/d)
        logits = jnp.where(mask,logits.astype(jnp.float32),-jnp.inf)
        attended = (jax.nn.softmax(logits,axis=-1).astype(value.dtype) @ projected)
        attended = attended.transpose(0,2,1,3).reshape(batch,length,q*d)
        attended *= jax.nn.sigmoid(normed @ w[attn+"gate_proj.weight"].T)
        attended = attended @ w[attn+"o_proj.weight"].T
        value += rms(attended,post_epsilon,w["post_attention_layernorm.weight"],centered=True)
        normed = rms(value,epsilon,w["pre_feedforward_layernorm.weight"],centered=True)
        ff = jax.nn.silu(normed @ w["mlp.gate_proj.weight"].T)*(normed @ w["mlp.up_proj.weight"].T)
        ff = ff @ w["mlp.down_proj.weight"].T
        return value+rms(ff,post_epsilon,w["post_feedforward_layernorm.weight"],centered=True)
    return layer


def decoder(config, weights, tokens):
    ids = tokens[:,:-1]
    embedded = weights["decoder.embed_tokens.weight"][ids]
    embedded = jnp.where((ids==config["pad_token_id"])[...,None],jax.lax.stop_gradient(embedded),embedded)
    value = rms(embedded,config["rms_norm_eps"])
    for index in range(config["num_hidden_layers"]):
        prefix = f"decoder.layers.{index}."
        layer = {name.removeprefix(prefix):value for name,value in weights.items() if name.startswith(prefix)}
        value = layer_function(config,index)(layer,value)
    value = rms(value,config["rms_norm_eps"],weights["decoder.norm.weight"])
    cap = config["final_logit_softcapping"]
    logits = (value @ weights["head.weight"].T)*config["output_multiplier"]
    return (cap*jnp.tanh(logits/cap)).astype(jnp.float32)


def loss(config, weights, tokens):
    log_probs = jax.nn.log_softmax(decoder(config,weights,tokens),axis=-1)
    return -jnp.mean(jnp.take_along_axis(log_probs,tokens[:,1:,None],axis=-1))


def compile_update(config, static_reverse=False, audit=False):
    """Compile a reverse pass per distinct attention kind and reuse it across layers."""
    epsilon = config["rms_norm_eps"]
    multiplier = config["output_multiplier"]
    cap = config["final_logit_softcapping"]
    pad = config["pad_token_id"]
    lr = .001
    def sgd(weights, gradients):
        return jax.tree.map(lambda a,b:(a.astype(jnp.float32)-lr*b.astype(jnp.float32)).astype(a.dtype),
                            weights,gradients)

    def compile_layer(index):
        layer=jax.checkpoint(layer_function(config,index))

        @jax.jit
        def directly_reverse(weights, value, dx):
            _,pullback=jax.vjp(layer,weights,value)
            dw,dx=pullback(dx)
            return sgd(weights,dw),dx,(dw if audit else {})
        return jax.jit(layer),directly_reverse

    layer_jits={}
    keys=tuple(zip(config["layer_types"],config["layer_rope_theta"],strict=True))
    for index,key in enumerate(keys):
        if key not in layer_jits:
            layer_jits[key]=compile_layer(index)
    schedule=[layer_jits[key] for key in keys]

    @jax.jit
    def input_forward(table, ids):
        x = table[ids]
        x = jnp.where((ids == pad)[...,None],jax.lax.stop_gradient(x),x)
        return rms(x,epsilon)

    @jax.jit
    def finish(tail, x, labels):
        def objective(head, value):
            value = rms(value,epsilon,head["decoder.norm.weight"])
            logits = (value @ head["head.weight"].T)*multiplier
            logits = cap*jnp.tanh(logits/cap)
            log_probs = jax.nn.log_softmax(logits.astype(jnp.float32),axis=-1)
            return -jnp.mean(jnp.take_along_axis(log_probs,labels[...,None],axis=-1))
        scalar,(head_grad,dx) = jax.value_and_grad(objective,argnums=(0,1))(tail,x)
        return sgd(tail,head_grad),dx,scalar,(head_grad if audit else {})

    @jax.jit
    def reverse(weights, pullback, dx):
        dw,dx = pullback(dx)
        return sgd(weights,dw),dx,(dw if audit else {})

    @jax.jit
    def input_back(table, ids, dx):
        _,pullback=jax.vjp(lambda t:input_forward(t,ids),table)
        grad,=pullback(dx)
        return sgd(table,grad),(grad if audit else None)

    def update(state, ids, timings=None, gradient_sink=None):
        if audit != (gradient_sink is not None):
            raise ValueError("Gradient observer and compiled step disagree")
        table,banks,head=state
        tokens=ids[:,:-1]
        started=perf_counter() if timings is not None else None
        value=input_forward(table,tokens)
        tape=[]
        for (forward,_),weights in zip(schedule,banks,strict=True):
            if static_reverse:
                tape.append(value)
                value=forward(weights,value)
            else:
                value,pullback=jax.vjp(forward,weights,value)
                tape.append(pullback)
        if timings is not None:
            value.block_until_ready()
            boundary=perf_counter()
            timings["forward_ms"]=(boundary-started)*1000
        head,dx,scalar,head_grad=finish(head,value,ids[:,1:])
        if audit:
            for name,grad in head_grad.items():
                gradient_sink(name,grad)
        if timings is not None:
            jax.block_until_ready((head,dx,scalar))
            now=perf_counter()
            timings["lm_head_backward_update_ms"]=(now-boundary)*1000
            boundary=now
            timings["layer_backward_update_ms"]=[]
        for index in range(len(banks)-1,-1,-1):
            pullback_or_input=tape.pop()
            if static_reverse:
                _,backward=schedule[index]
                banks[index],dx,gradients=backward(banks[index],pullback_or_input,dx)
            else:
                banks[index],dx,gradients=reverse(banks[index],pullback_or_input,dx)
            jax.block_until_ready((banks[index],dx))
            if audit:
                for name,grad in gradients.items():
                    gradient_sink(f"decoder.layers.{index}.{name}",grad)
            if timings is not None:
                now=perf_counter()
                timings["layer_backward_update_ms"].append((now-boundary)*1000)
                boundary=now
        table,embed_grad=input_back(table,tokens,dx)
        jax.block_until_ready((table,scalar))
        if audit:
            gradient_sink("decoder.embed_tokens.weight",embed_grad)
        if timings is not None:
            timings["embedding_backward_update_ms"]=(perf_counter()-boundary)*1000
        return (table,banks,head),float(scalar)
    return update
