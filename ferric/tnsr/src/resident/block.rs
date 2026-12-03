//! Explicit forward and reverse equations for a single pre-norm Qwen3 block.
//! Projections store [input,output]. Q/K/V and attention use token-major heads.
use super::device::*;
use crate::qwen3::{Qwen3Block, Qwen3Config};
use crate::tensor::Tensor;

pub(super) struct Parameter {
    pub w: Buffer,
    pub grad: Buffer,
}
impl Parameter {
    pub fn upload(dev: &Device, t: &Tensor, shape: &[usize]) -> Fallible<Self> {
        let value = t.value();
        if value.shape.0 != shape || value.data.len() != extent(shape)? {
            return Err(format!(
                "invalid resident parameter shape: expected {shape:?}"
            ));
        }
        let w = dev.data(&value.data)?;
        let grad = w.like()?;
        grad.clear()?;
        Ok(Self { w, grad })
    }
}

fn mm(
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
    add: bool,
    a: &Buffer,
    b: &Buffer,
    c: &Buffer,
) -> Fallible<()> {
    if a.len() != extent(&[m, k])? || b.len() != extent(&[k, n])? || c.len() != extent(&[m, n])? {
        return Err("resident matmul shape mismatch".into());
    }
    a.dev().launch(unsafe {
        fr_mm(
            m as i32,
            n as i32,
            k as i32,
            ta as i32,
            tb as i32,
            add as i32,
            a.p(),
            b.p(),
            c.p(),
        )
    })
}
pub(super) fn project(
    x: &Buffer,
    w: &Parameter,
    t: usize,
    width: usize,
    transpose: bool,
) -> Fallible<Buffer> {
    let y = x.dev().alloc(&[t, width])?;
    mm(t, width, x.len() / t, false, transpose, false, x, &w.w, &y)?;
    Ok(y)
}
// For y=xW, dx=dy W^T and dW+=x^T dy. A tied head stores W transposed.
pub(super) fn project_grad(
    x: &Buffer,
    w: &Parameter,
    dy: &Buffer,
    t: usize,
    transposed: bool,
) -> Fallible<Buffer> {
    let input = x.len() / t;
    let output = dy.len() / t;
    let dx = x.like()?;
    mm(t, input, output, false, !transposed, false, dy, &w.w, &dx)?;
    if transposed {
        mm(output, input, t, true, false, true, dy, x, &w.grad)?;
    } else {
        mm(input, output, t, true, false, true, x, dy, &w.grad)?;
    }
    Ok(dx)
}
fn add(a: &Buffer, b: &Buffer) -> Fallible<Buffer> {
    let c = a.like()?;
    a.dev()
        .launch(unsafe { fr_add(a.n(), a.p(), b.p(), c.p()) })?;
    Ok(c)
}

pub(super) struct Normalized {
    pub y: Buffer,
    inverse: Buffer,
}
pub(super) fn normalize(x: &Buffer, g: &Parameter) -> Fallible<Normalized> {
    let rows = x.len() / g.w.len();
    let inverse = x.dev().alloc(&[rows])?;
    let y = x.like()?;
    x.dev()
        .launch(unsafe { fr_rms(rows as i32, g.w.n(), x.p(), g.w.p(), inverse.p(), y.p()) })?;
    Ok(Normalized { y, inverse })
}
pub(super) fn normalize_grad(
    x: &Buffer,
    g: &Parameter,
    norm: &Normalized,
    dy: &Buffer,
) -> Fallible<Buffer> {
    let dx = x.like()?;
    let rows = norm.inverse.n();
    let d = g.w.n();
    let r = norm.inverse.p();
    x.dev()
        .launch(unsafe { fr_rms_dx(rows, d, x.p(), g.w.p(), r, dy.p(), dx.p()) })?;
    x.dev()
        .launch(unsafe { fr_rms_dg(rows, d, x.p(), r, dy.p(), g.grad.p()) })?;
    Ok(dx)
}
fn rotate(
    x: &Buffer,
    heads: usize,
    start: usize,
    inverse: bool,
    c: &Qwen3Config,
) -> Fallible<Buffer> {
    let y = x.like()?;
    x.dev().launch(unsafe {
        fr_rotate(
            x.n() / 2,
            heads as i32,
            c.head_dim as i32,
            start as i32,
            c.rope_theta,
            inverse as i32,
            x.p(),
            y.p(),
        )
    })?;
    Ok(y)
}

pub(super) struct Block {
    input_norm: Parameter,
    post_norm: Parameter,
    q: Parameter,
    k: Parameter,
    v: Parameter,
    o: Parameter,
    q_norm: Parameter,
    k_norm: Parameter,
    gate: Parameter,
    up: Parameter,
    down: Parameter,
}
pub(super) struct KvCache {
    pub keys: Buffer,
    pub values: Buffer,
}

pub(super) struct BlockTape {
    input: Buffer,
    normalized: Normalized,
    query: Buffer,
    key: Buffer,
    value: Buffer,
    query_norm: Normalized,
    key_norm: Normalized,
    rotated_q: Buffer,
    rotated_k: Buffer,
    prob: Buffer,
    attended: Buffer,
    residual: Buffer,
    post_norm: Normalized,
    gate: Buffer,
    up: Buffer,
    mixed: Buffer,
}
impl Block {
    pub fn upload(dev: &Device, layer: &Qwen3Block, c: &Qwen3Config) -> Fallible<Self> {
        let d = c.hidden_size;
        let q = c.q_total();
        let k = c.kv_total();
        let f = c.intermediate_size;
        let a = &layer.self_attn;
        let m = &layer.mlp;
        if a.n_q_heads != c.num_attention_heads
            || a.n_kv_heads != c.num_key_value_heads
            || a.head_dim != c.head_dim
            || a.rope_cfg.start_pos != 0
            || a.rope_cfg.base != c.rope_theta
        {
            return Err("resident layer geometry differs from model config".into());
        }
        let param = |t, shape: &[usize]| Parameter::upload(dev, t, shape);
        Ok(Self {
            input_norm: param(&layer.input_layernorm, &[d])?,
            post_norm: param(&layer.post_attention_layernorm, &[d])?,
            q: param(&a.wq, &[d, q])?,
            k: param(&a.wk, &[d, k])?,
            v: param(&a.wv, &[d, k])?,
            o: param(&a.wo, &[q, d])?,
            q_norm: param(&a.q_norm, &[c.head_dim])?,
            k_norm: param(&a.k_norm, &[c.head_dim])?,
            gate: param(&m.gate_proj, &[d, f])?,
            up: param(&m.up_proj, &[d, f])?,
            down: param(&m.down_proj, &[f, d])?,
        })
    }
    pub fn parameters(&self) -> [&Parameter; 11] {
        [
            &self.input_norm,
            &self.post_norm,
            &self.q,
            &self.k,
            &self.v,
            &self.o,
            &self.q_norm,
            &self.k_norm,
            &self.gate,
            &self.up,
            &self.down,
        ]
    }
    pub fn forward(
        &self,
        c: &Qwen3Config,
        input: Buffer,
        t: usize,
        start: usize,
        cache: Option<&KvCache>,
    ) -> Fallible<(Buffer, BlockTape)> {
        let dev = input.dev();
        let hq = c.num_attention_heads;
        let hk = c.num_key_value_heads;
        let d = c.head_dim;
        let normalized = normalize(&input, &self.input_norm)?;
        let query = project(&normalized.y, &self.q, t, c.q_total(), false)?;
        let key = project(&normalized.y, &self.k, t, c.kv_total(), false)?;
        let value = project(&normalized.y, &self.v, t, c.kv_total(), false)?;
        let query_norm = normalize(&query, &self.q_norm)?;
        let key_norm = normalize(&key, &self.k_norm)?;
        let rotated_q = rotate(&query_norm.y, hq, start, false, c)?;
        let rotated_k = rotate(&key_norm.y, hk, start, false, c)?;
        let total = start + t;
        let (keys, values) = if let Some(cache) = cache {
            let offset = start * c.kv_total();
            cache
                .keys
                .copy_from(offset, &rotated_k, 0, rotated_k.len())?;
            cache.values.copy_from(offset, &value, 0, value.len())?;
            (&cache.keys, &cache.values)
        } else {
            (&rotated_k, &value)
        };
        let prob = dev.alloc(&[t, hq, total])?;
        let attended = rotated_q.like()?;
        dev.launch(unsafe {
            fr_attention(
                (t * hq) as i32,
                total as i32,
                start as i32,
                hq as i32,
                hk as i32,
                d as i32,
                rotated_q.p(),
                keys.p(),
                values.p(),
                prob.p(),
                attended.p(),
            )
        })?;
        let output = project(&attended, &self.o, t, c.hidden_size, false)?;
        let residual = add(&input, &output)?;
        let post_norm = normalize(&residual, &self.post_norm)?;
        let gate = project(&post_norm.y, &self.gate, t, c.intermediate_size, false)?;
        let up = project(&post_norm.y, &self.up, t, c.intermediate_size, false)?;
        let mixed = gate.like()?;
        dev.launch(unsafe { fr_swiglu(gate.n(), gate.p(), up.p(), mixed.p()) })?;
        let mlp = project(&mixed, &self.down, t, c.hidden_size, false)?;
        let hidden = add(&residual, &mlp)?;
        Ok((
            hidden,
            BlockTape {
                input,
                normalized,
                query,
                key,
                value,
                query_norm,
                key_norm,
                rotated_q,
                rotated_k,
                prob,
                attended,
                residual,
                post_norm,
                gate,
                up,
                mixed,
            },
        ))
    }
    pub fn backward(
        &self,
        c: &Qwen3Config,
        s: BlockTape,
        dy: &Buffer,
        t: usize,
    ) -> Fallible<Buffer> {
        let dev = dy.dev();
        let dmixed = project_grad(&s.mixed, &self.down, dy, t, false)?;
        let dgate = s.gate.like()?;
        let dup = s.up.like()?;
        dev.launch(unsafe {
            fr_swiglu_grad(
                s.gate.n(),
                s.gate.p(),
                s.up.p(),
                dmixed.p(),
                dgate.p(),
                dup.p(),
            )
        })?;
        let gate_input = project_grad(&s.post_norm.y, &self.gate, &dgate, t, false)?;
        let up_input = project_grad(&s.post_norm.y, &self.up, &dup, t, false)?;
        let mlp_input = normalize_grad(
            &s.residual,
            &self.post_norm,
            &s.post_norm,
            &add(&gate_input, &up_input)?,
        )?;
        let dresidual = add(dy, &mlp_input)?;
        let dattended = project_grad(&s.attended, &self.o, &dresidual, t, false)?;
        let ds = s.prob.like()?;
        let dq = s.query.like()?;
        let dk = s.key.like()?;
        let dv = s.value.like()?;
        let hq = c.num_attention_heads as i32;
        let hk = c.num_key_value_heads as i32;
        let d = c.head_dim as i32;
        dev.launch(unsafe {
            fr_attn_dq(
                t as i32,
                hq,
                hk,
                d,
                s.rotated_k.p(),
                s.value.p(),
                s.prob.p(),
                dattended.p(),
                ds.p(),
                dq.p(),
            )
        })?;
        dev.launch(unsafe {
            fr_attn_dkv(
                t as i32,
                hq,
                hk,
                d,
                s.rotated_q.p(),
                s.prob.p(),
                ds.p(),
                dattended.p(),
                dk.p(),
                dv.p(),
            )
        })?;
        let dq = rotate(&dq, c.num_attention_heads, 0, true, c)?;
        let dk = rotate(&dk, c.num_key_value_heads, 0, true, c)?;
        let dq = normalize_grad(&s.query, &self.q_norm, &s.query_norm, &dq)?;
        let dk = normalize_grad(&s.key, &self.k_norm, &s.key_norm, &dk)?;
        let q_input = project_grad(&s.normalized.y, &self.q, &dq, t, false)?;
        let k_input = project_grad(&s.normalized.y, &self.k, &dk, t, false)?;
        let v_input = project_grad(&s.normalized.y, &self.v, &dv, t, false)?;
        let dattn = add(&add(&q_input, &k_input)?, &v_input)?;
        let dattn = normalize_grad(&s.input, &self.input_norm, &s.normalized, &dattn)?;
        add(&dresidual, &dattn)
    }
}

#[cfg(test)]
impl BlockTape {
    pub(super) fn checkpoints(&self) -> [&Buffer; 4] {
        [
            &self.input,
            &self.normalized.y,
            &self.residual,
            &self.post_norm.y,
        ]
    }
}
