//! Single-sequence CPU inference for the dense Qwen3 model. A decoder owns the
//! projected, rotated keys and unrotated values for exactly one trajectory.

use crate::grad_mode::NoGradGuard;
use crate::inference::KvCache;
use crate::ops::{basic, embedding, gqa, norm};
use crate::qwen3::{Qwen3Attention, Qwen3Block, Qwen3Config, Qwen3Model};
use crate::tensor::{HostViewStamp, Shape, Tensor, TensorId, TensorValue};

// A weak reference also detects copy-on-write edits through TensorValue::data_mut
// by callers that do not bump the optimizer's version. It retains no weight data.
#[derive(Clone, Debug)]
struct ParameterStamp {
    id: TensorId,
    version: u64,
    data: HostViewStamp,
    shape: Shape,
}

/// The exact policy that generated a cache or rollout, including direct edits
/// to the public per-layer geometry. Does not keep parameter values alive.
#[derive(Clone, Debug)]
pub(crate) struct Qwen3WeightStamp {
    config: Qwen3Config,
    attention: Vec<(usize, usize, usize, u32, usize)>,
    parameters: Vec<ParameterStamp>,
}

impl Qwen3WeightStamp {
    fn attention_geometry(layer: &Qwen3Block) -> (usize, usize, usize, u32, usize) {
        let a = &layer.self_attn;
        (
            a.n_q_heads,
            a.n_kv_heads,
            a.head_dim,
            a.rope_cfg.base.to_bits(),
            a.rope_cfg.start_pos,
        )
    }

    pub(crate) fn capture(model: &Qwen3Model) -> Self {
        let parameters = model
            .parameters()
            .into_iter()
            .map(|t| {
                let inner = t.inner.borrow();
                ParameterStamp {
                    id: inner.id,
                    version: inner.version,
                    data: inner.value.data.stamp(),
                    shape: inner.value.shape.clone(),
                }
            })
            .collect();
        Self {
            config: model.cfg.clone(),
            attention: model.layers.iter().map(Self::attention_geometry).collect(),
            parameters,
        }
    }

    pub(crate) fn matches(&self, model: &Qwen3Model) -> bool {
        if self.config != model.cfg
            || !self
                .attention
                .iter()
                .copied()
                .eq(model.layers.iter().map(Self::attention_geometry))
        {
            return false;
        }
        let parameters = model.parameters();
        self.parameters.len() == parameters.len()
            && self
                .parameters
                .iter()
                .zip(parameters)
                .all(|(stamp, tensor)| {
                    let inner = tensor.inner.borrow();
                    stamp.id == inner.id
                        && stamp.version == inner.version
                        && stamp.shape == inner.value.shape
                        && stamp.data.matches(&inner.value.data)
                })
    }
}

pub struct Qwen3Decoder<'a> {
    model: &'a Qwen3Model,
    layers: Vec<KvCache>,
    weights: Qwen3WeightStamp,
    position: usize,
}

impl<'a> Qwen3Decoder<'a> {
    pub fn new(model: &'a Qwen3Model) -> Self {
        let layers = model
            .layers
            .iter()
            .map(|layer| {
                let a = &layer.self_attn;
                KvCache::new(a.n_kv_heads * a.head_dim)
            })
            .collect();
        let weights = Qwen3WeightStamp::capture(model);
        Self {
            model,
            layers,
            weights,
            position: 0,
        }
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// Evaluate a whole prompt in one causal pass and cache each layer's K/V.
    /// Both prefill and push return logits for the next token, shape [1,1,V].
    pub fn prefill(&mut self, prompt: &[usize]) -> Result<TensorValue, String> {
        if self.position != 0 {
            return Err("prefill requires an empty decoder".into());
        }
        self.advance(prompt)
    }

    /// Append one input token. The attention query attends to the cached
    /// prefix, including this token. Earlier hidden states are never recomputed.
    pub fn push(&mut self, token: usize) -> Result<TensorValue, String> {
        self.advance(&[token])
    }

    fn advance(&mut self, ids: &[usize]) -> Result<TensorValue, String> {
        if ids.is_empty() || ids.iter().any(|&id| id >= self.model.cfg.vocab_size) {
            return Err("decoder requires nonempty, in-vocabulary input".into());
        }
        if !self.weights.matches(self.model) {
            return Err("model weights changed; start a new decoder and prefill again".into());
        }
        let position = self.position;
        let end = position
            .checked_add(ids.len())
            .ok_or("decoder position overflow")?;
        if self.model.layers.iter().any(|layer| {
            layer
                .self_attn
                .rope_cfg
                .start_pos
                .checked_add(end - 1)
                .is_none()
        }) {
            return Err("decoder RoPE position overflow".into());
        }

        let _guard = NoGradGuard::new();
        let mut h =
            embedding::embedding(ids, 1, ids.len(), &self.model.embed_tokens, "embed_tokens");
        for (layer, cache) in self.model.layers.iter().zip(&mut self.layers) {
            h = layer.forward_cached(&h, cache, position);
        }

        let width = self.model.cfg.hidden_size;
        if ids.len() > 1 {
            let hidden = h.value();
            let last =
                hidden.contiguous_view(hidden.data.len() - width, Shape(vec![1, 1, width]))?;
            h = Tensor::from_value_no_grad(last);
        }
        let logits = self.model.project_logits(&h).value();
        self.position = end;
        Ok(logits)
    }
}

impl Qwen3Block {
    fn forward_cached(&self, x: &Tensor, cache: &mut KvCache, position: usize) -> Tensor {
        let hidden = norm::rms_norm(x, &self.input_layernorm, "input_layernorm");
        let attended = self.self_attn.forward_cached(&hidden, cache, position);
        let residual = basic::add(x, &attended, "attn_residual");
        let hidden = norm::rms_norm(
            &residual,
            &self.post_attention_layernorm,
            "post_attention_layernorm",
        );
        basic::add(&residual, &self.mlp.forward(&hidden), "mlp_residual")
    }
}

impl Qwen3Attention {
    fn forward_cached(&self, x: &Tensor, cache: &mut KvCache, position: usize) -> Tensor {
        let mut rope = self.rope_cfg;
        rope.start_pos += position;
        let (q, k, v) = self.project_qkv(x, rope);
        let cache_shape = Shape(vec![x.dim(1), self.n_kv_heads * self.head_dim]);
        let keys = k
            .value()
            .contiguous_view(0, cache_shape.clone())
            .expect("projected key shape");
        let values = v
            .value()
            .contiguous_view(0, cache_shape)
            .expect("projected value shape");
        cache.append_at(0, position, keys, values);
        let attended = if position == 0 {
            gqa::gqa_attention(&q, &k, &v, "prefill.gqa")
        } else {
            let (keys, values) = cache.prefix_slices(0).expect("just appended K/V");
            attend_one(&q.value(), keys, values, self.n_kv_heads)
        };
        self.project_output(&attended)
    }
}

/// GQA for one query with K/V laid out [time, kv_head, head_dim]. A score
/// buffer is reused across query heads, and the K/V history stays borrowed.
fn attend_one(q: &TensorValue, keys: &[f32], values: &[f32], kv_heads: usize) -> Tensor {
    let q_heads = q.shape.0[2];
    let dim = q.shape.0[3];
    let kv_width = kv_heads * dim;
    let scale = (dim as f32).sqrt().recip();
    let mut scores = vec![0.0; keys.len() / kv_width];
    let mut output = vec![0.0; q_heads * dim];
    for (head, query) in q.data.chunks_exact(dim).enumerate() {
        let offset = (head / (q_heads / kv_heads)) * dim;
        let mut max = f32::NEG_INFINITY;
        for (score, token) in scores.iter_mut().zip(keys.chunks_exact(kv_width)) {
            let key = &token[offset..offset + dim];
            *score = query.iter().zip(key).map(|(x, k)| x * k).sum::<f32>() * scale;
            max = max.max(*score);
        }
        let mut sum = 0.0;
        for score in &mut scores {
            *score = (*score - max).exp();
            sum += *score;
        }
        let inv_sum = 1.0 / sum;
        let out = &mut output[head * dim..(head + 1) * dim];
        for (&score, token) in scores.iter().zip(values.chunks_exact(kv_width)) {
            let prob = score * inv_sum;
            for (y, &v) in out.iter_mut().zip(&token[offset..offset + dim]) {
                *y += prob * v;
            }
        }
    }
    if let Some(recorder) = crate::debug::current_recorder() {
        let history = Shape(vec![1, keys.len() / kv_width, kv_heads, dim]);
        recorder.record_inference(
            crate::autograd::OpKind::GqaAttention,
            "decode.gqa".into(),
            vec![q.shape.clone(), history.clone(), history],
            vec![q.shape.clone()],
        );
    }
    Tensor::from_value_no_grad(TensorValue::from_vec(q.shape.clone(), output))
}
