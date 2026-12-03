//! Single-sequence CPU inference for the dense Qwen3 model. A decoder owns the
//! projected, rotated keys and unrotated values for exactly one trajectory.
use std::rc::{Rc, Weak};

use crate::grad_mode::NoGradGuard;
use crate::inference::KvCache;
use crate::ops::{embedding, gqa};
use crate::qwen3::Qwen3Model;
use crate::tensor::{Shape, Tensor, TensorValue};

// A weak reference also detects copy-on-write edits through TensorValue::data_mut
// by callers that do not bump the optimizer's version. It retains no weight data.
struct ParameterStamp<'a> {
    tensor: &'a Tensor,
    version: u64,
    data: Weak<Vec<f32>>,
}

pub struct Qwen3Decoder<'a> {
    model: &'a Qwen3Model,
    layers: Vec<KvCache>,
    weights: Vec<ParameterStamp<'a>>,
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
        let weights = model
            .parameters()
            .into_iter()
            .map(|tensor| {
                let inner = tensor.inner.borrow();
                ParameterStamp {
                    tensor,
                    version: inner.version,
                    data: Rc::downgrade(&inner.value.data),
                }
            })
            .collect();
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
        if self.weights.iter().any(|stamp| {
            let inner = stamp.tensor.inner.borrow();
            inner.version != stamp.version || Rc::as_ptr(&inner.value.data) != stamp.data.as_ptr()
        }) {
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
            h = layer.forward_with_attention(&h, |attention, x| {
                let mut rope = attention.rope_cfg;
                rope.start_pos += position;
                attention.forward_with_gqa(x, rope, |q, k, v| {
                    let chunk = |tensor: &Tensor| TensorValue {
                        shape: Shape(vec![ids.len(), attention.n_kv_heads * attention.head_dim]),
                        data: tensor.value().data,
                    };
                    cache.append_at(0, position, chunk(k), chunk(v));
                    if position == 0 {
                        gqa::gqa_attention(q, k, v, "prefill.gqa")
                    } else {
                        let (keys, values) = cache.prefix_slices(0).expect("just appended K/V");
                        attend_one(&q.value(), keys, values, attention.n_kv_heads)
                    }
                })
            });
        }

        let width = self.model.cfg.hidden_size;
        if ids.len() > 1 {
            let hidden = h.value();
            let last = hidden.data[hidden.data.len() - width..].to_vec();
            h = Tensor::from_value_no_grad(TensorValue::from_vec(Shape(vec![1, 1, width]), last));
        }
        let logits = self.model.project_logits(&h).value();
        self.position = end;
        Ok(logits)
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
    Tensor::from_value_no_grad(TensorValue::from_vec(q.shape.clone(), output))
}
