//! Load real Hugging Face Qwen3 checkpoints into a [`crate::qwen3::Qwen3Model`].
//!
//! tnsr's Qwen3 math is a faithful from-scratch port, but its tensor layout and
//! two conventions differ from Hugging Face `transformers`.  This module adapts
//! a downloaded HF checkpoint (`config.json` + `model.safetensors`, bf16) into
//! tnsr's f32 parameters so the same forward pass produces the same logits as
//! PyTorch.  Three adaptations matter:
//!
//! 1. **Linear layout.**  tnsr computes `x[..,Din] @ w[Din,Dout]`
//!    ([`ops::linear`](crate::ops::linear)), so every weight is stored
//!    `[Din, Dout]`.  HF stores `nn.Linear` weight as `[out, in]`.  Every
//!    projection is therefore **transposed** on load.  `embed_tokens` and all
//!    `*norm` gammas are copied as-is.
//!
//! 2. **RoPE pairing.**  tnsr's [`ops::rope`](crate::ops::rope) rotates the
//!    *interleaved* pairs `(x[2i], x[2i+1])` with angle `θ_i`.  HF Qwen3 uses
//!    the *half-split* `rotate_half`: it pairs `x[i]` with `x[i+Dh/2]`, both at
//!    angle `θ_i`.  Both schedules use the same `θ_i = pos·base^(-2i/Dh)`.  We
//!    reconcile this **entirely in the loader** — no change to `rope.rs`.
//!
//!    For a Q/K vector produced by tnsr we want the interleaved op to compute
//!    exactly the HF result.  That holds iff tnsr head-dim slot `2i` carries the
//!    value HF put in slot `i`, and slot `2i+1` carries HF slot `i+Dh/2`.  Since
//!    Q/K are `x @ w`, permuting the **output columns** of `q_proj`/`k_proj`
//!    (grouped per head) with `perm[2i]=i, perm[2i+1]=i+Dh/2` achieves it. The
//!    per-head `q_norm`/`k_norm` gammas act on the same head-dim axis *before*
//!    RoPE, so they get the same permutation.
//!    `v_proj` is never rotated (no permute); `o_proj` consumes the
//!    already-un-roped attention output (no permute).
//!
//! 3. **RMSNorm eps.**  HF Qwen3 uses `1e-6`; tnsr's shared `norm::EPS` is set
//!    to `1e-6` to match.
//!
//! The checkpoint file must be downloaded out-of-band (the Bazel sandbox has no
//! network); this loader only reads a local directory path.

use std::fs;
use std::path::Path;

use half::bf16;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};

use crate::qwen3::{Qwen3Config, Qwen3Model};
use crate::tensor::{Shape, Tensor, TensorValue};

/// Parse an HF `config.json` into a [`Qwen3Config`].
impl Qwen3Config {
    /// Build a config from a Hugging Face `config.json` at `path`.
    pub fn from_hf_json(path: &Path) -> Result<Qwen3Config, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let json: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("parse config.json: {e}"))?;

        let u = |k: &str| -> Result<usize, String> {
            json.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json missing usize field `{k}`"))
        };
        let f = |k: &str| -> Result<f32, String> {
            json.get(k)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .ok_or_else(|| format!("config.json missing float field `{k}`"))
        };
        let b = |k: &str, default: bool| -> bool {
            json.get(k).and_then(|v| v.as_bool()).unwrap_or(default)
        };

        if json
            .get("model_type")
            .and_then(|v| v.as_str())
            .is_some_and(|t| t != "qwen3")
            || json
                .get("hidden_act")
                .and_then(|v| v.as_str())
                .is_some_and(|a| a != "silu")
            || json
                .get("rms_norm_eps")
                .and_then(|v| v.as_f64())
                .is_some_and(|eps| eps as f32 != 1e-6)
            || json.get("rope_scaling").is_some_and(|v| !v.is_null())
            || json
                .get("layer_types")
                .and_then(|v| v.as_array())
                .is_some_and(|layers| layers.iter().any(|v| v.as_str() != Some("full_attention")))
            || b("use_sliding_window", false)
        {
            return Err(
                "unsupported Qwen3 architecture, normalization, RoPE, or attention configuration"
                    .into(),
            );
        }

        let config = Qwen3Config {
            vocab_size: u("vocab_size")?,
            num_hidden_layers: u("num_hidden_layers")?,
            hidden_size: u("hidden_size")?,
            intermediate_size: u("intermediate_size")?,
            num_attention_heads: u("num_attention_heads")?,
            num_key_value_heads: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            rope_theta: f("rope_theta")?,
            attention_bias: b("attention_bias", false),
            tie_word_embeddings: b("tie_word_embeddings", false),
        };
        if config.attention_bias {
            return Err("attention_bias=true is unsupported for Qwen3".into());
        }
        if [
            config.vocab_size,
            config.hidden_size,
            config.intermediate_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        ]
        .contains(&0)
            || config.num_attention_heads % config.num_key_value_heads != 0
            || config.head_dim % 2 != 0
            || !config.rope_theta.is_finite()
            || config.rope_theta <= 0.0
        {
            return Err("invalid dense Qwen3 dimensions or rope_theta".into());
        }
        Ok(config)
    }
}

fn expect_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<(), String> {
    if got == expected {
        Ok(())
    } else {
        Err(format!(
            "tensor `{name}` expected {expected:?}, got {got:?}"
        ))
    }
}

fn expect_numel(name: &str, got: usize, expected: usize) -> Result<(), String> {
    if got == expected {
        Ok(())
    } else {
        Err(format!(
            "tensor `{name}` expected {expected} elements, got {got}"
        ))
    }
}

/// Transpose a row-major `[rows, cols]` buffer into `[cols, rows]`.
fn transpose_2d(name: &str, data: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    expect_numel(name, data.len(), rows * cols)?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    Ok(out)
}

/// Permute the head-dim columns of a `[Din, n_heads*head_dim]` matrix so the
/// interleaved RoPE op reproduces HF's half-split rotation (see module docs).
///
/// For each head block of `head_dim` output columns, output column `2i` reads
/// source column `i` and output column `2i+1` reads source column `i+head_dim/2`.
fn interleave_headdim(
    name: &str,
    data: &[f32],
    din: usize,
    n_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, String> {
    let cols = n_heads * head_dim;
    expect_numel(name, data.len(), din * cols)?;
    if head_dim % 2 != 0 {
        return Err(format!(
            "tensor `{name}` requires an even head_dim for RoPE interleave, got {head_dim}"
        ));
    }
    let half = head_dim / 2;
    let mut out = vec![0.0f32; din * cols];
    for row in 0..din {
        let base = row * cols;
        for h in 0..n_heads {
            let hb = h * head_dim;
            for i in 0..half {
                out[base + hb + 2 * i] = data[base + hb + i];
                out[base + hb + 2 * i + 1] = data[base + hb + i + half];
            }
        }
    }
    Ok(out)
}

/// Permute a per-head `[head_dim]` gamma with the same interleave map applied to
/// the Q/K projections, so q_norm/k_norm operate on the reordered axis.
fn interleave_gamma(name: &str, data: &[f32], head_dim: usize) -> Result<Vec<f32>, String> {
    expect_numel(name, data.len(), head_dim)?;
    if head_dim % 2 != 0 {
        return Err(format!(
            "tensor `{name}` requires an even head_dim for RoPE interleave, got {head_dim}"
        ));
    }
    let half = head_dim / 2;
    let mut out = vec![0.0f32; head_dim];
    for i in 0..half {
        out[2 * i] = data[i];
        out[2 * i + 1] = data[i + half];
    }
    Ok(out)
}

/// Decode a safetensors `TensorView` into an f32 vector (bf16 or f32 source).
fn view_to_f32(view: &TensorView) -> Result<Vec<f32>, String> {
    let bytes = view.data();
    match view.dtype() {
        Dtype::BF16 => {
            if bytes.len() % 2 != 0 {
                return Err("bf16 tensor byte length not even".into());
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect())
        }
        Dtype::F32 => {
            if bytes.len() % 4 != 0 {
                return Err("f32 tensor byte length not multiple of 4".into());
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        Dtype::F16 => {
            if bytes.len() % 2 != 0 {
                return Err("f16 tensor byte length not even".into());
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect())
        }
        other => Err(format!("unsupported safetensors dtype {other:?}")),
    }
}

/// Overwrite `dst`'s underlying value with `data` reshaped to `shape`.
fn set_param(dst: &Tensor, name: &str, shape: &[usize], data: Vec<f32>) -> Result<(), String> {
    let want = dst.inner.borrow().value.shape.0.clone();
    if want != shape {
        return Err(format!(
            "destination `{name}` expected adapted shape {want:?}, got {shape:?}"
        ));
    }
    expect_numel(name, data.len(), shape.iter().product::<usize>())?;
    if data.iter().any(|value| !value.is_finite()) {
        return Err(format!("nonfinite value in checkpoint tensor `{name}`"));
    }
    dst.inner.borrow_mut().value = TensorValue::from_vec(Shape(shape.to_vec()), data);
    Ok(())
}

// The checkpoint schema is independent of the current live leaf shapes.
// Both native save/load and HF adaptation enumerate exactly these parameters.
#[derive(Clone, Copy)]
enum HfLayout {
    Identity,
    Transpose,
    RotatedProjection(usize),
    RotatedScale,
}

pub(crate) struct ParameterSpec<'a> {
    pub native_name: String,
    hf_name: String,
    pub tensor: &'a Tensor,
    pub shape: Vec<usize>,
    layout: HfLayout,
}

pub(crate) fn parameter_specs(model: &Qwen3Model) -> Vec<ParameterSpec<'_>> {
    use HfLayout::*;
    let c = &model.cfg;
    let (d, f, v, dh) = (c.hidden_size, c.intermediate_size, c.vocab_size, c.head_dim);
    let (q, kv) = (c.q_total(), c.kv_total());
    let mut result = vec![];
    let mut add = |native_name: String, hf_name: String, tensor, shape, layout| {
        result.push(ParameterSpec {
            native_name,
            hf_name,
            tensor,
            shape,
            layout,
        });
    };
    add(
        "embed_tokens".into(),
        "model.embed_tokens.weight".into(),
        &model.embed_tokens,
        vec![v, d],
        Identity,
    );
    add(
        "final_norm".into(),
        "model.norm.weight".into(),
        &model.final_norm,
        vec![d],
        Identity,
    );
    if !c.tie_word_embeddings {
        add(
            "lm_head".into(),
            "lm_head.weight".into(),
            &model.lm_head,
            vec![d, v],
            Transpose,
        );
    }
    for (i, l) in model.layers.iter().enumerate() {
        let a = &l.self_attn;
        let m = &l.mlp;
        for (native, hf, tensor, shape, layout) in [
            (
                "input_layernorm",
                "input_layernorm",
                &l.input_layernorm,
                vec![d],
                Identity,
            ),
            (
                "post_attention_layernorm",
                "post_attention_layernorm",
                &l.post_attention_layernorm,
                vec![d],
                Identity,
            ),
            (
                "self_attn.wq",
                "self_attn.q_proj",
                &a.wq,
                vec![d, q],
                RotatedProjection(c.num_attention_heads),
            ),
            (
                "self_attn.wk",
                "self_attn.k_proj",
                &a.wk,
                vec![d, kv],
                RotatedProjection(c.num_key_value_heads),
            ),
            (
                "self_attn.wv",
                "self_attn.v_proj",
                &a.wv,
                vec![d, kv],
                Transpose,
            ),
            (
                "self_attn.wo",
                "self_attn.o_proj",
                &a.wo,
                vec![q, d],
                Transpose,
            ),
            (
                "self_attn.q_norm",
                "self_attn.q_norm",
                &a.q_norm,
                vec![dh],
                RotatedScale,
            ),
            (
                "self_attn.k_norm",
                "self_attn.k_norm",
                &a.k_norm,
                vec![dh],
                RotatedScale,
            ),
            (
                "mlp.gate_proj",
                "mlp.gate_proj",
                &m.gate_proj,
                vec![d, f],
                Transpose,
            ),
            (
                "mlp.up_proj",
                "mlp.up_proj",
                &m.up_proj,
                vec![d, f],
                Transpose,
            ),
            (
                "mlp.down_proj",
                "mlp.down_proj",
                &m.down_proj,
                vec![f, d],
                Transpose,
            ),
        ] {
            add(
                format!("layers.{i}.{native}"),
                format!("model.layers.{i}.{hf}.weight"),
                tensor,
                shape,
                layout,
            );
        }
    }
    result
}

/// Load a Hugging Face Qwen3 checkpoint directory into a [`Qwen3Model`].
///
/// `model_dir` must contain `config.json` and `model.safetensors`.  The returned
/// model has all parameters overwritten with adapted checkpoint weights; grad
/// flags are left as constructed (callers run inference under
/// [`grad_mode::NoGradGuard`](crate::grad_mode::NoGradGuard)).
pub fn load_qwen3(model_dir: &Path) -> Result<Qwen3Model, String> {
    let cfg = Qwen3Config::from_hf_json(&model_dir.join("config.json"))?;

    let st_path = model_dir.join("model.safetensors");
    let raw = fs::read(&st_path).map_err(|e| format!("read {}: {e}", st_path.display()))?;
    let st = SafeTensors::deserialize(&raw).map_err(|e| format!("parse safetensors: {e}"))?;

    let d = cfg.hidden_size;
    let f = cfg.intermediate_size;
    let hq = cfg.num_attention_heads;
    let hk = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let v = cfg.vocab_size;

    // Bound allocation by checkpoint contents. Supported dtypes require at
    // least two bytes per scalar. Saturation handles oversized config fields.
    let heads = hq.saturating_add(hk).saturating_mul(dh);
    let per_layer = d
        .saturating_mul(heads)
        .saturating_mul(2)
        .saturating_add(d.saturating_mul(f).saturating_mul(3))
        .saturating_add(d.saturating_add(dh).saturating_mul(2));
    let total = v
        .saturating_mul(d)
        .saturating_mul(if cfg.tie_word_embeddings { 1 } else { 2 })
        .saturating_add(d)
        .saturating_add(per_layer.saturating_mul(cfg.num_hidden_layers));
    if total > raw.len() / 2 {
        return Err("HF Qwen3 dimensions exceed checkpoint payload".into());
    }
    if !cfg.tie_word_embeddings && st.tensor("lm_head.weight").is_err() {
        return Err("untied Qwen3 checkpoint is missing lm_head.weight".into());
    }
    let model = Qwen3Model::for_loading(cfg.clone());

    let get_exact = |name: &str, expected: &[usize]| -> Result<Vec<f32>, String> {
        let view = st
            .tensor(name)
            .map_err(|e| format!("tensor `{name}`: {e}"))?;
        expect_shape(name, view.shape(), expected)?;
        view_to_f32(&view)
    };
    for spec in parameter_specs(&model) {
        let name = spec.hf_name.as_str();
        let shape = spec.shape.as_slice();
        let values = match spec.layout {
            HfLayout::Identity => get_exact(name, shape)?,
            HfLayout::RotatedScale => interleave_gamma(name, &get_exact(name, shape)?, dh)?,
            HfLayout::Transpose | HfLayout::RotatedProjection(_) => {
                let (rows, cols) = (shape[1], shape[0]);
                let transposed = transpose_2d(name, &get_exact(name, &[rows, cols])?, rows, cols)?;
                match spec.layout {
                    HfLayout::RotatedProjection(heads) => {
                        interleave_headdim(name, &transposed, cols, heads, dh)?
                    }
                    _ => transposed,
                }
            }
        };
        set_param(spec.tensor, name, shape, values)?;
    }
    // Tied checkpoints may include a redundant explicit output head.
    if cfg.tie_word_embeddings && st.tensor("lm_head.weight").is_ok() {
        let head = get_exact("lm_head.weight", &[v, d])?;
        if head.as_slice() != model.embed_tokens.value().data.as_slice() {
            return Err("tied lm_head.weight differs from model.embed_tokens.weight".into());
        }
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, View};
    use std::borrow::Cow;
    use std::path::PathBuf;

    struct F32FixtureTensor {
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    impl F32FixtureTensor {
        fn zeros(shape: &[usize]) -> Self {
            let elems = shape.iter().product::<usize>();
            Self {
                shape: shape.to_vec(),
                bytes: vec![0; elems * 4],
            }
        }
    }

    impl View for F32FixtureTensor {
        fn dtype(&self) -> Dtype {
            Dtype::F32
        }

        fn shape(&self) -> &[usize] {
            &self.shape
        }

        fn data(&self) -> Cow<[u8]> {
            Cow::Borrowed(&self.bytes)
        }

        fn data_len(&self) -> usize {
            self.bytes.len()
        }
    }

    fn unique_tmp_model_dir(name: &str) -> PathBuf {
        let mut dir = std::env::temp_dir();
        dir.push(format!("tnsr-qwen3-load-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_tiny_config(dir: &std::path::Path) {
        std::fs::write(
            dir.join("config.json"),
            r#"{
  "vocab_size": 11,
  "num_hidden_layers": 1,
  "hidden_size": 16,
  "intermediate_size": 32,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 4,
  "rope_theta": 10000.0,
  "attention_bias": false,
  "tie_word_embeddings": true
}"#,
        )
        .unwrap();
    }

    fn tiny_tensor_map() -> Vec<(String, F32FixtureTensor)> {
        vec![
            (
                "model.embed_tokens.weight".into(),
                F32FixtureTensor::zeros(&[11, 16]),
            ),
            ("model.norm.weight".into(), F32FixtureTensor::zeros(&[16])),
            ("lm_head.weight".into(), F32FixtureTensor::zeros(&[11, 16])),
            (
                "model.layers.0.input_layernorm.weight".into(),
                F32FixtureTensor::zeros(&[16]),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight".into(),
                F32FixtureTensor::zeros(&[16]),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight".into(),
                F32FixtureTensor::zeros(&[16, 16]),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight".into(),
                F32FixtureTensor::zeros(&[8, 16]),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight".into(),
                F32FixtureTensor::zeros(&[8, 16]),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight".into(),
                F32FixtureTensor::zeros(&[16, 16]),
            ),
            (
                "model.layers.0.self_attn.q_norm.weight".into(),
                F32FixtureTensor::zeros(&[4]),
            ),
            (
                "model.layers.0.self_attn.k_norm.weight".into(),
                F32FixtureTensor::zeros(&[4]),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight".into(),
                F32FixtureTensor::zeros(&[32, 16]),
            ),
            (
                "model.layers.0.mlp.up_proj.weight".into(),
                F32FixtureTensor::zeros(&[32, 16]),
            ),
            (
                "model.layers.0.mlp.down_proj.weight".into(),
                F32FixtureTensor::zeros(&[16, 32]),
            ),
        ]
    }

    fn replace_fixture_shape(
        tensors: &mut [(String, F32FixtureTensor)],
        name: &str,
        shape: &[usize],
    ) {
        let (_, tensor) = tensors
            .iter_mut()
            .find(|(candidate, _)| candidate == name)
            .unwrap();
        *tensor = F32FixtureTensor::zeros(shape);
    }

    fn write_safetensors(dir: &std::path::Path, tensors: Vec<(String, F32FixtureTensor)>) {
        let bytes = safetensors::tensor::serialize(tensors, &None).unwrap();
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    #[test]
    fn transpose_roundtrip() {
        // [2,3] row-major -> [3,2].
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = transpose_2d("test", &a, 2, 3).unwrap();
        assert_eq!(t, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        // transposing back recovers the original.
        assert_eq!(transpose_2d("test", &t, 3, 2).unwrap(), a);
    }

    #[test]
    fn interleave_headdim_maps_pairs() {
        // 1 row, 1 head, head_dim=4: half=2. Source columns [a,b,c,d].
        // out[0]=src[0]=a, out[1]=src[2]=c, out[2]=src[1]=b, out[3]=src[3]=d.
        let src = vec![10.0, 11.0, 12.0, 13.0];
        let out = interleave_headdim("test", &src, 1, 1, 4).unwrap();
        assert_eq!(out, vec![10.0, 12.0, 11.0, 13.0]);
    }

    #[test]
    fn interleave_headdim_two_heads() {
        // 1 row, 2 heads, head_dim=2: half=1. head0 [a,b], head1 [c,d].
        // Per head: out[0]=src[0], out[1]=src[1] (half=1 is identity here).
        let src = vec![1.0, 2.0, 3.0, 4.0];
        let out = interleave_headdim("test", &src, 1, 2, 2).unwrap();
        assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn interleave_gamma_matches() {
        let g = vec![1.0, 2.0, 3.0, 4.0]; // head_dim=4, half=2
        assert_eq!(
            interleave_gamma("test", &g, 4).unwrap(),
            vec![1.0, 3.0, 2.0, 4.0]
        );
    }

    #[test]
    fn load_tied_checkpoint_with_implicit_embedding_head() {
        let dir = unique_tmp_model_dir("implicit-tied-head");
        write_tiny_config(&dir);
        let mut tensors = tiny_tensor_map();
        tensors.retain(|(name, _)| name != "lm_head.weight");
        write_safetensors(&dir, tensors);
        let model = load_qwen3(&dir).unwrap();
        assert!(model.embed_tokens.shares_storage_with(&model.lm_head));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn load_tied_checkpoint_rejects_conflicting_explicit_head() {
        let dir = unique_tmp_model_dir("conflicting-tied-head");
        write_tiny_config(&dir);
        let mut tensors = tiny_tensor_map();
        let (_, head) = tensors
            .iter_mut()
            .find(|(name, _)| name == "lm_head.weight")
            .unwrap();
        head.bytes[..4].copy_from_slice(&1.0f32.to_le_bytes());
        write_safetensors(&dir, tensors);
        let error = load_qwen3(&dir)
            .err()
            .expect("conflicting head should fail to load");
        assert!(error.contains("tied lm_head.weight differs"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn load_rejects_missing_untied_head_and_unsupported_hf_config() {
        let dir = unique_tmp_model_dir("untied-missing-head");
        write_tiny_config(&dir);
        let path = dir.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        config["tie_word_embeddings"] = false.into();
        std::fs::write(&path, config.to_string()).unwrap();
        let mut tensors = tiny_tensor_map();
        tensors.retain(|(name, _)| name != "lm_head.weight");
        write_safetensors(&dir, tensors);
        let error = load_qwen3(&dir).err().expect("missing untied head");
        assert!(error.contains("missing lm_head.weight"));
        config["attention_bias"] = true.into();
        std::fs::write(&path, config.to_string()).unwrap();
        assert!(load_qwen3(&dir).err().unwrap().contains("attention_bias"));
        config["attention_bias"] = false.into();
        config["vocab_size"] = (1_u64 << 40).into();
        std::fs::write(&path, config.to_string()).unwrap();
        assert!(load_qwen3(&dir)
            .err()
            .unwrap()
            .contains("dimensions exceed"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn load_qwen3_returns_error_for_mismatched_checkpoint_tensor_shape() {
        let dir = unique_tmp_model_dir("bad-q-proj-shape");
        write_tiny_config(&dir);
        let mut tensors = tiny_tensor_map();
        // Expected shape is [16, 16]. A malformed checkpoint should return Err
        // from load_qwen3 rather than panic past the Result seam.
        replace_fixture_shape(
            &mut tensors,
            "model.layers.0.self_attn.q_proj.weight",
            &[15, 16],
        );
        write_safetensors(&dir, tensors);

        let err = match load_qwen3(&dir) {
            Ok(_) => panic!("malformed q_proj shape unexpectedly loaded"),
            Err(err) => err,
        };

        assert!(err.contains("model.layers.0.self_attn.q_proj.weight"));
        assert!(err.contains("expected [16, 16]"));
        assert!(err.contains("got [15, 16]"));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn load_qwen3_returns_error_for_same_numel_wrong_checkpoint_shape() {
        let dir = unique_tmp_model_dir("bad-embed-rank");
        write_tiny_config(&dir);
        let mut tensors = tiny_tensor_map();
        replace_fixture_shape(&mut tensors, "model.embed_tokens.weight", &[176]);
        write_safetensors(&dir, tensors);

        let err = match load_qwen3(&dir) {
            Ok(_) => panic!("same-numel embed_tokens shape unexpectedly loaded"),
            Err(err) => err,
        };

        assert!(err.contains("model.embed_tokens.weight"));
        assert!(err.contains("expected [11, 16]"));
        assert!(err.contains("got [176]"));

        std::fs::remove_dir_all(dir).unwrap();
    }
}
