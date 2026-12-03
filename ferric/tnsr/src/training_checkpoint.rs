//! Native Qwen3 checkpoints at completed SGD update boundaries.
//!
//! The safetensors payload uses Ferric's in-memory projection layout. The
//! metadata identifies this format and carries the state for the next rollout.
//! The learning rate and workload are caller inputs. SGD has no moment buffers.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use safetensors::tensor::{serialize_to_file, Dtype, SafeTensors, View};
use serde::{Deserialize, Serialize};

use crate::qwen3::{Qwen3Config, Qwen3Model};
use crate::tensor::{Tensor, TensorValue};

const FORMAT: &str = "ferric.qwen3.sgd.v1";
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Serialize, Deserialize)]
struct State {
    config: Qwen3Config,
    policy_version: u64,
    rng_state: u64,
}

// The on-disk schema describes a normally constructed dense model. Use that
// schema for both directions, independent of the live tensors' public shapes.
fn named_parameters(model: &Qwen3Model) -> Vec<(String, &Tensor, Vec<usize>)> {
    crate::qwen3_load::parameter_specs(model)
        .into_iter()
        .map(|spec| (spec.native_name, spec.tensor, spec.shape))
        .collect()
}

struct F32View(TensorValue);

impl View for F32View {
    fn dtype(&self) -> Dtype {
        Dtype::F32
    }

    fn shape(&self) -> &[usize] {
        &self.0.shape.0
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Owned(self.0.data.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    fn data_len(&self) -> usize {
        self.0.data.len() * 4
    }
}

fn reserve_temp(dir: &Path) -> std::io::Result<(PathBuf, File)> {
    loop {
        let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(format!(".ferric-{}-{id}.tmp", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            result => return result.map(|file| (temp, file)),
        }
    }
}

/// Atomically replace a native checkpoint. Concurrent readers see complete states.
pub fn save(
    path: &Path,
    model: &Qwen3Model,
    policy_version: u64,
    rng_state: u64,
) -> Result<(), String> {
    validate_config(&model.cfg, usize::MAX)?;
    if model.cfg.tie_word_embeddings != model.lm_head.shares_storage_with(&model.embed_tokens)
        || model.cfg.num_hidden_layers != model.layers.len()
    {
        return Err("checkpoint configuration disagrees with the model's parameter layout".into());
    }
    for (i, layer) in model.layers.iter().enumerate() {
        let a = &layer.self_attn;
        if a.n_q_heads != model.cfg.num_attention_heads
            || a.n_kv_heads != model.cfg.num_key_value_heads
            || a.head_dim != model.cfg.head_dim
            || a.rope_cfg.base != model.cfg.rope_theta
            || a.rope_cfg.start_pos != 0
        {
            return Err(format!(
                "layer {i} attention geometry or RoPE differs from checkpoint configuration"
            ));
        }
    }
    let state = State {
        config: model.cfg.clone(),
        policy_version,
        rng_state,
    };
    let meta = HashMap::from([(
        FORMAT.to_owned(),
        serde_json::to_string(&state).map_err(|e| e.to_string())?,
    )]);
    let mut seen = HashSet::new();
    let tensors = named_parameters(model)
        .into_iter()
        .map(|(name, p, shape)| {
            let inner = p.inner.borrow();
            if !inner.autograd.is_leaf
                || !inner.autograd.requires_grad
                || inner.autograd.producer.is_some()
                || inner.layout_meta.is_some()
                || !seen.insert(inner.id)
            {
                return Err(format!(
                    "checkpoint requires a distinct, trainable dense leaf at {name}"
                ));
            }
            let value = &inner.value;
            if value.shape.0 != shape || value.data.len() != shape.iter().product::<usize>() {
                return Err(format!(
                    "checkpoint parameter {name} does not match configured shape {shape:?}"
                ));
            }
            if value.data.iter().any(|x| !x.is_finite()) {
                return Err(format!("nonfinite checkpoint parameter {name}"));
            }
            Ok((name, F32View(value.clone())))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let (temp, file) = reserve_temp(dir).map_err(|e| format!("reserve checkpoint: {e}"))?;
    let result = (|| {
        serialize_to_file(tensors, &Some(meta), &temp)
            .map_err(|e| format!("serialize checkpoint: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("sync checkpoint: {e}"))?;
        fs::rename(&temp, path).map_err(|e| format!("replace {}: {e}", path.display()))?;
        File::open(dir)
            .and_then(|f| f.sync_all())
            .map_err(|e| format!("sync checkpoint directory: {e}"))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

// Bound allocations before constructing a random-weight model from file-supplied dimensions.
fn validate_config(c: &Qwen3Config, file_bytes: usize) -> Result<(), String> {
    if [
        c.vocab_size,
        c.hidden_size,
        c.intermediate_size,
        c.num_attention_heads,
        c.num_key_value_heads,
        c.head_dim,
    ]
    .contains(&0)
        || c.head_dim % 2 != 0
        || c.num_attention_heads % c.num_key_value_heads != 0
        || !c.rope_theta.is_finite()
        || c.rope_theta <= 0.0
        || c.attention_bias
    {
        return Err("unsupported dense Qwen3 checkpoint dimensions or configuration".into());
    }
    // Cap every factor and intermediate by the number of fp32 values that
    // could fit in the actual file. Saturation prevents overflow on bad input.
    let d = c.hidden_size;
    let q = c.num_attention_heads.saturating_mul(c.head_dim);
    let kv = c.num_key_value_heads.saturating_mul(c.head_dim);
    let layer_values = d
        .saturating_mul(2)
        .saturating_add(c.head_dim.saturating_mul(2))
        .saturating_add(d.saturating_mul(q).saturating_mul(2))
        .saturating_add(d.saturating_mul(kv).saturating_mul(2))
        .saturating_add(d.saturating_mul(c.intermediate_size).saturating_mul(3));
    let embeddings = c.vocab_size.saturating_mul(d);
    let expected = embeddings
        .saturating_mul(if c.tie_word_embeddings { 1 } else { 2 })
        .saturating_add(d)
        .saturating_add(c.num_hidden_layers.saturating_mul(layer_values));
    if expected > file_bytes / 4 {
        return Err("model dimensions exceed checkpoint payload".into());
    }
    Ok(())
}

/// Restore the model, completed policy version, and portable sampler state.
pub fn load(path: &Path) -> Result<(Qwen3Model, u64, u64), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let (_, header) =
        SafeTensors::read_metadata(&bytes).map_err(|e| format!("checkpoint header: {e}"))?;
    let meta = header
        .metadata()
        .as_ref()
        .and_then(|m| m.get(FORMAT))
        .ok_or_else(|| "not a native Ferric Qwen3 SGD checkpoint".to_owned())?;
    let state: State = serde_json::from_str(meta).map_err(|e| format!("checkpoint state: {e}"))?;
    validate_config(&state.config, bytes.len())?;
    let archive =
        SafeTensors::deserialize(&bytes).map_err(|e| format!("checkpoint tensors: {e}"))?;
    let model = Qwen3Model::for_loading(state.config);
    let params = named_parameters(&model);
    if archive.len() != params.len() {
        return Err("checkpoint parameter count differs from model".into());
    }
    for (name, param, shape) in params {
        let view = archive
            .tensor(&name)
            .map_err(|e| format!("parameter {name}: {e}"))?;
        if view.dtype() != Dtype::F32 || view.shape() != shape.as_slice() {
            return Err(format!("checkpoint dtype/shape mismatch for {name}"));
        }
        let values: Vec<f32> = view
            .data()
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if values.iter().any(|x| !x.is_finite()) {
            return Err(format!("nonfinite checkpoint parameter {name}"));
        }
        param.inner.borrow_mut().value = TensorValue::from_vec(crate::tensor::Shape(shape), values);
    }
    Ok((model, state.policy_version, state.rng_state))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> PathBuf {
        let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ferric-checkpoint-{}-{id}.safetensors",
            std::process::id()
        ))
    }

    #[test]
    fn native_round_trip_preserves_named_weights_and_policy_state() {
        for tied in [false, true] {
            let mut cfg = Qwen3Config::tiny();
            cfg.tie_word_embeddings = tied;
            let model = Qwen3Model::new(cfg);
            let path = target();
            let sample = vec![1, 3, 2, 1];
            let _guard = crate::grad_mode::NoGradGuard::new();
            let expected = model.forward(&sample, 1, sample.len()).value();
            save(&path, &model, 15, u64::MAX).unwrap();
            let (restored, version, rng) = load(&path).unwrap();
            assert_eq!((version, rng), (15, u64::MAX));
            assert_eq!(restored.cfg.tie_word_embeddings, tied);
            assert_eq!(
                restored.lm_head.shares_storage_with(&restored.embed_tokens),
                tied
            );
            assert_eq!(
                restored.forward(&sample, 1, sample.len()).value().data,
                expected.data
            );
            for ((name, p, _), (other, q, _)) in named_parameters(&model)
                .into_iter()
                .zip(named_parameters(&restored))
            {
                assert_eq!(name, other);
                assert_eq!(p.shape(), q.shape());
                assert_eq!(p.value().data, q.value().data);
            }
            save(&path, &restored, 16, 0).unwrap();
            let (_, v, rng) = load(&path).unwrap();
            assert_eq!((v, rng), (16, 0));
            fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn resume_reproduces_next_sgd_update_bit_for_bit() {
        fn train_step(model: &Qwen3Model) {
            let parameters = model.parameters();
            crate::optim::zero_grad(&parameters);
            let logits = model.forward(&[2, 0, 1], 1, 3);
            let loss = crate::ops::loss::cross_entropy(&logits, &[0, 1, 2], "resume");
            crate::autograd::Engine::new().backward(&loss);
            crate::optim::sgd_step(&parameters, 0.01).unwrap();
        }
        let model = Qwen3Model::new(Qwen3Config::tiny());
        let path = target();
        train_step(&model);
        save(&path, &model, 1, 123).unwrap();
        let (restored, version, rng_state) = load(&path).unwrap();
        assert_eq!((version, rng_state), (1, 123));
        train_step(&model);
        train_step(&restored);
        for (p, q) in model.parameters().into_iter().zip(restored.parameters()) {
            assert_eq!(p.value().data, q.value().data);
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn nonfinite_weights_cannot_replace_or_restore_a_checkpoint() {
        let mut model = Qwen3Model::new(Qwen3Config::tiny());
        let path = target();
        save(&path, &model, 2, 3).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        model.cfg.tie_word_embeddings = false;
        assert!(save(&path, &model, 3, 4).is_err());
        model.cfg.tie_word_embeddings = true;
        model.embed_tokens.inner.borrow_mut().value.data_mut()[0] = f32::NAN;
        assert!(save(&path, &model, 3, 4).is_err());
        assert_eq!(fs::read(&path).unwrap(), bytes);
        let tail = bytes.len() - 4;
        bytes[tail..].copy_from_slice(&f32::INFINITY.to_le_bytes());
        fs::write(&path, bytes).unwrap();
        assert!(load(&path).err().unwrap().contains("nonfinite"));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn save_preserves_prior_checkpoint_when_live_model_cannot_round_trip() {
        let mut model = Qwen3Model::new(Qwen3Config::tiny());
        let path = target();
        save(&path, &model, 5, 6).unwrap();
        let original = fs::read(&path).unwrap();
        let reject = |m: &Qwen3Model| {
            assert!(save(&path, m, 7, 8).is_err());
            assert_eq!(fs::read(&path).unwrap(), original);
        };
        model.cfg.intermediate_size += 1;
        reject(&model);
        model.cfg.intermediate_size -= 1;
        model.layers[1].self_attn.rope_cfg.start_pos = 3;
        reject(&model);
        model.layers[1].self_attn.rope_cfg.start_pos = 0;
        model.layers[0].self_attn.rope_cfg.base *= 2.0;
        reject(&model);
        model.layers[0].self_attn.rope_cfg.base = model.cfg.rope_theta;
        model.layers[0].self_attn.n_q_heads += 1;
        reject(&model);
        model.layers[0].self_attn.n_q_heads -= 1;
        model.final_norm.set_requires_grad(false);
        reject(&model);
        model.final_norm.set_requires_grad(true);
        model.layers[0].self_attn.wk = model.layers[0].self_attn.wv.clone();
        reject(&model);
        let (_, version, rng) = load(&path).unwrap();
        assert_eq!((version, rng), (5, 6));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn truncated_checkpoint_is_rejected() {
        let model = Qwen3Model::new(Qwen3Config::tiny());
        let path = target();
        save(&path, &model, 1, 7).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        bytes.pop();
        fs::write(&path, bytes).unwrap();
        assert!(load(&path).is_err());
        fs::remove_file(path).unwrap();
    }
}
