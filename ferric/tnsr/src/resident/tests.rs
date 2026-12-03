use super::*;
use crate::autograd::Engine;
use crate::ops::{basic, embedding, loss, norm};
use crate::optim::{sgd_step, zero_grad};
use crate::tensor::{seed_initialization, Shape, Tensor, TensorValue};

fn max_difference(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0.0, f32::max)
}

#[test]
fn resident_matches_cpu_intermediates_logits_each_leaf_gradient_and_update() {
    // Non-square projections, grouped KV heads, two layers, repeated embedding
    // indices, masked prompt positions, signed loss weights, and both LM heads.
    for tied in [true, false] {
        seed_initialization(7201);
        let cfg = Qwen3Config {
            num_attention_heads: 6,
            intermediate_size: 19,
            tie_word_embeddings: tied,
            ..Qwen3Config::tiny()
        };
        let model = Qwen3Model::new(cfg.clone());
        let mut gpu = ResidentQwen3::new(&model, 13).unwrap();
        let ids = [2, 4, 2, 1, 8];
        let targets = [4, 2, 1, 8, 2];
        let t = ids.len();
        let r = gpu.replay(&ids, true).unwrap();
        let mut hidden = embedding::embedding(&ids, 1, t, &model.embed_tokens, "embedding");
        let mut intermediate = 0.0f32;
        for (layer, tape) in model.layers.iter().zip(&r.tapes) {
            let input_norm = norm::rms_norm(&hidden, &layer.input_layernorm, "input_norm");
            let residual = basic::add(
                &hidden,
                &layer.self_attn.forward(&input_norm),
                "attention_residual",
            );
            let post_norm = norm::rms_norm(&residual, &layer.post_attention_layernorm, "post_norm");
            for (native, reference) in
                tape.checkpoints()
                    .into_iter()
                    .zip([&hidden, &input_norm, &residual, &post_norm])
            {
                intermediate = intermediate.max(max_difference(
                    &native.read().unwrap(),
                    &reference.value().data,
                ));
            }
            hidden = layer.forward(&hidden);
        }
        intermediate = intermediate.max(max_difference(
            &r.hidden.read().unwrap(),
            &hidden.value().data,
        ));
        let logits = model.forward(&ids, 1, t);
        let logits_error = max_difference(&r.logits.read().unwrap(), &logits.value().data);
        drop(r);
        let mut cache = gpu.cache(t).unwrap();
        let before = gpu.stats();
        gpu.prefill(&mut cache, &ids[..2]).unwrap();
        for &id in &ids[2..] {
            gpu.decode(&mut cache, id).unwrap();
        }
        assert_eq!(gpu.stats().h2d_bytes - before.h2d_bytes, 4 * t as u64);
        assert_eq!(gpu.stats().d2h_bytes, before.d2h_bytes);
        let cache_error = max_difference(
            &cache.last_logits.read().unwrap(),
            &logits.value().data[(t - 1) * cfg.vocab_size..],
        );
        let (action, lp) = gpu.sample(&cache, 0.25).unwrap();
        let oracle =
            loss::selected_log_prob(&logits.value().data[(t - 1) * cfg.vocab_size..], action);
        assert!((lp - oracle).abs() < 1e-5);

        let first = 1;
        let coefficient = -0.25;
        let lp = loss::selected_log_probs(&logits, &targets, "selected");
        let mask = Tensor::from_value_no_grad(TensorValue::from_vec(
            Shape(vec![1, t]),
            vec![0., coefficient, coefficient, coefficient, coefficient],
        ));
        let loss = basic::sum(&basic::mul(&lp, &mask, "weight"), "sum");
        let params = model.parameters();
        zero_grad(&params);
        Engine::new().backward(&loss);
        let before = gpu.stats();
        gpu.zero_grad().unwrap();
        let replay = gpu.backward(&ids, &targets, first, coefficient).unwrap();
        let after = gpu.stats();
        assert_eq!(after.h2d_bytes - before.h2d_bytes, 8 * t as u64);
        assert_eq!(after.d2h_bytes - before.d2h_bytes, 4 * (t - first) as u64);
        assert!(max_difference(&replay, &lp.value().data[first..]) < 1e-5);
        let mut grad_error = 0.0f32;
        for (resident, host) in gpu.parameters().zip(&params) {
            grad_error = grad_error.max(max_difference(
                &resident.grad.read().unwrap(),
                &host.grad().unwrap().data,
            ));
        }
        let before = gpu.stats();
        gpu.sgd(0.04).unwrap();
        let after = gpu.stats();
        assert_eq!(after.h2d_bytes, before.h2d_bytes);
        assert_eq!(after.d2h_bytes - before.d2h_bytes, 4);
        assert_eq!(gpu.version(), 14);
        assert!(gpu.sample(&cache, 0.5).is_err());
        sgd_step(&params, 0.04).unwrap();
        let checkpoint = gpu.snapshot().unwrap();
        let mut update_error = 0.0f32;
        for (a, b) in checkpoint.parameters().into_iter().zip(params) {
            update_error = update_error.max(max_difference(&a.value().data, &b.value().data));
        }
        eprintln!("resident parity tied={tied} block_intermediates={intermediate:.8e} dense_logits={logits_error:.8e} cached_logits={cache_error:.8e} gradients={grad_error:.8e} updated_parameters={update_error:.8e} stats={after:?}");
        assert!(
            intermediate < 3e-5
                && logits_error < 3e-5
                && cache_error < 3e-5
                && grad_error < 8e-5
                && update_error < 2e-5
        );
    }
}

#[test]
fn rejected_cache_operations_and_nonfinite_update_preserve_policy() {
    let model = Qwen3Model::new(Qwen3Config::tiny());
    let mut left = ResidentQwen3::new(&model, 3).unwrap();
    let mut right = ResidentQwen3::new(&model, 3).unwrap();
    let mut cache = left.cache(2).unwrap();
    assert!(right.prefill(&mut cache, &[1]).is_err());
    assert!(left.decode(&mut cache, 1).is_err());
    left.prefill(&mut cache, &[2]).unwrap();
    assert!(left.prefill(&mut cache, &[1]).is_err());
    assert!(left.decode(&mut cache, usize::MAX).is_err());
    assert_eq!(cache.len(), 1);
    left.decode(&mut cache, 1).unwrap();
    assert!(left.decode(&mut cache, 1).is_err());
    assert!(left.backward(&[1], &[usize::MAX], 0, -1.).is_err());
    assert!(left.sgd(0.1).is_err());
    assert!(left.backward(&[1], &[2], 0, -1.).is_err());
    left.zero_grad().unwrap();
    let before = left.embedding.w.read().unwrap();
    let final_leaf = left.layers.last().unwrap().parameters()[10];
    let nan = left.dev.data(&[f32::NAN]).unwrap();
    final_leaf.grad.copy_from(0, &nan, 0, 1).unwrap();
    assert!(left.sgd(0.1).is_err());
    assert_eq!(left.version(), 3);
    assert_eq!(left.embedding.w.read().unwrap(), before);
    assert!(left.sample(&cache, 0.5).is_ok());
    left.zero_grad().unwrap();
    left.sgd(0.1).unwrap();
    assert!(left.sample(&cache, 0.5).is_err());
}
