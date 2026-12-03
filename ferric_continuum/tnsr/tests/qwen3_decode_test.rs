use tnsr::autograd::Engine;
use tnsr::grad_mode::NoGradGuard;
use tnsr::ops::loss::cross_entropy;
use tnsr::optim::sgd_step;
use tnsr::qwen3::{Qwen3Config, Qwen3Model};
use tnsr::qwen3_decode::Qwen3Decoder;
use tnsr::tensor::TensorValue;

fn check_reference(model: &Qwen3Model, ids: &[usize], result: TensorValue) {
    let _guard = NoGradGuard::new();
    let dense = model.forward(ids, 1, ids.len()).value();
    let vocab = model.cfg.vocab_size;
    assert_eq!(result.shape.0, [1, 1, vocab]);
    for (token, (&actual, &expected)) in result
        .data
        .iter()
        .zip(&dense.data[(ids.len() - 1) * vocab..])
        .enumerate()
    {
        assert!(
            (actual - expected).abs() < 1e-5,
            "prefix {ids:?} token {token}: cache {actual}, reference {expected}"
        );
    }
}

#[test]
fn prefill_and_each_decode_match_the_full_causal_model() {
    let sequence = [3, 1, 3, 2, 9, 0, 5, 8];
    for tied in [false, true] {
        let mut cfg = Qwen3Config::tiny();
        cfg.tie_word_embeddings = tied;
        let mut model = Qwen3Model::new(cfg);
        for (i, layer) in model.layers.iter_mut().enumerate() {
            layer.self_attn.rope_cfg.start_pos = 7 * (1 + i);
        }
        for n in [1, 3, sequence.len()] {
            let mut decoder = Qwen3Decoder::new(&model);
            let prefill = decoder.prefill(&sequence[..n]).unwrap();
            check_reference(&model, &sequence[..n], prefill);
            assert!(decoder.prefill(&[0]).is_err());
            assert!(decoder.push(model.cfg.vocab_size).is_err());
            assert_eq!(decoder.position(), n);
            for i in n..sequence.len() {
                let result = decoder.push(sequence[i]).unwrap();
                assert_eq!(decoder.position(), i + 1);
                check_reference(&model, &sequence[..=i], result);
            }
        }
    }
}

#[test]
fn cache_expires_on_sgd_or_direct_weight_edit_and_can_be_rebuilt() {
    let model = Qwen3Model::new(Qwen3Config::tiny());
    let mut decoder = Qwen3Decoder::new(&model);
    assert!(decoder.prefill(&[]).is_err());
    decoder.prefill(&[1, 0]).unwrap();
    let logits = model.forward(&[1, 0], 1, 2);
    Engine::new().backward(&cross_entropy(&logits, &[0, 2], "ce"));
    sgd_step(&model.parameters(), 0.01).unwrap();
    assert!(decoder.push(2).is_err());
    assert_eq!(decoder.position(), 2);
    let mut fresh = Qwen3Decoder::new(&model);
    check_reference(&model, &[1, 0, 2], fresh.prefill(&[1, 0, 2]).unwrap());
    model.layers[0]
        .self_attn
        .wk
        .inner
        .borrow_mut()
        .value
        .data_mut()[0] += 0.25;
    assert!(fresh.push(7).is_err());
    assert_eq!(fresh.position(), 3);
}

#[test]
fn position_overflow_leaves_every_layer_retryable() {
    let mut model = Qwen3Model::new(Qwen3Config::tiny());
    // Invalid for the second layer, while a one-token prompt is still legal.
    model.layers[1].self_attn.rope_cfg.start_pos = usize::MAX;
    let mut decoder = Qwen3Decoder::new(&model);
    assert!(decoder.prefill(&[2, 3]).is_err());
    assert_eq!(decoder.position(), 0);
    check_reference(&model, &[2], decoder.push(2).unwrap());
    assert!(decoder.push(3).is_err());
    assert_eq!(decoder.position(), 1);
}
