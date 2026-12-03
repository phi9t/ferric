use tnsr::autograd::Engine;
use tnsr::optim::zero_grad;
use tnsr::qwen3::{Qwen3Config, Qwen3Model};
use tnsr::rl::{rloo_loss, rollout, Sampler, Termination, Trajectory};

/// A two-action policy using a normal Qwen3 forward, with the zero-layer
/// configuration allowing a closed-form derivative with respect to the head.
fn binary_policy() -> Qwen3Model {
    let mut cfg = Qwen3Config::tiny();
    cfg.num_hidden_layers = 0;
    cfg.vocab_size = 2;
    cfg.tie_word_embeddings = false;
    let model = Qwen3Model::new(cfg);
    let width = model.cfg.hidden_size;
    {
        let mut emb = model.embed_tokens.inner.borrow_mut();
        let values = emb.value.data_mut();
        values[..width].fill(1.0);
        values[width..].fill(-1.0);
    }
    {
        let mut head = model.lm_head.inner.borrow_mut();
        head.value.data_mut().fill(0.0);
        head.value.data_mut()[1] = 0.7;
    }
    model
}

#[test]
fn expected_group_gradient_matches_exact_reward_derivative() {
    let model = binary_policy();
    let prompt = vec![1, 0];
    // x0=1 and gamma=1 for every coordinate. Only W[0,1] is nonzero.
    let h = 1.0_f64 / (1.0_f64 + 1e-6).sqrt();
    let p1 = 1.0 / (1.0 + (-0.7 * h).exp());
    let probs = [1.0 - p1, p1];
    let trajectory = |a: usize| Trajectory {
        prompt: prompt.clone(),
        completion: vec![a],
        behavior_logprobs: vec![probs[a].ln() as f32],
        policy_version: 7,
        termination: Termination::Length,
    };

    let mut expected_loss_grad = 0.0;
    for a in 0..2 {
        for b in 0..2 {
            let rewards = [a as f32, b as f32];
            let (loss, mismatch) =
                rloo_loss(&model, &[trajectory(a), trajectory(b)], &rewards, 7).unwrap();
            assert!(mismatch < 2e-6, "replay error {mismatch}");
            zero_grad(&model.parameters());
            Engine::new().backward(&loss);
            let grad = model.lm_head.grad().unwrap().data[1];
            if a == b {
                assert_eq!(grad, 0.0);
            }
            expected_loss_grad += probs[a] * probs[b] * f64::from(grad);
        }
    }

    // E[reward] = P(action=1); grad of the minimized loss is its negative.
    let reference = -h * p1 * (1.0 - p1);
    assert!((expected_loss_grad - reference).abs() < 2e-6);
}

#[test]
fn sampler_draws_from_policy_and_restores_draw_stream() {
    let model = binary_policy();
    let mut sampler = Sampler::new(0);
    let mut ones = 0;
    for _ in 0..2048 {
        let tr = rollout(&model, &[0], 1, None, 3, &mut sampler).unwrap();
        ones += tr.completion[0];
    }
    let fraction = ones as f64 / 2048.0;
    let h = 1.0_f64 / (1.0_f64 + 1e-6).sqrt();
    let expected = 1.0 / (1.0 + (-0.7 * h).exp());
    assert!(
        (fraction - expected).abs() < 0.04,
        "{fraction} vs {expected}"
    );

    let mut restored = Sampler::from_state(sampler.state());
    let a = rollout(&model, &[1, 0], 8, None, 4, &mut sampler).unwrap();
    let b = rollout(&model, &[1, 0], 8, None, 4, &mut restored).unwrap();
    assert_eq!(a, b);
}

#[test]
fn variable_length_replay_includes_eos_and_excludes_the_prompt() {
    let model = binary_policy();
    let mut sampler = Sampler::new(345);
    let mut short = None;
    let mut long = None;
    for _ in 0..100 {
        let tr = rollout(&model, &[1, 0], 4, Some(0), 2, &mut sampler).unwrap();
        if tr.completion == [0] {
            assert_eq!(tr.termination, Termination::Eos);
            short = Some(tr);
        } else if tr.termination == Termination::Length {
            assert_eq!(tr.completion, [1, 1, 1, 1]);
            long = Some(tr);
        }
        if short.is_some() && long.is_some() {
            break;
        }
    }
    let group = [short.unwrap(), long.unwrap()];
    let (loss, discrepancy) = rloo_loss(&model, &group, &[1.0, 0.0], 2).unwrap();
    assert!(discrepancy < 2e-6);
    let seq_score = |tr: &Trajectory| tr.behavior_logprobs.iter().sum::<f32>();
    let reference = (seq_score(&group[1]) - seq_score(&group[0])) * 0.5;
    assert!((loss.value().data[0] - reference).abs() < 2e-6);

    assert!(rloo_loss(&model, &group, &[1.0, 0.0], 3).is_err());
    let mut mismatched = group.clone();
    mismatched[1].prompt[0] = 0;
    assert!(rloo_loss(&model, &mismatched, &[1.0, 0.0], 2).is_err());
    assert!(rloo_loss(&model, &group[..1], &[1.0], 2).is_err());
}

#[test]
fn cached_multitoken_rollouts_replay_under_the_same_trainable_model() {
    let model = Qwen3Model::new(Qwen3Config::tiny());
    let mut sampler = Sampler::new(47);
    let prompt = [1, 4, 1];
    let group: Vec<_> = (0..3)
        .map(|_| rollout(&model, &prompt, 5, None, 0, &mut sampler).unwrap())
        .collect();
    let (loss, mismatch) = rloo_loss(&model, &group, &[1.0, 0.25, -0.5], 0).unwrap();
    assert!(
        mismatch < 1e-5,
        "cached behavior/dense replay error {mismatch}"
    );
    Engine::new().backward(&loss);
    let grads = model.layers[0].self_attn.wk.grad().unwrap();
    assert!(grads.data.iter().all(|g| g.is_finite()));
    assert!(grads.data.iter().any(|g| g.abs() > 1e-7));
}

#[test]
fn replay_rejects_nonfinite_logits_and_handles_unrepresentable_prompt_scores() {
    let model = binary_policy();
    let tr = Trajectory {
        prompt: vec![0, 0],
        completion: vec![1],
        behavior_logprobs: vec![0.0],
        policy_version: 0,
        termination: Termination::Length,
    };
    let group = [tr.clone(), tr.clone()];
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        model.lm_head.inner.borrow_mut().value.data_mut()[0] = invalid;
        assert!(rloo_loss(&model, &group, &[0.0, 1.0], 0).is_err());
    }
    {
        let mut head = model.lm_head.inner.borrow_mut();
        let values = head.value.data_mut();
        values[0] = -f32::MAX;
        values[1] = f32::MAX;
    }
    // Prompt-only target 0 has an unrepresentable f32 log-probability.
    // The entire generated completion is token 1 and has log-probability zero.
    let (loss, error) = rloo_loss(&model, &group, &[0.0, 1.0], 0).unwrap();
    assert_eq!((loss.value().data[0], error), (0.0, 0.0));
    let mut impossible = tr;
    impossible.completion[0] = 0;
    assert!(rloo_loss(&model, &[group[0].clone(), impossible], &[1.0, 0.0], 0).is_err());
}
