//! Synchronous, on-policy REINFORCE with a leave-one-out reward baseline.
//!
//! Rollout and replay share one Qwen3 model. Each prompt group is sampled from
//! the full categorical policy at temperature one between optimizer steps.
use std::collections::BTreeMap;

use crate::autograd::{BackwardCtx, BackwardRecipe, GradEdge, GradTarget, OpKind};
use crate::ops::{basic, loss};
use crate::qwen3::Qwen3Model;
use crate::qwen3_decode::Qwen3Decoder;
use crate::tensor::{Shape, Tensor, TensorValue};

mod sampler;
pub use sampler::Sampler;

impl Sampler {
    fn draw_actions(&mut self, logits: &[f32], count: usize) -> Result<Vec<(usize, f32)>, String> {
        if logits.is_empty() || logits.iter().any(|x| !x.is_finite()) {
            return Err("categorical sampling requires a nonempty row of finite logits".into());
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut cumulative = Vec::with_capacity(logits.len());
        let mut total = 0.0;
        let mut last_positive = 0;
        for (index, &x) in logits.iter().enumerate() {
            let mass = (f64::from(x) - max).exp();
            if mass > 0.0 {
                last_positive = index;
            }
            total += mass;
            cumulative.push(total);
        }
        let tokens: Vec<_> = (0..count)
            .map(|_| {
                let draw = self.uniform() * total;
                // A rounded draw can equal total; preserve the positive-mass fallback.
                cumulative
                    .partition_point(|&end| end <= draw)
                    .min(last_positive)
            })
            .collect();
        let logprobs = loss::selected_log_probs_in_row(logits, &tokens);
        Ok(tokens.into_iter().zip(logprobs).collect())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    Eos,
    Length,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Trajectory {
    pub prompt: Vec<usize>,
    pub completion: Vec<usize>,
    pub behavior_logprobs: Vec<f32>,
    pub policy_version: u64,
    pub termination: Termination,
}

enum BehaviorPolicy {
    Host(crate::qwen3_decode::Qwen3WeightStamp),
    #[cfg(feature = "resident-cuda")]
    Cuda(crate::resident::ResidentOwner),
}

/// A group carries the originating model and weight generation, beyond the
/// checkpoint's numeric step. Samples can be inspected, but only successful
/// generation can construct this replayable group.
pub struct OnPolicyGroup {
    origin: BehaviorPolicy,
    samples: Vec<Trajectory>,
}

impl OnPolicyGroup {
    pub fn samples(&self) -> &[Trajectory] {
        &self.samples
    }

    pub fn sample(
        model: &Qwen3Model,
        version: u64,
        prompt: &[usize],
        horizon: usize,
        count: usize,
        eos: Option<usize>,
        sampler: &mut Sampler,
    ) -> Result<Self, String> {
        if count == 0 {
            return Err("rollout requires at least one sample".into());
        }
        let mut draws = Sampler::from_state(sampler.state());
        let samples = if horizon == 1 && count > 1 && eos.is_none() {
            rollout_one_token_group(model, prompt, count, version, &mut draws)?
        } else {
            (0..count)
                .map(|_| rollout(model, prompt, horizon, eos, version, &mut draws))
                .collect::<Result<Vec<_>, _>>()?
        };
        *sampler = draws;
        Ok(Self {
            origin: BehaviorPolicy::Host(crate::qwen3_decode::Qwen3WeightStamp::capture(model)),
            samples,
        })
    }

    pub fn loss(
        &self,
        model: &Qwen3Model,
        version: u64,
        rewards: &[f32],
    ) -> Result<(Tensor, f32), String> {
        match &self.origin {
            BehaviorPolicy::Host(stamp) if stamp.matches(model) => {}
            _ => return Err("rollout belongs to a different model or weight generation".into()),
        }
        let (objective, error) = rloo_loss(model, &self.samples, rewards, version)?;
        check_replay_error(error)?;
        Ok((objective, error))
    }
}

/// Sample from the last-position logits. A sampled EOS is an action and is
/// included in both the completion and its log-probabilities.
pub fn rollout(
    model: &Qwen3Model,
    prompt: &[usize],
    max_new_tokens: usize,
    eos: Option<usize>,
    version: u64,
    sampler: &mut Sampler,
) -> Result<Trajectory, String> {
    let vocab = model.cfg.vocab_size;
    if prompt.is_empty() || prompt.iter().any(|&id| id >= vocab) {
        return Err("rollout requires a nonempty in-vocabulary prompt".into());
    }
    if eos.is_some_and(|id| id >= vocab) {
        return Err("rollout EOS is outside vocabulary".into());
    }
    let mut tr = Trajectory {
        prompt: prompt.to_vec(),
        completion: Vec::new(),
        behavior_logprobs: Vec::new(),
        policy_version: version,
        termination: Termination::Length,
    };
    if max_new_tokens == 0 {
        return Ok(tr);
    }
    let mut decoder = Qwen3Decoder::new(model);
    let mut logits = decoder.prefill(prompt)?;
    for i in 0..max_new_tokens {
        let (token, logp) = sampler.draw_actions(&logits.data, 1)?[0];
        tr.completion.push(token);
        tr.behavior_logprobs.push(logp);
        if Some(token) == eos {
            tr.termination = Termination::Eos;
            break;
        }
        if i + 1 < max_new_tokens {
            logits = decoder.push(token)?;
        }
    }
    Ok(tr)
}

/// Draw independent one-token completions from one cached prefill. Samples
/// consume the same RNG stream as consecutive single-completion rollouts.
pub fn rollout_one_token_group(
    model: &Qwen3Model,
    prompt: &[usize],
    count: usize,
    version: u64,
    sampler: &mut Sampler,
) -> Result<Vec<Trajectory>, String> {
    if count < 2 {
        return Err("RLOO needs at least two completions".into());
    }
    let logits = Qwen3Decoder::new(model).prefill(prompt)?;
    Ok(sampler
        .draw_actions(&logits.data, count)?
        .into_iter()
        .map(|(action, logp)| Trajectory {
            prompt: prompt.to_vec(),
            completion: vec![action],
            behavior_logprobs: vec![logp],
            policy_version: version,
            termination: Termination::Length,
        })
        .collect())
}

/// Low-level objective for caller-supplied trajectories, including synthetic
/// policies used in gradient experiments. The caller supplies the numeric
/// policy version and is responsible for the provenance of those records.
/// Use `OnPolicyGroup::loss` for model-bound synchronous learning.
///
/// Return the scalar loss for one prompt group and its largest absolute
/// behavior/replay log-probability discrepancy. Rewards are detached scalars.
/// The reduction averages over completions and sums over generated tokens.
pub fn rloo_loss(
    model: &Qwen3Model,
    trajectories: &[Trajectory],
    rewards: &[f32],
    current_version: u64,
) -> Result<(Tensor, f32), String> {
    validate_rloo_group(model.cfg.vocab_size, trajectories, rewards, current_version)?;
    if trajectories.iter().all(|tr| tr.completion.len() == 1) {
        return shared_one_token_loss(model, trajectories, rewards);
    }
    sequence_loss(model, trajectories, rewards)
}

/// Check the on-policy group before either backend collects gradients.
pub fn validate_rloo_group(
    vocab_size: usize,
    trajectories: &[Trajectory],
    rewards: &[f32],
    current_version: u64,
) -> Result<(), String> {
    let count = trajectories.len();
    if count < 2 || count != rewards.len() || rewards.iter().any(|r| !r.is_finite()) {
        return Err("RLOO needs at least two completions and a finite reward for each".into());
    }
    let prompt = &trajectories[0].prompt;
    if prompt.is_empty() || prompt.iter().any(|&id| id >= vocab_size) {
        return Err("RLOO requires a nonempty in-vocabulary prompt".into());
    }
    for tr in trajectories {
        if tr.policy_version != current_version {
            return Err("stale rollout policy version".into());
        }
        if tr.prompt != *prompt {
            return Err("RLOO group must share one prompt".into());
        }
        if tr.completion.is_empty()
            || tr.completion.len() != tr.behavior_logprobs.len()
            || tr.completion.iter().any(|&id| id >= vocab_size)
            || tr
                .behavior_logprobs
                .iter()
                .any(|x| !x.is_finite() || *x > 0.0)
        {
            return Err("invalid RLOO completion tokens or behavior log-probabilities".into());
        }
    }

    Ok(())
}

struct OneTokenBackward {
    logits: GradTarget,
    last_row: usize,
    weights: BTreeMap<usize, f64>,
}

impl BackwardRecipe for OneTokenBackward {
    fn backward(&self, upstream: &[TensorValue], _: &mut BackwardCtx) -> Vec<GradEdge> {
        let mut grad = TensorValue::zeros(self.logits.shape.clone());
        let values = grad.data_mut();
        let scale = f64::from(upstream[0].data[0]);
        for (&action, &weight) in &self.weights {
            values[self.last_row + action] = (scale * weight) as f32;
        }
        vec![GradEdge {
            target: self.logits.clone(),
            grad,
        }]
    }
}

/// The sparse logit adjoint of a validated one-token RLOO group.
pub(crate) fn one_token_weights(actions: &[usize], rewards: &[f32]) -> BTreeMap<usize, f64> {
    // For K samples, c_i = (mean_reward - reward_i)/(K-1). Their sum
    // is zero, so sum_i c_i log softmax(z)[action_i] = sum_i c_i z[action_i].
    // Centering both the rewards and logits avoids cancellation for large common
    // offsets. Set the anchor's derivative to minus the sum of the others.
    let count = rewards.len() as f64;
    let first_reward = f64::from(rewards[0]);
    let mean_delta = rewards
        .iter()
        .map(|&r| f64::from(r) - first_reward)
        .sum::<f64>()
        / count;
    let anchor = actions[0];
    let mut weights = BTreeMap::<usize, f64>::new();
    for (&action, &reward) in actions.iter().zip(rewards) {
        if action != anchor {
            *weights.entry(action).or_default() +=
                (mean_delta - (f64::from(reward) - first_reward)) / (count - 1.0);
        }
    }
    let anchor_weight = -weights.values().sum::<f64>();
    weights.insert(anchor, anchor_weight);
    weights
}

fn shared_one_token_loss(
    model: &Qwen3Model,
    trajectories: &[Trajectory],
    rewards: &[f32],
) -> Result<(Tensor, f32), String> {
    let prompt = &trajectories[0].prompt;
    let logits = model.forward(prompt, 1, prompt.len());
    let raw = logits.value();
    if raw.data.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite replay logits".into());
    }
    let last_row = raw.data.len() - model.cfg.vocab_size;
    let row = &raw.data[last_row..];
    let actions: Vec<_> = trajectories.iter().map(|tr| tr.completion[0]).collect();
    let replayed = loss::selected_log_probs_in_row(row, &actions);
    let mut max_error = 0.0_f32;
    for (tr, logp) in trajectories.iter().zip(replayed) {
        if !logp.is_finite() {
            return Err("nonfinite replay log-probability".into());
        }
        max_error = max_error.max((logp - tr.behavior_logprobs[0]).abs());
    }

    let anchor = actions[0];
    let weights = one_token_weights(&actions, rewards);
    let objective = weights
        .iter()
        .map(|(&action, &weight)| weight * (f64::from(row[action]) - f64::from(row[anchor])))
        .sum::<f64>() as f32;
    if !objective.is_finite() {
        return Err("nonfinite RLOO objective".into());
    }
    let backward = crate::grad_mode::is_enabled_and_any_requires_grad(&[&logits]).then(|| {
        Box::new(OneTokenBackward {
            logits: logits.grad_target(),
            last_row,
            weights,
        }) as Box<dyn BackwardRecipe>
    });
    let scalar = TensorValue::from_vec(Shape(vec![1]), vec![objective]);
    Ok((
        crate::ops::finish_op(
            OpKind::SelectedLogProbs,
            "rloo.one_token",
            &[&logits],
            scalar,
            backward,
            vec![],
        ),
        max_error,
    ))
}

fn sequence_loss(
    model: &Qwen3Model,
    trajectories: &[Trajectory],
    rewards: &[f32],
) -> Result<(Tensor, f32), String> {
    let prompt = &trajectories[0].prompt;
    let count = trajectories.len();
    let total_reward: f64 = rewards.iter().map(|&r| f64::from(r)).sum();
    let mut group_loss: Option<Tensor> = None;
    let mut max_error = 0.0_f32;
    for (tr, &reward) in trajectories.iter().zip(rewards) {
        let reward = f64::from(reward);
        let baseline = (total_reward - reward) / (count - 1) as f64;
        let coefficient = ((baseline - reward) / count as f64) as f32;

        let mut tokens = tr.prompt.clone();
        tokens.extend_from_slice(&tr.completion);
        let time = tokens.len() - 1;
        let logits = model.forward(&tokens[..time], 1, time);
        let raw = logits.value();
        if raw.data.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite replay logits".into());
        }
        // Prompt-only terms have zero loss weight. Score the maximum on those
        // rows so an impossible prompt token cannot introduce 0 * -infinity.
        let first = prompt.len() - 1;
        let targets = &mut tokens[1..];
        for (target, row) in targets[..first]
            .iter_mut()
            .zip(raw.data.chunks_exact(model.cfg.vocab_size))
        {
            *target = row
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .expect("nonempty vocabulary")
                .0;
        }
        let logp = loss::selected_log_probs(&logits, targets, "policy.logp");
        for (&replayed, &behavior) in logp.value().data[first..].iter().zip(&tr.behavior_logprobs) {
            if !replayed.is_finite() {
                return Err("nonfinite replay log-probability".into());
            }
            max_error = max_error.max((replayed - behavior).abs());
        }
        let mut weights = vec![0.0; time];
        weights[first..].fill(coefficient);
        let weights = Tensor::from_value_no_grad(TensorValue::from_vec(logp.shape(), weights));
        let term = basic::sum(&basic::mul(&logp, &weights, "rloo.weight"), "rloo.sum");
        group_loss = Some(match group_loss {
            None => term,
            Some(prior) => basic::add(&prior, &term, "rloo.group"),
        });
    }
    let objective = group_loss.expect("validated nonempty group");
    if !objective.value().data[0].is_finite() {
        return Err("nonfinite RLOO objective".into());
    }
    Ok((objective, max_error))
}

#[cfg(test)]
mod one_token_tests {
    use super::*;
    use crate::autograd::{Engine, GraphObservation};
    use crate::optim::zero_grad;
    use crate::qwen3::Qwen3Config;

    #[test]
    fn grouped_draws_match_serial_rollouts_and_rng_state() {
        let model = Qwen3Model::new(Qwen3Config::tiny());
        let prompt = [1, 3, 0, 5];
        let mut batched = Sampler::new(31);
        let mut serial = Sampler::new(31);
        let group = rollout_one_token_group(&model, &prompt, 17, 5, &mut batched).unwrap();
        for trajectory in group {
            let expected = rollout(&model, &prompt, 1, None, 5, &mut serial).unwrap();
            assert_eq!(trajectory, expected);
        }
        assert_eq!(batched.state(), serial.state());
    }

    #[test]
    fn grouped_replay_matches_sequence_gradients_with_one_forward() {
        let mut cfg = Qwen3Config::tiny();
        cfg.tie_word_embeddings = false;
        let model = Qwen3Model::new(cfg);
        let prompt = [4, 8, 0];
        let raw = Qwen3Decoder::new(&model).prefill(&prompt).unwrap();
        let group: Vec<_> = [1, 6, 1, 3, 6]
            .into_iter()
            .map(|action| Trajectory {
                prompt: prompt.to_vec(),
                completion: vec![action],
                behavior_logprobs: vec![loss::selected_log_prob(&raw.data, action)],
                termination: Termination::Length,
                policy_version: 2,
            })
            .collect();
        let rewards = [0.5, -1.0, 0.0, 2.0, -0.75];
        let (fast, gap) = rloo_loss(&model, &group, &rewards, 2).unwrap();
        let (reference, other_gap) = sequence_loss(&model, &group, &rewards).unwrap();
        assert_eq!(gap, other_gap);
        assert!((fast.value().data[0] - reference.value().data[0]).abs() < 2e-6);
        let forwards = |root: &Tensor| {
            GraphObservation::from_outputs(&[root])
                .operations()
                .iter()
                .filter(|op| op.kind == OpKind::Embedding)
                .count()
        };
        assert_eq!(forwards(&fast), 1);
        assert_eq!(forwards(&reference), group.len());

        let params = model.parameters();
        Engine::new().backward(&reference);
        let expected: Vec<_> = params.iter().map(|p| p.grad().unwrap()).collect();
        zero_grad(&params);
        Engine::new().backward(&fast);
        for (p, reference) in params.iter().zip(expected) {
            let grad = p.grad().unwrap();
            for (&a, &b) in grad.data.iter().zip(reference.data.iter()) {
                assert!((a - b).abs() < 2e-5 * (1.0 + b.abs()), "{a} vs {b}");
            }
        }
        // Unsampled vocabulary columns have exactly zero final-position VJP.
        let head_grad = model.lm_head.grad().unwrap();
        for row in head_grad.data.chunks_exact(model.cfg.vocab_size) {
            assert_eq!(row[0], 0.0);
        }

        // Repeated identical actions have an identically zero objective for any rewards.
        let repeats = vec![group[0].clone(); rewards.len()];
        zero_grad(&params);
        let (zero, _) = rloo_loss(&model, &repeats, &rewards, 2).unwrap();
        assert_eq!(zero.value().data[0], 0.0);
        Engine::new().backward(&zero);
        assert!(params
            .iter()
            .all(|p| p.grad().unwrap().data.iter().all(|&g| g == 0.0)));
    }
}

/// Compare the probabilities of the actual actions under cached generation
/// and dense replay before accepting an on-policy update.
pub fn check_replay_error(error: f32) -> Result<(), String> {
    if !error.is_finite() || error > 1e-4 {
        return Err(format!("behavior/replay log-probability mismatch: {error}"));
    }
    Ok(())
}

#[cfg(feature = "resident-cuda")]
#[path = "resident_rl.rs"]
pub mod resident;

#[cfg(test)]
mod provenance_tests {
    use super::*;
    use crate::qwen3::Qwen3Config;
    use crate::tensor::seed_initialization;

    #[test]
    fn equal_weights_and_equal_version_do_not_transfer_rollout_ownership() {
        let make_model = || {
            seed_initialization(987);
            Qwen3Model::new(Qwen3Config::tiny())
        };
        let model = make_model();
        let other = make_model();
        let mut sampler = Sampler::new(123);
        let batch = OnPolicyGroup::sample(&model, 7, &[1, 2, 3], 1, 4, None, &mut sampler).unwrap();
        let rng = sampler.state();
        let rewards = [0.0, 1.0, 0.5, 1.0];
        assert!(batch.loss(&model, 7, &rewards).is_ok());
        assert!(batch.loss(&model, 8, &rewards).is_err());

        // All logits and probabilities match, so numerical parity alone
        // accepts the raw record. The sealed group retains its actual owner.
        assert_eq!(
            rloo_loss(&other, batch.samples(), &rewards, 7).unwrap().1,
            rloo_loss(&model, batch.samples(), &rewards, 7).unwrap().1
        );
        assert!(batch.loss(&other, 7, &rewards).is_err());

        // Copy-on-write a weight without changing its value or version.
        // Exact provenance catches a write even when probabilities coincide.
        let mut weight = model.final_norm.inner.borrow_mut();
        let prior = weight.value.data[0];
        weight.value.data_mut()[0] = prior;
        drop(weight);
        assert!(batch.loss(&model, 7, &rewards).is_err());
        assert_eq!(sampler.state(), rng);
        assert!(model
            .parameters()
            .iter()
            .all(|p| p.inner.borrow().version == 0 && p.grad().is_none()));
    }

    #[test]
    fn invalid_group_leaves_rng_at_the_checkpoint_boundary() {
        let model = Qwen3Model::new(Qwen3Config::tiny());
        let mut sampler = Sampler::new(3);
        assert!(OnPolicyGroup::sample(&model, 0, &[11], 2, 2, None, &mut sampler).is_err());
        assert_eq!(sampler.state(), 3);
    }
}
