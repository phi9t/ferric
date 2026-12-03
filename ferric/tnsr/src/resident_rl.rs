//! Synchronous Qwen3 rollouts and replay on a single resident CUDA policy.
//! Parameters, activations, cache entries and gradients stay on the device.
//! Inputs and targets enter each execution, and selected action scores leave it.

use std::time::{Duration, Instant};

use crate::resident::{ResidentQwen3, ResidentStats};
use crate::rl::{
    validate_rloo_group, BehaviorPolicy, OnPolicyGroup, Sampler, Termination, Trajectory,
};

/// Measured device operations between two synchronized phase boundaries.
#[derive(Default)]
pub struct Phase {
    pub elapsed: Duration,
    pub tokens: usize,
    pub kernel_launches: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub d2d_bytes: u64,
}

impl Phase {
    fn record(&mut self, start: (Instant, ResidentStats), end: ResidentStats, tokens: usize) {
        let (time, begin) = start;
        self.tokens += tokens;
        self.elapsed += time.elapsed();
        self.kernel_launches += end.kernel_launches - begin.kernel_launches;
        self.h2d_bytes += end.h2d_bytes - begin.h2d_bytes;
        self.d2h_bytes += end.d2h_bytes - begin.d2h_bytes;
        self.d2d_bytes += end.d2d_bytes - begin.d2d_bytes;
    }
}

/// Decode counts tokens appended to the KV cache. Replay counts generated
/// actions included in the loss. Snapshot and evaluation are outside training.
#[derive(Default)]
pub struct LearningTimings {
    pub prefill: Phase,
    pub decode: Phase,
    pub sampling: Phase,
    pub replay_backward: Phase,
    pub optimizer: Phase,
}

/// The draws within a group use the same SplitMix stream as serial rollouts.
/// One-token completions can all sample the same prompt cache.
pub fn rollout_group(
    model: &mut ResidentQwen3,
    prompt: &[usize],
    horizon: usize,
    count: usize,
    eos: Option<usize>,
    sampler: &mut Sampler,
    timings: &mut LearningTimings,
) -> Result<OnPolicyGroup, String> {
    if prompt.is_empty()
        || count == 0
        || prompt.iter().any(|&id| id >= model.vocab_size())
        || eos.is_some_and(|id| id >= model.vocab_size())
    {
        return Err("resident rollout requires a nonempty group and valid prompt/EOS IDs".into());
    }
    let empty = Trajectory {
        prompt: prompt.to_vec(),
        completion: Vec::new(),
        behavior_logprobs: Vec::new(),
        policy_version: model.version(),
        termination: Termination::Length,
    };
    let origin = BehaviorPolicy::Cuda(model.owner_id());
    if horizon == 0 {
        return Ok(OnPolicyGroup {
            origin,
            samples: vec![empty; count],
        });
    }
    let mut rng = Sampler::from_state(sampler.state());
    let capacity = prompt
        .len()
        .checked_add(horizon - 1)
        .ok_or("cache length overflow")?;
    let mut trajectories = Vec::with_capacity(count);
    while trajectories.len() < count {
        let started = (Instant::now(), model.stats());
        let mut cache = model.cache(capacity)?;
        model.prefill(&mut cache, prompt)?;
        model.synchronize()?;
        timings.prefill.record(started, model.stats(), prompt.len());

        let draws = if horizon == 1 { count } else { 1 };
        for _ in 0..draws {
            let mut tr = empty.clone();
            for position in 0..horizon {
                let started = (Instant::now(), model.stats());
                let (action, logp) = model.sample(&cache, rng.uniform())?;
                timings.sampling.record(started, model.stats(), 1);
                if !logp.is_finite() || logp > 0.0 {
                    return Err("invalid sampled log-probability".into());
                }
                tr.completion.push(action);
                tr.behavior_logprobs.push(logp);
                if Some(action) == eos {
                    tr.termination = Termination::Eos;
                    break;
                }
                if position + 1 < horizon {
                    let started = (Instant::now(), model.stats());
                    model.decode(&mut cache, action)?;
                    model.synchronize()?;
                    timings.decode.record(started, model.stats(), 1);
                }
            }
            trajectories.push(tr);
        }
    }
    *sampler = rng;
    Ok(OnPolicyGroup {
        origin,
        samples: trajectories,
    })
}

/// Replay full sequences against the behavior policy. Gradients accumulate
/// while weights and version stay fixed. Publish one SGD step after all
/// selected log-probabilities have passed the replay check.
pub fn rloo_step(
    model: &mut ResidentQwen3,
    batch: &OnPolicyGroup,
    rewards: &[f32],
    lr: f32,
    timings: &mut LearningTimings,
) -> Result<f32, String> {
    match &batch.origin {
        BehaviorPolicy::Cuda(origin) if *origin == model.owner_id() => {}
        _ => return Err("rollout belongs to a different resident policy".into()),
    }
    let group = batch.samples();
    validate_rloo_group(model.vocab_size(), group, rewards, model.version())?;
    let started = (Instant::now(), model.stats());
    model.zero_grad()?;
    let (error, actions) =
        checked_backward(model, group, rewards).inspect_err(|_| model.invalidate_gradients())?;
    timings
        .replay_backward
        .record(started, model.stats(), actions);
    let started = (Instant::now(), model.stats());
    model.sgd(lr)?;
    model.synchronize()?;
    timings.optimizer.record(started, model.stats(), 0);
    Ok(error)
}

/// A rejected group can have written some or all leaf gradients. The caller
/// invalidates that batch on any error before another SGD step can publish it.
fn checked_backward(
    model: &mut ResidentQwen3,
    group: &[Trajectory],
    rewards: &[f32],
) -> Result<(f32, usize), String> {
    let (error, actions) = if group.iter().all(|tr| tr.completion.len() == 1) {
        let actions: Vec<_> = group.iter().map(|tr| tr.completion[0]).collect();
        let weights = super::one_token_weights(&actions, rewards);
        let scores = model.backward_one_token_rloo(&group[0].prompt, actions[0], &weights)?;
        // Check every recorded draw, even when multiple draws have the same ID.
        let mut error = 0.0_f32;
        for (tr, action) in group.iter().zip(&actions) {
            error = error.max((scores[action] - tr.behavior_logprobs[0]).abs());
        }
        (error, actions.len())
    } else {
        sequence_backward(model, group, rewards)?
    };
    crate::rl::check_replay_error(error)?;
    model.synchronize()?;
    Ok((error, actions))
}

/// Multi-token completions have different replay prefixes after the first action.
fn sequence_backward(
    model: &mut ResidentQwen3,
    group: &[Trajectory],
    rewards: &[f32],
) -> Result<(f32, usize), String> {
    let mut error = 0.0_f32;
    let total_reward: f64 = rewards.iter().copied().map(f64::from).sum();
    let count = rewards.len() as f64;
    let mut actions = 0;
    let mut objective = 0.0_f64;
    for (tr, &reward) in group.iter().zip(rewards) {
        let reward = f64::from(reward);
        let baseline = (total_reward - reward) / (count - 1.0);
        let coefficient = ((baseline - reward) / count) as f32;
        let tokens: Vec<_> = tr.prompt.iter().chain(&tr.completion).copied().collect();
        let first = tr.prompt.len() - 1;
        let replay = model.backward(
            &tokens[..tokens.len() - 1],
            &tokens[1..],
            first,
            coefficient,
        )?;
        if replay.len() != tr.behavior_logprobs.len() {
            return Err("resident replay returned an incomplete action sequence".into());
        }
        for (actual, behavior) in replay.iter().zip(&tr.behavior_logprobs) {
            if !actual.is_finite() {
                return Err("nonfinite replay log-probability".into());
            }
            objective += f64::from(coefficient) * f64::from(*actual);
            error = error.max((actual - behavior).abs());
        }
        actions += replay.len();
    }
    if !(objective as f32).is_finite() {
        return Err("nonfinite RLOO objective".into());
    }
    Ok((error, actions))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::{Qwen3Config, Qwen3Model};

    #[test]
    fn grouped_replay_checks_each_duplicate_before_publishing() {
        let host = Qwen3Model::new(Qwen3Config::tiny());
        let mut model = ResidentQwen3::new(&host, 9).unwrap();
        let mut clock = LearningTimings::default();
        let mut group = rollout_group(
            &mut model,
            &[1, 4],
            1,
            2,
            None,
            &mut Sampler::new(42),
            &mut clock,
        )
        .unwrap();
        group.samples[1] = group.samples[0].clone();
        group.samples[1].behavior_logprobs[0] -= 0.25;
        let before = model.snapshot().unwrap();
        let error = rloo_step(&mut model, &group, &[1., 0.], 0.1, &mut clock).unwrap_err();
        assert!(error.contains("log-probability mismatch"), "{error}");
        assert!(model.sgd(0.1).is_err());
        assert_eq!(model.version(), 9);
        assert_eq!(clock.optimizer.kernel_launches, 0);
        for (prior, actual) in before
            .parameters()
            .into_iter()
            .zip(model.snapshot().unwrap().parameters())
        {
            assert_eq!(prior.value().data, actual.value().data);
        }
        group.samples[1] = group.samples[0].clone();
        rloo_step(&mut model, &group, &[1., 0.], 0.1, &mut clock).unwrap();
        assert_eq!(model.version(), 10);
    }

    #[test]
    fn resident_replay_checks_owner_and_generation_before_backward() {
        let host = Qwen3Model::new(Qwen3Config::tiny());
        let mut first = ResidentQwen3::new(&host, 13).unwrap();
        let mut second = ResidentQwen3::new(&host, 13).unwrap();
        let mut rng = Sampler::new(42);
        let mut clock = LearningTimings::default();
        let mut group =
            rollout_group(&mut first, &[1, 4], 2, 2, None, &mut rng, &mut clock).unwrap();
        // The first response stops at its first token, the second continues.
        // Selecting the one-token path from the first draw alone would drop an action.
        group.samples[0].completion.truncate(1);
        group.samples[0].behavior_logprobs.truncate(1);
        group.samples[0].termination = Termination::Eos;
        let state = rng.state();
        let rewards = [1.0, 0.0];
        let snapshot = second.snapshot().unwrap();
        assert!(rloo_step(&mut second, &group, &rewards, 0.01, &mut clock).is_err());
        assert_eq!(second.version(), 13);
        for (before, after) in snapshot
            .parameters()
            .into_iter()
            .zip(second.snapshot().unwrap().parameters())
        {
            assert_eq!(before.value().data, after.value().data);
        }

        assert!(rloo_step(&mut first, &group, &[f32::NAN, 0.0], 0.01, &mut clock).is_err());
        assert_eq!(first.version(), 13);
        rloo_step(&mut first, &group, &rewards, 0.01, &mut clock).unwrap();
        assert_eq!(first.version(), 14);
        assert_eq!(clock.replay_backward.tokens, 3);
        assert!(rloo_step(&mut first, &group, &rewards, 0.01, &mut clock).is_err());
        assert_eq!(first.version(), 14);
        assert_eq!(rng.state(), state);
    }
}
