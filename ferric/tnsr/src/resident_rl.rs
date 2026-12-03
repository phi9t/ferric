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
    let mut error = 0.0_f32;
    let total_reward: f64 = rewards.iter().copied().map(f64::from).sum();
    let count = rewards.len() as f64;
    let mut actions = 0;
    let mut objective = 0.0_f64;
    model.zero_grad()?;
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
    crate::rl::check_replay_error(error)?;
    model.synchronize()?;
    timings
        .replay_backward
        .record(started, model.stats(), actions);
    let started = (Instant::now(), model.stats());
    model.sgd(lr)?;
    model.synchronize()?;
    timings.optimizer.record(started, model.stats(), 0);
    Ok(error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::{Qwen3Config, Qwen3Model};

    #[test]
    fn resident_replay_checks_owner_and_generation_before_backward() {
        let host = Qwen3Model::new(Qwen3Config::tiny());
        let mut first = ResidentQwen3::new(&host, 13).unwrap();
        let mut second = ResidentQwen3::new(&host, 13).unwrap();
        let mut rng = Sampler::new(42);
        let mut clock = LearningTimings::default();
        let group = rollout_group(&mut first, &[1, 4], 2, 2, None, &mut rng, &mut clock).unwrap();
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
        assert!(rloo_step(&mut first, &group, &rewards, 0.01, &mut clock).is_err());
        assert_eq!(first.version(), 14);
        assert_eq!(rng.state(), state);
    }
}
