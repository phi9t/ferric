//! Select the physical execution path once at the experiment boundary.
use std::path::Path;

use serde_json::Value;
use tnsr::autograd::Engine;
use tnsr::grad_mode::NoGradGuard;
use tnsr::ops::loss::row_log_probs;
use tnsr::optim::{sgd_step, zero_grad};
use tnsr::qwen3::{Qwen3Config, Qwen3Model};
use tnsr::qwen3_load::load_qwen3;
#[cfg(feature = "resident-cuda")]
use tnsr::resident::ResidentQwen3;
#[cfg(feature = "resident-cuda")]
use tnsr::rl::resident::{self, LearningTimings};
use tnsr::rl::{OnPolicyGroup, Sampler};
use tnsr::tensor::{seed_initialization, Tensor};
use tnsr::training_checkpoint;

use super::{causal_loss, Args};

struct CpuPolicy {
    model: Qwen3Model,
    version: u64,
}

impl CpuPolicy {
    fn step(&mut self, objective: Tensor, lr: f32) -> Result<(), String> {
        if !objective.value().data[0].is_finite() {
            return Err("nonfinite objective".into());
        }
        let next = self
            .version
            .checked_add(1)
            .ok_or("policy version exhausted")?;
        let parameters = self.model.parameters();
        zero_grad(&parameters);
        Engine::new().backward(&objective);
        sgd_step(&parameters, lr)?;
        self.version = next;
        Ok(())
    }
}

enum Weights {
    Cpu(CpuPolicy),
    #[cfg(feature = "resident-cuda")]
    Cuda {
        model: ResidentQwen3,
        timings: LearningTimings,
    },
}

pub(super) struct Policy {
    weights: Weights,
    pub vocab: usize,
    pub rng: Sampler,
}

impl Policy {
    pub fn open(args: &Args, allow_fresh: bool) -> Result<Self, String> {
        let device = args.get("device").unwrap_or("cpu");
        match device {
            // This process owns its backend configuration; select it before any
            // model execution can initialize the optional host-GEMM library.
            "cpu" if args.get("device").is_some() => {
                std::env::set_var("FERRIC_TNSR_DEVICE", "cpu");
                std::env::remove_var("FERRIC_GEMM_LIBRARY");
            }
            "cpu" => {}
            "cuda" if cfg!(feature = "resident-cuda") => {}
            "cuda" => {
                return Err("--device cuda requires a build with the resident-cuda feature".into())
            }
            _ => {
                return Err(format!(
                    "unsupported --device {device}: expected cpu or cuda"
                ))
            }
        }
        let seed = args.number("seed", 42_u64)?;
        let (model, version, saved_rng) = match args.get("model").map(Path::new) {
            Some(path) if path.is_dir() => (load_qwen3(path)?, 0, seed),
            Some(path) => training_checkpoint::load(path)?,
            None if allow_fresh => {
                seed_initialization(seed);
                (Qwen3Model::new(Qwen3Config::tiny()), 0, seed)
            }
            None => return Err("missing --model".into()),
        };
        let vocab = model.cfg.vocab_size;
        let rng = Sampler::from_state(if args.get("seed").is_some() {
            seed
        } else {
            saved_rng
        });
        let weights = match device {
            #[cfg(feature = "resident-cuda")]
            "cuda" => Weights::Cuda {
                model: ResidentQwen3::new(&model, version)?,
                timings: LearningTimings::default(),
            },
            _ => Weights::Cpu(CpuPolicy { model, version }),
        };
        Ok(Self {
            weights,
            rng,
            vocab,
        })
    }

    pub fn version(&self) -> u64 {
        match &self.weights {
            Weights::Cpu(cpu) => cpu.version,
            #[cfg(feature = "resident-cuda")]
            Weights::Cuda { model, .. } => model.version(),
        }
    }

    pub fn device(&self) -> &'static str {
        match self.weights {
            Weights::Cpu(_)
                if tnsr::cuda_ffi::use_cuda()
                    || std::env::var_os("FERRIC_GEMM_LIBRARY").is_some() =>
            {
                "host"
            }
            Weights::Cpu(_) => "cpu",
            #[cfg(feature = "resident-cuda")]
            Weights::Cuda { .. } => "cuda",
        }
    }

    pub fn save(&mut self, out: &str) -> Result<(), String> {
        let step = self.version();
        let rng = self.rng.state();
        match &mut self.weights {
            Weights::Cpu(cpu) => training_checkpoint::save(Path::new(out), &cpu.model, step, rng),
            #[cfg(feature = "resident-cuda")]
            Weights::Cuda { model, .. } => {
                training_checkpoint::save(Path::new(out), &model.snapshot()?, step, rng)
            }
        }
    }

    pub fn score(&mut self, tokens: &[usize], first: usize) -> Result<Vec<f32>, String> {
        let inputs = &tokens[..tokens.len() - 1];
        let targets = &tokens[1..];
        let scores: Vec<f32> = match &mut self.weights {
            Weights::Cpu(cpu) => {
                let _guard = NoGradGuard::new();
                let raw = cpu.model.forward(inputs, 1, inputs.len()).value();
                if raw.data.iter().any(|x| !x.is_finite()) {
                    return Err("nonfinite evaluation logits".into());
                }
                let data = &raw.data[first * self.vocab..];
                let workers = std::thread::available_parallelism()
                    .map_or(1, usize::from)
                    .min(8)
                    .min(data.len() / 262144)
                    .max(1);
                row_log_probs(data, self.vocab, &targets[first..], workers)
                    .into_iter()
                    .map(|x| x as f32)
                    .collect()
            }
            #[cfg(feature = "resident-cuda")]
            Weights::Cuda { model, .. } => model.score(inputs, targets, first)?,
        };
        if scores.len() != targets.len() - first
            || scores.iter().any(|x| !x.is_finite() || *x > 0.0)
        {
            return Err("invalid evaluation log-probabilities".into());
        }
        Ok(scores)
    }

    pub fn pretrain_step(&mut self, row: &[usize], lr: f32) -> Result<(), String> {
        match &mut self.weights {
            Weights::Cpu(cpu) => cpu.step(causal_loss(&cpu.model, row)?, lr),
            #[cfg(feature = "resident-cuda")]
            Weights::Cuda { model, .. } => {
                let n = row.len() - 1;
                model.zero_grad()?;
                let scores = model.backward(&row[..n], &row[1..], 0, -1.0 / n as f32)?;
                if scores.len() != n || scores.iter().any(|x| !x.is_finite()) {
                    return Err("nonfinite or incomplete pretraining objective".into());
                }
                model.sgd(lr)
            }
        }
    }

    pub fn sample_group(
        &mut self,
        prompt: &[usize],
        horizon: usize,
        count: usize,
        eos: Option<usize>,
        draws: &mut Sampler,
    ) -> Result<OnPolicyGroup, String> {
        if eos.is_some_and(|id| id >= self.vocab) {
            return Err("rollout EOS is outside vocabulary".into());
        }
        match &mut self.weights {
            Weights::Cpu(cpu) => {
                OnPolicyGroup::sample(&cpu.model, cpu.version, prompt, horizon, count, eos, draws)
            }
            #[cfg(feature = "resident-cuda")]
            Weights::Cuda { model, timings } => {
                resident::rollout_group(model, prompt, horizon, count, eos, draws, timings)
            }
        }
    }

    pub fn update(
        &mut self,
        group: &OnPolicyGroup,
        rewards: &[f32],
        lr: f32,
    ) -> Result<f32, String> {
        match &mut self.weights {
            Weights::Cpu(cpu) => {
                let (objective, error) = group.loss(&cpu.model, cpu.version, rewards)?;
                cpu.step(objective, lr)?;
                Ok(error)
            }
            #[cfg(feature = "resident-cuda")]
            Weights::Cuda { model, timings } => {
                resident::rloo_step(model, group, rewards, lr, timings)
            }
        }
    }

    pub fn transfers(&self) -> (u64, u64) {
        match &self.weights {
            Weights::Cpu(_) => (0, 0),
            #[cfg(feature = "resident-cuda")]
            Weights::Cuda { model, .. } => {
                let stats = model.stats();
                (stats.h2d_bytes, stats.d2h_bytes)
            }
        }
    }

    pub fn learning_metrics(&self, _h2d_bytes: u64, _d2h_bytes: u64, _steps: u64) -> Option<Value> {
        match &self.weights {
            Weights::Cpu(_) => None,
            #[cfg(feature = "resident-cuda")]
            Weights::Cuda { model, timings } => {
                let rate = |tokens, elapsed: std::time::Duration| {
                    (tokens > 0 && !elapsed.is_zero())
                        .then(|| tokens as f64 / elapsed.as_secs_f64())
                };
                let phase = |p: &resident::Phase| {
                    serde_json::json!({
                        "tokens":p.tokens, "seconds":p.elapsed.as_secs_f64(),
                        "tokens_per_second":rate(p.tokens,p.elapsed), "kernel_launches":p.kernel_launches,
                        "h2d_bytes":p.h2d_bytes, "d2h_bytes":p.d2h_bytes, "d2d_bytes":p.d2d_bytes,
                    })
                };
                Some(serde_json::json!({
                    "phases":{
                        "prefill":phase(&timings.prefill), "decode":phase(&timings.decode),
                        "sampling":phase(&timings.sampling), "replay_backward":phase(&timings.replay_backward),
                        "optimizer":phase(&timings.optimizer),
                    },
                    "learning_tokens_per_second":rate(timings.replay_backward.tokens,
                                                       timings.replay_backward.elapsed + timings.optimizer.elapsed),
                    "training_h2d_bytes":_h2d_bytes, "training_d2h_bytes":_d2h_bytes,
                    "mean_h2d_bytes_per_step":_h2d_bytes as f64 / _steps as f64,
                    "mean_d2h_bytes_per_step":_d2h_bytes as f64 / _steps as f64,
                    "peak_device_allocation_bytes":model.stats().peak_bytes,
                }))
            }
        }
    }
}
