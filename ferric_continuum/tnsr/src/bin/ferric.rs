//! One native model for causal language modeling, categorical generation, and online RLOO.
use std::collections::BTreeMap;
use std::path::Path;
use std::str::FromStr;

use serde_json::{json, Value};
use tnsr::autograd::Engine;
use tnsr::grad_mode::NoGradGuard;
use tnsr::ops::loss::{cross_entropy, selected_log_prob};
use tnsr::optim::{sgd_step, zero_grad};
use tnsr::qwen3::{Qwen3Config, Qwen3Model};
use tnsr::qwen3_load::load_qwen3;
use tnsr::rl::{rloo_loss, rollout, rollout_one_token_group, Sampler};
use tnsr::tensor::{seed_initialization, Tensor};
use tnsr::training_checkpoint;

const USAGE: &str = "ferric pretrain --data FILE --out FILE [--model CHECKPOINT_OR_HF_DIR] [--steps N --lr RATE --seed N]
ferric generate --model CHECKPOINT_OR_HF_DIR --prompt ID,ID [--tokens N --eos ID --seed N]
ferric rl --model CHECKPOINT_OR_HF_DIR --data FILE --out FILE [--eval FILE --steps N --lr RATE --group-size K --seed N]
Pretraining data: whitespace-separated token IDs, one sequence per line.
Reward data: prompt token IDs | answer token IDs. Reward is exact match at the supplied answer length.
Fresh models use tiny Qwen3 (11 tokens). A native checkpoint resumes its saved RNG stream.";

struct Args(BTreeMap<String, String>);
impl Args {
    fn parse(mut iter: impl Iterator<Item = String>, allowed: &[&str]) -> Result<Self, String> {
        let mut map = BTreeMap::new();
        while let Some(key) = iter.next() {
            let name = key
                .strip_prefix("--")
                .ok_or_else(|| format!("expected a flag, got {key}"))?;
            if !allowed.contains(&name) {
                return Err(format!("unknown option {key}"));
            }
            let val = iter
                .next()
                .filter(|s| !s.starts_with("--"))
                .ok_or_else(|| format!("missing value for {key}"))?;
            if map.insert(name.to_owned(), val).is_some() {
                return Err(format!("duplicate option {key}"));
            }
        }
        Ok(Self(map))
    }
    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }
    fn require(&self, key: &str) -> Result<&str, String> {
        self.get(key).ok_or_else(|| format!("missing --{key}"))
    }
    fn number<T: FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        self.get(key).map_or(Ok(default), |v| {
            v.parse().map_err(|_| format!("invalid --{key}: {v}"))
        })
    }
}

struct Policy {
    model: Qwen3Model,
    version: u64,
    rng: Sampler,
}
impl Policy {
    fn open(args: &Args, allow_fresh: bool) -> Result<Self, String> {
        let seed = args.number("seed", 42_u64)?;
        let (model, version, rng) = match args.get("model").map(Path::new) {
            Some(path) if path.is_dir() => (load_qwen3(path)?, 0, seed),
            Some(path) => {
                let (model, version, saved_rng) = training_checkpoint::load(path)?;
                (
                    model,
                    version,
                    if args.get("seed").is_some() {
                        seed
                    } else {
                        saved_rng
                    },
                )
            }
            None if allow_fresh => {
                seed_initialization(seed);
                (Qwen3Model::new(Qwen3Config::tiny()), 0, seed)
            }
            None => return Err("missing --model".into()),
        };
        Ok(Self {
            model,
            version,
            rng: Sampler::from_state(rng),
        })
    }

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
    fn save(&self, out: &str) -> Result<(), String> {
        training_checkpoint::save(Path::new(out), &self.model, self.version, self.rng.state())
    }
}

fn tokens(s: &str, vocab: usize) -> Result<Vec<usize>, String> {
    let ids = s
        .split_whitespace()
        .map(|v| {
            v.parse::<usize>()
                .ok()
                .filter(|&id| id < vocab)
                .ok_or_else(|| format!("invalid token {v}, vocabulary size {vocab}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err("empty token sequence".into());
    }
    Ok(ids)
}

fn read_rows<T>(path: &str, parse: impl Fn(&str) -> Result<T, String>) -> Result<Vec<T>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if !line.is_empty() {
            rows.push(parse(line).map_err(|e| format!("{path}:{}: {e}", index + 1))?);
        }
    }
    if rows.is_empty() {
        return Err(format!("{path}: empty dataset"));
    }
    Ok(rows)
}

fn causal_loss(model: &Qwen3Model, row: &[usize]) -> Result<Tensor, String> {
    let t = row.len() - 1;
    let logits = model.forward(&row[..t], 1, t);
    if logits.value().data.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite pretraining logits".into());
    }
    Ok(cross_entropy(&logits, &row[1..], "next_token"))
}

fn corpus_loss(model: &Qwen3Model, rows: &[Vec<usize>]) -> Result<f64, String> {
    let _guard = NoGradGuard::new();
    let mut total = 0.0;
    let mut count = 0;
    for row in rows {
        let n = row.len() - 1;
        total += causal_loss(model, row)?.value().data[0] as f64 * n as f64;
        count += n;
    }
    Ok(total / count as f64)
}

fn train_settings(args: &Args) -> Result<(u64, f32), String> {
    let steps = args.number("steps", 1_u64)?;
    let lr = args.number("lr", 0.02_f32)?;
    if steps == 0 || !lr.is_finite() || lr <= 0.0 {
        return Err("steps and learning rate must be positive and finite".into());
    }
    Ok((steps, lr))
}

fn pretrain(args: Args) -> Result<Value, String> {
    let out = args.require("out")?;
    let (steps, lr) = train_settings(&args)?;
    let mut p = Policy::open(&args, true)?;
    let rows = read_rows(args.require("data")?, |s| {
        let row = tokens(s, p.model.cfg.vocab_size)?;
        if row.len() < 2 {
            return Err("need at least two tokens".into());
        }
        Ok(row)
    })?;
    let before = corpus_loss(&p.model, &rows)?;
    for _ in 0..steps {
        let row = &rows[(p.version % rows.len() as u64) as usize];
        let objective = causal_loss(&p.model, row)?;
        p.step(objective, lr)?;
    }
    let after = corpus_loss(&p.model, &rows)?;
    p.save(out)?;
    Ok(
        json!({"command":"pretrain","policy_version":p.version,"steps":steps,"train_nll_before":before,"train_nll_after":after}),
    )
}

fn generate(args: Args) -> Result<Value, String> {
    let mut p = Policy::open(&args, false)?;
    let prompt = tokens(
        &args.require("prompt")?.replace(',', " "),
        p.model.cfg.vocab_size,
    )?;
    let eos = args
        .get("eos")
        .map(|_| args.number("eos", 0_usize))
        .transpose()?;
    let tr = rollout(
        &p.model,
        &prompt,
        args.number("tokens", 8)?,
        eos,
        p.version,
        &mut p.rng,
    )?;
    Ok(
        json!({"command":"generate","policy_version":p.version,"prompt":prompt,"completion":tr.completion,
        "logprobs":tr.behavior_logprobs,"termination":format!("{:?}",tr.termination)}),
    )
}

struct RewardCase {
    prompt: Vec<usize>,
    answer: Vec<usize>,
}

fn reward_data(path: &str, vocab: usize) -> Result<Vec<RewardCase>, String> {
    read_rows(path, |line| {
        let (prompt, target) = line.split_once('|').ok_or("expected prompt | answer")?;
        let answer = tokens(target, vocab)?;
        Ok(RewardCase {
            prompt: tokens(prompt, vocab)?,
            answer,
        })
    })
}

fn expected_reward(model: &Qwen3Model, cases: &[RewardCase]) -> Result<f64, String> {
    let _guard = NoGradGuard::new();
    let mut sum = 0.0;
    for case in cases {
        let first = case.prompt.len() - 1;
        let mut input = case.prompt.clone();
        input.extend_from_slice(&case.answer[..case.answer.len() - 1]);
        let logits = model.forward(&input, 1, input.len()).value();
        let vocab = model.cfg.vocab_size;
        let mut logp = 0.0;
        for (row, &target) in logits
            .data
            .chunks_exact(vocab)
            .skip(first)
            .zip(&case.answer)
        {
            if row.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite evaluation logits".into());
            }
            logp += f64::from(selected_log_prob(row, target));
        }
        sum += logp.exp();
    }
    Ok(sum / cases.len() as f64)
}

fn train_rl(args: Args) -> Result<Value, String> {
    let out = args.require("out")?;
    let (steps, lr) = train_settings(&args)?;
    let group = args.number("group-size", 8_usize)?;
    if group < 2 {
        return Err("RLOO requires --group-size >= 2".into());
    }
    let mut p = Policy::open(&args, false)?;
    let train = reward_data(args.require("data")?, p.model.cfg.vocab_size)?;
    let eval = args
        .get("eval")
        .map(|path| reward_data(path, p.model.cfg.vocab_size))
        .transpose()?;
    let score_cases = eval.as_deref().unwrap_or(&train);
    let before = expected_reward(&p.model, score_cases)?;
    let mut max_error = 0.0_f32;
    let mut reward_sum = 0.0;
    let mut informative_groups = 0_u64;
    for _ in 0..steps {
        let case = &train[(p.version % train.len() as u64) as usize];
        let trajectories = if case.answer.len() == 1 {
            rollout_one_token_group(&p.model, &case.prompt, group, p.version, &mut p.rng)?
        } else {
            (0..group)
                .map(|_| {
                    rollout(
                        &p.model,
                        &case.prompt,
                        case.answer.len(),
                        None,
                        p.version,
                        &mut p.rng,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        let rewards: Vec<f32> = trajectories
            .iter()
            .map(|tr| {
                if tr.completion == case.answer {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let successes = rewards.iter().sum::<f32>();
        reward_sum += f64::from(successes) / group as f64;
        if successes > 0.0 && successes < group as f32 {
            informative_groups += 1;
        }
        let (objective, error) = rloo_loss(&p.model, &trajectories, &rewards, p.version)?;
        if error > 1e-4 {
            return Err(format!("behavior/replay log-probability mismatch: {error}"));
        }
        max_error = max_error.max(error);
        p.step(objective, lr)?;
    }
    let after = expected_reward(&p.model, score_cases)?;
    p.save(out)?;
    Ok(
        json!({"command":"rl","policy_version":p.version,"steps":steps,"group_size":group,
        "reward_split":if eval.is_some() {"eval"} else {"train"},"expected_reward_before":before,
        "expected_reward_after":after,"sampled_training_reward":reward_sum/steps as f64,
        "groups_with_reward_variation":informative_groups,"max_replay_logp_error":max_error}),
    )
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_default();
    let result = match cmd.as_str() {
        "pretrain" => pretrain(Args::parse(
            args,
            &["model", "out", "data", "steps", "lr", "seed"],
        )?)?,
        "generate" => generate(Args::parse(
            args,
            &["model", "prompt", "tokens", "eos", "seed"],
        )?)?,
        "rl" => train_rl(Args::parse(
            args,
            &[
                "model",
                "out",
                "data",
                "eval",
                "steps",
                "lr",
                "group-size",
                "seed",
            ],
        )?)?,
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            return Ok(());
        }
        _ => return Err(USAGE.into()),
    };
    println!("{result}");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ferric: {e}");
        std::process::exit(2);
    }
}
