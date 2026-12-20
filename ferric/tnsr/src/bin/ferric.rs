//! One native model for causal language modeling, categorical generation, and online RLOO.
use std::collections::BTreeMap;
use std::str::FromStr;

use serde_json::{json, Value};
use tnsr::ops::loss::cross_entropy;
use tnsr::qwen3::Qwen3Model;
use tnsr::rl::Sampler;
use tnsr::tensor::Tensor;

#[path = "ferric/policy.rs"]
mod policy;
use policy::Policy;

const USAGE: &str = "ferric eval --model CHECKPOINT_OR_HF_DIR --data FILE [--window N]\nferric pretrain --data FILE --out FILE [--model CHECKPOINT_OR_HF_DIR] [--steps N --lr RATE --seed N]
ferric generate --model CHECKPOINT_OR_HF_DIR --prompt ID,ID [--tokens N --eos ID --seed N]
ferric rl --model CHECKPOINT_OR_HF_DIR --data FILE --out FILE [--eval FILE --steps N --lr RATE --group-size K --seed N]
Pretraining data: whitespace-separated token IDs, one sequence per line.
Reward data: prompt token IDs | answer token IDs. Reward is exact match at the supplied answer length.
Use --device cpu for the CPU reference, or cuda with a resident-cuda build. Omitting --device preserves configured host GEMM acceleration. On rl, --trace jsonl emits one update per line to stderr.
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

fn corpus_loss(policy: &mut Policy, rows: &[Vec<usize>]) -> Result<f64, String> {
    let mut total = 0.0;
    let mut count = 0;
    for batch in rows.chunks(64) {
        let mut lengths = Vec::with_capacity(batch.len());
        let mut scores = Vec::new();
        for row in batch {
            let segment = policy.score(row, 0)?;
            lengths.push(segment.len());
            scores.extend(segment);
        }
        for summary in score_segments(&scores, &lengths) {
            count += summary.count;
            total -= summary.sum;
        }
    }
    Ok(total / count as f64)
}

fn score_segments(scores: &[f32], lengths: &[usize]) -> Vec<tnsr::ops::segmented::SumCount> {
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8)
        .min(scores.len() / 65_536)
        .max(1);
    let offsets = tnsr::ops::scan::packed_offsets(lengths, 1);
    tnsr::ops::segmented::segmented_sum_count(scores, &offsets, None, workers)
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
        let row = tokens(s, p.vocab)?;
        if row.len() < 2 {
            return Err("need at least two tokens".into());
        }
        Ok(row)
    })?;
    let before = corpus_loss(&mut p, &rows)?;
    for _ in 0..steps {
        let row = &rows[(p.version() % rows.len() as u64) as usize];
        p.pretrain_step(row, lr)?;
    }
    let after = corpus_loss(&mut p, &rows)?;
    p.save(out)?;
    Ok(
        json!({"command":"pretrain","device":p.device(),"policy_version":p.version(),"steps":steps,"train_nll_before":before,"train_nll_after":after}),
    )
}

fn generate(args: Args) -> Result<Value, String> {
    let mut p = Policy::open(&args, false)?;
    let prompt = tokens(&args.require("prompt")?.replace(',', " "), p.vocab)?;
    let eos = args
        .get("eos")
        .map(|_| args.number("eos", 0_usize))
        .transpose()?;
    let mut draws = Sampler::from_state(p.rng.state());
    let generated = p.sample_group(&prompt, args.number("tokens", 8)?, 1, eos, &mut draws)?;
    let tr = &generated.samples()[0];
    Ok(
        json!({"command":"generate","device":p.device(),"policy_version":p.version(),"prompt":prompt,"completion":tr.completion,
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

fn expected_reward(policy: &mut Policy, cases: &[RewardCase]) -> Result<f64, String> {
    let mut sum = 0.0;
    for batch in cases.chunks(64) {
        let mut lengths = Vec::with_capacity(batch.len());
        let mut scores = Vec::new();
        for case in batch {
            let tokens: Vec<_> = case.prompt.iter().chain(&case.answer).copied().collect();
            let segment = policy.score(&tokens, case.prompt.len() - 1)?;
            lengths.push(segment.len());
            scores.extend(segment);
        }
        for summary in score_segments(&scores, &lengths) {
            sum += summary.sum.exp();
        }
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
    let trace = match args.get("trace") {
        None => false,
        Some("jsonl") => true,
        Some(_) => return Err("--trace expects jsonl".into()),
    };
    let mut p = Policy::open(&args, false)?;
    let train = reward_data(args.require("data")?, p.vocab)?;
    let eval = args
        .get("eval")
        .map(|path| reward_data(path, p.vocab))
        .transpose()?;
    let score_cases = eval.as_deref().unwrap_or(&train);
    let before = expected_reward(&mut p, score_cases)?;
    let mut max_error = 0.0_f32;
    let mut reward_sum = 0.0;
    let mut informative_groups = 0_u64;
    let mut h2d_bytes = 0;
    let mut d2h_bytes = 0;
    for _ in 0..steps {
        let case = &train[(p.version() % train.len() as u64) as usize];
        let version = p.version();
        let rng_before = p.rng.state();
        let transfers_before = p.transfers();
        let mut draws = Sampler::from_state(rng_before);
        let batch = p.sample_group(&case.prompt, case.answer.len(), group, None, &mut draws)?;
        let trajectories = batch.samples();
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
        let error = p.update(&batch, &rewards, lr)?;
        p.rng = draws;
        let transfers_after = p.transfers();
        let h2d = transfers_after.0 - transfers_before.0;
        let d2h = transfers_after.1 - transfers_before.1;
        h2d_bytes += h2d;
        d2h_bytes += d2h;
        max_error = max_error.max(error);
        if trace {
            let samples: Vec<_> = trajectories.iter().map(|tr| json!({
                "prompt":tr.prompt, "completion":tr.completion, "behavior_logprobs":tr.behavior_logprobs,
                "policy_version":tr.policy_version, "termination":format!("{:?}",tr.termination),
            })).collect();
            eprintln!(
                "{}",
                json!({
                    "event":"update","device":p.device(), "policy_version_before":version,
                    "policy_version_after":p.version(), "rng_state_before":rng_before,"rng_state_after":p.rng.state(),
                    "trajectories":samples, "rewards":rewards,"max_replay_logp_error":error,
                    "h2d_bytes":(p.device() != "host").then_some(h2d),"d2h_bytes":(p.device() != "host").then_some(d2h),
                })
            );
        }
    }
    let after = expected_reward(&mut p, score_cases)?;
    p.save(out)?;
    let mut result = json!({"command":"rl","device":p.device(),"policy_version":p.version(),"steps":steps,"group_size":group,
        "reward_split":if eval.is_some() {"eval"} else {"train"},"expected_reward_before":before,
        "expected_reward_after":after,"sampled_training_reward":reward_sum/steps as f64,
        "groups_with_reward_variation":informative_groups,"max_replay_logp_error":max_error});
    if let Some(metrics) = p.learning_metrics(h2d_bytes, d2h_bytes, steps) {
        result["resident_metrics"] = metrics;
    }
    Ok(result)
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_default();
    let result = match cmd.as_str() {
        "eval" => evaluate(Args::parse(args, &["model", "data", "window", "device"])?)?,
        "pretrain" => pretrain(Args::parse(
            args,
            &["model", "out", "data", "steps", "lr", "seed", "device"],
        )?)?,
        "generate" => generate(Args::parse(
            args,
            &["model", "prompt", "tokens", "eos", "seed", "device"],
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
                "trace",
                "device",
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

fn evaluate(args: Args) -> Result<Value, String> {
    use tnsr::eval::{rolling_max, token_counts, Moments};
    let width = args.number("window", 128usize)?;
    if width == 0 {
        return Err("window must be positive".into());
    }
    let mut policy = Policy::open(&args, false)?;
    use std::io::BufRead;
    let path = args.require("data")?;
    let file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = std::io::BufReader::new(file).lines().enumerate().peekable();
    let mut rows = 0usize;
    let mut nll = Moments::default();
    let mut peaks = Moments::default();
    let mut freq = BTreeMap::new();
    loop {
        let mut ids = Vec::new();
        for (index, line) in lines.by_ref().take(64) {
            let line = line.map_err(|e| format!("{path}: {e}"))?;
            if line.trim().is_empty() {
                continue;
            }
            let row =
                tokens(&line, policy.vocab).map_err(|e| format!("{path}:{}: {e}", index + 1))?;
            rows += 1;
            if row.len() < 2 {
                return Err("need at least two tokens".into());
            }
            let mut values = policy.score(&row, 0)?;
            for x in &mut values {
                *x = -*x;
                nll.push(*x as f64);
            }
            for x in rolling_max(&values, width) {
                peaks.push(x as f64);
            }
            ids.extend_from_slice(&row[1..]);
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8)
            .min(ids.len() / 32768)
            .max(1);
        for (id, n) in token_counts(&ids, workers) {
            *freq.entry(id).or_insert(0usize) += n;
        }
        if lines.peek().is_none() {
            break;
        }
    }
    if rows == 0 {
        return Err("empty evaluation dataset".into());
    }
    Ok(
        json!({"command":"eval","device":policy.device(),"rows":rows,"tokens":nll.count,"mean_nll":nll.mean,"m2":nll.m2,"mean_rolling_max_nll":peaks.mean,"window":width,"target_counts":freq}),
    )
}
