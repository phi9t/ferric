//! Reusable workload replay: prepare from a local pretrained Qwen3 checkpoint
//! and GSM8K JSONL, then benchmark actual Ferric operators on the captured data.
//! Raw checkpoint-derived tensors and corpus never belong in git.
use std::{
    fs::{self, File},
    hint::black_box,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};
use tnsr::{
    bpe::Tokenizer,
    grad_mode::NoGradGuard,
    ops::{indexing, loss, scan, segmented, selection},
    qwen3_load::load_qwen3,
};

fn floats(path: &Path, values: &[f32]) {
    let mut out = BufWriter::new(File::create(path).unwrap());
    for &x in values {
        out.write_all(&x.to_le_bytes()).unwrap();
    }
}
fn read_floats(path: &Path) -> Vec<f32> {
    let data = fs::read(path).unwrap();
    assert_eq!(data.len() % 4, 0);
    data.chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect()
}
fn prepare(model_dir: &Path, dataset: &Path, out: &Path) {
    fs::create_dir_all(out).unwrap();
    let tokenizer = Tokenizer::from_files(model_dir).unwrap();
    let texts: Vec<String> = BufReader::new(File::open(dataset).unwrap())
        .lines()
        .map(|line| {
            let v: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
            format!(
                "{}\n{}",
                v["question"].as_str().unwrap(),
                v["answer"].as_str().unwrap()
            )
        })
        .collect();
    let refs: Vec<_> = texts.iter().map(String::as_str).collect();
    let (ids, offsets) = tokenizer.encode_batch_packed(&refs, 4);
    for (i, text) in refs.iter().enumerate() {
        assert_eq!(&ids[offsets[i]..offsets[i + 1]], tokenizer.encode(text));
    }
    let _guard = NoGradGuard::new();
    let model = load_qwen3(model_dir).unwrap();
    let width = model.cfg.hidden_size;
    let vocab = model.cfg.vocab_size;
    assert!(ids.iter().all(|&x| x < vocab));
    let embedding = model.embed_tokens.value();
    floats(&out.join("embedding.f32"), &embedding.data);
    let mut logits = Vec::new();
    let mut scores = Vec::new();
    let mut lengths = Vec::new();
    // Four actual GSM8K examples, first 8 transitions each. Large replay sizes
    // below repeat these model-generated logits and scores, not synthetic RNG.
    for row in 0..4 {
        let ids = &ids[offsets[row]..offsets[row + 1]];
        let t = (ids.len() - 1).min(8);
        let raw = model.forward(&ids[..t], 1, t).value();
        for (r, &target) in raw.data.chunks_exact(vocab).zip(&ids[1..=t]) {
            assert!(r.iter().all(|x| x.is_finite()));
            scores.push(loss::selected_log_prob(r, target));
        }
        logits.extend_from_slice(&raw.data);
        lengths.push(t);
        eprintln!("prepared real forward example {row}, {t} logits rows");
    }
    floats(&out.join("logits.f32"), &logits);
    floats(&out.join("scores.f32"), &scores);
    let metadata = serde_json::json!({"width":width,"vocab":vocab,"ids":ids,"offsets":offsets,"score_lengths":lengths});
    fs::write(
        out.join("metadata.json"),
        serde_json::to_vec(&metadata).unwrap(),
    )
    .unwrap();
    println!(
        "prepared {} dataset rows / {} tokens / {} real logits rows, vocab {vocab}, width {width}",
        refs.len(),
        ids.len(),
        scores.len()
    );
}
fn repeat<T: Clone>(data: &[T], n: usize) -> Vec<T> {
    data.iter().cycle().take(n).cloned().collect()
}
struct Gate {
    control: File,
    ack: BufReader<File>,
}
impl Gate {
    fn open() -> Option<Self> {
        let ctl = std::env::var("FERRIC_PERF_CTL").ok()?;
        let ack = std::env::var("FERRIC_PERF_ACK").unwrap();
        Some(Self {
            control: fs::OpenOptions::new().write(true).open(ctl).unwrap(),
            ack: BufReader::new(File::open(ack).unwrap()),
        })
    }
    fn command(&mut self, cmd: &str) {
        writeln!(&mut self.control, "{cmd}").unwrap();
        self.control.flush().unwrap();
        let mut ack = String::new();
        self.ack.read_line(&mut ack).unwrap();
        assert_eq!(
            ack.trim_matches(|c: char| c.is_whitespace() || c == '\0'),
            "ack"
        );
    }
}
fn measure<T: PartialEq + std::fmt::Debug>(
    name: &str,
    n: usize,
    threads: usize,
    repeats: usize,
    oracle: T,
    run: impl Fn() -> T,
) {
    let actual = run();
    assert!(actual == oracle, "{name} differs from independent oracle");
    drop(actual);
    drop(oracle);
    let mut gate = Gate::open();
    if let Some(gate) = &mut gate {
        gate.command("enable");
    }
    let mut times = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        let out = black_box(run());
        let ns = start.elapsed().as_nanos();
        black_box(&out);
        drop(out);
        times.push(ns);
    }
    if let Some(gate) = &mut gate {
        gate.command("disable");
    }
    times.sort_unstable();
    println!(
        "{name},{threads},{n},{repeats},{},{},{:.4}",
        times[repeats / 2],
        times[0],
        times[repeats / 2] as f64 / n as f64
    );
}
fn run(dir: &Path, op: &str, workers: usize, repeats: usize) {
    let meta: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("metadata.json")).unwrap()).unwrap();
    let width = meta["width"].as_u64().unwrap() as usize;
    let vocab = meta["vocab"].as_u64().unwrap() as usize;
    let ids: Vec<usize> = serde_json::from_value(meta["ids"].clone()).unwrap();
    let offsets: Vec<usize> = serde_json::from_value(meta["offsets"].clone()).unwrap();
    let lengths: Vec<_> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
    match op {
        "loss" | "softmax" => {
            let data = read_floats(&dir.join("logits.f32"));
            let x = repeat(&data, 64 * vocab);
            let targets = &ids[1..65];
            let offsets: Vec<_> = (0..=64).map(|i| i * vocab).collect();
            let mut logs = Vec::new();
            let mut probs = Vec::new();
            let mut selected = Vec::new();
            for (row, &id) in x.chunks_exact(vocab).zip(targets) {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let z = row.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>();
                logs.push(max + z.ln());
                selected.push(row[id] as f64 - max - z.ln());
                if op == "softmax" {
                    probs.extend(row.iter().map(|&v| ((v as f64 - max).exp() / z) as f32));
                }
            }
            if op == "loss" {
                let run = || loss::row_log_probs(black_box(&x), vocab, targets, workers);
                let checked = run();
                assert!(checked
                    .iter()
                    .zip(selected)
                    .all(|(&a, b)| (a - b).abs() < 1e-10));
                measure(op, x.len(), workers, repeats, checked, run);
            } else {
                let run = || loss::segmented_softmax(black_box(&x), &offsets, workers);
                let checked = run();
                assert!(checked
                    .0
                    .iter()
                    .zip(probs)
                    .all(|(&a, b)| (a - b).abs() < 1e-7));
                assert!(checked
                    .1
                    .iter()
                    .zip(logs)
                    .all(|(&a, b)| (a - b).abs() < 1e-10));
                measure(op, x.len(), workers, repeats, checked, run);
            }
        }
        "histogram" => {
            let data = repeat(&ids, 2097152);
            let mut counts = std::collections::HashMap::new();
            for &id in &data {
                *counts.entry(id).or_insert(0usize) += 1;
            }
            measure(op, data.len(), workers, repeats, counts, || {
                tnsr::eval::token_counts(&data, workers)
            });
        }
        "rolling" | "moments" | "compact" => {
            let scores = read_floats(&dir.join("scores.f32"));
            let x = repeat(&scores, 1048576);
            if op == "rolling" {
                let expected = x
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        x[(i + 1).saturating_sub(128)..=i]
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max)
                    })
                    .collect::<Vec<_>>();
                measure(op, x.len(), 1, repeats, expected, || {
                    tnsr::eval::rolling_max(black_box(&x), 128)
                });
            } else if op == "moments" {
                let mean = x.iter().map(|&v| v as f64).sum::<f64>() / x.len() as f64;
                let m2 = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>();
                let run = || {
                    let mut m = tnsr::eval::Moments::default();
                    for &v in black_box(&x) {
                        m.push(v as f64)
                    }
                    (m.mean, m.m2)
                };
                let checked = run();
                assert!((mean - checked.0).abs() < 1e-9 && (m2 - checked.1).abs() < 1e-9 * m2);
                measure(op, x.len(), 1, repeats, checked, run);
            } else {
                let mut expected = vec![vec![]; 8];
                for (i, &id) in ids.iter().enumerate() {
                    if id != ids[0] {
                        expected[id % 8].push(i)
                    }
                }
                measure(op, ids.len(), 1, repeats, expected, || {
                    indexing::compact_buckets(
                        black_box(&ids)
                            .iter()
                            .map(|&id| (id != ids[0]).then_some(id % 8)),
                        8,
                    )
                });
            }
        }
        "scan" => {
            let lens = repeat(&lengths, 2_097_152);
            let mut sum = 0;
            let oracle = std::iter::once(0)
                .chain(lens.iter().map(|&x| {
                    sum += x;
                    sum
                }))
                .collect::<Vec<_>>();
            measure(op, lens.len(), workers, repeats, oracle, || {
                scan::packed_offsets(black_box(&lens), workers)
            });
        }
        "segment" => {
            let actual = read_floats(&dir.join("scores.f32"));
            let lens = repeat(&lengths, 65_536);
            let off = scan::packed_offsets(&lens, 1);
            let scores = repeat(&actual, *off.last().unwrap());
            let oracle: Vec<_> = off
                .windows(2)
                .map(|w| {
                    let mut sum = 0.;
                    for &x in &scores[w[0]..w[1]] {
                        sum += x as f64;
                    }
                    segmented::SumCount {
                        sum,
                        count: w[1] - w[0],
                    }
                })
                .collect();
            measure(op, scores.len(), workers, repeats, oracle, || {
                segmented::segmented_sum_count(black_box(&scores), &off, None, workers)
            });
        }
        "gather" | "scatter" => {
            let weight = read_floats(&dir.join("embedding.f32"));
            let ids = repeat(&ids, 65_536);
            let mut gathered = Vec::with_capacity(ids.len() * width);
            for &id in &ids {
                for i in 0..width {
                    gathered.push(weight[id * width + i]);
                }
            }
            if op == "gather" {
                measure(op, ids.len() * width, workers, repeats, gathered, || {
                    indexing::gather_rows(black_box(&weight), &ids, width, workers)
                });
            } else {
                drop(weight);
                // Upstream gradient of 1/2||embedding(ids)||^2: the gathered
                // embeddings themselves. Duplicate IDs follow corpus frequencies.
                let mut oracle = vec![0.; vocab * width];
                for (i, &id) in ids.iter().enumerate() {
                    for j in 0..width {
                        oracle[id * width + j] += gathered[i * width + j];
                    }
                }
                measure(op, ids.len() * width, workers, repeats, oracle, || {
                    indexing::scatter_add_rows(black_box(&gathered), &ids, vocab, width, workers)
                });
            }
        }
        "radix" | "topk" | "topk_sort" => {
            let actual = read_floats(&dir.join("logits.f32"));
            let scores = repeat(&actual, 128 * vocab);
            let k = 32;
            let full_sort = || {
                let mut out = Vec::new();
                for row in scores.chunks_exact(vocab) {
                    let mut ix: Vec<_> = (0..row.len()).collect();
                    ix.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
                    out.extend_from_slice(&ix[..k]);
                }
                out
            };
            let oracle = full_sort();
            if op == "radix" {
                measure(op, scores.len(), workers, repeats, oracle, || {
                    selection::radix_top_k_rows(black_box(&scores), vocab, k, workers)
                });
            } else if op == "topk" {
                measure(op, scores.len(), workers, repeats, oracle, || {
                    selection::top_k_rows(black_box(&scores), vocab, k, workers)
                });
            } else {
                measure(op, scores.len(), workers, repeats, oracle, full_sort);
            }
        }
        _ => panic!("unknown kernel"),
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    match args[1].as_str() {
        "prepare" => prepare(
            Path::new(&args[2]),
            Path::new(&args[3]),
            Path::new(&args[4]),
        ),
        "run" => run(
            Path::new(&args[2]),
            &args[3],
            args[4].parse().unwrap(),
            args[5].parse().unwrap(),
        ),
        _ => panic!("prepare MODEL GSM8K OUT | run REPLAY OP WORKERS REPEATS"),
    }
}
