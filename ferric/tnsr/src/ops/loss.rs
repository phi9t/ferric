//! Token log-probabilities and mean softmax cross-entropy over the last axis.
//!
//! The same max-shifted normalization scores actions during generation,
//! differentiates sampled actions during replay, and trains on labeled tokens.

use crate::autograd::{BackwardCtx, BackwardRecipe, GradEdge, GradTarget, OpKind};
use crate::tensor::{Shape, Tensor, TensorValue};

struct RowNormalizer {
    max: f64,
    log_sum: f64,
}

impl RowNormalizer {
    fn new(row: &[f32]) -> Self {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        assert!(max.is_finite(), "logits need a finite maximum");
        let pivot = row.iter().position(|&x| f64::from(x) == max).unwrap();
        // Keep the leading 1 separate to retain tiny tails in log(1 + tail).
        let tail: f64 = row[..pivot]
            .iter()
            .chain(&row[pivot + 1..])
            .map(|&x| (f64::from(x) - max).exp())
            .sum();
        assert!(tail.is_finite(), "logits contain NaN");
        Self {
            max,
            log_sum: tail.ln_1p(),
        }
    }

    fn log_prob(&self, logit: f32) -> f64 {
        (f64::from(logit) - self.max) - self.log_sum
    }
}

/// Score one selected token in a vocabulary row. Individual masked logits
/// may be negative infinity. At least one token must have positive mass.
pub fn selected_log_prob(row: &[f32], token: usize) -> f32 {
    RowNormalizer::new(row).log_prob(row[token]) as f32
}

/// Score several actions drawn from a single row using one normalization.
pub(crate) fn selected_log_probs_in_row(row: &[f32], actions: &[usize]) -> Vec<f32> {
    let normalizer = RowNormalizer::new(row);
    actions
        .iter()
        .map(|&i| normalizer.log_prob(row[i]) as f32)
        .collect()
}

#[derive(Clone, Copy)]
enum Reduction {
    Tokenwise,
    MeanNegative,
}

struct LogProbabilityBackward {
    reduction: Reduction,
    probabilities: Vec<f32>,
    targets: Vec<usize>,
    logits: GradTarget,
}

impl BackwardRecipe for LogProbabilityBackward {
    fn backward(&self, grad_outputs: &[TensorValue], _ctx: &mut BackwardCtx) -> Vec<GradEdge> {
        let upstream = &grad_outputs[0].data;
        let shape = &self.logits.shape;
        let vocab = *shape.0.last().unwrap();
        let mut grad = vec![0.0; self.probabilities.len()];
        for (i, &token) in self.targets.iter().enumerate() {
            let scale = match self.reduction {
                Reduction::Tokenwise => upstream[i],
                Reduction::MeanNegative => -upstream[0] / self.targets.len() as f32,
            };
            let start = i * vocab;
            // Sum other probabilities directly so 1-p(token) is accurate
            // even when p(token) rounds to exactly 1 in f32.
            let mut other_mass = 0.0_f64;
            for (j, &p) in self.probabilities[start..start + vocab].iter().enumerate() {
                if j != token {
                    grad[start + j] = -scale * p;
                    other_mass += f64::from(p);
                }
            }
            grad[start + token] = (f64::from(scale) * other_mass) as f32;
        }
        vec![GradEdge {
            target: self.logits.clone(),
            grad: TensorValue::from_vec(shape.clone(), grad),
        }]
    }
}

fn score(logits: &Tensor, targets: &[usize], name: &str, reduction: Reduction) -> Tensor {
    let value = logits.value();
    let (vocab, leading) = value
        .shape
        .0
        .split_last()
        .expect("logits need a vocabulary axis");
    let vocab = *vocab;
    assert!(vocab > 0, "empty logits vocabulary");
    assert_eq!(
        value.data.len() / vocab,
        targets.len(),
        "one target per logits row"
    );

    let track = crate::grad_mode::is_enabled_and_any_requires_grad(&[logits]);
    let data: &[f32] = value.data.as_ref();
    let workers = super::parallel::workers(data.len(), 262144);
    let mut probabilities = track.then(|| vec![0.; data.len()]);
    let scores = if let Some(cache) = &mut probabilities {
        let mut scores = vec![0.; targets.len()];
        let block = targets.len().div_ceil(workers).max(1);
        std::thread::scope(|scope| {
            for (i, (out, probs)) in scores
                .chunks_mut(block)
                .zip(cache.chunks_mut(block * vocab))
                .enumerate()
            {
                let mut work = move || {
                    for (j, (score, dst)) in out
                        .iter_mut()
                        .zip(probs.chunks_exact_mut(vocab))
                        .enumerate()
                    {
                        let r = i * block + j;
                        let row = &data[r * vocab..(r + 1) * vocab];
                        let normalizer = RowNormalizer::new(row);
                        *score = normalizer.log_prob(row[targets[r]]);
                        for (p, &x) in dst.iter_mut().zip(row) {
                            *p = normalizer.log_prob(x).exp() as f32;
                        }
                    }
                };
                if workers == 1 {
                    work()
                } else {
                    scope.spawn(work);
                }
            }
        });
        scores
    } else {
        row_log_probs(data, vocab, targets, workers)
    };

    let (kind, output) = match reduction {
        Reduction::MeanNegative => {
            assert!(
                !scores.is_empty(),
                "cross_entropy needs at least one target"
            );
            let mean = -scores.iter().sum::<f64>() / scores.len() as f64;
            (
                OpKind::CrossEntropy,
                TensorValue::from_vec(Shape(vec![1]), vec![mean as f32]),
            )
        }
        Reduction::Tokenwise => {
            let values = scores.into_iter().map(|x| x as f32).collect();
            (
                OpKind::SelectedLogProbs,
                TensorValue::from_vec(Shape(leading.to_vec()), values),
            )
        }
    };

    let recipe = probabilities.map(|probabilities| {
        Box::new(LogProbabilityBackward {
            reduction,
            probabilities,
            targets: targets.to_vec(),
            logits: logits.grad_target(),
        }) as Box<dyn BackwardRecipe>
    });
    crate::ops::finish_op(kind, name, &[logits], output, recipe, vec![])
}

/// One selected-token log-probability per row. The output preserves the leading
/// dimensions, e.g. [B,T,V] logits produce [B,T] scores.
pub fn selected_log_probs(logits: &Tensor, targets: &[usize], name: &str) -> Tensor {
    score(logits, targets, name, Reduction::Tokenwise)
}

/// Mean negative log-probability of the target tokens, returned as shape [1].
pub fn cross_entropy(logits: &Tensor, targets: &[usize], name: &str) -> Tensor {
    score(logits, targets, name, Reduction::MeanNegative)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::Engine;
    use crate::ops::basic;

    #[test]
    fn rare_targets_have_finite_loss_and_the_corresponding_derivative() {
        let logits = Tensor::from_value(
            TensorValue::from_vec(Shape(vec![1, 2]), vec![1000.0, -1000.0]),
            true,
        );
        let loss = cross_entropy(&logits, &[1], "ce");
        assert_eq!(loss.value().data[0], 2000.0);
        Engine::new().backward(&loss);
        assert_eq!(logits.grad().unwrap().data.as_slice(), &[1.0, -1.0]);
    }

    #[test]
    fn tokenwise_vjp_masks_a_row_and_accepts_signed_advantages() {
        let logits = Tensor::from_value(
            TensorValue::from_vec(Shape(vec![1, 3, 2]), vec![0.0; 6]),
            true,
        );
        let scores = selected_log_probs(&logits, &[0, 1, 0], "chosen");
        assert_eq!(scores.shape(), Shape(vec![1, 3]));
        let weights =
            Tensor::from_value_no_grad(TensorValue::from_vec(scores.shape(), vec![0.0, -3.0, 2.0]));
        let loss = basic::sum(&basic::mul(&scores, &weights, "weight"), "sum");
        Engine::new().backward(&loss);
        assert_eq!(
            logits.grad().unwrap().data.as_slice(),
            &[0.0, 0.0, 1.5, -1.5, 1.0, -1.0],
        );
    }

    #[test]
    fn near_certain_action_retains_the_small_loss_and_gradient() {
        let logits = Tensor::from_value(
            TensorValue::from_vec(Shape(vec![1, 2]), vec![50.0, 0.0]),
            true,
        );
        let loss = cross_entropy(&logits, &[0], "ce");
        let tail = (-50.0_f64).exp() as f32;
        assert!((loss.value().data[0] / tail - 1.0).abs() < 1e-6);
        Engine::new().backward(&loss);
        let grad = logits.grad().unwrap();
        assert!((grad.data[0] / -tail - 1.0).abs() < 1e-6);
        assert!((grad.data[1] / tail - 1.0).abs() < 1e-6);
    }

    #[test]
    fn equal_large_logits_keep_log_two_with_a_masked_token() {
        let row = [1e20, f32::NEG_INFINITY, 1e20];
        assert_eq!(selected_log_prob(&row, 2), -std::f32::consts::LN_2);
        assert_eq!(selected_log_prob(&row, 1), f32::NEG_INFINITY);
    }
}

/// Normalize one sparse attention segment without allocating extra buffers.
pub(crate) fn normalize_segment(row: &mut [f32]) -> f64 {
    if row.iter().all(|&x| x == f32::NEG_INFINITY) {
        row.fill(0.);
        return f64::NEG_INFINITY;
    }
    let norm = RowNormalizer::new(row);
    for x in row {
        *x = norm.log_prob(*x).exp() as f32;
    }
    norm.max + norm.log_sum
}

/// Independent ragged softmax rows and log partitions. Empty or entirely
/// masked rows contribute zero probability and log partition -infinity.
pub fn segmented_softmax(x: &[f32], offsets: &[usize], workers: usize) -> (Vec<f32>, Vec<f64>) {
    assert_eq!(offsets.first(), Some(&0));
    assert_eq!(offsets.last(), Some(&x.len()));
    assert!(offsets.windows(2).all(|p| p[0] <= p[1]));
    let mut logs = vec![f64::NEG_INFINITY; offsets.len() - 1];
    let mut probs = vec![0.; x.len()];
    assert!(workers > 0);
    if logs.is_empty() {
        return (probs, logs);
    }
    let block = logs.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let mut rest = probs.as_mut_slice();
        for (b, chunk) in logs.chunks_mut(block).enumerate() {
            let start = b * block;
            let base = offsets[start];
            let (out, tail) = rest.split_at_mut(offsets[start + chunk.len()] - base);
            rest = tail;
            let mut work = move || {
                for (i, log) in chunk.iter_mut().enumerate() {
                    let lo = offsets[start + i];
                    let hi = offsets[start + i + 1];
                    let row = &mut out[lo - base..hi - base];
                    row.copy_from_slice(&x[lo..hi]);
                    *log = normalize_segment(row);
                }
            };
            if workers == 1 {
                work()
            } else {
                scope.spawn(work);
            }
        }
    });
    (probs, logs)
}

/// Fused normalization and target scoring. The autograd path additionally
/// stores probabilities. Evaluation allocates only one score per row.
pub fn row_log_probs(x: &[f32], width: usize, targets: &[usize], workers: usize) -> Vec<f64> {
    assert!(width > 0);
    assert_eq!(x.len(), targets.len().checked_mul(width).unwrap());
    let mut scores = vec![0.; targets.len()];
    super::parallel::chunks_mut(&mut scores, 1, workers, |start, out| {
        for (i, dst) in out.iter_mut().enumerate() {
            let r = start + i;
            let row = &x[r * width..(r + 1) * width];
            *dst = RowNormalizer::new(row).log_prob(row[targets[r]]);
        }
    });
    scores
}

#[test]
fn ragged_normalization_oracle() {
    let x = [1000., 1001., f32::NEG_INFINITY, f32::NEG_INFINITY, -7.];
    for n in [1, 3, 8] {
        let (p, l) = segmented_softmax(&x, &[0, 0, 3, 4, 5], n);
        assert_eq!(p, [0.26894143, 0.7310586, 0., 0., 1.]);
        assert_eq!(l[0], f64::NEG_INFINITY);
        assert_eq!(l[2], l[0]);
        assert!((l[1] - 1001. - (-1f64).exp().ln_1p()).abs() < 1e-12);
        assert_eq!(l[3], -7.);
        let v = row_log_probs(&[1000., 1001., -1., -1.], 2, &[0, 1], n);
        assert!((v[0] + 1. + (-1f64).exp().ln_1p()).abs() < 1e-12);
        assert_eq!(v[1], -2f64.ln());
    }
}

#[test]
fn wide_training_matches_uniform_softmax_gradient() {
    let width = 131072;
    let logits = Tensor::from_value(
        TensorValue::from_vec(Shape(vec![4, width]), vec![0.; 4 * width]),
        true,
    );
    let targets = [0, 1, width - 1, 73];
    let loss = cross_entropy(&logits, &targets, "wide");
    assert_eq!(loss.value().data[0], (width as f64).ln() as f32);
    crate::autograd::Engine::new().backward(&loss);
    let g = logits.grad().unwrap();
    for (r, &target) in targets.iter().enumerate() {
        for j in 0..width {
            let expected = (1. / width as f32 - if j == target { 1. } else { 0. }) / 4.;
            assert_eq!(g.data[r * width + j], expected);
        }
    }
}
