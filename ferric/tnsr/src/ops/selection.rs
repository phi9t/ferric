//! Deterministic CPU top-k for routing, sparse attention and vocabulary rows.
use super::parallel::chunks_mut;

/// Descending IEEE total order, then increasing index (also for ties/NaNs).
pub fn retain_top_k(candidates: &mut Vec<(usize, f32)>, k: usize) {
    let order =
        |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if k == 0 {
        candidates.clear();
        return;
    }
    if k < candidates.len() {
        candidates.select_nth_unstable_by(k, order);
        candidates.truncate(k);
    }
    candidates.sort_unstable_by(order);
}

/// Top-k indices for independent dense rows. No full-vocabulary sort.
pub fn top_k_rows(scores: &[f32], width: usize, k: usize, threads: usize) -> Vec<usize> {
    assert!(width > 0 && scores.len() % width == 0 && k <= width && threads > 0);
    if k == 0 {
        return Vec::new();
    }
    let mut out = vec![0; scores.len() / width * k];
    chunks_mut(&mut out, k, threads, |start, chunk| {
        let mut candidates = Vec::with_capacity(width);
        for (i, dst) in chunk.chunks_exact_mut(k).enumerate() {
            let row = start + i;
            candidates.clear();
            candidates.extend(
                scores[row * width..(row + 1) * width]
                    .iter()
                    .copied()
                    .enumerate(),
            );
            retain_top_k(&mut candidates, k);
            for (d, &(id, _)) in dst.iter_mut().zip(&candidates) {
                *d = id;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_sort_with_ties_signed_zero_and_nan() {
        let scores = [f32::NAN, 2., 2., -0., 0., f32::NEG_INFINITY, 9., -f32::NAN];
        let mut expected: Vec<_> = scores.iter().copied().enumerate().collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for k in 0..=scores.len() {
            for threads in [1, 2, 5] {
                let data = scores.repeat(7);
                assert_eq!(
                    top_k_rows(&data, scores.len(), k, threads),
                    expected[..k]
                        .iter()
                        .map(|x| x.0)
                        .collect::<Vec<_>>()
                        .repeat(7)
                );
            }
        }
    }
}
