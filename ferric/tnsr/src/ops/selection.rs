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

/// Find the kth descending float key with byte histograms. The transformed
/// bit pattern preserves total_cmp including signed zero and NaN payloads.
fn rank_key(x: f32) -> u32 {
    let b = x.to_bits();
    if b >> 31 == 1 {
        !b
    } else {
        b ^ 0x80000000
    }
}
pub fn radix_top_k_rows(scores: &[f32], width: usize, k: usize, workers: usize) -> Vec<usize> {
    assert!(width > 0 && scores.len() % width == 0 && k <= width && workers > 0);
    if k == 0 {
        return vec![];
    }
    let mut result = vec![0; scores.len() / width * k];
    chunks_mut(&mut result, k, workers, |start, out| {
        let mut active = Vec::new();
        for (r, dst) in out.chunks_exact_mut(k).enumerate() {
            let row = &scores[(start + r) * width..(start + r + 1) * width];
            let mut needed = k;
            let mut used = 0;
            active.clear();
            for shift in [24, 16, 8, 0] {
                let digit = |i: usize| ((rank_key(row[i]) >> shift) & 255) as usize;
                let mut hist = [0usize; 256];
                if shift == 24 {
                    for i in 0..width {
                        hist[digit(i)] += 1
                    }
                } else {
                    for &i in &active {
                        hist[digit(i)] += 1
                    }
                }
                let mut cut = 255;
                while needed > hist[cut] {
                    needed -= hist[cut];
                    cut -= 1
                }
                let mut keep = |i: usize| {
                    let d = digit(i);
                    if d > cut {
                        dst[used] = i;
                        used += 1
                    }
                    d == cut
                };
                if shift == 24 {
                    active.extend((0..width).filter(|&i| keep(i)))
                } else {
                    active.retain(|&i| keep(i))
                }
                if active.len() == needed {
                    break;
                }
            }
            dst[used..].copy_from_slice(&active[..needed]);
            dst.sort_unstable_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        }
    });
    result
}
#[test]
fn radix_agrees_with_total_order() {
    let mut x: Vec<_> = (0..1024u32)
        .map(|i| f32::from_bits(i.wrapping_mul(2654435761)))
        .collect();
    x.extend([0., -0., f32::NAN, -f32::NAN, 1., 1., 1., 1.]);
    for k in [0, 1, 32, 512, x.len()] {
        assert_eq!(
            radix_top_k_rows(&x.repeat(2), x.len(), k, 2),
            top_k_rows(&x.repeat(2), x.len(), k, 1)
        );
    }
    assert_eq!(radix_top_k_rows(&[2.; 99], 99, 3, 1), [0, 1, 2]);
}
