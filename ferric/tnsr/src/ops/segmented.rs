//! Ragged per-example score aggregation. Accumulate f32 scores in f64,
//! preserving the order inside each segment independently of worker count.
use super::parallel::chunks_mut;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SumCount {
    pub sum: f64,
    pub count: usize,
}

/// Offsets must start at zero, be nondecreasing and end at scores.len().
/// Nonzero mask entries are included; masked NaNs do not enter the sum.
pub fn segmented_sum_count(
    scores: &[f32],
    offsets: &[usize],
    mask: Option<&[u8]>,
    threads: usize,
) -> Vec<SumCount> {
    assert!(threads > 0);
    assert_eq!(offsets.first(), Some(&0));
    assert_eq!(offsets.last(), Some(&scores.len()));
    assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
    if let Some(mask) = mask {
        assert_eq!(mask.len(), scores.len());
    }
    let mut out = vec![SumCount::default(); offsets.len() - 1];
    chunks_mut(&mut out, 1, threads, |start, chunk| {
        for (i, dst) in chunk.iter_mut().enumerate() {
            let lo = offsets[start + i];
            let hi = offsets[start + i + 1];
            match mask {
                None => {
                    *dst = SumCount {
                        sum: scores[lo..hi].iter().map(|&x| f64::from(x)).sum(),
                        count: hi - lo,
                    }
                }
                Some(mask) => {
                    for (&x, &keep) in scores[lo..hi].iter().zip(&mask[lo..hi]) {
                        if keep != 0 {
                            dst.sum += f64::from(x);
                            dst.count += 1;
                        }
                    }
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_and_masked_nan() {
        for threads in [1, 2, 4, 20] {
            assert_eq!(
                segmented_sum_count(
                    &[1., f32::NAN, -3., 5.],
                    &[0, 0, 3, 4],
                    Some(&[1, 0, 2, 1]),
                    threads
                ),
                [
                    SumCount { sum: 0., count: 0 },
                    SumCount { sum: -2., count: 2 },
                    SumCount { sum: 5., count: 1 }
                ]
            );
        }
    }
}
