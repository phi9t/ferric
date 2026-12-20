//! Row gather and deterministic scatter-add for CPU embedding tensors.
use super::parallel::chunks_mut;

pub fn gather_rows(weight: &[f32], ids: &[usize], width: usize, threads: usize) -> Vec<f32> {
    assert!(width > 0 && weight.len() % width == 0 && threads > 0);
    let mut out = vec![0.0; ids.len().checked_mul(width).expect("gather size overflow")];
    chunks_mut(&mut out, width, threads, |start, chunk| {
        for (dst, &id) in chunk.chunks_exact_mut(width).zip(&ids[start..]) {
            assert!(id < weight.len() / width, "embedding index out of bounds");
            dst.copy_from_slice(&weight[id * width..(id + 1) * width]);
        }
    });
    out
}

/// Each destination row has exactly one writer. Within a row, additions
/// occur in the original token order (including duplicate IDs).
pub fn scatter_add_rows(
    values: &[f32],
    ids: &[usize],
    rows: usize,
    width: usize,
    threads: usize,
) -> Vec<f32> {
    assert!(width > 0 && threads > 0);
    assert_eq!(
        values.len(),
        ids.len().checked_mul(width).expect("scatter size overflow")
    );
    assert!(
        ids.iter().all(|&id| id < rows),
        "embedding index out of bounds"
    );
    let mut out = vec![0.0; rows.checked_mul(width).expect("scatter size overflow")];
    if ids.is_empty() {
        return out;
    }
    if threads == 1 || rows <= 1 {
        for (src, &id) in values.chunks_exact(width).zip(ids) {
            for (d, &s) in out[id * width..(id + 1) * width].iter_mut().zip(src) {
                *d += s;
            }
        }
        return out;
    }
    // Partition by update count rather than vocabulary width. Token IDs
    // are highly skewed (common BPE pieces can own most of the updates).
    // Contiguous destination intervals preserve exclusive row ownership.
    let mut counts = vec![0usize; rows];
    for &id in ids {
        counts[id] += 1;
    }
    let target = ids.len().div_ceil(threads);
    let mut boundaries = vec![0usize];
    let mut seen = 0usize;
    let mut next = target;
    for (id, &count) in counts.iter().enumerate() {
        seen += count;
        if seen >= next && id + 1 < rows && seen < ids.len() {
            boundaries.push(id + 1);
            // A single hot row can cross several quantiles; it cannot be
            // split across writers without changing the addition order.
            next = seen.saturating_add(target);
        }
    }
    boundaries.push(rows);
    let mut buckets = vec![Vec::new(); boundaries.len() - 1];
    for (i, &id) in ids.iter().enumerate() {
        let owner = boundaries.partition_point(|&end| end <= id) - 1;
        buckets[owner].push(i);
    }
    std::thread::scope(|scope| {
        let mut remaining = out.as_mut_slice();
        for (bounds, indices) in boundaries.windows(2).zip(&buckets) {
            let start = bounds[0];
            let (chunk, rest) = remaining.split_at_mut((bounds[1] - start) * width);
            remaining = rest;
            scope.spawn(move || {
                for &i in indices {
                    let id = ids[i] - start;
                    let src = &values[i * width..(i + 1) * width];
                    for (d, &s) in chunk[id * width..(id + 1) * width].iter_mut().zip(src) {
                        *d += s;
                    }
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeat_ids_order_and_empty() {
        let weight = [1., 2., 3., 4., 5., 6., 7., 8.];
        let ids = [2, 0, 2, 2, 3];
        let grad = [1e20, 1., 2., 3., -1e20, 4., 1., 5., 6., 7.];
        for threads in [1, 2, 3, 8] {
            assert_eq!(
                gather_rows(&weight, &ids, 2, threads),
                [5., 6., 1., 2., 5., 6., 5., 6., 7., 8.]
            );
            assert_eq!(
                scatter_add_rows(&grad, &ids, 4, 2, threads),
                [2., 3., 0., 0., 1., 10., 6., 7.]
            );
            assert!(gather_rows(&weight, &[], 2, threads).is_empty());
            assert_eq!(scatter_add_rows(&[], &[], 4, 2, threads), [0.; 8]);
        }
    }
    #[test]
    fn skewed_updates_match_independent_scalar_oracle() {
        let width = 17;
        let rows = 103;
        let ids: Vec<_> = (0..1027)
            .map(|i| if i % 5 != 0 { 1 } else { (i * 13) % rows })
            .collect();
        let values: Vec<_> = (0..ids.len() * width)
            .map(|i| ((i % 31) as f32 - 15.0) * (if i % 7 == 0 { 1e8 } else { 1.0 }))
            .collect();
        let mut expected = vec![0.; rows * width];
        for (i, &id) in ids.iter().enumerate() {
            for j in 0..width {
                expected[id * width + j] += values[i * width + j];
            }
        }
        for threads in [1, 2, 3, 8, 16, 200] {
            assert_eq!(
                scatter_add_rows(&values, &ids, rows, width, threads),
                expected
            );
        }
    }
}
