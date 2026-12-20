//! Checked exclusive prefix offsets for packed token/evaluation sequences.
use super::parallel::chunks_mut;

/// Returns [0, len[0], len[0]+len[1], ...]; overflow is an error by panic.
/// Compute checked block totals, then scan directly from their exclusive bases.
pub fn packed_offsets(lengths: &[usize], threads: usize) -> Vec<usize> {
    assert!(threads > 0);
    let mut offsets = vec![0usize; lengths.len() + 1];
    if lengths.is_empty() {
        return offsets;
    }
    if threads == 1 {
        for (i, &n) in lengths.iter().enumerate() {
            offsets[i + 1] = offsets[i].checked_add(n).expect("packed offset overflow");
        }
        return offsets;
    }
    // First compute the block totals without writing a provisional output.
    // Then emit global offsets directly: one output store per element,
    // rather than a local scan and a second read/modify/write of the output.
    let block = lengths.len().div_ceil(threads);
    let mut totals = vec![0usize; lengths.len().div_ceil(block)];
    chunks_mut(&mut totals, 1, threads, |start, chunk| {
        for (index, total) in chunk.iter_mut().enumerate() {
            let lo = (start + index) * block;
            let hi = (lo + block).min(lengths.len());
            *total = lengths[lo..hi]
                .iter()
                .try_fold(0usize, |sum, &n| sum.checked_add(n))
                .expect("packed offset overflow");
        }
    });
    let mut sum = 0usize;
    for total in &mut totals {
        let size = *total;
        *total = sum;
        sum = sum.checked_add(size).expect("packed offset overflow");
    }
    chunks_mut(&mut offsets[1..], 1, threads, |start, out| {
        let mut sum = totals[start / block];
        // The checked block totals and global total guarantee no overflow.
        for (dst, &len) in out.iter_mut().zip(&lengths[start..]) {
            sum += len;
            *dst = sum;
        }
    });
    offsets
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_and_uneven_partitions() {
        for threads in [1, 2, 3, 8, 32] {
            assert_eq!(packed_offsets(&[], threads), [0]);
            assert_eq!(
                packed_offsets(&[3, 0, 2, 1, 0, 9, 4], threads),
                [0, 3, 3, 5, 6, 6, 15, 19]
            );
        }
    }
    #[test]
    #[should_panic(expected = "packed offset overflow")]
    fn overflow_across_workers() {
        packed_offsets(&[usize::MAX, 1], 2);
    }
}
