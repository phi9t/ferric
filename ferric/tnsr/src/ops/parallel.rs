//! Coarse, scoped CPU work; callers retain ownership of disjoint slices.
//! Avoid launching a thread per row or per token.
pub(crate) fn workers(work: usize, grain: usize) -> usize {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    available.min(8).min(work / grain).max(1)
}

pub(crate) fn chunks_mut<T: Send>(
    output: &mut [T],
    unit: usize,
    threads: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    assert!(unit > 0 && output.len() % unit == 0 && threads > 0);
    let units = output.len() / unit;
    if units == 0 {
        return;
    }
    let block = units.div_ceil(threads) * unit;
    if units <= 1 || threads == 1 {
        f(0, output);
    } else {
        std::thread::scope(|scope| {
            for (i, chunk) in output.chunks_mut(block).enumerate() {
                let f = &f;
                scope.spawn(move || f(i * block / unit, chunk));
            }
        });
    }
}
