//! Corpus diagnostics. Accumulate in f64 and reset windows at document boundaries.
use std::collections::{HashMap, VecDeque};
#[derive(Default, Debug, Clone, Copy)]
pub struct Moments {
    pub count: u64,
    pub mean: f64,
    pub m2: f64,
}
impl Moments {
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (x - self.mean);
    }
    pub fn merge(&mut self, b: Self) {
        if b.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = b;
            return;
        }
        let n = self.count + b.count;
        let delta = b.mean - self.mean;
        self.m2 += b.m2 + delta * delta * self.count as f64 * b.count as f64 / n as f64;
        self.mean += delta * b.count as f64 / n as f64;
        self.count = n;
    }
}
/// End-inclusive trailing maxima, with short prefixes. Each index enters
/// and leaves the deque at most once.
pub fn rolling_max(xs: &[f32], width: usize) -> Vec<f32> {
    assert!(width > 0);
    let mut q = VecDeque::<usize>::new();
    xs.iter()
        .enumerate()
        .map(|(i, &x)| {
            assert!(x.is_finite());
            if q.front().is_some_and(|&j| i - j >= width) {
                q.pop_front();
            }
            while q.back().is_some_and(|&j| xs[j] <= x) {
                q.pop_back();
            }
            q.push_back(i);
            xs[q[0]]
        })
        .collect()
}
/// Shard-local maps avoid locks in the token loop.
pub fn token_counts(ids: &[usize], workers: usize) -> HashMap<usize, usize> {
    assert!(workers > 0);
    if ids.is_empty() {
        return HashMap::new();
    }
    let mut maps = vec![HashMap::new(); workers.min(ids.len())];
    let block = ids.len().div_ceil(maps.len());
    let n = maps.len();
    crate::ops::parallel::chunks_mut(&mut maps, 1, n, |start, out| {
        let lo = (start * block).min(ids.len());
        for &id in &ids[lo..(lo + block).min(ids.len())] {
            *out[0].entry(id).or_insert(0) += 1;
        }
    });
    let mut maps = maps.into_iter();
    let mut result = maps.next().unwrap();
    for m in maps {
        for (id, n) in m {
            *result.entry(id).or_default() += n
        }
    }
    result
}
#[test]
fn diagnostics() {
    let x = [1., 4., 4., 2., 0., 9., 3.];
    for k in 1..10 {
        let expected: Vec<_> = (0..x.len())
            .map(|i| {
                x[(i + 1).saturating_sub(k)..=i]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max)
            })
            .collect();
        assert_eq!(rolling_max(&x, k), expected);
    }
    let mut a = Moments::default();
    let mut b = a;
    for v in [1., 2.] {
        a.push(v)
    }
    for v in [3., 4.] {
        b.push(v)
    }
    a.merge(b);
    assert_eq!((a.count, a.mean, a.m2), (4, 2.5, 5.));
    for n in 1..9 {
        assert_eq!(
            token_counts(&[1, 2, 4, 1, 1, 2], n),
            HashMap::from([(1, 3), (2, 2), (4, 1)])
        );
    }
}
