//! Tensor data structures and storage.
//!
//! Book reference: Ch.4 — activations have shape `[B,T,D]` (batch × seq × d_model),
//! weight matrices have shape `[D_in, D_out]`.
//! <https://jax-ml.github.io/scaling-book/transformers/>
//!
//! `Tensor` is an `Rc<RefCell<TensorInner>>` — single-threaded, interior-mutable.
//! `TensorValue` is a shaped view of contiguous FP32 host storage.
//! `Shape` is a newtype over `Vec<usize>` with `numel()` and `bytes_f32()` helpers.

use std::cell::RefCell;
use std::rc::Rc;

mod host_f32;
pub use host_f32::{HostF32, HostViewStamp};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dtensor::{Layout, ParallelDims5D};

static TENSOR_ID_COUNTER: AtomicUsize = AtomicUsize::new(0);

pub fn fresh_tensor_id() -> TensorId {
    TensorId(TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub usize);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape(pub Vec<usize>);

impl Shape {
    /// Multiply runtime extents without wrapping.
    ///
    /// Any zero extent makes the shape empty, even when nonzero factors would
    /// overflow if multiplied first. An empty extent list is a scalar and has
    /// one element.
    pub fn checked_product(extents: &[usize]) -> Option<usize> {
        if extents.contains(&0) {
            return Some(0);
        }
        extents
            .iter()
            .try_fold(1usize, |product, &extent| product.checked_mul(extent))
    }

    /// Return the element count, or `None` when multiplying extents overflows.
    pub fn checked_numel(&self) -> Option<usize> {
        Self::checked_product(&self.0)
    }

    /// Return the element count, panicking deterministically on overflow.
    pub fn numel(&self) -> usize {
        self.checked_numel().expect("shape: element count overflow")
    }

    /// Return the f32 storage size in bytes, or `None` on overflow.
    pub fn checked_bytes_f32(&self) -> Option<usize> {
        self.checked_numel()?
            .checked_mul(std::mem::size_of::<f32>())
    }

    /// Return the f32 storage size in bytes, panicking on overflow.
    pub fn bytes_f32(&self) -> usize {
        self.checked_bytes_f32()
            .expect("shape: f32 byte size overflow")
    }
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[")?;
        for (i, d) in self.0.iter().enumerate() {
            if i > 0 {
                write!(f, ",")?;
            }
            write!(f, "{}", d)?;
        }
        write!(f, "]")
    }
}

#[derive(Clone)]
pub struct TensorValue {
    pub shape: Shape,
    pub data: HostF32,
}

impl TensorValue {
    pub fn zeros(shape: Shape) -> Self {
        let n = shape.numel();
        Self {
            shape,
            data: vec![0.0_f32; n].into(),
        }
    }

    pub fn from_vec(shape: Shape, data: Vec<f32>) -> Self {
        assert_eq!(shape.numel(), data.len());
        Self {
            shape,
            data: data.into(),
        }
    }

    pub fn bytes(&self) -> usize {
        self.shape.bytes_f32()
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        self.data.make_mut()
    }

    /// Reshape a contiguous interval starting at an element offset in this view.
    pub fn contiguous_view(&self, offset: usize, shape: Shape) -> Result<Self, &'static str> {
        let len = shape.checked_numel().ok_or("view shape overflows")?;
        let data = self
            .data
            .subview(offset, len)
            .ok_or("view exceeds parent storage")?;
        Ok(Self { shape, data })
    }
}

pub struct AutogradMeta {
    pub requires_grad: bool,
    pub is_leaf: bool,
    pub grad: Option<TensorValue>,
    pub producer: Option<crate::autograd::OpCallRef>,
}

pub struct TensorInner {
    pub id: TensorId,
    pub value: TensorValue,
    pub version: u64,
    pub autograd: AutogradMeta,
    pub layout_meta: Option<TensorLayoutMeta>,
}

#[derive(Clone)]
pub struct Tensor {
    pub inner: Rc<RefCell<TensorInner>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorLayoutMeta {
    pub global_shape: Shape,
    pub layout: Layout,
    pub dims: ParallelDims5D,
    pub rank: usize,
}

impl Tensor {
    pub fn from_value(value: TensorValue, requires_grad: bool) -> Self {
        let id = fresh_tensor_id();
        Tensor {
            inner: Rc::new(RefCell::new(TensorInner {
                id,
                value,
                version: 0,
                autograd: AutogradMeta {
                    requires_grad,
                    is_leaf: true,
                    grad: None,
                    producer: None,
                },
                layout_meta: None,
            })),
        }
    }

    pub fn from_value_no_grad(value: TensorValue) -> Self {
        Self::from_value(value, false)
    }

    /// Return a cheap immutable snapshot of this tensor's current value.
    pub fn value(&self) -> TensorValue {
        self.inner.borrow().value.clone()
    }

    /// Whether two handles refer to the same tensor storage and autograd node.
    pub fn shares_storage_with(&self, other: &Tensor) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }

    /// Identity of the operation that produced this tensor, if any.
    pub fn producer_id(&self) -> Option<crate::autograd::OpCallId> {
        self.inner
            .borrow()
            .autograd
            .producer
            .as_ref()
            .map(|producer| producer.id)
    }

    pub fn zeros(shape: &[usize]) -> Self {
        let shape = Shape(shape.to_vec());
        Self::from_value(TensorValue::zeros(shape), false)
    }

    pub fn randn(shape: &[usize]) -> Self {
        let s = Shape(shape.to_vec());
        let n = s.numel();
        let data = xorshift_normal(n);
        Self::from_value(TensorValue::from_vec(s, data), false)
    }

    pub fn randn_scaled(shape: &[usize], scale: f32) -> Self {
        let s = Shape(shape.to_vec());
        let n = s.numel();
        let data: Vec<f32> = xorshift_normal(n).into_iter().map(|v| v * scale).collect();
        Self::from_value(TensorValue::from_vec(s, data), false)
    }

    pub fn requires_grad(self) -> Self {
        self.inner.borrow_mut().autograd.requires_grad = true;
        self
    }

    pub fn set_requires_grad(&self, req: bool) {
        self.inner.borrow_mut().autograd.requires_grad = req;
    }

    pub fn grad(&self) -> Option<TensorValue> {
        self.inner.borrow().autograd.grad.clone()
    }

    pub fn grad_stats(&self) -> Option<TensorStats> {
        let inner = self.inner.borrow();
        inner.autograd.grad.as_ref().map(tensor_value_stats)
    }

    pub fn with_layout_meta(self, meta: TensorLayoutMeta) -> Self {
        self.inner.borrow_mut().layout_meta = Some(meta);
        self
    }

    pub fn layout_meta(&self) -> Option<TensorLayoutMeta> {
        self.inner.borrow().layout_meta.clone()
    }

    pub fn shape(&self) -> Shape {
        self.inner.borrow().value.shape.clone()
    }

    /// Return the current number of runtime dimensions without cloning shape storage.
    pub fn rank(&self) -> usize {
        self.inner.borrow().value.shape.0.len()
    }

    /// Return one current runtime extent without cloning shape storage.
    ///
    /// Panics when `index` is outside the tensor's current rank.
    pub fn dim(&self, index: usize) -> usize {
        self.inner.borrow().value.shape.0[index]
    }

    pub fn id(&self) -> TensorId {
        self.inner.borrow().id
    }

    pub fn grad_target(&self) -> crate::autograd::GradTarget {
        let inner = self.inner.borrow();
        crate::autograd::GradTarget {
            id: inner.id,
            shape: inner.value.shape.clone(),
            requires_grad: inner.autograd.requires_grad,
            producer: inner.autograd.producer.clone(),
            leaf: if inner.autograd.is_leaf {
                Some(Rc::downgrade(&self.inner))
            } else {
                None
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorStats {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std: f32,
    pub nan_count: usize,
    pub inf_count: usize,
    pub numel: usize,
}

pub fn tensor_value_stats(v: &TensorValue) -> TensorStats {
    let data = v.data.as_ref();
    let n = data.len();
    if n == 0 {
        return TensorStats {
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            std: 0.0,
            nan_count: 0,
            inf_count: 0,
            numel: 0,
        };
    }
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut sum = 0.0f64;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &x in data {
        if x.is_nan() {
            nan_count += 1;
        } else if x.is_infinite() {
            inf_count += 1;
        } else {
            sum += x as f64;
            if x < min {
                min = x;
            }
            if x > max {
                max = x;
            }
        }
    }
    let mean = (sum / n as f64) as f32;
    let mut var_sum = 0.0f64;
    for &x in data {
        if x.is_finite() {
            let d = x as f64 - mean as f64;
            var_sum += d * d;
        }
    }
    let std = (var_sum / n as f64).sqrt() as f32;
    TensorStats {
        min,
        max,
        mean,
        std,
        nan_count,
        inf_count,
        numel: n,
    }
}

thread_local! {
    static RNG: std::cell::Cell<u64> = const { std::cell::Cell::new(0x_dead_beef_cafe_1234) };
}

/// Start the current thread's parameter initialization stream. The zero seed
/// maps to the original nonzero state because xorshift has a fixed point at zero.
pub fn seed_initialization(seed: u64) {
    RNG.with(|rng| {
        rng.set(if seed == 0 {
            0x_dead_beef_cafe_1234
        } else {
            seed
        })
    });
}

fn xorshift_normal(n: usize) -> Vec<f32> {
    use std::cell::Cell;

    fn next(rng: &Cell<u64>) -> u64 {
        let mut x = rng.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rng.set(x);
        x
    }

    fn to_unit(x: u64) -> f32 {
        // upper 24 bits -> [0, 1)
        (x >> 40) as f32 / (1u64 << 24) as f32
    }

    let mut data = Vec::with_capacity(n);
    RNG.with(|rng| {
        let mut i = 0;
        while i < n {
            let u1 = to_unit(next(rng)).max(1e-7);
            let u2 = to_unit(next(rng));
            let mag = (-2.0 * u1.ln()).sqrt();
            let z0 = mag * (2.0 * std::f32::consts::PI * u2).cos();
            let z1 = mag * (2.0 * std::f32::consts::PI * u2).sin();
            data.push(z0);
            if i + 1 < n {
                data.push(z1);
            }
            i += 2;
        }
        data.truncate(n);
    });
    data
}

#[cfg(test)]
mod view_tests {
    use super::*;

    #[test]
    fn nested_contiguous_views_refine_slices_and_writes_detach() {
        // A plain independent slice is the value specification. Exercise every
        // pair of nested intervals, including empty subviews at both edges.
        for n in 0..=8 {
            let values: Vec<f32> = (0..n).map(|i| i as f32).collect();
            let source = TensorValue::from_vec(Shape(vec![n]), values.clone());
            for start in 0..=n {
                for end in start..=n {
                    let parent = source
                        .contiguous_view(start, Shape(vec![end - start]))
                        .unwrap();
                    for lo in 0..=end - start {
                        for hi in lo..=end - start {
                            let mut child =
                                parent.contiguous_view(lo, Shape(vec![hi - lo])).unwrap();
                            assert_eq!(child.data.as_slice(), &values[start + lo..start + hi]);
                            assert_eq!(child.data.as_ptr(), source.data[start + lo..].as_ptr());
                            let before = child.clone();
                            let stamp = child.data.stamp();
                            child.data_mut().fill(-1.);
                            assert!(!stamp.matches(&child.data));
                            assert_eq!(before.data.as_slice(), &values[start + lo..start + hi]);
                            assert_eq!(parent.data.as_slice(), &values[start..end]);
                            assert_eq!(source.data.as_slice(), values.as_slice());
                            assert!(child.data.iter().all(|&v| v == -1.));
                        }
                    }
                    assert!(parent
                        .contiguous_view(end - start + 1, Shape(vec![0]))
                        .is_err());
                }
            }
            assert!(source.contiguous_view(usize::MAX, Shape(vec![1])).is_err());
            assert!(source
                .contiguous_view(0, Shape(vec![usize::MAX, 2]))
                .is_err());
        }
    }
}
