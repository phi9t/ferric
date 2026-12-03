//! Dense matrix multiplication with autograd.
//!
//! Book reference: Ch.4 "Matrix Multiplication FLOPs",
//! <https://jax-ml.github.io/scaling-book/transformers/>
//!
//! For Y = X·W where X is (M×K) and W is (K×N):
//!   fwd:   2·M·K·N  FLOPs
//!   ∂L/∂X = (∂L/∂Y)·Wᵀ  →  2·M·K·N  FLOPs  (`raw_linear_dx`)
//!   ∂L/∂W = Xᵀ·(∂L/∂Y)  →  2·M·K·N  FLOPs  (`raw_linear_dw`)
//! Total training cost: 3× fwd per parameter update pass.

use crate::autograd::{BackwardCtx, BackwardRecipe, GradEdge, GradTarget, OpKind};
use crate::saved::{SaveRole, SaveSite, SavedTensor};
use crate::tensor::{Shape, Tensor, TensorValue};
use crate::typed::{
    HiddenStates, KvProjectionWeight, OutputProjectionWeight, ProjectedKv, ProjectedQueries,
    QueryProjectionWeight, SequenceKind, TypedTensor,
};

// ---------------------------------------------------------------------------
// Raw matmul helpers: x [B,T,Din] @ w [Din,Dout] -> out [B,T,Dout]
// ---------------------------------------------------------------------------

/// Shared row-major matrix multiplication and its two transposed VJPs.
fn product(
    a: &TensorValue,
    b: &TensorValue,
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
    cache: bool,
    accel: bool,
    shape: Shape,
) -> TensorValue {
    assert_eq!(a.data.len(), m * k);
    assert_eq!(b.data.len(), n * k);
    let out = if accel {
        crate::gemm::accelerated(m, n, k, ta, tb, &a.data, &b.data, cache)
    } else {
        None
    };
    let out = out.unwrap_or_else(|| crate::gemm::reference(m, n, k, ta, tb, &a.data, &b.data));
    TensorValue::from_vec(shape, out)
}

fn forward_geometry(x: &TensorValue, w: &TensorValue) -> (usize, usize, usize, Shape) {
    assert!(x.shape.0.len() >= 2);
    assert_eq!(w.shape.0.len(), 2);
    let (din, leading) = x.shape.0.split_last().unwrap();
    assert_eq!(
        w.shape.0[0], *din,
        "linear: Din mismatch: x has {} but w has {}",
        din, w.shape.0[0]
    );
    let dout = w.shape.0[1];
    let mut shape = leading.to_vec();
    shape.push(dout);
    (leading.iter().product(), dout, *din, Shape(shape))
}

pub fn raw_linear_forward_cpu(x: &TensorValue, w: &TensorValue) -> TensorValue {
    let (m, n, k, shape) = forward_geometry(x, w);
    product(x, w, m, n, k, false, false, false, false, shape)
}

pub fn raw_linear_forward(x: &TensorValue, w: &TensorValue) -> TensorValue {
    let (m, n, k, shape) = forward_geometry(x, w);
    // The old host-buffer ABI remains available for research comparisons.
    if std::env::var_os("FERRIC_GEMM_LIBRARY").is_none() && crate::cuda_ffi::use_cuda() {
        if let Some(out) = crate::cuda_ffi::gemm_f32(m, n, k, &x.data, &w.data) {
            return TensorValue::from_vec(shape, out);
        }
    }
    product(x, w, m, n, k, false, false, true, true, shape)
}

pub fn raw_linear_dx(dy: &TensorValue, w: &TensorValue) -> TensorValue {
    let (k, leading) = dy.shape.0.split_last().unwrap();
    let n = w.shape.0[0];
    assert_eq!(w.shape.0[1], *k);
    let mut shape = leading.to_vec();
    shape.push(n);
    product(
        dy,
        w,
        leading.iter().product(),
        n,
        *k,
        false,
        true,
        true,
        true,
        Shape(shape),
    )
}

fn raw_linear_transposed_weight(x: &TensorValue, w: &TensorValue) -> TensorValue {
    if std::env::var_os("FERRIC_GEMM_LIBRARY").is_none() && crate::cuda_ffi::use_cuda() {
        let (k, leading) = x.shape.0.split_last().unwrap();
        let m: usize = leading.iter().product();
        let n = w.shape.0[0];
        assert_eq!(w.shape.0[1], *k);
        let xt: Vec<f32> = (0..*k)
            .flat_map(|i| (0..m).map(move |j| x.data[j * k + i]))
            .collect();
        if let Some(out) = crate::cuda_ffi::gemm_f32(n, m, *k, &w.data, &xt) {
            let y = (0..m)
                .flat_map(|i| {
                    (0..n).map({
                        let out = &out;
                        move |j| out[j * m + i]
                    })
                })
                .collect();
            let mut shape = leading.to_vec();
            shape.push(n);
            return TensorValue::from_vec(Shape(shape), y);
        }
    }
    raw_linear_dx(x, w)
}

pub fn raw_linear_dw(x: &TensorValue, dy: &TensorValue) -> TensorValue {
    let (m, leading) = x.shape.0.split_last().unwrap();
    let (n, dy_leading) = dy.shape.0.split_last().unwrap();
    assert_eq!(leading, dy_leading);
    product(
        x,
        dy,
        *m,
        *n,
        leading.iter().product(),
        true,
        false,
        false,
        true,
        Shape(vec![*m, *n]),
    )
}

// ---------------------------------------------------------------------------
// linear op
// ---------------------------------------------------------------------------

type LinearGradients = fn(&TensorValue, &TensorValue, &TensorValue) -> (TensorValue, TensorValue);

struct LinearBackward {
    gradients: LinearGradients,
    x: SavedTensor,
    w: SavedTensor,
    x_target: GradTarget,
    w_target: GradTarget,
}

impl BackwardRecipe for LinearBackward {
    fn backward(&self, grad_outputs: &[TensorValue], ctx: &mut BackwardCtx) -> Vec<GradEdge> {
        let dy = &grad_outputs[0];
        let x = ctx.unpack(&self.x);
        let w = ctx.unpack(&self.w);

        let (dx, dw) = (self.gradients)(&x, &w, dy);

        vec![
            GradEdge {
                target: self.x_target.clone(),
                grad: dx,
            },
            GradEdge {
                target: self.w_target.clone(),
                grad: dw,
            },
        ]
    }
}

pub fn linear(x: &Tensor, w: &Tensor, name: &str) -> Tensor {
    let out = raw_linear_forward(&x.value(), &w.value());
    finish_linear(x, w, name, out, |x, w, dy| {
        (raw_linear_dx(dy, w), raw_linear_dw(x, dy))
    })
}

/// Apply Y = X Wᵀ directly with W stored in [Dout,Din] layout. A tied
/// vocabulary projection and its input embedding can then use the same leaf.
pub fn linear_transposed_weight(x: &Tensor, w: &Tensor, name: &str) -> Tensor {
    assert!(
        x.rank() >= 2,
        "linear_transposed_weight: x must be at least 2D"
    );
    assert_eq!(
        w.rank(),
        2,
        "linear_transposed_weight: w must be [Dout,Din]"
    );
    let out = raw_linear_transposed_weight(&x.value(), &w.value());
    finish_linear(x, w, name, out, |x, w, dy| {
        (raw_linear_forward(dy, w), raw_linear_dw(dy, x))
    })
}

fn finish_linear(
    x: &Tensor,
    w: &Tensor,
    name: &str,
    out_value: TensorValue,
    gradients: LinearGradients,
) -> Tensor {
    let need = crate::grad_mode::is_enabled_and_any_requires_grad(&[x, w])
        || crate::checkpoint::is_recording_recompute_saves();

    let (recipe, debug_saved) = if need {
        let x_site = SaveSite::new(
            OpKind::Linear,
            format!("{name}.input"),
            SaveRole::Activation,
            x,
        );
        let w_site = SaveSite::new(
            OpKind::Linear,
            format!("{name}.weight"),
            SaveRole::Parameter,
            w,
        );
        let saved_x = SavedTensor::save(x, x_site.clone());
        let saved_w = SavedTensor::save(w, w_site.clone());

        let recipe: Box<dyn BackwardRecipe> = Box::new(LinearBackward {
            gradients,
            x: saved_x,
            w: saved_w,
            x_target: x.grad_target(),
            w_target: w.grad_target(),
        });
        (Some(recipe), vec![x_site, w_site])
    } else {
        (None, vec![])
    };

    crate::ops::finish_op(
        OpKind::Linear,
        name,
        &[x, w],
        out_value,
        recipe,
        debug_saved,
    )
}

/// `X[B,S,D] · Wq[D,Hq*Dh] -> Q[B,S,Hq*Dh]`.
pub fn project_queries<S: SequenceKind>(
    x: &HiddenStates<S>,
    weight: &QueryProjectionWeight,
    name: &str,
) -> ProjectedQueries<S> {
    assert_eq!(
        x.hidden_extent(),
        weight.hidden_extent(),
        "project_queries: Hidden extent must match weight input"
    );
    TypedTensor::from_proven_axes(linear(x.as_tensor(), weight.as_tensor(), name))
}

/// `X[B,S,D] · Wk[D,Hkv*Dh] -> K[B,S,Hkv*Dh]`.
pub fn project_keys<S: SequenceKind>(
    x: &HiddenStates<S>,
    weight: &KvProjectionWeight,
    name: &str,
) -> ProjectedKv<S> {
    assert_eq!(
        x.hidden_extent(),
        weight.hidden_extent(),
        "project_keys: Hidden extent must match weight input"
    );
    TypedTensor::from_proven_axes(linear(x.as_tensor(), weight.as_tensor(), name))
}

/// `X[B,S,D] · Wv[D,Hkv*Dh] -> V[B,S,Hkv*Dh]`.
pub fn project_values<S: SequenceKind>(
    x: &HiddenStates<S>,
    weight: &KvProjectionWeight,
    name: &str,
) -> ProjectedKv<S> {
    assert_eq!(
        x.hidden_extent(),
        weight.hidden_extent(),
        "project_values: Hidden extent must match weight input"
    );
    TypedTensor::from_proven_axes(linear(x.as_tensor(), weight.as_tensor(), name))
}

/// `O[B,S,Hq*Dh] · Wo[Hq*Dh,D] -> Y[B,S,D]`.
pub fn project_attention_output<S: SequenceKind>(
    x: &ProjectedQueries<S>,
    weight: &OutputProjectionWeight,
    name: &str,
) -> HiddenStates<S> {
    assert_eq!(
        x.flattened_query_extent(),
        weight.flattened_query_extent(),
        "project_attention_output: QueryHead*HeadDim extent must match weight input"
    );
    TypedTensor::from_proven_axes(linear(x.as_tensor(), weight.as_tensor(), name))
}
