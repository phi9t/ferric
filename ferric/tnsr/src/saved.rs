//! Saved-tensor storage: materialized copy, borrowed weak-ref, or deferred recompute.
//!
//! Book reference: Ch.4/5 rematerialization memory trade-offs,
//! <https://jax-ml.github.io/scaling-book/training/>
//!
//! `SavedTensor` has three variants:
//! - `Materialized` — full f32 copy kept in memory (default for activations).
//! - `Borrowed` — weak reference to a still-live parameter tensor (no copy).
//! - `Recompute` — only a `RecomputeHandle` is stored; the value is recomputed
//!   on demand by replaying the checkpoint's forward function.
//!
//! The choice between variants is made by the active `CheckpointPolicy`
//! (`checkpoint.rs`) at save time, implementing the book's remat strategies.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use crate::autograd::OpKind;
use crate::debug::DebugRecorder;
use crate::tensor::{HostViewStamp, Shape, Tensor, TensorId, TensorInner, TensorValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveRole {
    Activation,
    Parameter,
    AuxStat,
    BoundaryInput,
    RngState,
}

#[derive(Debug, Clone)]
pub struct SaveSite {
    pub op: OpKind,
    pub name: String,
    pub role: SaveRole,
    pub shape: Shape,
    pub bytes: usize,
}

impl SaveSite {
    pub fn new(op: OpKind, name: impl Into<String>, role: SaveRole, t: &Tensor) -> Self {
        let shape = t.inner.borrow().value.shape.clone();
        let bytes = shape.bytes_f32();
        Self {
            op,
            name: name.into(),
            role,
            shape,
            bytes,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecomputeHandle {
    pub checkpoint_id: usize,
    pub ordinal: usize,
    pub original_tensor_id: TensorId,
}

#[derive(Clone)]
pub enum SavedTensor {
    Materialized {
        value: TensorValue,
        site: SaveSite,
    },
    Borrowed {
        tensor: Weak<RefCell<TensorInner>>,
        version: u64,
        storage: HostViewStamp,
        site: SaveSite,
    },
    Recompute {
        handle: RecomputeHandle,
        site: SaveSite,
    },
}

impl SavedTensor {
    pub fn save(t: &Tensor, site: SaveSite) -> Self {
        crate::checkpoint::save_tensor_through_current_policy(t, site)
    }

    pub fn unpack(&self, debug: &DebugRecorder) -> TensorValue {
        match self {
            SavedTensor::Materialized { value, site } => {
                debug.record_saved_unpack_materialized(site);
                value.clone()
            }
            SavedTensor::Borrowed {
                tensor,
                version,
                storage,
                site,
            } => {
                debug.record_saved_unpack_borrowed(site);
                let upgraded = tensor
                    .upgrade()
                    .expect("borrowed saved tensor was dropped before backward");
                let inner = upgraded.borrow();
                assert_eq!(
                    inner.version, *version,
                    "tensor version changed before backward at save site {:?}",
                    site.name
                );
                assert!(
                    storage.matches(&inner.value.data) && inner.value.shape == site.shape,
                    "borrowed tensor storage changed before backward at {:?}",
                    site.name
                );
                inner.value.clone()
            }
            SavedTensor::Recompute { handle, site } => {
                debug.record_saved_unpack_recompute(site);
                crate::checkpoint::recompute_and_get(*handle, debug)
            }
        }
    }
}

pub fn default_save(t: &Tensor, site: SaveSite, debug: Option<&DebugRecorder>) -> SavedTensor {
    match site.role {
        SaveRole::Parameter => {
            let inner = t.inner.borrow();
            if let Some(debug) = debug {
                debug.record_save_borrowed(&site);
            }
            SavedTensor::Borrowed {
                tensor: Rc::downgrade(&t.inner),
                version: inner.version,
                storage: inner.value.data.stamp(),
                site,
            }
        }
        _ => {
            if let Some(debug) = debug {
                debug.record_save_materialized(&site);
            }
            SavedTensor::Materialized {
                value: t.inner.borrow().value.clone(),
                site,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::TensorValue;

    #[test]
    fn borrowed_parameter_rejects_a_sibling_view_from_the_same_allocation() {
        let data = TensorValue::from_vec(Shape(vec![4]), vec![1., 2., 3., 4.]);
        let left = data.contiguous_view(0, Shape(vec![2])).unwrap();
        let right = data.contiguous_view(2, Shape(vec![2])).unwrap();
        let p = Tensor::from_value(left, true);
        let site = SaveSite::new(OpKind::Linear, "w", SaveRole::Parameter, &p);
        let saved = default_save(&p, site, None);
        let debug = DebugRecorder::new();
        assert_eq!(saved.unpack(&debug).data.as_slice(), &[1., 2.]);
        p.inner.borrow_mut().value = right;
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| saved.unpack(&debug)))
                .is_err()
        );
    }
}
