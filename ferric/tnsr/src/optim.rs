//! CPU SGD for eager leaf parameters. Parameter values and update versions
//! advance together so an outstanding backward pass can detect stale weights.

use std::collections::HashSet;

use crate::tensor::Tensor;

/// Clear accumulated leaf gradients before collecting a new batch.
pub fn zero_grad(parameters: &[&Tensor]) {
    for parameter in parameters {
        parameter.inner.borrow_mut().autograd.grad = None;
    }
}

/// Apply SGD once to each distinct, trainable parameter carrying a gradient.
/// Validate the whole step before publishing any new value. This prevents
/// a bad gradient late in the parameter list from leaving a partially updated model.
pub fn sgd_step(parameters: &[&Tensor], learning_rate: f32) -> Result<(), String> {
    if !(learning_rate.is_finite() && learning_rate > 0.0) {
        return Err("SGD learning rate must be finite and positive".into());
    }

    let mut seen = HashSet::new();
    let mut updates = Vec::new();
    for &parameter in parameters {
        let inner = parameter.inner.borrow();
        if !inner.autograd.is_leaf {
            return Err("SGD expects leaf parameters".into());
        }
        if !inner.autograd.requires_grad || !seen.insert(inner.id) {
            continue;
        }
        let Some(gradient) = &inner.autograd.grad else {
            continue;
        };
        if gradient.shape != inner.value.shape
            || gradient.data.len() != inner.value.data.len()
            || inner.value.shape.checked_numel() != Some(inner.value.data.len())
        {
            return Err(format!("SGD gradient shape mismatch for {:?}", inner.id));
        }
        let version = inner
            .version
            .checked_add(1)
            .ok_or("SGD parameter version overflow")?;
        if inner
            .value
            .data
            .iter()
            .zip(gradient.data.iter())
            .any(|(&value, &grad)| !(value - learning_rate * grad).is_finite())
        {
            return Err(format!("non-finite SGD update for {:?}", inner.id));
        }
        updates.push((parameter, version));
    }

    // All leaves passed validation. Copy-on-write preserves any live value
    // snapshots and invalidates weak cache entries for the old weights.
    let recorder = crate::debug::current_recorder();
    for (parameter, version) in updates {
        let inner = &mut *parameter.inner.borrow_mut();
        let gradient = inner.autograd.grad.as_ref().expect("validated gradient");
        for (value, &grad) in inner.value.data_mut().iter_mut().zip(gradient.data.iter()) {
            *value -= learning_rate * grad;
        }
        inner.version = version;
        if let Some(recorder) = &recorder {
            recorder.record_sgd(inner.id, version, inner.value.data.len());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::Engine;
    use crate::ops::basic;
    use crate::tensor::{Shape, TensorValue};

    fn scalar(value: f32) -> Tensor {
        Tensor::from_value(TensorValue::from_vec(Shape(vec![1]), vec![value]), true)
    }

    #[test]
    fn shared_parameter_accumulates_and_updates_once_over_two_steps() {
        let p = scalar(2.0);
        let alias = p.clone();
        let params = [&p, &alias];
        for (i, expected) in [1.0, 0.5].iter().enumerate() {
            zero_grad(&params);
            let loss = basic::mul(&p, &alias, "square");
            Engine::new().backward(&loss);
            sgd_step(&params, 0.25).unwrap();
            assert_eq!(p.value().data[0], *expected);
            assert_eq!(p.inner.borrow().version, (i + 1) as u64);
        }
    }

    #[test]
    fn sgd_reuses_unshared_weights_and_preserves_snapshots() {
        let p = scalar(2.0);
        Engine::new().backward(&basic::scale(&p, 3.0, "loss"));
        let value_buffer = p.value().data.as_ptr();
        sgd_step(&[&p], 0.25).unwrap();
        assert_eq!(p.value().data.as_ptr(), value_buffer);
        assert_eq!(p.value().data[0], 1.25);

        let snapshot = p.value();
        sgd_step(&[&p], 0.25).unwrap();
        assert_eq!(snapshot.data[0], 1.25);
        assert_eq!(p.value().data[0], 0.5);
        assert_eq!(p.grad().unwrap().data[0], 3.0);
    }

    #[test]
    fn inconsistent_storage_rejects_the_whole_step() {
        let a = scalar(1.0);
        let b = scalar(2.0);
        Engine::new().backward(&basic::add(&a, &b, "sum"));
        {
            let mut inner = b.inner.borrow_mut();
            inner.value.shape = Shape(vec![2]);
            inner.autograd.grad.as_mut().unwrap().shape = Shape(vec![2]);
        }
        assert!(sgd_step(&[&a, &b], 0.5).is_err());
        assert_eq!(a.value().data[0], 1.0);
        assert_eq!(a.inner.borrow().version, 0);
        assert_eq!(b.inner.borrow().version, 0);
    }

    #[test]
    fn invalid_later_gradient_preserves_earlier_weights_and_versions() {
        let a = scalar(1.0);
        let b = scalar(2.0);
        let invalid = basic::scale(&b, f32::INFINITY, "overflow");
        Engine::new().backward(&basic::add(&a, &invalid, "sum"));
        assert!(sgd_step(&[&a, &b], 0.5).is_err());
        assert_eq!(a.value().data[0], 1.0);
        assert_eq!(a.inner.borrow().version, 0);
        assert_eq!(b.value().data[0], 2.0);
        assert_eq!(b.inner.borrow().version, 0);
    }
}
