//! Contiguous FP32 host storage and copy-on-write views.

use std::ops::{Deref, Range};
use std::rc::{Rc, Weak};

/// An immutable, contiguous view into a reference-counted FP32 host allocation.
/// Views can share storage. Mutation detaches the visible interval when needed.
#[derive(Clone, Debug)]
pub struct HostF32 {
    allocation: Rc<Vec<f32>>,
    range: Range<usize>,
}

impl From<Vec<f32>> for HostF32 {
    fn from(values: Vec<f32>) -> Self {
        Self {
            range: 0..values.len(),
            allocation: Rc::new(values),
        }
    }
}

impl Deref for HostF32 {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl AsRef<[f32]> for HostF32 {
    fn as_ref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl PartialEq for HostF32 {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl HostF32 {
    pub fn as_slice(&self) -> &[f32] {
        &self.allocation[self.range.clone()]
    }

    pub(crate) fn subview(&self, offset: usize, len: usize) -> Option<Self> {
        Some(Self {
            range: checked_subrange(&self.range, offset, len)?,
            allocation: self.allocation.clone(),
        })
    }

    pub(crate) fn make_mut(&mut self) -> &mut [f32] {
        if self.range != (0..self.allocation.len()) {
            *self = self.as_slice().to_vec().into();
        }
        Rc::make_mut(&mut self.allocation).as_mut_slice()
    }

    pub(crate) fn stamp(&self) -> HostViewStamp {
        HostViewStamp {
            allocation: Rc::downgrade(&self.allocation),
            range: self.range.clone(),
        }
    }

    pub(crate) fn cache_key(&self) -> (usize, usize, usize) {
        (
            Rc::as_ptr(&self.allocation) as usize,
            self.range.start,
            self.range.end,
        )
    }
}

/// A weak stamp keeps the allocation identity unique without retaining values.
/// A copy-on-write edit invalidates it, even for unversioned edits.
#[derive(Clone, Debug)]
pub struct HostViewStamp {
    allocation: Weak<Vec<f32>>,
    range: Range<usize>,
}

impl HostViewStamp {
    pub(crate) fn matches(&self, data: &HostF32) -> bool {
        self.allocation.as_ptr() == Rc::as_ptr(&data.allocation) && self.range == data.range
    }

    pub(crate) fn is_live(&self) -> bool {
        self.allocation.strong_count() != 0
    }
}

/// Return the absolute element interval for a subview of a valid parent.
pub(crate) fn checked_subrange(
    parent: &Range<usize>,
    offset: usize,
    len: usize,
) -> Option<Range<usize>> {
    let width = parent.end.checked_sub(parent.start)?;
    if offset.checked_add(len)? > width {
        return None;
    }
    let start = parent.start + offset;
    Some(start..start + len)
}
