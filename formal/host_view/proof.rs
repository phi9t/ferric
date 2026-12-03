//! Standalone Kani harnesses compile the exact storage implementation used by
//! Ferric. Run with `kani formal/host_view/proof.rs` on a 64-bit target.

#[path = "../../ferric/tnsr/src/tensor/host_f32.rs"]
mod host_f32;

use host_f32::{checked_subrange, HostF32};

#[kani::proof]
fn bounds_agree_with_mathematical_interval() {
    let (lo, hi, offset, len): (usize, usize, usize, usize) = kani::any();
    let start = lo as u128 + offset as u128;
    let end = start + len as u128;
    let result = checked_subrange(&(lo..hi), offset, len);
    // Wide addition specifies mathematical endpoints, including overflow cases.
    if lo <= hi && end <= hi as u128 {
        assert_eq!(result, Some(start as usize..end as usize));
    } else {
        assert!(result.is_none());
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn write_preserves_sibling_and_invalidates_stamp() {
    let source = HostF32::from(vec![1.0, 2.0]);
    let lo: usize = kani::any();
    let len: usize = kani::any();
    kani::assume(lo <= 2 && len <= 2 - lo);
    let mut target = source.subview(lo, len).unwrap();
    let sibling = target.clone();
    let stamp = target.stamp();
    let write: f32 = kani::any();
    target.make_mut().fill(write);
    assert!(!stamp.matches(&target));
    assert!(stamp.matches(&sibling));
    for i in 0..len {
        assert_eq!(target[i].to_bits(), write.to_bits());
        assert_eq!(sibling[i].to_bits(), source[lo + i].to_bits());
    }
    assert_eq!(source.as_slice(), &[1.0, 2.0]);
}

#[kani::proof]
#[kani::unwind(5)]
fn a_weak_stamp_detects_in_place_edits_to_the_only_owner() {
    let bits: u32 = kani::any();
    let mut data = HostF32::from(vec![f32::from_bits(bits)]);
    let stamp = data.stamp();
    // An identical write still invalidates a previously cached value.
    data.make_mut()[0] = f32::from_bits(bits);
    assert_eq!(data[0].to_bits(), bits);
    assert!(!stamp.matches(&data));
    assert!(!stamp.is_live());
}
