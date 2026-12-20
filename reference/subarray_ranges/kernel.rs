// Shared-top O(n) subarray range sum, with only the stack-access mode varied.
// Valid domain: n <= 65536, i32 inputs, exact i64 result.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Entry {
    value: i32,
    start: i32,
}

macro_rules! read_slot {
    (checked, $s:ident, $i:expr) => { $s[$i] };
    (unchecked, $s:ident, $i:expr) => {
        // SAFETY: only initialized spill slots below the depth are read.
        unsafe { *$s.get_unchecked($i) }
    };
}
macro_rules! write_slot {
    (checked, $s:ident, $i:expr, $v:expr) => { $s[$i] = $v };
    (unchecked, $s:ident, $i:expr, $v:expr) => {
        // SAFETY: depth is at most the number of processed elements (< n).
        unsafe { *$s.get_unchecked_mut($i) = $v }
    };
}

macro_rules! kernel {
    ($fn:ident, $access:ident) => {
        #[inline(always)]
        fn $fn(a: &[i32], hi: &mut [Entry], lo: &mut [Entry]) -> i64 {
            // This also makes the private unchecked core sound for any safe caller.
            assert!(hi.len() >= a.len() && lo.len() >= a.len());
            let Some((&first, rest)) = a.split_first() else { return 0 };
            let (mut h, mut l) = (0usize, 0usize);
            let (mut high, mut low) = (
                Entry { value: i32::MAX, start: 0 },
                Entry { value: i32::MIN, start: 0 },
            );
            let (mut prev, mut hs, mut ls) = (first, 0i32, 0i32);
            let (mut range, mut ans) = (0i64, 0i64);

            for (j, &x) in rest.iter().enumerate() {
                let i = (j + 1) as i32;
                if x > prev {
                    write_slot!($access, lo, l, low);
                    l += 1;
                    low = Entry { value: prev, start: ls };
                    ls = i;
                    range += (i64::from(x) - i64::from(prev)) * i64::from(i - hs);
                    while high.value < x {
                        range += (i64::from(x) - i64::from(high.value))
                            * i64::from(hs - high.start);
                        hs = high.start;
                        h -= 1;
                        high = read_slot!($access, hi, h);
                    }
                } else if x < prev {
                    write_slot!($access, hi, h, high);
                    h += 1;
                    high = Entry { value: prev, start: hs };
                    hs = i;
                    range += (i64::from(prev) - i64::from(x)) * i64::from(i - ls);
                    while low.value > x {
                        range += (i64::from(low.value) - i64::from(x))
                            * i64::from(ls - low.start);
                        ls = low.start;
                        l -= 1;
                        low = read_slot!($access, lo, l);
                    }
                }
                prev = x;
                ans += range;
            }
            ans
        }
    };
}
kernel!(checked_core, checked);
kernel!(unchecked_core, unchecked);

// The C ABI adapter is identical in both variants. All three implementations
// receive non-overlapping, fully initialized arrays with capacity >= n.
// The checked core itself uses only safe Rust.
macro_rules! export {
    ($name:ident, $core:ident) => {
        #[no_mangle]
        #[inline(never)]
        pub unsafe extern "C" fn $name(
            input: *const i32, n: usize, high: *mut Entry, low: *mut Entry
        ) -> i64 {
            if n == 0 { return 0; }
            // SAFETY: caller owns valid arrays and grants exclusive scratch access.
            let a = unsafe { std::slice::from_raw_parts(input, n) };
            let hi = unsafe { std::slice::from_raw_parts_mut(high, n) };
            let lo = unsafe { std::slice::from_raw_parts_mut(low, n) };
            $core(a, hi, lo)
        }
    };
}
export!(rust_safe, checked_core);
export!(rust_unsafe, unchecked_core);

mod candidates;
