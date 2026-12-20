// Two independent candidate schedules for the same exact range sum.
use super::Entry;
#[inline(always)]
fn pack(value: i32, start: i32) -> u64 {
    ((value as u32 as u64) << 32) | start as u32 as u64
}
#[inline(always)]
fn value(x: u64) -> i32 { (x >> 32) as i32 }
#[inline(always)]
fn start(x: u64) -> i32 { x as i32 }

// Pack the spill and cached tops, reducing live registers and making each
// eight-byte stack load/store a single scalar operation. Safe indexing.
fn packed(a: &[i32], hi: &mut [u64], lo: &mut [u64]) -> i64 {
    let Some((&first, rest)) = a.split_first() else { return 0 };
    let (mut h, mut l) = (0usize, 0usize);
    let (mut high, mut low) = (pack(i32::MAX, 0), pack(i32::MIN, 0));
    let (mut prev, mut hs, mut ls) = (first, 0i32, 0i32);
    let (mut range, mut ans) = (0i64, 0i64);
    for (j, &x) in rest.iter().enumerate() {
        let i = (j + 1) as i32;
        if x > prev {
            lo[l] = low; l += 1;
            low = pack(prev, ls); ls = i;
            range += (i64::from(x)-i64::from(prev))*i64::from(i-hs);
            while value(high) < x {
                range += (i64::from(x)-i64::from(value(high)))*i64::from(hs-start(high));
                hs = start(high); h -= 1; high = hi[h];
            }
        } else if x < prev {
            hi[h] = high; h += 1;
            high = pack(prev, hs); hs = i;
            range += (i64::from(prev)-i64::from(x))*i64::from(i-ls);
            while value(low) > x {
                range += (i64::from(value(low))-i64::from(x))*i64::from(ls-start(low));
                ls = start(low); l -= 1; low = lo[l];
            }
        }
        prev = x;
        ans += range;
    }
    ans
}

// Independent max/min passes. Keeps only a single stack live and removes the
// unpredictable rise/fall dispatch, at the cost of two scans and more spills.
#[inline(always)]
fn extrema<const MAX: bool>(a: &[i32], stack: &mut [Entry]) -> i64 {
    let mut depth = 0usize;
    let mut top = Entry { value: if MAX { i32::MAX } else { i32::MIN }, start: 0 };
    let (mut suffix, mut total) = (0i64, 0i64);
    for (i, &x) in a.iter().enumerate() {
        let mut s = i as i32;
        suffix += i64::from(x);
        while if MAX { top.value < x } else { top.value > x } {
            suffix += (i64::from(x)-i64::from(top.value))*i64::from(s-top.start);
            s = top.start;
            depth -= 1;
            top = stack[depth];
        }
        stack[depth] = top;
        depth += 1;
        top = Entry { value: x, start: s };
        total += suffix;
    }
    total
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn rust_packed(input: *const i32,n: usize,high:*mut Entry,low:*mut Entry)->i64 {
    if n==0 { return 0 }
    // SAFETY: same exclusive non-overlapping scratch contract as baseline;
    // Entry is 8-byte aligned, size 8, and every u64 bit pattern is valid.
    let a=unsafe{std::slice::from_raw_parts(input,n)};
    let hi=unsafe{std::slice::from_raw_parts_mut(high.cast::<u64>(),n)};
    let lo=unsafe{std::slice::from_raw_parts_mut(low.cast::<u64>(),n)};
    packed(a,hi,lo)
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn rust_twopass(input:*const i32,n:usize,high:*mut Entry,_low:*mut Entry)->i64 {
    if n==0 {return 0}
    // SAFETY: caller provides valid input and exclusive scratch of length n.
    let a=unsafe{std::slice::from_raw_parts(input,n)};
    let hi=unsafe{std::slice::from_raw_parts_mut(high,n)};
    extrema::<true>(a,hi)-extrema::<false>(a,hi)
}

// One control-flow path for either direction. Encode minima using bitwise
// complement (a signed order reversal). Side selection uses a 0/1 index;
// the max-pop loop is identical for rising and falling values.
fn unified(a:&[i32],hi:&mut [u64],lo:&mut [u64])->i64{
    let Some((&first,rest))=a.split_first() else{return 0};
    let stacks=[hi,lo];
    let mut depths=[0usize;2];
    let mut tops=[pack(i32::MAX,0);2];
    let mut starts=[0i32;2];
    let mut prev=first;
    let (mut range,mut ans)=(0i64,0i64);
    for (j,&x) in rest.iter().enumerate(){
        if x!=prev{
            let i=(j+1) as i32;
            let side=usize::from(x<prev);
            let other=side^1;
            let flip=-(side as i32);
            let new=x^flip; let old=prev^flip;
            let other_depth=depths[other];
            stacks[other][other_depth]=tops[other];
            depths[other]=other_depth+1;
            tops[other]=pack(!old,starts[other]);
            starts[other]=i;
            let mut s=starts[side];
            let mut top=tops[side];
            let mut depth=depths[side];
            range+=(i64::from(new)-i64::from(old))*i64::from(i-s);
            while value(top)<new{
                range+=(i64::from(new)-i64::from(value(top)))*i64::from(s-start(top));
                s=start(top);
                depth-=1;
                top=stacks[side][depth];
            }
            starts[side]=s;tops[side]=top;depths[side]=depth;
        }
        prev=x;ans+=range;
    }
    ans
}
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn rust_unified(input:*const i32,n:usize,high:*mut Entry,low:*mut Entry)->i64{
    if n==0{return 0}
    // SAFETY: identical aligned, initialized, exclusive scratch contract.
    let a=unsafe{std::slice::from_raw_parts(input,n)};
    let hi=unsafe{std::slice::from_raw_parts_mut(high.cast::<u64>(),n)};
    let lo=unsafe{std::slice::from_raw_parts_mut(low.cast::<u64>(),n)};
    unified(a,hi,lo)
}
