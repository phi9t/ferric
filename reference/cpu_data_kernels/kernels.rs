// Stable token compaction and fused masked segmented evaluation reductions.
// All C ABI calls require nonoverlapping valid arrays, and initialized output.
// Output capacity >= n for compaction, >= segment_count for reduction.
#[repr(C)]
#[derive(Clone,Copy)]
pub struct Metric {sum:i64,count:u64}

macro_rules! compact {
    ($name:ident,$body:expr) => {
        #[no_mangle]
        #[inline(never)]
        pub unsafe extern "C" fn $name(x:*const u32,mask:*const u8,n:usize,out:*mut u32)->usize {
            if n==0{return 0}
            // SAFETY: C ABI caller supplies valid exclusive output of length n.
            let x=unsafe{std::slice::from_raw_parts(x,n)};
            let mask=unsafe{std::slice::from_raw_parts(mask,n)};
            let out=unsafe{std::slice::from_raw_parts_mut(out,n)};
            let mut count=0usize;
            for (&v,&m) in x.iter().zip(mask){($body)(out,&mut count,v,m);}
            count
        }
    }
}
compact!(rust_compact_branchy,|out:&mut [u32],c:&mut usize,v:u32,m:u8|{
    if m!=0 {out[*c]=v;*c+=1;}
});
compact!(rust_compact_branchless,|out:&mut [u32],c:&mut usize,v:u32,m:u8|{
    out[*c]=v;*c+=usize::from(m!=0);
});

#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx512f,avx512bw,avx512vl,popcnt")]
unsafe fn compact_avx512(x:*const u32,mask:*const u8,n:usize,out:*mut u32)->usize {
    use std::arch::x86_64::*;
    let mut c=0usize; let mut i=0usize;
    // SAFETY: every load is inside a full 16-element input block. At most 16
    // elements are emitted per block, so every compress-store fits output.
    unsafe {
        while i+16<=n {
            let m=_mm_loadu_si128(mask.add(i).cast::<__m128i>());
            let bits=_mm_cmpneq_epi8_mask(m,_mm_setzero_si128());
            let v=_mm512_loadu_si512(x.add(i).cast::<__m512i>());
            _mm512_mask_compressstoreu_epi32(out.add(c).cast::<i32>(),bits,v);
            c+=bits.count_ones() as usize; i+=16;
        }
        while i<n {if *mask.add(i)!=0{*out.add(c)=*x.add(i);c+=1;}i+=1;}
    }
    c
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn rust_compact_simd(x:*const u32,mask:*const u8,n:usize,out:*mut u32)->usize {
    #[cfg(target_arch="x86_64")]
    if std::is_x86_feature_detected!("avx512f")&&std::is_x86_feature_detected!("avx512bw")&&std::is_x86_feature_detected!("avx512vl")&&std::is_x86_feature_detected!("popcnt") {
        return unsafe{compact_avx512(x,mask,n,out)};
    }
    unsafe{rust_compact_branchy(x,mask,n,out)}
}

macro_rules! reduce {
    ($name:ident,$branchless:expr) => {
        #[no_mangle]
        #[inline(never)]
        pub unsafe extern "C" fn $name(x:*const i32,mask:*const u8,n:usize,offsets:*const u32,segments:usize,out:*mut Metric) {
            // SAFETY: valid non-null arrays; offsets sorted and within n.
            if segments==0{return}
            let x=if n==0{&[]}else{unsafe{std::slice::from_raw_parts(x,n)}};
            let mask=if n==0{&[]}else{unsafe{std::slice::from_raw_parts(mask,n)}};
            let offsets=unsafe{std::slice::from_raw_parts(offsets,segments+1)};
            let out=unsafe{std::slice::from_raw_parts_mut(out,segments)};
            for (bounds,y) in offsets.windows(2).zip(out) {
                let (l,r)=(bounds[0] as usize,bounds[1] as usize);
                let (mut sum,mut count)=(0i64,0u64);
                for (&v,&m) in x[l..r].iter().zip(&mask[l..r]) {
                    if $branchless {
                        let keep=u64::from(m!=0);
                        sum+=i64::from(v)*(keep as i64);count+=keep;
                    } else if m!=0 {sum+=i64::from(v);count+=1;}
                }
                *y=Metric{sum,count};
            }
        }
    }
}
reduce!(rust_reduce_branchy,false);
reduce!(rust_reduce_arithmetic,true);

// Explicit masked tail loads avoid scalar epilogues for short ragged segments.
// Widen every selected i32 into i64 before accumulation (no i32 overflow).
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx512f,avx512bw,avx512vl,popcnt")]
unsafe fn reduce_avx512(x:*const i32,mask:*const u8,offsets:&[u32],out:&mut [Metric]) {
    use std::arch::x86_64::*;
    unsafe {
        for (bounds,y) in offsets.windows(2).zip(out){
            let (mut i,r)=(bounds[0] as usize,bounds[1] as usize);
            let (mut acc0,mut acc1)=(_mm512_setzero_si512(),_mm512_setzero_si512());
            let mut count=0u64;
            while i<r {
                let rem=(r-i).min(16);
                let valid=((1u32<<rem)-1) as u16;
                // Masked loads never touch invalid tail addresses.
                let m=_mm_maskz_loadu_epi8(valid,mask.add(i).cast::<i8>());
                let bits=_mm_cmpneq_epi8_mask(m,_mm_setzero_si128());
                let v=_mm512_maskz_loadu_epi32(bits,x.add(i));
                acc0=_mm512_add_epi64(acc0,_mm512_cvtepi32_epi64(_mm512_castsi512_si256(v)));
                acc1=_mm512_add_epi64(acc1,_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(v)));
                count+=u64::from(bits.count_ones());i+=rem;
            }
            *y=Metric{sum:_mm512_reduce_add_epi64(_mm512_add_epi64(acc0,acc1)),count};
        }
    }
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn rust_reduce_simd(x:*const i32,mask:*const u8,n:usize,offsets:*const u32,segments:usize,out:*mut Metric){
    if segments==0{return}
    #[cfg(target_arch="x86_64")]
    if std::is_x86_feature_detected!("avx512f")&&std::is_x86_feature_detected!("avx512bw")&&std::is_x86_feature_detected!("avx512vl")&&std::is_x86_feature_detected!("popcnt"){
        // SAFETY: caller has sorted offsets within n and exclusive output.
        let offsets=unsafe{std::slice::from_raw_parts(offsets,segments+1)};
        let out=unsafe{std::slice::from_raw_parts_mut(out,segments)};
        unsafe{reduce_avx512(x,mask,offsets,out)};
        return
    }
    unsafe{rust_reduce_arithmetic(x,mask,n,offsets,segments,out)}
}
