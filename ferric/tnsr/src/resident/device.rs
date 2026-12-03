//! Owned, single-threaded CUDA buffers and transfer accounting.
//! A model, its scratch space, and its caches use one allocation ledger.
use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr};
use std::rc::Rc;

type Ptr = *mut f32;
pub(super) type Fallible<T> = Result<T, String>;

extern "C" {
    fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaFree(ptr: *mut c_void) -> i32;
    fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn cudaGetErrorString(code: i32) -> *const c_char;
    pub(super) fn fr_gather(n: i32, d: i32, ids: Ptr, w: Ptr, y: Ptr) -> i32;
    pub(super) fn fr_gather_grad(v: i32, d: i32, t: i32, ids: Ptr, dy: Ptr, dw: Ptr) -> i32;
    pub(super) fn fr_mm(
        m: i32,
        n: i32,
        k: i32,
        ta: i32,
        tb: i32,
        add: i32,
        a: Ptr,
        b: Ptr,
        c: Ptr,
    ) -> i32;
    pub(super) fn fr_add(n: i32, a: Ptr, b: Ptr, c: Ptr) -> i32;
    pub(super) fn fr_rms(rows: i32, d: i32, x: Ptr, g: Ptr, inv: Ptr, y: Ptr) -> i32;
    pub(super) fn fr_rms_dx(rows: i32, d: i32, x: Ptr, g: Ptr, inv: Ptr, dy: Ptr, dx: Ptr) -> i32;
    pub(super) fn fr_rms_dg(rows: i32, d: i32, x: Ptr, inv: Ptr, dy: Ptr, dg: Ptr) -> i32;
    pub(super) fn fr_rotate(
        pairs: i32,
        h: i32,
        d: i32,
        start: i32,
        base: f32,
        inverse: i32,
        x: Ptr,
        y: Ptr,
    ) -> i32;
    pub(super) fn fr_attention(
        rows: i32,
        total: i32,
        start: i32,
        hq: i32,
        hk: i32,
        d: i32,
        q: Ptr,
        k: Ptr,
        v: Ptr,
        p: Ptr,
        a: Ptr,
    ) -> i32;
    pub(super) fn fr_attn_dq(
        t: i32,
        hq: i32,
        hk: i32,
        d: i32,
        k: Ptr,
        v: Ptr,
        p: Ptr,
        dy: Ptr,
        ds: Ptr,
        dq: Ptr,
    ) -> i32;
    pub(super) fn fr_attn_dkv(
        t: i32,
        hq: i32,
        hk: i32,
        d: i32,
        q: Ptr,
        p: Ptr,
        ds: Ptr,
        dy: Ptr,
        dk: Ptr,
        dv: Ptr,
    ) -> i32;
    pub(super) fn fr_swiglu(n: i32, g: Ptr, u: Ptr, y: Ptr) -> i32;
    pub(super) fn fr_swiglu_grad(n: i32, g: Ptr, u: Ptr, dy: Ptr, dg: Ptr, du: Ptr) -> i32;
    pub(super) fn fr_selected(
        t: i32,
        v: i32,
        first: i32,
        c: f32,
        targets: Ptr,
        z: Ptr,
        lp: Ptr,
        dz: Ptr,
    ) -> i32;
    pub(super) fn fr_one_token_rloo(
        vocab: i32,
        count: i32,
        anchor: i32,
        actions: Ptr,
        weights: *const f64,
        logits: Ptr,
        scores: Ptr,
        dz: Ptr,
    ) -> i32;
    pub(super) fn fr_sample(v: i32, z: Ptr, u: f64, result: Ptr) -> i32;
    pub(super) fn fr_check_update(n: i32, lr: f32, w: Ptr, g: Ptr, invalid: Ptr) -> i32;
    pub(super) fn fr_update(n: i32, lr: f32, w: Ptr, g: Ptr) -> i32;
}

fn check(code: i32) -> Fallible<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr(cudaGetErrorString(code)) };
    Err(format!(
        "resident CUDA error {code}: {}",
        msg.to_string_lossy()
    ))
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct ResidentStats {
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub allocations: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub d2d_bytes: u64,
    pub h2d_copies: u64,
    pub d2h_copies: u64,
    pub d2d_copies: u64,
    pub kernel_launches: u64,
}

#[derive(Clone, Default)]
pub(super) struct Device(Rc<Cell<ResidentStats>>);
impl Device {
    pub fn stats(&self) -> ResidentStats {
        self.0.get()
    }
    fn record(&self, mutate: impl FnOnce(&mut ResidentStats)) {
        let mut s = self.stats();
        mutate(&mut s);
        self.0.set(s);
    }
    pub fn same(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    pub fn sync(&self) -> Fallible<()> {
        check(unsafe { cudaDeviceSynchronize() })
    }
    pub fn launch(&self, status: i32) -> Fallible<()> {
        check(status)?;
        self.record(|s| s.kernel_launches += 1);
        Ok(())
    }
    pub fn alloc(&self, shape: &[usize]) -> Fallible<Buffer> {
        let n = extent(shape)?;
        let mut ptr = std::ptr::null_mut();
        check(unsafe { cudaMalloc(&mut ptr, n * 4) })?;
        self.record(|s| {
            s.live_bytes += (n * 4) as u64;
            s.peak_bytes = s.peak_bytes.max(s.live_bytes);
            s.allocations += 1;
        });
        Ok(Buffer(Rc::new(Allocation {
            dev: self.clone(),
            ptr: ptr.cast(),
            n,
        })))
    }
    pub fn data(&self, data: &[f32]) -> Fallible<Buffer> {
        let b = self.alloc(&[data.len()])?;
        b.upload(data.as_ptr().cast())?;
        Ok(b)
    }
    // Buffer lengths are counted in four-byte words throughout the device API.
    pub fn data_f64(&self, data: &[f64]) -> Fallible<Buffer> {
        let b = self.alloc(&[data.len(), 2])?;
        b.upload(data.as_ptr().cast())?;
        Ok(b)
    }
    pub fn ids(&self, ids: &[usize], vocab: usize) -> Fallible<Buffer> {
        let words = ids
            .iter()
            .map(|&i| {
                if i < vocab {
                    Ok(i as i32)
                } else {
                    Err("resident token outside vocabulary")
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let b = self.alloc(&[words.len()])?;
        b.upload(words.as_ptr().cast())?;
        Ok(b)
    }
}

// Every signed product used by a kernel is the size of a checked buffer.
pub(super) fn extent(shape: &[usize]) -> Fallible<usize> {
    let n = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    n.filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| format!("unsupported resident dimensions {shape:?}"))
}

struct Allocation {
    dev: Device,
    ptr: Ptr,
    n: usize,
}
impl Drop for Allocation {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.ptr.cast());
        }
        self.dev.record(|s| s.live_bytes -= (self.n * 4) as u64);
    }
}

#[derive(Clone)]
pub(super) struct Buffer(Rc<Allocation>);
impl Buffer {
    pub fn p(&self) -> Ptr {
        self.0.ptr
    }
    pub fn len(&self) -> usize {
        self.0.n
    }
    pub fn n(&self) -> i32 {
        self.0.n as i32
    }
    pub fn dev(&self) -> &Device {
        &self.0.dev
    }
    pub fn like(&self) -> Fallible<Self> {
        self.dev().alloc(&[self.len()])
    }
    pub fn clear(&self) -> Fallible<()> {
        check(unsafe { cudaMemset(self.p().cast(), 0, 4 * self.len()) })
    }
    fn upload(&self, src: *const c_void) -> Fallible<()> {
        let bytes = self.len() * 4;
        check(unsafe { cudaMemcpy(self.p().cast(), src, bytes, 1) })?;
        self.dev().record(|s| {
            s.h2d_bytes += bytes as u64;
            s.h2d_copies += 1
        });
        Ok(())
    }
    pub fn read(&self) -> Fallible<Vec<f32>> {
        let mut out = vec![0.; self.len()];
        let bytes = 4 * out.len();
        check(unsafe { cudaMemcpy(out.as_mut_ptr().cast(), self.p().cast(), bytes, 2) })?;
        self.dev().record(|s| {
            s.d2h_bytes += bytes as u64;
            s.d2h_copies += 1
        });
        Ok(out)
    }
    pub fn copy_from(&self, dest: usize, src: &Self, start: usize, n: usize) -> Fallible<()> {
        if n > src.len().saturating_sub(start) || n > self.len().saturating_sub(dest) || n == 0 {
            return Err("resident copy exceeds allocation".into());
        }
        check(unsafe {
            cudaMemcpy(
                self.p().add(dest).cast(),
                src.p().add(start).cast(),
                4 * n,
                3,
            )
        })?;
        self.dev().record(|s| {
            s.d2d_bytes += (4 * n) as u64;
            s.d2d_copies += 1
        });
        Ok(())
    }
}
