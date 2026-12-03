//! One matrix multiplication contract for forward and both VJPs.
//! The scalar path is the deterministic reference; the optional native CUDA
//! backend keeps immutable weight allocations resident, not the autograd tape.
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{c_char, c_void, CStr, CString},
    rc::{Rc, Weak},
};

extern "C" {
    fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
    fn dlerror() -> *const c_char;
}

type Create = unsafe extern "C" fn() -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type Upload = unsafe extern "C" fn(*const f32, usize) -> *mut c_void;
type Release = unsafe extern "C" fn(*mut c_void);
type Run = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    *const f32,
    *const c_void,
    *mut f32,
) -> i32;

struct Backend {
    library: *mut c_void,
    context: *mut c_void,
    destroy: Destroy,
    upload: Upload,
    release: Release,
    run: Run,
    weights: HashMap<usize, (Weak<Vec<f32>>, *mut c_void)>,
    min_work: usize,
    calls: usize,
    uploaded: usize,
    transferred: usize,
}

impl Backend {
    fn open() -> Option<Self> {
        let path = CString::new(std::env::var("FERRIC_GEMM_LIBRARY").ok()?)
            .expect("invalid GEMM library path");
        unsafe {
            let library = dlopen(path.as_ptr(), 2);
            if library.is_null() {
                let error = dlerror();
                panic!(
                    "Ferric GEMM backend load failed: {}",
                    if error.is_null() {
                        "unknown".into()
                    } else {
                        CStr::from_ptr(error).to_string_lossy()
                    }
                );
            }
            macro_rules! symbol {
                ($name:literal, $ty:ty) => {{
                    let p = dlsym(library, concat!($name, "\0").as_ptr().cast());
                    assert!(!p.is_null(), "missing GEMM symbol {}", $name);
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            let create = symbol!("ferric_gemm_create", Create);
            let context = create();
            assert!(
                !context.is_null(),
                "Ferric GEMM backend initialization failed"
            );
            Some(Self {
                library,
                context,
                destroy: symbol!("ferric_gemm_destroy", Destroy),
                upload: symbol!("ferric_gemm_upload", Upload),
                release: symbol!("ferric_gemm_release", Release),
                run: symbol!("ferric_gemm_run", Run),
                weights: HashMap::new(),
                min_work: std::env::var("FERRIC_GEMM_MIN_WORK")
                    .ok()
                    .map(|v| v.parse().expect("invalid FERRIC_GEMM_MIN_WORK"))
                    .unwrap_or(262144),
                calls: 0,
                uploaded: 0,
                transferred: 0,
            })
        }
    }
    fn multiply(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        ta: bool,
        tb: bool,
        a: &Rc<Vec<f32>>,
        b: &Rc<Vec<f32>>,
        cache: bool,
    ) -> Option<Vec<f32>> {
        if m == 0 || n == 0 || k == 0 || m.saturating_mul(n).saturating_mul(k) < self.min_work {
            return None;
        }
        let (mi, ni, ki) = (
            i32::try_from(m).unwrap(),
            i32::try_from(n).unwrap(),
            i32::try_from(k).unwrap(),
        );
        // Weak identity is intentionally retained: Rc::make_mut dissociates
        // the weak pointer on mutation, including versionless COW edits.
        self.weights.retain(|_, (weak, ptr)| {
            if weak.strong_count() == 0 {
                unsafe { (self.release)(*ptr) };
                false
            } else {
                true
            }
        });
        let mut device_b = std::ptr::null_mut();
        if cache && b.len() >= 65536 {
            let key = Rc::as_ptr(b) as usize;
            device_b = if let Some((_, p)) = self.weights.get(&key) {
                *p
            } else {
                let p = unsafe { (self.upload)(b.as_ptr(), b.len()) };
                assert!(!p.is_null(), "Ferric GEMM weight upload failed");
                self.weights.insert(key, (Rc::downgrade(b), p));
                self.uploaded += b.len() * 4;
                p
            };
        }
        let mut c = vec![0.; m * n];
        let status = unsafe {
            (self.run)(
                self.context,
                mi,
                ni,
                ki,
                ta as i32,
                tb as i32,
                a.as_ptr(),
                b.as_ptr(),
                device_b,
                c.as_mut_ptr(),
            )
        };
        assert_eq!(
            status, 0,
            "Ferric GEMM execution failed; no silent fallback"
        );
        self.calls += 1;
        self.transferred += 4 * (a.len() + c.len() + if device_b.is_null() { b.len() } else { 0 });
        Some(c)
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        if std::env::var_os("FERRIC_GEMM_STATS").is_some() {
            eprintln!(
                "ferric_gemm calls={} weight_upload_bytes={} other_transfer_bytes={}",
                self.calls, self.uploaded, self.transferred
            );
        }
        unsafe {
            for (_, (_, ptr)) in self.weights.drain() {
                (self.release)(ptr);
            }
            (self.destroy)(self.context);
            dlclose(self.library);
        }
    }
}

thread_local! { static BACKEND: RefCell<Option<Backend>> = RefCell::new(Backend::open()); }

pub(crate) fn accelerated(
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
    a: &Rc<Vec<f32>>,
    b: &Rc<Vec<f32>>,
    cache: bool,
) -> Option<Vec<f32>> {
    BACKEND.with(|ctx| {
        ctx.borrow_mut()
            .as_mut()?
            .multiply(m, n, k, ta, tb, a, b, cache)
    })
}

pub(crate) fn reference(
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
    a: &[f32],
    b: &[f32],
) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), n * k);
    let mut c = vec![0.; m * n];
    if tb {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.;
                for l in 0..k {
                    sum += a[if ta { l * m + i } else { i * k + l }] * b[j * k + l];
                }
                c[i * n + j] = sum;
            }
        }
    } else if n != 0 {
        for (i, row) in c.chunks_exact_mut(n).enumerate() {
            for l in 0..k {
                let x = a[if ta { l * m + i } else { i * k + l }];
                for (out, &w) in row.iter_mut().zip(&b[l * n..(l + 1) * n]) {
                    *out += x * w;
                }
            }
        }
    }
    c
}
