// SPDX-License-Identifier: GPL-3.0-or-later
use super::{band_of, wide};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
unsafe extern "C" {
    fn joc_new(
        p: *mut *mut c_void,
        m: i32,
        objects: i32,
        t: *const f32,
        b: *const i32,
        r: *const f64,
    ) -> bool;
    fn joc_start(
        p: *mut c_void,
        slots: *const f32,
        fit: bool,
        w: *mut c_void,
        prefetch: bool,
    ) -> bool;
    fn joc_wait(
        p: *mut c_void,
        w: *mut f64,
        g: *mut f64,
        cells: *mut f64,
        blocked: *mut bool,
    ) -> bool;
    fn joc_store(p: *mut *mut c_void, m: i32, count: i32) -> bool;
    fn joc_release(p: *mut c_void);
    fn joc_fetch(p: *mut c_void, out: *mut f64, n: i32) -> bool;
    fn joc_free(p: *mut c_void);
}
pub(super) struct Gpu {
    p: *mut c_void,
    slots: Vec<f32>,
    m: usize,
    objects: usize,
    pub verify: bool,
    frames: usize,
    last_reads: u64,
    prefetch: bool,
    prefetched: usize,

    stats: std::sync::Arc<Stats>,
}
// SAFETY: the unique owner controls an explicit stream. No thread-local
// handles or Rust pointers are kept by the runtime between calls.
unsafe impl Send for Gpu {}
impl Gpu {
    pub fn new(ch: usize, objects: usize, verify: bool) -> Option<Self> {
        if ch != 5 || !(1..=15).contains(&objects) {
            return None;
        }
        let roots: [f64; 1536] =
            std::array::from_fn(|i| (std::f64::consts::PI * (i as f64 + 0.5) / 1536.0).sin());
        let bands: [i32; 64] = std::array::from_fn(|i| band_of(i) as i32);
        let t = crate::qmf::gpu_tables();
        let mut p = std::ptr::null_mut();
        let m = 12 * ch;
        // SAFETY: 1472 modulation coefficients, 64 band numbers and 1536 weights.
        if !unsafe {
            joc_new(
                &mut p,
                m as i32,
                objects as i32,
                t.as_ptr(),
                bands.as_ptr(),
                roots.as_ptr(),
            )
        } {
            unsafe { joc_free(p) };

            return None;
        }
        Some(Self {
            p,
            m,
            objects,
            slots: vec![0.0; ch * 1536 + objects * 1536],
            verify,
            frames: 0,
            last_reads: 0,
            prefetch: false,
            prefetched: 0,

            stats: Default::default(),
        })
    }
    pub fn start(
        &mut self,
        slots: &[&[f32]],
        fit: bool,
        signals: &[Vec<f32>],
        weights: &mut Store,
    ) {
        assert_eq!(slots.len() * 12, self.m);
        for (dst, s) in self.slots.chunks_exact_mut(1536).zip(slots) {
            dst.copy_from_slice(s);
        }
        let tail = &mut self.slots[slots.len() * 1536..];
        if signals.is_empty() {
            tail.fill(0.0);
        } else {
            assert_eq!(signals.len(), self.objects);
            for (dst, s) in tail.chunks_exact_mut(1536).zip(signals) {
                dst.copy_from_slice(s);
            }
        }
        assert_eq!(weights.n, 1536 * wide(self.m));
        // The normal recycling path has already taken the previous result.
        // A caller discarding a plan must still fence its pinned input.
        if weights.in_flight {
            weights.wait();
        }
        weights.cache.take();
        // Feedback changes only the timing of the identical copy. At least
        // eight reads per 32 submissions justify prefetch.
        if self.frames.is_multiple_of(32) {
            let reads = self.stats.reads.load(Ordering::Relaxed);
            self.prefetch = reads - self.last_reads >= 8;
            self.last_reads = reads;
        }
        weights.prefetched = fit && self.prefetch;
        self.prefetched += usize::from(weights.prefetched);
        assert!(unsafe { joc_start(self.p, self.slots.as_ptr(), fit, weights.p, self.prefetch) });
        self.frames += 1;
        weights.in_flight = true;
        if !fit {
            weights.wait();
        }
    }
}
impl Plan {
    pub(super) fn take(&mut self) {
        let t = Instant::now();
        // Only the result associated with this frame is needed. The next frame
        // may already be executing on the same stream.
        let mut blocked = false;
        assert!(unsafe {
            joc_wait(
                self.w.p,
                self.rhs.as_mut_ptr(),
                self.gram.as_mut_ptr(),
                self.cells.as_mut_ptr(),
                &mut blocked,
            )
        });
        self.w.in_flight = false;
        self.stats
            .blocked
            .fetch_add(blocked as u64, Ordering::Relaxed);
        self.stats
            .wait
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { joc_free(self.p) };
        if !self.verify {
            return;
        }
        eprintln!(
            "{} JOC frames={} prefetched={} demand={} blocked={} wait={:?} verify={}",
            env!("HZ_BACKEND"),
            self.frames,
            self.prefetched,
            self.stats.demand.load(Ordering::Relaxed),
            self.stats.blocked.load(Ordering::Relaxed),
            Duration::from_nanos(self.stats.wait.load(Ordering::Relaxed)),
            self.verify
        );
    }
}

// Paired with one probe frame. The old buffers are recycled with the job.
#[derive(Default)]
struct Stats {
    wait: AtomicU64,
    reads: AtomicU64,
    demand: AtomicU64,
    blocked: AtomicU64,
}
/// One reusable device result. Return it to the same producer after the fit.
pub struct Plan {
    stats: std::sync::Arc<Stats>,
    pub(super) w: Box<Store>,
    pub(super) rhs: Vec<f64>,
    pub(super) gram: Vec<f64>,

    pub(super) cells: Vec<f64>,
    pub(super) verify: bool,
}
/// Starts QMF analysis ahead of the CPU estimator, in frame order.
pub struct Ahead {
    gpu: Gpu,
    started: bool,
}
impl Ahead {
    pub fn new(ch: usize, objects: usize, verify: bool) -> Option<Self> {
        Some(Self {
            gpu: Gpu::new(ch, objects, verify)?,
            started: false,
        })
    }
    /// Supply five decoded channels and one 1536-sample plane per object.
    /// Finish with a zero frame and an empty signal list to drain the delay.
    pub fn prepare(&mut self, input: &[&[f32]], signals: &[Vec<f32>], out: &mut Option<Plan>) {
        let m = self.gpu.m;
        let plan = out.get_or_insert_with(|| Plan {
            stats: self.gpu.stats.clone(),
            w: Box::new(Store::new(m, self.gpu.objects, self.gpu.stats.clone())),
            rhs: vec![0.0; self.gpu.objects * m],
            gram: vec![0.0; m * m],

            cells: vec![0.; 36 * 12 * (15 + 6 * self.gpu.objects)],
            verify: self.gpu.verify,
        });
        assert!(std::sync::Arc::ptr_eq(&plan.stats, &self.gpu.stats));
        assert_eq!(plan.gram.len(), m * m);
        assert_eq!(plan.rhs.len(), m * self.gpu.objects);
        self.gpu.start(input, self.started, signals, &mut plan.w);
        self.started = true;
    }
}

// One buffer per in-flight job. Read it only on a stepped refit or verification.
// A job is never reused until the estimator releases it.
pub(super) struct Store {
    in_flight: bool,
    prefetched: bool,
    p: *mut c_void,
    n: usize,
    stats: std::sync::Arc<Stats>,
    cache: std::sync::OnceLock<Vec<f64>>,
}
// SAFETY: submission requires exclusive access. An event fences the
// download before any consumer is allowed to see the matrix. Concurrent readers share a single blocking readback.
unsafe impl Send for Store {}
unsafe impl Sync for Store {}
impl Store {
    fn wait(&mut self) {
        assert!(unsafe {
            joc_wait(
                self.p,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        });
        self.in_flight = false;
    }

    fn new(m: usize, count: usize, stats: std::sync::Arc<Stats>) -> Self {
        let n = 1536 * wide(m);
        let mut p = std::ptr::null_mut();

        if !unsafe { joc_store(&mut p, m as i32, count as i32) } {
            unsafe { joc_release(p) };
            panic!("GPU JOC allocation failed");
        }
        Self {
            p,
            n,
            stats,
            in_flight: false,
            prefetched: false,
            cache: Default::default(),
        }
    }
    pub(super) fn values(&self) -> &[f64] {
        self.cache.get_or_init(|| {
            self.stats.reads.fetch_add(1, Ordering::Relaxed);
            if !self.prefetched {
                self.stats.demand.fetch_add(1, Ordering::Relaxed);
            }
            let mut x = vec![0.0; self.n];
            assert!(unsafe { joc_fetch(self.p, x.as_mut_ptr(), self.n as i32) });
            x
        })
    }
}
impl Drop for Store {
    fn drop(&mut self) {
        unsafe { joc_release(self.p) };
    }
}
