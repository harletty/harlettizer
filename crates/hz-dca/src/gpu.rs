// SPDX-License-Identifier: GPL-3.0-or-later
use super::{Analysis, Encoder};
use std::ffi::c_void;
use std::time::{Duration, Instant};
pub(crate) const BATCH: usize = 16;
unsafe extern "C" {
    fn hz_new(
        c: *mut *mut c_void,
        a: *const i32,
        b: *const i32,
        s: *const i32,
        w: *const i32,
        l: *const i32,
        p: *const i32,
        o: *const i32,
        n: i32,
    ) -> bool;
    fn hz_free(c: *mut c_void);
    fn hz_start(c: *mut c_void, input: *const i32, n: i32) -> bool;
    fn hz_wait(c: *mut c_void, output: *mut i32, n: i32) -> bool;
}
pub(crate) struct Gpu {
    ptr: *mut c_void,
    input: Vec<i32>,
    output: Vec<[i32; 32]>,
    pub(crate) verify: bool,
    n: usize,
    frames: usize,
    waited: Duration,
}
// SAFETY: the owner moves once to the analysis thread. It exclusively
// owns the stream, device allocations and pinned input/output until drop.
unsafe impl Send for Gpu {}
impl Gpu {
    pub(crate) fn new(core: &Encoder, verify: bool) -> Option<Self> {
        let n = BATCH;
        if n == 0 {
            return None;
        }
        let s = &core.state;
        if s.fullband_channels != 5 || s.channels != 6 {
            return None;
        }
        let mut ptr = std::ptr::null_mut();
        let order: [i32; 5] = std::array::from_fn(|i| s.channel_order[i] as i32);
        let plan = core.mdct.gpu_plan();
        // SAFETY: all fixed-size tables are copied before hz_new returns.
        let ok = unsafe {
            hz_new(
                &mut ptr,
                s.auf.as_ptr().cast(),
                s.cb_to_add.as_ptr(),
                s.band_spectrum.as_ptr(),
                s.mdct_window.as_ptr(),
                s.cb_to_level.as_ptr(),
                plan.as_ptr(),
                order.as_ptr(),
                n as i32,
            )
        };
        if !ok {
            unsafe { hz_free(ptr) };

            return None;
        }
        Some(Self {
            ptr,
            input: vec![0; n * 3072],
            output: vec![[0; 32]; n],
            verify,
            n: 0,
            frames: 0,
            waited: Duration::ZERO,
        })
    }
    pub(crate) fn put(&mut self, i: usize, p: &[i32]) {
        self.input[i * 3072..(i + 1) * 3072].copy_from_slice(p);
    }
    pub(crate) fn start(&mut self, n: usize) {
        assert!(n > 0 && n <= self.output.len() && self.n == 0);
        // SAFETY: n complete input frames, synchronously staged in pinned memory.
        assert!(
            unsafe { hz_start(self.ptr, self.input.as_ptr(), n as i32) },
            "GPU DTS submit"
        );
        self.n = n;
    }
    pub(crate) fn wait(&mut self) {
        let t = Instant::now();
        assert!(
            unsafe { hz_wait(self.ptr, self.output.as_mut_ptr().cast(), self.n as i32) },
            "GPU DTS readback"
        );
        self.waited += t.elapsed();
        self.frames += self.n;
        self.n = 0;
    }
    pub(crate) fn install(&self, i: usize, a: &mut Analysis) {
        if self.verify {
            assert_eq!(self.output[i], a.band_masking_cb, "DTS mask");
        }
        a.band_masking_cb = self.output[i];
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { hz_free(self.ptr) };
        if !self.verify {
            return;
        }
        eprintln!(
            "{} DTS frames={} wait={:?} verify={}",
            env!("HZ_BACKEND"),
            self.frames,
            self.waited,
            self.verify
        );
    }
}

unsafe extern "C" {
    fn pred_new(p: *mut *mut c_void, table: *const i32) -> bool;
    fn pred_run(p: *mut c_void, input: *const i32, index: *mut i32) -> bool;
    fn pred_free(p: *mut c_void);
}
// This stream overlaps the independent mask analysis. Search one
// frame at a time: the next frame needs the four reconstructed samples
// that the CPU will produce after allocating and quantising this frame.
pub(super) struct Predictors {
    p: *mut c_void,
    verify: bool,
}
// SAFETY: the core thread owns and synchronously drains this private stream.
unsafe impl Send for Predictors {}
impl Drop for Predictors {
    fn drop(&mut self) {
        unsafe { pred_free(self.p) }
    }
}
impl Encoder {
    pub(crate) fn enable_predictors(&mut self, verify: bool) -> Option<()> {
        let Some(adpcm) = &self.adpcm else {
            return Some(());
        };
        if self.state.fullband_channels != 5 {
            return None;
        }
        let mut table = vec![0i32; 4096 * 14];
        for (i, row) in crate::tables::ADPCM_VB.iter().enumerate() {
            for j in 0..4 {
                table[j * 4096 + i] = i32::from(row[j]);
            }
            for j in 0..10 {
                table[(4 + j) * 4096 + i] = adpcm.premultiplied[i][j];
            }
        }
        let mut search = Predictors {
            p: std::ptr::null_mut(),
            verify,
        };
        // SAFETY: the 14 coefficient planes are uploaded synchronously.
        if !unsafe { pred_new(&mut search.p, table.as_ptr()) } {
            return None;
        }
        self.predictors = Some(search);
        Some(())
    }
}
impl Predictors {
    pub(super) fn search(
        &mut self,
        inputs: &[[[i32; 20]; 32]],
        found: &mut [crate::adpcm::Found],
        adpcm: &crate::adpcm::Adpcm,
    ) {
        let mut index = [0i32; 160];
        assert_eq!(found.len(), 160);
        assert!(inputs.len() >= 5);
        // SAFETY: contiguous arrays of 160 bands. Both copies complete here.
        assert!(unsafe { pred_run(self.p, inputs.as_ptr().cast(), index.as_mut_ptr()) });
        for ((band, slot), i) in inputs.iter().flatten().zip(found).zip(index) {
            assert!((0..4096).contains(&i));
            let scaled = band.map(|v| crate::adpcm::norm(i64::from(v), 7));
            slot.0 = crate::adpcm::evaluate(i as usize, &scaled, &mut slot.1);
            if self.verify {
                let mut diff = [0; 16];
                assert_eq!(slot.0, adpcm.subband_analysis(band, &mut diff));
                assert_eq!(slot.1, diff);
            }
        }
    }
}
