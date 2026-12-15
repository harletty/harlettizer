/* Adapted from opus1 0.3.0, src/analysis/tonality.rs.
Copyright 2026 restsend.com
Copyright 2026 gaojiangjie <gaojiangjie@live.com>

Copyright 2001-2023 Xiph.Org, Skype Limited, Octasic,
                    Jean-Marc Valin, Timothy B. Terriberry,
                    CSIRO, Gregory Maxwell, Mark Borgerding,
                    Erik de Castro Lopo, Mozilla, Amazon
Copyright 2013 Koen Vos
Copyright 2014-2020 Cisco Systems, Inc.
Copyright 2014-2015 Vidyo
Copyright 2017, 2021 Google Inc.
Copyright 2018 David Rowe
Copyright 2024 Arm Limited

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

- Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

- Neither the name of Internet Society, IETF or IETF Trust, nor the
names of specific contributors, may be used to endorse or promote
products derived from this software without specific prior written
permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
//! One independent substream per SIMD lane. All per-lane sums keep the
//! original scalar order. No fused multiply-add or approximate reciprocal.
use super::*;
use crate::fft::{Complex, Sample, stage};
use std::arch::x86_64::*;
use std::ops::{Add, Div, Mul, Neg, Sub};
macro_rules! op {
    ($trait:ident,$method:ident,$intr:ident) => {
        impl $trait for V {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                // SAFETY: private vector operations run only inside the
                // corresponding runtime-checked target feature function.
                unsafe { Self($intr(self.0, other.0)) }
            }
        }
    };
}

const W: usize = 16;
#[derive(Clone, Copy)]
struct V(__m512);
op!(Add, add, _mm512_add_ps);
op!(Sub, sub, _mm512_sub_ps);
op!(Mul, mul, _mm512_mul_ps);
op!(Div, div, _mm512_div_ps);
impl V {
    #[inline(always)]
    fn array(self) -> [f32; W] {
        // SAFETY: equal-sized vectors and arrays have identical lane order.
        unsafe { std::mem::transmute(self.0) }
    }
    #[inline(always)]
    fn from(a: [f32; W]) -> Self {
        // SAFETY: all bit patterns are valid in the matching vector.
        Self(unsafe { std::mem::transmute(a) })
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        // SAFETY: called only by the feature-checked kernel.
        unsafe { Self(_mm512_min_ps(self.0, other.0)) }
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        // SAFETY: called only by the feature-checked kernel.
        unsafe { Self(_mm512_max_ps(self.0, other.0)) }
    }
}
#[inline(always)]
fn pick_lt(a: V, b: V, yes: V, no: V) -> V {
    // SAFETY: only called inside the AVX-512F kernel.
    unsafe {
        V(_mm512_mask_blend_ps(
            _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a.0, b.0),
            no.0,
            yes.0,
        ))
    }
}
impl Sample for V {}
#[inline(always)]
fn v(x: f32) -> V {
    V::from([x; W])
}
impl Mul<f32> for V {
    type Output = Self;
    #[inline(always)]
    fn mul(self, x: f32) -> Self {
        self * v(x)
    }
}
impl Neg for V {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        v(-0.) - self
    }
}
#[inline(always)]
fn atan(y: V, x: V) -> V {
    let (a, b) = (x * x, y * y);
    let hi = a.max(b);
    let lo = a.min(b);
    let xy = x * y;
    let c1 = pick_lt(y, v(0.), v(-ATAN_E), v(ATAN_E));
    let c2 = pick_lt(xy, v(0.), v(-ATAN_E), v(ATAN_E));
    // Both branches use the same ratio. Avoid 0/0 on silent lanes.
    let den = (hi + lo * ATAN_B) * (hi + lo * ATAN_C);
    let r = xy * (hi + lo * ATAN_A) / pick_lt(a + b, v(1e-18), v(1.), den);
    pick_lt(a + b, v(1e-18), v(0.), pick_lt(a, b, c1 - r, (r + c1) - c2))
}

#[inline(always)]
fn residual(x: V) -> V {
    let q = pick_lt(x, v(0.), v(-8388608.), v(8388608.));
    x - ((x + q) - q)
}
pub(super) struct History {
    rows: Vec<[f32; 960]>,
    x: Vec<V>,
    filter: [V; 3],
    hp: V,
    fill: usize,
    angle: Vec<V>,
    delta: Vec<V>,
    modulation: Vec<V>,
}
impl History {
    pub(super) fn new() -> Option<Self> {
        if !is_x86_feature_detected!("avx512f") {
            return None;
        }
        let z = v(0.);
        Some(Self {
            rows: vec![[0.; 960]; STREAMS],
            x: vec![z; 720],
            filter: [z; 3],
            hp: z,
            fill: 240,
            angle: vec![z; 240],
            delta: vec![z; 240],
            modulation: vec![z; 240],
        })
    }

    pub(super) fn run(
        &mut self,
        pcm: [&[f32]; STREAMS],
        results: &mut [Prepared; STREAMS],
        frame: usize,
    ) {
        let len = frame.min(960);
        for j in 0..frame / len {
            for (i, row) in self.rows.iter_mut().enumerate() {
                let ch = results[i].channels;
                downmix(&mut row[..len], &pcm[i][j * len * ch..], ch);
            }
            // SAFETY: History::new checks CPU and OS support before
            // constructing this private state. No other entry to the kernel.
            unsafe { self.process(results.each_mut().map(|p| &mut p.windows[j]), len) };
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn process(&mut self, mut out: [&mut Window; STREAMS], len: usize) {
        let st = self;
        let rows = &st.rows;
        // Fixed lane assignment across calls, with zero padding for the tail.
        const ZERO: [f32; 960] = [0.; 960];
        let mut rows_by_lane = [&ZERO; W];
        for (dst, src) in rows_by_lane.iter_mut().zip(rows) {
            *dst = src;
        }
        let mut hp = v(0.);
        let [mut s0, mut s1, mut s2] = st.filter;
        for (i, y) in st.x[st.fill..][..len / 2].iter_mut().enumerate() {
            let even = V::from(std::array::from_fn(|j| rows_by_lane[j][2 * i]));
            let odd = V::from(std::array::from_fn(|j| rows_by_lane[j][2 * i + 1]));
            let x0 = (even - s0) * 0.6074371;
            let x1 = (odd - s1) * 0.15063;
            let x2 = (-odd - s2) * 0.15063;
            let first = s0 + x0;
            let high = (first + s2) + x2;
            hp = hp + high * high;
            *y = ((first + s1) + x1) * 0.5;
            s0 = even + x0;
            s1 = odd + x1;
            s2 = -odd + x2;
        }
        st.filter = [s0, s1, s2];
        st.hp = st.hp + hp * SCALE_ENER;
        st.fill += len / 2;
        if st.fill < ANALYSIS_BUF_SIZE {
            // The first half of a 20 ms window. Keep the default Partial status.
            return;
        }
        let mut peak = v(0.);
        for &x in &st.x {
            peak = peak.max(x.max(-x));
        }
        // State::packet always requests 24-bit silence detection.
        let threshold = v(1. / 16777216.);
        let mut any = false;
        for (k, row) in out.iter_mut().enumerate() {
            row.hp = st.hp.array()[k];
            row.status = if peak.array()[k] > threshold.array()[k] {
                any = true;
                Status::Active
            } else {
                Status::Silent
            };
        }
        if any {
            spectrum(st, &mut out, peak, threshold);
        }
        st.x.copy_within(480..720, 0);
        st.fill = 240;
        st.hp = v(0.);
    }
}

#[inline(always)]
fn spectrum(st: &mut History, out: &mut [&mut Window; STREAMS], peak: V, threshold: V) {
    let mut data = [Complex(v(0.), v(0.)); 480];
    let order = transform::order(480);
    for i in 0..240 {
        let w = v(ANALYSIS_WINDOW[i]);
        for j in [i, 479 - i] {
            data[order[j] as usize] = Complex(
                (w * st.x[j]) * (1. / 480.),
                (w * st.x[j + 240]) * (1. / 480.),
            );
        }
    }
    stage::<4, 1, _>(&mut data);
    stage::<2, 4, _>(&mut data);
    stage::<4, 8, _>(&mut data);
    stage::<3, 32, _>(&mut data);
    stage::<5, 96, _>(&mut data);
    let mut ton = [v(0.); 240];
    let mut alt = ton;
    let mut noise = ton;
    let mut energy = ton;
    for i in 1..240 {
        let Complex(ar, ai) = data[i];
        let Complex(br, bi) = data[480 - i];
        let a = atan(ai - bi, ar + br) * INV_TWO_PI;
        let b = atan(br - ar, ai + bi) * INV_TWO_PI;
        let d = a - st.angle[i];
        let d2 = b - a;
        let x = residual(d - st.delta[i]);
        let y = residual(d2 - d);
        noise[i] = x.max(-x) + y.max(-y);
        let x = (x * x) * (x * x);
        let y = (y * y) * (y * y);
        let avg = ((st.modulation[i] + x) + y * 2.) * 0.25;
        ton[i] = v(1.) / (v(1.) + avg * TONALITY_SCALE) - v(0.015);
        alt[i] = v(1.) / (v(1.) + y * TONALITY_SCALE) - v(0.015);
        energy[i] = ((br * br + ar * ar) + ai * ai) + bi * bi;
        // A silent stream keeps its own history even if another lane is active.
        st.angle[i] = pick_lt(threshold, peak, b, st.angle[i]);
        st.delta[i] = pick_lt(threshold, peak, d2, st.delta[i]);
        st.modulation[i] = pick_lt(threshold, peak, y, st.modulation[i]);
    }
    for i in 2..239 {
        let t = alt[i].min(alt[i - 1].max(alt[i + 1]));
        ton[i] = ton[i].max(t - v(0.1)) * 0.9;
    }
    let ar = data[0].0 * 2.;
    let ai = data[0].1 * 2.;
    let dc = ((((ai * ai + ar * ar) + energy[1]) + energy[2]) + energy[3]) * SCALE_ENER;
    for (k, r) in out.iter_mut().enumerate() {
        r.stats.dc = dc.array()[k];
    }
    for b in 0..NB_TBANDS {
        let [mut e, mut t, mut n, mut raw] = [v(0.); 4];
        for i in TBANDS[b]..TBANDS[b + 1] {
            let a = energy[i] * SCALE_ENER;
            e = e + a;
            t = t + a * v(0.).max(ton[i]);
            n = n + (a + a) * (v(0.5) - noise[i]);
            raw = raw + energy[i];
        }
        let sums = [e, t, n, raw * SCALE_ENER];
        for (k, r) in out.iter_mut().enumerate() {
            r.stats.bands[b] = sums.map(|sum| sum.array()[k]);
        }
    }
}
