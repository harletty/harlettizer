/* Adapted from opus1 0.3.0, src/pitch.rs.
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

use crate::celt::celt_lpc::{autocorr, lpc};

use crate::celt::fixedvec::FixedVec;
use crate::celt::mathops::mac;

const PITCH_BUF_MAX: usize = 1024;

// The portable reference rounds each product before the addition.
// The x86 build also depends on the grouping of the lags (see x86.rs).
#[cfg(not(all(target_arch = "x86_64", not(feature = "scalar"))))]
fn xcorr_by_sample_scalar(x: &[f32], y: &[f32], out: &mut [f32], len: usize) {
    const L: usize = 8;
    let lags = out.len();
    if lags == 0 {
        return;
    }
    let x = &x[..len];
    let y = &y[..len + lags - 1];

    if lags < L {
        for (k, o) in out.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (&xj, &yj) in x.iter().zip(&y[k..]) {
                acc = mac(acc, xj, yj);
            }
            *o = acc;
        }
        return;
    }

    let mut pass = |k: usize| {
        let mut acc = [0.0f32; L];
        // `windows(L)` gives y[j + k..j + k + L] for j = 0, 1, ..; the zip
        // stops after `len` of them.
        for (&xj, yw) in x.iter().zip(y[k..].windows(L)) {
            for l in 0..L {
                acc[l] = mac(acc[l], xj, yw[l]);
            }
        }
        out[k..k + L].copy_from_slice(&acc);
    };
    let mut k = 0;
    while k + L <= lags {
        pass(k);
        k += L;
    }
    if k < lags {
        // The last pass starts early enough to end at the last lag. It
        // computes some lags a second time, with the same result.
        pass(lags - L);
    }
}

#[inline(always)]
pub(crate) fn celt_inner_prod(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len();
    // The only bounds check. The loads below rely on it.
    let y = &y[..n];

    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    {
        super::x86::dot(x, y)
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "scalar"))))]
    {
        let mut xy = 0.0f32;
        for (&a, &b) in x.iter().zip(y) {
            xy = mac(xy, a, b);
        }
        xy
    }
}

pub fn inner_prod(x: &[f32], y: &[f32], n: usize) -> f32 {
    // The kernels take exactly `n` samples of each, so a short slice panics
    // here.
    let (x, y) = (&x[..n], &y[..n]);

    celt_inner_prod(x, y)
}

pub fn dual_inner_prod(x: &[f32], y1: &[f32], y2: &[f32], n: usize) -> (f32, f32) {
    // As in `inner_prod`: the kernels take exactly `n` samples of each.
    let (x, y1, y2) = (&x[..n], &y1[..n], &y2[..n]);

    (celt_inner_prod(x, y1), celt_inner_prod(x, y2))
}

pub fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    let max_pitch = if len > 0 {
        max_pitch.min((y.len() + 1).saturating_sub(len))
    } else {
        0
    };
    if max_pitch == 0 {
        return;
    }
    // The kernels take exactly `len` samples of `x`, so a short `x` panics
    // here. `y` holds `len + max_pitch - 1` samples (`max_pitch` was limited
    // to that above).
    let x = &x[..len];

    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    super::x86::xcorr(x, y, &mut xcorr[..max_pitch]);
    #[cfg(not(all(target_arch = "x86_64", not(feature = "scalar"))))]
    xcorr_by_sample_scalar(x, y, &mut xcorr[..max_pitch], len);
}

fn inner_prod_many(x: &[f32], y: &[f32], offsets: &[usize], n: usize, out: &mut [f32]) {
    inner_prod_many_side(x, y, offsets, n, out, &mut || {});
}

fn inner_prod_many_side<F: FnMut()>(
    x: &[f32],
    y: &[f32],
    offsets: &[usize],
    n: usize,
    out: &mut [f32],
    side: &mut F,
) {
    assert_eq!(offsets.len(), out.len());

    {
        let _ = side;
        for (o, &off) in out.iter_mut().zip(offsets) {
            *o = inner_prod(x, &y[off..], n);
        }
    }
}

pub fn pitch_downsample(x: &[&[f32]], x_lp: &mut [f32], len: usize, c: usize, factor: usize) {
    let offset = factor / 2;

    if x_lp.len() < len || len == 0 {
        return;
    }

    // Outputs below `full` have all three inputs in every channel. For a
    // decimation by two of one or two channels they are computed without a
    // test per sample. The encoder and the concealment pass channels of
    // exactly `2 * len` samples, so that is every output.
    let mut full = 1;
    if factor == 2 && (c == 1 || c == 2) {
        let shortest = x[..c].iter().map(|x_k| x_k.len()).min().unwrap_or(0);
        // 2 * i + 1 < shortest is the same as i < shortest / 2.
        let avail = len.min(shortest / 2);
        if avail >= 2 {
            let out = &mut x_lp[..avail];
            if c == 1 {
                decimate2([x[0]], out);
            } else {
                decimate2([x[0], x[1]], out);
            }
            full = avail;
        }
    }

    // The general case, and the outputs near the end of a short channel.
    for i in full..len {
        let mut val = 0.0f32;
        for (k, x_k) in x[..c].iter().enumerate() {
            let idx_p = factor * i + offset;
            if idx_p < x_k.len() {
                let v = lowpass3(x_k[factor * i - offset], x_k[factor * i], x_k[idx_p]);
                val = if k == 0 { v } else { val + v };
            }
        }
        x_lp[i] = val;
    }

    // Output 0 has no sample before it: 0.25 * x[offset] + 0.5 * x[0].
    let mut val = 0.0f32;
    for (k, x_k) in x[..c].iter().enumerate() {
        if offset < x_k.len() {
            let v = mac(0.5 * x_k[0], x_k[offset], 0.25);
            val = if k == 0 { v } else { val + v };
        }
    }
    x_lp[0] = val;

    flatten_spectrum(&mut x_lp[..len]);
}

#[inline(always)]
fn lowpass3(before: f32, centre: f32, after: f32) -> f32 {
    mac(mac(0.25 * after, before, 0.25), centre, 0.5)
}

fn flatten_spectrum(x_lp: &mut [f32]) {
    let len = x_lp.len();
    if len < 5 {
        // The autocorrelation needs more samples than lags. libopus is
        // never called with so few.
        return;
    }
    let mut ac = [0.0f32; 5];
    autocorr(x_lp, &mut ac, None, 0, 4, len);
    flatten_with(x_lp, ac);
}

fn flatten_with(x_lp: &mut [f32], mut ac: [f32; 5]) {
    // "Noise floor -40 dB"
    ac[0] *= 1.0001;
    // "Lag windowing": C `ac[i] -= ac[i]*(.008f*i)*(.008f*i)`.
    for (i, a) in ac.iter_mut().enumerate().skip(1) {
        let f = 0.008 * i as f32;
        *a = mac(*a, -(*a * f), f);
    }

    let mut coef = [0.0f32; 4];
    lpc(&mut coef, &ac, 4);
    let mut tmp = 1.0f32;
    for v in coef.iter_mut() {
        tmp *= 0.9;
        *v *= tmp;
    }
    // "Add a zero"
    let c1 = 0.8f32;
    let lpc2 = [
        coef[0] + 0.8,
        mac(coef[1], c1, coef[0]),
        mac(coef[2], c1, coef[1]),
        mac(coef[3], c1, coef[2]),
        c1 * coef[3],
    ];
    celt_fir5(x_lp, &lpc2);
}

fn celt_fir5(x: &mut [f32], num: &[f32; 5]) {
    celt_fir5_scalar(x, num, [0.0; 5]);
}

#[inline(always)]
fn celt_fir5_scalar(x: &mut [f32], num: &[f32; 5], mut mem: [f32; 5]) {
    for v in x.iter_mut() {
        let mut sum = *v;
        for (&n, &m) in num.iter().zip(&mem) {
            sum = mac(sum, n, m);
        }
        mem = [*v, mem[0], mem[1], mem[2], mem[3]];
        *v = sum;
    }
}

#[inline(always)]
fn decimate2<const C: usize>(x: [&[f32]; C], out: &mut [f32]) {
    decimate2_scalar(x, out);
}

#[inline(always)]
fn decimate2_scalar<const C: usize>(x: [&[f32]; C], out: &mut [f32]) {
    let n = out.len();
    if n < 2 {
        return;
    }
    for (k, x_k) in x.iter().enumerate() {
        // Pairs (x[2i - 1], x[2i]) and (x[2i], x[2i + 1]) for i = 1..n.
        let before = x_k[1..2 * n - 1].chunks_exact(2);
        let after = x_k[2..2 * n].chunks_exact(2);
        for ((o, b), a) in out[1..].iter_mut().zip(before).zip(after) {
            let val = lowpass3(b[0], a[0], a[1]);
            *o = if k == 0 { val } else { *o + val };
        }
    }
}

struct BestPitch {
    num: [f32; 2],
    den: [f32; 2],
    pitch: [usize; 2],
}

impl BestPitch {
    fn new() -> Self {
        Self {
            num: [-1.0, -1.0],
            den: [0.0, 0.0],
            pitch: [0, 1],
        }
    }

    #[inline(always)]
    fn take(&mut self, i: usize, num: f32, syy: f32) {
        if num * self.den[0] > self.num[0] * syy {
            self.num[1] = self.num[0];
            self.den[1] = self.den[0];
            self.pitch[1] = self.pitch[0];
            self.num[0] = num;
            self.den[0] = syy;
            self.pitch[0] = i;
        } else {
            self.num[1] = num;
            self.den[1] = syy;
            self.pitch[1] = i;
        }
    }

    #[inline(always)]
    fn consider(&mut self, i: usize, xc: f32, syy: f32) {
        if xc > 0.0 {
            // libopus scales the correlation before it squares it ("this
            // should avoid both underflows and overflows (inf) when squaring
            // xcorr16", celt/pitch.c, find_best_pitch).
            let xc16 = xc * 1e-12;
            let num = xc16 * xc16;
            if num * self.den[1] > self.num[1] * syy {
                self.take(i, num, syy);
            }
        }
    }
}

fn best_pitch_from(xcorr: &[f32], syy: &[f32], best_pitch: &mut [usize; 2]) {
    let n = xcorr.len();
    let syy = &syy[..n];
    let mut best = BestPitch::new();

    let i = 0;
    for k in i..n {
        best.consider(k, xcorr[k], syy[k]);
    }
    *best_pitch = best.pitch;
}

struct WindowEnergies<'a> {
    leaving: &'a [f32],
    entering: &'a [f32],
    syy: f32,
    next: usize,
    table: &'a mut [f32],
}

impl<'a> WindowEnergies<'a> {
    fn new(y: &'a [f32], len: usize, first: f32, table: &'a mut [f32]) -> Self {
        let n = table.len();
        Self {
            leaving: &y[..n],
            entering: &y[len..len + n],
            syy: first,
            next: 0,
            table,
        }
    }

    fn fill_exact(&mut self, end: usize) {
        for i in self.next..end {
            self.table[i] = self.syy;
            let (old, new) = (self.leaving[i], self.entering[i]);
            self.syy += mac(-(old * old), new, new);
            if self.syy < 1.0 {
                self.syy = 1.0;
            }
        }
        self.next = end;
    }

    fn increments(&mut self, end: usize) {
        let range = self.next..end;
        let (old, new) = (&self.leaving[range.clone()], &self.entering[range.clone()]);
        let out = &mut self.table[range];

        let done = 0;
        for ((d, &o), &w) in out[done..].iter_mut().zip(&old[done..]).zip(&new[done..]) {
            *d = mac(-(o * o), w, w);
        }
    }

    fn filled(&self) -> &[f32] {
        &self.table[..self.next]
    }

    fn fill_to<B: Beside>(&mut self, end: usize, beside: &mut B) {
        if end <= self.next {
            return;
        }
        let (start, first) = (self.next, self.syy);
        self.increments(end);

        let table = &mut self.table[start..end];
        let mut s = first;
        for part in table.chunks_mut(B::EVERY) {
            for t in part {
                let d = *t;
                *t = s;
                s += d;
            }
            beside.fill(1);
        }
        self.syy = s;
        self.next = end;
        if below_one(table) || s < 1.0 {
            (self.next, self.syy) = (start, first);
            self.fill_exact(end);
        }
    }

    fn fill_both<B: Beside>(a: &mut Self, b: &mut Self, count: usize, beside: &mut B) {
        let (ia, ib) = (a.next, b.next);
        let (fa, fb) = (a.syy, b.syy);
        a.increments(ia + count);
        b.increments(ib + count);

        let ta = &mut a.table[ia..ia + count];

        let tb = &mut b.table[ib..ib + count];
        let (mut sa, mut sb) = (fa, fb);
        for (pa, pb) in ta.chunks_mut(B::EVERY).zip(tb.chunks_mut(B::EVERY)) {
            for (ta, tb) in pa.iter_mut().zip(pb) {
                let (da, db) = (*ta, *tb);
                *ta = sa;
                *tb = sb;
                sa += da;
                sb += db;
            }
            beside.fill(1);
        }
        (a.syy, b.syy) = (sa, sb);
        a.next += count;
        b.next += count;
        let (redo_a, redo_b) = (below_one(ta) || sa < 1.0, below_one(tb) || sb < 1.0);
        if redo_a {
            (a.next, a.syy) = (ia, fa);
            a.fill_exact(ia + count);
        }
        if redo_b {
            (b.next, b.syy) = (ib, fb);
            b.fill_exact(ib + count);
        }
    }
}

#[inline(always)]
fn below_one(v: &[f32]) -> bool {
    #[allow(unused_mut)]
    let mut done = 0;

    v[done..].iter().any(|&x| x < 1.0)
}

fn fine_xcorr<B: Beside>(
    x_lp: &[f32],
    y: &[f32],
    len: usize,
    best_pitch: &[usize; 2],
    max_pitch: usize,
    beside: &mut B,
) -> FineLags {
    let near = |i: usize, coarse: usize| (i as i32 - 2 * coarse as i32).abs() <= 2;
    let mut lags = [0usize; 10];
    let mut count = 0;
    for (c, &coarse) in best_pitch.iter().enumerate() {
        let first = (2 * coarse).saturating_sub(2);
        let end = (2 * coarse + 3).min(max_pitch);
        for i in first..end {
            // The windows of the two candidates can overlap.
            if c == 1 && near(i, best_pitch[0]) {
                continue;
            }
            lags[count] = i;
            count += 1;
        }
    }

    let mut sums = [0.0f32; 10];
    if B::ACTIVE {
        inner_prod_many_side(
            x_lp,
            y,
            &lags[..count],
            len,
            &mut sums[..count],
            &mut || beside.fill(1),
        );
    } else {
        inner_prod_many(x_lp, y, &lags[..count], len, &mut sums[..count]);
    }
    let mut fine = FineLags {
        lags,
        xcorr: [0.0; 10],
        count,
        end: 0,
    };
    for (k, (&i, &sum)) in lags[..count].iter().zip(&sums).enumerate() {
        // C `MAX32(-1, sum)`, which keeps a not-a-number sum.
        fine.xcorr[k] = if -1.0 > sum { -1.0 } else { sum };
        if sum > 0.0 {
            fine.end = fine.end.max(i + 1);
        }
    }
    // Each candidate's lags are in rising order; the second candidate can be
    // the lower one. An insertion sort of at most ten values.
    for i in 1..count {
        let mut j = i;
        while j > 0 && fine.lags[j - 1] > fine.lags[j] {
            fine.lags.swap(j - 1, j);
            fine.xcorr.swap(j - 1, j);
            j -= 1;
        }
    }
    fine
}

struct FineLags {
    lags: [usize; 10],
    xcorr: [f32; 10],
    count: usize,
    end: usize,
}

impl FineLags {
    fn at(&self, i: usize) -> f32 {
        self.lags[..self.count]
            .iter()
            .position(|&lag| lag == i)
            .map_or(0.0, |k| self.xcorr[k])
    }
}

fn coarse_xcorr<B: Beside>(
    x4: &[f32],
    y4: &[f32],
    y: &[f32],
    xcorr: &mut [f32],
    beside: &mut B,
) -> (f32, f32) {
    let len4 = x4.len();

    #[allow(unused_mut)]
    let (mut coarse, mut fine) = (Energy::new(&y4[..len4]), Energy::new(y));

    let _ = beside;

    pitch_xcorr(x4, y4, xcorr, len4, xcorr.len());
    (coarse.finish(), fine.finish())
}

struct Energy<'a> {
    y: &'a [f32],
    pos: usize,
    sum: f32,
}

impl<'a> Energy<'a> {
    fn new(y: &'a [f32]) -> Self {
        Self {
            y,
            pos: 0,
            sum: 1.0,
        }
    }

    #[inline(always)]
    fn step(&mut self, count: usize) {
        let end = (self.pos + count).min(self.y.len());
        for &v in &self.y[self.pos..end] {
            self.sum = mac(self.sum, v, v);
        }
        self.pos = end;
    }

    fn finish(mut self) -> f32 {
        self.step(self.y.len());
        self.sum
    }
}

#[inline(always)]
fn take_even<'b>(src: &[f32], dst: &'b mut [f32]) -> &'b [f32] {
    let n = dst.len();
    if n == 0 {
        return &[];
    }
    for (v, &x) in dst.iter_mut().zip(src[..2 * n - 1].iter().step_by(2)) {
        *v = x;
    }

    dst
}

pub fn pitch_search(x_lp: &[f32], y: &[f32], len: usize, max_pitch: usize) -> usize {
    pitch_search_beside(x_lp, y, len, max_pitch, &mut ())
}

trait Beside {
    const ACTIVE: bool;

    const EVERY: usize;

    fn fill(&mut self, count: usize);

    fn coarse_found(&mut self, best_pitch: &[usize; 2]);
}

impl Beside for () {
    const ACTIVE: bool = false;
    const EVERY: usize = usize::MAX;

    #[inline(always)]
    fn fill(&mut self, _count: usize) {}

    #[inline(always)]
    fn coarse_found(&mut self, _best_pitch: &[usize; 2]) {}
}

fn pitch_search_beside<B: Beside>(
    x_lp: &[f32],
    y: &[f32],
    len: usize,
    max_pitch: usize,
    beside: &mut B,
) -> usize {
    let mut best_pitch = [0, 0];

    let max_pitch = max_pitch >> 1;
    let len = len >> 1;
    let lag = len + max_pitch;
    let coarse_lags = max_pitch >> 1;

    // The buffers hold up to 1024 values each. Longer inputs panic. Only the
    // correlations are cleared: every other value is written before it is
    // read.
    let mut x4_buf = [0.; PITCH_BUF_MAX];
    let mut y4_buf = [0.; PITCH_BUF_MAX];
    let x_lp4 = take_even(x_lp, &mut x4_buf[..len >> 1]);
    let y_lp4 = take_even(y, &mut y4_buf[..lag >> 1]);
    let mut xcorr: FixedVec<f32, PITCH_BUF_MAX> = FixedVec::new();
    xcorr.resize(coarse_lags, 0.0);

    let (syy_coarse, syy_fine) = coarse_xcorr(x_lp4, y_lp4, &y[..len], &mut xcorr, beside);

    // The window energies of the two calls of `find_best_pitch`. Both tables
    // are chains of additions that wait for each other, so they are filled
    // side by side, up to the last coarse lag.
    let mut tables = [0.; PITCH_BUF_MAX + PITCH_BUF_MAX / 2];
    let (coarse_table, fine_table) = tables[..coarse_lags + max_pitch].split_at_mut(coarse_lags);
    let mut coarse = WindowEnergies::new(y_lp4, len >> 1, syy_coarse, coarse_table);
    let mut fine = WindowEnergies::new(y, len, syy_fine, fine_table);
    WindowEnergies::fill_both(&mut coarse, &mut fine, coarse_lags.min(max_pitch), beside);
    coarse.fill_to(coarse_lags, beside);
    best_pitch_from(&xcorr, coarse.filled(), &mut best_pitch);
    beside.coarse_found(&best_pitch);

    let found = fine_xcorr(x_lp, y, len, &best_pitch, max_pitch, beside);
    // libopus compares every lag up to `max_pitch`. Only the lags of the
    // fine correlation have a correlation above 0, and only they can win;
    // the window energy at each of them is the same as in libopus's loop.
    fine.fill_to(found.end, beside);
    let syy = fine.filled();
    let mut best = BestPitch::new();
    for (&i, &xc) in found.lags[..found.count].iter().zip(&found.xcorr) {
        if i < found.end {
            best.consider(i, xc, syy[i]);
        }
    }
    best_pitch = best.pitch;

    let mut offset = 0;
    if best_pitch[0] > 0 && best_pitch[0] < max_pitch - 1 {
        let a = found.at(best_pitch[0] - 1);
        let b = found.at(best_pitch[0]);
        let c = found.at(best_pitch[0] + 1);
        if (c - a) > 0.7 * (b - a) {
            offset = 1;
        } else if (a - c) > 0.7 * (b - c) {
            offset = -1;
        }
    }

    ((2 * best_pitch[0]) as isize).wrapping_sub(offset as isize) as usize
}

fn compute_pitch_gain(xy: f32, xx: f32, yy: f32) -> f32 {
    xy / mac(1.0, xx, yy).sqrt()
}

static SECOND_CHECK: [usize; 16] = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2];

const MAX_DOUBLING_CANDS: usize = 14;

const MAX_YY_SIZE: usize = 1024;

#[allow(clippy::too_many_arguments)]
fn doubling_products<'a>(
    x: &'a [f32],
    max_period: usize,
    n: usize,
    t0: usize,
    cands: &[(usize, usize)],
    pair_xy: &mut [(f32, f32); MAX_DOUBLING_CANDS],
    end: usize,
    started: Option<Energies<'a>>,
    own_table: &'a mut [f32; MAX_YY_SIZE],
    around_t0: &mut Option<[f32; 3]>,
) -> (f32, f32, Energies<'a>) {
    let x_target = &x[max_period..];

    {
        let _ = (around_t0, started);
        let (xx, xy) = dual_inner_prod(x_target, x_target, &x[max_period - t0..], n);
        for (p, &(t1, t1b)) in pair_xy.iter_mut().zip(cands) {
            *p = dual_inner_prod(x_target, &x[max_period - t1..], &x[max_period - t1b..], n);
        }
        let mut energies = Energies::new(x, max_period, n, xx, &mut own_table[..end]);
        energies.finish();
        (xx, xy, energies)
    }
}

struct Energies<'a> {
    x: &'a [f32],
    max_period: usize,
    n: usize,
    yy: f32,
    next: usize,
    end: usize,
    table: &'a mut [f32],
}

impl<'a> Energies<'a> {
    fn new(x: &'a [f32], max_period: usize, n: usize, xx: f32, table: &'a mut [f32]) -> Self {
        // Entry `i` reads x[max_period - i] and x[max_period + n - i].
        assert!(table.len() <= max_period + 1 && max_period + n <= x.len());
        table[0] = xx;
        Self {
            x,
            max_period,
            n,
            yy: xx,
            next: 1,
            end: table.len(),
            table,
        }
    }

    #[inline(always)]
    fn step(&mut self, count: usize) {
        let end = (self.next + count).min(self.end);
        for i in self.next..end {
            let new = self.x[self.max_period - i];
            let old = self.x[self.max_period + self.n - i];
            self.yy = mac(mac(self.yy, new, new), -old, old);
            // C `MAX32(0, yy)`.
            self.table[i] = if 0.0 > self.yy { 0.0 } else { self.yy };
        }
        self.next = self.next.max(end);
    }

    fn filled(&self) -> &[f32] {
        &self.table[..self.next]
    }

    fn finish(&mut self) {
        self.step(self.left());
    }

    fn left(&self) -> usize {
        self.end.saturating_sub(self.next)
    }
}

fn doubling_candidates(
    t0: usize,
    min_period: usize,
    max_period: usize,
) -> ([(usize, usize); MAX_DOUBLING_CANDS], usize) {
    let mut cands = [(0usize, 0usize); MAX_DOUBLING_CANDS];
    let mut n_cands = 0;
    for (k, &second) in SECOND_CHECK.iter().enumerate().take(16).skip(2) {
        let t1 = (2 * t0 + k) / (2 * k);
        if t1 < min_period {
            break;
        }
        let t1b = if k == 2 {
            if t1 + t0 > max_period { t0 } else { t0 + t1 }
        } else {
            (2 * second * t0 + k) / (2 * k)
        };
        cands[n_cands] = (t1, t1b);
        n_cands += 1;
    }
    (cands, n_cands)
}

pub fn remove_doubling(
    x: &[f32],
    max_period: usize,
    min_period: usize,
    n: usize,
    t0_ptr: &mut usize,
    prev_period: usize,
    prev_gain: f32,
) -> f32 {
    remove_doubling_from(
        x,
        max_period,
        min_period,
        n,
        t0_ptr,
        prev_period,
        prev_gain,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn remove_doubling_from<'a>(
    x: &'a [f32],
    mut max_period: usize,
    mut min_period: usize,
    mut n: usize,
    t0_ptr: &mut usize,
    mut prev_period: usize,
    prev_gain: f32,
    started: Option<Energies<'a>>,
) -> f32 {
    let min_period0 = min_period;
    max_period /= 2;
    min_period /= 2;
    *t0_ptr /= 2;
    prev_period /= 2;
    n /= 2;

    let x_target = &x[max_period..];

    if *t0_ptr >= max_period {
        *t0_ptr = max_period - 1;
    }

    let mut t = *t0_ptr;
    let t0 = *t0_ptr;

    // All inner products of the loop below can be computed before its
    // decisions, several at a time.
    let (cands, n_cands) = doubling_candidates(t0, min_period, max_period);
    let cands = &cands[..n_cands];

    // libopus fills the table of window energies up to `max_period`. It is
    // only read at `t0` and at the periods of the candidates, so here it ends
    // at the largest of them.
    let last = cands.iter().fold(t0, |m, &(t1, t1b)| m.max(t1).max(t1b));
    // Not cleared: `Energies` writes each entry before it is read.
    let mut own_table = [0.; MAX_YY_SIZE];

    let mut pair_xy = [(0.0f32, 0.0f32); MAX_DOUBLING_CANDS];
    let mut around_t0 = None;
    let (xx, xy, energies) = doubling_products(
        x,
        max_period,
        n,
        t0,
        cands,
        &mut pair_xy,
        last + 1,
        started,
        &mut own_table,
        &mut around_t0,
    );
    let yy_lookup = &energies.filled()[..last + 1];

    let mut best_xy = xy;
    let mut best_yy = yy_lookup[t0];
    let mut g = compute_pitch_gain(best_xy, xx, best_yy);
    let g0 = g;

    for (i, (&(t1, t1b), &(xy_a, xy_b))) in cands.iter().zip(&pair_xy).enumerate() {
        let k = i + 2;
        let xy_new = 0.5 * (xy_a + xy_b);
        let yy_new = 0.5 * (yy_lookup[t1] + yy_lookup[t1b]);
        let g1 = compute_pitch_gain(xy_new, xx, yy_new);

        let mut cont = 0.0f32;
        if (t1 as i32 - prev_period as i32).abs() <= 1 {
            cont = prev_gain;
        } else if (t1 as i32 - prev_period as i32).abs() <= 2 && 5 * k * k < t0 {
            cont = 0.5 * prev_gain;
        }

        // C `MAX16(.3, .7*g0 - cont)`, and its bias against very short
        // periods. (libopus's third case, `T1<2*minperiod`, is never
        // reached, because it comes after `T1<3*minperiod`.)
        let thresh = if t1 < 3 * min_period {
            max_first(0.4, mac(-cont, 0.85, g0))
        } else {
            max_first(0.3, mac(-cont, 0.7, g0))
        };

        if g1 > thresh {
            best_xy = xy_new;
            best_yy = yy_new;
            t = t1;
            g = g1;
        }
    }

    best_xy = max_first(0.0, best_xy);
    let pg = if best_yy <= best_xy {
        1.0f32
    } else {
        best_xy / (best_yy + 1.0)
    };

    // The correlation at the periods t - 1, t and t + 1.
    let xcorr_res = match around_t0 {
        Some(products) if t == t0 => products,
        _ => {
            let offsets: [usize; 3] = core::array::from_fn(|k_idx| {
                let lag = (t as i32 + k_idx as i32 - 1) as usize;
                max_period - lag
            });
            let mut products = [0.0f32; 3];
            inner_prod_many(x_target, x, &offsets, n, &mut products);
            products
        }
    };

    let mut offset = 0;
    if (xcorr_res[2] - xcorr_res[0]) > 0.7 * (xcorr_res[1] - xcorr_res[0]) {
        offset = 1;
    } else if (xcorr_res[0] - xcorr_res[2]) > 0.7 * (xcorr_res[1] - xcorr_res[2]) {
        offset = -1;
    }

    let pg = if pg > g { g } else { pg };
    *t0_ptr = (2 * t as i32 + offset) as usize;
    if *t0_ptr < min_period0 {
        *t0_ptr = min_period0;
    }

    pg
}

pub(crate) fn prefilter_pitch(
    x: &[f32],
    max_period: usize,
    min_period: usize,
    n: usize,
    prev_period: usize,
    prev_gain: f32,
) -> (usize, f32) {
    let search_max = max_period - 3 * min_period;
    // C `pitch_index` from the lag of `pitch_search`.
    let period = |lag: usize| (max_period - lag).min(max_period - 2);
    let half = max_period >> 1;

    {
        let mut t0 = period(pitch_search(&x[half..], x, n, search_max));
        let gain = remove_doubling(
            x,
            max_period,
            min_period,
            n,
            &mut t0,
            prev_period,
            prev_gain,
        );
        (t0, gain)
    }
}

#[inline(always)]
fn max_first(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
