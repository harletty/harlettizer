/* Copyright (c) 2007-2008 CSIRO
Copyright (c) 2007-2009 Xiph.Org Foundation
Copyright (c) 2007-2016 Jean-Marc Valin */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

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
/* Copyright (c) 2014, Cisco Systems, INC
   Written by XiangMingZhu WeiZhou MinPeng YanWang

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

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
/* AVX2 correlation: Copyright (c) 2023 Amazon. Same BSD terms as above. */
//! Arithmetic of the x86-64 libopus build. Its SSE reciprocal estimates
//! and order of reductions affect which pulse wins, even on a scalar port.
use std::arch::x86_64::{_mm_cvtss_f32, _mm_rcp_ss, _mm_rsqrt_ss, _mm_set_ss};

#[allow(unsafe_code)]
fn reciprocal(x: f32) -> f32 {
    // SAFETY: SSE is mandatory on x86-64. No memory operands.
    unsafe { _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x))) }
}
#[allow(unsafe_code)]
fn inverse_sqrt(x: f32) -> f32 {
    // SAFETY: SSE is mandatory on x86-64. No memory operands.
    unsafe { _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x))) }
}
fn sum(v: [f32; 4]) -> f32 {
    (v[0] + v[2]) + (v[1] + v[3])
}
pub(super) fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut lanes = [0.; 4];
    let full = x.len() / 4 * 4;
    for i in 0..full {
        lanes[i % 4] += x[i] * y[i];
    }
    let mut out = sum(lanes);
    for i in full..x.len() {
        out += x[i] * y[i];
    }
    out
}
pub(super) fn comb(x: f32, g: [f32; 3], centre: f32, near: f32, far: f32) -> f32 {
    (x + g[0] * centre) + (g[1] * near + g[2] * far)
}
pub(super) fn search(x: &[f32], k: usize, y: &mut [i32]) -> Result<f32, crate::Error> {
    let mut mag = [0.; 176];
    let a = &mut mag[..x.len()];
    let mut sums = [0.; 4];
    for (i, &v) in x.iter().enumerate() {
        a[i] = v.abs();
        sums[i % 4] += a[i];
    }
    let mut left = k;
    let (mut xy, mut yy) = (0., 0.);
    y.fill(0);
    if k > x.len() / 2 {
        let mut total = sum(sums);
        if !(total > 1e-15 && total < 64.) {
            a.fill(0.);
            a[0] = 1.;
            total = 1.;
        }
        let scale = (k as f64 + 0.8) as f32 * reciprocal(total);
        let mut dots = [0.; 4];
        let mut energy = [0.; 4];
        for i in 0..x.len() {
            y[i] = (a[i] * scale) as i32;
            let v = y[i] as f32;
            left -= y[i] as usize;
            dots[i % 4] += a[i] * v;
            energy[i % 4] += v * v;
        }
        xy = sum(dots);
        yy = sum(energy);
    }
    for _ in 0..left {
        yy += 1.;
        let mut score = [0.; 4];
        let mut pos = [0; 4];
        for i in 0..x.len() {
            let candidate = (xy + a[i]) * inverse_sqrt(yy + 2. * y[i] as f32);
            if candidate > score[i % 4] {
                score[i % 4] = candidate;
                pos[i % 4] = i;
            }
        }
        // First maximum within each lane, largest index across tied lanes.
        let mut best = 0;
        for i in 1..4 {
            if score[i] > score[best] || (score[i] == score[best] && pos[i] > pos[best]) {
                best = i;
            }
        }
        let j = pos[best];
        xy += a[j];
        yy += 2. * y[j] as f32;
        y[j] += 1;
    }
    for (v, p) in x.iter().zip(y) {
        if *v < 0. {
            *p = -*p;
        }
    }
    Ok(yy)
}

// libopus uses a different accumulation order for the last, partial
// group of lags. This also applies to the LPC autocorrelation.
pub(super) fn xcorr(x: &[f32], y: &[f32], out: &mut [f32]) {
    let avx = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let group = if avx { 8 } else { 4 };
    let full = out.len() / group * group;
    for (lag, v) in out.iter_mut().enumerate() {
        let y = &y[lag..];
        *v = if lag >= full {
            dot(x, y)
        } else if avx {
            let mut s = [0.; 8];
            for (i, &a) in x.iter().enumerate() {
                s[i % 8] = a.mul_add(y[i], s[i % 8]);
            }
            ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]))
        } else {
            let mut s = [0.; 2];
            for (i, &a) in x.iter().enumerate() {
                s[i % 2] += a * y[i];
            }
            s[0] + s[1]
        };
    }
}
