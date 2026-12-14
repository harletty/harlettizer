/* Copyright (c) 2007-2008 CSIRO
Copyright (c) 2007-2009 Xiph.Org Foundation
Written by Jean-Marc Valin */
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

//! Scalar pulse search on a CELT band after spreading. The pulse vector
//! retains the sign of the original samples even in the degenerate case.
use crate::Error;

pub(crate) const MAX_N: usize = 176;
pub(crate) const MAX_K: usize = 128;

/// Put exactly k pulses in y and return the squared norm used for resynthesis.
pub fn search(x: &[f32], k: usize, y: &mut [i32]) -> Result<f32, Error> {
    if x.len() != y.len() || !(2..=MAX_N).contains(&x.len()) || !(1..=MAX_K).contains(&k) {
        return Err(Error::InvalidSymbol);
    }
    let mut magnitude = [0.; MAX_N];
    let a = &mut magnitude[..x.len()];
    for (dst, sample) in a.iter_mut().zip(x) {
        *dst = sample.abs();
    }
    y.fill(0);
    let mut xy = 0.;
    let mut yy = 0.;
    let mut left = k;
    if k > x.len() / 2 {
        let mut sum: f32 = a.iter().sum();
        if !(sum > 1e-15 && sum < 64.) {
            a.fill(0.);
            a[0] = 1.;
            sum = 1.;
        }
        let scale = (k as f32 + 0.8) * (1. / sum);
        for (&v, pulses) in a.iter().zip(y.iter_mut()) {
            let count = (v * scale).floor();
            *pulses = count as i32;
            left = left
                .checked_sub(*pulses as usize)
                .ok_or(Error::InvalidSymbol)?;
            yy += count * count;
            xy += v * count;
        }
    }
    for _ in 0..left {
        yy += 1.;
        let mut best = 0;
        let mut num = (xy + a[0]) * (xy + a[0]);
        let mut den = yy + 2. * y[0] as f32;
        for i in 1..x.len() {
            let score = (xy + a[i]) * (xy + a[i]);
            let power = yy + 2. * y[i] as f32;
            // Keep the first candidate in a tie.
            if den * score > power * num {
                best = i;
                num = score;
                den = power;
            }
        }
        xy += a[best];
        yy = den;
        y[best] += 1;
    }
    for (&sample, pulses) in x.iter().zip(y) {
        if sample < 0. {
            *pulses = -*pulses;
        }
    }
    Ok(yy)
}
