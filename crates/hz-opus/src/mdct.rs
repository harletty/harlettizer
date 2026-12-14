/* Copyright (c) 2007-2008 CSIRO
Copyright (c) 2007-2008 Xiph.Org Foundation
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

//! Forward CELT transform at 48 kHz. Input is a single channel after
//! pre-emphasis and prefiltering, including 120 samples of prior overlap.

use crate::{
    Error,
    fft::{self, Complex},
    tables::{ROTATION, WINDOW},
};

/// Transform a long block or interleave successive 2.5 ms short blocks
/// in frequency-major order for a transient. No state or heap allocation.
pub fn forward(input: &[f32], output: &mut [f32], short: bool) -> Result<(), Error> {
    let n = output.len();
    if !matches!(n, 120 | 240 | 480 | 960) || input.len() != n + 120 {
        return Err(Error::InvalidFrame);
    }
    let size = if short { 120 } else { n };
    let stride = n / size;
    for k in 0..stride {
        let start = k * size;
        block(&input[start..start + size + 120], &mut output[k..], stride);
    }
    Ok(())
}

fn block(x: &[f32], out: &mut [f32], stride: usize) {
    let n = x.len() - 120;
    let half = n / 2;
    let mut scratch = [Complex::default(); 480];
    let work = &mut scratch[..half];
    let factors = fft::factors(half);
    let offset = 1920 - 2 * n;
    let rot = &ROTATION[offset..offset + n];
    let scale = 1.0 / half as f32;
    for i in 0..half {
        let l = 60 + 2 * i;
        let r = n + 59 - 2 * i;
        let folded = if i < 30 {
            let a = WINDOW[59 - 2 * i];
            let b = WINDOW[60 + 2 * i];
            Complex(x[l + n] * a + x[r] * b, x[l] * b - x[r - n] * a)
        } else if i >= half - 30 {
            let j = 2 * (i - (half - 30));
            let a = WINDOW[j];
            let b = WINDOW[119 - j];
            Complex(-x[l - n] * a + x[r] * b, x[l] * b + x[r + n] * a)
        } else {
            Complex(x[r], x[l])
        };
        let phase = Complex(rot[i], rot[half + i]);
        work[fft::reverse(i, factors)] = (folded * phase) * scale;
    }
    fft::forward(work, factors);
    for (i, &Complex(re, im)) in work.iter().enumerate() {
        out[2 * i * stride] = im * rot[half + i] - re * rot[i];
        out[(n - 1 - 2 * i) * stride] = re * rot[half + i] + im * rot[i];
    }
}
