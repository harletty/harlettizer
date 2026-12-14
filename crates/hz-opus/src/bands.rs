/* Copyright (c) 2007-2008 CSIRO
Copyright (c) 2007-2009 Xiph.Org Foundation
Copyright (c) 2008-2009 Gregory Maxwell
Written by Jean-Marc Valin and Gregory Maxwell */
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

//! Scalar CELT energy analysis for the standard 48 kHz mode.

use crate::Error;
const EDGES: [usize; 22] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];

/// Return each band's amplitude and write its unit vector. The unused
/// spectrum above 20 kHz is cleared. Short blocks are already interleaved.
pub fn normalise(freq: &[f32], unit: &mut [f32]) -> Result<[f32; 21], Error> {
    if !matches!(freq.len(), 120 | 240 | 480 | 960) || freq.len() != unit.len() {
        return Err(Error::InvalidFrame);
    }
    let stride = freq.len() / 120;
    let mut amplitudes = [0.; 21];
    for (i, pair) in EDGES.windows(2).enumerate() {
        let band = pair[0] * stride..pair[1] * stride;
        let mut sum = 0_f32;
        for &x in &freq[band.clone()] {
            sum += x * x;
        }
        amplitudes[i] = (1e-27 + sum).sqrt();
        let gain = 1.0 / (1e-27 + amplitudes[i]);
        for j in band {
            unit[j] = freq[j] * gain;
        }
    }
    unit[100 * stride..].fill(0.);
    Ok(amplitudes)
}
