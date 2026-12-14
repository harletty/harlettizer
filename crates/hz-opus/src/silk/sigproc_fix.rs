/* Adapted from opus1 0.3.0, src/silk/sigproc_fix.rs.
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

use crate::silk::macros::*;
#[inline]
pub fn silk_lpc_analysis_filter(
    out: &mut [i16],
    input: &[i16],
    b: &[i16],
    len: usize,
    d: usize,
    _arch: i32,
) {
    assert!(d >= 6);
    assert!((d & 1) == 0);
    assert!(d <= len);

    // Every implementation below reads and writes exactly `len` samples.
    let out = &mut out[..len];
    let input = &input[..len];

    // One copy of the loop per order the codec uses. With the number of
    // taps known, the compiler unrolls the sum and vectorizes over the
    // outputs.
    match d {
        6 => lpc_analysis_filter_taps(out, input, &b[..6]),
        8 => lpc_analysis_filter_taps(out, input, &b[..8]),
        10 => lpc_analysis_filter_taps(out, input, &b[..10]),
        12 => lpc_analysis_filter_taps(out, input, &b[..12]),
        14 => lpc_analysis_filter_taps(out, input, &b[..14]),
        16 => lpc_analysis_filter_taps(out, input, &b[..16]),
        _ => lpc_analysis_filter_taps(out, input, &b[..d]),
    }
}

/// [`silk_lpc_analysis_filter`] for `b.len()` taps. `out` and `input` have
/// the same length, at least `b.len()`.
#[inline(always)]
fn lpc_analysis_filter_taps(out: &mut [i16], input: &[i16], b: &[i16]) {
    let d = b.len();
    debug_assert_eq!(out.len(), input.len());
    let (zeros, out) = out.split_at_mut(d);
    zeros.fill(0);
    // Each window is the `d` samples before an output sample, then the
    // sample itself.
    for (o, window) in out.iter_mut().zip(input.windows(d + 1)) {
        let (history, x) = window.split_at(d);
        let mut sum = 0i32;
        for (&sample, &coef) in history.iter().rev().zip(b) {
            sum = sum.wrapping_add(silk_smulbb(sample as i32, coef as i32));
        }
        let out32_q12 = ((x[0] as i32) << 12).wrapping_sub(sum);
        *o = silk_sat16(silk_rshift_round(out32_q12, 12)) as i16;
    }
}
