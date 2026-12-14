/* Adapted from opus1 0.3.0, src/pvq.rs.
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

use crate::celt::mathops::mac;
use crate::celt::range_coder::RangeCoder;
pub const MAX_PVQ_N: usize = 176;
fn rotate_pair(x1: f32, x2: f32, c: f32, s: f32) -> (f32, f32) {
    let ms = -s;
    (mac(ms * x2, c, x1), mac(s * x1, c, x2))
}
fn exp_rotation1(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    let x = &mut x[..len];
    if len <= stride {
        return;
    }
    for i in 0..(len - stride) {
        (x[i], x[i + stride]) = rotate_pair(x[i], x[i + stride], c, s);
    }
    if len >= 2 * stride {
        for i in (0..(len - 2 * stride)).rev() {
            (x[i], x[i + stride]) = rotate_pair(x[i], x[i + stride], c, s);
        }
    }
}
fn rotation_factor_k(length: usize, stride: usize, k: i32, spread: i32) -> Option<i32> {
    const SPREAD_FACTOR: [i32; 3] = [15, 10, 5];
    if stride == 0 || 2 * k >= length as i32 || spread <= 0 || spread > 3 {
        return None;
    }
    Some(SPREAD_FACTOR[spread as usize - 1] * k)
}
fn rotation_cos_sin(length: usize, factor_k: i32) -> (f32, f32) {
    // C: `gain = celt_div(MULT16_16(Q15_ONE, len), len + factor*K)` and
    // `theta = HALF16(MULT16_16_Q15(gain, gain))`: the sum in integers, the
    // rest in single precision.
    let gain = length as f32 / (length as i32 + factor_k) as f32;
    let theta = 0.5 * (gain * gain);
    // C: `c = celt_cos_norm(theta)` and `s = celt_cos_norm(1 - theta)`.
    // `1 - theta` is computed in single precision.
    let c = celt_cos_norm(theta);
    let s = celt_cos_norm(1.0 - theta);
    (c, s)
}
fn exp_rotation_with(x: &mut [f32], length: usize, dir: i32, stride: usize, c: f32, s: f32) {
    let mut stride2 = 0;
    if length >= 8 * stride {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < length {
            stride2 += 1;
        }
    }

    let block_len = length / stride;
    for i in 0..stride {
        let x_offset = i * block_len;
        let x_subset = &mut x[x_offset..x_offset + block_len];
        if dir < 0 {
            if stride2 != 0 {
                exp_rotation1(x_subset, block_len, stride2, s, c);
            }
            exp_rotation1(x_subset, block_len, 1, c, s);
        } else {
            exp_rotation1(x_subset, block_len, 1, c, -s);
            if stride2 != 0 {
                exp_rotation1(x_subset, block_len, stride2, s, -c);
            }
        }
    }
}
fn extract_collapse_mask_scalar(iy: &[i32], n: usize, b: usize) -> u32 {
    let n0 = n / b;
    let mut collapse_mask = 0u32;
    for i in 0..b {
        let mut tmp = 0i32;
        let base = i * n0;
        for j in 0..n0 {
            tmp |= iy[base + j];
        }
        if tmp != 0 {
            collapse_mask |= 1 << i;
        }
    }
    collapse_mask
}
fn celt_cos_norm(x: f32) -> f32 {
    (std::f64::consts::FRAC_PI_2 * x as f64).cos() as f32
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn alg_quant_with(
    x: &mut [f32],
    n: usize,
    k: i32,
    spread: i32,
    stride: usize,
    rc: &mut RangeCoder,
    gain: f32,
    resynth: bool,
) -> u32 {
    // A band never has more than MAX_PVQ_N values, the size of the buffer
    // below.
    assert!(n <= MAX_PVQ_N, "band of {n} values exceeds MAX_PVQ_N");
    // Memory for the pulse vector, which the search writes.
    let mut y = [0; MAX_PVQ_N];

    // The rotation before the search and the one after the resynthesis use
    // the same angle, so its cosine and sine are found once.
    let rotation = rotation_factor_k(n, stride, k, spread).map(|p| rotation_cos_sin(n, p));
    if let Some((c, s)) = rotation {
        exp_rotation_with(x, n, 1, stride, c, s);
    }
    let y = &mut y[..n];
    let energy = super::search(&x[..n], k as usize, y).expect("valid pulse budget");
    let mask = if stride <= 1 {
        1
    } else {
        extract_collapse_mask_scalar(y, n, stride)
    };
    let (rank, count) = super::rank(y).expect("unsplit pulse vector");
    rc.enc_uint(rank, count);
    if resynth {
        let scale = (1. / energy.sqrt()) * gain;
        for i in 0..n {
            x[i] = y[i] as f32 * scale;
        }
        if let Some((c, s)) = rotation {
            exp_rotation_with(x, n, -1, stride, c, s);
        }
    }
    mask
}
