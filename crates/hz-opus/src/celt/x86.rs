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
use std::arch::x86_64::{_mm_cvtss_f32, _mm_rcp_ss, _mm_set_ss};

#[allow(unsafe_code)]
fn reciprocal(x: f32) -> f32 {
    // SAFETY: SSE is mandatory on x86-64. No memory operands.
    unsafe { _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x))) }
}
fn sum(v: [f32; 4]) -> f32 {
    (v[0] + v[2]) + (v[1] + v[3])
}
pub(super) fn dot(x: &[f32], y: &[f32]) -> f32 {
    let y = &y[..x.len()];
    let mut lanes = [0.; 4];
    // Match SSE's four independent accumulation chains, then add the
    // leftover samples to the horizontal sum, never to the lanes.
    let mut xs = x.chunks_exact(4);
    let mut ys = y.chunks_exact(4);
    for (a, b) in xs.by_ref().zip(ys.by_ref()) {
        for j in 0..4 {
            lanes[j] += a[j] * b[j];
        }
    }
    let mut out = sum(lanes);
    for (&a, &b) in xs.remainder().iter().zip(ys.remainder()) {
        out += a * b;
    }
    out
}

pub(super) fn comb(x: f32, g: [f32; 3], centre: f32, near: f32, far: f32) -> f32 {
    (x + g[0] * centre) + (g[1] * near + g[2] * far)
}
/// Score four pulse positions together. SSE2 is part of x86-64.
/// The first maximum in each lane wins, then the largest index across ties.
#[inline]
#[allow(unsafe_code)]
fn best_pulse(a: &[f32], twice: &[f32], xy: f32, yy: f32) -> usize {
    use std::arch::x86_64::*;
    let twice = &twice[..a.len()];
    // SAFETY: SSE2 is always present on x86-64. Each load accesses one
    // complete four-element chunk and requires no alignment.
    unsafe {
        let mut best = _mm_setzero_ps();
        let mut index = _mm_setzero_si128();
        let mut count = _mm_setr_epi32(0, 1, 2, 3);
        for (x, y) in a.chunks_exact(4).zip(twice.chunks_exact(4)) {
            let num = _mm_add_ps(_mm_set1_ps(xy), _mm_loadu_ps(x.as_ptr()));
            let energy = _mm_add_ps(_mm_set1_ps(yy), _mm_loadu_ps(y.as_ptr()));
            let value = _mm_mul_ps(num, _mm_rsqrt_ps(energy));
            let wins = _mm_castps_si128(_mm_cmpgt_ps(value, best));
            // Indices increase and fit in the low 16 bits (N <= 176).
            index = _mm_max_epi16(index, _mm_and_si128(wins, count));
            best = _mm_max_ps(best, value);
            count = _mm_add_epi32(count, _mm_set1_epi32(4));
        }
        // Broadcast the maximum, discard losing indices, then reduce
        // the surviving indices in the same order as libopus.
        let m = _mm_max_ps(best, _mm_shuffle_ps::<0x4e>(best, best));
        let m = _mm_max_ps(m, _mm_shuffle_ps::<0xb1>(m, m));
        let winners = _mm_and_si128(index, _mm_castps_si128(_mm_cmpeq_ps(best, m)));
        let pair = _mm_max_epi16(winners, _mm_shuffle_epi32::<0x4e>(winners));
        _mm_cvtsi128_si32(_mm_max_epi16(pair, _mm_shuffle_epi32::<0xb1>(pair))) as usize
    }
}

pub(super) fn search(x: &[f32], k: usize, y: &mut [i32]) -> Result<f32, crate::Error> {
    use crate::pvq::MAX_N;
    if x.len() <= 32 {
        search_band::<32>(x, k, y)
    } else {
        search_band::<MAX_N>(x, k, y)
    }
}

// Most bands are short. Limit scratch initialisation to 32 entries for them.
fn search_band<const CAP: usize>(x: &[f32], k: usize, y: &mut [i32]) -> Result<f32, crate::Error> {
    let n = x.len();
    let padded = n.next_multiple_of(4);
    // Keep 2*y as floats throughout the greedy loop. A negative sentinel
    // prevents the final partial group from winning a pulse.
    let mut mag = [f32::NEG_INFINITY; CAP];
    let mut twice = [0.; CAP];
    let a = &mut mag[..n];
    for (m, &v) in a.iter_mut().zip(x) {
        *m = v.abs();
    }
    let mut left = k;
    let (mut xy, mut yy) = (0., 0.);
    if k > n / 2 {
        let mut sums = [0.; 4];
        for chunk in a.chunks(4) {
            for (lane, &v) in sums.iter_mut().zip(chunk) {
                *lane += v;
            }
        }
        let mut total = sum(sums);
        if !(total > 1e-15 && total < 64.) {
            a.fill(0.);
            a[0] = 1.;
            total = 1.;
        }
        let scale = (k as f64 + 0.8) as f32 * reciprocal(total);
        let mut dots = [0.; 4];
        let mut energy = [0.; 4];
        // Match the four accumulation chains, even for the final partial group.
        for (x, y) in a.chunks(4).zip(twice.chunks_mut(4)) {
            for (i, (&value, dst)) in x.iter().zip(y).enumerate() {
                let count = (value * scale) as i32;
                let v = count as f32;
                left -= count as usize;
                *dst = v + v;
                dots[i] += value * v;
                energy[i] += v * v;
            }
        }
        xy = sum(dots);
        yy = sum(energy);
    }
    let mag = &mag[..padded];
    let twice = &mut twice[..padded];
    for _ in 0..left {
        yy += 1.;
        let j = best_pulse(mag, twice, xy, yy);
        xy += mag[j];
        yy += twice[j];
        twice[j] += 2.;
    }
    for ((&v, p), &d) in x.iter().zip(y).zip(twice.iter()) {
        let count = (d * 0.5) as i32;
        *p = if v < 0. { -count } else { count };
    }
    Ok(yy)
}

// libopus uses a different accumulation order for the last, partial
// group of lags. This also applies to the LPC autocorrelation.
pub(super) fn xcorr(x: &[f32], y: &[f32], out: &mut [f32]) {
    let avx = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    if avx {
        // SAFETY: both target features were checked above.
        #[allow(unsafe_code)]
        unsafe {
            xcorr_avx2(x, y, out)
        };
    } else {
        let full = out.len() / 4 * 4;
        for (lag, v) in out.iter_mut().enumerate() {
            let y = &y[lag..];
            *v = if lag >= full {
                dot(x, y)
            } else {
                let mut s = [0.; 2];
                for (i, &a) in x.iter().enumerate() {
                    s[i % 2] += a * y[i];
                }
                s[0] + s[1]
            };
        }
    }
}

#[allow(unsafe_code)]
#[target_feature(enable = "avx2,fma")]
fn xcorr_avx2(x: &[f32], y: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let full = out.len() / 8 * 8;
    let stop = x.len() / 8 * 8;
    for (group, lags) in out[..full].chunks_exact_mut(8).enumerate() {
        let y = &y[group * 8..][..x.len() + 7];
        let mut acc = [_mm256_setzero_ps(); 8];
        // One independent accumulator per lag, lane i for samples 8*j+i.
        // SAFETY: i+8 <= x.len(), and y contains seven extra samples
        // for the last lag. Neither load needs alignment.
        for i in (0..stop).step_by(8) {
            unsafe {
                let a = _mm256_loadu_ps(x.as_ptr().add(i));
                for (lag, s) in acc.iter_mut().enumerate() {
                    *s = _mm256_fmadd_ps(a, _mm256_loadu_ps(y.as_ptr().add(i + lag)), *s);
                }
            }
        }
        for (lag, v) in lags.iter_mut().enumerate() {
            let mut s = [0.; 8];
            // SAFETY: the destination holds exactly eight floats.
            unsafe { _mm256_storeu_ps(s.as_mut_ptr(), acc[lag]) };
            for i in stop..x.len() {
                s[i - stop] = x[i].mul_add(y[i + lag], s[i - stop]);
            }
            *v = ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
        }
    }
    for (i, v) in out[full..].iter_mut().enumerate() {
        *v = dot(x, &y[full + i..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pulse_ties_and_partial_vectors() {
        // Equal magnitudes: earliest in each lane, largest surviving index.
        for n in 2..=crate::pvq::MAX_N {
            let mut y = vec![99; n];
            assert_eq!(search(&vec![-0.25; n], 1, &mut y), Ok(1.));
            assert_eq!(y[n.min(4) - 1], -1);
            assert_eq!(y.iter().map(|p| p.abs()).sum::<i32>(), 1);
        }
        let mut y = [0; 6];
        search(&[0., 1., 0., 0., -1., 1.], 1, &mut y).unwrap();
        assert_eq!(y, [0, 0, 0, 0, -1, 0]);
    }

    #[test]
    fn short_scratch_matches_full_capacity_for_dense_and_sparse_bands() {
        use crate::pvq::{MAX_K, MAX_N};
        for n in 2..=32 {
            let band: Vec<_> = (0..n).map(|i| ((i * 13 % 19) as f32 - 9.) / 16.).collect();
            for k in [1, n / 2, n / 2 + 1, MAX_K] {
                let mut expected = vec![0; n];
                let mut actual = vec![0; n];
                let norm = search_band::<MAX_N>(&band, k, &mut expected).unwrap();
                assert_eq!(search(&band, k, &mut actual).unwrap(), norm);
                assert_eq!(actual, expected);
                assert_eq!(
                    actual
                        .iter()
                        .map(|x| x.unsigned_abs() as usize)
                        .sum::<usize>(),
                    k
                );
            }
        }
    }

    #[test]
    fn correlation_matches_lane_order_including_both_tails() {
        let mut seed = 7u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) * 2.3283064e-10
        };
        let xs: [f32; 241] = std::array::from_fn(|_| sample());
        let ys: [f32; 264] = std::array::from_fn(|_| sample());
        let avx = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let group = if avx { 8 } else { 4 };
        for n in [1, 2, 3, 4, 5, 6, 7, 8, 15, 30, 60, 120, 240, 241] {
            for count in [1, 5, 8, 15, 16, 23] {
                let x = &xs[..n];
                let y = &ys[..n + count - 1];
                let mut out = [0.; 23];
                xcorr(x, y, &mut out[..count]);
                for (lag, &v) in out[..count].iter().enumerate() {
                    let window = &y[lag..];
                    let mut s = [0f32; 8];
                    let expected = if lag >= count / group * group {
                        let stop = n / 4 * 4;
                        for i in 0..stop {
                            s[i % 4] += x[i] * window[i];
                        }
                        let mut result = (s[0] + s[2]) + (s[1] + s[3]);
                        for i in stop..n {
                            result += x[i] * window[i];
                        }
                        result
                    } else if avx {
                        for i in 0..n {
                            s[i % 8] = x[i].mul_add(window[i], s[i % 8]);
                        }
                        ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]))
                    } else {
                        for i in 0..n {
                            s[i % 2] += x[i] * window[i];
                        }
                        s[0] + s[1]
                    };
                    assert_eq!(
                        v.to_bits(),
                        expected.to_bits(),
                        "n={n} lags={count} lag={lag}"
                    );
                }
            }
        }
    }
}
