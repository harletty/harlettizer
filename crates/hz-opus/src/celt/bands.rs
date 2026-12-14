/* Adapted from opus1 0.3.0, src/bands.rs.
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
use crate::celt::modes::CeltMode;
use crate::celt::pitch::celt_inner_prod;
use crate::celt::pvq::*;
use crate::celt::range_coder::RangeCoder;
use crate::celt::range_coder::tell_frac_inline;
use crate::celt::rate::{BITRES, bits2pulses, get_pulses, pulses2bits};
fn copied<'a, T: Copy>(dst: &'a mut [T], src: &[T]) -> &'a mut [T] {
    dst.copy_from_slice(src);
    dst
}

const MIN_STEREO_ENERGY: f32 = 1e-10;

pub struct BandCtx<'a> {
    pub m: &'a CeltMode,
    pub i: usize,
    pub band_e: &'a [f32],
    pub rc: &'a mut RangeCoder,
    pub spread: i32,
    pub remaining_bits: i32,
    pub resynth: bool,
    pub tf_change: i32,
    pub intensity: usize,
    pub theta_round: i32,
    pub avoid_split_noise: bool,
    pub disable_inv: bool,
    pub seed: u32,
    pub stereo_angle: Option<i32>,
}

#[inline]
fn bitexact_cos(x: i16) -> i16 {
    #[inline(always)]
    fn frac_mul16(a: i16, b: i16) -> i16 {
        ((16384i32 + (a as i32) * (b as i32)) >> 15) as i16
    }

    let tmp = (4096i32 + (x as i32) * (x as i32)) >> 13;
    let x2 = tmp as i16;
    let x2 = (32767 - x2 as i32
        + frac_mul16(x2, -7651 + frac_mul16(x2, 8277 + frac_mul16(-626, x2))) as i32)
        as i16;
    1 + x2
}

#[inline]
pub fn bitexact_log2tan(isin: i32, icos: i32) -> i32 {
    let ec_ilog = |x: u32| -> i32 {
        if x == 0 {
            0
        } else {
            32 - x.leading_zeros() as i32
        }
    };
    let lc = ec_ilog(icos.max(0) as u32);
    let ls = ec_ilog(isin.max(0) as u32);
    let icos_shifted = if lc > 0 {
        icos.max(0) << (15 - lc).max(0)
    } else {
        0
    };
    let isin_shifted = if ls > 0 {
        isin.max(0) << (15 - ls).max(0)
    } else {
        0
    };
    let fract_mul = |a: i32, b: i32| -> i32 { (a * b + 16384) >> 15 };
    (ls - lc) * (1 << 11) + fract_mul(isin_shifted, fract_mul(isin_shifted, -2597) + 7932)
        - fract_mul(icos_shifted, fract_mul(icos_shifted, -2597) + 7932)
}

#[inline(always)]
fn celt_sudiv(n: i32, d: i32) -> i32 {
    n / d
}

pub const SPREAD_NONE: i32 = 0;
pub const SPREAD_LIGHT: i32 = 1;
pub const SPREAD_NORMAL: i32 = 2;
pub const SPREAD_AGGRESSIVE: i32 = 3;

#[allow(clippy::too_many_arguments)]
pub fn spreading_decision(
    m: &CeltMode,
    x_buf: &[f32],
    average: &mut i32,
    last_decision: i32,
    hf_average: &mut i32,
    tapset_decision: &mut i32,
    update_hf: bool,
    end: usize,
    channels: usize,
    m_val: usize,
    spread_weight: &[i32],
) -> i32 {
    let mut sum = 0;
    let mut nb_bands = 0;
    let n0 = m_val * m.short_mdct_size;
    let mut hf_sum = 0;

    if m_val * (m.e_bands[end] as usize - m.e_bands[end - 1] as usize) <= 8 {
        return SPREAD_NONE;
    }

    for c in 0..channels {
        for (i, &sw) in spread_weight[..end].iter().enumerate() {
            let n = m_val * (m.e_bands[i + 1] as usize - m.e_bands[i] as usize);
            if n <= 8 {
                continue;
            }

            let mut tcount = [0; 3];
            let offset = m_val * m.e_bands[i] as usize + c * n0;
            let x = &x_buf[offset..offset + n];

            for xv in x.iter().copied() {
                let x2n = xv * xv * (n as f32);
                if x2n < 0.25 {
                    tcount[0] += 1;
                }
                if x2n < 0.0625 {
                    tcount[1] += 1;
                }
                if x2n < 0.015625 {
                    tcount[2] += 1;
                }
            }

            if i > m.nb_ebands - 4 {
                hf_sum += 32 * (tcount[1] + tcount[0]) / (n as i32);
            }

            let tmp = (if 2 * tcount[2] >= (n as i32) { 1 } else { 0 })
                + (if 2 * tcount[1] >= (n as i32) { 1 } else { 0 })
                + (if 2 * tcount[0] >= (n as i32) { 1 } else { 0 });
            sum += tmp * sw;
            nb_bands += sw;
        }
    }

    if update_hf {
        if hf_sum > 0 {
            hf_sum /= (channels as i32) * (4 - m.nb_ebands as i32 + end as i32);
        }
        *hf_average = (*hf_average + hf_sum) >> 1;
        hf_sum = *hf_average;

        if *tapset_decision == 2 {
            hf_sum += 4;
        } else if *tapset_decision == 0 {
            hf_sum -= 4;
        }

        if hf_sum > 22 {
            *tapset_decision = 2;
        } else if hf_sum > 18 {
            *tapset_decision = 1;
        } else {
            *tapset_decision = 0;
        }
    }

    if nb_bands == 0 {
        return SPREAD_NORMAL;
    }

    let mut sum_scaled = (sum << 8) / nb_bands;
    sum_scaled = (sum_scaled + *average) >> 1;
    *average = sum_scaled;

    let sum_final = (3 * sum_scaled + (((3 - last_decision) << 7) + 64) + 2) >> 2;

    if sum_final < 80 {
        SPREAD_AGGRESSIVE
    } else if sum_final < 256 {
        SPREAD_NORMAL
    } else if sum_final < 384 {
        SPREAD_LIGHT
    } else {
        SPREAD_NONE
    }
}

const HAAR_SCALE: f32 = core::f32::consts::FRAC_1_SQRT_2;

pub fn haar1(x: &mut [f32], n0: usize, stride: usize) {
    // The only bounds check. Every kernel below works on this slice, whose
    // length is a multiple of `2 * stride`.
    let x = &mut x[..2 * (n0 >> 1) * stride];

    haar1_scalar(x, stride);
}

#[inline(always)]
fn haar1_rows<const S: usize>(x: &mut [f32]) {
    for pair in x.chunks_exact_mut(2 * S) {
        let (a, b) = pair.split_at_mut(S);
        for k in 0..S {
            let tmp1 = HAAR_SCALE * a[k];
            let tmp2 = HAAR_SCALE * b[k];
            a[k] = tmp1 + tmp2;
            b[k] = tmp1 - tmp2;
        }
    }
}

#[inline]
fn haar1_scalar(x: &mut [f32], stride: usize) {
    debug_assert!(stride > 0 && x.len().is_multiple_of(2 * stride));
    match stride {
        // The codec uses the widths 1, 2, 4 and 8 (one row per short block).
        1 => haar1_rows::<1>(x),
        2 => haar1_rows::<2>(x),
        4 => haar1_rows::<4>(x),
        _ => haar1_wide(x, stride),
    }
}

#[inline]
fn haar1_wide(x: &mut [f32], stride: usize) {
    if stride == 8 {
        return haar1_rows::<8>(x);
    }
    for row_pair in x.chunks_exact_mut(2 * stride) {
        let (a, b) = row_pair.split_at_mut(stride);
        for (p, q) in a.iter_mut().zip(b.iter_mut()) {
            let tmp1 = HAAR_SCALE * *p;
            let tmp2 = HAAR_SCALE * *q;
            *p = tmp1 + tmp2;
            *q = tmp1 - tmp2;
        }
    }
}

#[inline(always)]
pub fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    static EXP2_TABLE8: [i16; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let mut n2 = (2 * n as i32) - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = celt_sudiv(b + n2 * offset, n2);
    qb = qb.min(b - pulse_cap - (4 << BITRES));
    qb = qb.min(8 << BITRES);
    if qb < (1i32 << BITRES >> 1) {
        1
    } else {
        let val = EXP2_TABLE8[(qb & 0x7) as usize] as i32;
        let shift = 14 - (qb >> BITRES);
        let raw = if (0..32).contains(&shift) {
            val >> shift
        } else {
            0
        };
        let qn = (raw + 1) >> 1 << 1;
        qn.min(256)
    }
}

#[inline(always)]
pub fn stereo_itheta(x: &[f32], y: &[f32], stereo: bool, n: usize) -> i32 {
    // The only bounds checks. The loops get slices of exactly `n` values.
    let x = &x[..n];
    let y = &y[..n];
    let (emid, eside) = if stereo {
        // C: `Emid = MAC16_16(Emid, m, m)` in a plain loop, which no

        let mut emid = 0.0f32;
        let mut eside = 0.0f32;
        for (&xv, &yv) in x.iter().zip(y) {
            let m = xv + yv;
            let s = xv - yv;
            emid = mac(emid, m, m);
            eside = mac(eside, s, s);
        }
        (emid, eside)
    } else {
        // C: `Emid += celt_inner_prod_norm_shift(X, X, N, arch)`, which is
        // `celt_inner_prod` in the float build. Adding it to 0 changes no
        // bits of a sum of squares.
        (celt_inner_prod(x, x), celt_inner_prod(y, y))
    };
    let mid = emid.sqrt();
    let side = eside.sqrt();

    (0.5 + 1_073_741_824.0 * celt_atan2p_norm(side, mid)) as i32
}

#[inline(always)]
fn celt_atan_norm(x: f32) -> f32 {
    // The values of the C constants, written as short as each float allows.
    const ATAN2_2_OVER_PI: f32 = core::f32::consts::FRAC_2_PI;
    const A03: f32 = -3.333_166e-1;
    const A05: f32 = 1.996_270_4e-1;
    const A07: f32 = -1.397_658_3e-1;
    const A09: f32 = 9.794_234_5e-2;
    const A11: f32 = -5.777_359e-2;
    const A13: f32 = 2.304_013_6e-2;
    const A15: f32 = -4.355_406e-3;
    let x_sq = x * x;

    let mut p = mac(A13, x_sq, A15);
    p = mac(A11, x_sq, p);
    p = mac(A09, x_sq, p);
    p = mac(A07, x_sq, p);
    p = mac(A05, x_sq, p);
    p = mac(A03, x_sq, p);
    ATAN2_2_OVER_PI * mac(x, x * x_sq, p)
}

#[inline(always)]
fn celt_atan2p_norm(y: f32, x: f32) -> f32 {
    // C: `(x*x + y*y) < 1e-18f`. clang computes `y*y` and fuses `x*x` into

    if mac(y * y, x, x) < 1e-18 {
        return 0.0;
    }
    if y < x {
        celt_atan_norm(y / x)
    } else {
        1.0 - celt_atan_norm(x / y)
    }
}

pub struct SplitCtx {
    pub inv: bool,
    pub imid: i32,
    pub iside: i32,
    pub delta: i32,
    pub itheta: i32,
    pub qalloc: i32,
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn compute_theta(
    ctx: &mut BandCtx,
    sctx: &mut SplitCtx,
    x: &mut [f32],
    y: &mut [f32],
    n: usize,
    b: &mut i32,
    b_blocks: i32,
    b0: i32,
    lm: i32,
    stereo: bool,
    fill: &mut u32,
) {
    let pulse_cap = ctx.m.log_n[ctx.i] as i32 + (lm << BITRES);
    let offset = (pulse_cap >> 1) - if stereo && n == 2 { 16 } else { 4 };
    let mut qn = compute_qn(n, *b, offset, pulse_cap, stereo);

    if stereo && ctx.i >= ctx.intensity {
        qn = 1;
    }

    let mut itheta;
    {
        // C (bands.c 741-742): the angle in Q30, rounded down to Q14.
        let q30 = if stereo {
            *ctx.stereo_angle
                .get_or_insert_with(|| stereo_itheta(x, y, true, n))
        } else {
            stereo_itheta(x, y, false, n)
        };
        itheta = q30 >> 16;
    }

    let tell_start = tell_frac_inline!(ctx.rc);

    if qn != 1 {
        {
            if !stereo || ctx.theta_round == 0 {
                itheta = (itheta * qn + 8192) >> 14;
                if !stereo && ctx.avoid_split_noise && itheta > 0 && itheta < qn {
                    let unquantized = (itheta * 16384) / qn;
                    let imid = bitexact_cos(unquantized as i16) as i32;
                    let iside = bitexact_cos((16384 - unquantized) as i16) as i32;
                    let delta =
                        (((n as i32 - 1) << 7) * bitexact_log2tan(iside, imid) + 16384) >> 15;
                    if delta > *b {
                        itheta = qn;
                    } else if delta < -*b {
                        itheta = 0;
                    }
                }
            } else {
                let bias = if itheta > 8192 {
                    32767 / qn
                } else {
                    -32767 / qn
                };
                let down = (itheta * qn + bias) >> 14;
                let down = down.clamp(0, qn - 1);
                if ctx.theta_round < 0 {
                    itheta = down;
                } else {
                    itheta = down + 1;
                }
            }
        }

        if stereo && n > 2 {
            let p0 = 3;
            let x0 = qn / 2;
            let ft = p0 * (x0 + 1) + x0;
            {
                let fl = if itheta <= x0 {
                    p0 * itheta
                } else {
                    (itheta - 1 - x0) + (x0 + 1) * p0
                };
                let fh = if itheta <= x0 {
                    p0 * (itheta + 1)
                } else {
                    (itheta - x0) + (x0 + 1) * p0
                };
                ctx.rc.encode(fl as u32, fh as u32, ft as u32);
            }
        } else if b0 > 1 || stereo {
            {
                ctx.rc.enc_uint(itheta as u32, (qn + 1) as u32);
            }
        } else {
            let ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
            {
                let fs = if itheta <= (qn >> 1) {
                    itheta + 1
                } else {
                    qn + 1 - itheta
                };
                let fl = if itheta <= (qn >> 1) {
                    (itheta * (itheta + 1)) >> 1
                } else {
                    ft - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1)
                };
                ctx.rc.encode(fl as u32, (fl + fs) as u32, ft as u32);
            }
        }
        itheta = (itheta as u32 * 16384 / qn as u32) as i32;
        if stereo {
            if itheta == 0 {
                intensity_stereo(ctx.m, x, y, ctx.band_e, ctx.i, n);
            } else {
                stereo_split(x, y, n);
            }
        }
    } else if stereo {
        {
            let inv = itheta > 8192 && !ctx.disable_inv;
            if inv {
                // The two channels are out of phase. Negate the right one,
                // so that the mix below does not cancel. The decoder negates
                // it again when it reads the `inv` bit. Same as libopus
                // (celt/bands.c, compute_theta).
                for yv in y[..n].iter_mut() {
                    *yv = -*yv;
                }
            }
            intensity_stereo(ctx.m, x, y, ctx.band_e, ctx.i, n);
            // C: the flag is coded only when there are bits for it, and is 0
            // otherwise, for the encoder too. Its resynthesis then keeps the
            // right channel as the decoder will have it.
            let inv = if *b > (2 << BITRES) && ctx.remaining_bits > (2 << BITRES) {
                ctx.rc.encode_bit_logp(inv, 2);
                inv
            } else {
                false
            };
            itheta = 0;
            sctx.inv = inv;
        }
    }

    sctx.itheta = itheta;

    sctx.qalloc = tell_frac_inline!(ctx.rc) - tell_start;
    *b -= sctx.qalloc; // matches C: *b -= qalloc

    if itheta == 0 {
        sctx.imid = 32767;
        sctx.iside = 0;
        sctx.delta = -16384;
        *fill &= (1 << b_blocks) - 1;
    } else if itheta == 16384 {
        sctx.imid = 0;
        sctx.iside = 32767;
        sctx.delta = 16384;
        *fill &= ((1 << b_blocks) - 1) << b_blocks;
    } else {
        let imid = bitexact_cos(itheta as i16);
        sctx.imid = imid as i32;
        let iside = bitexact_cos((16384 - itheta) as i16);
        sctx.iside = iside as i32;
        sctx.delta =
            (((n as i32 - 1) << 7) * bitexact_log2tan(sctx.iside, sctx.imid) + 16384) >> 15;
    }
}

#[inline(always)]
fn band_should_split(m: &CeltMode, band: usize, lm: i32, n: usize, b: i32) -> bool {
    if lm < 0 || n <= 2 {
        return false;
    }
    let cache_idx = (lm + 1) as usize * m.nb_ebands + band;
    debug_assert!(cache_idx < m.cache.index.len());

    let cache_base = m.cache.index[cache_idx];
    if cache_base < 0 {
        return false;
    }
    let cache_base = cache_base as usize;
    debug_assert!(cache_base < m.cache.bits.len());

    let bits = &m.cache.bits[cache_base..];
    b > bits[bits[0] as usize] as i32 + 12
}

#[inline(always)]
fn fold_with_noise_scalar(x: &mut [f32], lb: &[f32], mut seed: u32) -> u32 {
    debug_assert_eq!(x.len(), lb.len());
    for (xv, &l) in x.iter_mut().zip(lb) {
        seed = celt_lcg_rand(seed);
        *xv = l + if seed & 0x8000 != 0 {
            1.0 / 256.0
        } else {
            -1.0 / 256.0
        };
    }
    seed
}

#[inline(always)]
fn fill_with_noise_scalar(x: &mut [f32], mut seed: u32) -> u32 {
    for xv in x.iter_mut() {
        seed = celt_lcg_rand(seed);
        *xv = ((seed as i32 >> 20) as f32) / 16384.0;
    }
    seed
}

#[inline(always)]
fn fold_with_noise(x: &mut [f32], lb: &[f32], seed: u32) -> u32 {
    fold_with_noise_scalar(x, lb, seed)
}

#[inline(always)]
fn fill_with_noise(x: &mut [f32], seed: u32) -> u32 {
    fill_with_noise_scalar(x, seed)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn quant_partition<const ENCODE_ONLY: bool>(
    ctx: &mut BandCtx,
    x: &mut [f32],
    n: usize,
    b: i32,
    b_blocks: i32,
    lowband: Option<&mut [f32]>,
    lm: i32,
    gain: f32,
    fill: u32,
) -> u32 {
    if !band_should_split(ctx.m, ctx.i, lm, n, b) {
        if !ENCODE_ONLY {
            return quant_partition_leaf::<false>(ctx, x, n, b, b_blocks, lowband, lm, gain, fill);
        }
        let leaf = quant_partition_leaf::<true>;
        return match n {
            2 => leaf(ctx, x, 2, b, b_blocks, lowband, lm, gain, fill),
            4 => leaf(ctx, x, 4, b, b_blocks, lowband, lm, gain, fill),
            8 => leaf(ctx, x, 8, b, b_blocks, lowband, lm, gain, fill),
            16 => leaf(ctx, x, 16, b, b_blocks, lowband, lm, gain, fill),
            _ => leaf(ctx, x, n, b, b_blocks, lowband, lm, gain, fill),
        };
    }

    let mut sctx = SplitCtx {
        inv: false,
        imid: 0,
        iside: 0,
        delta: 0,
        itheta: 0,
        qalloc: 0,
    };
    let mut b = b;
    let mut fill = fill;
    let mid = n / 2;
    let lm = lm - 1;
    let b0 = b_blocks;
    if b_blocks == 1 {
        fill = (fill & 1) | (fill << 1);
    }
    let b_blocks = (b_blocks + 1) >> 1;
    let (x_mid, x_side) = x.split_at_mut(mid);

    compute_theta(
        ctx, &mut sctx, x_mid, x_side, mid, &mut b, b_blocks, b0, lm, false, &mut fill,
    );

    ctx.remaining_bits -= sctx.qalloc;
    let mut delta = sctx.delta;
    // C: "Give more bits to low-energy MDCTs than they would otherwise
    // deserve".
    if b0 > 1 && (sctx.itheta & 0x3fff) != 0 {
        if sctx.itheta > 8192 {
            delta -= delta >> (4 - lm);
        } else {
            delta = 0.min(delta + ((mid as i32) << BITRES >> (5 - lm)));
        }
    }
    let mut mbits = 0.max((b - delta) / 2).min(b);
    let mut sbits = b - mbits;
    let mid_gain = gain * (sctx.imid as f32 / 32768.0);
    let side_gain = gain * (sctx.iside as f32 / 32768.0);
    let (lb_mid, lb_side) = match lowband {
        Some(lb) => {
            let (lb_mid, lb_side) = lb.split_at_mut(mid);
            (Some(lb_mid), Some(lb_side))
        }
        None => (None, None),
    };

    // The half with more bits goes first. The bits it leaves unused go to
    // the other half.
    let rebalance = ctx.remaining_bits;
    if mbits >= sbits {
        let mut cm = quant_partition::<ENCODE_ONLY>(
            ctx, x_mid, mid, mbits, b_blocks, lb_mid, lm, mid_gain, fill,
        );
        let rebalance = mbits - (rebalance - ctx.remaining_bits);
        if rebalance > (3 << 3) && sctx.itheta != 0 {
            sbits += rebalance - (3 << 3);
        }
        cm |= quant_partition::<ENCODE_ONLY>(
            ctx,
            x_side,
            mid,
            sbits,
            b_blocks,
            lb_side,
            lm,
            side_gain,
            fill >> b_blocks,
        ) << (b0 >> 1);
        cm
    } else {
        let mut cm = quant_partition::<ENCODE_ONLY>(
            ctx,
            x_side,
            mid,
            sbits,
            b_blocks,
            lb_side,
            lm,
            side_gain,
            fill >> b_blocks,
        ) << (b0 >> 1);
        let rebalance = sbits - (rebalance - ctx.remaining_bits);
        if rebalance > (3 << 3) && sctx.itheta != 16384 {
            mbits += rebalance - (3 << 3);
        }
        cm |= quant_partition::<ENCODE_ONLY>(
            ctx, x_mid, mid, mbits, b_blocks, lb_mid, lm, mid_gain, fill,
        );
        cm
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn quant_partition_leaf<const ENCODE_ONLY: bool>(
    ctx: &mut BandCtx,
    x: &mut [f32],
    n: usize,
    b: i32,
    b_blocks: i32,
    lowband: Option<&mut [f32]>,
    lm: i32,
    gain: f32,
    fill: u32,
) -> u32 {
    let resynth = !ENCODE_ONLY && ctx.resynth;
    let mut q = bits2pulses(ctx.m, ctx.i, lm, b);
    let mut curr_bits = pulses2bits(ctx.m, ctx.i, lm, q);
    ctx.remaining_bits -= curr_bits;
    // C: "Ensures we can never bust the budget".
    while ctx.remaining_bits < 0 && q > 0 {
        ctx.remaining_bits += curr_bits;
        q -= 1;
        curr_bits = pulses2bits(ctx.m, ctx.i, lm, q);
        ctx.remaining_bits -= curr_bits;
    }

    if q != 0 {
        let k = get_pulses(q);
        return alg_quant_with(
            x,
            n,
            k,
            ctx.spread,
            b_blocks as usize,
            ctx.rc,
            gain,
            resynth,
        );
    }
    // Without resynthesis the part is not filled and its collapse mask
    // stays 0.
    if !resynth {
        return 0;
    }
    let cm_mask = (1u32 << b_blocks) - 1;
    let fill = fill & cm_mask;
    // One bounds check; the kernels need none.
    let x = &mut x[..n];
    if fill == 0 {
        x.fill(0.0);
        0
    } else if let Some(lb) = lowband {
        ctx.seed = fold_with_noise(x, &lb[..n], ctx.seed);
        renormalise_vector(x, n, gain);
        fill
    } else {
        ctx.seed = fill_with_noise(x, ctx.seed);
        renormalise_vector(x, n, gain);
        cm_mask
    }
}

#[inline(always)]
fn hadamard_order(stride: usize) -> &'static [i32] {
    let offset = match stride {
        2 => 0,
        4 => 2,
        8 => 6,
        16 => 14,
        _ => panic!("no Hadamard order for {stride} rows"),
    };
    &ORDERY_TABLE[offset..offset + stride]
}

// Each order in `ORDERY_TABLE` names every row exactly once.
const _: () = {
    let mut stride = 2;
    let mut offset = 0;
    while stride <= 16 {
        let mut seen = 0u32;
        let mut i = 0;
        while i < stride {
            seen |= 1 << ORDERY_TABLE[offset + i];
            i += 1;
        }
        assert!(seen == (1u32 << stride) - 1);
        offset += stride;
        stride *= 2;
    }
};

fn permute(x: &mut [f32], n0: usize, stride: usize, hadamard: bool, inverse: bool) {
    let mut tmp = [0.; MAX_PVQ_N];
    for i in 0..stride {
        let row = if hadamard {
            hadamard_order(stride)[i] as usize
        } else {
            i
        };
        for j in 0..n0 {
            let a = i + j * stride;
            let b = row * n0 + j;
            if inverse {
                tmp[a] = x[b]
            } else {
                tmp[b] = x[a]
            }
        }
    }
    x[..n0 * stride].copy_from_slice(&tmp[..n0 * stride]);
}
fn deinterleave_hadamard(x: &mut [f32], n0: usize, stride: usize, hadamard: bool) {
    permute(x, n0, stride, hadamard, false)
}
fn interleave_hadamard(x: &mut [f32], n0: usize, stride: usize, hadamard: bool) {
    permute(x, n0, stride, hadamard, true)
}
fn quant_band_n1(
    ctx: &mut BandCtx,
    x: &mut [f32],
    y: Option<&mut [f32]>,
    lowband_out: Option<&mut [f32]>,
) -> u32 {
    let mut sign = 0;
    if ctx.remaining_bits >= 1 << BITRES {
        {
            sign = if x[0] < 0.0 { 1 } else { 0 };
            ctx.rc.enc_bits(sign as u32, 1);
        }
        ctx.remaining_bits -= 1 << BITRES;
    }
    if ctx.resynth {
        x[0] = if sign != 0 { -1.0 } else { 1.0 };
    }
    if let Some(y_val) = y {
        let mut y_sign = 0;
        if ctx.remaining_bits >= 1 << BITRES {
            {
                y_sign = if y_val[0] < 0.0 { 1 } else { 0 };
                ctx.rc.enc_bits(y_sign as u32, 1);
            }
            ctx.remaining_bits -= 1 << BITRES;
        }
        if ctx.resynth {
            y_val[0] = if y_sign != 0 { -1.0 } else { 1.0 };
        }
    }
    if let Some(l_out) = lowband_out {
        // libopus: `lowband_out[0] = SHR32(X[0], 4)`. `SHR32` shifts only in
        // the fixed-point build; in the floating-point build, which this
        // port follows, it leaves the value alone. Dividing by 16 here gave
        // one-bin bands 1/16 of their weight as folding source material.
        l_out[0] = x[0];
    }
    1
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn quant_band(
    ctx: &mut BandCtx,
    x: &mut [f32],
    n: usize,
    b: i32,
    b_blocks: i32,
    lowband: Option<&mut [f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    gain: f32,
    fill: u32,
) -> u32 {
    let n0 = n;
    let b0 = b_blocks;
    let long_blocks = b0 == 1;

    if n == 1 {
        return quant_band_n1(ctx, x, None, lowband_out);
    }

    let mut b_blocks = b_blocks;
    let mut n_b = n / b_blocks as usize;
    let mut time_divide = 0;
    let mut recombine = 0;
    let mut tf_change_local = ctx.tf_change;
    let mut fill = fill;

    if tf_change_local > 0 {
        recombine = tf_change_local;
    }

    let mut lowband_buf = lowband;

    static BIT_INTERLEAVE_TABLE: [u8; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];

    for k in 0..recombine {
        {
            haar1(x, n >> k, 1 << k);
        }
        if let Some(ref mut lb) = lowband_buf {
            haar1(lb, n >> k, 1 << k);
        }
        fill = (BIT_INTERLEAVE_TABLE[(fill & 0xF) as usize] as u32)
            | ((BIT_INTERLEAVE_TABLE[(fill >> 4) as usize] as u32) << 2);
    }
    b_blocks >>= recombine;
    n_b <<= recombine;

    while n_b & 1 == 0 && tf_change_local < 0 {
        {
            haar1(x, n_b, b_blocks as usize);
        }
        if let Some(ref mut lb) = lowband_buf {
            haar1(lb, n_b, b_blocks as usize);
        }
        fill |= fill << b_blocks;
        b_blocks <<= 1;
        n_b >>= 1;
        time_divide += 1;
        tf_change_local += 1;
    }

    let b0_after = b_blocks;
    let n_b0 = n_b;

    if b_blocks > 1 {
        {
            deinterleave_hadamard(
                x,
                n_b >> recombine as usize,
                (b_blocks << recombine) as usize,
                long_blocks,
            );
        }
        if let Some(ref mut lb) = lowband_buf {
            deinterleave_hadamard(
                lb,
                n_b >> recombine as usize,
                (b_blocks << recombine) as usize,
                long_blocks,
            );
        }
    }

    let cm = if !ctx.resynth {
        quant_partition::<true>(ctx, x, n, b, b_blocks, lowband_buf, lm, gain, fill)
    } else {
        quant_partition::<false>(ctx, x, n, b, b_blocks, lowband_buf, lm, gain, fill)
    };

    if ctx.resynth {
        let mut cm = cm;

        if b_blocks > 1 {
            interleave_hadamard(
                x,
                n_b >> recombine as usize,
                (b0_after << recombine) as usize,
                long_blocks,
            );
        }

        let mut n_b_undo = n_b0;
        let mut b_undo = b0_after;
        for _ in 0..time_divide {
            b_undo >>= 1;
            n_b_undo <<= 1;
            cm |= cm >> b_undo;
            haar1(x, n_b_undo, b_undo as usize);
        }

        static BIT_DEINTERLEAVE_TABLE: [u8; 16] = [
            0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3,
            0xFC, 0xFF,
        ];
        for k in 0..recombine {
            cm = BIT_DEINTERLEAVE_TABLE[cm as usize & 0xF] as u32;
            haar1(x, n0 >> k, 1 << k);
        }
        let mut b_final = b_undo;
        b_final <<= recombine;

        if let Some(lb_out) = lowband_out {
            let scale = (n0 as f32).sqrt();
            for (out, &xv) in lb_out[..n0].iter_mut().zip(&x[..n0]) {
                *out = scale * xv;
            }
        }
        cm &= (1u32 << b_final) - 1;
        return cm;
    }

    cm
}

pub fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32, n: usize) {
    // One bounds check per slice; the loops below need none.
    let x = &mut x[..n];
    let y = &mut y[..n];

    // C: `xp = celt_inner_prod_norm_shift(Y, X, N, arch)` and
    // `side = celt_inner_prod_norm_shift(Y, Y, N, arch)`.
    let xp = mid * celt_inner_prod(y, x);
    let side_e = celt_inner_prod(y, y);
    let t = mac(side_e, mid, mid);
    let el = t - 2.0 * xp;
    let er = t + 2.0 * xp;

    if er < 6e-4f32 || el < 6e-4f32 {
        y.copy_from_slice(x);
        return;
    }

    let lgain = 1.0 / el.sqrt();
    let rgain = 1.0 / er.sqrt();

    for (xv, yv) in x.iter_mut().zip(y.iter_mut()) {
        let l = mid * *xv;
        let r = *yv;
        *xv = lgain * (l - r);
        *yv = rgain * (l + r);
    }
}

#[inline(always)]
fn stereo_split(x: &mut [f32], y: &mut [f32], n: usize) {
    let scale = core::f32::consts::FRAC_1_SQRT_2;
    for (xv, yv) in x[..n].iter_mut().zip(y[..n].iter_mut()) {
        let l = scale * *xv;
        let r = scale * *yv;
        *xv = l + r;
        *yv = r - l;
    }
}

#[inline(always)]
fn intensity_stereo(
    m: &CeltMode,
    x: &mut [f32],
    y: &mut [f32],
    band_e: &[f32],
    band: usize,
    n: usize,
) {
    const EPSILON: f32 = 1e-15;
    let left = band_e[band];
    let right = band_e[m.nb_ebands + band];
    let norm = EPSILON + mac(mac(EPSILON, left, left), right, right).sqrt();
    let a1 = left / norm;
    let a2 = right / norm;
    for (xv, &yv) in x[..n].iter_mut().zip(&y[..n]) {
        *xv = mac(a2 * yv, a1, *xv);
    }
}

#[inline(always)]
fn special_hybrid_folding(m: &CeltMode, norm: &mut [f32], start: usize, m_val: usize) {
    if start + 2 >= m.e_bands.len() {
        return;
    }
    let n1 = m_val * (m.e_bands[start + 1] - m.e_bands[start]) as usize;
    let n2 = m_val * (m.e_bands[start + 2] - m.e_bands[start + 1]) as usize;
    if n2 <= n1 {
        return;
    }
    let len = n2 - n1;
    let src_start = 2 * n1 - n2;
    if src_start + len <= norm.len() && n1 + len <= norm.len() {
        norm.copy_within(src_start..src_start + len, n1);
    }
}

fn prepare_lowband_views<'a>(
    norm: &'a mut [f32],
    lowband_scratch: &'a mut [f32],
    allow_lowband_scratch: bool,
    effective_lowband: i32,
    norm_pos: usize,
    n: usize,
    want_out: bool,
) -> (Option<&'a mut [f32]>, Option<&'a mut [f32]>) {
    let len = norm.len();
    let out_range = if want_out && norm_pos + n <= len {
        Some((norm_pos, norm_pos + n))
    } else {
        None
    };

    let Some(lb_start) = (if effective_lowband >= 0 {
        Some(effective_lowband as usize)
    } else {
        None
    }) else {
        let lb_out = out_range.map(|(s, e)| &mut norm[s..e]);
        return (None, lb_out);
    };
    let lb_end = lb_start + n;
    if lb_end > len {
        let lb_out = out_range.map(|(s, e)| &mut norm[s..e]);
        return (None, lb_out);
    }

    if allow_lowband_scratch {
        // The scratch buffer of quant_all_bands holds MAX_PVQ_N values; a
        // longer band panics here.
        let lb = copied(&mut lowband_scratch[..n], &norm[lb_start..lb_end]);
        let lb_out = out_range.map(|(s, e)| &mut norm[s..e]);
        return (Some(lb), lb_out);
    }

    if let Some((out_start, out_end)) = out_range {
        if lb_end <= out_start {
            let (left, right) = norm.split_at_mut(out_start);
            let lb = Some(&mut left[lb_start..lb_end]);
            let lb_out = Some(&mut right[..(out_end - out_start)]);
            return (lb, lb_out);
        }
        if out_end <= lb_start {
            let (left, right) = norm.split_at_mut(lb_start);
            let lb_out = Some(&mut left[out_start..out_end]);
            let lb = Some(&mut right[..n]);
            return (lb, lb_out);
        }
        return (Some(&mut norm[lb_start..lb_end]), None);
    }

    (Some(&mut norm[lb_start..lb_end]), None)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn quant_band_stereo(
    ctx: &mut BandCtx,
    x: &mut [f32],
    y: &mut [f32],
    n: usize,
    b: i32,
    b_blocks: i32,
    lowband: Option<&mut [f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    fill: u32,
) -> u32 {
    if n == 1 {
        return quant_band_n1(ctx, x, Some(y), lowband_out);
    }

    if ctx.band_e[ctx.i] < MIN_STEREO_ENERGY
        || ctx.band_e[ctx.m.nb_ebands + ctx.i] < MIN_STEREO_ENERGY
    {
        if ctx.band_e[ctx.i] > ctx.band_e[ctx.m.nb_ebands + ctx.i] {
            y.copy_from_slice(x);
        } else {
            x.copy_from_slice(y);
        }
    }

    let mut sctx = SplitCtx {
        inv: false,
        imid: 0,
        iside: 0,
        delta: 0,
        itheta: 0,
        qalloc: 0,
    };
    let mut b_mut = b;
    let mut fill_mut = fill;
    compute_theta(
        ctx,
        &mut sctx,
        x,
        y,
        n,
        &mut b_mut,
        b_blocks,
        b_blocks,
        lm,
        true,
        &mut fill_mut,
    );

    let mid_gain = sctx.imid as f32 / 32768.0;
    let side_gain = sctx.iside as f32 / 32768.0;

    if n == 2 {
        let orig_fill = fill;
        let mut mbits = b_mut;
        let mut sbits = 0;
        if sctx.itheta != 0 && sctx.itheta != 16384 {
            sbits = 1 << BITRES;
        }
        mbits -= sbits;
        let c = sctx.itheta > 8192;
        ctx.remaining_bits -= sctx.qalloc + sbits;

        let mut sign = 0;
        if sbits != 0 {
            {
                sign = if c {
                    if (y[0] * x[1] - y[1] * x[0]) < 0.0 {
                        1
                    } else {
                        0
                    }
                } else if (x[0] * y[1] - x[1] * y[0]) < 0.0 {
                    1
                } else {
                    0
                };
                ctx.rc.enc_bits(sign as u32, 1);
            }
        }
        let sign_val = (1 - 2 * sign) as f32;
        let cm = if c {
            let cm = quant_band(
                ctx,
                y,
                n,
                mbits,
                b_blocks,
                lowband,
                lm,
                lowband_out,
                1.0,
                orig_fill,
            );
            x[0] = -sign_val * y[1];
            x[1] = sign_val * y[0];
            cm
        } else {
            let cm = quant_band(
                ctx,
                x,
                n,
                mbits,
                b_blocks,
                lowband,
                lm,
                lowband_out,
                1.0,
                orig_fill,
            );
            y[0] = -sign_val * x[1];
            y[1] = sign_val * x[0];
            cm
        };

        if ctx.resynth {
            let x0 = x[0];
            let x1 = x[1];
            let y0 = y[0];
            let y1 = y[1];
            let mx0 = mid_gain * x0;
            let mx1 = mid_gain * x1;
            let sy0 = side_gain * y0;
            let sy1 = side_gain * y1;
            x[0] = mx0 - sy0;
            x[1] = mx1 - sy1;
            y[0] = mx0 + sy0;
            y[1] = mx1 + sy1;
            // libopus applies the phase-inversion flag to two-bin bands
            // too (the `if (inv)` at the end of quant_band_stereo is
            // outside the `N != 2` test). Returning before it left the
            // right channel of such a band with the wrong sign.
            if sctx.inv {
                y[0] = -y[0];
                y[1] = -y[1];
            }
        }
        return cm;
    }

    ctx.remaining_bits -= sctx.qalloc;
    let mut mbits = (0).max((b_mut - sctx.delta) / 2).min(b_mut);
    let mut sbits = b_mut - mbits;

    let mut rebalance = ctx.remaining_bits;
    let mut cm;

    if mbits >= sbits {
        cm = quant_band(
            ctx,
            x,
            n,
            mbits,
            b_blocks,
            lowband,
            lm,
            lowband_out,
            1.0,
            fill_mut,
        );
        rebalance = mbits - (rebalance - ctx.remaining_bits);
        if rebalance > (3 << 3) && sctx.itheta != 0 {
            sbits += rebalance - (3 << 3);
        }
        cm |= quant_band(
            ctx,
            y,
            n,
            sbits,
            b_blocks,
            None,
            lm,
            None,
            side_gain,
            fill_mut >> b_blocks,
        );
    } else {
        cm = quant_band(
            ctx,
            y,
            n,
            sbits,
            b_blocks,
            None,
            lm,
            None,
            side_gain,
            fill_mut >> b_blocks,
        );
        rebalance = sbits - (rebalance - ctx.remaining_bits);
        if rebalance > (3 << 3) && sctx.itheta != 16384 {
            mbits += rebalance - (3 << 3);
        }
        cm |= quant_band(
            ctx,
            x,
            n,
            mbits,
            b_blocks,
            lowband,
            lm,
            lowband_out,
            1.0,
            fill_mut,
        );
    }

    if ctx.resynth {
        stereo_merge(x, y, mid_gain, n);
        if sctx.inv {
            for yv in y[..n].iter_mut() {
                *yv = -*yv;
            }
        }
    }
    cm
}

#[inline(always)]
fn compute_channel_weights(ex: f32, ey: f32) -> [f32; 2] {
    // C: `minE = MIN32(Ex, Ey)`, then `Ex = ADD32(Ex, minE/3)`.
    let min_e = if ex < ey { ex } else { ey };
    [ex + min_e / 3.0, ey + min_e / 3.0]
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn quant_band_stereo_rdo(
    ctx: &mut BandCtx,
    x: &mut [f32],
    y: &mut [f32],
    n: usize,
    b: i32,
    b_blocks: i32,
    lm: i32,
    fill: u32,
    norm: &mut [f32],
    lowband_scratch: &mut [f32],
    allow_lowband_scratch: bool,
    effective_lowband: i32,
    norm_pos: usize,
    last: bool,
    hybrid_fold: Option<(usize, usize)>,
) -> u32 {
    // A band never has more than MAX_PVQ_N values; the copies below go to
    // buffers of that size.
    assert!(n <= MAX_PVQ_N, "band of {n} values exceeds MAX_PVQ_N");
    let x = &mut x[..n];
    let y = &mut y[..n];
    let mut x_save_mu = [0.; MAX_PVQ_N];
    let mut y_save_mu = [0.; MAX_PVQ_N];
    let x_save: &[f32] = copied(&mut x_save_mu[..n], x);
    let y_save: &[f32] = copied(&mut y_save_mu[..n], y);

    let w = compute_channel_weights(ctx.band_e[ctx.i], ctx.band_e[ctx.i + ctx.m.nb_ebands]);

    let distortion = |x: &[f32], y: &[f32], x_save: &[f32], y_save: &[f32]| {
        mac(
            w[1] * celt_inner_prod(y_save, y),
            w[0],
            celt_inner_prod(x_save, x),
        )
    };

    let state0 = ctx.rc.save_state();
    let (offs0, end_offs0) = (ctx.rc.offs as usize, ctx.rc.end_offs as usize);
    let (seed0, remaining0) = (ctx.seed, ctx.remaining_bits);

    // Encode and round down, in place.
    ctx.theta_round = -1;
    let (lb, lb_out) = prepare_lowband_views(
        norm,
        lowband_scratch,
        allow_lowband_scratch,
        effective_lowband,
        norm_pos,
        n,
        !last,
    );
    let cm_down = quant_band_stereo(ctx, x, y, n, b, b_blocks, lb, lm, lb_out, fill);
    let dist_down = distortion(x, y, x_save, y_save);

    // Keep what the first pass wrote outside the band.
    let state_down = ctx.rc.save_state();
    let (seed_down, remaining_down) = (ctx.seed, ctx.remaining_bits);
    let mut norm_down_mu = [0.; MAX_PVQ_N];
    let norm_down: Option<&[f32]> = if !last && norm_pos + n <= norm.len() {
        Some(copied(
            &mut norm_down_mu[..n],
            &norm[norm_pos..norm_pos + n],
        ))
    } else {
        None
    };
    // The bytes the first pass wrote: range coder bytes from `offs0` up, raw
    // bits from the end down. Both ranges lie inside the coder's buffer of
    // `storage` bytes and do not overlap, so together they hold at most
    // RANGE_BUF_MAX bytes.
    let storage = ctx.rc.storage as usize;
    let front = offs0..(ctx.rc.offs as usize).max(offs0);
    let back = storage - (ctx.rc.end_offs as usize).max(end_offs0)..storage - end_offs0;
    let mut bytes_mu = [0u8; crate::celt::range_coder::RANGE_BUF_MAX];
    let (front_mu, back_mu) = bytes_mu[..front.len() + back.len()].split_at_mut(front.len());
    let front_bytes: &[u8] = copied(front_mu, &ctx.rc.buf[front.clone()]);
    let back_bytes: &[u8] = copied(back_mu, &ctx.rc.buf[back.clone()]);

    // Back to the coder state before the first pass.
    ctx.rc.restore_state(&state0);
    ctx.seed = seed0;
    ctx.remaining_bits = remaining0;
    if let Some((start, m_val)) = hybrid_fold {
        special_hybrid_folding(ctx.m, norm, start, m_val);
    }

    // Encode and round up, on a copy of the input.
    let mut x_up_mu = [0.; MAX_PVQ_N];
    let mut y_up_mu = [0.; MAX_PVQ_N];
    let x_up = copied(&mut x_up_mu[..n], x_save);
    let y_up = copied(&mut y_up_mu[..n], y_save);
    ctx.theta_round = 1;
    let (lb, lb_out) = prepare_lowband_views(
        norm,
        lowband_scratch,
        allow_lowband_scratch,
        effective_lowband,
        norm_pos,
        n,
        !last,
    );
    let cm_up = quant_band_stereo(ctx, x_up, y_up, n, b, b_blocks, lb, lm, lb_out, fill);
    let dist_up = distortion(x_up, y_up, x_save, y_save);

    if dist_down >= dist_up {
        // The first pass wins. Its band is still in `x` and `y`.
        ctx.rc.restore_state(&state_down);
        ctx.rc.buf[front].copy_from_slice(front_bytes);
        ctx.rc.buf[back].copy_from_slice(back_bytes);
        ctx.seed = seed_down;
        ctx.remaining_bits = remaining_down;
        ctx.theta_round = -1;
        if let Some(band) = norm_down {
            norm[norm_pos..norm_pos + n].copy_from_slice(band);
        }
        cm_down
    } else {
        x.copy_from_slice(x_up);
        y.copy_from_slice(y_up);
        cm_up
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quant_all_bands_enc_with(
    m: &CeltMode,
    start: usize,
    end: usize,
    x: &mut [f32],
    y: Option<&mut [f32]>,
    collapse_masks: &mut [u32],
    band_e: &[f32],
    pulses: &[i32],
    short_blocks: bool,
    spread: i32,
    dual_stereo: &mut bool,
    intensity: usize,
    tf_res: &[i32],
    total_bits: i32,
    balance: &mut i32,
    rc: &mut RangeCoder,
    lm: i32,
    coded_bands: i32,
    seed: &mut u32,
    complexity: i32,
    disable_inv: bool,
) {
    quant_all_bands_impl(
        m,
        start,
        end,
        x,
        y,
        collapse_masks,
        band_e,
        pulses,
        short_blocks,
        spread,
        dual_stereo,
        intensity,
        tf_res,
        total_bits,
        balance,
        rc,
        lm,
        coded_bands,
        false,
        disable_inv,
        seed,
        complexity,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn quant_all_bands_impl(
    m: &CeltMode,
    start: usize,
    end: usize,
    x: &mut [f32],
    mut y: Option<&mut [f32]>,
    collapse_masks: &mut [u32],
    band_e: &[f32],
    pulses: &[i32],
    short_blocks: bool,
    spread: i32,
    dual_stereo: &mut bool,
    intensity: usize,
    tf_res: &[i32],
    total_bits: i32,
    balance: &mut i32,
    rc: &mut RangeCoder,
    lm: i32,
    coded_bands: i32,
    resynth: bool,
    disable_inv: bool,
    seed: &mut u32,
    complexity: i32,
) {
    // C 1618-1623: at complexity 8 and above the encoder codes each stereo
    // band twice and resynthesises every band for it.
    let theta_rdo = y.is_some() && !*dual_stereo && complexity >= 8;
    let resynth = resynth || theta_rdo;
    let mut balance_val = *balance;
    let b_blocks = if short_blocks { 1 << lm } else { 1 };
    let c_channels = if y.is_some() { 2 } else { 1 };
    let m_val = 1usize << lm as usize;

    let norm_offset = m_val * (m.e_bands[start] as usize);
    let norm_size = m_val * (m.e_bands[m.nb_ebands - 1] as usize) - norm_offset;

    const MAX_NORM_SIZE: usize = 800;
    // Checked in release builds too: the two slices below must fit in their
    // buffers. The 48 kHz mode needs 624 values at most.
    assert!(
        norm_size <= MAX_NORM_SIZE,
        "norm buffer too small for this mode"
    );

    // `norm` and `norm2` hold the decoded bands of the frame so far, for
    // folding. A band is written (as `lowband_out`) before a later band
    // reads it as its `lowband`: the read range ends at or before the start
    // of the current band, or within the values that
    // `special_hybrid_folding` copied there. The values are set to 0 first
    // only because Rust needs memory to hold values before it can be a
    // `&mut [f32]`; a fill once per frame costs less than tracking which
    // values the bands wrote. Without resynthesis no band folds, so `norm`
    // stays empty. `norm2` stays empty unless the frame starts in dual
    // stereo, the only case that uses it.
    let mut norm_buf = [0.; MAX_NORM_SIZE];
    let norm = &mut norm_buf[..if resynth { norm_size } else { 0 }];
    let mut norm2_buf = [0.; MAX_NORM_SIZE];
    let norm2_size = if resynth && *dual_stereo {
        norm_size
    } else {
        0
    };
    let norm2 = &mut norm2_buf[..norm2_size];

    let mut lowband_scratch = [0.; MAX_PVQ_N];

    let mut lowband_offset: usize = 0;
    let mut update_lowband = true;
    let mut avoid_split_noise = b_blocks > 1;

    let e_bands = &m.e_bands;
    let mut ctx_seed = *seed;

    for i in start..end {
        let e_band_i = e_bands[i] as usize;
        let e_band_i1 = e_bands[i + 1] as usize;
        let offset = m_val * e_band_i;
        let n = m_val * (e_band_i1 - e_band_i);
        let last = i == end - 1;

        let tell = tell_frac_inline!(rc);
        if i != start {
            balance_val -= tell;
        }
        let remaining_bits = total_bits - tell - 1;

        let mut b = 0i32;
        if i < coded_bands as usize {
            let curr_balance = celt_sudiv(balance_val, 3i32.min(coded_bands - i as i32));
            b = 0i32.max(16383i32.min((remaining_bits + 1).min(pulses[i] + curr_balance)));
        }

        let norm_pos = m_val * e_band_i - norm_offset;
        let tf_change = tf_res[i];

        let mut effective_lowband: i32 = -1;
        let mut x_cm: u32;
        let mut y_cm: u32;

        let band_start_abs = m_val * e_band_i;
        let start_abs = m_val * (e_bands[start] as usize);
        if resynth
            && ((band_start_abs as isize - n as isize >= start_abs as isize) || i == start + 1)
            && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
        }

        if resynth && i == start + 1 {
            special_hybrid_folding(m, norm, start, m_val);
            if *dual_stereo {
                special_hybrid_folding(m, norm2, start, m_val);
            }
        }

        if lowband_offset != 0 && (spread != SPREAD_AGGRESSIVE || b_blocks > 1 || tf_change < 0) {
            effective_lowband = 0i32.max(
                (m_val * e_bands[lowband_offset] as usize) as i32 - norm_offset as i32 - n as i32,
            );
            let el_abs = effective_lowband as usize + norm_offset;

            let mut fold_start = lowband_offset;
            while fold_start > 0 {
                fold_start -= 1;
                if m_val * (e_bands[fold_start] as usize) <= el_abs {
                    break;
                }
            }

            let mut fold_end = lowband_offset.saturating_sub(1);
            loop {
                fold_end += 1;
                if fold_end >= i || m_val * (e_bands[fold_end] as usize) >= el_abs + n {
                    break;
                }
            }

            x_cm = 0;
            y_cm = 0;
            let mut fi = fold_start;
            loop {
                x_cm |= collapse_masks[fi * c_channels];
                y_cm |= collapse_masks[fi * c_channels + c_channels - 1];
                fi += 1;
                if fi >= fold_end {
                    break;
                }
            }
        } else {
            x_cm = (1u32 << b_blocks) - 1;
            y_cm = (1u32 << b_blocks) - 1;
        }

        let mut ctx = BandCtx {
            m,
            i,
            band_e,
            rc,
            spread,
            remaining_bits,
            resynth,
            tf_change,
            intensity,
            theta_round: 0,
            avoid_split_noise,
            disable_inv,
            seed: ctx_seed,
            stereo_angle: None,
        };

        let x_slice = &mut x[offset..offset + n];
        let band_uses_direct_norm = i >= m.eff_ebands;
        // C 1749-1758: no scratch for bands past `effEBands`, nor for the last
        // band unless theta_rdo codes it twice.
        let allow_lowband_scratch = !(band_uses_direct_norm || (last && !theta_rdo));
        if *dual_stereo && i == intensity {
            *dual_stereo = false;
            if resynth {
                for j in 0..norm_pos {
                    norm[j] = 0.5 * (norm[j] + norm2[j]);
                }
            }
        }

        if *dual_stereo {
            let y_slice = &mut y.as_mut().unwrap()[offset..offset + n];

            let (lb_x, lb_out_x) = prepare_lowband_views(
                norm,
                &mut lowband_scratch,
                allow_lowband_scratch,
                effective_lowband,
                norm_pos,
                n,
                !last,
            );
            x_cm = quant_band(
                &mut ctx,
                x_slice,
                n,
                b / 2,
                b_blocks,
                lb_x,
                lm,
                lb_out_x,
                1.0,
                x_cm,
            );

            let (lb_y, lb_out_y) = prepare_lowband_views(
                norm2,
                &mut lowband_scratch,
                allow_lowband_scratch,
                effective_lowband,
                norm_pos,
                n,
                !last,
            );
            y_cm = quant_band(
                &mut ctx,
                y_slice,
                n,
                b / 2,
                b_blocks,
                lb_y,
                lm,
                lb_out_y,
                1.0,
                y_cm,
            );
        } else if let Some(y_all) = y.as_mut() {
            let y_slice = &mut y_all[offset..offset + n];
            if theta_rdo && i < intensity {
                x_cm = quant_band_stereo_rdo(
                    &mut ctx,
                    x_slice,
                    y_slice,
                    n,
                    b,
                    b_blocks,
                    lm,
                    x_cm | y_cm,
                    norm,
                    &mut lowband_scratch,
                    allow_lowband_scratch,
                    effective_lowband,
                    norm_pos,
                    last,
                    if i == start + 1 {
                        Some((start, m_val))
                    } else {
                        None
                    },
                );
            } else {
                let (lb, lb_out) = prepare_lowband_views(
                    norm,
                    &mut lowband_scratch,
                    allow_lowband_scratch,
                    effective_lowband,
                    norm_pos,
                    n,
                    !last,
                );
                x_cm = quant_band_stereo(
                    &mut ctx,
                    x_slice,
                    y_slice,
                    n,
                    b,
                    b_blocks,
                    lb,
                    lm,
                    lb_out,
                    x_cm | y_cm,
                );
            }
            y_cm = x_cm;
        } else {
            let (lb, lb_out) = prepare_lowband_views(
                norm,
                &mut lowband_scratch,
                allow_lowband_scratch,
                effective_lowband,
                norm_pos,
                n,
                !last,
            );
            x_cm = quant_band(&mut ctx, x_slice, n, b, b_blocks, lb, lm, lb_out, 1.0, x_cm);
            y_cm = x_cm;
        }

        collapse_masks[i * c_channels] = (x_cm & 0xFF) as u8 as u32;
        if c_channels == 2 {
            collapse_masks[i * c_channels + 1] = (y_cm & 0xFF) as u8 as u32;
        }

        balance_val += pulses[i] + tell;
        ctx_seed = ctx.seed;
        update_lowband = b > ((n as i32) << BITRES);

        avoid_split_noise = false;
    }
    *balance = balance_val;
    *seed = ctx_seed;
}

pub fn compute_band_energies(
    m: &CeltMode,
    x: &[f32],
    band_e: &mut [f32],
    end: usize,
    channels: usize,
    lm: usize,
) {
    let frame_size = m.short_mdct_size << lm;

    for c in 0..channels {
        let ch = &x[c * frame_size..(c + 1) * frame_size];
        for i in 0..end {
            let offset = (m.e_bands[i] as usize) << lm;
            let n = ((m.e_bands[i + 1] - m.e_bands[i]) as usize) << lm;
            let band = &ch[offset..offset + n];

            // C: `sum = 1e-27f + celt_inner_prod(X, X, N, arch)`.
            band_e[c * m.nb_ebands + i] = (1e-27f32 + celt_inner_prod(band, band)).sqrt();
        }
    }
}

pub fn normalise_bands(
    m: &CeltMode,
    freq: &[f32],
    x: &mut [f32],
    band_e: &[f32],
    end: usize,
    channels: usize,
    m_val: usize,
) {
    let lm = m_val.trailing_zeros() as usize;
    let frame_size = m.short_mdct_size << lm;

    for c in 0..channels {
        for i in 0..end {
            let base = c * frame_size + ((m.e_bands[i] as usize) << lm);
            let n = ((m.e_bands[i + 1] - m.e_bands[i]) as usize) << lm;
            let norm = 1.0 / (1e-27 + band_e[c * m.nb_ebands + i]);
            let src = &freq[base..base + n];
            let dst = &mut x[base..base + n];

            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * norm;
            }
        }
    }
}

pub fn celt_lcg_rand(seed: u32) -> u32 {
    seed.wrapping_mul(1664525).wrapping_add(1013904223)
}

#[inline]
fn renormalise_vector_libopus(x: &mut [f32], gain: f32) {
    let e = 1e-15f32 + celt_inner_prod(x, x);
    let g = (1.0 / e.sqrt()) * gain;
    for xv in x.iter_mut() {
        *xv *= g;
    }
}

pub fn renormalise_vector(x: &mut [f32], n: usize, gain: f32) {
    // The only bounds check: the vector kernel works on `n` values.
    let x = &mut x[..n];

    renormalise_vector_libopus(x, gain);
}

const ORDERY_TABLE: [i32; 30] = [
    1, 0, 3, 0, 2, 1, 7, 0, 4, 3, 6, 1, 5, 2, 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
];
