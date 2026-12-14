/* Adapted from opus1 0.3.0, src/silk/vq_wmat_ec.rs.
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

//! Search of the codebooks for the gains of the long-term predictor (LTP),
//! libopus `silk_VQ_WMat_EC`.
//!
//! For every codebook vector the search computes the prediction error that
//! the vector leaves, turns it into a number of bits and keeps the vector
//! with the lowest total.

use crate::silk::define::*;
use crate::silk::macros::*;

use crate::silk::tables::SILK_LTP_GAIN_BITS_Q5_PTRS;
use crate::silk::tables::{SILK_LTP_VQ_GAIN_PTRS_Q7, SILK_LTP_VQ_PTRS_Q7};

/// Correlation matrix of one subframe (Q17), row by row.
type CorrMatrix = [i32; LTP_ORDER * LTP_ORDER];

/// What the search found in one codebook.
pub(crate) struct LtpVqChoice {
    /// Index of the best codebook vector. 0 when no vector qualified.
    pub ind: i8,
    /// Residual energy (Q15) of that vector. `i32::MAX` when none qualified.
    pub res_nrg_q15: i32,
    /// Total bits (Q7) of that vector. `i32::MAX` when none qualified.
    pub rate_dist_q7: i32,
    /// Sum of the absolute coefficients (Q7) of that vector. `None` when no
    /// vector qualified.
    pub gain_q7: Option<i32>,
}

impl LtpVqChoice {
    const NONE: Self = Self {
        ind: 0,
        res_nrg_q15: i32::MAX,
        rate_dist_q7: i32::MAX,
        gain_q7: None,
    };
}

/// The correlation vector, negated and in Q24.
#[inline(always)]
fn negate_to_q24(xx_in_q17: &[i32; LTP_ORDER]) -> [i32; LTP_ORDER] {
    xx_in_q17.map(|v| silk_lshift(v, 7).wrapping_neg())
}

/// Prediction error (Q15) that one codebook vector leaves:
/// 1.001 - 2 * xX * cb + cb' * XX * cb. All sums wrap around.
#[inline(always)]
fn ltp_vq_error_q15(
    xx_q17: &CorrMatrix,
    neg_xx_q24: &[i32; LTP_ORDER],
    cb_row_q7: &[i8; LTP_ORDER],
) -> i32 {
    let cb = cb_row_q7.map(|v| v as i32);
    let mut sum1_q15: i32 = 32801;

    // First row of the matrix.
    let mut sum2_q24 = silk_mla(neg_xx_q24[0], xx_q17[1], cb[1]);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[2], cb[2]);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[3], cb[3]);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[4], cb[4]);
    sum2_q24 = silk_lshift(sum2_q24, 1);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[0], cb[0]);
    sum1_q15 = silk_smlawb(sum1_q15, sum2_q24, cb[0]);

    // Second row.
    sum2_q24 = silk_mla(neg_xx_q24[1], xx_q17[7], cb[2]);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[8], cb[3]);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[9], cb[4]);
    sum2_q24 = silk_lshift(sum2_q24, 1);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[6], cb[1]);
    sum1_q15 = silk_smlawb(sum1_q15, sum2_q24, cb[1]);

    // Third row.
    sum2_q24 = silk_mla(neg_xx_q24[2], xx_q17[13], cb[3]);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[14], cb[4]);
    sum2_q24 = silk_lshift(sum2_q24, 1);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[12], cb[2]);
    sum1_q15 = silk_smlawb(sum1_q15, sum2_q24, cb[2]);

    // Fourth row.
    sum2_q24 = silk_mla(neg_xx_q24[3], xx_q17[19], cb[4]);
    sum2_q24 = silk_lshift(sum2_q24, 1);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[18], cb[3]);
    sum1_q15 = silk_smlawb(sum1_q15, sum2_q24, cb[3]);

    // Last row.
    sum2_q24 = silk_lshift(neg_xx_q24[4], 1);
    sum2_q24 = silk_mla(sum2_q24, xx_q17[24], cb[4]);
    silk_smlawb(sum1_q15, sum2_q24, cb[4])
}

/// Penalty (Q15) for a vector whose gain exceeds the allowed maximum.
#[inline(always)]
fn gain_penalty_q15(gain_q7: i32, max_gain_q7: i32) -> i32 {
    silk_lshift(gain_q7.wrapping_sub(max_gain_q7).max(0), 11)
}

/// Total bits (Q8) of a vector: the bits for its residual energy, assuming
/// 6 dB per bit and sample, plus half of its code length.
#[inline(always)]
fn ltp_vq_bits_q8(res_nrg_q15: i32, subfr_len: i32, cl_q5: u8) -> i32 {
    let bits_res_q8 = silk_smulbb(subfr_len, silk_lin2log(res_nrg_q15) - (15 << 7));
    bits_res_q8 + ((cl_q5 as i32) << (3 - 1))
}

/// The search, one codebook vector at a time. The three slices are the
/// codebook: its vectors, the gain of each vector and its code length.
fn search_scalar(
    xx_q17: &CorrMatrix,
    xx_in_q17: &[i32; LTP_ORDER],
    cb_q7: &[[i8; LTP_ORDER]],
    cb_gain_q7: &[u8],
    cl_q5: &[u8],
    subfr_len: i32,
    max_gain_q7: i32,
) -> LtpVqChoice {
    let neg_xx_q24 = negate_to_q24(xx_in_q17);
    let mut best = LtpVqChoice::NONE;
    for (k, ((cb_row_q7, &gain_q7), &cl_q5)) in cb_q7.iter().zip(cb_gain_q7).zip(cl_q5).enumerate()
    {
        let gain_q7 = gain_q7 as i32;
        let sum1_q15 = ltp_vq_error_q15(xx_q17, &neg_xx_q24, cb_row_q7);
        if sum1_q15 >= 0 {
            let res_nrg_q15 = sum1_q15.wrapping_add(gain_penalty_q15(gain_q7, max_gain_q7));
            let bits_tot_q8 = ltp_vq_bits_q8(res_nrg_q15, subfr_len, cl_q5);
            // Of two vectors with the same number of bits the later one wins.
            if bits_tot_q8 <= best.rate_dist_q7 {
                best = LtpVqChoice {
                    ind: k as i8,
                    res_nrg_q15,
                    rate_dist_q7: bits_tot_q8,
                    gain_q7: Some(gain_q7),
                };
            }
        }
    }
    best
}

/// The search over LTP codebook number `codebook` (0, 1 or 2) for one
/// subframe with correlation matrix `xx_q17` and correlation vector
/// `xx_in_q17`.
pub(crate) fn silk_vq_wmat_ec_codebook(
    codebook: usize,
    xx_q17: &CorrMatrix,
    xx_in_q17: &[i32; LTP_ORDER],
    subfr_len: i32,
    max_gain_q7: i32,
) -> LtpVqChoice {
    {
        search_scalar(
            xx_q17,
            xx_in_q17,
            SILK_LTP_VQ_PTRS_Q7[codebook],
            SILK_LTP_VQ_GAIN_PTRS_Q7[codebook],
            SILK_LTP_GAIN_BITS_Q5_PTRS[codebook],
            subfr_len,
            max_gain_q7,
        )
    }
}
