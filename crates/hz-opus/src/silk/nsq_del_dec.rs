/* Adapted from opus1 0.3.0, src/silk/nsq_del_dec.rs.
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

use super::select;
use crate::silk::define::*;
use crate::silk::macros::*;
use crate::silk::sigproc_fix::*;
use crate::silk::structs::*;
use crate::silk::tables::*;
#[derive(Copy, Clone, Default)]
pub struct NSQSampleStruct {
    pub q_q10: i32,
    pub rd_q10: i32,
    pub xq_q14: i32,
    pub lf_ar_q14: i32,
    pub diff_q14: i32,
    pub s_ltp_shp_q14: i32,
    pub lpc_exc_q14: i32,
}

pub type NSQSamplePair = [NSQSampleStruct; 2];
/// What one delayed-decision state carries besides its delay lines.
#[derive(Copy, Clone)]
struct PathState {
    s_lpc_q14: [i32; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
    s_ar2_q14: [i32; MAX_SHAPE_LPC_ORDER],
    lf_ar_q14: i32,
    diff_q14: i32,
    seed: i32,
    seed_init: i32,
    rd_q10: i32,
}

impl PathState {
    const ZERO: Self = Self {
        s_lpc_q14: [0; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
        s_ar2_q14: [0; MAX_SHAPE_LPC_ORDER],
        lf_ar_q14: 0,
        diff_q14: 0,
        seed: 0,
        seed_init: 0,
        rd_q10: 0,
    };
}

/// The newest `DECISION_DELAY` samples of all delayed-decision states.
///
/// libopus keeps five arrays of `DECISION_DELAY` entries in every state and
/// copies all of them when one state continues as a copy of another. That
/// happens for about every second sample. Here every sample is stored once:
/// entry `[slot][column]` of an array holds what one state wrote for the
/// sample in `slot`. `column[k][slot]` names the column that belongs to the
/// history of state `k`. A state that continues as a copy of another state
/// takes over that state's `column` row, 40 bytes, and nothing else moves.
///
/// A state writes a new sample into its own column, so
/// `column[k][slot] == k` for the newest slot.
#[derive(Clone)]
struct DelayLines {
    rand_state: [[i32; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
    q_q10: [[i32; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
    xq_q14: [[i32; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
    pred_q15: [[i32; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
    shape_q14: [[i32; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
    /// One row per state, and a last row that takes the copy when no state
    /// is replaced (see `copy_history`).
    column: [[u8; DECISION_DELAY]; NSQ_MAX_STATES_OPERATING + 1],
}

impl DelayLines {
    /// All samples zero, every state reading its own column.
    fn new() -> Self {
        Self {
            rand_state: [[0; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
            q_q10: [[0; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
            xq_q14: [[0; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
            pred_q15: [[0; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
            shape_q14: [[0; NSQ_MAX_STATES_OPERATING]; DECISION_DELAY],
            column: core::array::from_fn(|k| {
                [(k % NSQ_MAX_STATES_OPERATING) as u8; DECISION_DELAY]
            }),
        }
    }

    /// The column that holds the sample of `state` in `slot`.
    #[inline(always)]
    fn column(&self, state: usize, slot: usize) -> usize {
        // The stored values are below NSQ_MAX_STATES_OPERATING. The remainder
        // tells the compiler so.
        self.column[state][slot] as usize % NSQ_MAX_STATES_OPERATING
    }
}

#[inline]
fn silk_nsq_del_dec_scale_states(
    ps_enc_c: &SilkEncoderStateCommon,
    nsq: &mut SilkNSQState,
    states: &mut [PathState; NSQ_MAX_STATES_OPERATING],
    delay_lines: &mut DelayLines,
    x16: &[i16],
    x_sc_q10: &mut [i32],
    s_ltp: &[i16],
    s_ltp_q15: &mut [i32],
    subfr: usize,
    n_states_delayed_decision: i32,
    ltp_scale_q14: i32,
    gains_q16: &[i32],
    pitch_l: &[i32],
    signal_type: i32,
    decision_delay: i32,
) {
    let lag = pitch_l[subfr] as usize;
    let inv_gain_q31 = silk_inverse32_varq(gains_q16[subfr].max(1), 47);

    let inv_gain_q26 = silk_rshift_round(inv_gain_q31, 5);
    let n = ps_enc_c.subfr_length as usize;
    for (x_out, &x_in) in x_sc_q10[..n].iter_mut().zip(x16[..n].iter()) {
        *x_out = silk_smulww(x_in as i32, inv_gain_q26);
    }

    if nsq.rewhite_flag != 0 {
        let mut inv_gain_q31_scaled = inv_gain_q31;
        if subfr == 0 {
            inv_gain_q31_scaled = silk_lshift(silk_smulwb(inv_gain_q31, ltp_scale_q14), 2);
        }
        for i in (nsq.s_ltp_buf_idx as usize - lag - LTP_ORDER / 2)..(nsq.s_ltp_buf_idx as usize) {
            s_ltp_q15[i] = silk_smulwb(inv_gain_q31_scaled, s_ltp[i] as i32);
        }
    }

    if gains_q16[subfr] != nsq.prev_gain_q16 {
        let gain_adj_q16 = silk_div32_varq(nsq.prev_gain_q16, gains_q16[subfr], 16);

        for i in (nsq.s_ltp_shp_buf_idx as usize - ps_enc_c.ltp_mem_length as usize)
            ..(nsq.s_ltp_shp_buf_idx as usize)
        {
            nsq.s_ltp_shp_q14[i] = silk_smulww(gain_adj_q16, nsq.s_ltp_shp_q14[i]);
        }

        if signal_type == TYPE_VOICED && nsq.rewhite_flag == 0 {
            let ltp_start = nsq.s_ltp_buf_idx as usize - lag - LTP_ORDER / 2;
            let ltp_end = nsq.s_ltp_buf_idx as usize - decision_delay as usize;
            for v in s_ltp_q15[ltp_start..ltp_end].iter_mut() {
                *v = silk_smulww(gain_adj_q16, *v);
            }
        }

        let n_states = (n_states_delayed_decision as usize).min(NSQ_MAX_STATES_OPERATING);
        for state in states[..n_states].iter_mut() {
            state.lf_ar_q14 = silk_smulww(gain_adj_q16, state.lf_ar_q14);
            state.diff_q14 = silk_smulww(gain_adj_q16, state.diff_q14);
            for v in state.s_lpc_q14[..NSQ_LPC_BUF_LENGTH].iter_mut() {
                *v = silk_smulww(gain_adj_q16, *v);
            }
            for v in state.s_ar2_q14.iter_mut() {
                *v = silk_smulww(gain_adj_q16, *v);
            }
        }
        // Every stored sample is scaled once. States that share a sample see
        // the same value libopus computes in each of their copies.
        for (pred, shape) in delay_lines
            .pred_q15
            .iter_mut()
            .zip(delay_lines.shape_q14.iter_mut())
        {
            for k in 0..n_states {
                pred[k] = silk_smulww(gain_adj_q16, pred[k]);
                shape[k] = silk_smulww(gain_adj_q16, shape[k]);
            }
        }
        nsq.prev_gain_q16 = gains_q16[subfr];
    }
}

/// Short-term prediction coefficients of one subframe, prepared once so that
/// the per-sample kernel does no conversion work.
struct ShortPredictionCoefs<'a> {
    /// The coefficients as given: `a_q12[j]` multiplies the sample `j` steps
    /// back. Its length is the prediction order.
    a_q12: &'a [i16],
}

impl<'a> ShortPredictionCoefs<'a> {
    /// `a_q12` must hold at least `order` coefficients and `order` must not
    /// exceed `MAX_LPC_ORDER`.
    #[inline]
    fn new(a_q12: &'a [i16], order: usize) -> Self {
        assert!(order <= MAX_LPC_ORDER);
        let a_q12 = &a_q12[..order];
        Self { a_q12 }
    }
    /// Prediction from the 16 newest samples; `window[15]` is the newest.
    /// The result has the unit of the samples shifted right by 4 (Q10 from Q14).
    #[inline(always)]
    fn predict(&self, window: &[i32; MAX_LPC_ORDER]) -> i32 {
        short_prediction_scalar(window, self.a_q12)
    }
}

/// Portable short-term prediction: `order / 2 + sum((window[15 - j] * a_q12[j]) >> 16)`
/// with wrap-around additions, as libopus `silk_noise_shape_quantizer_short_prediction_c`.
/// The order is the length of `a_q12`.
#[inline(always)]
fn short_prediction_scalar(window: &[i32; MAX_LPC_ORDER], a_q12: &[i16]) -> i32 {
    let mut out = (a_q12.len() as i32) >> 1;
    for (&s, &a) in window.iter().rev().zip(a_q12) {
        out = silk_smlawb(out, s, a as i32);
    }
    out
}

/// The shaping filter states of all delayed-decision states of one subframe.
type ShapingStates<const N: usize> = [[i32; MAX_SHAPE_LPC_ORDER]; N];

/// One `i32` per state, `N` at most 4, packed into 128 bits: state `k` is in
/// bits `32 * k` to `32 * k + 31`.
///
/// `warped_shaping_filter` takes and returns its per-state values in this
/// form. With arrays the compiler kept the sums of that function in vector
/// registers and moved them to integer registers and back for every filter
/// tap. Packed, the values stay in integer registers until the filter is
/// done.
#[derive(Copy, Clone)]
struct PerState<const N: usize>(u128);

impl<const N: usize> PerState<N> {
    #[inline(always)]
    fn pack(values: [i32; N]) -> Self {
        const { assert!(N <= 4) };
        let mut packed = 0u128;
        for (k, &v) in values.iter().enumerate() {
            packed |= (v as u32 as u128) << (32 * k);
        }
        Self(packed)
    }

    #[inline(always)]
    fn unpack(self) -> [i32; N] {
        core::array::from_fn(|k| (self.0 >> (32 * k)) as u32 as i32)
    }
}

/// Warped noise-shaping filter of one sample for `N` delayed-decision states.
///
/// Per state this is libopus's allpass chain. With `s` the filter state,
/// `s[-1]` the newest difference signal `diff` and `t[-1] = 0`, tap `m` is
/// `t[m] = s[m - 1] + ((s[m] - t[m - 1]) * warping) >> 16`. Tap `m` needs tap
/// `m - 1`, so one state alone is a chain of dependent steps. The states do
/// not depend on each other. Each tap is therefore computed for all states
/// before the next tap, which lets the processor work on the `N` chains at
/// the same time. The operations per state and their order are unchanged.
///
/// The new state is `s[m] = t[m]`. The return value is, per state,
/// `order / 2` plus the sum of `(t[m] * ar_shp_q13[m]) >> 16`.
///
/// State `k` reads its old filter state from `states[source[k]]` and writes
/// the new one to `states[k]`. `source[k]` is `k`, except for a state that
/// has just become a copy of another state: it names that state. This saves
/// copying the filter state.
///
/// The order is the length of `ar_shp_q13`. It must be even and at most
/// `MAX_SHAPE_LPC_ORDER`.
#[inline(always)]
fn warped_shaping_filter<const N: usize>(
    states: &mut ShapingStates<N>,
    source: [u8; N],
    diff_q14: PerState<N>,
    ar_shp_q13: &[i16],
    warping_q16: i32,
) -> PerState<N> {
    let order = ar_shp_q13.len();
    debug_assert!(order.is_multiple_of(2) && order <= MAX_SHAPE_LPC_ORDER);
    // Out-of-range values cannot occur; the clamp lets the compiler drop the
    // bounds checks in the loop.
    let source = source.map(|s| (s as usize).min(N - 1));
    let mut n_ar = [(order as i32) >> 1; N];
    let mut prev = diff_q14.unpack();
    let mut t = [0i32; N];
    // Two taps per pass: the compiler then needs no register moves to hand
    // `prev` and `t` to the next pass.
    for (p, coefs) in ar_shp_q13
        .chunks_exact(2)
        .take(MAX_SHAPE_LPC_ORDER / 2)
        .enumerate()
    {
        let c0 = coefs[0] as i32;
        let c1 = coefs[1] as i32;
        // Read the old values of all states first: a state that reads from
        // another state must see them before that state overwrites them.
        let mut a = [0i32; N];
        let mut b = [0i32; N];
        for k in 0..N {
            a[k] = states[source[k]][2 * p];
            b[k] = states[source[k]][2 * p + 1];
        }
        for k in 0..N {
            let t0 = silk_smlawb(prev[k], silk_sub32_ovflw(a[k], t[k]), warping_q16);
            let t1 = silk_smlawb(a[k], silk_sub32_ovflw(b[k], t0), warping_q16);
            states[k][2 * p] = t0;
            states[k][2 * p + 1] = t1;
            n_ar[k] = silk_smlawb(silk_smlawb(n_ar[k], t0, c0), t1, c1);
            prev[k] = b[k];
            t[k] = t1;
        }
    }
    PerState::pack(n_ar)
}

/// The filter states at the start of a subframe, and the `source` argument
/// of `warped_shaping_filter` that makes every state read its own.
#[inline(always)]
fn load_shaping_states<const N: usize>(states: &[PathState; N]) -> (ShapingStates<N>, [u8; N]) {
    (
        core::array::from_fn(|k| states[k].s_ar2_q14),
        core::array::from_fn(|k| k as u8),
    )
}

/// Writes the filter states back at the end of a subframe. A state that
/// became a copy of another state in the last sample takes that state's.
#[inline(always)]
fn store_shaping_states<const N: usize>(
    states: &mut [PathState; N],
    shaping: &ShapingStates<N>,
    source: [u8; N],
) {
    for k in 0..N {
        states[k].s_ar2_q14 = shaping[(source[k] as usize).min(N - 1)];
    }
}

/// Values that are the same for every sample of one subframe, as passed in.
struct SubframeParams<'a> {
    signal_type: i32,
    pulses_offset: i32,
    xq_ptr: i32,
    a_q12: &'a [i16],
    b_q14: &'a [i16],
    ar_shp_q13: &'a [i16],
    lag: i32,
    harm_shape_fir_packed_q14: i32,
    tilt_q14: i32,
    lf_shp_q14: i32,
    gain_q16: i32,
    lambda_q10: i32,
    offset_q10: i32,
    length: i32,
    subfr: i32,
    shaping_lpc_order: i32,
    predict_lpc_order: i32,
    warping_q16: i32,
    decision_delay: i32,
}

/// Values of one subframe that the level decision needs.
struct LevelParams {
    tilt_q14: i32,
    lf_shp_q14: i32,
    lambda_q10: i32,
    offset_q10: i32,
    /// `lambda_q10 / 2 - 512` when rate-distortion optimisation of the level
    /// is on (`lambda_q10 > 2048`), otherwise 0. With 0 the three-way choice
    /// of the level gives `q >> 10`, the value used when it is off.
    rdo_offset: i32,
}

/// What both sample loops derive from `SubframeParams` before the first sample.
struct SubframeSetup<'a> {
    x_q10: &'a [i32],
    ar_shp_q13: &'a [i16],
    lpc: ShortPredictionCoefs<'a>,
    levels: LevelParams,
    gain_q10: i32,
    pred_lag_ptr_base: i32,
    shp_lag_ptr_base: i32,
}

impl<'a> SubframeSetup<'a> {
    /// Checks the sizes the sample loops rely on. Returns `None` for an empty
    /// subframe, which changes nothing.
    fn new(nsq: &SilkNSQState, x_q10: &'a [i32], p: &SubframeParams<'a>) -> Option<Self> {
        // A longer subframe would run past `s_lpc_q14`.
        assert!(p.length >= 0 && p.length as usize <= MAX_SUB_FRAME_LENGTH);
        if p.length == 0 {
            return None;
        }
        // libopus requires an even shaping order too (`celt_assert`).
        assert!(p.shaping_lpc_order >= 2 && p.shaping_lpc_order % 2 == 0);
        assert!(p.shaping_lpc_order as usize <= MAX_SHAPE_LPC_ORDER);
        assert!(p.predict_lpc_order >= 0);
        Some(Self {
            x_q10: &x_q10[..p.length as usize],
            ar_shp_q13: &p.ar_shp_q13[..p.shaping_lpc_order as usize],
            lpc: ShortPredictionCoefs::new(p.a_q12, p.predict_lpc_order as usize),
            levels: LevelParams {
                tilt_q14: p.tilt_q14,
                lf_shp_q14: p.lf_shp_q14,
                lambda_q10: p.lambda_q10,
                offset_q10: p.offset_q10,
                rdo_offset: if p.lambda_q10 > 2048 {
                    p.lambda_q10 / 2 - 512
                } else {
                    0
                },
            },
            gain_q10: silk_rshift(p.gain_q16, 6),
            pred_lag_ptr_base: nsq.s_ltp_buf_idx - p.lag + LTP_ORDER as i32 / 2,
            shp_lag_ptr_base: nsq.s_ltp_shp_buf_idx - p.lag + HARM_SHAPE_FIR_TAPS as i32 / 2,
        })
    }
}

/// Long-term prediction and long-term shaping of sample `i`. Both are the
/// same for all states. Returns `(ltp_pred_q14, n_ltp_q14)`.
#[inline(always)]
fn long_term_terms(
    nsq: &SilkNSQState,
    s_ltp_q15: &[i32],
    p: &SubframeParams,
    setup: &SubframeSetup,
    i: i32,
) -> (i32, i32) {
    let mut ltp_pred_q14 = 0;
    if p.signal_type == TYPE_VOICED {
        let pred_lag_idx_calc = setup.pred_lag_ptr_base + i;
        if pred_lag_idx_calc >= LTP_ORDER as i32 && pred_lag_idx_calc < s_ltp_q15.len() as i32 {
            let pred_lag_idx = pred_lag_idx_calc as usize;
            let b_q14 = p.b_q14;
            ltp_pred_q14 = 2;
            ltp_pred_q14 = silk_smlawb(ltp_pred_q14, s_ltp_q15[pred_lag_idx], b_q14[0] as i32);
            ltp_pred_q14 = silk_smlawb(ltp_pred_q14, s_ltp_q15[pred_lag_idx - 1], b_q14[1] as i32);
            ltp_pred_q14 = silk_smlawb(ltp_pred_q14, s_ltp_q15[pred_lag_idx - 2], b_q14[2] as i32);
            ltp_pred_q14 = silk_smlawb(ltp_pred_q14, s_ltp_q15[pred_lag_idx - 3], b_q14[3] as i32);
            ltp_pred_q14 = silk_smlawb(ltp_pred_q14, s_ltp_q15[pred_lag_idx - 4], b_q14[4] as i32);
            ltp_pred_q14 = silk_lshift(ltp_pred_q14, 1);
        }
    }

    let mut n_ltp_q14 = 0;
    if p.lag > 0 {
        let shp_lag_idx_calc = setup.shp_lag_ptr_base + i;
        if shp_lag_idx_calc >= HARM_SHAPE_FIR_TAPS as i32
            && shp_lag_idx_calc < nsq.s_ltp_shp_q14.len() as i32
        {
            let shp_lag_idx = shp_lag_idx_calc as usize;
            n_ltp_q14 = silk_smulwb(
                silk_add_sat32(
                    nsq.s_ltp_shp_q14[shp_lag_idx],
                    nsq.s_ltp_shp_q14[shp_lag_idx - 2],
                ),
                p.harm_shape_fir_packed_q14,
            );
            n_ltp_q14 = silk_smlawt(
                n_ltp_q14,
                nsq.s_ltp_shp_q14[shp_lag_idx - 1],
                p.harm_shape_fir_packed_q14,
            );
            n_ltp_q14 = silk_sub_lshift32(ltp_pred_q14, n_ltp_q14, 2);
        }
    }
    (ltp_pred_q14, n_ltp_q14)
}

/// Quantizes one sample of one state. Returns the two candidates, the cheaper
/// one first.
///
/// The choices of the levels depend on the data in a way the processor cannot
/// predict, so they are written as selections and not as branches.
#[inline(always)]
fn quantize_sample(
    lv: &LevelParams,
    x_q10: i32,
    ltp_pred_q14: i32,
    n_ltp_q14: i32,
    n_ar: i32,
    lpc_pred_q14: i32,
    lf_ar_q14: i32,
    shape_q14: i32,
    seed: i32,
    rd_q10: i32,
) -> NSQSamplePair {
    let mut n_ar_q14 = silk_lshift(n_ar, 1);
    n_ar_q14 = silk_smlawb(n_ar_q14, lf_ar_q14, lv.tilt_q14);
    n_ar_q14 = silk_lshift(n_ar_q14, 2);

    let mut n_lf_q14 = silk_smulwb(shape_q14, lv.lf_shp_q14);
    n_lf_q14 = silk_smlawt(n_lf_q14, lf_ar_q14, lv.lf_shp_q14);
    n_lf_q14 = silk_lshift(n_lf_q14, 2);

    let tmp1 = silk_sub_sat32(
        silk_add32_ovflw(n_ltp_q14, lpc_pred_q14),
        silk_add_sat32(n_ar_q14, n_lf_q14),
    );
    let r_q10 = x_q10 - silk_rshift_round(tmp1, 4);

    // The dither flips the sign of the residual and of the excitation.
    let negative = seed < 0;
    let r_q10 = select(negative, r_q10.wrapping_neg(), r_q10);
    let r_q10 = silk_limit_32(r_q10, -(31 << 10), 30 << 10);

    let offset_q10 = lv.offset_q10;
    let lambda_q10 = lv.lambda_q10;
    let rdo_offset = lv.rdo_offset;
    let q1_q10_in = r_q10 - offset_q10;
    let q1_q0 = select(
        q1_q10_in > rdo_offset,
        silk_rshift(q1_q10_in.wrapping_sub(rdo_offset), 10),
        select(
            q1_q10_in < -rdo_offset,
            silk_rshift(q1_q10_in.wrapping_add(rdo_offset), 10),
            q1_q10_in >> 31,
        ),
    );
    // Level `q1_q0` at Q10 with the offset, before the adjustment that pulls
    // every level towards zero.
    let base_q10 = silk_lshift(q1_q0, 10).wrapping_add(offset_q10);
    let q1_q10 = select(
        q1_q0 > 0,
        base_q10.wrapping_sub(QUANT_LEVEL_ADJUST_Q10),
        select(
            q1_q0 == 0,
            base_q10,
            base_q10.wrapping_add(QUANT_LEVEL_ADJUST_Q10),
        ),
    );
    // The two levels next to zero are closer together.
    let near_zero = q1_q0 == 0 || q1_q0 == -1;
    let q2_q10 = q1_q10.wrapping_add(select(near_zero, 1024 - QUANT_LEVEL_ADJUST_Q10, 1024));
    let rd1_q10 = silk_smulbb(
        select(q1_q0 >= 0, q1_q10, q1_q10.wrapping_neg()),
        lambda_q10,
    );
    let rd2_q10 = silk_smulbb(
        select(q1_q0 >= -1, q2_q10, q2_q10.wrapping_neg()),
        lambda_q10,
    );

    let rr_q10 = r_q10 - q1_q10;
    let rd1_q10 = silk_rshift(silk_smlabb(rd1_q10, rr_q10, rr_q10), 10);
    let rr_q10 = r_q10 - q2_q10;
    let rd2_q10 = silk_rshift(silk_smlabb(rd2_q10, rr_q10, rr_q10), 10);

    let first_is_cheaper = rd1_q10 < rd2_q10;
    let q = [
        select(first_is_cheaper, q1_q10, q2_q10),
        select(first_is_cheaper, q2_q10, q1_q10),
    ];
    let rd = [
        rd_q10 + select(first_is_cheaper, rd1_q10, rd2_q10),
        rd_q10 + select(first_is_cheaper, rd2_q10, rd1_q10),
    ];

    let x_q14 = silk_lshift(x_q10, 4);
    core::array::from_fn(|j| {
        let exc_q14 = silk_lshift(q[j], 4);
        let exc_q14 = select(negative, exc_q14.wrapping_neg(), exc_q14);
        let lpc_exc_q14 = silk_add32(exc_q14, ltp_pred_q14);
        let xq_q14 = silk_add32_ovflw(lpc_exc_q14, lpc_pred_q14);
        let diff_q14 = silk_sub32_ovflw(xq_q14, x_q14);
        let s_lf_ar_shp_q14 = silk_sub32_ovflw(diff_q14, n_ar_q14);
        NSQSampleStruct {
            q_q10: q[j],
            rd_q10: rd[j],
            xq_q14,
            lf_ar_q14: s_lf_ar_shp_q14,
            diff_q14,
            s_ltp_shp_q14: silk_sub_sat32(s_lf_ar_shp_q14, n_lf_q14),
            lpc_exc_q14,
        }
    })
}

/// Result of comparing the candidates of all states for one sample.
struct Survivors {
    /// State with the lowest cost. The delayed outputs are taken from it.
    winner_ind: usize,
    /// State whose first candidate is the most expensive.
    rd_max_ind: usize,
    /// State whose second candidate is the cheapest, and that cost.
    rd_min_ind: usize,
    rd_min_q10: i32,
    /// True when state `rd_max_ind` continues as a copy of state `rd_min_ind`
    /// with that state's second candidate.
    replace: bool,
}

impl Survivors {
    /// True when the history of state `rd_min_ind` has to become the history
    /// of another state.
    #[inline(always)]
    fn copies_history(&self) -> bool {
        self.replace && self.rd_min_ind != self.rd_max_ind
    }

    /// The `source` argument of `warped_shaping_filter` for the next sample.
    #[inline(always)]
    fn shaping_source<const N: usize>(&self) -> [u8; N] {
        core::array::from_fn(|k| {
            select(self.replace && k == self.rd_max_ind, self.rd_min_ind, k) as u8
        })
    }
}

/// Chooses the winner and the state to replace, as the reference does.
///
/// `rd0[k]` and `rd1[k]` are the costs of the first and second candidate of
/// state `k`. `rand_state[k]` is the dither state of state `k` at the sample
/// that is written out now. A state whose value differs from the winner's is
/// on another path than the output: its costs are raised in place so that it
/// is replaced soon. Ties keep the state with the lowest index, because the
/// reference compares with `<` and `>` while it walks up the states.
#[inline(always)]
fn select_survivors<const N: usize>(
    rd0: &mut [i32; N],
    rd1: &mut [i32; N],
    rand_state: &[i32; N],
) -> Survivors {
    let mut winner_ind = 0;
    let mut rd_winner_q10 = rd0[0];
    let mut winner_rand_state = rand_state[0];
    for k in 1..N {
        let lower = rd0[k] < rd_winner_q10;
        rd_winner_q10 = select(lower, rd0[k], rd_winner_q10);
        winner_ind = select(lower, k, winner_ind);
        winner_rand_state = select(lower, rand_state[k], winner_rand_state);
    }

    for k in 0..N {
        let penalty = select(rand_state[k] != winner_rand_state, i32::MAX >> 4, 0);
        rd0[k] = rd0[k].saturating_add(penalty);
        rd1[k] = rd1[k].saturating_add(penalty);
    }

    let mut rd_max_q10 = rd0[0];
    let mut rd_max_ind = 0;
    let mut rd_min_q10 = rd1[0];
    let mut rd_min_ind = 0;
    for k in 1..N {
        let higher = rd0[k] > rd_max_q10;
        rd_max_q10 = select(higher, rd0[k], rd_max_q10);
        rd_max_ind = select(higher, k, rd_max_ind);
        let lower = rd1[k] < rd_min_q10;
        rd_min_q10 = select(lower, rd1[k], rd_min_q10);
        rd_min_ind = select(lower, k, rd_min_ind);
    }

    Survivors {
        winner_ind,
        rd_max_ind,
        rd_min_ind,
        rd_min_q10,
        replace: rd_min_q10 < rd_max_q10,
    }
}

/// Makes the stored history of state `sv.rd_max_ind` a copy of that of state
/// `sv.rd_min_ind` when `sv` asks for it.
///
/// Whether a state is replaced changes from sample to sample in a way the
/// processor cannot predict, and a wrong guess costs more than the copy. The
/// copy is therefore always done: when no state is replaced it goes to a
/// spare row and to `spare_lpc`, which nothing reads.
///
/// Called while sample `idx` of a subframe is processed, before the states
/// are extended by that sample.
/// - Delay lines: the state takes over the columns of the other state.
/// - `s_lpc_q14`: later predictions and the hand-over to the next subframe
///   read entries `idx + 1` and above. Entries `idx + 16` and above are
///   written, for every state, before they are read. Copying the 16 entries
///   from `idx` on is therefore enough.
/// - `lf_ar_q14`, `diff_q14` and `rd_q10` get new values for every state
///   right after the copy, the callers handle `seed` and `seed_init`
///   themselves, and the shaping filter state is handled by
///   `warped_shaping_filter`. These are not copied here.
#[inline(always)]
fn copy_history<const N: usize>(
    states: &mut [PathState; N],
    delay_lines: &mut DelayLines,
    spare_lpc: &mut [i32; NSQ_LPC_BUF_LENGTH],
    sv: &Survivors,
    idx: usize,
) {
    let copies = sv.copies_history();
    let row = select(copies, sv.rd_max_ind, NSQ_MAX_STATES_OPERATING);
    delay_lines.column[row] = delay_lines.column[sv.rd_min_ind];

    let window: [i32; NSQ_LPC_BUF_LENGTH] = states[sv.rd_min_ind].s_lpc_q14
        [idx..idx + NSQ_LPC_BUF_LENGTH]
        .try_into()
        .unwrap();
    let dst: &mut [i32; NSQ_LPC_BUF_LENGTH] = (&mut states[sv.rd_max_ind].s_lpc_q14
        [idx..idx + NSQ_LPC_BUF_LENGTH])
        .try_into()
        .unwrap();
    *select(copies, dst, spare_lpc) = window;
}

/// Writes the outputs that are `decision_delay` samples old, taken from the
/// state `winner`, which currently has the lowest cost.
#[inline(always)]
fn write_delayed_outputs(
    nsq: &mut SilkNSQState,
    delay_lines: &DelayLines,
    winner: usize,
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_ga_q10: &[i32],
    p: &SubframeParams,
    i: i32,
    last_smple_idx: usize,
) {
    let pulse_idx = (p.pulses_offset + i - p.decision_delay) as isize;
    let xq_idx = (p.xq_ptr + i - p.decision_delay) as isize;
    let shp_idx = (nsq.s_ltp_shp_buf_idx - p.decision_delay) as isize;
    let ltp_idx = (nsq.s_ltp_buf_idx - p.decision_delay) as isize;
    let column = delay_lines.column(winner, last_smple_idx);

    if pulse_idx >= 0 && pulse_idx < pulses.len() as isize {
        pulses[pulse_idx as usize] =
            silk_rshift_round(delay_lines.q_q10[last_smple_idx][column], 10) as i8;
    }
    if xq_idx >= 0 && xq_idx < nsq.xq.len() as isize {
        nsq.xq[xq_idx as usize] = silk_sat16(silk_rshift_round(
            silk_smulww(
                delay_lines.xq_q14[last_smple_idx][column],
                delayed_ga_q10[last_smple_idx],
            ),
            8,
        )) as i16;
    }
    if shp_idx >= 0 && shp_idx < nsq.s_ltp_shp_q14.len() as isize {
        nsq.s_ltp_shp_q14[shp_idx as usize] = delay_lines.shape_q14[last_smple_idx][column];
    }
    if ltp_idx >= 0 && ltp_idx < s_ltp_q15.len() as isize {
        s_ltp_q15[ltp_idx as usize] = delay_lines.pred_q15[last_smple_idx][column];
    }
}

/// One subframe of the delayed-decision quantizer for exactly `N` states,
/// portable version.
///
/// `N` is a compile-time constant so that the loops over the states have a
/// fixed length.
fn quantize_subframe<const N: usize>(
    nsq: &mut SilkNSQState,
    states: &mut [PathState; N],
    delay_lines: &mut DelayLines,
    x_q10: &[i32],
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_ga_q10: &mut [i32],
    smpl_buf_idx: &mut i32,
    p: &SubframeParams,
) {
    let Some(setup) = SubframeSetup::new(nsq, x_q10, p) else {
        return;
    };
    let decision_delay = p.decision_delay;
    let (mut shaping, mut shaping_src) = load_shaping_states(states);
    let mut spare_lpc = [0i32; NSQ_LPC_BUF_LENGTH];

    for (idx, &x) in setup.x_q10.iter().enumerate() {
        let i = idx as i32;
        let (ltp_pred_q14, n_ltp_q14) = long_term_terms(nsq, s_ltp_q15, p, &setup, i);

        // Dither and short-term prediction of every state.
        let mut lpc_pred_q14 = [0i32; N];
        let mut diff_q14 = [0i32; N];
        for k in 0..N {
            let state = &mut states[k];
            state.seed = silk_rand(state.seed);
            let window: &[i32; NSQ_LPC_BUF_LENGTH] = state.s_lpc_q14[idx..idx + NSQ_LPC_BUF_LENGTH]
                .try_into()
                .unwrap();
            lpc_pred_q14[k] = silk_lshift(setup.lpc.predict(window), 4);
            diff_q14[k] = state.diff_q14;
        }

        // Noise shaping feedback of every state.
        let n_ar = warped_shaping_filter(
            &mut shaping,
            shaping_src,
            PerState::pack(diff_q14),
            setup.ar_shp_q13,
            p.warping_q16,
        )
        .unpack();

        // The two quantization candidates of every state, the cheaper one
        // first. Their costs are kept apart because the selection of the
        // survivors changes them.
        let smpl_idx = (*smpl_buf_idx as usize).min(DECISION_DELAY - 1);
        let mut cand = [[NSQSampleStruct::default(); 2]; N];
        let mut rd0 = [0i32; N];
        let mut rd1 = [0i32; N];
        for k in 0..N {
            let state = &states[k];
            cand[k] = quantize_sample(
                &setup.levels,
                x,
                ltp_pred_q14,
                n_ltp_q14,
                n_ar[k],
                lpc_pred_q14[k],
                state.lf_ar_q14,
                delay_lines.shape_q14[smpl_idx][delay_lines.column(k, smpl_idx)],
                state.seed,
                state.rd_q10,
            );
            rd0[k] = cand[k][0].rd_q10;
            rd1[k] = cand[k][1].rd_q10;
        }

        *smpl_buf_idx = (*smpl_buf_idx - 1 + DECISION_DELAY as i32) % DECISION_DELAY as i32;
        let last_smple_idx = ((*smpl_buf_idx + decision_delay) % DECISION_DELAY as i32) as usize;

        let rand_state: [i32; N] = core::array::from_fn(|k| {
            delay_lines.rand_state[last_smple_idx][delay_lines.column(k, last_smple_idx)]
        });
        let sv = select_survivors(&mut rd0, &mut rd1, &rand_state);
        shaping_src = sv.shaping_source();

        // Replace the worst state by a copy of the best one. Its candidate
        // is exchanged below.
        copy_history(states, delay_lines, &mut spare_lpc, &sv, idx);
        let seed_from = select(sv.replace, sv.rd_min_ind, sv.rd_max_ind);
        states[sv.rd_max_ind].seed = states[seed_from].seed;
        states[sv.rd_max_ind].seed_init = states[seed_from].seed_init;

        if p.subfr > 0 || i >= decision_delay {
            write_delayed_outputs(
                nsq,
                delay_lines,
                sv.winner_ind,
                pulses,
                s_ltp_q15,
                delayed_ga_q10,
                p,
                i,
                last_smple_idx,
            );
        }
        nsq.s_ltp_shp_buf_idx += 1;
        nsq.s_ltp_buf_idx += 1;

        // Append the chosen candidate to every state.
        let best_second = cand[sv.rd_min_ind][1];
        let smpl_idx = (*smpl_buf_idx as usize).min(DECISION_DELAY - 1);
        for k in 0..N {
            let replaced = sv.replace && k == sv.rd_max_ind;
            let c = if replaced { best_second } else { cand[k][0] };
            let state = &mut states[k];
            state.lf_ar_q14 = c.lf_ar_q14;
            state.diff_q14 = c.diff_q14;
            state.s_lpc_q14[NSQ_LPC_BUF_LENGTH + idx] = c.xq_q14;
            state.seed = silk_add32_ovflw(state.seed, silk_rshift_round(c.q_q10, 10));
            state.rd_q10 = if replaced { sv.rd_min_q10 } else { rd0[k] };
            delay_lines.xq_q14[smpl_idx][k] = c.xq_q14;
            delay_lines.q_q10[smpl_idx][k] = c.q_q10;
            delay_lines.pred_q15[smpl_idx][k] = silk_lshift(c.lpc_exc_q14, 1);
            delay_lines.shape_q14[smpl_idx][k] = c.s_ltp_shp_q14;
            delay_lines.rand_state[smpl_idx][k] = state.seed;
            delay_lines.column[k][smpl_idx] = k as u8;
        }
        delayed_ga_q10[smpl_idx] = setup.gain_q10;
    }

    store_shaping_states(states, &shaping, shaping_src);
    // The newest samples become the prediction history of the next subframe.
    let length = setup.x_q10.len();
    for state in states.iter_mut() {
        state
            .s_lpc_q14
            .copy_within(length..length + NSQ_LPC_BUF_LENGTH, 0);
    }
}

/// What the long-term terms of `long_term_terms` need, prepared once per
/// subframe so that the sample loop computes them without branches.
fn quantize_subframe_dispatch(
    nsq: &mut SilkNSQState,
    states: &mut [PathState; NSQ_MAX_STATES_OPERATING],
    delay_lines: &mut DelayLines,
    n_states: usize,
    x_q10: &[i32],
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_ga_q10: &mut [i32],
    smpl_buf_idx: &mut i32,
    p: &SubframeParams,
) {
    debug_assert_eq!(n_states, 4);
    quantize_subframe::<4>(
        nsq,
        states.first_chunk_mut::<4>().unwrap(),
        delay_lines,
        x_q10,
        pulses,
        s_ltp_q15,
        delayed_ga_q10,
        smpl_buf_idx,
        p,
    )
}
pub fn silk_nsq_del_dec(
    ps_common: &SilkEncoderStateCommon,
    ps_nsq: &mut SilkNSQState,
    ps_indices: &SideInfoIndices,

    x16: &[i16],
    pulses: &mut [i8],
    pred_coef_q12: &[i16],
    ltp_coef_q14: &[i16],
    ar_q13: &[i16],
    harm_shape_gain_q14: &[i32],
    tilt_q14: &[i32],
    lf_shp_q14: &[i32],
    gains_q16: &[i32],
    pitch_l: &[i32],
    lambda_q10: i32,
    ltp_scale_q14: i32,
) -> i32 {
    let mut x_sc_q10 = [0i32; MAX_SUB_FRAME_LENGTH];
    let mut delayed_ga_q10 = [0i32; DECISION_DELAY];
    let mut s_ltp_q15 = [0i32; LTP_MEM_LENGTH_MS * MAX_FS_KHZ + MAX_FRAME_LENGTH];
    let mut s_ltp = [0i16; LTP_MEM_LENGTH_MS * MAX_FS_KHZ + MAX_FRAME_LENGTH];
    let mut states = [PathState::ZERO; NSQ_MAX_STATES_OPERATING];
    let mut delay_lines = DelayLines::new();

    let mut lag = ps_nsq.lag_prev;

    let n_states = (ps_common.n_states_delayed_decision as usize).min(NSQ_MAX_STATES_OPERATING);

    for (k, state) in states[..n_states].iter_mut().enumerate() {
        state.seed = (k as i32 + ps_indices.seed as i32) & 3;
        state.seed_init = state.seed;
        state.rd_q10 = 0;
        state.lf_ar_q14 = ps_nsq.s_lf_ar_q14;
        state.diff_q14 = ps_nsq.s_diff_shp_q14;

        if ps_common.ltp_mem_length > 0 {
            delay_lines.shape_q14[0][k] =
                ps_nsq.s_ltp_shp_q14[ps_common.ltp_mem_length as usize - 1];
        }
        state.s_lpc_q14[..NSQ_LPC_BUF_LENGTH]
            .copy_from_slice(&ps_nsq.s_lpc_q14[..NSQ_LPC_BUF_LENGTH]);
        state.s_ar2_q14.copy_from_slice(&ps_nsq.s_ar2_q14);
    }

    let offset_q10 = SILK_QUANT_OFFSETS_Q10[(ps_indices.signal_type >> 1) as usize]
        [ps_indices.quant_offset_type as usize] as i32;
    let mut smpl_buf_idx = 0i32;
    let mut decision_delay = (DECISION_DELAY as i32).min(ps_common.subfr_length);

    if ps_indices.signal_type as i32 == TYPE_VOICED {
        for k in 0..ps_common.nb_subfr as usize {
            let pitch_constraint = pitch_l[k] - LTP_ORDER as i32 / 2 - 1;
            if pitch_constraint > 0 {
                decision_delay = decision_delay.min(pitch_constraint);
            }
        }
    } else if lag > 0 {
        let lag_constraint = lag - LTP_ORDER as i32 / 2 - 1;
        if lag_constraint > 0 {
            decision_delay = decision_delay.min(lag_constraint);
        }
    }

    let lsf_interpolation_flag = if ps_indices.nlsf_interp_coef_q2 == 4 {
        0
    } else {
        1
    };

    ps_nsq.s_ltp_shp_buf_idx = ps_common.ltp_mem_length;
    ps_nsq.s_ltp_buf_idx = ps_common.ltp_mem_length;

    let mut x_ptr = 0;
    let mut pulses_ptr = 0;
    let mut xq_ptr = ps_common.ltp_mem_length as usize;
    let mut subfr_nsq = 0;

    for k in 0..ps_common.nb_subfr as usize {
        let a_q12 =
            &pred_coef_q12[((k >> 1) | (1 - lsf_interpolation_flag as usize)) * MAX_LPC_ORDER..];
        let b_q14 = &ltp_coef_q14[k * LTP_ORDER..];
        let ar_shp_q13 = &ar_q13[k * MAX_SHAPE_LPC_ORDER..];

        let harm_shape_gain = harm_shape_gain_q14[k];
        let mut harm_shape_fir_packed_q14 = silk_rshift(harm_shape_gain, 2);
        harm_shape_fir_packed_q14 |= silk_lshift(silk_rshift(harm_shape_gain, 1), 16);

        ps_nsq.rewhite_flag = 0;
        if ps_indices.signal_type as i32 == TYPE_VOICED {
            lag = pitch_l[k];
            if (k & (3 - silk_lshift(lsf_interpolation_flag, 1) as usize)) == 0 {
                if k == 2 {
                    let mut rd_min_q10 = states[0].rd_q10;
                    let mut winner_ind = 0;
                    for i in 1..n_states {
                        if states[i].rd_q10 < rd_min_q10 {
                            rd_min_q10 = states[i].rd_q10;
                            winner_ind = i;
                        }
                    }
                    for i in 0..n_states {
                        if i != winner_ind {
                            states[i].rd_q10 = states[i].rd_q10.saturating_add(i32::MAX >> 4);
                        }
                    }

                    let mut last_smple_idx =
                        (smpl_buf_idx + decision_delay) % DECISION_DELAY as i32;
                    for i in 0..decision_delay {
                        last_smple_idx =
                            (last_smple_idx - 1 + DECISION_DELAY as i32) % DECISION_DELAY as i32;
                        let pulse_idx = (pulses_ptr as i32 + i - decision_delay) as isize;
                        let xq_idx = (xq_ptr as i32 + i - decision_delay) as isize;
                        let shp_idx = (ps_nsq.s_ltp_shp_buf_idx + i - decision_delay) as isize;
                        if pulse_idx >= 0 && xq_idx >= 0 && shp_idx >= 0 {
                            let slot = last_smple_idx as usize;
                            let column = delay_lines.column(winner_ind, slot);
                            pulses[pulse_idx as usize] =
                                silk_rshift_round(delay_lines.q_q10[slot][column], 10) as i8;
                            ps_nsq.xq[xq_idx as usize] = silk_sat16(silk_rshift_round(
                                silk_smulww(delay_lines.xq_q14[slot][column], gains_q16[1]),
                                14,
                            )) as i16;
                            ps_nsq.s_ltp_shp_q14[shp_idx as usize] =
                                delay_lines.shape_q14[slot][column];
                        }
                    }
                    subfr_nsq = 0;
                }

                let start_idx_calc = ps_common.ltp_mem_length
                    - lag
                    - ps_common.predict_lpc_order
                    - LTP_ORDER as i32 / 2;
                if start_idx_calc < 0 {
                    continue;
                }
                let start_idx = start_idx_calc as usize;
                let xq_start = start_idx + k * ps_common.subfr_length as usize;
                let filter_len = ps_common.ltp_mem_length as usize - start_idx;

                if start_idx + filter_len > s_ltp.len() || xq_start + filter_len > ps_nsq.xq.len() {
                    continue;
                }
                silk_lpc_analysis_filter(
                    &mut s_ltp[start_idx..],
                    &ps_nsq.xq[xq_start..],
                    a_q12,
                    filter_len,
                    ps_common.predict_lpc_order as usize,
                    0,
                );
                ps_nsq.s_ltp_buf_idx = ps_common.ltp_mem_length;
                ps_nsq.rewhite_flag = 1;
            }
        }

        silk_nsq_del_dec_scale_states(
            ps_common,
            ps_nsq,
            &mut states,
            &mut delay_lines,
            &x16[x_ptr..],
            &mut x_sc_q10,
            &s_ltp,
            &mut s_ltp_q15,
            k,
            ps_common.n_states_delayed_decision,
            ltp_scale_q14,
            gains_q16,
            pitch_l,
            ps_indices.signal_type as i32,
            decision_delay,
        );

        let p = SubframeParams {
            signal_type: ps_indices.signal_type as i32,
            pulses_offset: pulses_ptr as i32,
            xq_ptr: xq_ptr as i32,
            a_q12,
            b_q14,
            ar_shp_q13,
            lag,
            harm_shape_fir_packed_q14,
            tilt_q14: tilt_q14[k],
            lf_shp_q14: lf_shp_q14[k],
            gain_q16: gains_q16[k],
            lambda_q10,
            offset_q10,
            length: ps_common.subfr_length,
            subfr: subfr_nsq,
            shaping_lpc_order: ps_common.shaping_lpc_order,
            predict_lpc_order: ps_common.predict_lpc_order,
            warping_q16: ps_common.warping_q16,
            decision_delay,
        };
        quantize_subframe_dispatch(
            ps_nsq,
            &mut states,
            &mut delay_lines,
            n_states,
            &x_sc_q10,
            pulses,
            &mut s_ltp_q15,
            &mut delayed_ga_q10,
            &mut smpl_buf_idx,
            &p,
        );

        x_ptr += ps_common.subfr_length as usize;
        pulses_ptr += ps_common.subfr_length as usize;
        xq_ptr += ps_common.subfr_length as usize;
        subfr_nsq += 1;
    }

    let mut rd_min_q10 = states[0].rd_q10;
    let mut winner_ind = 0;
    for k in 1..n_states {
        if states[k].rd_q10 < rd_min_q10 {
            rd_min_q10 = states[k].rd_q10;
            winner_ind = k;
        }
    }

    let winner = &states[winner_ind];
    ps_nsq.s_lf_ar_q14 = winner.lf_ar_q14;
    ps_nsq.s_diff_shp_q14 = winner.diff_q14;
    ps_nsq.lag_prev = pitch_l[ps_common.nb_subfr as usize - 1];

    let gain_q10_final = silk_rshift(gains_q16[ps_common.nb_subfr as usize - 1], 6);
    let mut last_smple_idx = smpl_buf_idx + decision_delay;
    for i in 0..decision_delay {
        last_smple_idx = (last_smple_idx - 1 + DECISION_DELAY as i32) % DECISION_DELAY as i32;
        let slot = last_smple_idx as usize;
        let pulse_idx = (pulses_ptr as i32 + i - decision_delay) as isize;
        let xq_idx = (xq_ptr as i32 + i - decision_delay) as isize;
        if pulse_idx >= 0 && (pulse_idx as usize) < pulses.len() {
            let column = delay_lines.column(winner_ind, slot);
            pulses[pulse_idx as usize] =
                silk_rshift_round(delay_lines.q_q10[slot][column], 10) as i8;
        }
        if xq_idx >= 0 && (xq_idx as usize) < ps_nsq.xq.len() {
            let column = delay_lines.column(winner_ind, slot);
            ps_nsq.xq[xq_idx as usize] = silk_sat16(silk_rshift_round(
                silk_smulww(delay_lines.xq_q14[slot][column], gain_q10_final),
                8,
            )) as i16;
        }
        let shp_idx = (ps_nsq.s_ltp_shp_buf_idx - decision_delay + i) as isize;
        if shp_idx >= 0 && (shp_idx as usize) < ps_nsq.s_ltp_shp_q14.len() {
            let column = delay_lines.column(winner_ind, slot);
            ps_nsq.s_ltp_shp_q14[shp_idx as usize] = delay_lines.shape_q14[slot][column];
        }
    }

    let subfr_len = ps_common.subfr_length as usize;
    ps_nsq.s_lpc_q14[..NSQ_LPC_BUF_LENGTH]
        .copy_from_slice(&winner.s_lpc_q14[subfr_len..subfr_len + NSQ_LPC_BUF_LENGTH]);
    ps_nsq.s_ar2_q14.copy_from_slice(&winner.s_ar2_q14);

    let ltp_mem_len = ps_common.ltp_mem_length as usize;
    let frame_len = ps_common.frame_length as usize;
    ps_nsq.xq.copy_within(frame_len..frame_len + ltp_mem_len, 0);
    ps_nsq
        .s_ltp_shp_q14
        .copy_within(frame_len..frame_len + ltp_mem_len, 0);

    winner.seed_init
}
