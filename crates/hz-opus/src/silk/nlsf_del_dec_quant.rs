/* Adapted from opus1 0.3.0, src/silk/nlsf_del_dec_quant.rs.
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

//! Delayed-decision quantiser for the NLSF residual (libopus
//! `silk_NLSF_del_dec_quant`).
//!
//! NLSF = normalised line spectral frequencies, the form in which SILK codes
//! its prediction filter. The residual of each coefficient is quantised to
//! one of two neighbouring levels. The search follows up to four paths of
//! such choices ("states") and keeps the ones with the lowest rate-distortion
//! value.
//!
//! This file has two versions of the search that give the same result:
//!
//! - `silk_nlsf_del_dec_quant_reference` follows the libopus code line by
//!   line.
//! - `silk_nlsf_del_dec_quant_group` is the fast version, for several
//!   searches at once. It keeps each candidate in one 64-bit word and prunes
//!   without branches. It hands over to the reference version in the one
//!   case it does not cover (a negative rate-distortion value).

use super::select;

use crate::silk::define::{
    MAX_LPC_ORDER, NLSF_QUANT_DEL_DEC_STATES, NLSF_QUANT_DEL_DEC_STATES_LOG2, NLSF_QUANT_LEVEL_ADJ,
    NLSF_QUANT_MAX_AMPLITUDE, NLSF_QUANT_MAX_AMPLITUDE_EXT,
};
use crate::silk::macros::{silk_mla, silk_smulbb};

/// Number of states the search keeps (4).
const N_STATES: usize = NLSF_QUANT_DEL_DEC_STATES;

/// Number of values a residual index can take, plus one: indices run from
/// -10 to 9, and the search also needs the level above the chosen index.
pub(crate) const NLSF_QUANT_LEVELS: usize = 2 * NLSF_QUANT_MAX_AMPLITUDE_EXT as usize + 1;

/// Entries of one entropy table in `NLSFCodebook::ec_rates_q5`: one rate for
/// each index from -4 to 4.
pub(crate) const NLSF_EC_TABLE_LEN: usize = 2 * NLSF_QUANT_MAX_AMPLITUDE as usize + 1;

/// Output level (Q10) of every residual index from -10 to 10.
///
/// Entry `k + 10` is the level of index `k`. The levels depend only on the
/// quantisation step of the codebook.
pub(crate) fn silk_nlsf_quant_levels(quant_step_size_q16: i32) -> [i32; NLSF_QUANT_LEVELS] {
    let mut levels = [0i32; NLSF_QUANT_LEVELS];
    for (k, level) in (-NLSF_QUANT_MAX_AMPLITUDE_EXT..).zip(levels.iter_mut()) {
        let mut out_q10 = k << 10;
        if k > 0 {
            out_q10 -= NLSF_QUANT_LEVEL_ADJ;
        } else if k < 0 {
            out_q10 += NLSF_QUANT_LEVEL_ADJ;
        }
        *level = silk_smulbb(out_q10, quant_step_size_q16) >> 16;
    }
    levels
}

/// Rate (Q5) of the residual indices that are coded with an escape code:
/// 108 + 43 * |k| for |k| >= 4. Entry `k + 10` belongs to index `k`. The
/// entries for -3..=3 are zero; their rates come from the entropy table.
const ESCAPE_RATES_Q5: [i32; NLSF_QUANT_LEVELS] = {
    let mut rates = [0i32; NLSF_QUANT_LEVELS];
    let mut slot = 0;
    while slot < NLSF_QUANT_LEVELS {
        let magnitude = (slot as i32 - NLSF_QUANT_MAX_AMPLITUDE_EXT).abs();
        if magnitude >= NLSF_QUANT_MAX_AMPLITUDE {
            rates[slot] = 280 - 43 * NLSF_QUANT_MAX_AMPLITUDE + 43 * magnitude;
        }
        slot += 1;
    }
    rates
};

/// Rate cost of every residual index from -10 to 10 for one entropy table.
///
/// Entry `k + 10` is `mu_q20` times the rate (Q5) of index `k`.
/// `table_rates_q5` is one table of `NLSFCodebook::ec_rates_q5`: entry
/// `k + 4` is the rate of index `k`. Only the entries for -3..=3 are used;
/// the other indices cost `ESCAPE_RATES_Q5`.
pub(crate) fn silk_nlsf_rate_cost(
    mu_q20: i32,
    table_rates_q5: &[u8; NLSF_EC_TABLE_LEN],
) -> [i32; NLSF_QUANT_LEVELS] {
    const FIRST: usize = (NLSF_QUANT_MAX_AMPLITUDE_EXT - NLSF_QUANT_MAX_AMPLITUDE + 1) as usize;
    let mut rates_q5 = ESCAPE_RATES_Q5;
    for (rate, &from_table) in rates_q5[FIRST..]
        .iter_mut()
        .zip(&table_rates_q5[1..NLSF_EC_TABLE_LEN - 1])
    {
        *rate = from_table as i32;
    }
    rates_q5.map(|rate| silk_smulbb(mu_q20, rate))
}

/// Values that are the same for all states of one coefficient.
struct Coefficient<'a> {
    in_q10: i32,
    pred_coef_q8: i32,
    w_q5: i32,
    inv_quant_step_size_q6: i32,
    /// Output level of each residual index, at position index + 10.
    levels: &'a [i32; NLSF_QUANT_LEVELS],
    /// Rate cost of each residual index, at position index + 10.
    cost: &'a [i32; NLSF_QUANT_LEVELS],
}

/// The two quantisation candidates of one state for one coefficient.
struct Candidates {
    /// Lower residual index, -10..=9. The upper candidate has index `k + 1`.
    k: i32,
    out0_q10: i32,
    out1_q10: i32,
    rd0_q25: i32,
    rd1_q25: i32,
}

/// Quantise one coefficient from one state with previous output
/// `prev_out_q10` (16-bit range) and rate-distortion value `rd_q25`.
#[inline(always)]
fn candidates(prev_out_q10: i32, rd_q25: i32, c: &Coefficient) -> Candidates {
    let pred_q10 = silk_smulbb(c.pred_coef_q8, prev_out_q10) >> 8;
    let res_q10 = c.in_q10 - pred_q10;
    let k = (silk_smulbb(c.inv_quant_step_size_q6, res_q10) >> 16).clamp(
        -NLSF_QUANT_MAX_AMPLITUDE_EXT,
        NLSF_QUANT_MAX_AMPLITUDE_EXT - 1,
    );
    let slot = (k + NLSF_QUANT_MAX_AMPLITUDE_EXT) as usize;
    let level0_q10 = c.levels[slot];
    let level1_q10 = c.levels[slot + 1];
    // The quantisation error is the input minus the output, which equals
    // the residual minus the level.
    let diff0_q10 = res_q10 - level0_q10;
    let diff1_q10 = res_q10 - level1_q10;
    Candidates {
        k,
        out0_q10: level0_q10 + pred_q10,
        out1_q10: level1_q10 + pred_q10,
        rd0_q25: silk_mla(rd_q25, silk_smulbb(diff0_q10, diff0_q10), c.w_q5)
            .wrapping_add(c.cost[slot]),
        rd1_q25: silk_mla(rd_q25, silk_smulbb(diff1_q10, diff1_q10), c.w_q5)
            .wrapping_add(c.cost[slot + 1]),
    }
}

/// The arguments of the search that `silk_nlsf_encode` prepares.
///
/// - `rate_cost[rate_row[i]]` is the table from `silk_nlsf_rate_cost` for
///   coefficient `i`.
/// - `levels` is the table from `silk_nlsf_quant_levels`.
pub(crate) struct NlsfQuantInput<'a> {
    pub x_q10: &'a [i16; MAX_LPC_ORDER],
    pub w_q5: &'a [i16; MAX_LPC_ORDER],
    pub pred_coef_q8: &'a [u8; MAX_LPC_ORDER],
    pub rate_cost: &'a [[i32; NLSF_QUANT_LEVELS]],
    pub rate_row: &'a [u8; MAX_LPC_ORDER],
    pub levels: &'a [i32; NLSF_QUANT_LEVELS],
    pub inv_quant_step_size_q6: i16,
    pub order: usize,
}

impl NlsfQuantInput<'_> {
    #[inline(always)]
    fn coefficient(&self, i: usize) -> Coefficient<'_> {
        Coefficient {
            in_q10: self.x_q10[i] as i32,
            pred_coef_q8: self.pred_coef_q8[i] as i32,
            w_q5: self.w_q5[i] as i32,
            inv_quant_step_size_q6: self.inv_quant_step_size_q6 as i32,
            levels: self.levels,
            cost: &self.rate_cost[self.rate_row[i] as usize],
        }
    }
}

/// Position and value of the lowest of the eight final rate-distortion
/// values. The first one wins a tie.
#[inline(always)]
fn lowest(rd_q25: &[i32; 2 * N_STATES]) -> (usize, i32) {
    let mut best = 0usize;
    let mut min_q25 = i32::MAX;
    for (j, &rd) in rd_q25.iter().enumerate() {
        if min_q25 > rd {
            min_q25 = rd;
            best = j;
        }
    }
    (best, min_q25)
}

/// The search as libopus writes it. `silk_nlsf_del_dec_quant_group` gives
/// the same result faster and uses this version for the input it does not
/// cover.
///
/// Returns the rate-distortion value (Q25) of the chosen path and writes its
/// `order` residual indices to `indices`.
pub(crate) fn silk_nlsf_del_dec_quant_reference(indices: &mut [i8], input: &NlsfQuantInput) -> i32 {
    let order = input.order;
    assert!(order <= MAX_LPC_ORDER);

    let mut n_states: usize = 1;
    let mut ind_sort = [0usize; N_STATES];
    let mut ind = [[0i8; MAX_LPC_ORDER]; N_STATES];
    let mut prev_out_q10 = [0i16; 2 * N_STATES];
    let mut rd_q25 = [0i32; 2 * N_STATES];
    let mut rd_min_q25 = [0i32; N_STATES];
    let mut rd_max_q25 = [0i32; N_STATES];

    for i in (0..order).rev() {
        let coef = input.coefficient(i);
        for j in 0..n_states {
            let c = candidates(prev_out_q10[j] as i32, rd_q25[j], &coef);
            ind[j][i] = c.k as i8;
            prev_out_q10[j] = c.out0_q10 as i16;
            prev_out_q10[j + n_states] = c.out1_q10 as i16;
            rd_q25[j] = c.rd0_q25;
            rd_q25[j + n_states] = c.rd1_q25;
        }

        if n_states <= N_STATES / 2 {
            // Double the number of states.
            for j in 0..n_states {
                ind[j + n_states][i] = ind[j][i] + 1;
            }
            n_states <<= 1;
            for j in n_states..N_STATES {
                ind[j][i] = ind[j - n_states][i];
            }
        } else {
            // Order the two candidates of each state: the better one stays
            // in the place of the state.
            for j in 0..N_STATES {
                if rd_q25[j] > rd_q25[j + N_STATES] {
                    rd_max_q25[j] = rd_q25[j];
                    rd_min_q25[j] = rd_q25[j + N_STATES];
                    rd_q25[j] = rd_min_q25[j];
                    rd_q25[j + N_STATES] = rd_max_q25[j];
                    prev_out_q10.swap(j, j + N_STATES);
                    ind_sort[j] = j + N_STATES;
                } else {
                    rd_min_q25[j] = rd_q25[j];
                    rd_max_q25[j] = rd_q25[j + N_STATES];
                    ind_sort[j] = j;
                }
            }
            // While the best of the worse candidates beats the worst of the
            // better ones, it takes that one's place.
            loop {
                let mut min_max_q25 = i32::MAX;
                let mut max_min_q25 = 0;
                let mut ind_min_max = 0;
                let mut ind_max_min = 0;
                for j in 0..N_STATES {
                    if min_max_q25 > rd_max_q25[j] {
                        min_max_q25 = rd_max_q25[j];
                        ind_min_max = j;
                    }
                    if max_min_q25 < rd_min_q25[j] {
                        max_min_q25 = rd_min_q25[j];
                        ind_max_min = j;
                    }
                }
                if min_max_q25 >= max_min_q25 {
                    break;
                }
                ind_sort[ind_max_min] = ind_sort[ind_min_max] ^ N_STATES;
                rd_q25[ind_max_min] = rd_q25[ind_min_max + N_STATES];
                prev_out_q10[ind_max_min] = prev_out_q10[ind_min_max + N_STATES];
                rd_min_q25[ind_max_min] = 0;
                rd_max_q25[ind_min_max] = i32::MAX;
                ind[ind_max_min] = ind[ind_min_max];
            }
            for j in 0..N_STATES {
                ind[j][i] += (ind_sort[j] >> NLSF_QUANT_DEL_DEC_STATES_LOG2) as i8;
            }
        }
    }

    let (best, min_q25) = lowest(&rd_q25);
    indices[..order].copy_from_slice(&ind[best & (N_STATES - 1)][..order]);
    indices[0] += (best >> NLSF_QUANT_DEL_DEC_STATES_LOG2) as i8;
    min_q25
}

// ---------------------------------------------------------------------------
// Fast version: one candidate packed into a 64-bit key
// ---------------------------------------------------------------------------
//
// bits 63-32  rate-distortion value (Q25, signed)
// bits 31-30  place: the number of the state the candidate was made from
// bits 23-16  residual index plus 10 (0..=20)
// bits 15-0   output (Q10), 16 bits as the reference version stores it
//
// Comparing two keys as signed 64-bit numbers compares the rate-distortion
// values first. Candidates with equal values are ordered by place, and the
// two candidates of one state by their residual index. This is the order in
// which the reference version looks at the candidates, so the smallest key
// is the candidate the reference version finds first.

const KEY_PLACE_SHIFT: u32 = 30;
const KEY_SLOT_SHIFT: u32 = 16;
/// Inverts the place bits. With it the largest key among equal
/// rate-distortion values belongs to the lowest place.
const KEY_FLIP_PLACE: i64 = 3 << KEY_PLACE_SHIFT;

#[inline(always)]
fn key(rd_q25: i32, place: usize, slot: usize, out_q10: i32) -> i64 {
    let low =
        (place as u32) << KEY_PLACE_SHIFT | (slot as u32) << KEY_SLOT_SHIFT | out_q10 as u16 as u32;
    (rd_q25 as i64) << 32 | low as i64
}

#[inline(always)]
fn key_rd_q25(key: i64) -> i32 {
    (key >> 32) as i32
}

#[inline(always)]
fn key_place(key: i64) -> usize {
    (key >> KEY_PLACE_SHIFT) as usize & (N_STATES - 1)
}

/// Residual index plus 10.
#[inline(always)]
fn key_slot(key: i64) -> u8 {
    (key >> KEY_SLOT_SHIFT) as u8
}

#[inline(always)]
fn key_out_q10(key: i64) -> i32 {
    key as i16 as i32
}

/// Both candidates of the state in `place` for one coefficient: the better
/// one first. `state` is the key of the candidate the state continues from.
#[inline(always)]
fn ordered_candidates(place: usize, state: i64, c: &Coefficient) -> (i64, i64) {
    let both = candidates(key_out_q10(state), key_rd_q25(state), c);
    let slot = (both.k + NLSF_QUANT_MAX_AMPLITUDE_EXT) as usize;
    let lower = key(both.rd0_q25, place, slot, both.out0_q10);
    let upper = key(both.rd1_q25, place, slot + 1, both.out1_q10);
    (lower.min(upper), lower.max(upper))
}

/// The smallest and the second smallest of four keys. No two keys are equal.
#[inline(always)]
fn two_smallest(k: &[i64; N_STATES]) -> (i64, i64) {
    let (low01, high01) = (k[0].min(k[1]), k[0].max(k[1]));
    let (low23, high23) = (k[2].min(k[3]), k[2].max(k[3]));
    // The second smallest is the larger of the two pair minima, or the other
    // key of the pair that holds the smallest.
    let other = select(low01 < low23, high01, high23);
    (low01.min(low23), low01.max(low23).min(other))
}

/// The largest and the second largest of four keys. No two keys are equal.
#[inline(always)]
fn two_largest(k: &[i64; N_STATES]) -> (i64, i64) {
    let (low01, high01) = (k[0].min(k[1]), k[0].max(k[1]));
    let (low23, high23) = (k[2].min(k[3]), k[2].max(k[3]));
    let other = select(high01 > high23, low01, low23);
    (high01.max(high23), high01.min(high23).max(other))
}

/// Index paths of the four places, one byte per coefficient (the residual
/// index plus 10). `paths[0][j]` holds coefficients 0 to 7 of place `j` and
/// `paths[1][j]` coefficients 8 to 15. Every access is one whole word, so a
/// load always reads exactly what one store wrote.
type Paths = [[u64; N_STATES]; 2];

/// Prune eight candidates to four, with the result of the reference version:
/// `better[j]` and `worse[j]` are the two candidates of state `j`. Returns
/// the candidate that ends up in each place. `paths` are moved along.
///
/// The reference version starts with the better candidate of every state.
/// Then, as long as the best of the worse candidates that has not moved has
/// a lower rate-distortion value than the worst candidate that is still in
/// its own place, the first replaces the second.
///
/// When no rate-distortion value is negative, this happens at most twice.
/// The reason: a state whose worse candidate moves has a better candidate
/// with a value that is lower still, so that state is not replaced later,
/// and a state that was replaced has no candidate left to give. Each
/// replacement therefore uses up two of the four states. The pairs are the
/// smallest key of `worse` with the largest of `better`, then the second
/// smallest with the second largest.
///
/// The selections are done without a branch, because their outcome is hard
/// to predict.
#[inline(always)]
fn prune(better: &[i64; N_STATES], worse: &[i64; N_STATES], paths: &mut Paths) -> [i64; N_STATES] {
    let (move1, move2) = two_smallest(worse);
    let (leave1, leave2) = two_largest(&better.map(|key| key ^ KEY_FLIP_PLACE));
    let replace1 = key_rd_q25(move1) < key_rd_q25(leave1);
    let replace2 = replace1 & (key_rd_q25(move2) < key_rd_q25(leave2));
    let to1 = key_place(leave1 ^ KEY_FLIP_PLACE);
    let to2 = key_place(leave2 ^ KEY_FLIP_PLACE);
    // Without a replacement the target is 4 or more: it matches no place.
    let target1 = to1 | (!replace1 as usize) << NLSF_QUANT_DEL_DEC_STATES_LOG2;
    let target2 = to2 | (!replace2 as usize) << NLSF_QUANT_DEL_DEC_STATES_LOG2;
    let mut survivors = [0i64; N_STATES];
    for j in 0..N_STATES {
        let stay_or_second = select(target2 == j, move2, better[j]);
        survivors[j] = select(target1 == j, move1, stay_or_second);
    }
    // Without a replacement a path is copied onto itself.
    let from1 = select(replace1, key_place(move1), to1);
    let from2 = select(replace2, key_place(move2), to2);
    for half in paths.iter_mut() {
        half[to1] = half[from1];
        half[to2] = half[from2];
    }
    survivors
}

/// One search of a group after its first coefficients.
struct Lane {
    /// `state[j]` is the candidate in place `j`.
    state: [i64; N_STATES],
    /// The worse candidate of each state for the last coefficient done.
    worse: [i64; N_STATES],
    /// Index paths. Coefficients that are not done yet have a zero byte.
    paths: Paths,
    /// A rate-distortion value was negative: the result comes from the
    /// reference version.
    handed_over: bool,
}

/// `K` searches side by side: search `l` reads `inputs[l]` and writes its
/// residual indices to `indices[l][..order]`. Returns the rate-distortion
/// value (Q25) of each chosen path. All inputs have the same `order`. Each
/// result is that of `silk_nlsf_del_dec_quant_reference` for its input.
///
/// One search is a chain of dependent steps from coefficient to coefficient:
/// the candidates of a coefficient need the survivors of the one before. The
/// searches of different inputs do not depend on each other. Each coefficient
/// is therefore done for all `K` searches before the next one, so the
/// processor works on `K` chains at the same time.
pub(crate) fn silk_nlsf_del_dec_quant_group<const K: usize>(
    indices: &mut [[i8; MAX_LPC_ORDER]; K],
    inputs: &[NlsfQuantInput; K],
) -> [i32; K] {
    let mut result = [0i32; K];
    let Some(first) = inputs.first() else {
        return result;
    };
    let order = first.order;
    assert!(order <= MAX_LPC_ORDER);
    assert!(inputs.iter().all(|input| input.order == order));

    // Number of coefficients that are left after the first part below. It
    // is the same for every search, because it depends only on `order`.
    let mut left = order;
    let mut lanes: [Lane; K] = core::array::from_fn(|l| {
        let input = &inputs[l];
        // Index path of each state. Entry `i` is the index of coefficient `i`.
        let mut ind = [[0i8; MAX_LPC_ORDER]; N_STATES];
        // Entries 0..4 belong to the states. Entries 4..8 hold the second
        // candidate of each state.
        let mut prev_out_q10 = [0i16; 2 * N_STATES];
        let mut rd_q25 = [0i32; 2 * N_STATES];

        // The first coefficients: every state splits into two, until there
        // are four states. This part is the reference code unchanged.
        let mut n_states: usize = 1;
        let mut i = order;
        while i > 0 && n_states <= N_STATES / 2 {
            i -= 1;
            let coef = input.coefficient(i);
            for j in 0..n_states {
                let c = candidates(prev_out_q10[j] as i32, rd_q25[j], &coef);
                ind[j][i] = c.k as i8;
                prev_out_q10[j] = c.out0_q10 as i16;
                prev_out_q10[j + n_states] = c.out1_q10 as i16;
                rd_q25[j] = c.rd0_q25;
                rd_q25[j + n_states] = c.rd1_q25;
            }
            for j in 0..n_states {
                ind[j + n_states][i] = ind[j][i] + 1;
            }
            n_states <<= 1;
            for j in n_states..N_STATES {
                ind[j][i] = ind[j - n_states][i];
            }
        }
        left = i;

        // With fewer than three coefficients there is nothing to prune: the
        // eight values in `rd_q25` are the final ones. They go into `state`
        // and `worse` as they are, which is where the end of this function
        // reads them.
        let mut paths: Paths = [[0; N_STATES]; 2];
        for j in 0..N_STATES {
            let mut bytes = [0u8; MAX_LPC_ORDER];
            for (byte, &index) in bytes[i..order].iter_mut().zip(&ind[j][i..order]) {
                *byte = (index as i32 + NLSF_QUANT_MAX_AMPLITUDE_EXT) as u8;
            }
            paths[0][j] = u64::from_le_bytes(*bytes.first_chunk().unwrap());
            paths[1][j] = u64::from_le_bytes(*bytes.last_chunk().unwrap());
        }
        Lane {
            state: core::array::from_fn(|j| key(rd_q25[j], j, 0, prev_out_q10[j] as i32)),
            worse: core::array::from_fn(|j| key(rd_q25[j + N_STATES], j, 0, 0)),
            paths,
            handed_over: false,
        }
    });

    // The other coefficients: four states give eight candidates, and the four
    // with the lowest rate-distortion value survive.
    let mut i = left;
    while i > 0 {
        i -= 1;
        for (lane, input) in lanes.iter_mut().zip(inputs) {
            let coef = input.coefficient(i);

            let mut better = [0i64; N_STATES];
            for j in 0..N_STATES {
                (better[j], lane.worse[j]) = ordered_candidates(j, lane.state[j], &coef);
            }
            // `prune` needs rate-distortion values that are not negative. A
            // negative one can only come from a sum that overflowed, which
            // valid encoder input does not produce. The sign bit of a key is
            // the sign of its value. Such a search is done again by the
            // reference version below; until then it goes on with values
            // that mean nothing.
            //
            // These are two tests and not one over all four keys on purpose:
            // with a single test the compiler merges the four candidate
            // computations into vector instructions. Each state has to wait
            // for its own result, and the moves into vector registers and
            // back make that wait longer (measured: 10 % more time for the
            // whole search).
            if (better[0] | better[1]) < 0 || (better[2] | better[3]) < 0 {
                lane.handed_over = true;
            }
            lane.state = prune(&better, &lane.worse, &mut lane.paths);

            // The paths were moved without the index of this coefficient.
            let half = &mut lane.paths[i / 8];
            let shift = 8 * (i % 8);
            for j in 0..N_STATES {
                half[j] |= (key_slot(lane.state[j]) as u64) << shift;
            }
        }
    }

    for (l, lane) in lanes.iter().enumerate() {
        if lane.handed_over {
            result[l] = silk_nlsf_del_dec_quant_reference(&mut indices[l], &inputs[l]);
            continue;
        }
        let mut rd_q25 = [0i32; 2 * N_STATES];
        for j in 0..N_STATES {
            rd_q25[j] = key_rd_q25(lane.state[j]);
            rd_q25[j + N_STATES] = key_rd_q25(lane.worse[j]);
        }
        let (best, min_q25) = lowest(&rd_q25);
        let place = best & (N_STATES - 1);
        let path = [
            lane.paths[0][place].to_le_bytes(),
            lane.paths[1][place].to_le_bytes(),
        ];
        for (index, &slot) in indices[l][..order].iter_mut().zip(path.as_flattened()) {
            *index = (slot as i32 - NLSF_QUANT_MAX_AMPLITUDE_EXT) as i8;
        }
        if order > 0 {
            indices[l][0] += (best >> NLSF_QUANT_DEL_DEC_STATES_LOG2) as i8;
        }
        result[l] = min_q25;
    }
    result
}
