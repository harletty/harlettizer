// SPDX-License-Identifier: GPL-3.0-or-later
//
// Carries material ported from FFmpeg, which is licensed under the GNU Lesser
// General Public License, version 2.1 or later, and is used here under the
// GPL-3.0-or-later of this project as that licence permits:
//   libavcodec/mlpdsp.c — Copyright (c) 2007-2008 Ian Caulfield, 2009 Ramiro Polla
// What was taken and what was changed is recorded in docs/provenance.md.

//! The format's prediction filter, and choosing one.
//!
//! # The arithmetic is the contract
//!
//! A lossless predictor is only lossless if the encoder and the decoder make
//! *exactly* the same guess. The shift must follow the complete integer
//! sum. The decoder computes, per sample:
//!
//! ```text
//! accum    = Σ a[k]·signal[k] + Σ b[j]·residual[j]      (64-bit)
//! accum  >>= shift                                      (arithmetic)
//! sample   = accum + residual
//! ```
//!
//! and then pushes `sample` onto the signal history and `sample - accum` — the
//! residual — onto the residual history. This module subtracts that same
//! prediction. With at most eight 16-bit taps and 32-bit history values,
//! even the sum of absolute products fits in i64. The products can be
//! added in any order before the shift. [`lpc`](crate::lpc) uses floating
//! point to choose the coefficients. The prediction itself is exact.
//!
//! # Two filters, one shift
//!
//! The `a` taps predict the next sample from past samples; the `b` taps
//! predict it from past prediction errors. Together they are an ARMA
//! predictor, and its error filter is `(1 − A)/(1 + B)`: the first filter
//! places zeroes, the second places poles. Poles are what let a sharp
//! resonance be cancelled by coefficients coarse enough to fit in the fields
//! the format provides — which is why a pure tone, which an eight-tap
//! all-zero filter handles badly, is what the second filter is for.
//!
//! Both use **the same shift**, and it is the first filter's: the decoder
//! reads a shift for each and uses only one. So the second filter's precision
//! is not its own to choose.
//!
//! **The second filter is a fixed design, not a fit.** Fitting `B` to the
//! residuals the first filter leaves finds nothing: after an eight-tap fit
//! what is left is the quantisation error of the coefficients, which is white,
//! and no model of past residuals predicts white noise. What `B` is good for
//! is a pair of poles that lifts the steep low-pass roll-off programme audio
//! has, which the first filter's zeros model badly — so [`SECOND_FILTERS`]
//! holds four designs, [`pick_second`] chooses between them once a restart
//! interval by coding in each of them the interval it is *about to meet*, and
//! the block fits its first filter to what the chosen one leaves. FFmpeg's
//! encoder does not use this filter at all.
//!
//! # The history crosses blocks, and stops at a restart
//!
//! Within a restart interval a decoder carries the last eight reconstructed
//! samples and the last four residuals across blocks and across access units,
//! whatever the orders were, and this encoder carries both for the same
//! reason. A **restart header wipes them**, along with the coefficients and
//! the orders — which is what makes a restart a point a decoder can join the
//! stream at, and would be pointless otherwise.
//!
//! That last sentence was wrong here for a while, and it cost a stream that
//! FFmpeg's decoder reconstructed exactly and `truehdd` did not: FFmpeg leaves
//! its state buffers alone across a restart, so an encoder that carried its
//! history over agreed with it and with nothing else. See
//! [`crate::encoder`].

use crate::huffman;
use crate::lanes::{self, LANES, Runs};
use crate::lpc::{self, MAX_ORDER};

/// The last samples a filter predicts from, most recent first.
pub type History = [i32; MAX_ORDER];

/// How many past samples the fit is allowed to look at.
///
/// The filter only ever *applies* to the block in hand, but choosing it from
/// forty-eight samples is choosing it from very little: an eight-tap fit has
/// eight unknowns, and a resonator's predictor is sensitive to the estimate in
/// a way that shows up directly in the residual. Measured on a pure tone, a
/// fit over the block alone left 13.4 bits a sample where the coefficient
/// precision alone should have allowed far fewer.
///
/// Past samples only. Looking forward would mean buffering, and the encoder
/// writes each unit as it arrives. Two hundred and fifty-six was where the
/// gain stopped while the fit was made on a pure tone; measured again over
/// the fixture set once the encoder held whole intervals, five hundred and
/// twelve is 0.26 to 0.40 % smaller on every programme fixture and neutral on
/// the synthetic ones, a thousand and twenty-four a little better still on
/// a fold-free programme and a little worse on one carrying folds, and four
/// thousand clearly worse on both.
pub const FIT_CONTEXT: usize = 512;

/// The most taps the second filter carries.
pub const MAX_IIR_ORDER: usize = 4;

/// One filter's taps, as the stream carries them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Taps {
    pub order: usize,
    pub coefficients: [i32; MAX_ORDER],
    /// Width of each coefficient in the stream. One to sixteen.
    pub coeff_bits: u32,
    /// How far each coefficient is shifted up after being read.
    pub coeff_shift: u32,
    /// A history to install in the decoder along with the taps. Only the
    /// second filter may carry one — both decoders refuse it on the first —
    /// and it is what lets a second filter start cleanly: its taps run over
    /// past *residuals*, and the residuals the decoder holds were made by
    /// whatever filter came before, which with poles near the unit circle
    /// poisons a whole block. A shipped stream sends one with every second
    /// filter it starts.
    pub state: Option<FilterState>,
}

/// A filter history as the stream carries it: `order` values, most recent
/// first, each written in `bits` and shifted up by `shift` when read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FilterState {
    pub values: [i32; MAX_ORDER],
    pub bits: u32,
    pub shift: u32,
}

/// The most bits one state value can be written in: the field is four bits.
const MAX_STATE_BITS: u32 = 15;

impl Taps {
    /// The bits these taps cost to describe.
    ///
    /// A closed form standing in for writing them into a
    /// [`BitCounter`](hz_core::bits::BitCounter), because this is called once
    /// per candidate per block and the counter walks every field. The two are
    /// held to agree by `the_closed_form_agrees_with_the_counter` below; a
    /// closed form nothing checks is a number that drifts from the writer.
    pub(crate) fn cost_bits(&self) -> usize {
        if self.order == 0 {
            4
        } else {
            // order, shift, coeff_bits, coeff_shift, the coefficients, and the
            // bit that says whether a state block follows — then the block.
            4 + 4
                + 5
                + 3
                + self.order * self.coeff_bits as usize
                + 1
                + self
                    .state
                    .map_or(0, |state| 4 + 4 + self.order * state.bits as usize)
        }
    }

    /// Whether these are the same taps: what a decoder keeps between blocks,
    /// which a history to install is not part of.
    #[inline]
    pub fn same_taps(&self, other: &Taps) -> bool {
        // Every place looked at, those past the order for nothing: a slice of
        // no fixed length is compared by a call, and this is asked of every
        // path for every candidate.
        let mut different = 0;
        for (k, (a, b)) in self
            .coefficients
            .iter()
            .zip(&other.coefficients)
            .enumerate()
        {
            different |= if k < self.order { a ^ b } else { 0 };
        }
        self.order == other.order
            && different == 0
            && self.coeff_bits == other.coeff_bits
            && self.coeff_shift == other.coeff_shift
    }
}

/// A channel's filter pair for one block, as the stream carries it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Filter {
    /// Taps over past samples.
    pub fir: Taps,
    /// Taps over past residuals.
    pub iir: Taps,
    /// How far right to shift the accumulator, shared by both. Four bits, and
    /// the format's decoders require it to be at least eight.
    pub shift: u32,
}

/// What a decoder carries between blocks: the samples it reconstructed and the
/// residuals it read, most recent first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct State {
    pub signal: [i32; MAX_ORDER],
    pub residual: [i32; MAX_IIR_ORDER],
}

impl Filter {
    /// The bits this filter costs to describe.
    pub fn cost_bits(&self) -> usize {
        self.fir.cost_bits() + self.iir.cost_bits()
    }

    /// What the decoder will predict for the next sample.
    #[inline]
    fn predict(&self, state: &State) -> i64 {
        let mut accumulator = 0i64;
        for (coefficient, past) in self.fir.coefficients[..self.fir.order]
            .iter()
            .zip(&state.signal)
        {
            accumulator += i64::from(*coefficient) * i64::from(*past);
        }
        for (coefficient, past) in self.iir.coefficients[..self.iir.order]
            .iter()
            .zip(&state.residual)
        {
            accumulator += i64::from(*coefficient) * i64::from(*past);
        }
        accumulator >> self.shift
    }
}

/// How a channel's block is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coding {
    pub filter: Filter,
    /// Which entropy codebook prices the high bits, or zero for none.
    pub codebook: u8,
    /// Low bits written raw under the codebook. The field is five bits wide.
    pub huff_lsbs: u32,
}

/// Second filters, tried as they are.
///
/// The format's second filter runs over past residuals, so the pair is a
/// pole-zero whitening filter, `(1 − A(z)) / (1 + B(z))`. Fitting `B` to the
/// residuals the first filter leaves finds nothing — after eight taps what is
/// left is white, and that was measured and closed. What `B` is good for is
/// not modelling those residuals: it is a pair of poles near Nyquist that
/// lifts the steep low-pass roll-off programme audio has, which the first
/// filter's zeros alone model badly. A shipped stream carries almost the same
/// second filter on every channel and in every block — about `[1.72, 0.77]`
/// at order two, `0.83` at order one — which says it is a fixed design there,
/// not a fit. So these are fixed here too: the first filter is fitted to what
/// each leaves, and the block picks by exact cost, as it does between orders.
/// The set is the best three of a grid measured over three fixtures: 0.19 bit
/// a sample off the residuals, where the shipped stream's own pair scored
/// 0.18 on its own.
pub(crate) const SECOND_FILTERS: [&[f64]; 4] = [&[0.83], &[1.5, 0.6], &[1.8, 0.85], &[1.72, 0.77]];

/// The most trials [`pick_second`] runs for one channel: the mode with no
/// second filter, and every design. What the narrowest pool is sized to.
#[cfg(feature = "parallel")]
pub(crate) const MOST_TRIALS: usize = 1 + SECOND_FILTERS.len();

/// How much of a channel's coded past each [`crate::encoder`] history keeps:
/// an interval or so, which is the context every filter decision in the next
/// one starts from.
pub const SECOND_CONTEXT: usize = 2048;

/// How many blocks of the interval ahead the second filter is judged on, and
/// the margin it has to win by, in hundredths — none: measured, any margin
/// left programme channels without a pair that paid.
pub(crate) const TRIAL_BLOCKS: usize = 44;
const TRIAL_MARGIN: usize = 0;

/// The design [`Effort::Fast`] tries: the shipped stream's own pair, which is
/// the one taken most often when all four are offered. Worth 0.25 % of a
/// programme at that effort over the order-two design that used to stand here.
pub(crate) const FAST_DESIGN: usize = 3;

/// How hard the encoder searches.
///
/// The difference is in the second filter's decision. At every restart,
/// `Full` codes each channel's recent past again in every mode and keeps the
/// cheapest; `Fast` tries only the design that pays most often, and only at
/// every other restart. Measured on the fixtures, `Fast` gives up 0.1 to
/// 0.2 % of a programme stream and half a per cent of a synthetic one, for
/// about half the encoding time.
///
/// `Thorough` decides the second filter as `Full` does, and then chooses each
/// channel's filters over the whole interval at once rather than a block at a
/// time — see [`crate::paths`], which says what that buys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    #[default]
    Full,
    Fast,
    Thorough,
}

/// Which second filter a channel should carry through the coming interval,
/// judged on the interval just coded — by coding it again.
///
/// A second filter is a design that stays on for as long as the signal keeps
/// its roll-off, so it is decided where the matrices are, once per restart
/// interval, and not block by block: a block-by-block search never entered
/// it on a quiet channel, where its whole description is a third of a block
/// and its gain a few bits, and when made to it churned between designs
/// instead. No model of the residuals' width will do as the judge, either
/// way: a flat fit's width promised gains on quiet channels that coding them
/// turned into losses, and a windowed fit's found a twelfth of what a
/// programme channel actually saves. So the judge is the block search itself,
/// with its exact costs, run over the last blocks of the channel's past in
/// every mode — and the cheapest mode wins by a margin, or none does. Returns
/// an index into the designs, or `None` for no second filter.
///
/// `restart` counts the restarts so far, and `current` is what the channel
/// carries now: at [`Effort::Fast`] only one design is tried, and only at
/// every other restart, the current one being kept in between.
pub fn pick_second(
    history: &[i32],
    current: Option<usize>,
    effort: Effort,
    restart: u64,
) -> Option<usize> {
    let candidates = match second_trials(history.len(), current, effort, restart) {
        Ok(candidates) => candidates,
        Err(answer) => return answer,
    };
    // The five trials are independent — each codes the same history in one
    // mode — and there are only twelve channels to spread over thirty-two
    // threads, so this is where the rest of the machine gets used. Reduced in
    // candidate order afterwards, with the same strict `<`, so the answer is
    // the one the sequential loop gives.
    #[cfg(feature = "parallel")]
    let costs: Vec<usize> = {
        use rayon::prelude::*;
        std::iter::once(None)
            .chain(candidates.iter().map(|index| Some(*index)))
            .collect::<Vec<_>>()
            .par_iter()
            .map(|mode| trial(history, *mode))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let costs: Vec<usize> = std::iter::once(None)
        .chain(candidates.iter().map(|index| Some(*index)))
        .map(|mode| trial(history, mode))
        .collect();
    cheapest_second(candidates, &costs)
}

/// As [`pick_second`] with every design to try, one trial after another on
/// this thread.
#[cfg(feature = "parallel")]
pub(crate) fn pick_second_here(history: &[i32]) -> Option<usize> {
    let candidates = second_trials(history.len(), None, Effort::Full, 0).ok()?;
    let costs: Vec<usize> = std::iter::once(None)
        .chain(candidates.iter().map(|index| Some(*index)))
        .map(|mode| trial(history, mode))
        .collect();
    cheapest_second(candidates, &costs)
}

/// The designs [`pick_second`] codes a history of `len` samples in, after the
/// mode with no second filter — or, where it codes nothing, its answer.
///
/// Apart so that a caller with several channels to decide can run every
/// channel's trials as one list, rather than a channel's at a time: see
/// `Encoder::decide_second_filters`.
pub(crate) fn second_trials(
    len: usize,
    current: Option<usize>,
    effort: Effort,
    restart: u64,
) -> Result<&'static [usize], Option<usize>> {
    if len < TRIAL_BLOCKS * TRIAL_SIZE + FIT_CONTEXT {
        return Err(None);
    }
    match effort {
        Effort::Full | Effort::Thorough => Ok(&[0, 1, 2, 3]),
        Effort::Fast if restart % 2 == 1 => Err(current),
        Effort::Fast => Ok(&[FAST_DESIGN]),
    }
}

/// Which of [`second_trials`]' designs the trials chose: `costs[0]` is the
/// mode with no second filter and `costs[1..]` the designs in their order, and
/// a design has to beat everything before it by the margin.
pub(crate) fn cheapest_second(candidates: &[usize], costs: &[usize]) -> Option<usize> {
    let mut best = None;
    let mut best_cost = costs[0];
    for (&index, &cost) in candidates.iter().zip(&costs[1..]) {
        if cost
            + if TRIAL_MARGIN == 0 {
                0
            } else {
                cost / TRIAL_MARGIN
            }
            < best_cost
        {
            best_cost = cost;
            best = Some(index);
        }
    }
    best
}

// Unpacked side information. Ten reserved low bits, followed
// by rank (5), width (5), Huffman book (2), shift (4), mode (3), valid.
#[cfg(hz_gpu)]
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct Pick {
    pub(crate) q: [i16; 8],
    pub(crate) input: [i32; 2],
    pub(crate) token: u32,
    pub trial: u32,
}
#[cfg(hz_gpu)]
const _: () = assert!(TRIAL_MARGIN == 0);

#[cfg(hz_gpu)]
impl Pick {
    pub(crate) fn mode(&self) -> Option<usize> {
        let mode = ((self.token >> 26) & 7) as usize;
        (self.token & (1 << 29) != 0 && mode <= 4).then_some(mode)
    }

    // For packed results only the side information is needed. The GPU already
    // propagated the winning residuals and checked the next IIR boundary.
    #[cfg(hz_gpu)]
    pub(crate) fn parameters(&self, second: Option<usize>, held: Filter) -> Coding {
        assert_eq!(self.mode(), Some(second.map_or(0, |m| m + 1)));
        let rank = ((self.token >> 10) & 31) as usize;
        let shift = (self.token >> 22) & 15;
        let filter = match rank {
            0 => Filter::default(),
            1 => {
                assert_eq!(held.shift, shift);
                held
            }
            _ => {
                let taps = second.map(|i| SECOND_FILTERS[i]).unwrap_or(&[]);
                assert!(rank / 2 + taps.len() <= MAX_ORDER && shift >= 8);
                let mut f = Filter {
                    fir: describe(&self.q.map(i32::from), rank / 2),
                    shift,
                    ..Filter::default()
                };
                if !taps.is_empty() {
                    let mut q = [0; MAX_ORDER];
                    for (dst, t) in q.iter_mut().zip(taps) {
                        *dst = (t * f64::from(1u32 << shift)).round() as i32;
                    }
                    f.iir = describe(&q, taps.len());
                    if rank & 1 != 0 {
                        let mut raw = [0; MAX_IIR_ORDER];
                        raw[..2].copy_from_slice(&self.input);
                        f.iir.state = Some(install(&raw, taps.len()));
                    }
                }
                f
            }
        };
        Coding {
            filter,
            codebook: ((self.token >> 20) & 3) as u8,
            huff_lsbs: (self.token >> 15) & 31,
        }
    }
}

/// What the last blocks of `history` cost coded in one mode, as the block
/// search codes them: each from the state the one before left, the filter
/// kept between them.
pub(crate) fn trial(history: &[i32], second: Option<usize>) -> usize {
    let block = TRIAL_SIZE;
    // Arrays rather than a vector per block: this runs over forty-odd blocks
    // per channel per restart, in every mode.
    let residuals = &mut [0i32; TRIAL_SIZE];
    let mut carried = [0i32; MAX_IIR_ORDER];
    let mut carried_len = 0usize;
    let mut in_force = Filter::default();
    let mut total = 0usize;
    let mut at = history.len() - TRIAL_BLOCKS * block;
    // A silent channel from rest always keeps the plain coding.
    if history[at - FIT_CONTEXT..].iter().all(|&s| s == 0) {
        return TRIAL_BLOCKS * Filter::default().cost_bits();
    }
    let mut windows = [[0.0; FIT_WINDOW]; GROUP];
    let mut runs = Runs::new();
    for index in 0..TRIAL_BLOCKS {
        let prepared = second.map(|design| {
            if index % GROUP == 0 {
                trial_windows(
                    &history[at - FIT_CONTEXT..],
                    SECOND_FILTERS[design],
                    &mut windows,
                );
            }
            &windows[index % GROUP][..]
        });
        let state = state_from(&history[..at], &carried[..carried_len]);
        let (coding, cost) = choose_prepared(
            second,
            &history[..at],
            state,
            &history[at..at + block],
            residuals,
            &in_force,
            None,
            prepared,
            &mut runs,
        );
        total = total.saturating_add(cost);
        in_force = Filter {
            iir: Taps {
                state: None,
                ..coding.filter.iir
            },
            ..coding.filter
        };
        let tail = residuals.len().saturating_sub(MAX_IIR_ORDER);
        carried_len = residuals.len() - tail;
        carried[..carried_len].copy_from_slice(&residuals[tail..]);
        at += block;
    }
    total
}

pub(crate) const TRIAL_SIZE: usize = crate::format::BASE_FRAME_SIZE;
const FIT_WINDOW: usize = FIT_CONTEXT + TRIAL_SIZE;
const GROUP: usize = 4;
const _: () = assert!(TRIAL_BLOCKS % GROUP == 0);

/// Each trial window starts its prefilter from rest, independently of
/// earlier decisions. Interleave four recurrences to hide the latency of
/// the feedback, keeping the same subtraction order within each window.
fn trial_windows(samples: &[i32], taps: &[f64], out: &mut [[f64; FIT_WINDOW]; GROUP]) {
    let samples = &samples[..FIT_WINDOW + (GROUP - 1) * TRIAL_SIZE];
    let mut prev = [0.0; GROUP];
    let mut older = [0.0; GROUP];
    let (a, b) = match *taps {
        [a] => (a, None),
        [a, b] => (a, Some(b)),
        _ => unreachable!("trial designs have one or two feedback taps"),
    };
    for i in 0..FIT_WINDOW {
        for j in 0..GROUP {
            let x = f64::from(samples[i + j * TRIAL_SIZE]);
            let mut y = x - a * prev[j];
            if let Some(b) = b {
                y -= b * older[j];
            }
            older[j] = prev[j];
            prev[j] = y;
            out[j][i] = y;
        }
    }
}

/// Sliding fits for one interval of a channel. Only the prefilter
/// depends solely on the input. Coding and residual history still
/// advance one block at a time.
pub(crate) struct FitWindows {
    windows: [[f64; FIT_WINDOW]; GROUP],
    next: usize,
}

impl FitWindows {
    pub(crate) fn new() -> Self {
        Self {
            windows: [[0.0; FIT_WINDOW]; GROUP],
            next: GROUP,
        }
    }

    /// Called in order after the split restart unit. Leave short
    /// contexts, other frame sizes and incomplete groups to choose_prepared.
    pub(crate) fn take(
        &mut self,
        second: Option<usize>,
        context: &[i32],
        remaining: &[i32],
        width: usize,
    ) -> Option<&[f64]> {
        let design = second?;
        if self.next == GROUP {
            if width != TRIAL_SIZE || context.len() < FIT_CONTEXT || remaining.len() < GROUP * width
            {
                return None;
            }
            let mut input = [0; FIT_CONTEXT + GROUP * TRIAL_SIZE];
            input[..FIT_CONTEXT].copy_from_slice(&context[context.len() - FIT_CONTEXT..]);
            input[FIT_CONTEXT..].copy_from_slice(&remaining[..GROUP * width]);
            trial_windows(&input, SECOND_FILTERS[design], &mut self.windows);
            self.next = 0;
        }
        let window = &self.windows[self.next];
        self.next += 1;
        Some(window)
    }
}

/// The widest residual the uncompressed coding can carry.
///
/// A residual is written in `huff_lsbs` bits and the field holds five, but a
/// residual wider than the samples themselves means the filter made things
/// worse, and order zero is always available.
const MAX_HUFF_LSBS: u32 = 24;

/// Choose a filter for one block and write out its residuals.
///
/// Every order is tried and the residuals actually computed, rather than
/// estimated from the prediction error the fit reports. The fit's error is a
/// statistic about a windowed, real-valued model; what this coding pays for is
/// the *largest* residual in the block, because that is what sets the field
/// width every sample in it is written at. Those are different questions, and
/// on a forty-sample block they have different answers often enough to matter.
///
/// `state` is what the decoder holds coming in, and `context` is what has
/// already been encoded, in time order, most recent last, for the fit to be
/// made over. **They are two different things and a restart header separates
/// them**: it wipes the decoder's state to zero, while the signal's history is
/// still the best guide to what its next forty samples look like. Passing the
/// history as the state as well produced a stream one decoder reconstructed
/// exactly and the other did not — see [`crate::encoder`].
///
/// Returns the coding chosen and what it costs in bits, filter description
/// included. `residuals` is filled for that coding. The cost is returned
/// because the caller has a choice this function cannot see — whether to
/// rematrix this channel against another first — and comparing those needs a
/// number, not a verdict.
pub fn choose(
    context: &[i32],
    state: State,
    samples: &[i32],
    residuals: &mut [i32],
    in_force: &Filter,
) -> (Coding, usize) {
    choose_with(None, context, state, samples, residuals, in_force)
}

/// As [`choose`], with the second filter the channel carries through this
/// interval already decided — see [`pick_second`]. With one decided, every
/// candidate is a pair built on it and the block chooses only the first
/// filter; with none, no pair is offered at all.
pub fn choose_with(
    second: Option<usize>,
    context: &[i32],
    state: State,
    samples: &[i32],
    residuals: &mut [i32],
    in_force: &Filter,
) -> (Coding, usize) {
    choose_prepared(
        second,
        context,
        state,
        samples,
        residuals,
        in_force,
        None,
        None,
        &mut Runs::new(),
    )
}

/// As [`choose_with`], on a fit window already prefiltered and beside the
/// codebook and width the decoder holds, where the caller has them.
///
/// With a coding `stated`, a filter kept is also priced at it: a block that
/// keeps both says nothing, and every other candidate is charged
/// [`crate::rate::SPEAKING`] for having to. Without one — the trials of the
/// second filter, and the matrices' — codings are compared on their residuals
/// and descriptions alone, and the cost returned is that.
#[allow(clippy::too_many_arguments)]
pub(crate) fn choose_prepared(
    second: Option<usize>,
    context: &[i32],
    state: State,
    samples: &[i32],
    residuals: &mut [i32],
    in_force: &Filter,
    stated: Option<(u8, u32)>,
    prepared: Option<&[f64]>,
    runs: &mut Runs,
) -> (Coding, usize) {
    debug_assert_eq!(samples.len(), residuals.len());
    let speaking = if stated.is_some() {
        crate::rate::SPEAKING
    } else {
        0
    };
    // What a filter in force is best written in: the coding in force, which
    // says nothing, unless another saves more than saying so is charged.
    let keep = |residuals: &[i32], best: (u8, u32, usize)| {
        let (codebook, huff_lsbs, bits) = best;
        stated
            .and_then(|(book, width)| {
                cost_as_held(book, width, residuals).map(|bits| (book, width, bits))
            })
            .filter(|held| held.2 <= bits + speaking)
            .unwrap_or((codebook, huff_lsbs, bits + speaking))
    };
    let past = context;

    // Order zero: the sample is its own residual. Always available, and the
    // yardstick every filter has to beat.
    let (plain_coding, plain_bits) = plain(samples, residuals);
    let Some((codebook, huff_lsbs, bits)) = (plain_bits != usize::MAX).then_some((
        plain_coding.codebook,
        plain_coding.huff_lsbs,
        plain_bits,
    )) else {
        // Nothing can code these, which cannot happen for a 24-bit sample and
        // would be a bug rather than an input. Fall back to raw and let the
        // writer's own check catch it.
        return (
            Coding {
                filter: Filter::default(),
                codebook: huffman::NONE,
                huff_lsbs: MAX_HUFF_LSBS,
            },
            samples.len() * MAX_HUFF_LSBS as usize,
        );
    };
    // With no filter in force, this is the filter kept.
    let filtering = in_force.fir.order > 0 || in_force.iir.order > 0;
    let (codebook, huff_lsbs, bits) = if filtering {
        (codebook, huff_lsbs, bits + speaking)
    } else {
        keep(residuals, (codebook, huff_lsbs, bits))
    };
    let mut best = Coding {
        filter: Filter::default(),
        codebook,
        huff_lsbs,
    };
    let mut best_cost = bits + best.filter.cost_bits();

    // The filter already in force is free: the block can simply not mention
    // it. Nothing else here is, so a filter that keeps earning its keep is
    // compared against the alternatives on its residuals alone — which is the
    // whole reason a deep filter can pay for itself over a forty-sample block
    // when describing one afresh never could.
    //
    // It is run beside the others, unless it feeds back more taps than they
    // may, and from what the decoder holds: a history it brought with it was
    // installed when it was first written, and is not written again.
    let mut lanes = Lanes::new(state);
    let alone = best_cost <= speaking
        || (plain_bits == 0 && past.iter().rev().take(FIT_CONTEXT).all(|&x| x == 0));
    let beside = filtering && in_force.iir.order <= lanes::FEEDBACK;
    if beside {
        lanes.push(*in_force, state.residual, 0);
    }
    if !alone {
        lanes.fit(second, context, samples, in_force, prepared, runs);
    }
    lanes::each_filter(
        &lanes.filters[..lanes.len],
        &state.signal,
        &lanes.histories[..lanes.len],
        samples,
        runs,
    );
    let mut buffer = [0i32; crate::format::MAX_BLOCK];
    let candidate = &mut buffer[..samples.len()];
    if filtering {
        let extent = if beside {
            runs.copy(0, candidate);
            runs.extent(0)
        } else {
            (fill_residuals(in_force, &state, samples, candidate) <= MAX_HUFF_LSBS)
                .then(|| Extent::of(candidate))
        };
        if let Some(extent) = extent
            && let Some(entropy) = best_entropy_of(Some(extent), candidate, usize::MAX)
            && let (codebook, huff_lsbs, cost) = keep(candidate, entropy)
            && cost < best_cost
        {
            best_cost = cost;
            best = Coding {
                filter: *in_force,
                codebook,
                huff_lsbs,
            };
            residuals.copy_from_slice(candidate);
        }
    }
    for lane in usize::from(beside)..lanes.len {
        let Some(extent) = runs.extent(lane) else {
            continue;
        };
        // Only a coding under what is left of the best cost once the
        // description is paid can win, so nothing at or above it need be
        // priced. `description` is a share of each filter's description
        // rather than the whole of it: see [`crate::rate`].
        let description = speaking + lanes.described[lane];
        let budget = best_cost.saturating_sub(description);
        if !may_cost_less(&extent, samples.len(), budget) {
            continue;
        }
        runs.copy(lane, candidate);
        // Under the budget, so cheaper than the best.
        if let Some((codebook, huff_lsbs, bits)) = best_entropy_of(Some(extent), candidate, budget)
        {
            best_cost = bits + description;
            best = Coding {
                filter: lanes.filters[lane],
                codebook,
                huff_lsbs,
            };
            residuals.copy_from_slice(candidate);
        }
    }

    // plain copied the samples up front. Only a winning filter
    // overwrites those residuals.
    (best, best_cost)
}

/// The filters a block is tried with, in the order that breaks ties, each
/// from the residual history it runs over and with what a block is charged for
/// describing it.
struct Lanes {
    state: State,
    filters: [Filter; LANES],
    histories: [[i32; MAX_IIR_ORDER]; LANES],
    described: [usize; LANES],
    len: usize,
}

// The filter in force, and either every order alone or, with a second filter,
// every order it leaves room for from two histories.
const _: () = assert!(MAX_ORDER < LANES && 2 * (MAX_ORDER - 1) < LANES);

impl Lanes {
    fn new(state: State) -> Self {
        Self {
            state,
            filters: [Filter::default(); LANES],
            histories: [[0; MAX_IIR_ORDER]; LANES],
            described: [0; LANES],
            len: 0,
        }
    }

    /// Add a filter, run from `history`.
    fn push(&mut self, filter: Filter, history: [i32; MAX_IIR_ORDER], described: usize) {
        self.filters[self.len] = filter;
        self.histories[self.len] = history;
        self.described[self.len] = described;
        self.len += 1;
    }

    /// Add what a fit over the block and what came before it offers.
    fn fit(
        &mut self,
        second: Option<usize>,
        past: &[i32],
        samples: &[i32],
        in_force: &Filter,
        prepared: Option<&[f64]>,
        runs: &mut Runs,
    ) {
        let mut context = [0.0f64; FIT_CONTEXT + crate::format::MAX_BLOCK];
        let carried = past.len().min(FIT_CONTEXT);
        let total = carried + samples.len();
        if prepared.is_none() {
            let inputs = past[past.len() - carried..].iter().chain(samples);
            for (slot, sample) in context.iter_mut().zip(inputs) {
                *slot = f64::from(*sample);
            }
        }
        // Only when no second filter is in force: with one, every candidate is
        // a pair built on it and this fit is never looked at.
        let Some(second) = second.map(|index| SECOND_FILTERS[index]) else {
            let fitted = lpc::fit(&context[..total], MAX_ORDER);
            for order in 1..=fitted.orders {
                let Some(quantised) = lpc::quantise(&fitted.coefficients[order - 1], order) else {
                    continue;
                };
                let filter = Filter {
                    fir: describe(&quantised.coefficients, order),
                    iir: Taps::default(),
                    shift: quantised.shift,
                };
                let second = if in_force.iir.order > 0 {
                    filter.iir.cost_bits()
                } else {
                    0
                };
                self.push(
                    filter,
                    self.state.residual,
                    crate::rate::filters(filter.fir.cost_bits(), second),
                );
            }
            return;
        };

        // With a second filter in front, the first is fitted to what it
        // leaves. The shift is shared, so it is capped where the second's taps
        // still fit the coefficient field.
        //
        // The same design as the second filter in force is the same filter,
        // whatever shift its taps were quantised at: the residuals the decoder
        // holds are its history, and the shift is kept where it is so that
        // the taps need not be restated at all.
        let continuing = same_design(&in_force.iir, in_force.shift, second);
        let cap = if continuing {
            in_force.shift
        } else {
            shift_that_fits(second)
        };
        let mut filtered = [0.0f64; FIT_CONTEXT + crate::format::MAX_BLOCK];
        let window = prepared.unwrap_or_else(|| {
            prefilter(&context[..total], second, &mut filtered[..total]);
            &filtered[..total]
        });
        let fitted = lpc::fit(window, MAX_ORDER - second.len());
        let (filters, warm) = pairs(&fitted, second, cap, past, runs);
        for (filter, history) in filters.into_iter().zip(&warm).take(fitted.orders) {
            if filter.fir.order == 0 {
                continue;
            }
            // What would be written: the first filter, and the second only if
            // it is not already in force exactly as it is.
            let second_written = !(continuing
                && in_force.iir.same_taps(&filter.iir)
                && in_force.shift == filter.shift);
            let second = if second_written {
                filter.iir.cost_bits()
            } else {
                0
            };
            let fir = filter.fir.cost_bits();
            self.push(
                filter,
                self.state.residual,
                crate::rate::filters(fir, second),
            );
            // The decoder's history was made with the previous first
            // filter. Also try the history this pair would have left, as a
            // state block can carry it.
            let installed = install(history, filter.iir.order);
            let history = std::array::from_fn(|back| installed.values[back]);
            let mut with_state = filter;
            with_state.iir.state = Some(installed);
            let second = with_state.iir.cost_bits();
            self.push(with_state, history, crate::rate::filters(fir, second));
        }
    }
}

/// The pairs a fit offers on one second filter, their shift capped at `cap`,
/// and the residual history each would have left behind it. An order whose
/// coefficients could not be quantised stays at order zero.
pub(crate) fn pairs(
    fitted: &lpc::Predictors,
    second: &[f64],
    cap: u32,
    past: &[i32],
    runs: &mut Runs,
) -> ([Filter; MAX_ORDER], [[i32; MAX_IIR_ORDER]; MAX_ORDER]) {
    // Neighbouring FIR orders often use the same shift. Only
    // that shift affects the quantisation of this fixed IIR design.
    let mut iir = Taps::default();
    let mut last_shift = None;
    let mut filters = [Filter::default(); MAX_ORDER];
    for order in 1..=fitted.orders {
        let Some(quantised) = lpc::quantise_within(&fitted.coefficients[order - 1], order, cap)
        else {
            continue;
        };
        if last_shift != Some(quantised.shift) {
            let mut taps = [0i32; MAX_ORDER];
            for (slot, tap) in taps.iter_mut().zip(second) {
                *slot = (tap * f64::from(1u32 << quantised.shift)).round() as i32;
            }
            iir = describe(&taps, second.len());
            last_shift = Some(quantised.shift);
        }
        filters[order - 1] = Filter {
            fir: describe(&quantised.coefficients, order),
            iir,
            shift: quantised.shift,
        };
    }
    let warm = warm_histories(
        &filters,
        fitted.orders,
        &past[past.len().saturating_sub(WARM_UP)..],
        runs,
    );
    (filters, warm)
}

/// What residuals cost under a coding already in force, or `None` where it
/// cannot carry them.
pub(crate) fn cost_as_held(codebook: u8, huff_lsbs: u32, residuals: &[i32]) -> Option<usize> {
    let (lowest, highest) = residuals
        .iter()
        .fold((0, 0), |(lo, hi), &x| (x.min(lo), x.max(hi)));
    (minimum_width(codebook, i64::from(lowest), i64::from(highest)) <= huff_lsbs)
        .then(|| huffman::cost_fitting(codebook, huff_lsbs, residuals))
}

/// Whether taps carried at `shift` are this design, to within quantisation.
pub(crate) fn same_design(taps: &Taps, shift: u32, design: &[f64]) -> bool {
    taps.order == design.len()
        && taps.coefficients[..taps.order]
            .iter()
            .zip(design)
            .all(|(tap, wanted)| {
                (f64::from(*tap) / f64::from(1u32 << shift) - wanted).abs() < 0.004
            })
}

/// How many past samples a second filter is run over to find the history it
/// would have left. Its poles are inside 0.9, so sixty-four samples is well
/// past where the start stops mattering.
const WARM_UP: usize = 64;

/// Last residuals from rest for each fitted FIR order, all run side by side.
/// Unused coefficients (including rejected orders) are zero.
fn warm_histories(
    filters: &[Filter; MAX_ORDER],
    orders: usize,
    samples: &[i32],
    runs: &mut Runs,
) -> [[i32; MAX_IIR_ORDER]; MAX_ORDER] {
    let mut result = [[0; MAX_IIR_ORDER]; MAX_ORDER];
    let filters = &filters[..orders];
    // From rest a run no longer than what it leaves is not worth a kernel.
    let short = samples.len() < MAX_IIR_ORDER;
    if !short {
        let rest = [[0; MAX_IIR_ORDER]; MAX_ORDER];
        lanes::each_filter(filters, &[0; MAX_ORDER], &rest[..orders], samples, runs);
    }
    for (lane, (slot, filter)) in result.iter_mut().zip(filters).enumerate() {
        // The kernel gives up on a lane that leaves the codec's range, and
        // this run is only cut where thirty-two bits end.
        *slot = if short || runs.extent(lane).is_none() {
            history_after(filter, samples).residual
        } else {
            runs.last(lane)
        };
    }
    result
}

/// The state a decoder would hold after running `filter` over `samples`
/// from rest.
fn history_after(filter: &Filter, samples: &[i32]) -> State {
    // Run the same short feedback loop as the actual block. Warm-up
    // saturates on overflow, so replay that rare case with the scalar model.
    let mut scratch = [0; WARM_UP];
    if samples.len() <= WARM_UP && filter.iir.order <= 2 {
        let residual = &mut scratch[..samples.len()];
        if short_residuals(filter, &State::default(), samples, residual) != u32::MAX {
            return state_from(samples, residual);
        }
    }
    let mut state = State::default();
    for sample in samples {
        let prediction = filter.predict(&state);
        let residual = (i64::from(*sample) - prediction)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        state.signal.copy_within(0..MAX_ORDER - 1, 1);
        state.signal[0] = *sample;
        state.residual.copy_within(0..MAX_IIR_ORDER - 1, 1);
        state.residual[0] = residual;
    }
    state
}

/// A residual history as a state block can carry it: as many bits as the
/// widest value needs, up to the field's fifteen, and a shift for the rest.
/// The values kept are the ones the decoder will hold, low bits dropped by the
/// shift included, so the block is evaluated from exactly that.
pub(crate) fn install(residuals: &[i32; MAX_IIR_ORDER], order: usize) -> FilterState {
    let width = residuals[..order]
        .iter()
        .fold(1u32, |w, r| w.max(signed_width(*r)));
    let bits = width.min(MAX_STATE_BITS);
    let shift = width - bits;
    let mut state = FilterState {
        values: [0; MAX_ORDER],
        bits,
        shift,
    };
    for (slot, residual) in state.values.iter_mut().zip(&residuals[..order]) {
        *slot = (residual >> shift) << shift;
    }
    state
}

/// `x / (1 + B)`: what a second filter with taps `B` leaves the first one to
/// model, `y[t] = x[t] − Σ b_k · y[t − k]`, run from rest.
pub(crate) fn prefilter(samples: &[f64], taps: &[f64], out: &mut [f64]) {
    // Keep the previous outputs in registers for both search designs.
    if let &[a, b] = taps {
        let (mut prev, mut older) = (0.0, 0.0);
        for (&x, y) in samples.iter().zip(out) {
            *y = (x - a * prev) - b * older;
            older = prev;
            prev = *y;
        }
        return;
    }
    if let &[a] = taps {
        let mut prev = 0.0;
        for (&x, y) in samples.iter().zip(out) {
            *y = x - a * prev;
            prev = *y;
        }
        return;
    }
    for t in 0..samples.len() {
        let mut y = samples[t];
        for (k, tap) in taps.iter().enumerate() {
            if t > k {
                y -= tap * out[t - k - 1];
            }
        }
        out[t] = y;
    }
}

/// The largest shift at which these taps still fit the coefficient field.
pub(crate) fn shift_that_fits(taps: &[f64]) -> u32 {
    let largest = taps.iter().fold(0.0f64, |m, t| m.max(t.abs()));
    let limit = f64::from(1i32 << (lpc::PRECISION - 1));
    let mut shift = lpc::MAX_SHIFT;
    while shift > 0 && largest * f64::from(1u32 << shift) >= limit {
        shift -= 1;
    }
    shift
}

/// The cheapest way to write these residuals: which codebook, and how many
/// low bits under it.
///
/// The narrowest width that can hold the block is found from the block's
/// extremes and the codebook's stated span, in constant time per width, rather
/// than by trying widths against every sample. Then a few widths above that
/// are actually costed, because a wider field is not simply worse: it costs a
/// raw bit per sample and buys shorter codes, and where that trade turns over
/// depends on the shape of the block.
///
/// # The offset field is not searched, and that was measured
///
/// The format also carries a fifteen-bit offset that slides the codebook's
/// window along the number line, which would let a block the filter left
/// slightly biased fit a window one bit narrower. It was implemented and
/// measured: on a programme's centre channel it produced a **larger** stream
/// than leaving the offset at zero, for twenty per cent more encoding time.
/// That is what prediction residuals being close to zero-mean looks like from
/// the other side — the window is already where it should be, and changing it
/// costs fifteen bits that the narrower field does not repay over forty
/// samples.
///
/// [`crate::huffman`] still takes an offset, because it is part of the
/// format's definition of where a coding's range sits, and a later tool whose
/// residuals *are* biased may want it.
fn best_entropy(residuals: &[i32]) -> Option<(u8, u32, usize)> {
    best_entropy_within(residuals, usize::MAX)
}

/// As [`best_entropy`], among the codings that cost less than `budget`; `None`
/// if none does.
///
/// # It returns what the full search would, and why
///
/// The codings are tried in the same order, and one is kept only if it is
/// *strictly* cheaper than everything before it, so the first of equals wins
/// as before. What is new is only what is skipped: a block costs at least
/// `width + SHORTEST[codebook]` bits a sample, and that bound grows with the
/// width, so once it reaches the cheapest cost so far — or the budget — no
/// wider field in this codebook can be kept, and the sweep moves on to the
/// next. Nothing skipped could have been kept, so what is kept is the same.
pub(crate) fn best_entropy_within(residuals: &[i32], budget: usize) -> Option<(u8, u32, usize)> {
    best_entropy_of(None, residuals, budget)
}

/// As [`best_entropy_within`], for a block whose extent may be known already.
pub(crate) fn best_entropy_of(
    extent: Option<Extent>,
    residuals: &[i32],
    budget: usize,
) -> Option<(u8, u32, usize)> {
    // Keep the entire sweep in one build so the reduction and each
    // cost loop can use the same vector width, including short blocks.
    #[cfg(target_arch = "x86_64")]
    if crate::wide_vectors() {
        // SAFETY: `wide_vectors` checked for every feature.
        return unsafe { entropy_avx512(extent, residuals, budget) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: this CPU supports AVX2.
        return unsafe { entropy_avx2(extent, residuals, budget) };
    }
    entropy_inner(extent, residuals, budget)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn entropy_avx512(
    extent: Option<Extent>,
    residuals: &[i32],
    budget: usize,
) -> Option<(u8, u32, usize)> {
    entropy_inner(extent, residuals, budget)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn entropy_avx2(
    extent: Option<Extent>,
    residuals: &[i32],
    budget: usize,
) -> Option<(u8, u32, usize)> {
    entropy_inner(extent, residuals, budget)
}

/// How far above the narrowest usable width to look. Beyond this the
/// symbols have all collapsed onto the middle of the table and the raw
/// bits are pure loss.
const SWEEP: u32 = 4;

#[inline(always)]
fn entropy_inner(
    extent: Option<Extent>,
    residuals: &[i32],
    budget: usize,
) -> Option<(u8, u32, usize)> {
    if residuals.is_empty() {
        return None;
    }
    let extent = extent.unwrap_or_else(|| Extent::of(residuals));
    let mut best = None;
    let mut bound = budget;
    // Keep a constant book in each pricing loop. The raw book always
    // gets more expensive as the field grows.
    #[inline(always)]
    fn sweep<const BOOK: u8>(
        residuals: &[i32],
        extent: &Extent,
        bound: &mut usize,
        best: &mut Option<(u8, u32, usize)>,
    ) {
        let width = minimum_width(BOOK, extent.lowest.into(), extent.highest.into());
        for w in width..=(width + SWEEP).min(MAX_HUFF_LSBS) {
            if residuals.len() * (w as usize + huffman::SHORTEST[BOOK as usize]) >= *bound {
                break;
            }
            // Not a reason to stop: a narrow field takes many steps, and a
            // wider one may take few.
            if BOOK != huffman::NONE && extent.least(BOOK, residuals.len(), w) >= *bound {
                continue;
            }
            let bits = huffman::cost_fitting(BOOK, w, residuals);
            if bits < *bound {
                *bound = bits;
                *best = Some((BOOK, w, bits));
            }
        }
    }
    sweep::<0>(residuals, &extent, &mut bound, &mut best);
    sweep::<1>(residuals, &extent, &mut bound, &mut best);
    sweep::<2>(residuals, &extent, &mut bound, &mut best);
    sweep::<3>(residuals, &extent, &mut bound, &mut best);
    best
}

/// What pricing a block needs to know before it looks at a single residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Extent {
    pub lowest: i32,
    pub highest: i32,
    /// The sum of every residual's distance from the pair nought and minus
    /// one, which is how the codebooks see them.
    pub sum: u32,
}

impl Extent {
    #[inline(always)]
    fn of(residuals: &[i32]) -> Self {
        let (lowest, highest, sum) =
            residuals
                .iter()
                .fold((i32::MAX, i32::MIN, 0u32), |(lowest, highest, sum), &x| {
                    // Wider than any filter may leave one, a residual counts
                    // for less than it is, so that no block's sum overflows:
                    // it only ever bounds a cost from below.
                    let distance = ((x ^ (x >> 31)) as u32).min(1 << 24);
                    (lowest.min(x), highest.max(x), sum.wrapping_add(distance))
                });
        Self {
            lowest,
            highest,
            sum,
        }
    }

    /// Fewer bits than which a codebook does not write a block of `len` at
    /// `width` low bits.
    ///
    /// A residual takes a bit for each step of the field its distance spans
    /// over what the codebook spends on none, and the steps of a block are no
    /// fewer than its whole distance leaves after every residual has rounded
    /// off as much as it can.
    #[inline(always)]
    fn least(&self, codebook: u8, len: usize, width: u32) -> usize {
        let rounded = len as u64 * ((1u64 << width) - 1);
        let steps = u64::from(self.sum).saturating_sub(rounded) >> width;
        // The first book's shortest code is three bits long, and stands for
        // two steps as well as for none.
        let none = if codebook == 2 { 2 } else { 1 };
        len * (width as usize + none) + steps as usize
    }
}

/// Whether any coding could write a block of `len` residuals for less than
/// `budget`, as far as their extent says. Never `false` where
/// [`best_entropy_within`] would find one.
#[inline]
pub(crate) fn may_cost_less(extent: &Extent, len: usize, budget: usize) -> bool {
    let (lowest, highest) = (i64::from(extent.lowest), i64::from(extent.highest));
    let raw = minimum_width(huffman::NONE, lowest, highest);
    if raw <= MAX_HUFF_LSBS && len * (raw as usize) < budget {
        return true;
    }
    // The first book is never the one that needs the widest field, nor any
    // field more than one wider.
    let narrowest = minimum_width(1, lowest, highest);
    (narrowest..=narrowest + SWEEP + 1).any(|width| extent.least(3, len, width) < budget)
}

/// The narrowest width `holds` accepts, or `None` if none up to the widest
/// does.
///
/// `holds` has to be monotone — false below the answer, true from it up —
/// which the format's codings are: a wider field only ever spans more.
///
/// Kept as what [`minimum_width`] has to agree with.
#[cfg(test)]
fn narrowest_width(holds: impl Fn(u32) -> bool) -> Option<u32> {
    if !holds(MAX_HUFF_LSBS) {
        return None;
    }
    let mut low = 0u32;
    let mut high = MAX_HUFF_LSBS;
    while low < high {
        let middle = low + (high - low) / 2;
        if holds(middle) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    Some(low)
}

/// Invert the zero-offset ranges in `huffman::range`. For a positive
/// width w, a block fits if max(-low, high+1) <= r * 2^w, with r equal
/// to 1/2, 9, 8 or 15/2. Count the bits of (reach - 1) / r for integral
/// r, doubling reach first for the last book. At width zero the raw
/// coding holds only zero, and the last book holds -7..=7.
/// A width over the field limit leaves the caller's sweep empty.
#[inline]
fn minimum_width(codebook: u8, lowest: i64, highest: i64) -> u32 {
    let reach = (-lowest).max(highest + 1) as u64;
    let bits = |v: u64| u64::BITS - v.leading_zeros();
    match codebook {
        0 if lowest == 0 && highest == 0 => 0,
        0 => bits(reach - 1) + 1,
        1 => bits((reach - 1) / 9),
        2 => bits((reach - 1) / 8),
        3 if lowest >= -7 && highest <= 7 => 0,
        3 => bits((2 * reach - 1) / 15),
        _ => unreachable!(),
    }
}

/// The filter state a decoder would hold after these: the last samples and the
/// last residuals, most recent first, zero-filled at the start of a stream
/// because that is what a decoder starts from.
pub fn state_from(past: &[i32], residuals: &[i32]) -> State {
    let mut state = State::default();
    for (slot, sample) in state.signal.iter_mut().zip(past.iter().rev()) {
        *slot = *sample;
    }
    for (slot, residual) in state.residual.iter_mut().zip(residuals.iter().rev()) {
        *slot = *residual;
    }
    state
}

/// Code a block with no prediction at all, and price it.
///
/// Which is what the first block after a restart header has to be. A filter
/// predicts from state a decoder joining the stream there does not have — and
/// the two decoders this project checks against disagree about what that state
/// is, one clearing it and one carrying it over, so a block that depends on it
/// is a block only one of them reconstructs. With no filter there is nothing
/// to depend on, and eight samples of it refill the state for the block after.
///
/// The entropy coding is still chosen: "no prediction" is not "no coding".
///
/// Returns [`usize::MAX`] for a block nothing can code, which cannot happen
/// for a 24-bit sample.
pub fn plain(samples: &[i32], residuals: &mut [i32]) -> (Coding, usize) {
    residuals.copy_from_slice(samples);
    match best_entropy(residuals) {
        Some((codebook, huff_lsbs, bits)) => (
            Coding {
                filter: Filter::default(),
                codebook,
                huff_lsbs,
            },
            bits,
        ),
        None => (
            Coding {
                filter: Filter::default(),
                codebook: huffman::NONE,
                huff_lsbs: MAX_HUFF_LSBS,
            },
            usize::MAX,
        ),
    }
}

/// The search designs use at most two feedback taps. Keep those
/// residuals in registers and read each FIR window straight from a
/// contiguous prefix and block. The eight possible FIR lengths are
/// fixed per trial, so the inner dot product can be unrolled.
fn short_residuals(filter: &Filter, start: &State, samples: &[i32], out: &mut [i32]) -> u32 {
    let mut input = [0; MAX_ORDER + crate::format::MAX_BLOCK];
    for (dst, src) in input.iter_mut().zip(start.signal.iter().rev()) {
        *dst = *src;
    }
    input[MAX_ORDER..MAX_ORDER + samples.len()].copy_from_slice(samples);
    debug_assert!(filter.iir.order <= 2);
    let mut feedback = [0i64; 2];
    for (dst, &src) in feedback
        .iter_mut()
        .zip(&filter.iir.coefficients[..filter.iir.order])
    {
        *dst = i64::from(src);
    }
    #[inline(always)]
    fn run<const N: usize>(
        input: &[i32],
        filter: &Filter,
        residual: &[i32; MAX_IIR_ORDER],
        [a, b]: [i64; 2],
        out: &mut [i32],
    ) -> u32 {
        let mut prev = i64::from(residual[0]);
        let mut older = i64::from(residual[1]);
        let mut magnitude = 0u64;
        for (window, slot) in input.windows(MAX_ORDER + 1).zip(out) {
            let mut sum = 0i64;
            for k in 0..N {
                sum += i64::from(filter.fir.coefficients[k]) * i64::from(window[MAX_ORDER - 1 - k]);
            }
            // Add the newest feedback last. The older product and
            // the FIR sum can finish while the previous sample runs.
            let prediction = if filter.iir.order == 0 {
                sum
            } else {
                sum + b * older + a * prev
            } >> filter.shift;
            let value = i64::from(window[MAX_ORDER]) - prediction;
            let r = value as i32;
            if i64::from(r) != value {
                return u32::MAX;
            }
            *slot = r;
            magnitude |= (value ^ (value >> 63)) as u64;
            older = prev;
            prev = value;
        }
        65 - magnitude.leading_zeros()
    }
    let input = &input[..MAX_ORDER + samples.len()];
    let residual = &start.residual;
    match filter.fir.order {
        0 => run::<0>(input, filter, residual, feedback, out),
        1 => run::<1>(input, filter, residual, feedback, out),
        2 => run::<2>(input, filter, residual, feedback, out),
        3 => run::<3>(input, filter, residual, feedback, out),
        4 => run::<4>(input, filter, residual, feedback, out),
        5 => run::<5>(input, filter, residual, feedback, out),
        6 => run::<6>(input, filter, residual, feedback, out),
        7 => run::<7>(input, filter, residual, feedback, out),
        8 => run::<8>(input, filter, residual, feedback, out),
        _ => unreachable!(),
    }
}

/// Whether residuals needing `width` bits raw may be coded. Not where a filter
/// made them wider than a sample; but with no filter they *are* the samples,
/// which a matrix may have left wider, and which the codebooks still hold.
pub(crate) fn usable(filter: &Filter, width: u32) -> bool {
    width <= MAX_HUFF_LSBS || (filter.fir.order == 0 && filter.iir.order == 0)
}

/// What coding a block with `filter` leaves, from the state a decoder holds or
/// from the history the filter brings with it, and the width that needs.
pub(crate) fn residuals_from(
    filter: &Filter,
    mut state: State,
    samples: &[i32],
    residuals: &mut [i32],
) -> u32 {
    if let Some(installed) = &filter.iir.state {
        state
            .residual
            .copy_from_slice(&installed.values[..MAX_IIR_ORDER]);
    }
    fill_residuals(filter, &state, samples, residuals)
}

/// Run the filter and return the width the residuals need.
///
/// The second filter feeds back: each residual becomes part of the state the
/// next prediction is made from. That loop can run away — a pole outside the
/// unit circle makes the residuals grow without bound — which is why the
/// magnitude is checked every sample rather than at the end. A candidate that
/// diverges is reported as unusably wide and dropped.
fn fill_residuals(filter: &Filter, start: &State, samples: &[i32], residuals: &mut [i32]) -> u32 {
    if filter.iir.order <= 2
        && samples.len() <= crate::format::MAX_BLOCK
        && samples.len() == residuals.len()
    {
        return short_residuals(filter, start, samples, residuals);
    }
    ring_residuals(filter, start, samples, residuals)
}

fn ring_residuals(filter: &Filter, start: &State, samples: &[i32], residuals: &mut [i32]) -> u32 {
    // Both histories as rings rather than arrays shifted along. The shift was
    // two memory moves a sample, in the innermost loop of the whole encoder;
    // both lengths are powers of two, so a ring costs an add and a mask. The
    // taps are read in the same order either way, so the sums are the same to
    // the bit.
    const SIGNAL_MASK: usize = MAX_ORDER - 1;
    const RESIDUAL_MASK: usize = MAX_IIR_ORDER - 1;
    const _: () = assert!(MAX_ORDER.is_power_of_two() && MAX_IIR_ORDER.is_power_of_two());

    let mut signal = start.signal;
    let mut past = start.residual;
    let mut newest = 0usize;
    let mut newest_residual = 0usize;
    let mut widest = 1;

    for (sample, residual) in samples.iter().zip(residuals.iter_mut()) {
        let mut accumulator = 0i64;
        for (back, coefficient) in filter.fir.coefficients[..filter.fir.order]
            .iter()
            .enumerate()
        {
            accumulator +=
                i64::from(*coefficient) * i64::from(signal[(newest + back) & SIGNAL_MASK]);
        }
        for (back, coefficient) in filter.iir.coefficients[..filter.iir.order]
            .iter()
            .enumerate()
        {
            accumulator +=
                i64::from(*coefficient) * i64::from(past[(newest_residual + back) & RESIDUAL_MASK]);
        }
        let prediction = accumulator >> filter.shift;

        let value = i64::from(*sample) - prediction;
        if value > i64::from(i32::MAX) || value < i64::from(i32::MIN) {
            return u32::MAX;
        }
        *residual = value as i32;
        widest = widest.max(signed_width(*residual));

        newest = (newest + SIGNAL_MASK) & SIGNAL_MASK;
        signal[newest] = *sample;
        newest_residual = (newest_residual + RESIDUAL_MASK) & RESIDUAL_MASK;
        past[newest_residual] = *residual;
    }
    widest
}

/// Turn quantised coefficients into the fields the stream carries.
///
/// The coefficients often share trailing zero bits — a consequence of the
/// shift the quantiser chose — and the format lets those be factored out into
/// `coeff_shift` so the field itself can be narrower.
pub(crate) fn describe(coefficients: &[i32; MAX_ORDER], order: usize) -> Taps {
    // The highest set bit across all magnitudes also determines the
    // widest signed field, including room for either sign. Zero uses one bit.
    let union = coefficients[..order]
        .iter()
        .fold(0u32, |bits, c| bits | c.unsigned_abs());
    let widest = 33 - union.leading_zeros();
    let common = if union == 0 {
        0
    } else {
        union.trailing_zeros().min(7)
    };
    let coeff_bits = (widest - common).max(1);
    let coeff_shift = common.min(16 - coeff_bits);

    Taps {
        order,
        coefficients: *coefficients,
        coeff_bits,
        coeff_shift,
        state: None,
    }
}

/// Bits needed to hold `value` as a signed field, tightly.
#[inline]
fn signed_width(value: i32) -> u32 {
    let magnitude = if value < 0 { !value } else { value };
    33 - magnitude.leading_zeros()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(hz_gpu)]
    #[test]
    fn packed_side_information_installs_only_transmitted_history() {
        let mut p = Pick {
            token: (1 << 29) | (2 << 26) | (12 << 22) | (3 << 10),
            input: [-1234567, 891234],
            ..Pick::default()
        };
        p.q[0] = 2046;
        let f = p.parameters(Some(1), Filter::default()).filter;
        assert_eq!(f.fir.order, 1);
        assert_eq!(f.iir.state, Some(install(&[-1234567, 891234, 0, 0], 2)));
        let mut retained = f;
        retained.iir.state = None;
        p.token = (1 << 29) | (2 << 26) | (12 << 22) | (1 << 10);
        assert_eq!(p.parameters(Some(1), retained).filter, retained);
    }

    /// A filter kept runs from what the decoder holds, whatever history it
    /// was once installed with and however many taps it feeds back.
    #[test]
    fn a_filter_kept_runs_from_the_history_carried() {
        let state = State {
            signal: std::array::from_fn(|k| 90_000 - 7_000 * k as i32),
            residual: [40_000, -30_000, 20_000, -10_000],
        };
        for order in 1..=MAX_IIR_ORDER {
            for installed in [None, Some(install(&[-70_000, 60_000, 5, 6], order))] {
                let taps = [[230, -120, 0, 0, 0, 0, 0, 0], [90, -60, 40, 25, 0, 0, 0, 0]];
                let mut in_force = Filter {
                    fir: describe(&taps[0], 2),
                    iir: describe(&taps[1], order),
                    shift: 8,
                };
                in_force.iir.coefficients[order..].fill(0);
                in_force.iir.state = installed;
                // What the filter predicts from that history, all but a little.
                let (mut signal, mut past) = (state.signal, state.residual);
                let mut samples = [0; 40];
                let mut wanted = [0; 40];
                for (at, (sample, residual)) in samples.iter_mut().zip(&mut wanted).enumerate() {
                    let products = |filter: &Taps, held: &[i32]| -> i64 {
                        filter.coefficients[..filter.order]
                            .iter()
                            .zip(held)
                            .map(|(&tap, &x)| i64::from(tap) * i64::from(x))
                            .sum()
                    };
                    let sum = products(&in_force.fir, &signal) + products(&in_force.iir, &past);
                    *residual = at as i32 % 3 - 1;
                    *sample = (sum >> in_force.shift) as i32 + *residual;
                    signal.rotate_right(1);
                    signal[0] = *sample;
                    past.rotate_right(1);
                    past[0] = *residual;
                }
                let context: Vec<i32> = state.signal.iter().rev().copied().collect();
                for second in [None, Some(0)] {
                    let mut residuals = [0; 40];
                    let (coding, _) =
                        choose_with(second, &context, state, &samples, &mut residuals, &in_force);
                    assert_eq!(coding.filter, in_force, "order {order}, {second:?}");
                    assert_eq!(residuals, wanted, "order {order}, {second:?}");
                }
            }
        }
    }

    #[test]
    fn wide_plain_samples_can_still_use_huffman() {
        for value in [1 << 23, -(1 << 23) - 1, 1 << 24] {
            let mut input = [0; 40];
            input[7] = value;
            let (coding, cost) = plain(&input, &mut [0; 40]);
            assert_ne!(coding.codebook, huffman::NONE);
            assert_ne!(cost, usize::MAX);
        }
    }

    #[test]
    fn short_feedback_matches_the_general_rings() {
        let mut seed = 59u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32) >> 8
        };
        for fir in 0..=MAX_ORDER {
            for iir in 0..=2 {
                for len in [0, 1, 8, 32, 40, 64, 80, 160] {
                    let samples: Vec<_> = (0..len).map(|_| next()).collect();
                    let state = State {
                        signal: std::array::from_fn(|_| next()),
                        residual: std::array::from_fn(|_| next()),
                    };
                    for shift in [8, 13, 15] {
                        let filter = Filter {
                            fir: Taps {
                                order: fir,
                                coefficients: std::array::from_fn(|_| next() >> 9),
                                ..Taps::default()
                            },
                            iir: Taps {
                                order: iir,
                                coefficients: std::array::from_fn(|_| next() >> 9),
                                ..Taps::default()
                            },
                            shift,
                        };
                        let mut reference = vec![0; len];
                        let mut fast = vec![0; len];
                        let width = ring_residuals(&filter, &state, &samples, &mut reference);
                        assert_eq!(short_residuals(&filter, &state, &samples, &mut fast), width);
                        assert_eq!(reference, fast);
                    }
                }
            }
        }
    }

    #[test]
    fn grouped_warm_up_matches_each_installed_history() {
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32
        };
        let mut overflowed = false;
        for orders in 0..MAX_ORDER {
            for iir in 1..=2 {
                for len in [0, 1, 7, 40, WARM_UP] {
                    for shift in [8, 13, 15] {
                        let samples: Vec<_> = (0..len).map(|_| next() >> 8).collect();
                        let mut filters = [Filter::default(); MAX_ORDER];
                        for (i, filter) in filters[..orders].iter_mut().enumerate() {
                            if shift == 13 && i == 1 {
                                continue;
                            }
                            let mut taps = |order| {
                                let mut coefficients = [0; MAX_ORDER];
                                for c in &mut coefficients[..order] {
                                    *c = next() >> 17;
                                }
                                describe(&coefficients, order)
                            };
                            *filter = Filter {
                                fir: taps(i + 1),
                                iir: taps(iir),
                                shift,
                            };
                        }
                        let warm = warm_histories(&filters, orders, &samples, &mut Runs::new());
                        for (filter, history) in filters[..orders].iter().zip(&warm) {
                            let expected = history_after(filter, &samples).residual;
                            overflowed |= expected[..2]
                                .iter()
                                .any(|&v| v == i32::MIN || v == i32::MAX);
                            assert_eq!(&history[..2], &expected[..2]);
                            assert_eq!(
                                install(history, filter.iir.order),
                                install(&expected, filter.iir.order)
                            );
                        }
                    }
                }
            }
        }
        assert!(overflowed);
    }

    /// The search as it was before it was bounded, kept verbatim as what the
    /// bounded one has to agree with.
    fn best_entropy_unbounded(residuals: &[i32]) -> Option<(u8, u32, usize)> {
        const SWEEP: u32 = 4;
        let lowest = i64::from(*residuals.iter().min()?);
        let highest = i64::from(*residuals.iter().max()?);
        let mut best: Option<(u8, u32, usize)> = None;
        for codebook in huffman::NONE..=huffman::MAX_CODEBOOK {
            let holds = |width: u32| {
                let (low, high) = huffman::range(codebook, width, 0);
                lowest >= low && highest <= high
            };
            let Some(narrowest) = narrowest_width(holds) else {
                continue;
            };
            for width in narrowest..=(narrowest + SWEEP).min(MAX_HUFF_LSBS) {
                let Some(bits) = huffman::cost(codebook, width, 0, residuals) else {
                    continue;
                };
                if best.is_none_or(|(_, _, previous)| bits < previous) {
                    best = Some((codebook, width, bits));
                }
            }
        }
        best
    }

    /// Blocks of every shape the search meets: silence, a constant, small and
    /// large residuals, lopsided ones, the codec's extremes, one sample to a
    /// whole unit's worth.
    fn blocks() -> Vec<Vec<i32>> {
        let mut state = 0x9e37_79b9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut out = vec![
            vec![0; 40],
            vec![7; 40],
            vec![-1],
            vec![(1 << 23) - 1, -(1 << 23)],
        ];
        for _ in 0..4000 {
            let len = 1 + next() as usize % 160;
            // How many bits a draw has, up to the codec's twenty-three.
            let scale = next() % 24;
            let bias = (next() % 5) as i32 - 2;
            let mut draw = || {
                if scale == 0 {
                    0
                } else {
                    (next() >> (32 - scale)) as i32
                }
            };
            out.push(
                (0..len)
                    .map(|_| {
                        // Two draws subtracted, so the block leans to the
                        // middle the way prediction residuals do, and some
                        // blocks lean off it.
                        let a = draw();
                        let b = draw();
                        (a - b + bias * (a >> 2)).clamp(-(1 << 23), (1 << 23) - 1)
                    })
                    .collect(),
            );
        }
        out
    }

    /// The closed form finds the width halving does, for every
    /// codebook and every pair of extremes — around nought, far from it, at
    /// the codec's ends and past what any width holds.
    #[test]
    fn the_closed_form_matches_the_range_search() {
        let mut state = 0x6a09_e667u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut pairs: Vec<(i64, i64)> = vec![
            (0, 0),
            (-1, -1),
            (0, 1),
            (-1, 0),
            (-7, 7),
            (-8, 7),
            (-7, 8),
            (-(1 << 23), (1 << 23) - 1),
            (-(1 << 30), 1 << 30),
            (5, 5),
            (-5, -5),
        ];
        for _ in 0..20_000 {
            let scale = next() % 32;
            let a = (i64::from(next() as i32)) >> (31 - scale.min(31));
            let b = (i64::from(next() as i32)) >> (31 - scale.min(31));
            pairs.push((a.min(b), a.max(b)));
        }
        for book in 0..=3 {
            for w in 0..=MAX_HUFF_LSBS {
                let (lo, hi) = huffman::range(book, w, 0);
                pairs.extend([(lo, hi), (lo - 1, hi), (lo, hi + 1)]);
            }
        }
        for (lowest, highest) in pairs {
            for codebook in huffman::NONE..=huffman::MAX_CODEBOOK {
                let holds = |width: u32| {
                    let (low, high) = huffman::range(codebook, width, 0);
                    lowest >= low && highest <= high
                };
                let w = minimum_width(codebook, lowest, highest);
                assert_eq!(
                    (w <= MAX_HUFF_LSBS).then_some(w),
                    narrowest_width(holds),
                    "codebook {codebook}, [{lowest}, {highest}]"
                );
            }
        }
    }

    /// The unchecked cost is the checked one wherever the search calls it:
    /// every codebook, every width from the narrowest that holds the block.
    #[test]
    fn the_cost_of_a_fitting_coding_is_the_checked_cost() {
        for block in blocks() {
            let lowest = i64::from(*block.iter().min().unwrap());
            let highest = i64::from(*block.iter().max().unwrap());
            for codebook in huffman::NONE..=huffman::MAX_CODEBOOK {
                let holds = |width: u32| {
                    let (low, high) = huffman::range(codebook, width, 0);
                    lowest >= low && highest <= high
                };
                let Some(narrowest) = narrowest_width(holds) else {
                    continue;
                };
                for width in narrowest..=MAX_HUFF_LSBS {
                    assert_eq!(
                        Some(huffman::cost_fitting(codebook, width, &block)),
                        huffman::cost(codebook, width, 0, &block),
                        "codebook {codebook}, width {width}, {block:?}"
                    );
                }
            }
        }
    }

    /// The bounded search keeps exactly what the full one kept, ties included,
    /// and under a budget keeps it only when it is under the budget.
    #[test]
    fn the_bounded_search_keeps_what_the_full_one_kept() {
        crate::builds::each(|| {
            for block in blocks() {
                let full = best_entropy_unbounded(&block);
                assert_eq!(best_entropy(&block), full, "{block:?}");
                let cost = full.map_or(0, |(_, _, bits)| bits);
                for budget in [0, cost.saturating_sub(1), cost, cost + 1, usize::MAX] {
                    let expected = full.filter(|(_, _, bits)| *bits < budget);
                    assert_eq!(
                        best_entropy_within(&block, budget),
                        expected,
                        "budget {budget}, {block:?}"
                    );
                    assert_eq!(
                        entropy_inner(None, &block, budget),
                        expected,
                        "portable, budget {budget}, {block:?}"
                    );
                }
            }
        });
    }

    /// The first block of a restarting unit must not predict, because a
    /// decoder joining the stream there has nothing to predict from — and the
    /// two decoders this is checked against disagree about what it would have.
    #[test]
    fn an_unpredicted_block_is_its_own_samples() {
        let samples: Vec<i32> = (0i32..8).map(|n| (n - 4) * 12_345).collect();
        let mut residuals = vec![0i32; samples.len()];
        let (coding, bits) = plain(&samples, &mut residuals);

        assert_eq!(residuals, samples, "no prediction means no subtraction");
        assert_eq!(coding.filter.fir.order, 0);
        assert_eq!(coding.filter.iir.order, 0);
        assert!(bits > 0 && bits < samples.len() * 32);

        // And the state it leaves behind is determined by those samples alone,
        // which is the whole reason for the block.
        let state = state_from(&samples, &residuals);
        assert_eq!(state.signal[0], samples[7], "most recent first");
        assert_eq!(state.residual[0], samples[7]);
    }

    /// The whole point: what the decoder reconstructs is what went in.
    ///
    /// The decoder's arithmetic is written out here separately from the
    /// encoder's, so that a mistake shared between them would have to be made
    /// twice, in two directions — including which of the two histories
    /// receives the sample and which receives the residual, which is the one
    /// thing about the second filter that is easy to get backwards.
    fn reconstruct(coding: &Coding, start: &State, residuals: &[i32]) -> Vec<i32> {
        let mut state = *start;
        // A decoder installs the history a second filter arrives with.
        if let Some(installed) = &coding.filter.iir.state {
            state
                .residual
                .copy_from_slice(&installed.values[..MAX_IIR_ORDER]);
        }
        let mut out = Vec::with_capacity(residuals.len());
        for residual in residuals {
            let mut accumulator = 0i64;
            let fir = &coding.filter.fir;
            for (coefficient, past) in fir.coefficients[..fir.order].iter().zip(&state.signal) {
                accumulator += i64::from(*coefficient) * i64::from(*past);
            }
            let iir = &coding.filter.iir;
            for (coefficient, past) in iir.coefficients[..iir.order].iter().zip(&state.residual) {
                accumulator += i64::from(*coefficient) * i64::from(*past);
            }
            accumulator >>= coding.filter.shift;

            let sample = (accumulator + i64::from(*residual)) as i32;
            out.push(sample);
            state.signal.copy_within(0..MAX_ORDER - 1, 1);
            state.signal[0] = sample;
            state.residual.copy_within(0..MAX_IIR_ORDER - 1, 1);
            state.residual[0] = *residual;
        }
        out
    }

    fn tone(frames: usize, period: f64, amplitude: f64) -> Vec<i32> {
        (0..frames)
            .map(|n| ((n as f64 * std::f64::consts::TAU / period).sin() * amplitude) as i32)
            .collect()
    }

    #[test]
    fn residuals_reconstruct_the_samples_exactly() {
        for period in [3.0, 7.5, 40.0, 400.0] {
            for amplitude in [1.0, 1000.0, 8_000_000.0] {
                let samples = tone(40, period, amplitude);
                let past: Vec<i32> = Vec::new();
                let state = state_from(&past, &[]);
                let mut residuals = vec![0i32; samples.len()];
                let (coding, _) = choose(
                    &past,
                    state_from(&past, &[]),
                    &samples,
                    &mut residuals,
                    &Filter::default(),
                );
                let back = reconstruct(&coding, &state, &residuals);
                assert_eq!(
                    back, samples,
                    "period {period}, amplitude {amplitude}, orders {}/{}",
                    coding.filter.fir.order, coding.filter.iir.order
                );
            }
        }
    }

    /// Across blocks, with the history carried, which is where an off-by-one
    /// in the state would show up and nowhere else.
    #[test]
    fn the_history_carries_across_blocks() {
        let all = tone(400, 23.0, 4_000_000.0);
        let mut done = 0usize;
        let mut carried: Vec<i32> = Vec::new();
        while done < all.len() {
            let block = &all[done..(done + 40).min(all.len())];
            let state = state_from(&all[..done], &carried);
            let mut residuals = vec![0i32; block.len()];
            let (coding, _) = choose(
                &all[..done],
                state_from(&all[..done], &carried),
                block,
                &mut residuals,
                &Filter::default(),
            );
            assert_eq!(
                reconstruct(&coding, &state, &residuals),
                block,
                "block at {done}"
            );
            carried = residuals[residuals.len().saturating_sub(MAX_IIR_ORDER)..].to_vec();
            done += block.len();
        }
        let final_state = state_from(&all, &carried);
        assert_eq!(final_state.signal[0], all[all.len() - 1], "newest first");
        assert_eq!(final_state.signal[1], all[all.len() - 2]);
    }

    /// Nothing chooses a second filter, so nothing else exercises the half of
    /// the arithmetic that reads past residuals. This does, with one built by
    /// hand: encode a block through it and reconstruct the samples back.
    ///
    /// Worth keeping precisely because the search does not go here. A stream
    /// may carry such a filter, the writer can express one, and an encoder
    /// whose model of the format quietly rots in the corner nobody visits is
    /// how a later change breaks in a way that takes a day to find.
    #[test]
    fn a_second_filter_round_trips_too() {
        let samples = tone(60, 11.0, 2_000_000.0);
        let filter = Filter {
            fir: Taps {
                order: 2,
                coefficients: [7000, -4000, 0, 0, 0, 0, 0, 0],
                coeff_bits: 15,
                coeff_shift: 0,
                state: None,
            },
            iir: Taps {
                order: 3,
                coefficients: [2000, -900, 400, 0, 0, 0, 0, 0],
                coeff_bits: 15,
                coeff_shift: 0,
                state: None,
            },
            shift: 12,
        };
        let state = State {
            signal: [11, -22, 33, -44, 55, -66, 77, -88],
            residual: [5, -6, 7, -8],
        };

        let mut residuals = vec![0i32; samples.len()];
        let width = fill_residuals(&filter, &state, &samples, &mut residuals);
        assert!(width < 32, "the filter diverged");
        assert!(
            residuals.iter().any(|r| *r != 0),
            "a filter that predicts perfectly is not a test"
        );

        let coding = Coding {
            filter,
            codebook: huffman::NONE,
            huff_lsbs: width,
        };
        assert_eq!(reconstruct(&coding, &state, &residuals), samples);
    }

    /// A predictable signal has to cost fewer bits than its samples do, or the
    /// search is not doing anything.
    #[test]
    fn a_predictable_signal_gets_a_filter() {
        let samples = tone(40, 40.0, 4_000_000.0);
        let mut residuals = vec![0i32; samples.len()];
        let (coding, _) = choose(
            &[],
            State::default(),
            &samples,
            &mut residuals,
            &Filter::default(),
        );
        assert!(
            coding.filter.fir.order > 0,
            "a smooth tone should be predicted"
        );
        assert!(
            coding.huff_lsbs < 23,
            "a smooth tone should not need {} bits a sample",
            coding.huff_lsbs
        );
    }

    /// And an unpredictable one must not be made worse by trying.
    #[test]
    fn noise_falls_back_rather_than_growing() {
        let mut state = 0x1234_5678u32;
        let samples: Vec<i32> = (0..40)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as i32 & 0x00ff_ffff) - 0x0080_0000
            })
            .collect();
        let mut residuals = vec![0i32; samples.len()];
        let (coding, _) = choose(
            &[],
            State::default(),
            &samples,
            &mut residuals,
            &Filter::default(),
        );

        // What sending it raw would have cost, which is the fallback the
        // search always has available.
        let widest = samples.iter().fold(1, |m, s| m.max(signed_width(*s))) as usize;
        // Sending it raw still costs the two order fields that say there is no
        // filter, so that is what the comparison has to include — not a
        // tolerance chosen to make it pass.
        let raw = widest * samples.len() + Filter::default().cost_bits();
        // A filter is charged a quarter of its description, because one is
        // kept until it stops paying — so that is the accounting the search
        // is held to here, not the whole description against one block.
        let chosen = huffman::cost(coding.codebook, coding.huff_lsbs, 0, &residuals)
            .expect("the chosen coding fits its own residuals")
            + crate::rate::filters(coding.filter.cost_bits(), 0);
        assert!(
            chosen <= raw,
            "coding noise cost {chosen} bits against {raw} for sending it raw"
        );
    }

    /// The closed form and the writer have to agree, or a candidate is priced
    /// at one width and written at another — which shows up as an encoder that
    /// prefers filters it should not, and never as a failure.
    #[test]
    fn the_closed_form_agrees_with_the_counter() {
        use hz_core::bits::BitCounter;

        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for order in 0..=MAX_ORDER {
            for _ in 0..40 {
                let coeff_bits = 1 + (next() % 16) as u32;
                let coeff_shift = (next() % (17 - coeff_bits) as u64) as u32;
                let mut coefficients = [0i32; MAX_ORDER];
                for slot in coefficients[..order].iter_mut() {
                    let limit = 1i64 << (coeff_bits - 1);
                    let stored = (next() % (2 * limit) as u64) as i64 - limit;
                    *slot = (stored as i32) << coeff_shift;
                }
                // Half of them carry a history, which only a second filter may
                // and which is the part of the description easiest to forget.
                let state_block = (next() % 2 == 0 && order > 0).then(|| {
                    let bits = 1 + (next() % 15) as u32;
                    let shift = (next() % 16) as u32;
                    let mut values = [0i32; MAX_ORDER];
                    for slot in values[..order].iter_mut() {
                        let limit = 1i64 << (bits - 1);
                        let stored = (next() % (2 * limit) as u64) as i64 - limit;
                        *slot = (stored as i32) << shift;
                    }
                    FilterState {
                        values,
                        bits,
                        shift,
                    }
                });
                let taps = Taps {
                    order,
                    coefficients,
                    coeff_bits,
                    coeff_shift,
                    state: state_block,
                };

                let mut counter = BitCounter::new();
                crate::frame::write_filter_params(&mut counter, &taps, 9);
                assert_eq!(
                    taps.cost_bits(),
                    counter.bits(),
                    "order {order}, {coeff_bits} bits shifted {coeff_shift}, history {}",
                    taps.state.is_some()
                );
            }
        }
    }

    #[test]
    fn interval_windows_match_single_fits_across_group_boundaries() {
        let signal = tone(FIT_CONTEXT + 12 * TRIAL_SIZE, 17.3, 5_000_000.0);
        for (design, taps) in SECOND_FILTERS.iter().enumerate() {
            let mut fits = FitWindows::new();
            let at = FIT_CONTEXT - 1;
            assert!(
                fits.take(Some(design), &signal[..at], &signal[at..], TRIAL_SIZE)
                    .is_none()
            );
            assert!(
                fits.take(
                    None,
                    &signal[..FIT_CONTEXT],
                    &signal[FIT_CONTEXT..],
                    TRIAL_SIZE
                )
                .is_none()
            );
            assert!(
                fits.take(
                    Some(design),
                    &signal[..FIT_CONTEXT],
                    &signal[FIT_CONTEXT..],
                    TRIAL_SIZE * 2
                )
                .is_none()
            );
            for unit in 1..12 {
                let at = FIT_CONTEXT + unit * TRIAL_SIZE;
                let window = fits.take(Some(design), &signal[..at], &signal[at..], TRIAL_SIZE);
                if unit > 8 {
                    assert!(window.is_none());
                    continue;
                }
                let input: Vec<_> = signal[at - FIT_CONTEXT..at + TRIAL_SIZE]
                    .iter()
                    .copied()
                    .map(f64::from)
                    .collect();
                let mut expected = [0.0; FIT_WINDOW];
                prefilter(&input, taps, &mut expected);
                assert!(
                    window
                        .unwrap()
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }

    #[test]
    fn grouped_trials_match_separate_fits_with_carried_state() {
        let needed = TRIAL_BLOCKS * TRIAL_SIZE + FIT_CONTEXT;
        let mut signal = tone(needed + 13, 17.3, 5_000_000.0);
        signal[1000..1700].fill(0);
        let mut silent = vec![0; needed + 1];
        silent[0] = 1234; // outside even the first context
        for history in [signal, silent] {
            for mode in std::iter::once(None).chain((0..SECOND_FILTERS.len()).map(Some)) {
                let mut filter = Filter::default();
                let mut previous = [0; TRIAL_SIZE];
                let mut total = 0;
                let start = history.len() - TRIAL_BLOCKS * TRIAL_SIZE;
                for at in (start..history.len()).step_by(TRIAL_SIZE) {
                    let state = state_from(&history[..at], &previous);
                    let (coding, cost) = choose_with(
                        mode,
                        &history[..at],
                        state,
                        &history[at..at + TRIAL_SIZE],
                        &mut previous,
                        &filter,
                    );
                    filter = coding.filter;
                    filter.iir.state = None;
                    total += cost;
                }
                assert_eq!(trial(&history, mode), total, "{mode:?}");
            }
        }
    }

    #[test]
    fn prefilter_matches_the_recurrence_from_rest() {
        let signal: Vec<_> = tone(552, 11.0, 2_000_000.0)
            .into_iter()
            .map(f64::from)
            .collect();
        for taps in SECOND_FILTERS {
            let mut got = vec![0.0; signal.len()];
            prefilter(&signal, taps, &mut got);
            for (i, &x) in signal.iter().enumerate() {
                let mut expected = x;
                for (j, tap) in taps.iter().take(i).enumerate() {
                    expected -= tap * got[i - j - 1];
                }
                assert_eq!(got[i].to_bits(), expected.to_bits());
            }
        }
    }

    /// Uniform noise of `bits` bits, both signs.
    fn uniform(state: &mut u32, bits: u32) -> Vec<i32> {
        (0..40)
            .map(|_| {
                *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (*state as i32) >> (32 - bits)
            })
            .collect()
    }

    /// The price of a coding in force is what the format says it is, and it is
    /// refused exactly where a residual would not fit.
    #[test]
    fn a_coding_in_force_is_priced_as_it_would_be_written() {
        let mut noise = 11u32;
        let (mut held, mut refused) = (0, 0);
        for bits in 1..=24 {
            let mut blocks = vec![uniform(&mut noise, bits), vec![0; 40]];
            // One sign only, and the exact edges of a width.
            blocks.push(blocks[0].iter().map(|x| x | 1).map(i32::abs).collect());
            blocks.push(blocks[0].iter().map(|x| -(x | 1).abs()).collect());
            for edge in [8, 9, 15] {
                let peak = ((i64::from(edge) << bits) / 2).min(8_388_607) as i32;
                blocks.extend([-1, 0, 1].map(|d| vec![peak + d; 40]));
                blocks.extend([-1, 0, 1].map(|d| vec![-peak + d; 40]));
            }
            for block in blocks {
                for codebook in 0..=3 {
                    for width in 0..=24 {
                        let got = cost_as_held(codebook, width, &block);
                        assert_eq!(got, huffman::cost(codebook, width, 0, &block));
                        held += usize::from(got.is_some());
                        refused += usize::from(got.is_none());
                    }
                }
            }
        }
        assert!(held > 1000 && refused > 1000);
    }

    /// A block that keeps its filter keeps its coding too, unless another
    /// saves more than saying so is charged — with a filter in force and
    /// without one, which is a filter kept like any other.
    #[test]
    fn a_kept_filter_keeps_its_coding_unless_restating_it_pays() {
        let speaking = crate::rate::SPEAKING;
        let first = Filter {
            fir: describe(&[1 << 12, 0, 0, 0, 0, 0, 0, 0], 1),
            iir: Taps::default(),
            shift: 13,
        };
        for in_force in [Filter::default(), first] {
            let mut noise = 5u32;
            let (mut silent, mut dearer, mut spoken) = (0, 0, 0);
            for round in 0..600 {
                // Peaked, so that the codebooks are close, at every scale.
                let parts: [_; 4] = std::array::from_fn(|_| uniform(&mut noise, 6 + round % 14));
                let samples: Vec<i32> = (0..40)
                    .map(|i| parts.iter().map(|p| p[i]).sum::<i32>() * (8 + round as i32 % 9) / 16)
                    .collect();
                let mut kept = [0i32; 40];
                fill_residuals(&in_force, &State::default(), &samples, &mut kept);
                let (book, width, best) = best_entropy(&kept).unwrap();
                for stated in [
                    (book, width + 1),
                    (book % 3 + 1, width),
                    (3, width),
                    (0, 24),
                ] {
                    let mut residuals = [0i32; 40];
                    let (coding, cost) = choose_prepared(
                        None,
                        &[],
                        State::default(),
                        &samples,
                        &mut residuals,
                        &in_force,
                        Some(stated),
                        None,
                        &mut Runs::new(),
                    );
                    if coding.filter != in_force {
                        continue;
                    }
                    assert_eq!(residuals, kept);
                    let description = if in_force.fir.order == 0 {
                        in_force.cost_bits()
                    } else {
                        0
                    };
                    let chosen = (coding.codebook, coding.huff_lsbs);
                    match cost_as_held(stated.0, stated.1, &kept) {
                        Some(bits) if bits <= best + speaking => {
                            assert_eq!(chosen, stated);
                            assert_eq!(cost, bits + description);
                            silent += 1;
                            dearer += usize::from(bits > best);
                        }
                        _ => {
                            assert_eq!(chosen, (book, width));
                            assert_eq!(cost, best + speaking + description);
                            spoken += 1;
                        }
                    }
                }
            }
            assert!(
                silent > 20 && dearer > 20 && spoken > 20,
                "{silent} {dearer} {spoken}"
            );
        }
    }

    /// Everything but the coding in force is charged alike, so the cheapest of
    /// a block costs what it did without the charge and the charge on top, or
    /// what keeping everything costs. Walked through every second filter, over
    /// a signal that changes enough for filters to be taken, kept and dropped.
    #[test]
    fn speaking_is_charged_to_every_candidate_alike() {
        let mut noise = 23u32;
        let mut signal = Vec::new();
        for unit in 0..160 {
            let scale = [3, 7, 12, 17, 5][unit / 8 % 5];
            let hiss = uniform(&mut noise, scale);
            let swell = [0.0, 40_000.0, 30.0, 3_000_000.0][unit / 6 % 4];
            signal.extend(hiss.iter().enumerate().map(|(i, x)| {
                let at = (unit * 40 + i) as f64;
                x + (swell * (at / 19.0).sin()) as i32
            }));
        }
        // Kept in silence, a filter taken, one kept but restated, one dropped.
        let mut seen = [0; 4];
        for second in std::iter::once(None).chain((0..SECOND_FILTERS.len()).map(Some)) {
            let mut held = crate::model::Held::default();
            let mut tail = [0i32; 40];
            for at in (FIT_CONTEXT..signal.len()).step_by(40) {
                let Some(samples) = signal.get(at..at + 40) else {
                    break;
                };
                let past = &signal[..at];
                let state = state_from(past, &tail);
                let in_force = held.in_force();
                let stated = (held.codebook, held.huff_lsbs);
                let mut free = [0i32; 40];
                let (unstated, cheapest) =
                    choose_with(second, past, state, samples, &mut free, &in_force);
                let mut kept = [0i32; 40];
                let width = fill_residuals(&in_force, &state, samples, &mut kept);
                let empty = in_force.fir.order == 0 && in_force.iir.order == 0;
                let silent = (empty || width <= MAX_HUFF_LSBS)
                    .then(|| cost_as_held(stated.0, stated.1, &kept))
                    .flatten()
                    .map_or(usize::MAX, |b| {
                        b + if empty { in_force.cost_bits() } else { 0 }
                    });

                let mut residuals = [0i32; 40];
                let (coding, cost) = choose_prepared(
                    second,
                    past,
                    state,
                    samples,
                    &mut residuals,
                    &in_force,
                    Some(stated),
                    None,
                    &mut Runs::new(),
                );
                let spoken = cheapest + crate::rate::SPEAKING;
                assert_eq!(cost, silent.min(spoken), "{second:?} at {at}");
                if silent < spoken {
                    assert!(!held.restates(&coding));
                    assert_eq!(residuals, kept);
                    seen[0] += 1;
                } else if spoken < silent {
                    assert_eq!(coding, unstated);
                    assert_eq!(residuals, free);
                    let none = coding.filter == Filter::default();
                    seen[if none && !empty {
                        3
                    } else if coding.filter == in_force {
                        2
                    } else {
                        1
                    }] += 1;
                }
                held.state(&coding);
                tail = residuals;
            }
        }
        assert!(seen.iter().all(|&n| n > 5), "{seen:?}");
    }

    #[test]
    fn silence_is_not_a_filter() {
        let samples = vec![0i32; 40];
        let mut residuals = vec![0i32; 40];
        let (coding, _) = choose(
            &[],
            State::default(),
            &samples,
            &mut residuals,
            &Filter::default(),
        );
        assert_eq!(coding.filter.fir.order, 0);
        assert_eq!(coding.filter.iir.order, 0);
        assert_eq!(coding.codebook, huffman::NONE);
        assert_eq!(
            coding.huff_lsbs, 0,
            "a silent channel should cost no bits at all"
        );
    }

    /// The coefficient fields have hard limits, and a stream that breaks them
    /// is rejected outright rather than decoded wrongly.
    #[test]
    fn coefficient_fields_stay_inside_what_the_format_allows() {
        let mut state = 0x9e37_79b9u32;
        for _ in 0..200 {
            let samples: Vec<i32> = (0..40)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 9) as i32 & 0x000f_ffff) - 0x0008_0000
                })
                .collect();
            let mut residuals = vec![0i32; 40];
            let (coding, _) = choose(
                &[],
                State::default(),
                &samples,
                &mut residuals,
                &Filter::default(),
            );
            let filter = coding.filter;
            assert!(filter.fir.order <= MAX_ORDER);
            assert!(filter.iir.order <= MAX_IIR_ORDER);
            assert!(coding.huff_lsbs < 32, "huff_lsbs is five bits");
            if filter.fir.order > 0 || filter.iir.order > 0 {
                assert!(
                    (crate::lpc::MIN_SHIFT..16).contains(&filter.shift),
                    "shift {} is outside what decoders accept",
                    filter.shift
                );
            }
            for taps in [&filter.fir, &filter.iir] {
                if taps.order == 0 {
                    continue;
                }
                assert!((1..=16).contains(&taps.coeff_bits));
                assert!(
                    taps.coeff_bits + taps.coeff_shift <= 16,
                    "{} + {} exceeds the format's limit",
                    taps.coeff_bits,
                    taps.coeff_shift
                );
                assert!(taps.coeff_shift <= 7, "coeff_shift is three bits");
                for coefficient in &taps.coefficients[..taps.order] {
                    let stored = coefficient >> taps.coeff_shift;
                    assert_eq!(
                        stored << taps.coeff_shift,
                        *coefficient,
                        "a coefficient did not survive being factored"
                    );
                    let limit = 1i32 << (taps.coeff_bits - 1);
                    assert!(
                        (-limit..limit).contains(&stored),
                        "{stored} does not fit {} signed bits",
                        taps.coeff_bits
                    );
                    assert_ne!(*coefficient, -32768, "a value decoders reject");
                }
            }
        }
    }

    /// `pick_second` as it was before its trials could be run as one list
    /// across channels, kept as what the pieces it is now made of have to
    /// agree with — one trial after another, the same strict `<`. Verbatim,
    /// the margin's division included.
    #[allow(clippy::manual_checked_ops)]
    fn pick_second_as_it_was(
        history: &[i32],
        current: Option<usize>,
        effort: Effort,
        restart: u64,
    ) -> Option<usize> {
        if history.len() < TRIAL_BLOCKS * TRIAL_SIZE + FIT_CONTEXT {
            return None;
        }
        let candidates: &[usize] = match effort {
            Effort::Full | Effort::Thorough => &[0, 1, 2, 3],
            Effort::Fast if restart % 2 == 1 => return current,
            Effort::Fast => &[FAST_DESIGN],
        };
        let costs: Vec<usize> = std::iter::once(None)
            .chain(candidates.iter().map(|index| Some(*index)))
            .map(|mode| trial(history, mode))
            .collect();
        let mut best = None;
        let mut best_cost = costs[0];
        for (&index, &cost) in candidates.iter().zip(&costs[1..]) {
            if cost
                + if TRIAL_MARGIN == 0 {
                    0
                } else {
                    cost / TRIAL_MARGIN
                }
                < best_cost
            {
                best_cost = cost;
                best = Some(index);
            }
        }
        best
    }

    #[test]
    fn the_second_filter_is_picked_as_it_was_before_its_trials_came_apart() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let needed = TRIAL_BLOCKS * TRIAL_SIZE + FIT_CONTEXT;
        let poles = [
            (1.8, 0.85),
            (1.5, 0.6),
            (0.9, 0.1),
            (1.72, 0.77),
            (0.0, 0.0),
        ];
        let mut seen = std::collections::BTreeSet::new();
        for (case, (a, b)) in poles.iter().enumerate() {
            for length in [needed - 1, needed, needed + 37] {
                let loud = f64::from(1u32 << (4 + 3 * case as u32));
                let (mut one, mut two) = (0.0f64, 0.0f64);
                let history: Vec<i32> = (0..length)
                    .map(|_| {
                        let excite = ((next() >> 52) as f64 - 2048.0) * loud / 2048.0;
                        let value = a * one - b * two + excite;
                        two = one;
                        one = value;
                        value.round().clamp(-8_388_608.0, 8_388_607.0) as i32
                    })
                    .collect();
                for effort in [Effort::Full, Effort::Fast] {
                    for restart in 0..2u64 {
                        for current in [None, Some(0), Some(3)] {
                            let now = pick_second(&history, current, effort, restart);
                            let was = pick_second_as_it_was(&history, current, effort, restart);
                            assert_eq!(
                                now, was,
                                "poles {a} {b}, {length} samples, {effort:?}, restart {restart}"
                            );
                            seen.insert(now);
                        }
                    }
                }
            }
        }
        assert!(seen.len() >= 3, "the picks should differ: {seen:?}");

        // Silence costs the same in every mode, and a tie goes to the mode
        // before it: no second filter at all.
        let silent = vec![0i32; needed + 40];
        for effort in [Effort::Full, Effort::Fast] {
            for restart in 0..2u64 {
                let now = pick_second(&silent, Some(2), effort, restart);
                let was = pick_second_as_it_was(&silent, Some(2), effort, restart);
                assert_eq!(now, was, "silence, {effort:?}, restart {restart}");
            }
        }
        assert_eq!(pick_second(&silent, Some(2), Effort::Full, 0), None);
    }
}
