// SPDX-License-Identifier: GPL-3.0-or-later
//
// Carries material ported from FFmpeg, which is licensed under the GNU Lesser
// General Public License, version 2.1 or later, and is used here under the
// GPL-3.0-or-later of this project as that licence permits:
//   libavcodec/dcaadpcm.c, dcaadpcm.h — Copyright (C) 2017 Daniil Cherednik
//   libavcodec/dca_core.h (ff_dca_core_dequantize), dcamath.h — Copyright (C) 2016 foo86
// What was taken and what was changed is recorded in docs/provenance.md.

//! Subband ADPCM: choosing a predictor, and coding against it exactly as the
//! decoder will reconstruct.
//!
//! A core subband may be coded as the error of a fourth-order prediction from
//! its own past, the predictor named by a 12-bit index into a fixed codebook
//! of 4096. Choosing one is a search over the codebook for the smallest
//! prediction error on the frame's samples; using one means quantising each
//! error and feeding the *dequantised* value back, so that the encoder's
//! history is the decoder's.

use crate::tables::{ADPCM_COEFFS, ADPCM_VB, SoftFloat};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, mpsc};

/// Subband samples per frame.
const LEN: usize = 16;

/// `norm__`: round away `bits` bits; nothing when `bits` is not positive.
/// The result is truncated to 32 bits, as FFmpeg's is.
#[inline(always)]
pub(crate) fn norm(a: i64, bits: i32) -> i32 {
    if bits > 0 {
        ((a + (1i64 << (bits - 1))) >> bits) as i32
    } else {
        a as i32
    }
}

/// `mul32`: the high half of a 32 × 32 product, rounded.
#[inline(always)]
pub(crate) fn mul32(a: i32, b: i32) -> i32 {
    norm(i64::from(a) * i64::from(b), 32)
}

/// [`mul32`] from the unsigned product of the two words, which a vector
/// unit has: a signed word is its unsigned one less 2^32 when negative, so
/// the signed product is the unsigned one less 2^32 times each operand that
/// the other's sign takes away — a difference in the high half alone, which
/// is all that `mul32` keeps. The same value for every pair.
#[inline(always)]
pub(crate) fn mul32_unsigned(a: i32, b: i32) -> i32 {
    let product = u64::from(a as u32) * u64::from(b as u32) + (1 << 31);
    let high = (product >> 32) as u32;
    let a_short = if b < 0 { a as u32 } else { 0 };
    let b_short = if a < 0 { b as u32 } else { 0 };
    high.wrapping_sub(a_short).wrapping_sub(b_short) as i32
}

/// `clip23`: saturate to 24 bits signed.
#[inline(always)]
pub(crate) fn clip23(a: i32) -> i32 {
    a.clamp(-(1 << 23), (1 << 23) - 1)
}

/// `av_log2`: the index of the highest set bit, nought for nought.
#[inline(always)]
pub(crate) fn log2(x: u32) -> i32 {
    31 - (x | 1).leading_zeros() as i32
}

/// `quantize_value`: `value · quant`, rounded to the nearest level.
#[inline(always)]
pub(crate) fn quantize_value(value: i32, quant: SoftFloat) -> i32 {
    let offset = 1i32 << (quant.e - 1);
    mul32(value, quant.m).wrapping_add(offset) >> quant.e
}

/// `ff_dca_core_dequantize` without the residual form: what the decoder
/// makes of quantised values, at the step size and scale factor they were
/// coded with.
pub(crate) fn dequantize(output: &mut [i32], input: &[i32], step_size: i32, scale: i32) {
    let mut step_scale = i64::from(step_size) * i64::from(scale);
    let mut shift = 0;
    if step_scale > 1 << 23 {
        shift = log2((step_scale >> 23) as u32) + 1;
        step_scale >>= shift;
    }
    for (o, &i) in output.iter_mut().zip(input) {
        *o = clip23(norm(i64::from(i) * step_scale, 22 - shift));
    }
}

/// `ff_dcaadpcm_predict`: the prediction of the sample after `input[0..4]`.
#[inline(always)]
pub(crate) fn predict(vq: usize, input: &[i32]) -> i32 {
    let coeff = &ADPCM_VB[vq];
    let mut pred = 0i64;
    for (i, &c) in coeff.iter().enumerate() {
        pred += i64::from(input[ADPCM_COEFFS - 1 - i]) * i64::from(c);
    }
    clip23(norm(pred, 13))
}

/// The predictor search, with each codebook entry's pairwise products
/// computed once.
#[derive(Debug, Clone)]
pub struct Adpcm {
    /// `premultiplied_coeffs`: `a_j · a_k` for `j ≤ k`, doubled off the
    /// diagonal.
    pub(crate) premultiplied: Box<[[i32; 10]; 4096]>,
}

impl Default for Adpcm {
    fn default() -> Self {
        Self::new()
    }
}

impl Adpcm {
    pub fn new() -> Self {
        let mut premultiplied = Box::new([[0i32; 10]; 4096]);
        for (row, vb) in premultiplied.iter_mut().zip(ADPCM_VB.iter()) {
            let mut id = 0;
            for j in 0..ADPCM_COEFFS {
                for k in j..ADPCM_COEFFS {
                    let mut t = i32::from(vb[j]) * i32::from(vb[k]);
                    if j != k {
                        t *= 2;
                    }
                    row[id] = t;
                    id += 1;
                }
            }
        }
        Self { premultiplied }
    }

    /// `ff_dcaadpcm_subband_analysis`: the predictor for a subband, or `None`
    /// when the prediction gains less than 10 dB. `input` is the four
    /// samples of history followed by the frame's sixteen; `diff` receives
    /// the prediction error the choice was made on, scaled as the subband is.
    pub fn subband_analysis(
        &self,
        input: &[i32; LEN + ADPCM_COEFFS],
        diff: &mut [i32; LEN],
    ) -> Option<u16> {
        let mut max = 0u32;
        for &x in input {
            max |= x.wrapping_abs() as u32;
        }
        // Normalise the input to keep the search's products in range.
        let shift_bits = log2(max) - 11;
        let mut input_buffer = [0i32; LEN + ADPCM_COEFFS];
        let mut input_buffer2 = [0i32; LEN + ADPCM_COEFFS];
        for (i, &x) in input.iter().enumerate() {
            input_buffer[i] = norm(i64::from(x), 7);
            input_buffer2[i] = norm(i64::from(x), shift_bits);
        }
        let vq = self.find_best_filter(&input_buffer2);
        evaluate(vq, &input_buffer, diff)
    }

    /// `find_best_filter`: the codebook entry with the least prediction
    /// error energy, by the autocorrelation.
    fn find_best_filter(&self, input: &[i32; LEN + ADPCM_COEFFS]) -> usize {
        let mut corr = [0i64; 15];
        let mut k = 0;
        for i in 0..=ADPCM_COEFFS {
            for j in i..=ADPCM_COEFFS {
                let mut s = 0i64;
                for n in 0..LEN {
                    s += i64::from(input[ADPCM_COEFFS + n - i])
                        * i64::from(input[ADPCM_COEFFS + n - j]);
                }
                corr[k] = s;
                k += 1;
            }
        }
        let mut vq = 0;
        let mut min_err = 1i64 << 62;
        for (i, (a, aa)) in ADPCM_VB.iter().zip(self.premultiplied.iter()).enumerate() {
            let err = apply_filter(a, &corr, aa);
            if err < min_err {
                min_err = err;
                vq = i;
            }
        }
        vq
    }
}

/// What [`Adpcm::subband_analysis`] finds for a subband: the predictor,
/// and the prediction error it was chosen on.
pub(crate) type Found = (Option<u16>, [i32; LEN]);

/// Threads that search for predictors beside the caller, each over its own
/// run of a frame's subbands. A subband's search depends on nothing but its
/// own twenty samples, so where it runs changes nothing it finds.
pub(crate) struct Searchers {
    adpcm: Arc<Adpcm>,
    /// One queue to each thread.
    queues: Vec<mpsc::Sender<Box<Run>>>,
    /// Runs searched, or what a thread that panicked panicked with.
    done: mpsc::Receiver<Searched>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// Runs given back, to hand out again.
    #[allow(clippy::vec_box)]
    spare: Vec<Box<Run>>,
}

/// A run back from a thread, or the panic it ended on: handed on to the
/// caller, whose search panics with it rather than wait for a run that
/// will not come.
type Searched = std::thread::Result<Box<Run>>;

/// A run of subbands to search, from `first`, and what was found.
struct Run {
    first: usize,
    inputs: Vec<[i32; LEN + ADPCM_COEFFS]>,
    found: Vec<Found>,
}

impl Searchers {
    /// Up to `threads` threads searching with `adpcm`; `None` when not one
    /// can be started.
    pub(crate) fn new(adpcm: &Arc<Adpcm>, threads: usize) -> Option<Self> {
        let (finished, done) = mpsc::channel::<Searched>();
        let mut queues = Vec::with_capacity(threads);
        let mut handles = Vec::with_capacity(threads);
        for n in 0..threads {
            let (queue, runs) = mpsc::channel::<Box<Run>>();
            let adpcm = Arc::clone(adpcm);
            let finished = finished.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("predictors-{n}"))
                .spawn(move || {
                    for mut run in runs {
                        let searched = std::panic::catch_unwind(AssertUnwindSafe(|| {
                            let Run { inputs, found, .. } = &mut *run;
                            for (input, (vq, diff)) in inputs.iter().zip(found.iter_mut()) {
                                *vq = adpcm.subband_analysis(input, diff);
                            }
                            // A result for every subband: a run short of
                            // room would leave the caller reading a stale
                            // predictor for the rest as though searched.
                            assert_eq!(inputs.len(), found.len(), "every subband searched");
                        }));
                        let panicked = searched.is_err();
                        if finished.send(searched.map(|()| run)).is_err() || panicked {
                            return;
                        }
                    }
                });
            match spawned {
                Ok(handle) => {
                    queues.push(queue);
                    handles.push(handle);
                }
                Err(_) => break,
            }
        }
        (!handles.is_empty()).then(|| Self {
            adpcm: Arc::clone(adpcm),
            queues,
            done,
            threads: handles,
            spare: Vec::new(),
        })
    }

    /// [`Adpcm::subband_analysis`] of each of `inputs`, into `found`: the
    /// first run here, the others on the threads.
    pub(crate) fn search(&mut self, inputs: &[[i32; LEN + ADPCM_COEFFS]], found: &mut [Found]) {
        debug_assert_eq!(inputs.len(), found.len());
        let per = inputs.len().div_ceil(self.queues.len() + 1);
        let mut out = 0;
        for (k, queue) in self.queues.iter().enumerate() {
            let first = (k + 1) * per;
            if first >= inputs.len() {
                break;
            }
            let end = (first + per).min(inputs.len());
            let mut run = self.spare.pop().unwrap_or_else(|| {
                Box::new(Run {
                    first: 0,
                    inputs: Vec::with_capacity(per),
                    found: Vec::with_capacity(per),
                })
            });
            run.first = first;
            run.inputs.clear();
            run.inputs.extend_from_slice(&inputs[first..end]);
            run.found.clear();
            run.found.resize(end - first, (None, [0; LEN]));
            queue
                .send(run)
                .expect("a searcher runs as long as the encoder");
            out += 1;
        }
        let here = per.min(inputs.len());
        for (input, (vq, diff)) in inputs[..here].iter().zip(&mut found[..here]) {
            *vq = self.adpcm.subband_analysis(input, diff);
        }
        for _ in 0..out {
            let searched = self
                .done
                .recv()
                .expect("every searcher gives its run back, or its panic");
            let run = searched.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            found[run.first..][..run.found.len()].copy_from_slice(&run.found);
            self.spare.push(run);
        }
    }
}

impl Drop for Searchers {
    fn drop(&mut self) {
        // Closing the queues is what stops the threads.
        self.queues.clear();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// `apply_filter`: the prediction error energy of one predictor, from the
/// autocorrelation.
#[inline(always)]
fn apply_filter(a: &[i16; ADPCM_COEFFS], corr: &[i64; 15], aa: &[i32; 10]) -> i64 {
    let mut err = corr[0];
    let mut tmp = 0i64;
    for i in 0..ADPCM_COEFFS {
        tmp += i64::from(a[i]) * corr[1 + i];
    }
    let tmp = i64::from(norm(tmp, 13));
    err -= tmp + tmp;
    let mut tmp = 0i64;
    for i in 0..10 {
        tmp += corr[5 + i] * i64::from(aa[i]);
    }
    err += i64::from(norm(tmp, 26));
    err.abs()
}

/// `calc_prediction_gain`: signal energy over error energy, and the error;
/// −1 when there is no error at all.
fn prediction_gain(vq: usize, input: &[i32; LEN + ADPCM_COEFFS], out: &mut [i32; LEN]) -> i64 {
    let mut signal = 0i64;
    let mut error_energy = 0i64;
    for i in 0..LEN {
        let error = input[ADPCM_COEFFS + i].wrapping_sub(predict(vq, &input[i..]));
        out[i] = error;
        signal += i64::from(input[ADPCM_COEFFS + i]) * i64::from(input[ADPCM_COEFFS + i]);
        error_energy += i64::from(error) * i64::from(error);
    }
    if error_energy == 0 {
        return -1;
    }
    signal / error_energy
}

/// `ff_dcaadpcm_do_real`: quantise a subband's prediction error, the
/// prediction made from the reconstructed past, and return the history the
/// next frame starts from.
#[allow(clippy::too_many_arguments)]
pub(crate) fn code_subband(
    vq: usize,
    quant: SoftFloat,
    scale_factor: i32,
    step_size: i32,
    prev_hist: &[i32; ADPCM_COEFFS],
    input: &[i32],
    next_hist: &mut [i32; ADPCM_COEFFS],
    out: &mut [i32; LEN],
    peak: i32,
) {
    let mut work = [0i32; LEN + ADPCM_COEFFS];
    work[..ADPCM_COEFFS].copy_from_slice(prev_hist);
    for i in 0..LEN {
        work[ADPCM_COEFFS + i] = predict(vq, &work[i..]);
        let delta = i64::from(input[i]) - (i64::from(work[ADPCM_COEFFS + i]) << 7);
        out[i] = quantize_value(delta.clamp(-i64::from(peak), i64::from(peak)) as i32, quant);
        let mut dequantised = [0i32; 1];
        dequantize(&mut dequantised, &out[i..=i], step_size, scale_factor);
        work[ADPCM_COEFFS + i] = work[ADPCM_COEFFS + i].wrapping_add(dequantised[0]);
    }
    next_hist.copy_from_slice(&work[LEN..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A search thread that panics makes the search panic too, rather than
    /// leave it waiting for a run that will not come while the other
    /// threads keep their way back open.
    #[test]
    fn a_searcher_that_panics_makes_the_search_panic() {
        let adpcm = Arc::new(Adpcm::new());
        let Some(mut searchers) = Searchers::new(&adpcm, 3) else {
            // No thread could be started: nothing to panic.
            return;
        };
        // A run with a subband more than it has room for: the first thread
        // searches the others, then panics — by when the search has handed
        // it its own run, which it will never give back.
        let broken = Box::new(Run {
            first: 0,
            inputs: vec![[1 << 12; LEN + ADPCM_COEFFS]; 2000],
            found: vec![(None, [0; LEN]); 1999],
        });
        searchers.queues[0].send(broken).unwrap();
        let (ended, end) = mpsc::channel();
        std::thread::spawn(move || {
            let inputs = [[1 << 12; LEN + ADPCM_COEFFS]; 40];
            let mut found = [(None, [0; LEN]); 40];
            let searched = std::panic::catch_unwind(AssertUnwindSafe(|| {
                searchers.search(&inputs, &mut found);
            }));
            let _ = ended.send(searched.is_err());
        });
        let panicked = end
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("the search ends");
        assert!(panicked, "the search panics");
    }
}

pub(crate) fn evaluate(
    vq: usize,
    input_buffer: &[i32; LEN + ADPCM_COEFFS],
    diff: &mut [i32; LEN],
) -> Option<u16> {
    // FFmpeg's gain is unsigned there, so a prediction without error —
    // a silent subband — reads as an infinite gain and is taken.
    let gain = prediction_gain(vq, input_buffer, diff) as u64;
    if gain < 10 {
        return None;
    }
    for d in diff.iter_mut() {
        *d <<= 7;
    }
    Some(vq as u16)
}
