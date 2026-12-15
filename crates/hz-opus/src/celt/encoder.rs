/* Adapted from opus1 0.3.0, src/celt.rs.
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

use crate::celt::Error;
use crate::celt::analysis::{AnalysisInfo, LEAK_BANDS};
use crate::celt::bands::{
    SPREAD_NONE, SPREAD_NORMAL, compute_band_energies, haar1, normalise_bands, spreading_decision,
};
use crate::celt::mathops::{celt_exp2, celt_log2, mac, mac_f64};
use crate::celt::modes::{CeltMode, SPREAD_ICDF, TAPSET_ICDF, TF_SELECT_TABLE, TRIM_ICDF};
use crate::celt::quant_bands::{
    quant_coarse_energy_advanced, quant_energy_finalise, quant_fine_energy,
};
use crate::celt::range_coder::RangeCoder;
use crate::celt::rate::{BITRES, clt_compute_allocation};

use crate::celt::fixedvec::FixedVec;

use crate::celt::{OPUS_BITRATE_MAX, bitrate_to_bits};

// --- Heap-free buffer capacity constants (all sized for the worst case:
//     2 channels, 48 kHz, max frame). Runtime construction uses smaller logical
//     lengths when fewer channels / bands are active; the FixedVec tracks that. ---

const CELT_MAX_CHANNELS: usize = 2;

const CELT_NB_EBANDS: usize = 21;

const CELT_NB_X_CH: usize = CELT_NB_EBANDS * CELT_MAX_CHANNELS;

const CELT_OVERLAP: usize = 120;

const CELT_IN_MEM: usize = CELT_MAX_CHANNELS * CELT_OVERLAP;

const CELT_ENC_MAX_FRAME: usize = 960;

const CELT_BUFSTRIDE: usize = (CELT_ENC_MAX_FRAME + CELT_OVERLAP) * CELT_MAX_CHANNELS;

const CELT_FRAME_X_CH: usize = CELT_ENC_MAX_FRAME * CELT_MAX_CHANNELS;

const CELT_W_FREQ: usize = CELT_FRAME_X_CH + 4;

const CELT_W_X_ENC: usize = CELT_FRAME_X_CH + STRIDE_ACCESS_PAD;

const PREFILTER_STRIDE: usize = COMBFILTER_MAXPERIOD + CELT_ENC_MAX_FRAME;

const CELT_PREFILTER_BUF: usize = CELT_MAX_CHANNELS * PREFILTER_STRIDE;

const CELT_PREFILTER_PITCH: usize = (COMBFILTER_MAXPERIOD + CELT_ENC_MAX_FRAME) >> 1;

#[allow(clippy::too_many_arguments)]
fn compute_mdcts(
    mode: &CeltMode,
    short_blocks: bool,
    in_buf: &[f32],
    buf_stride: usize,
    freq: &mut [f32],
    frame_size: usize,
    channels: usize,
    cc: usize,
    lm: usize,
    upsample: usize,
) {
    let overlap = mode.overlap;
    for c in 0..cc {
        let input = &in_buf[c * buf_stride..(c + 1) * buf_stride];
        let out = &mut freq[c * frame_size..];
        super::mdct::forward(
            &input[..frame_size + overlap],
            &mut out[..frame_size],
            short_blocks,
        )
        .expect("standard frame");
    }
    let _ = lm;
    if cc == 2 && channels == 1 {
        let (mono, second) = freq[..2 * frame_size].split_at_mut(frame_size);
        for (m, &s) in mono.iter_mut().zip(second.iter()) {
            *m = 0.5 * *m + 0.5 * s;
        }
    }
    upsample_scale_zero(freq, frame_size, upsample, channels);
}

pub(crate) fn upsample_scale_zero(
    freq: &mut [f32],
    frame_size: usize,
    upsample: usize,
    channels: usize,
) {
    if upsample <= 1 {
        return;
    }
    let bound = frame_size / upsample;
    for c in 0..channels {
        let base = c * frame_size;
        for v in freq[base..base + bound].iter_mut() {
            *v *= upsample as f32;
        }
        freq[base + bound..base + frame_size].fill(0.0);
    }
}

#[inline(always)]
fn sum_abs(x: &[f32]) -> f32 {
    x.iter().map(|&v| v.abs()).sum()
}

#[inline]
fn max_abs_scalar(x: &[f32], init: f32) -> f32 {
    let mut m = init;
    for &v in x {
        let v = v.abs();
        if v > m {
            m = v;
        }
    }
    m
}

#[inline]
pub(crate) fn max_abs(x: &[f32], init: f32) -> f32 {
    max_abs_scalar(x, init)
}

#[allow(clippy::too_many_arguments)]
fn preemphasis_input(
    pcm: &[f32],
    cc: usize,
    in_buf: &mut [f32],
    buf_stride: usize,
    overlap: usize,
    upsample: usize,
    coef: f32,
    mem: &mut [f32],
) {
    let n = pcm.len() / cc;

    debug_assert_eq!(upsample, 1);
    for c in 0..cc {
        let start = buf_stride * c + overlap;
        for (frame, dst) in pcm.chunks_exact(cc).zip(&mut in_buf[start..start + n]) {
            let v = frame[c] * 32768.;
            *dst = v - mem[c];
            mem[c] = v * coef;
        }
    }
}
#[derive(Clone, Copy, Default)]
struct TransientForward {
    mem0: f32,
    mem1: f32,
    smooth: f32,
    mean: f32,
}

impl TransientForward {
    #[inline(always)]
    fn step(&mut self, xa: f32, xb: f32, blank: bool, forward_decay: f32, keep: f32) -> f32 {
        let mut ya = self.mem0 + xa;
        let mem00 = self.mem0;
        self.mem0 = self.mem0 - xa + 0.5 * self.mem1;
        self.mem1 = xa - mem00;

        let mut yb = self.mem0 + xb;
        let mem00 = self.mem0;
        self.mem0 = self.mem0 - xb + 0.5 * self.mem1;
        self.mem1 = xb - mem00;

        if blank {
            ya = 0.0;
            yb = 0.0;
        }
        // C: x2 = PSHR32(MULT16_16(a,a) + MULT16_16(b,b), 4), and
        // mean += PSHR32(x2, 12). Both shifts are identities in float.
        let x2 = mac(yb * yb, ya, ya);
        self.mean += x2;
        self.smooth = mac(x2, keep, self.smooth);
        forward_decay * self.smooth
    }
}

const TRANSIENT_BLANK_STEPS: usize = 6;

#[inline(always)]
fn transient_backward_step(e: &mut f32, mem: &mut f32, max_e: &mut f32) {
    *mem = mac(*e, 0.875, *mem);
    *e = 0.125 * *mem;
    if *e > *max_e {
        *max_e = *e;
    }
}

#[derive(Clone, Copy, Default)]
struct TransientPasses {
    mean: [f32; 2],
    max_e: [f32; 2],
}

fn transient_passes(
    input: &[f32],
    len: usize,
    channels: usize,
    allow_weak_transients: bool,
    envelope: &mut [f32],
    mix: &mut [f32],
) -> (TransientPasses, ToneSums) {
    let forward_decay = if allow_weak_transients {
        0.03125f32
    } else {
        0.0625f32
    };
    let keep = 1.0 - forward_decay;

    let len2 = len / 2;
    debug_assert!((1..=2).contains(&channels));
    let input = &input[..channels * len];
    let envelope = &mut envelope[..channels * len2];

    // Forward pass, then backward pass. `fwd[c].mean` and `max_e[c]` are
    // the results for channel `c`, next to its part of `envelope`.
    //
    // A step of the forward loop takes samples `2 * i` and `2 * i + 1`. The
    // sums for the tone detector need two samples more, so the loop runs on
    // windows of four samples, two samples apart. These end one step
    // early. `done` counts the steps of the loop; the code after it does
    // what is left.
    let mut fwd = [TransientForward::default(); 2];
    let mut max_e = [0.0f32; 2];
    let mut tone = ToneSums::default();
    let mut done = 0usize;
    if channels == 2 {
        let (in0, in1) = input.split_at(len);
        let (env0, env1) = envelope.split_at_mut(len2);
        let mix = &mut mix[..len];
        let [f0, f1] = &mut fwd;
        let windows = in0.windows(4).step_by(2).zip(in1.windows(4).step_by(2));
        let mix_pairs = mix.chunks_exact_mut(2);
        let outputs = env0.iter_mut().zip(env1.iter_mut()).zip(mix_pairs);
        for (i, ((a, b), ((e0, e1), m))) in windows.zip(outputs).enumerate() {
            let x0 = 0.5 * (a[0] + b[0]);
            let x1 = 0.5 * (a[1] + b[1]);
            let x2 = 0.5 * (a[2] + b[2]);
            let x3 = 0.5 * (a[3] + b[3]);
            tone.add(x0, x1, x2);
            tone.add(x1, x2, x3);
            m[0] = x0;
            m[1] = x1;
            let blank = i < TRANSIENT_BLANK_STEPS;
            *e0 = f0.step(a[0], a[1], blank, forward_decay, keep);
            *e1 = f1.step(b[0], b[1], blank, forward_decay, keep);
            done = i + 1;
        }
        for i in done..len2 {
            let blank = i < TRANSIENT_BLANK_STEPS;
            env0[i] = f0.step(in0[2 * i], in0[2 * i + 1], blank, forward_decay, keep);
            env1[i] = f1.step(in1[2 * i], in1[2 * i + 1], blank, forward_decay, keep);
        }
        for i in 2 * done..len {
            mix[i] = 0.5 * (in0[i] + in1[i]);
        }
        for i in 2 * done..len.saturating_sub(2) {
            tone.add(mix[i], mix[i + 1], mix[i + 2]);
        }

        let mut mem = [0.0f32; 2];
        let [mem0, mem1] = &mut mem;
        let [max0, max1] = &mut max_e;
        for (e0, e1) in env0.iter_mut().rev().zip(env1.iter_mut().rev()) {
            transient_backward_step(e0, mem0, max0);
            transient_backward_step(e1, mem1, max1);
        }
    } else {
        let f0 = &mut fwd[0];
        for (i, (w, e0)) in input
            .windows(4)
            .step_by(2)
            .zip(envelope.iter_mut())
            .enumerate()
        {
            tone.add(w[0], w[1], w[2]);
            tone.add(w[1], w[2], w[3]);
            *e0 = f0.step(w[0], w[1], i < TRANSIENT_BLANK_STEPS, forward_decay, keep);
            done = i + 1;
        }
        for i in done..len2 {
            let blank = i < TRANSIENT_BLANK_STEPS;
            envelope[i] = f0.step(input[2 * i], input[2 * i + 1], blank, forward_decay, keep);
        }
        for i in 2 * done..len.saturating_sub(2) {
            tone.add(input[i], input[i + 1], input[i + 2]);
        }

        let mut mem = 0.0f32;
        for e0 in envelope.iter_mut().rev() {
            transient_backward_step(e0, &mut mem, &mut max_e[0]);
        }
    }

    let passes = TransientPasses {
        mean: [fwd[0].mean, fwd[1].mean],
        max_e,
    };
    (passes, tone)
}

#[allow(clippy::too_many_arguments)]
fn transient_decision(
    passes: &TransientPasses,
    envelope: &[f32],
    len: usize,
    channels: usize,
    tf_estimate: &mut f32,
    tf_chan: &mut usize,
    allow_weak_transients: bool,
    weak_transient: &mut bool,
    _tone_freq: f32,
    toneishness: f32,
) -> bool {
    let mut mask_metric = 0.0f32;
    *weak_transient = false;
    let len2 = len / 2;
    let envelope = &envelope[..channels * len2];

    for c in 0..channels {
        let tmp2 = &envelope[c * len2..(c + 1) * len2];
        let max_e = passes.max_e[c];
        let mut mean = passes.mean[c];

        // C: celt_sqrt(mean * maxE*.5*len2). The product of the two floats
        // is rounded to float. The constant .5 is a double, so the rest and
        // the square root are computed in double precision.
        mean = (f64::from(mean * max_e) * 0.5 * len2 as f64).sqrt() as f32;
        // C (float build): norm = len2 / (EPSILON + mean)  [EPSILON = 1e-15f]
        let norm = (len2 as f32) / (1e-15 + mean);

        // C computes the harmonic mean with INTEGER arithmetic (mask_metric and
        // unmask are opus_int32; the 64/6 scaling is an integer division).
        let mut unmask: i32 = 0;
        for i in (12..(len2 - 5)).step_by(4) {
            let id = (64.0 * norm * (tmp2[i] + 1e-15)).floor() as i32;
            let id = id.clamp(0, 127) as usize;
            unmask += INV_TABLE[id] as i32;
        }

        unmask = 64 * unmask * 4 / (6 * (len2 as i32 - 17));
        if (unmask as f32) > mask_metric {
            *tf_chan = c;
            mask_metric = unmask as f32;
        }
    }

    let mut is_transient = mask_metric > 200.0;

    if toneishness > 0.98 && _tone_freq < 0.026 {
        is_transient = false;
        mask_metric = 0.0;
    }
    // C 454-459: at low bitrates, a "weak transient" is coded with long
    // blocks and a finer time resolution instead, to avoid a partial collapse.
    if allow_weak_transients && is_transient && mask_metric < 600.0 {
        is_transient = false;
        *weak_transient = true;
    }

    // C (celt_encoder.c:460-461): tf_max = max(0, sqrt(27*mask_metric) - 42);
    // tf_estimate = sqrt(max(0, 0.0069*min(163, tf_max) - 0.139))  [float build]
    //
    // `MULT16_16` rounds the product to float. The constant 0.139
    // (`QCONST32` is no conversion in float) is a double, so the
    // subtraction and the square root are computed in double precision.
    let tf_max = ((27.0 * mask_metric).sqrt() - 42.0).max(0.0);
    let x = f64::from(0.0069f32 * tf_max.min(163.0)) - 0.139;
    *tf_estimate = (if x > 0.0 { x } else { 0.0 }).sqrt() as f32;

    is_transient
}

fn patch_transient_decision(
    new_e: &[f32],
    old_e: &[f32],
    nb_ebands: usize,
    start: usize,
    end: usize,
    channels: usize,
) -> bool {
    let first = start.max(2);
    if end < first + 2 {
        // libopus never sees so few bands here; the mean below would
        // divide by zero.
        return false;
    }
    let mut spread_old = [0.0f32; CELT_NB_EBANDS];
    // "Apply an aggressive (-6 dB/Bark) spreading function to the old frame
    // to avoid false detection caused by irrelevant bands"
    if channels == 1 {
        spread_old[start] = old_e[start];
        for i in start + 1..end {
            spread_old[i] = (spread_old[i - 1] - 1.0).max(old_e[i]);
        }
    } else {
        spread_old[start] = old_e[start].max(old_e[start + nb_ebands]);
        for i in start + 1..end {
            spread_old[i] = (spread_old[i - 1] - 1.0).max(old_e[i].max(old_e[i + nb_ebands]));
        }
    }
    for i in (start..end - 1).rev() {
        spread_old[i] = spread_old[i].max(spread_old[i + 1] - 1.0);
    }
    // "Compute mean increase"
    let mut mean_diff = 0.0f32;
    for c in 0..channels {
        for i in first..end - 1 {
            let x1 = new_e[i + c * nb_ebands].max(0.0);
            let x2 = spread_old[i].max(0.0);
            mean_diff += (x1 - x2).max(0.0);
        }
    }
    mean_diff /= (channels * (end - 1 - first)) as f32;
    mean_diff > 1.0
}

fn l1_metric(tmp: &[f32], n: usize, lm: i32, bias: f32) -> f32 {
    let tmp = &tmp[..n];

    let mut l1 = 0.0f32;
    for &tv in tmp.iter() {
        l1 += tv.abs();
    }
    l1 + (lm as f32) * bias * l1
}

const MAX_NB_EBANDS: usize = 21;

const MAX_TF_TMP: usize = 176;

#[allow(clippy::too_many_arguments)]
fn tf_analysis(
    mode: &CeltMode,
    len: usize,
    is_transient: bool,
    tf_res: &mut [i32],
    lambda: i32,
    x: &[f32],
    n0: usize,
    lm: i32,
    tf_estimate: f32,
    tf_chan: usize,
    importance: &[i32],
) -> i32 {
    debug_assert!(len <= MAX_NB_EBANDS);
    let mut metric = [0i32; MAX_NB_EBANDS];
    let mut tmp = [0.0f32; MAX_TF_TMP];
    let mut tmp_1 = [0.0f32; MAX_TF_TMP];

    let bias = 0.04 * (-0.25f32).max(0.5 - tf_estimate);

    for (i, metric_i) in metric[..len].iter_mut().enumerate() {
        let n = ((mode.e_bands[i + 1] - mode.e_bands[i]) as usize) << lm;
        let narrow = (mode.e_bands[i + 1] - mode.e_bands[i]) == 1;
        let offset = tf_chan * n0 + ((mode.e_bands[i] as usize) << lm);
        tmp[..n].copy_from_slice(&x[offset..offset + n]);

        let mut l1 = l1_metric(&tmp[..n], n, if is_transient { lm } else { 0 }, bias);
        let mut best_l1 = l1;
        let mut best_level = 0;

        if is_transient && !narrow {
            tmp_1[..n].copy_from_slice(&tmp[..n]);
            haar1(&mut tmp_1[..n], n >> lm, 1 << lm);
            l1 = l1_metric(&tmp_1[..n], n, lm + 1, bias);
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = -1;
            }
        }

        for k in 0..(lm + if is_transient || narrow { 0 } else { 1 }) {
            let b = if is_transient { lm - k - 1 } else { k + 1 };

            haar1(&mut tmp[..n], n >> k, 1 << k);
            l1 = l1_metric(&tmp[..n], n, b, bias);

            if l1 < best_l1 {
                best_l1 = l1;
                best_level = k + 1;
            }
        }

        if is_transient {
            *metric_i = 2 * best_level;
        } else {
            *metric_i = -2 * best_level;
        }

        if narrow && (*metric_i == 0 || *metric_i == -2 * lm) {
            *metric_i -= 1;
        }
    }

    let mut tf_select = 0;
    let mut selcost = [0i32; 2];

    for sel in 0..2 {
        let mut cost0 = importance[0]
            * (metric[0]
                - 2 * TF_SELECT_TABLE[lm as usize][4 * (is_transient as usize) + 2 * sel] as i32)
                .abs();
        let mut cost1 = importance[0]
            * (metric[0]
                - 2 * TF_SELECT_TABLE[lm as usize][4 * (is_transient as usize) + 2 * sel + 1]
                    as i32)
                .abs()
            + if is_transient { 0 } else { lambda };

        for i in 1..len {
            let curr0 = cost0.min(cost1 + lambda);
            let curr1 = (cost0 + lambda).min(cost1);
            cost0 = curr0
                + importance[i]
                    * (metric[i]
                        - 2 * TF_SELECT_TABLE[lm as usize][4 * (is_transient as usize) + 2 * sel]
                            as i32)
                        .abs();
            cost1 = curr1
                + importance[i]
                    * (metric[i]
                        - 2 * TF_SELECT_TABLE[lm as usize]
                            [4 * (is_transient as usize) + 2 * sel + 1]
                            as i32)
                        .abs();
        }
        selcost[sel] = cost0.min(cost1);
    }

    // C: only allow tf_select=1 for transients (celt_encoder.c:787)
    if selcost[1] < selcost[0] && is_transient {
        tf_select = 1;
    }

    // Viterbi forward pass with path storage, then backward pass to
    // reconstruct the optimal tf_res (C celt_encoder.c:789-822).
    let sel = tf_select as usize;
    let mut cost0 = importance[0]
        * (metric[0]
            - 2 * TF_SELECT_TABLE[lm as usize][4 * (is_transient as usize) + 2 * sel] as i32)
            .abs();
    let mut cost1 = importance[0]
        * (metric[0]
            - 2 * TF_SELECT_TABLE[lm as usize][4 * (is_transient as usize) + 2 * sel + 1] as i32)
            .abs()
        + if is_transient { 0 } else { lambda };

    let mut path0 = [0i32; MAX_NB_EBANDS];
    let mut path1 = [0i32; MAX_NB_EBANDS];
    for i in 1..len {
        let from0 = cost0;
        let from1 = cost1 + lambda;
        let curr0 = if from0 < from1 {
            path0[i] = 0;
            from0
        } else {
            path0[i] = 1;
            from1
        };

        let from0 = cost0 + lambda;
        let from1 = cost1;
        let curr1 = if from0 < from1 {
            path1[i] = 0;
            from0
        } else {
            path1[i] = 1;
            from1
        };

        cost0 = curr0
            + importance[i]
                * (metric[i]
                    - 2 * TF_SELECT_TABLE[lm as usize][4 * (is_transient as usize) + 2 * sel]
                        as i32)
                    .abs();
        cost1 = curr1
            + importance[i]
                * (metric[i]
                    - 2 * TF_SELECT_TABLE[lm as usize][4 * (is_transient as usize) + 2 * sel + 1]
                        as i32)
                    .abs();
    }
    tf_res[len - 1] = if cost0 < cost1 { 0 } else { 1 };
    for i in (0..len - 1).rev() {
        tf_res[i] = if tf_res[i + 1] == 1 {
            path1[i + 1]
        } else {
            path0[i + 1]
        };
    }

    tf_select
}

fn tf_encode(
    start: usize,
    end: usize,
    is_transient: bool,
    tf_res: &mut [i32],
    lm: i32,
    mut tf_select: i32,
    rc: &mut RangeCoder,
) -> i32 {
    let mut curr = 0;
    let mut tf_changed = 0;
    let mut logp = if is_transient { 2 } else { 4 };
    let mut budget = rc.storage as i32 * 8;
    let mut tell = rc.tell();

    let tf_select_rsv = if lm > 0 && tell + logp < budget { 1 } else { 0 };
    budget -= tf_select_rsv;

    for tf_res_i in tf_res[start..end].iter_mut() {
        if tell + logp <= budget {
            rc.encode_bit_logp(*tf_res_i ^ curr != 0, logp as u32);
            tell = rc.tell();
            curr = *tf_res_i;
            tf_changed |= curr;
        } else {
            *tf_res_i = curr;
        }
        logp = if is_transient { 4 } else { 5 };
    }

    if tf_select_rsv != 0
        && TF_SELECT_TABLE[lm as usize][4 * (is_transient as usize) + (tf_changed as usize)]
            != TF_SELECT_TABLE[lm as usize][4 * (is_transient as usize) + 2 + (tf_changed as usize)]
    {
        rc.encode_bit_logp(tf_select != 0, 1);
    } else {
        tf_select = 0;
    }

    for tf_res_i in tf_res[start..end].iter_mut() {
        *tf_res_i = TF_SELECT_TABLE[lm as usize]
            [4 * (is_transient as usize) + 2 * (tf_select as usize) + (*tf_res_i as usize)]
            as i32;
    }

    tf_changed
}

fn stereo_analysis(m: &CeltMode, x: &[f32], lm: i32, n0: usize) -> bool {
    // C `EPSILON` of the float build.
    let mut sum_lr = 1e-15f32;
    let mut sum_ms = 1e-15f32;

    for i in 0..13 {
        let start = (m.e_bands[i] as usize) << lm;
        let end = (m.e_bands[i + 1] as usize) << lm;
        for j in start..end {
            let l = x[j];
            let r = x[n0 + j];
            let m_val = l + r;
            let s_val = l - r;
            sum_lr += l.abs() + r.abs();
            sum_ms += m_val.abs() + s_val.abs();
        }
    }

    // The constant as libopus writes it.
    #[allow(clippy::approx_constant)]
    {
        sum_ms *= 0.707107;
    }
    let mut thetas = 13;
    if lm <= 1 {
        thetas -= 8;
    }

    let left = (((m.e_bands[13] as usize) << (lm + 1)) + thetas) as f32 * sum_ms;
    let right = ((m.e_bands[13] as usize) << (lm + 1)) as f32 * sum_lr;

    left > right
}

const COMBFILTER_MINPERIOD: usize = 15;
const COMBFILTER_MAXPERIOD: usize = 1024;

// The digits are libopus's: each literal is its exact value.
#[allow(clippy::excessive_precision)]
const PREFILTER_GAINS: [[f32; 3]; 3] = [
    [0.306_640_625, 0.217_041_015_625, 0.129_638_671_875],
    [0.463_867_187_5, 0.268_066_406_25, 0.0],
    [0.799_804_687_5, 0.100_097_656_25, 0.0],
];

#[inline(always)]
fn comb_tap3(x: f32, g: [f32; 3], centre: f32, near: f32, far: f32) -> f32 {
    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    {
        super::x86::comb(x, g, centre, near, far)
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "scalar"))))]
    {
        mac(mac(mac(x, g[0], centre), g[1], near), g[2], far)
    }
}

#[inline(always)]
fn comb_fade_tap6(
    x: f32,
    f: f32,
    old: [f32; 3],
    old_taps: [f32; 3],
    new: [f32; 3],
    new_taps: [f32; 3],
) -> f32 {
    let one_minus_f = 1.0 - f;
    let mut s = x;
    for k in 0..3 {
        s = mac(s, one_minus_f * old[k], old_taps[k]);
    }
    for k in 0..3 {
        s = mac(s, f * new[k], new_taps[k]);
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn comb_filter_const(
    y: &mut [f32],
    x: &[f32],
    y_idx: usize,
    x_idx: usize,
    t: usize,
    n: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    assert!(
        t >= 2 && x_idx >= t + 2 && x_idx + n <= x.len() && y_idx + n <= y.len(),
        "comb_filter_const: range outside its buffers"
    );

    {
        comb_filter_const_scalar(y, x, y_idx, x_idx, t, n, g10, g11, g12);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn comb_filter_const_scalar(
    y: &mut [f32],
    x: &[f32],
    y_idx: usize,
    x_idx: usize,
    t: usize,
    n: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    let mut x1;
    let mut x2;
    let mut x3;
    let mut x4;
    let mut x0;

    x4 = x[x_idx - t - 2];
    x3 = x[x_idx - t - 1];
    x2 = x[x_idx - t];
    x1 = x[x_idx - t + 1];

    for i in 0..n {
        x0 = x[x_idx + i - t + 2];
        y[y_idx + i] = comb_tap3(x[x_idx + i], [g10, g11, g12], x2, x1 + x3, x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

#[allow(clippy::too_many_arguments)]
fn comb_filter(
    y: &mut [f32],
    x: &[f32],
    y_idx: usize,
    x_idx: usize,
    t0: usize,
    t1: usize,
    n: usize,
    g0: f32,
    g1: f32,
    tapset0: i32,
    tapset1: i32,
    window: &[f32],
    overlap: usize,
) {
    if g0 == 0.0 && g1 == 0.0 {
        if x_idx != y_idx || !core::ptr::eq(x.as_ptr(), y.as_ptr()) {
            y[y_idx..y_idx + n].copy_from_slice(&x[x_idx..x_idx + n]);
        }
        return;
    }

    let t0 = t0.clamp(
        COMBFILTER_MINPERIOD,
        x_idx.saturating_sub(2).max(COMBFILTER_MINPERIOD),
    );
    let t1 = t1.clamp(
        COMBFILTER_MINPERIOD,
        x_idx.saturating_sub(2).max(COMBFILTER_MINPERIOD),
    );

    let g00 = g0 * PREFILTER_GAINS[tapset0 as usize][0];
    let g01 = g0 * PREFILTER_GAINS[tapset0 as usize][1];
    let g02 = g0 * PREFILTER_GAINS[tapset0 as usize][2];

    let g10 = g1 * PREFILTER_GAINS[tapset1 as usize][0];
    let g11 = g1 * PREFILTER_GAINS[tapset1 as usize][1];
    let g12 = g1 * PREFILTER_GAINS[tapset1 as usize][2];

    let mut x1 = x[x_idx - t1 + 1];
    let mut x2 = x[x_idx - t1];
    let mut x3 = x[x_idx - t1 - 1];
    let mut x4 = x[x_idx - t1 - 2];

    let mut inner_overlap = overlap;
    if g0 == g1 && t0 == t1 && tapset0 == tapset1 {
        inner_overlap = 0;
    }

    let mut i = 0;
    while i < inner_overlap && i < n {
        let x0 = x[x_idx + i - t1 + 2];
        let f = window[i] * window[i];
        let at = x_idx + i - t0;
        let old_taps = [x[at], x[at + 1] + x[at - 1], x[at + 2] + x[at - 2]];
        y[y_idx + i] = comb_fade_tap6(
            x[x_idx + i],
            f,
            [g00, g01, g02],
            old_taps,
            [g10, g11, g12],
            [x2, x1 + x3, x0 + x4],
        );

        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
        i += 1;
    }

    if i < n {
        if g1 == 0.0 {
            y[y_idx + i..y_idx + n].copy_from_slice(&x[x_idx + i..x_idx + n]);
        } else {
            comb_filter_const(y, x, y_idx + i, x_idx + i, t1, n - i, g10, g11, g12);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_prefilter(
    in_buf: &mut [f32],
    pre: &mut [f32],
    prefilter_period: usize,
    prefilter_gain: f32,
    prefilter_tapset: i32,
    tapset_decision: i32,
    window: &[f32],
    channels: usize,
    frame_size: usize,
    overlap: usize,
    pitch_buf: &mut [f32],
    before: &mut [f32],
    after: &mut [f32],
    loss_rate: i32,
    tf_estimate: f32,
    nb_available_bytes: usize,
    tone_freq: f32,
    toneishness: f32,
    complexity: i32,
    // C `enabled`: when false, no new filter is searched for. The gain is
    // zero and only the previous frame's filter is faded out.
    enabled: bool,
    // C `analysis->max_pitch_ratio` when the analysis is valid: the share
    // of the energy below 6 kHz, which scales the gain.
    max_pitch_ratio: Option<f32>,
) -> (bool, f32, usize) {
    let max_period = COMBFILTER_MAXPERIOD;
    let min_period = COMBFILTER_MINPERIOD;
    let buf_stride = frame_size + overlap;
    // C `pre[c]`: the history and then the frame, at `c * PREFILTER_STRIDE`.
    let pre_size = max_period + frame_size;
    assert!(pre_size <= PREFILTER_STRIDE && pre.len() >= channels * PREFILTER_STRIDE);

    for c in 0..channels {
        pre[c * PREFILTER_STRIDE + max_period..c * PREFILTER_STRIDE + pre_size].copy_from_slice(
            &in_buf[c * buf_stride + overlap..c * buf_stride + overlap + frame_size],
        );
    }

    let mut pitch_index: usize;
    let mut gain1: f32;
    if enabled && toneishness > 0.99 {
        // Tone path (C 1449-1473): bypass the pitch search for pure tones.
        let mut multiple = 1.0f32;
        let mut tone_freq = tone_freq;
        // These two distinct constants are part of the CELT tone decision.
        #[allow(clippy::approx_constant)]
        if tone_freq >= 3.1416 {
            tone_freq = 3.141593 - tone_freq;
        }
        while tone_freq >= multiple * 0.39 {
            multiple += 1.0;
        }
        if tone_freq > 0.006148 {
            // C `floor(.5+2.f*M_PI*multiple/tone_freq)`: in double precision.
            let period = 0.5 + 2.0 * core::f64::consts::PI * multiple as f64 / tone_freq as f64;
            pitch_index = (period as usize).min(COMBFILTER_MAXPERIOD - 2);
        } else {
            pitch_index = COMBFILTER_MINPERIOD;
        }
        gain1 = 0.75;
    } else if enabled && complexity >= 5 {
        let pitch_buf_len = (max_period + frame_size) >> 1;
        {
            let mut pre_slices: FixedVec<&[f32], 2> = FixedVec::new();
            for c in 0..channels {
                pre_slices.push(&pre[c * PREFILTER_STRIDE..c * PREFILTER_STRIDE + pre_size]);
            }
            crate::celt::pitch::pitch_downsample(
                &pre_slices,
                pitch_buf,
                pitch_buf_len,
                channels,
                2,
            );
        }

        // C `pitch_search` over `max_period - 3 * min_period` lags, then
        // `remove_doubling`.
        (pitch_index, gain1) = crate::celt::pitch::prefilter_pitch(
            pitch_buf,
            max_period,
            min_period,
            frame_size,
            prefilter_period,
            prefilter_gain,
        );
        if pitch_index > max_period - 2 {
            pitch_index = max_period - 2;
        }
        gain1 *= 0.7;
        // C: halve at >2% loss, halve again at >4%, zero at >8%
        if loss_rate > 2 {
            gain1 *= 0.5;
        }
        if loss_rate > 4 {
            gain1 *= 0.5;
        }
        if loss_rate > 8 {
            gain1 = 0.0;
        }
    } else {
        gain1 = 0.0;
        pitch_index = COMBFILTER_MINPERIOD;
    }
    // C 1492-1495: the analysis lowers the gain of a signal with much
    // energy above 6 kHz, where the comb filter does more harm than good.
    if let Some(ratio) = max_pitch_ratio {
        gain1 *= ratio;
    }

    let mut pf_threshold = 0.2f32;
    if (pitch_index as i32 - prefilter_period as i32).unsigned_abs() as usize * 10 > pitch_index {
        pf_threshold += 0.2;
        // Completely disable the prefilter on strong transients without continuity.
        if tf_estimate > 0.98 {
            gain1 = 0.0;
        }
    }
    if nb_available_bytes < 25 {
        pf_threshold += 0.1;
    }
    if nb_available_bytes < 35 {
        pf_threshold += 0.1;
    }
    if prefilter_gain > 0.4 {
        pf_threshold -= 0.1;
    }
    if prefilter_gain > 0.55 {
        pf_threshold -= 0.1;
    }
    pf_threshold = pf_threshold.max(0.2);

    let pf_on;
    if gain1 < pf_threshold {
        gain1 = 0.0;
        pf_on = false;
    } else {
        if (gain1 - prefilter_gain).abs() < 0.1 {
            gain1 = prefilter_gain;
        }
        let qg = ((gain1 * 32.0 / 3.0 + 0.5).floor() as i32 - 1).clamp(0, 7);
        gain1 = 0.09375 * (qg + 1) as f32;
        pf_on = true;
    }

    let before = &mut before[..channels];
    for (c, energy) in before.iter_mut().enumerate() {
        let start = c * buf_stride + overlap;
        *energy = sum_abs(&in_buf[start..start + frame_size]);
    }

    let offset = 0usize;
    let prev_period = prefilter_period.clamp(COMBFILTER_MINPERIOD, max_period - 2);

    for c in 0..channels {
        if offset > 0 {
            let pre_c = &pre[c * PREFILTER_STRIDE..];
            comb_filter(
                in_buf,
                pre_c,
                c * buf_stride + overlap,
                max_period,
                prev_period,
                prev_period,
                offset,
                -prefilter_gain,
                -prefilter_gain,
                prefilter_tapset,
                prefilter_tapset,
                window,
                0,
            );
        }

        {
            let pre_c = &pre[c * PREFILTER_STRIDE..];
            comb_filter(
                in_buf,
                pre_c,
                c * buf_stride + overlap + offset,
                max_period + offset,
                prev_period,
                pitch_index,
                frame_size - offset,
                -prefilter_gain,
                -gain1,
                prefilter_tapset,
                tapset_decision,
                window,
                overlap,
            );
        }
    }

    let after = &mut after[..channels];
    for (c, energy) in after.iter_mut().enumerate() {
        let start = c * buf_stride + overlap;
        *energy = sum_abs(&in_buf[start..start + frame_size]);
    }

    // C 1557-1569: whether the filter is worth it.
    let cancel_pitch = if channels == 2 {
        let quarter_gain = 0.25 * gain1;
        let thresh = [
            mac(0.01 * before[1], quarter_gain, before[0]),
            mac(0.01 * before[0], quarter_gain, before[1]),
        ];
        // "Don't use the filter if one channel gets significantly worse."
        let worse = after[0] - before[0] > thresh[0] || after[1] - before[1] > thresh[1];
        // "Use the filter only if at least one channel gets significantly
        // better."
        let no_gain = before[0] - after[0] < thresh[0] && before[1] - after[1] < thresh[1];
        worse || no_gain
    } else {
        // "Check that the mono channel actually got better."
        after[0] > before[0]
    };

    // C 1572-1584: revert to a gain of zero, but still fade the previous
    // frame's filter out over the overlap. The decoder's post-filter always
    // cross-fades from the old gain, so dropping the fade here leaves 120
    // samples it post-filters that were never pre-filtered.
    if cancel_pitch {
        for c in 0..channels {
            let body = c * buf_stride + overlap;
            in_buf[body..body + frame_size].copy_from_slice(
                &pre[c * PREFILTER_STRIDE + max_period..c * PREFILTER_STRIDE + pre_size],
            );
            comb_filter(
                in_buf,
                &pre[c * PREFILTER_STRIDE..],
                body + offset,
                max_period + offset,
                prev_period,
                pitch_index,
                overlap,
                -prefilter_gain,
                0.0,
                prefilter_tapset,
                tapset_decision,
                window,
                overlap,
            );
        }
    }

    // C: `OPUS_COPY(st->prefilter_mem+c*COMBFILTER_MAXPERIOD, pre[c]+N,
    // COMBFILTER_MAXPERIOD)`: the last `max_period` values of history and
    // frame become the history.
    for c in 0..channels {
        pre[c * PREFILTER_STRIDE..c * PREFILTER_STRIDE + pre_size]
            .copy_within(frame_size..pre_size, 0);
    }

    if cancel_pitch {
        (false, 0.0, pitch_index)
    } else {
        (pf_on, gain1, pitch_index)
    }
}

fn push_prefilter_history(mem: &mut [f32], frame: &[f32]) {
    let (n, max_period) = (frame.len(), mem.len());
    if n >= max_period {
        mem.copy_from_slice(&frame[n - max_period..]);
    } else {
        mem.copy_within(n.., 0);
        mem[max_period - n..].copy_from_slice(frame);
    }
}

const STRIDE_ACCESS_PAD: usize = crate::celt::pvq::MAX_PVQ_N;

/// What a stream is set up with. Nothing in it changes while frames are coded.
#[derive(Clone, Copy)]
struct Setup {
    mode: &'static CeltMode,
    channels: usize,
    upsample: usize,
    start_band: usize,
    complexity: i32,
    lsb_depth: i32,
    bitrate: i32,
    vbr: bool,
    constrained_vbr: bool,
    loss_rate: i32,
    silk_offset: i32,
    silk_signal_type: i32,
    lfe: bool,
    energy_mask: Option<[f32; CELT_NB_X_CH]>,
    disable_pf: bool,
    disable_inv: bool,
    force_intra: bool,
}

/// A frame's analysis: from the input to the band energies. Its state is
/// the input's history and the pre-filter's. Of the frame before it reads
/// only [`Go`], which that frame's coding knows before it codes its bands.
pub(super) struct Front {
    set: Setup,
    in_mem: FixedVec<f32, CELT_IN_MEM>,
    preemph_mem: FixedVec<f32, CELT_MAX_CHANNELS>,
    prefilter_buf: FixedVec<f32, CELT_PREFILTER_BUF>,
    prefilter_period: usize,
    prefilter_gain: f32,
    prefilter_tapset: i32,
    overlap_max: f32,
    w_band_e2: FixedVec<f32, CELT_NB_X_CH>,
    w_prefilter_pitch_buf: FixedVec<f32, CELT_PREFILTER_PITCH>,
    w_prefilter_before: FixedVec<f32, CELT_MAX_CHANNELS>,
    w_prefilter_after: FixedVec<f32, CELT_MAX_CHANNELS>,
    w_analysis_tmp: FixedVec<f32, CELT_ANALYSIS_TMP>,
}

/// A frame's coding, from its band energies to the last bit: the decisions,
/// the allocation and the bands. Its state is what the frames before were
/// coded to.
pub(super) struct Rest {
    set: Setup,
    old_band_e: FixedVec<f32, CELT_NB_X_CH>,
    tonal_average: i32,
    hf_average: i32,
    tapset_decision: i32,
    spread_decision: i32,
    intensity: i32,
    last_coded_bands: i32,
    old_band_e2: FixedVec<f32, CELT_NB_X_CH>,
    old_band_e3: FixedVec<f32, CELT_NB_X_CH>,
    last_band_log_e: FixedVec<f32, CELT_NB_X_CH>,
    delayed_intra: f32,
    vbr_state: VbrState,
    w_x: FixedVec<f32, CELT_W_X_ENC>,
    w_error: FixedVec<f32, CELT_NB_X_CH>,
    w_tf_res: FixedVec<i32, CELT_NB_EBANDS>,
    w_cap: FixedVec<i32, CELT_NB_EBANDS>,
    w_offsets: FixedVec<i32, CELT_NB_EBANDS>,
    w_pulses: FixedVec<i32, CELT_NB_EBANDS>,
    w_ebits: FixedVec<i32, CELT_NB_X_CH>,
    w_fine_priority: FixedVec<i32, CELT_NB_X_CH>,
    w_collapse_masks: FixedVec<u32, CELT_NB_X_CH>,
    consec_transient: i32,
    rng: u32,
    energy_error: FixedVec<f32, CELT_NB_X_CH>,
    spec_avg: f32,
    stereo_saving: f32,
}

/// What a frame's analysis reads of the frame before it. The coding of that
/// frame settles both before it codes its bands.
#[derive(Clone, Copy)]
pub(super) struct Go {
    /// The constrained VBR reservoir, which bounds the frame's bytes.
    reservoir: i32,
    /// The comb filter's tap shape the spreading decision chose.
    tapset: i32,
}

/// What a frame is asked for, which the packet decides.
#[derive(Clone, Copy)]
pub(super) struct Asked {
    pub end_band: usize,
    pub stream_channels: usize,
    pub analysis: AnalysisInfo,
}

/// A frame between its analysis and its coding: the range coder with the
/// first flags in it, the pre-filtered input, the spectrum and the band
/// energies, and what the analysis decided.
pub(super) struct Work {
    pub rc: RangeCoder,
    in_buf: FixedVec<f32, CELT_BUFSTRIDE>,
    freq: FixedVec<f32, CELT_W_FREQ>,
    band_e: FixedVec<f32, CELT_NB_X_CH>,
    band_log_e: FixedVec<f32, CELT_NB_X_CH>,
    band_log_e2: FixedVec<f32, CELT_NB_X_CH>,
    seen: Seen,
}

/// What a frame's analysis found and its coding goes by.
#[derive(Clone, Copy, Default)]
struct Seen {
    analysis: AnalysisInfo,
    cc: usize,
    channels: usize,
    frame_size: usize,
    end: usize,
    lm: usize,
    vbr_rate: Option<i32>,
    tell_initial_frac: i32,
    nb_compressed_bytes: usize,
    effective_bytes: usize,
    total_bits: i32,
    nb_available_bytes: usize,
    silence: bool,
    hybrid_low_rate: bool,
    equiv_rate: i32,
    tf_estimate: f32,
    tf_chan: usize,
    weak_transient: bool,
    tone_freq: f32,
    toneishness: f32,
    is_transient: bool,
    short_blocks: bool,
    transient_got_disabled: bool,
    second_mdct: bool,
    pf_on: bool,
    pitch_change: bool,
}

/// A stream's two halves and the frame between them, for a caller that
/// codes each frame whole.
pub struct CeltEncoder {
    front: Front,
    rest: Rest,
    work: Box<Work>,
}

const DELAYED_INTRA_RESET: f32 = 1.0;

const INTEN_THRESHOLDS: [i32; 21] = [
    1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 36, 44, 50, 56, 62, 67, 72, 79, 88, 106, 134,
];
const INTEN_HYSTERESIS: [i32; 21] = [
    1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 4, 5, 6, 8, 8,
];

fn hysteresis_decision(val: i32, thresholds: &[i32], hysteresis: &[i32], prev: i32) -> i32 {
    let mut i = 0;
    while i < thresholds.len() {
        if val < thresholds[i] {
            break;
        }
        i += 1;
    }
    let mut res = i as i32;
    if res > prev && val < thresholds[prev as usize] + hysteresis[prev as usize] {
        res = prev;
    }
    if res < prev && res > 0 && val > thresholds[prev as usize - 1] - hysteresis[prev as usize - 1]
    {
        res = prev;
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn alloc_trim_analysis(
    mode: &CeltMode,
    x: &[f32],
    band_log_e: &[f32],
    end: usize,
    lm: i32,
    channels: usize,
    n0: usize,
    stereo_saving: &mut f32,
    tf_estimate: f32,
    intensity: i32,
    surround_trim: f32,
    equiv_rate: i32,
    // C `analysis->tonality_slope` when the analysis is valid.
    tonality_slope: Option<f32>,
) -> i32 {
    let mut trim = 5.0f32;
    // "At low bitrate, reducing the trim seems to help."
    if equiv_rate < 64000 {
        trim = 4.0;
    } else if equiv_rate < 80000 {
        // libopus steps in units of 1024 b/s.
        let frac = (equiv_rate - 64000) >> 10;
        trim = 4.0 + (1.0 / 16.0) * frac as f32;
    }

    if channels == 2 {
        // "Compute inter-channel correlation for low frequencies", with the
        // inner product of libopus (celt_inner_prod).
        let corr = |i: usize| {
            let offset = (mode.e_bands[i] as usize) << lm;
            let n = ((mode.e_bands[i + 1] - mode.e_bands[i]) as usize) << lm;
            crate::celt::pitch::inner_prod(&x[offset..], &x[n0 + offset..], n)
        };
        let mut sum = 0.0f32;
        for i in 0..8 {
            sum += corr(i);
        }
        sum = (sum / 8.0).abs().min(1.0);
        let mut min_xc = sum;
        for i in 8..intensity.max(0) as usize {
            min_xc = min_xc.min(corr(i).abs());
        }
        min_xc = min_xc.min(1.0);

        // "mid-side savings estimations based on the LF average"
        let log_xc = celt_log2(1.001 - sum * sum);
        // "mid-side savings estimations based on min correlation"
        let log_xc2 = (log_xc * 0.5).max(celt_log2(1.001 - min_xc * min_xc));

        trim += (-4.0f32).max(0.75 * log_xc);
        *stereo_saving = (*stereo_saving + 0.25).min(-0.5 * log_xc2);
    }

    let mut diff = 0.0f32;
    for c in 0..channels {
        for i in 0..end - 1 {
            diff += band_log_e[c * mode.nb_ebands + i] * (2 + 2 * i as i32 - end as i32) as f32;
        }
    }
    diff /= (channels * (end - 1)) as f32;
    trim -= (-2.0f32).max(2.0f32.min((diff + 1.0) / 6.0));
    trim -= surround_trim;
    trim -= 2.0 * tf_estimate;
    // C 935-939: a signal whose tonality rises towards the high bands gets
    // a lower trim (more bits up there), within 2 steps either way. The
    // limits are the ternaries `MIN16` and `MAX16`.
    if let Some(slope) = tonality_slope {
        let t = 2.0 * (slope + 0.05);
        let t = if 2.0 < t { 2.0 } else { t };
        let t = if -2.0 > t { -2.0 } else { t };
        trim -= t;
    }

    let trim_index = (trim + 0.5).floor() as i32;
    trim_index.clamp(0, 10)
}

#[inline(always)]
fn median3(a: f32, b: f32, c: f32) -> f32 {
    let mut v = [a, b, c];
    super::sort_by(&mut v[..], |x, y| {
        x.partial_cmp(y).unwrap_or(core::cmp::Ordering::Equal)
    });
    v[1]
}

#[inline(always)]
fn median5(v: &[f32]) -> f32 {
    let mut x = [v[0], v[1], v[2], v[3], v[4]];
    super::sort_by(&mut x[..], |a, b| {
        a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal)
    });
    x[2]
}

// Port of celt_encoder.c tone_lpc / tone_detect (float path, no FIXED_POINT shifts)
fn tone_lpc(x: &[f32], len: usize, delay: usize, lpc: &mut [f32; 2]) -> bool {
    // returns true on fail
    if len <= 2 * delay {
        return true;
    }
    let mut sums = ToneSums::default();
    for i in 0..len - 2 * delay {
        sums.add(x[i], x[i + delay], x[i + 2 * delay]);
    }
    tone_lpc_solve(x, len, delay, sums, lpc)
}

#[derive(Clone, Copy, Default)]
struct ToneSums {
    r00: f32,
    r01: f32,
    r02: f32,
}

impl ToneSums {
    #[inline(always)]
    fn add(&mut self, x0: f32, x1: f32, x2: f32) {
        self.r00 = mac(self.r00, x0, x0);
        self.r01 = mac(self.r01, x0, x1);
        self.r02 = mac(self.r02, x0, x2);
    }
}

#[inline(always)]
fn mul_sub_mul(a: f32, b: f32, c: f32, d: f32) -> f32 {
    mac(-(c * d), a, b)
}

fn tone_lpc_solve(x: &[f32], len: usize, delay: usize, sums: ToneSums, lpc: &mut [f32; 2]) -> bool {
    let mut r00 = sums.r00;
    let mut r01 = sums.r01;
    let mut r02 = sums.r02;
    let mut r11: f32;
    let mut r12: f32;

    let mut edges = 0.0f32;
    for i in 0..delay {
        let (a, b) = (x[len + i - 2 * delay], x[i]);
        edges += mul_sub_mul(a, a, b, b);
    }
    r11 = r00 + edges;
    edges = 0.0;
    for i in 0..delay {
        let (a, b) = (x[len + i - delay], x[i + delay]);
        edges += mul_sub_mul(a, a, b, b);
    }
    let r22: f32 = r11 + edges;
    edges = 0.0;
    for i in 0..delay {
        edges += mul_sub_mul(
            x[len + i - 2 * delay],
            x[len + i - delay],
            x[i],
            x[i + delay],
        );
    }
    r12 = r01 + edges;
    // Reverse and sum to get backward contribution (float: simple sums)
    let (rr00, rr01, rr11, rr02, rr12) = (r00 + r22, r01 + r12, 2.0 * r11, 2.0 * r02, r12 + r01);
    r00 = rr00;
    r01 = rr01;
    r11 = rr11;
    r02 = rr02;
    r12 = rr12;
    // "Solve A*x=b, where A=[r00, r01; r01, r11] and b=[r02; r12]."
    let den = mul_sub_mul(r00, r11, r01, r01);
    if den < 0.001 * (r00 * r11) {
        return true;
    }
    let num1 = mul_sub_mul(r02, r11, r01, r12);
    lpc[1] = if num1 >= den {
        1.0
    } else if num1 <= -den {
        -1.0
    } else {
        num1 / den
    };
    let num0 = mul_sub_mul(r00, r12, r02, r01);
    lpc[0] = if 0.5 * num0 >= den {
        1.999999
    } else if 0.5 * num0 <= -den {
        -1.999999
    } else {
        num0 / den
    };
    false
}

fn tone_mix_stereo(in_buf: &[f32], mix: &mut [f32]) {
    let (left, right) = in_buf[..2 * mix.len()].split_at(mix.len());
    for ((a, &l), &r) in mix.iter_mut().zip(left).zip(right) {
        *a = 0.5 * (l + r);
    }
}

fn tone_detect(x: &[f32], fs: i32, first: Option<ToneSums>) -> (f32, f32) {
    let n = x.len();
    let mut delay = 1usize;
    let mut lpc = [0.0f32; 2];
    let mut fail = match first {
        Some(sums) if n > 2 => tone_lpc_solve(x, n, delay, sums, &mut lpc),
        _ => tone_lpc(x, n, delay, &mut lpc),
    };
    while delay <= (fs as usize / 3000) && (fail || (lpc[0] > 1.0 && lpc[1] < 0.0)) {
        delay *= 2;
        fail = tone_lpc(x, n, delay, &mut lpc);
    }

    if !fail && mac_f64((lpc[0] * lpc[0]) as f64, lpc[1] as f64, 3.999999) < 0.0 {
        let toneishness = -lpc[1];
        // C `acos(.5f*lpc[0])/delay`: the double-precision `acos`, divided
        // in double precision, then rounded to float.
        let half = (0.5 * lpc[0]) as f64;

        let angle = half.acos();

        let freq = (angle / delay as f64) as f32;
        (freq, toneishness)
    } else {
        (-1.0, 0.0)
    }
}

pub(crate) fn amp2log2_enc(
    mode: &CeltMode,
    end: usize,
    band_e: &[f32],
    band_log_e: &mut [f32],
    channels: usize,
) {
    let nb = mode.nb_ebands;
    for c in 0..channels {
        for i in 0..end {
            band_log_e[c * nb + i] = celt_log2(band_e[c * nb + i]) - mode.e_means[i];
        }
    }
}

struct Dynalloc {
    max_depth: f32,
    tot_boost: i32,
}

struct VbrFrame {
    mode: &'static CeltMode,
    lm: usize,
    channels: usize,
    hybrid: bool,
    constrained_vbr: bool,
    lfe: bool,
    has_surround_mask: bool,
    silk_offset: i32,
    last_coded_bands: i32,
    intensity: i32,
    stereo_saving: f32,
    equiv_rate: i32,
    tell0_frac: i32,
    total_boost: i32,
    dynalloc: Dynalloc,
    tf_estimate: f32,
    surround_masking: f32,
    temporal_vbr: f32,
    silence: bool,
    analysis: AnalysisInfo,
    pitch_change: bool,
}

#[derive(Clone, Copy, Default)]
struct VbrState {
    reservoir: i32,
    drift: i32,
    offset: i32,
    count: i32,
}

impl VbrState {
    fn frame_bytes(
        &mut self,
        frame: &VbrFrame,
        vbr_rate: i32,
        tell_frac: i32,
        nb_compressed_bytes: usize,
    ) -> usize {
        let lm = frame.lm;
        let channels = frame.channels as i32;
        // C 2427-2429: "Don't attempt to use more than 510 kb/s, even for
        // frames smaller than 20 ms."
        let nb_compressed_bytes = nb_compressed_bytes.min(1275usize >> (3 - lm));
        let lm_diff = frame.mode.max_lm as i32 - lm as i32;
        let mut base_target = if frame.hybrid {
            0.max(vbr_rate - ((9 * channels + 4) << BITRES))
        } else {
            vbr_rate - ((40 * channels + 20) << BITRES)
        };
        if frame.constrained_vbr {
            base_target += self.offset >> lm_diff;
        }
        // The frame keeps at least what is coded so far and the boosts. A
        // Hybrid frame also keeps 37 bits more than it started with.
        let round_up = (1 << (BITRES + 3)) - 1;
        let mut min_allowed = ((tell_frac + frame.total_boost + round_up) >> (BITRES + 3)) + 2;
        if frame.hybrid {
            let hybrid_min =
                (frame.tell0_frac + (37 << BITRES) + frame.total_boost + round_up) >> (BITRES + 3);
            min_allowed = min_allowed.max(hybrid_min);
        }
        let mut target = if frame.hybrid {
            let mut t = base_target;
            // C 2469-2470: tonal frames, which are harder to code, get
            // extra bits; SILK's quantization offset tells them apart.
            if frame.silk_offset < 100 {
                t += (12 << BITRES) >> (3 - lm);
            }
            if frame.silk_offset > 100 {
                t -= (18 << BITRES) >> (3 - lm);
            }
            t += ((frame.tf_estimate - 0.25) * 50.0 * (1 << BITRES) as f32) as i32;
            if frame.tf_estimate > 0.7 {
                t = t.max(50 << BITRES);
            }
            t
        } else {
            compute_vbr(frame, base_target)
        };
        target += tell_frac;
        // C keeps this byte count signed. A target below zero then gives
        // `min_allowed`. As an unsigned count it wraps around and gives
        // the largest packet.
        let mut nb_available =
            ((target + (1 << (BITRES + 2))) >> (BITRES + 3)).max(min_allowed) as usize;
        nb_available = nb_available.min(nb_compressed_bytes);
        let mut delta = target - vbr_rate;
        target = (nb_available as i32) << (BITRES + 3);
        if frame.silence {
            nb_available = 2;
            target = (2 * 8) << BITRES;
            delta = 0;
        }
        // C 2502-2520, float build: `alpha` is 1 / (count + 20) for the
        // first 970 frames, then 0.001.
        let alpha = if self.count < 970 {
            self.count += 1;
            1.0 / (self.count + 20) as f32
        } else {
            0.001
        };
        if frame.constrained_vbr {
            self.reservoir += target - vbr_rate;
            // "Compute the offset we need to apply in order to reach the
            // target"
            let miss = delta * (1 << lm_diff) - self.offset - self.drift;
            self.drift += (alpha * miss as f32) as i32;
            self.offset = -self.drift;
        }
        if frame.constrained_vbr && self.reservoir < 0 {
            let adjust = (-self.reservoir) / (8 << BITRES);
            if !frame.silence {
                nb_available = (nb_available as i32 + adjust) as usize;
            }
            self.reservoir = 0;
        }
        nb_compressed_bytes.min(nb_available)
    }
}

fn compute_vbr(frame: &VbrFrame, base_target: i32) -> i32 {
    let mode = frame.mode;
    let lm = frame.lm as i32;
    let c = frame.channels as i32;
    let intensity = frame.intensity;
    let tf_estimate = frame.tf_estimate;
    let lfe = frame.lfe;
    let has_surround_mask = frame.has_surround_mask;
    let nb_ebands = mode.nb_ebands as i32;
    let mut coded_bands = if frame.last_coded_bands != 0 {
        frame.last_coded_bands
    } else {
        nb_ebands
    };
    coded_bands = coded_bands.clamp(0, nb_ebands);
    let mut coded_bins = mode.e_bands[coded_bands as usize] as i32 * (1 << lm);
    if c == 2 {
        let idx = intensity.min(coded_bands) as usize;
        coded_bins += mode.e_bands[idx] as i32 * (1 << lm);
    }
    let mut target = base_target;
    let analysis = &frame.analysis;
    // C 1630-1633. `activity < .4` compares in double precision.
    if analysis.valid && (analysis.activity as f64) < 0.4 {
        target -= ((coded_bins << BITRES) as f32 * (0.4 - analysis.activity)) as i32;
    }
    if c == 2 {
        // "Stereo savings". A saving below 0.1 raises the target, as in
        // libopus.
        let coded_stereo_bands = intensity.min(coded_bands);
        let coded_stereo_dof =
            mode.e_bands[coded_stereo_bands as usize] as i32 * (1 << lm) - coded_stereo_bands;
        // "Maximum fraction of the bits we can save if the signal is mono."
        let max_frac = (0.8 * coded_stereo_dof as f32) / coded_bins as f32;
        let ss = frame.stereo_saving.min(1.0);
        let save = max_frac * target as f32;
        let adjust = (ss - 0.1) * (coded_stereo_dof << BITRES) as f32;
        target -= save.min(adjust) as i32;
    }
    target += frame.dynalloc.tot_boost - (19 << lm);
    // libopus `SHL32(MULT16_32_Q15(tf_estimate-0.044, target), 1)`, which
    // is `(tf_estimate - 0.044) * target` in the float build.
    target += ((tf_estimate - 0.044) * target as f32) as i32;
    // C 1655-1673: "Apply tonality boost", compensating for the average
    // tonality. The limit is the ternary `MAX16`.
    if analysis.valid && !lfe {
        let above = analysis.tonality - 0.15;
        let tonal = (if 0.0 > above { 0.0 } else { above }) - 0.12;
        let bins = (coded_bins << BITRES) as f32;
        let mut tonal_target = target + ((bins * 1.2) * tonal) as i32;
        if frame.pitch_change {
            tonal_target += (bins * 0.8) as i32;
        }
        target = tonal_target;
    }
    if has_surround_mask && !lfe {
        let surround_target =
            target + (frame.surround_masking * coded_bins as f32 * (1 << BITRES) as f32) as i32;
        target = (target / 4).max(surround_target);
    }
    // The target goes down for a signal that is not far above its noise
    // floor (`max_depth`), down to a quarter.
    {
        let bins = mode.e_bands[(nb_ebands - 2) as usize] as i32 * (1 << lm);
        let floor_depth = ((c * bins * (1 << BITRES)) as f32 * frame.dynalloc.max_depth) as i32;
        let floor_depth = floor_depth.max(target >> 2);
        target = target.min(floor_depth);
    }
    if (!has_surround_mask || lfe) && frame.constrained_vbr {
        target = base_target + ((target - base_target) as f32 * 0.67) as i32;
    }
    if !has_surround_mask && tf_estimate < 0.2 {
        // C 2448 passes `equiv_rate` as the bitrate.
        let amount = 0.0000031 * (32000.min((96000 - frame.equiv_rate).max(0)) as f32);
        let tvbr_factor = frame.temporal_vbr * amount;
        target += (tvbr_factor * target as f32) as i32;
    }
    target.min(2 * base_target)
}

#[allow(clippy::too_many_arguments)]
fn dynalloc_analysis(
    mode: &CeltMode,
    band_log_e: &[f32],
    band_log_e2: &[f32],
    old_band_e: &[f32],
    start: usize,
    end: usize,
    channels: usize,
    offsets: &mut [i32],
    lsb_depth: i32,
    is_transient: bool,
    vbr: bool,
    constrained_vbr: bool,
    lm: usize,
    effective_bytes: i32,
    lfe: bool,
    surround_dynalloc: &[f32],
    importance: &mut [i32],
    spread_weight: &mut [i32],
    tone_freq: f32,
    toneishness: f32,
    // C `analysis->leak_boost` when the analysis is valid.
    leak_boost: Option<&[u8; LEAK_BANDS]>,
) -> Dynalloc {
    let nb = mode.nb_ebands;
    let e_bands = mode.e_bands;
    offsets[..nb].fill(0);

    // "Noise floor must take into account eMeans, the depth, the width of
    // the bands and the preemphasis filter (approx. square of bark band
    // ID)". The terms are added in the order of libopus.
    let mut noise_floor = [0.0f32; CELT_NB_EBANDS];
    for (i, floor) in noise_floor.iter_mut().enumerate().take(end) {
        *floor = 0.0625 * mode.log_n[i] as f32 + 0.5 + (9 - lsb_depth) as f32 - mode.e_means[i]
            + 0.0062 * (i + 5) as f32 * (i + 5) as f32;
    }
    let mut max_depth = -31.9f32;
    for c in 0..channels {
        for i in 0..end {
            max_depth = max_depth.max(band_log_e[c * nb + i] - noise_floor[i]);
        }
    }

    // "Compute a really simple masking model to avoid taking into account
    // completely masked bands when computing the spreading decision."
    {
        let mut mask = [0.0f32; CELT_NB_EBANDS];
        for i in 0..end {
            mask[i] = band_log_e[i] - noise_floor[i];
        }
        if channels == 2 {
            for i in 0..end {
                mask[i] = mask[i].max(band_log_e[nb + i] - noise_floor[i]);
            }
        }
        let sig = mask;
        for i in 1..end {
            mask[i] = mask[i].max(mask[i - 1] - 2.0);
        }
        for i in (0..end.saturating_sub(1)).rev() {
            mask[i] = mask[i].max(mask[i + 1] - 3.0);
        }
        for i in 0..end {
            // "Compute SMR: Mask is never more than 72 dB below the peak and
            // never below the noise floor."
            let smr = sig[i] - (max_depth - 12.0).max(0.0).max(mask[i]);
            let shift = (-((0.5 + smr).floor() as i32)).clamp(0, 5);
            spread_weight[i] = 32 >> shift;
        }
    }

    let mut tot_boost = 0i32;
    // "Make sure that dynamic allocation can't make us bust the budget. We
    // enable the feature starting at 24 kb/s for 20-ms frames and 96 kb/s
    // for 2.5 ms frames."
    if effective_bytes >= 30 + 5 * lm as i32 && !lfe {
        let mut follower = [0.0f32; CELT_NB_X_CH];
        // libopus keeps `last` from the first channel for the second.
        let mut last = 0usize;
        for c in 0..channels {
            let mut e3 = [0.0f32; CELT_NB_EBANDS];
            e3[..end].copy_from_slice(&band_log_e2[c * nb..c * nb + end]);
            if lm == 0 {
                // "For 2.5 ms frames, the first 8 bands have just one bin,
                // so the energy is highly unreliable (high variance). For
                // that reason, we take the max with the previous energy so
                // that at least 2 bins are getting used."
                for i in 0..end.min(8) {
                    e3[i] = band_log_e2[c * nb + i].max(old_band_e[c * nb + i]);
                }
            }
            let f = &mut follower[c * nb..(c + 1) * nb];
            f[0] = e3[0];
            for i in 1..end {
                // "The last band to be at least 3 dB higher than the
                // previous one is the last we'll consider."
                if e3[i] > e3[i - 1] + 0.5 {
                    last = i;
                }
                f[i] = (f[i - 1] + 1.5).min(e3[i]);
            }
            for i in (0..last).rev() {
                f[i] = f[i].min((f[i + 1] + 2.0).min(e3[i]));
            }
            // "Combine with a median filter to avoid dynalloc triggering
            // unnecessarily."
            let offset = 1.0f32;
            for i in 2..end.saturating_sub(2) {
                f[i] = f[i].max(median5(&e3[i - 2..i + 3]) - offset);
            }
            if end >= 3 {
                let tmp = median3(e3[0], e3[1], e3[2]) - offset;
                f[0] = f[0].max(tmp);
                f[1] = f[1].max(tmp);
                let tmp = median3(e3[end - 3], e3[end - 2], e3[end - 1]) - offset;
                f[end - 2] = f[end - 2].max(tmp);
                f[end - 1] = f[end - 1].max(tmp);
            }
            for i in 0..end {
                f[i] = f[i].max(noise_floor[i]);
            }
        }
        if channels == 2 {
            for i in start..end {
                // "Consider 24 dB "cross-talk""
                follower[nb + i] = follower[nb + i].max(follower[i] - 4.0);
                follower[i] = follower[i].max(follower[nb + i] - 4.0);
                follower[i] = 0.5
                    * ((band_log_e[i] - follower[i]).max(0.0)
                        + (band_log_e[nb + i] - follower[nb + i]).max(0.0));
            }
        } else {
            for i in start..end {
                follower[i] = (band_log_e[i] - follower[i]).max(0.0);
            }
        }
        for i in start..end {
            follower[i] = follower[i].max(surround_dynalloc[i]);
        }
        for i in start..end {
            importance[i] = (0.5 + 13.0 * celt_exp2(follower[i].min(4.0))).floor() as i32;
        }
        // "For non-transient CBR/CVBR frames, halve the dynalloc
        // contribution"
        if (!vbr || constrained_vbr) && !is_transient {
            for f in follower[start..end].iter_mut() {
                *f *= 0.5;
            }
        }
        for (i, f) in follower.iter_mut().enumerate().take(end).skip(start) {
            if i < 8 {
                *f *= 2.0;
            }
            if i >= 12 {
                *f *= 0.5;
            }
        }
        // "Compensate for Opus' under-allocation on tones."
        if toneishness > 0.98 {
            let freq_bin =
                (0.5 + (tone_freq * 120.0) as f64 / core::f64::consts::PI).floor() as i32;
            for i in start..end {
                let (lo, hi) = (e_bands[i] as i32, e_bands[i + 1] as i32);
                if freq_bin >= lo && freq_bin <= hi {
                    follower[i] += 2.0;
                }
                if freq_bin >= lo - 1 && freq_bin <= hi + 1 {
                    follower[i] += 1.0;
                }
                if freq_bin >= lo - 2 && freq_bin <= hi + 2 {
                    follower[i] += 1.0;
                }
                if freq_bin >= lo - 3 && freq_bin <= hi + 3 {
                    follower[i] += 0.5;
                }
            }
            if freq_bin >= e_bands[end] as i32 && end >= 2 {
                follower[end - 1] += 2.0;
                follower[end - 2] += 1.0;
            }
        }
        // C 1223-1231: the analysis asks for more precision in bands that
        // leak into their neighbours, in steps of 1/64.
        if let Some(leak) = leak_boost {
            for i in start..end.min(LEAK_BANDS) {
                follower[i] += (1.0 / 64.0) * leak[i] as f32;
            }
        }
        for i in start..end {
            follower[i] = follower[i].min(4.0);
            let width = (channels as i32 * (e_bands[i + 1] - e_bands[i]) as i32) << lm;
            let (boost, boost_bits) = if width < 6 {
                let boost = follower[i] as i32;
                (boost, (boost * width) << BITRES)
            } else if width > 48 {
                let boost = (follower[i] * 8.0) as i32;
                (boost, ((boost * width) << BITRES) / 8)
            } else {
                let boost = (follower[i] * width as f32 / 6.0) as i32;
                (boost, (boost * 6) << BITRES)
            };
            // "For CBR and non-transient CVBR frames, limit dynalloc to 2/3
            // of the bits"
            if (!vbr || (constrained_vbr && !is_transient))
                && (tot_boost + boost_bits) >> BITRES >> 3 > 2 * effective_bytes / 3
            {
                let cap = (2 * effective_bytes / 3) << BITRES << 3;
                // libopus stores the bits left, not a count of steps: the
                // band is boosted for as long as the packet allows.
                offsets[i] = cap - tot_boost;
                tot_boost = cap;
                break;
            }
            offsets[i] = boost;
            tot_boost += boost_bits;
        }
    } else {
        importance[start..end].fill(13);
    }
    Dynalloc {
        max_depth,
        tot_boost,
    }
}

fn surround_masking_analysis(
    mode: &CeltMode,
    energy_mask: &[f32],
    channels: usize,
    last_coded_bands: i32,
    surround_dynalloc: &mut [f32; CELT_NB_EBANDS],
) -> (f32, f32) {
    let nb_ebands = mode.nb_ebands;
    let e_bands = mode.e_bands;
    let mask_end = (last_coded_bands.max(2) as usize).min(nb_ebands);
    let mut mask_avg = 0.0f32;
    let mut diff = 0.0f32;
    let mut count = 0i32;
    for c in 0..channels {
        for i in 0..mask_end {
            // `min` then `max`, as the C macros: a NaN in the mask becomes
            // 0.25 here instead of spreading.
            #[allow(clippy::manual_clamp)]
            let mut mask = energy_mask[nb_ebands * c + i].min(0.25).max(-2.0);
            if mask > 0.0 {
                mask *= 0.5;
            }
            let width = (e_bands[i + 1] - e_bands[i]) as i32;
            mask_avg += mask * width as f32;
            count += width;
            diff += mask * (1 + 2 * i as i32 - mask_end as i32) as f32;
        }
    }
    mask_avg = mask_avg / count as f32 + 0.2;
    diff = diff * 6.0 / (channels * (mask_end - 1) * (mask_end + 1) * mask_end) as f32;
    // C: "Again, being conservative".
    diff = (0.5 * diff).clamp(-0.031, 0.031);
    // The band in the middle of the coded spectrum.
    let mut midband = 0usize;
    while (e_bands[midband + 1] as i32) < e_bands[mask_end] as i32 / 2 {
        midband += 1;
    }
    let mut count_dynalloc = 0;
    for i in 0..mask_end {
        let lin = mask_avg + diff * (i as i32 - midband as i32) as f32;
        // The raw mask values here, not the limited ones.
        let unmask = if channels == 2 {
            energy_mask[i].max(energy_mask[nb_ebands + i])
        } else {
            energy_mask[i]
        };
        let unmask = unmask.min(0.0) - lin;
        if unmask > 0.25 {
            surround_dynalloc[i] = unmask - 0.25;
            count_dynalloc += 1;
        }
    }
    if count_dynalloc >= 3 {
        // C: "If we need dynalloc in many bands, it's probably because our
        // initial masking rate was too low."
        mask_avg += 0.25;
        if mask_avg > 0.0 {
            // The first estimate was far off: no masking at all.
            mask_avg = 0.0;
            diff = 0.0;
            surround_dynalloc[..mask_end].fill(0.0);
        } else {
            for v in surround_dynalloc[..mask_end].iter_mut() {
                *v = (*v - 0.25).max(0.0);
            }
        }
    }
    mask_avg += 0.2;
    // C scales the slope by 64 for the allocation trim: the limit of 0.031
    // above lets the mask move the trim by at most 2 steps.
    (mask_avg, 64.0 * diff)
}

fn constrained_vbr_bytes(
    vbr_rate: Option<i32>,
    vbr_reservoir: i32,
    tell: i32,
    nb_available: usize,
) -> usize {
    let Some(vbr_rate) = vbr_rate else {
        return nb_available;
    };
    let vbr_bound = vbr_rate;
    let max_allowed = core::cmp::max(
        if tell == 1 { 2 } else { 0 },
        (vbr_rate + vbr_bound - vbr_reservoir) >> (BITRES + 3),
    );
    nb_available.min(max_allowed as usize)
}

impl CeltEncoder {
    pub fn new(mode: &'static CeltMode, channels: usize) -> Self {
        let overlap = mode.overlap;
        let nb_ebands = mode.nb_ebands;
        let nb_x_ch = nb_ebands * channels;
        let frame_x_ch = CELT_ENC_MAX_FRAME * channels;
        let set = Setup {
            mode,
            channels,
            upsample: 1,
            start_band: 0,
            complexity: 9,
            lsb_depth: 24,
            bitrate: OPUS_BITRATE_MAX,
            vbr: false,
            constrained_vbr: true,
            loss_rate: 0,
            silk_offset: 0,
            silk_signal_type: 0,
            lfe: false,
            energy_mask: None,
            disable_pf: false,
            disable_inv: false,
            force_intra: false,
        };
        let front = Front {
            set,
            in_mem: FixedVec::from_value(0.0, channels * overlap),
            preemph_mem: FixedVec::from_value(0.0, channels),
            prefilter_buf: FixedVec::from_value(0.0, channels * PREFILTER_STRIDE),
            // libopus clears its state, so the first frame has no pitch
            // period to continue.
            prefilter_period: 0,
            prefilter_gain: 0.0,
            prefilter_tapset: 0,
            overlap_max: 0.0,
            w_band_e2: FixedVec::from_value(0.0, nb_x_ch),
            w_prefilter_pitch_buf: FixedVec::from_value(
                0.0,
                (COMBFILTER_MAXPERIOD + CELT_ENC_MAX_FRAME) >> 1,
            ),
            w_prefilter_before: FixedVec::from_value(0.0, channels),
            w_prefilter_after: FixedVec::from_value(0.0, channels),
            w_analysis_tmp: FixedVec::from_value(0.0, CELT_ANALYSIS_TMP),
        };
        let rest = Rest {
            set,
            old_band_e: FixedVec::from_value(0.0, nb_x_ch),
            tonal_average: 256,
            hf_average: 0,
            tapset_decision: 0,
            spread_decision: SPREAD_NORMAL,
            intensity: 0,
            last_coded_bands: 0,
            old_band_e2: FixedVec::from_value(OLD_LOG_E_RESET, nb_x_ch),
            old_band_e3: FixedVec::from_value(OLD_LOG_E_RESET, nb_x_ch),
            last_band_log_e: FixedVec::from_value(0.0, nb_x_ch),
            delayed_intra: DELAYED_INTRA_RESET,
            vbr_state: VbrState::default(),
            w_x: FixedVec::from_value(0.0, frame_x_ch + STRIDE_ACCESS_PAD),
            w_error: FixedVec::from_value(0.0, nb_x_ch),
            w_tf_res: FixedVec::from_value(0, nb_ebands),
            w_cap: FixedVec::from_value(0, nb_ebands),
            w_offsets: FixedVec::from_value(0, nb_ebands),
            w_pulses: FixedVec::from_value(0, nb_ebands),
            w_ebits: FixedVec::from_value(0, nb_x_ch),
            w_fine_priority: FixedVec::from_value(0, nb_x_ch),
            w_collapse_masks: FixedVec::from_value(0, nb_x_ch),
            consec_transient: 0,
            rng: 0,
            energy_error: FixedVec::from_value(0.0, nb_x_ch),
            spec_avg: 0.0,
            stereo_saving: 0.0,
        };
        Self {
            front,
            rest,
            work: Work::new(mode, channels),
        }
    }

    fn setup(&mut self, change: impl Fn(&mut Setup)) {
        change(&mut self.front.set);
        change(&mut self.rest.set);
    }

    pub fn set_complexity(&mut self, complexity: i32) {
        self.setup(|set| set.complexity = complexity);
    }

    pub fn set_bitrate(&mut self, bitrate: i32) -> Result<(), Error> {
        if bitrate <= 500 && bitrate != OPUS_BITRATE_MAX {
            return Err(Error::InvalidFrame);
        }
        let channels = self.front.set.channels as i32;
        self.setup(|set| set.bitrate = bitrate.min(750_000 * channels));
        Ok(())
    }
    pub fn set_vbr(&mut self, vbr: bool) {
        self.setup(|set| set.vbr = vbr);
    }
    pub fn set_constrained_vbr(&mut self, cvbr: bool) {
        self.setup(|set| set.constrained_vbr = cvbr);
    }

    /// Code one frame whole into `rc`: its analysis, then its coding.
    pub fn encode(
        &mut self,
        pcm: &[f32],
        api_frame_size: usize,
        asked: Asked,
        rc: RangeCoder,
    ) -> &mut RangeCoder {
        self.work.rc = rc;
        let go = self.rest.go();
        self.front
            .run(pcm, api_frame_size, asked, go, &mut self.work);
        self.rest.run(&mut self.work, |_| {});
        &mut self.work.rc
    }
}

impl Work {
    pub(super) fn new(mode: &'static CeltMode, channels: usize) -> Box<Self> {
        let nb_x_ch = mode.nb_ebands * channels;
        Box::new(Self {
            rc: RangeCoder::new_encoder(1),
            in_buf: FixedVec::from_value(0.0, (CELT_ENC_MAX_FRAME + mode.overlap) * channels),
            freq: FixedVec::from_value(0.0, CELT_ENC_MAX_FRAME * channels + 4),
            band_e: FixedVec::from_value(0.0, nb_x_ch),
            band_log_e: FixedVec::from_value(0.0, nb_x_ch),
            band_log_e2: FixedVec::from_value(0.0, nb_x_ch),
            seen: Seen::default(),
        })
    }
}

impl Front {
    /// Analyse one frame of `pcm` into `work`, whose range coder is new.
    pub(super) fn run(
        &mut self,
        pcm: &[f32],
        api_frame_size: usize,
        asked: Asked,
        go: Go,
        work: &mut Work,
    ) {
        let Work {
            rc,
            in_buf,
            freq,
            band_e,
            band_log_e,
            band_log_e2,
            seen,
        } = work;
        let mode = self.set.mode;
        let start_band = self.set.start_band;
        // C `CC`: the channels of the input. `channels` is C `C`, the
        // channels coded in the packet. The input analyses and the
        // pre-filter work on `cc` channels, everything from the band
        // energies on on `channels`.
        let cc = self.set.channels;
        let pcm = &pcm[..api_frame_size * cc];
        let channels = asked.stream_channels.min(cc);
        let upsample = self.set.upsample;
        // Internal (48 kHz) frame size; `pcm` is at the API rate.
        let frame_size = api_frame_size * upsample;
        let nb_ebands = mode.nb_ebands;
        let end = asked.end_band.clamp(1, nb_ebands).max(start_band);
        let overlap = mode.overlap;

        // The encoder geometry requires frame_size == short_mdct_size << lm
        // (120/240/480/960). Any other size would mis-size the MDCT buffers.
        // OpusEncoder::encode() validates this before reaching CELT.
        let Some(lm) = mode.lm_for(frame_size) else {
            panic!(
                "CeltEncoder: invalid frame_size {} (valid: {}..={} kHz multiples of {})",
                frame_size,
                mode.short_mdct_size,
                mode.short_mdct_size << mode.max_lm,
                mode.short_mdct_size
            );
        };

        // C `vbr_rate`: under VBR, the bits the frame should take, in 1/8
        // bit. `None` under CBR.
        let vbr_rate = (self.set.vbr && self.set.bitrate != OPUS_BITRATE_MAX)
            .then(|| bitrate_to_bits(self.set.bitrate, mode.fs, frame_size) << BITRES);
        let hybrid = start_band != 0;
        // C `nbCompressedBytes` on entry: the room the packet has.
        let packet_bytes = rc.storage as usize;
        let tell_initial = rc.tell();
        let tell_initial_frac = rc.tell_frac();
        let nb_filled_bytes_initial = ((tell_initial + 4) >> 3).max(0) as usize;
        let (mut nb_compressed_bytes, mut effective_bytes) = frame_bytes(
            self.set.constrained_vbr,
            go.reservoir,
            rc,
            vbr_rate,
            packet_bytes,
            tell_initial,
        );
        let mut total_bits = (nb_compressed_bytes * 8) as i32;

        // `in_buf` holds, per channel, `overlap` samples of history and then
        // the pre-emphasized frame (C `in`). The frame is written straight
        // into it.
        //
        // C 2017: tone and transient analysis see the *unfiltered* history in
        // the overlap head: the tail of the history in `prefilter_buf` (C
        // `prefilter_mem`). The prefiltered overlap of the previous frame
        // (`in_mem`) is put there afterwards. Analysing that one puts a step
        // between head and body wherever the comb filter was active, which
        // reads as a transient on steady pitched input.
        let buf_stride = frame_size + overlap;
        let max_period = COMBFILTER_MAXPERIOD;
        let in_buf = &mut in_buf[..buf_stride * cc];
        for (c, channel) in in_buf.chunks_exact_mut(buf_stride).enumerate() {
            let history_end = c * PREFILTER_STRIDE + max_period;
            channel[..overlap]
                .copy_from_slice(&self.prefilter_buf[history_end - overlap..history_end]);
        }
        preemphasis_input(
            pcm,
            cc,
            in_buf,
            buf_stride,
            overlap,
            upsample,
            mode.preemph[0],
            &mut self.preemph_mem,
        );

        let mut tf_estimate = 0.0f32;
        let mut tf_chan = 0;
        let mut weak_transient = false;

        // C 1969-2005: silence detection (sample_max, overlap_max and
        // lsb_depth). libopus measures the maxima on the API-rate `pcm`:
        // the first `C*(N-overlap)/upsample` samples, then the next
        // `C*overlap/upsample` ones. The order of the samples does not
        // change a maximum, so all channels are measured together.
        //
        // `C` is the number of coded channels (`channels`), but `pcm` holds
        // the `cc` input channels interleaved. So when a stereo input is
        // coded as mono, libopus measures only the first half of the frame,
        // with both input channels in it. The rest of the frame takes no
        // part in the silence flag. opus1 does the same.
        let api_overlap = overlap / upsample;
        let n_nonoverlap = api_frame_size.saturating_sub(api_overlap);
        let (body, rest) = pcm.split_at(n_nonoverlap * channels);
        let tail = &rest[..api_overlap * channels];
        let mut sample_max = max_abs(body, self.overlap_max);
        let new_overlap_max = max_abs(tail, 0.0);
        self.overlap_max = new_overlap_max;
        if new_overlap_max > sample_max {
            sample_max = new_overlap_max;
        }
        let threshold = 1.0 / ((1 << self.set.lsb_depth) as f32);
        let mut silence = sample_max <= threshold;
        if tell_initial == 1 {
            rc.encode_bit_logp(silence, 15);
        } else {
            silence = false;
        }
        // C `tell`: where the range coder stood on entry. A silent frame
        // counts as full, so nothing else is coded in it.
        let mut tell_c = tell_initial;
        // C `nbAvailableBytes = 2` of a silent frame under VBR.
        let mut silent_vbr = false;
        if silence {
            // "In VBR mode there is no need to send more than the minimum."
            if vbr_rate.is_some() {
                let target_bytes = nb_filled_bytes_initial + 2;
                if target_bytes < nb_compressed_bytes {
                    nb_compressed_bytes = target_bytes;
                    total_bits = (nb_compressed_bytes * 8) as i32;
                    rc.shrink(nb_compressed_bytes as u32);
                }
                // C `effectiveBytes=nbCompressedBytes=IMIN(..)`: the
                // analyses that still run go by the two bytes.
                effective_bytes = nb_compressed_bytes;
                silent_vbr = true;
            }
            let cur_tell = rc.tell();
            tell_c = (nb_compressed_bytes * 8) as i32;
            rc.nbits_total += tell_c - cur_tell;
        }
        // C 2032: Hybrid at a low CELT rate, on anything but voiced speech.
        let hybrid_low_rate = hybrid && effective_bytes < 15 && self.set.silk_signal_type != 2;
        // C `nbAvailableBytes`: what the packet has left, after the VBR bound.
        let nb_available_bytes = if silent_vbr {
            2
        } else {
            nb_compressed_bytes.saturating_sub(nb_filled_bytes_initial)
        };
        // C 1928-1930: the rate the allocation decisions go by.
        let frame_overhead = (40 * channels as i32 + 20) * ((400 >> lm) - 50);
        let mut equiv_rate = ((packet_bytes as i32 * 8 * 50) << (3 - lm)) - frame_overhead;
        if self.set.bitrate != OPUS_BITRATE_MAX {
            equiv_rate = equiv_rate.min(self.set.bitrate - frame_overhead);
        }

        // Tone detection (C 2022) and transient analysis (C 2027), both on
        // `in_buf` with its N + overlap samples per channel. libopus detects
        // the tone first. Here the two passes of the transient analysis come
        // first, because their loop also adds up the sums the tone detector
        // starts with. The decision about the transient comes last: it
        // needs the tone.
        //
        // The scratch buffer holds the mono mix for the tone detector in its
        // first half and the envelopes of the transient analysis in its
        // second half.
        let (mix, envelope) = self.w_analysis_tmp.split_at_mut(CELT_ANALYSIS_TMP / 2);
        // C 2027: an LFE frame is never analysed for transients.
        let passes = if self.set.complexity >= 1 && !self.set.lfe {
            Some(transient_passes(
                in_buf,
                buf_stride,
                cc,
                hybrid_low_rate,
                envelope,
                mix,
            ))
        } else {
            if cc == 2 {
                tone_mix_stereo(in_buf, &mut mix[..buf_stride]);
            }
            None
        };
        let tone_input: &[f32] = if cc == 2 {
            &mix[..buf_stride]
        } else {
            &in_buf[..buf_stride]
        };
        let (tone_freq, mut toneishness) =
            tone_detect(tone_input, mode.fs, passes.as_ref().map(|p| p.1));
        let mut is_transient = match &passes {
            Some((passes, _)) => transient_decision(
                passes,
                envelope,
                buf_stride,
                cc,
                &mut tf_estimate,
                &mut tf_chan,
                hybrid_low_rate,
                &mut weak_transient,
                tone_freq,
                toneishness,
            ),
            None => false,
        };
        // C 2093: a mono stream has only the one channel to analyse.
        if cc == 2 && channels == 1 {
            tf_chan = 0;
        }
        // Put the prefiltered overlap back for the prefilter and the MDCT
        // (C run_prefilter: `OPUS_COPY(in, st->in_mem, overlap)`).
        for (channel, saved) in in_buf
            .chunks_exact_mut(buf_stride)
            .zip(self.in_mem.chunks_exact(overlap))
        {
            channel[..overlap].copy_from_slice(saved);
        }
        // Clamp toneishness as in C 2034: toneishness = min(toneishness, 1 - tf_estimate)
        // For float, tf_estimate is log-domain; clamp to [0,1]
        toneishness = toneishness.min((1.0 - tf_estimate).clamp(0.0, 1.0));

        // C 2037-2043: find the pitch period and gain. A new filter is only
        // looked for when the packet has room for more than its parameters:
        // above 12 bytes per channel (3 bytes for LFE), outside Hybrid, not
        // in a silent frame, and with 16 bits left for the flag and the
        // period.
        let pf_enabled = ((self.set.lfe && nb_available_bytes > 3)
            || nb_available_bytes > 12 * channels)
            && !hybrid
            && !silence
            && tell_c + 16 <= total_bits
            && !self.set.disable_pf;
        // C 2043: the tapset this frame's comb filter uses and signals. The
        // spreading decision further down picks `tapset_decision` for the
        // *next* frame, so the value is taken here.
        let prefilter_tapset = go.tapset;
        // What `run_prefilter` does with the frame: search for a new filter
        // (a tone at any complexity, a pitch from complexity 5 up), or fade
        // out the filter of the frame before.
        let pf_search = pf_enabled && (toneishness > 0.99 || self.set.complexity >= 5);
        let (pf_on, gain1, pitch_index) = if pf_search || self.prefilter_gain != 0.0 {
            run_prefilter(
                in_buf,
                &mut self.prefilter_buf,
                self.prefilter_period,
                self.prefilter_gain,
                self.prefilter_tapset,
                prefilter_tapset,
                mode.window,
                cc,
                frame_size,
                overlap,
                &mut self.w_prefilter_pitch_buf,
                &mut self.w_prefilter_before,
                &mut self.w_prefilter_after,
                self.set.loss_rate,
                tf_estimate,
                nb_available_bytes,
                tone_freq,
                toneishness,
                self.set.complexity,
                pf_enabled,
                asked
                    .analysis
                    .valid
                    .then_some(asked.analysis.max_pitch_ratio),
            )
        } else {
            // Nothing to search for and nothing to fade out: `run_prefilter`
            // would leave the frame as it is. Its history still has to stay
            // current for the analysis head above and for the pitch search
            // when the comb filter turns back on.
            for c in 0..cc {
                let body = c * buf_stride + overlap;
                push_prefilter_history(
                    &mut self.prefilter_buf[c * PREFILTER_STRIDE..][..max_period],
                    &in_buf[body..body + frame_size],
                );
            }
            (false, 0.0f32, COMBFILTER_MINPERIOD)
        };
        // C 2042-2044: the pitch period jumped by more than a quarter while
        // the filter of this or the last frame was strong. Only the VBR
        // target reads it, and only with a valid analysis. libopus compares
        // with the old period after `run_prefilter` raised it to at least
        // `COMBFILTER_MINPERIOD`, and in double precision.
        let pitch_change = {
            let old_period = self.prefilter_period.max(COMBFILTER_MINPERIOD) as f64;
            let pitch = pitch_index as f64;
            (gain1 > 0.4 || self.prefilter_gain > 0.4)
                && (!asked.analysis.valid || asked.analysis.tonality as f64 > 0.3)
                && (pitch > 1.26 * old_period || pitch < 0.79 * old_period)
        };

        // Save the prefiltered overlap for the next frame (C run_prefilter:
        // `OPUS_COPY(st->in_mem, in + N, overlap)`). These are the last
        // `overlap` samples of `in_buf`, which the prefilter changed in place.
        for (channel, saved) in in_buf
            .chunks_exact(buf_stride)
            .zip(self.in_mem.chunks_exact_mut(overlap))
        {
            saved.copy_from_slice(&channel[frame_size..]);
        }
        // Room for the spectra of all input channels: a mono stream of a
        // stereo input is mixed from both (`compute_mdcts`).
        let freq = &mut freq[..frame_size * cc];
        let band_e = &mut band_e[..nb_ebands * channels];
        let band_log_e = &mut band_log_e[..nb_ebands * channels];

        if start_band == 0 && !silence && rc.tell() + 16 <= total_bits {
            rc.encode_bit_logp(pf_on, 1);
            if pf_on {
                let qg = (gain1 / 0.09375 - 1.0 + 0.5).floor() as i32;
                let qg = qg.clamp(0, 7);
                let pi = (pitch_index + 1) as u32;
                let octave = 32 - pi.leading_zeros();
                let octave = (octave as i32 - 5).max(0) as u32;
                rc.enc_uint(octave, 6);
                rc.enc_bits(pi - (16 << octave), 4 + octave);
                rc.enc_bits(qg as u32, 3);
                rc.encode_icdf(prefilter_tapset, &TAPSET_ICDF, 2);
            }
        }

        // C 2068-2075: the frame is coded with short blocks if it is a
        // transient and the packet has room for the flag. The flag itself
        // is written after the last check below (C 2234).
        let mut short_blocks = false;
        // C `transient_got_disabled`: the frame could not signal a
        // transient. It still counts as one for `consec_transient`.
        let mut transient_got_disabled = false;
        if lm > 0 && rc.tell() + 3 <= total_bits {
            short_blocks = is_transient;
        } else {
            // A frame that cannot signal a transient is not one. 2.5 ms
            // frames have no transient flag, and a packet that is already
            // full has no room for it. The decoder reads every later symbol
            // of such a frame as non-transient.
            is_transient = false;
            transient_got_disabled = true;
        }
        let second_mdct = short_blocks && self.set.complexity >= 8;
        // C `bandLogE2`: the energies from long blocks, which the dynamic
        // allocation compares with those of the frame before.
        let band_log_e2 = &mut band_log_e2[..nb_ebands * channels];
        if second_mdct {
            compute_mdcts(
                mode, false, in_buf, buf_stride, freq, frame_size, channels, cc, lm, upsample,
            );
            let band_e2 = &mut self.w_band_e2[..nb_ebands * channels];
            compute_band_energies(mode, freq, band_e2, end, channels, lm);
            amp2log2_enc(mode, end, band_e2, band_log_e2, channels);
            for c in 0..channels {
                for i in 0..end {
                    band_log_e2[c * nb_ebands + i] += lm as f32 * 0.5;
                }
            }
        }
        compute_mdcts(
            mode,
            short_blocks,
            in_buf,
            buf_stride,
            freq,
            frame_size,
            channels,
            cc,
            lm,
            upsample,
        );
        compute_band_energies(mode, freq, band_e, end, channels, lm);
        if self.set.lfe {
            // C 2101-2108: everything of interest in an LFE channel is in
            // bands 0 and 1. The other bands are held 80 dB below band 0,
            // so they cost next to nothing. An LFE frame is never
            // transient.
            let limit = 1e-4 * band_e[0];
            for e in band_e.iter_mut().take(end).skip(2) {
                *e = e.min(limit).max(1e-15);
            }
        }
        // C 2109: the energies of all bands, also of those below the first
        // coded band of a Hybrid frame. The dynamic allocation looks at
        // them.
        amp2log2_enc(mode, end, band_e, band_log_e, channels);

        // C 2772: remember the tapset this frame was filtered with. The
        // decoder cross-fades from it at the start of the next frame, so it
        // must not be the `tapset_decision` just updated for the next frame.
        // The period is kept even when the filter is off (C 2770). The next
        // frame then takes up a pitch that continues it more readily
        // (run_prefilter: `pf_threshold`, and `remove_doubling`).
        self.prefilter_period = pitch_index;
        self.prefilter_gain = gain1;
        self.prefilter_tapset = prefilter_tapset;

        *seen = Seen {
            analysis: asked.analysis,
            cc,
            channels,
            frame_size,
            end,
            lm,
            vbr_rate,
            tell_initial_frac,
            nb_compressed_bytes,
            effective_bytes,
            total_bits,
            nb_available_bytes,
            silence,
            hybrid_low_rate,
            equiv_rate,
            tf_estimate,
            tf_chan,
            weak_transient,
            tone_freq,
            toneishness,
            is_transient,
            short_blocks,
            transient_got_disabled,
            second_mdct,
            pf_on,
            pitch_change,
        };
    }
}

impl Rest {
    /// What the next frame's analysis reads of this stream's coding.
    pub(super) fn go(&self) -> Go {
        Go {
            reservoir: self.vbr_state.reservoir,
            tapset: self.tapset_decision,
        }
    }

    /// Code the frame analysed into `work`. `go` is called once, as soon as
    /// the next frame's analysis has all it reads of this one.
    pub(super) fn run(&mut self, work: &mut Work, go: impl FnOnce(Go)) {
        let Work {
            rc,
            in_buf,
            freq,
            band_e,
            band_log_e,
            band_log_e2,
            seen,
        } = work;
        let Seen {
            analysis,
            cc,
            channels,
            frame_size,
            end,
            lm,
            vbr_rate,
            tell_initial_frac,
            mut nb_compressed_bytes,
            effective_bytes,
            mut total_bits,
            nb_available_bytes,
            silence,
            hybrid_low_rate,
            equiv_rate,
            mut tf_estimate,
            tf_chan,
            weak_transient,
            tone_freq,
            toneishness,
            mut is_transient,
            mut short_blocks,
            transient_got_disabled,
            second_mdct,
            pf_on,
            pitch_change,
        } = *seen;
        let mode = self.set.mode;
        let start_band = self.set.start_band;
        let upsample = self.set.upsample;
        let nb_ebands = mode.nb_ebands;
        let hybrid = start_band != 0;
        let buf_stride = frame_size + mode.overlap;
        let in_buf = &mut in_buf[..buf_stride * cc];
        let freq = &mut freq[..frame_size * cc];
        let band_e = &mut band_e[..nb_ebands * channels];
        let band_log_e = &mut band_log_e[..nb_ebands * channels];
        let band_log_e2 = &mut band_log_e2[..nb_ebands * channels];
        let x_pad_end = (frame_size * channels + STRIDE_ACCESS_PAD).min(self.w_x.len());
        let x = &mut self.w_x[..x_pad_end];

        self.w_error[..nb_ebands * channels].fill(0.0);
        let error = &mut self.w_error[..nb_ebands * channels];

        // C 2111-2188: with an energy mask, find out how much the other
        // surround channels mask this stream. Not for Hybrid and not for LFE.
        let mut surround_dynalloc = [0.0f32; CELT_NB_EBANDS];
        let (surround_masking, surround_trim) = match &self.set.energy_mask {
            Some(energy_mask) if !hybrid && !self.set.lfe => surround_masking_analysis(
                mode,
                energy_mask,
                channels,
                self.last_coded_bands,
                &mut surround_dynalloc,
            ),
            _ => (0.0, 0.0),
        };

        // C 2189-2206: temporal VBR (not for LFE). A frame whose spectrum
        // is above the slow average `spec_avg` gets more bits, a quieter
        // one fewer.
        let mut temporal_vbr = 0.0f32;
        if !self.set.lfe && end > start_band {
            let mut follow = -10.0f32;
            let mut frame_avg = 0.0f32;
            let offset = if short_blocks { 0.5 * lm as f32 } else { 0.0 };
            for i in start_band..end {
                follow = (follow - 1.0).max(band_log_e[i] - offset);
                if channels == 2 {
                    follow = follow.max(band_log_e[i + nb_ebands] - offset);
                }
                frame_avg += follow;
            }
            frame_avg /= (end - start_band) as f32;
            temporal_vbr = (frame_avg - self.spec_avg).clamp(-1.5, 3.0);
            self.spec_avg += 0.02 * temporal_vbr;
        }

        if !second_mdct {
            band_log_e2.copy_from_slice(band_log_e);
        }

        // C 2215-2232: "Last chance to catch any transient we might have
        // missed in the time-domain analysis". The frame is coded again
        // with short blocks when its energy jumped up from the frame
        // before.
        if lm > 0
            && rc.tell() + 3 <= total_bits
            && !is_transient
            && self.set.complexity >= 5
            && !self.set.lfe
            && !hybrid
            && patch_transient_decision(
                band_log_e,
                &self.old_band_e,
                nb_ebands,
                start_band,
                end,
                channels,
            )
        {
            is_transient = true;
            short_blocks = true;
            compute_mdcts(
                mode, true, in_buf, buf_stride, freq, frame_size, channels, cc, lm, upsample,
            );
            compute_band_energies(mode, freq, band_e, end, channels, lm);
            amp2log2_enc(mode, end, band_e, band_log_e, channels);
            // "Compensate for the scaling of short vs long mdcts"
            for c in 0..channels {
                for i in 0..end {
                    band_log_e2[c * nb_ebands + i] += lm as f32 * 0.5;
                }
            }
            tf_estimate = 0.2;
        }

        if lm > 0 && rc.tell() + 3 <= total_bits {
            rc.encode_bit_logp(is_transient, 3);
        }

        normalise_bands(mode, freq, x, band_e, end, channels, (1 << lm) as usize);

        // C 2244: the time-frequency resolution of each band is analysed
        // except for Hybrid, LFE, tones and very low bitrates.
        let enable_tf_analysis = effective_bytes >= 15 * channels
            && !hybrid
            && self.set.complexity >= 2
            && !self.set.lfe
            && toneishness < 0.98;

        // C 2250: the dynamic allocation looks at the energies of the frame
        // before, so it runs before the coarse energy is quantized.
        self.w_offsets[..nb_ebands].fill(0);
        let offsets = &mut self.w_offsets[..nb_ebands];
        let mut importance = [13i32; MAX_NB_EBANDS];
        let mut spread_weight = [0i32; MAX_NB_EBANDS];
        let dynalloc = dynalloc_analysis(
            mode,
            band_log_e,
            band_log_e2,
            &self.old_band_e,
            start_band,
            end,
            channels,
            offsets,
            self.set.lsb_depth,
            is_transient,
            self.set.vbr,
            self.set.constrained_vbr,
            lm,
            effective_bytes as i32,
            self.set.lfe,
            &surround_dynalloc,
            &mut importance,
            &mut spread_weight,
            tone_freq,
            toneishness,
            analysis.valid.then_some(&analysis.leak_boost),
        );

        self.w_tf_res[..nb_ebands].fill(0);
        let tf_res = &mut self.w_tf_res[..nb_ebands];
        // C 2254-2281: "Disable variable tf resolution for hybrid and at
        // very low bitrate".
        let tf_select = if enable_tf_analysis {
            let lambda = 80.max(20480 / effective_bytes.max(1) + 2) as i32;
            tf_analysis(
                mode,
                end,
                is_transient,
                tf_res,
                lambda,
                x,
                frame_size,
                lm as i32,
                tf_estimate,
                tf_chan,
                &importance,
            )
        } else if hybrid && weak_transient {
            // A weak transient: long blocks with the better time resolution.
            tf_res[..end].fill(1);
            0
        } else if hybrid_low_rate {
            // Low-bitrate Hybrid: 5 ms time resolution rather than 2.5 ms.
            tf_res[..end].fill(0);
            is_transient as i32
        } else {
            tf_res[..end].fill(is_transient as i32);
            0
        };

        // C 2283-2297: "When the energy is stable, slightly bias energy
        // quantization towards the previous error to make the gain more
        // stable (a constant offset is better than fluctuations)."
        for c in 0..channels {
            for i in start_band..end {
                let k = i + c * nb_ebands;
                if (band_log_e[k] - self.old_band_e[k]).abs() < 2.0 {
                    band_log_e[k] -= 0.25 * self.energy_error[k];
                }
            }
        }
        quant_coarse_energy_advanced(
            mode,
            start_band,
            end,
            end,
            band_log_e,
            &mut self.old_band_e,
            total_bits as u32,
            error,
            rc,
            channels,
            lm,
            nb_available_bytes,
            self.set.force_intra,
            &mut self.delayed_intra,
            self.set.complexity >= 4,
            self.set.loss_rate,
            self.set.lfe,
        );

        // C 2360: the caps of the bands (init_caps).
        self.w_cap[..nb_ebands].fill(0);
        let cap = &mut self.w_cap[..nb_ebands];
        for (i, cap_i) in cap.iter_mut().enumerate() {
            let n = (mode.e_bands[i + 1] - mode.e_bands[i]) << lm;
            *cap_i = ((mode.cache.caps[nb_ebands * (2 * lm + channels - 1) + i] as i32 + 64)
                * channels as i32
                * n as i32)
                >> 2;
        }

        tf_encode(
            start_band,
            end,
            is_transient,
            tf_res,
            lm as i32,
            tf_select,
            rc,
        );

        // C 2401-2403: "Always use MS for 2.5 ms frames until we can do a
        // better analysis".
        let mut dual_stereo_val = if channels == 2 && lm != 0 {
            stereo_analysis(mode, x, lm as i32, frame_size) as i32
        } else {
            0
        };

        if channels == 2 {
            self.intensity = hysteresis_decision(
                equiv_rate / 1000,
                &INTEN_THRESHOLDS,
                &INTEN_HYSTERESIS,
                self.intensity,
            );
            // C 2408: `st->intensity = IMIN(end, IMAX(start, st->intensity))`.
            // The lower limit is needed for Hybrid, where the first coded
            // band is 17. The allocator writes the intensity band as its
            // distance from `start`. A band below `start` would be written
            // as a negative distance, and the decoder would read the rest
            // of the frame as noise.
            self.intensity = self.intensity.max(start_band as i32).min(end as i32);
        }

        // C 2305-2351: the spreading decision, coded when the packet has
        // room for it. Without room it is the normal one, at every
        // complexity. The next frame's decision starts from the value kept
        // here.
        if rc.tell() + 4 <= total_bits {
            if self.set.lfe {
                // C 2307-2310: LFE always uses normal spreading and the
                // first comb-filter tap shape.
                self.tapset_decision = 0;
                self.spread_decision = SPREAD_NORMAL;
            } else if hybrid {
                // C 2311-2318: Hybrid spreads its two or four bands hard,
                // except on transients.
                self.spread_decision = if self.set.complexity == 0 {
                    SPREAD_NONE
                } else if short_blocks {
                    SPREAD_NORMAL
                } else {
                    crate::celt::bands::SPREAD_AGGRESSIVE
                };
            } else if short_blocks || self.set.complexity < 3 || nb_available_bytes < 10 * channels
            {
                self.spread_decision = if self.set.complexity == 0 {
                    SPREAD_NONE
                } else {
                    SPREAD_NORMAL
                };
            } else {
                // C 2343: the high-frequency average behind the tapset
                // decision is only updated on long blocks that use the
                // comb filter.
                let update_hf = pf_on && !short_blocks;
                self.spread_decision = spreading_decision(
                    mode,
                    x,
                    &mut self.tonal_average,
                    self.spread_decision,
                    &mut self.hf_average,
                    &mut self.tapset_decision,
                    update_hf,
                    end,
                    channels,
                    (1 << lm) as usize,
                    &spread_weight,
                );
            }
            rc.encode_icdf(self.spread_decision, &SPREAD_ICDF, 5);
        } else {
            self.spread_decision = SPREAD_NORMAL;
        }

        // C 2353-2355: for LFE, everything interesting is in the first band.
        if self.set.lfe {
            offsets[0] = (effective_bytes / 3).min(8) as i32;
        }

        let mut dynalloc_logp = 6i32;
        let total_bits_bitres = total_bits << BITRES;
        let mut total_boost = 0i32;
        let mut tell_frac = rc.tell_frac();

        for i in start_band..end {
            let width =
                channels as i32 * (mode.e_bands[i + 1] - mode.e_bands[i]) as i32 * (1 << lm);
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let mut dynalloc_loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            let mut j = 0i32;

            while tell_frac + (dynalloc_loop_logp << BITRES) < total_bits_bitres - total_boost
                && boost < cap[i]
            {
                let flag = j < offsets[i];
                rc.encode_bit_logp(flag, dynalloc_loop_logp as u32);
                tell_frac = rc.tell_frac();
                if !flag {
                    break;
                }
                boost += quanta;
                total_boost += quanta;
                dynalloc_loop_logp = 1;
                j += 1;
            }

            if j > 0 {
                dynalloc_logp = 2.max(dynalloc_logp - 1);
            }
            offsets[i] = boost;
        }

        // C 2385-2395: the allocation trim is 5 unless the packet has room to
        // signal another value. A decoder that finds no room assumes 5, so
        // an encoder that goes on with its own value allocates the bands
        // differently and the rest of the frame decodes as noise.
        let mut alloc_trim = 5;
        if rc.tell_frac() + (6 << BITRES) <= total_bits_bitres - total_boost {
            if hybrid || self.set.lfe {
                // C 2414-2418: Hybrid and LFE keep the neutral trim of 5,
                // and have no stereo saving.
                self.stereo_saving = 0.0;
            } else {
                alloc_trim = alloc_trim_analysis(
                    mode,
                    x,
                    band_log_e,
                    end,
                    lm as i32,
                    channels,
                    frame_size,
                    &mut self.stereo_saving,
                    tf_estimate,
                    self.intensity,
                    surround_trim,
                    equiv_rate,
                    analysis.valid.then_some(analysis.tonality_slope),
                );
            }
            rc.encode_icdf(alloc_trim, &TRIM_ICDF, 7);
        }
        // C 2427-2534: under VBR, the frame takes the bytes its target
        // calls for.
        if let Some(vbr_rate) = vbr_rate {
            let frame = VbrFrame {
                mode,
                lm,
                channels,
                hybrid,
                constrained_vbr: self.set.constrained_vbr,
                lfe: self.set.lfe,
                has_surround_mask: self.set.energy_mask.is_some(),
                silk_offset: self.set.silk_offset,
                last_coded_bands: self.last_coded_bands,
                intensity: self.intensity,
                stereo_saving: self.stereo_saving,
                equiv_rate,
                tell0_frac: tell_initial_frac,
                total_boost,
                dynalloc,
                tf_estimate,
                surround_masking,
                temporal_vbr,
                silence,
                analysis,
                pitch_change,
            };
            nb_compressed_bytes =
                self.vbr_state
                    .frame_bytes(&frame, vbr_rate, rc.tell_frac(), nb_compressed_bytes);
            total_bits = (nb_compressed_bytes * 8) as i32;
            rc.shrink(nb_compressed_bytes as u32);
        }

        // The next frame's analysis reads nothing else of this one: it can
        // start while the bands are coded.
        go(Go {
            reservoir: self.vbr_state.reservoir,
            tapset: self.tapset_decision,
        });

        // C 2632: the allocator lowers `st->intensity` to the coded bands,
        // or sets it to 0 when the packet has no room to signal it. The next
        // frame's hysteresis starts from that value.
        self.w_pulses[..nb_ebands].fill(0);
        let pulses = &mut self.w_pulses[..nb_ebands];

        let stereo = channels > 1;
        let ebands_stereo = if stereo {
            nb_ebands * channels
        } else {
            nb_ebands
        };
        self.w_fine_priority[..ebands_stereo].fill(0);
        let fine_priority = &mut self.w_fine_priority[..ebands_stereo];
        self.w_ebits[..ebands_stereo].fill(0);
        let ebits = &mut self.w_ebits[..ebands_stereo];
        let mut balance = 0;

        // C: bits = packet_bits - tell - 1; then subtract anti_collapse_rsv
        // (celt_encoder.c:2614-2618) BEFORE the allocation.
        let mut alloc_bits = (total_bits << BITRES) - rc.tell_frac() - 1;
        let anti_collapse_rsv = if is_transient && lm >= 2 {
            if alloc_bits >= ((lm as i32 + 2) << BITRES) {
                1i32 << BITRES
            } else {
                0
            }
        } else {
            0
        };
        alloc_bits -= anti_collapse_rsv;

        // C 2603-2624: `signalBandwidth`, the last band the allocator may
        // keep when it skips bands from the top: `end - 1`. With a valid
        // analysis, the bandwidth the analysis found, but at least a band
        // that grows with the rate per coded channel. LFE keeps bands 0 and
        // 1 only.
        let mut signal_bandwidth = end as i32 - 1;
        if analysis.valid {
            let c = channels as i32;
            let min_bandwidth = if equiv_rate < 32000 * c {
                13
            } else if equiv_rate < 48000 * c {
                16
            } else if equiv_rate < 60000 * c {
                18
            } else if equiv_rate < 80000 * c {
                19
            } else {
                20
            };
            signal_bandwidth = analysis.bandwidth.max(min_bandwidth);
        }
        if self.set.lfe {
            signal_bandwidth = 1;
        }
        let coded_bands = clt_compute_allocation(
            mode,
            start_band,
            end,
            offsets,
            cap,
            alloc_trim,
            &mut self.intensity,
            &mut dual_stereo_val,
            alloc_bits,
            &mut balance,
            pulses,
            ebits,
            fine_priority,
            channels as i32,
            lm as i32,
            rc,
            // The bands coded in the frames before: bands below it are
            // kept with a lower threshold, so that they do not go in and
            // out from frame to frame.
            self.last_coded_bands,
            signal_bandwidth,
        );
        // C 2630-2633: the number of coded bands moves by at most one band
        // per frame.
        self.last_coded_bands = if self.last_coded_bands != 0 {
            (self.last_coded_bands + 1).min((self.last_coded_bands - 1).max(coded_bands))
        } else {
            coded_bands
        };

        quant_fine_energy(
            mode,
            start_band,
            end,
            &mut self.old_band_e,
            error,
            ebits,
            rc,
            channels,
        );
        self.energy_error.fill(0.0);

        self.w_collapse_masks[..nb_ebands * channels].fill(0);
        let collapse_masks = &mut self.w_collapse_masks[..nb_ebands * channels];
        let (x_split, y_split) = x.split_at_mut(frame_size);
        let y_opt = if channels == 2 { Some(y_split) } else { None };

        let mut dual_stereo = dual_stereo_val != 0;

        // C 2674-2679. At complexity 8 and above `quant_all_bands_enc`
        // resynthesises the bands for its second pass per stereo band
        // (`theta_rdo`). The seed is `st->rng`.
        let mut seed = self.rng;
        crate::celt::bands::quant_all_bands_enc_with(
            mode,
            start_band,
            end,
            x_split,
            y_opt,
            collapse_masks,
            band_e,
            pulses,
            short_blocks,
            self.spread_decision,
            &mut dual_stereo,
            self.intensity as usize,
            tf_res,
            (total_bits << BITRES) - anti_collapse_rsv,
            &mut balance,
            rc,
            lm as i32,
            coded_bands,
            &mut seed,
            self.set.complexity,
            self.set.disable_inv,
        );

        if anti_collapse_rsv > 0 {
            let anti_collapse_on = if self.consec_transient < 2 {
                1u32
            } else {
                0u32
            };
            rc.enc_bits(anti_collapse_on, 1);
        }

        quant_energy_finalise(
            mode,
            start_band,
            end,
            &mut self.old_band_e,
            error,
            ebits,
            fine_priority,
            total_bits - rc.tell(),
            rc,
            channels,
        );
        // C 2729-2735: keep what the quantizer left over for the next frame.
        for c in 0..channels {
            for i in start_band..end {
                let k = i + c * nb_ebands;
                self.energy_error[k] = error[k].clamp(-0.5, 0.5);
            }
        }

        if silence {
            for v in self.old_band_e[..channels * nb_ebands].iter_mut() {
                *v = -28.0;
            }
        }

        // C 2776-2778: a mono stream of a stereo input leaves its energies
        // as the history of both channels.
        if cc == 2 && channels == 1 {
            self.old_band_e.copy_within(0..nb_ebands, nb_ebands);
        }

        self.last_band_log_e.copy_from_slice(&self.old_band_e);

        if !is_transient {
            self.old_band_e3.copy_from_slice(&self.old_band_e2);
            self.old_band_e2.copy_from_slice(&self.old_band_e);
        } else {
            for i in 0..cc * nb_ebands {
                self.old_band_e2[i] = self.old_band_e2[i].min(self.old_band_e[i]);
            }
        }
        // C 2789-2802: "In case start or end were to change". The bands
        // this frame did not code have no energy the next frame could
        // predict from.
        for c in 0..cc {
            let base = c * nb_ebands;
            for i in (0..start_band).chain(end..nb_ebands) {
                self.old_band_e[base + i] = 0.0;
                self.old_band_e2[base + i] = OLD_LOG_E_RESET;
                self.old_band_e3[base + i] = OLD_LOG_E_RESET;
            }
        }

        // C 2815-2817: room left in the packet is not written to;
        // `RangeCoder::done` clears it. Do not pad it with zero bits here:
        // that moves raw bits that are not written out yet away from the
        // end of the packet, and the decoder reads zeros in their place.

        // C 2809-2812: every 2.5 ms frame, and every frame without room for
        // the transient flag, counts as a transient here. After two such
        // frames the next transient frame has no anti-collapse.
        // A long stream of 2.5 ms frames would overflow a plain count.
        if is_transient || transient_got_disabled {
            self.consec_transient = self.consec_transient.saturating_add(1);
        } else {
            self.consec_transient = 0;
        }
        // C 2813: `st->rng = enc->rng`.
        self.rng = rc.rng;
    }
}

/// The bytes a frame may take, and the bytes its target rate calls for:
/// under constrained VBR the reservoir bounds the first.
fn frame_bytes(
    constrained_vbr: bool,
    reservoir: i32,
    rc: &mut RangeCoder,
    vbr_rate: Option<i32>,
    packet_bytes: usize,
    tell: i32,
) -> (usize, usize) {
    let nb_filled_bytes = ((tell + 4) >> 3).max(0) as usize;
    let nb_available = packet_bytes.saturating_sub(nb_filled_bytes);
    let effective_bytes = match vbr_rate {
        Some(rate) => (rate >> (BITRES + 3)).max(0) as usize,
        None => nb_available,
    };
    let constrained_rate = vbr_rate.filter(|_| constrained_vbr);
    let max_allowed = constrained_vbr_bytes(constrained_rate, reservoir, tell, nb_available);
    if max_allowed < nb_available {
        let nb_compressed_bytes = nb_filled_bytes + max_allowed;
        rc.shrink(nb_compressed_bytes as u32);
        (nb_compressed_bytes, effective_bytes)
    } else {
        (packet_bytes, effective_bytes)
    }
}

const OLD_LOG_E_RESET: f32 = -28.0;

#[rustfmt::skip]
const INV_TABLE: [u8; 128] = [
    255, 255, 156, 110, 86, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25,
     23,  22,  21,  20, 19, 18, 17, 16, 16, 15, 15, 14, 13, 13, 12, 12,
     12,  12,  11,  11, 11, 10, 10, 10,  9,  9,  9,  9,  9,  9,  8,  8,
      8,   8,   8,   7,  7,  7,  7,  7,  7,  6,  6,  6,  6,  6,  6,  6,
      6,   6,   6,   6,  6,  6,  6,  6,  6,  5,  5,  5,  5,  5,  5,  5,
      5,   5,   5,   5,  5,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,
      4,   4,   4,   4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  3,  3,
      3,   3,   3,   3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  2,
];

/// Scratch of the tone and transient analyses, in two halves. Each half has
/// room for the longest frame (20 ms) and the overlap. The first half holds
/// the mono mix `tone_detect` analyses for stereo input. The second half
/// holds the envelopes of `transient_passes`: half as many values per
/// channel.
const CELT_ANALYSIS_TMP: usize = 2 * (CELT_ENC_MAX_FRAME + CELT_OVERLAP);
