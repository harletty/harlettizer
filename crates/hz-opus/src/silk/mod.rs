/* Adapted from opus1 0.3.0, src/silk/enc_api.rs.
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
//! SILK for 10 ms IAMF packets with a single coded channel.
//! The fixed music settings select 16 kHz wideband or 8 kHz for LFE.
//! There is no packet loss compensation, DTX or in-band FEC.

// Keep the reference DSP loops and separate predictor inputs easy to
// compare to SILK, including the order of floating-point accumulations.
#![allow(
    clippy::needless_range_loop,
    clippy::explicit_counter_loop,
    clippy::too_many_arguments
)]

mod ana_filt_bank_1;
mod control_codec;
mod control_snr;
mod define;
mod encode_indices;
mod encode_pulses;
mod flp;
mod gain_quant;
mod init_encoder;
mod interpolate;
mod lin2log;
mod log2lin;
mod lpc_analysis;
mod lpc_fit;
mod macros;
mod nlsf;
mod nlsf_decode;
mod nlsf_del_dec_quant;
mod nlsf_encode;
mod nlsf_unpack;
mod nsq_del_dec;
mod resampler;
mod shell_coder;
mod sigm;
mod sigproc_fix;
mod sort;
mod structs;
mod tables;
mod tables_nlsf;
mod tuning_parameters;
mod vad;
mod vq_wmat_ec;

use crate::celt::range_coder::RangeCoder;
use control_snr::silk_control_snr;
use define::*;
use encode_indices::silk_encode_indices;
use encode_pulses::silk_encode_pulses;
use init_encoder::silk_init_encoder;
use nsq_del_dec::silk_nsq_del_dec;
use structs::*;
use tuning_parameters::BITRESERVOIR_DECAY_TIME_MS;
use vad::silk_vad_get_sa_q8;

#[inline]
fn select<T>(yes: bool, a: T, b: T) -> T {
    if yes { a } else { b }
}

fn detect_voice(state: &mut SilkEncoderState, input: &[i16], active: bool) -> bool {
    silk_vad_get_sa_q8(state, input, input.len());
    let cmn = &mut state.s_cmn;
    if !active {
        cmn.speech_activity_q8 = cmn.speech_activity_q8.min(SPEECH_ACTIVITY_DTX_THRES_Q8 - 1);
    }
    let voice = cmn.speech_activity_q8 >= SPEECH_ACTIVITY_DTX_THRES_Q8;
    cmn.indices.signal_type = if voice {
        TYPE_UNVOICED
    } else {
        TYPE_NO_VOICE_ACTIVITY
    } as i8;
    voice
}

fn encode_frame(ps_enc: &mut SilkEncoderState, input: &[i16], rc: &mut RangeCoder) {
    let cond_coding = CODE_INDEPENDENTLY;
    let mut s_enc_ctrl = SilkEncoderControl::default();

    ps_enc.s_cmn.indices.seed = (ps_enc.s_cmn.frame_counter & 3) as i8;
    ps_enc.s_cmn.frame_counter = (ps_enc.s_cmn.frame_counter + 1) & 3;

    let frame_length = ps_enc.s_cmn.frame_length as usize;
    let ltp_mem_length = ps_enc.s_cmn.ltp_mem_length as usize;

    let x_frame_idx = ltp_mem_length;

    let la_shape_max = 5 * ps_enc.s_cmn.fs_khz as usize;
    let new_samples_idx = x_frame_idx + la_shape_max;
    for (x, &v) in ps_enc.s_cmn.x_buf[new_samples_idx..].iter_mut().zip(input) {
        *x = v as f32;
    }
    let mut x16 = [0i16; 160];
    for (y, x) in x16.iter_mut().zip(&ps_enc.s_cmn.x_buf[x_frame_idx..]) {
        *y = x.round_ties_even() as i16;
    }
    flp::silk_encode_frame_flp_analysis(ps_enc, &mut s_enc_ctrl, cond_coding);
    let mut pred_coef_q12_flat = [0i16; 2 * MAX_LPC_ORDER];
    pred_coef_q12_flat[..MAX_LPC_ORDER].copy_from_slice(&s_enc_ctrl.pred_coef_q12[0]);
    pred_coef_q12_flat[MAX_LPC_ORDER..].copy_from_slice(&s_enc_ctrl.pred_coef_q12[1]);

    let winner_seed = silk_nsq_del_dec(
        &ps_enc.s_cmn,
        &mut ps_enc.s_nsq,
        &ps_enc.s_cmn.indices,
        &x16,
        &mut ps_enc.pulses,
        &pred_coef_q12_flat,
        &s_enc_ctrl.ltp_coef_q14,
        &s_enc_ctrl.ar_q13,
        &s_enc_ctrl.harm_shape_gain_q14,
        &s_enc_ctrl.tilt_q14,
        &s_enc_ctrl.lf_shp_q14,
        &s_enc_ctrl.gains_q16,
        &s_enc_ctrl.pitch_l,
        s_enc_ctrl.lambda_q10,
        s_enc_ctrl.ltp_scale_q14,
    );

    ps_enc.s_cmn.indices.seed = winner_seed as i8;
    silk_encode_indices(ps_enc, rc);
    silk_encode_pulses(
        rc,
        ps_enc.s_cmn.indices.signal_type as i32,
        ps_enc.s_cmn.indices.quant_offset_type as i32,
        &mut ps_enc.pulses,
        ps_enc.s_cmn.frame_length as usize,
    );

    let move_len = ltp_mem_length + 5 * ps_enc.s_cmn.fs_khz as usize;
    ps_enc
        .s_cmn
        .x_buf
        .copy_within(frame_length..frame_length + move_len, 0);

    ps_enc.s_cmn.prev_lag = s_enc_ctrl.pitch_l[ps_enc.s_cmn.nb_subfr as usize - 1];
    ps_enc.s_cmn.prev_signal_type = ps_enc.s_cmn.indices.signal_type as i32;
    ps_enc.s_cmn.first_frame_after_reset = 0;
}

// For fixed music allocations the 10 ms SILK frames always carry a
// single coded channel, even for stereo input. No LBRR, DTX or rate
// switch is enabled. One frame fits well below the 1275-byte cap.
pub(crate) struct State {
    encoder: SilkEncoderState,
    filter: resampler::SilkResamplerDown1_3,
    delay: [i16; 18],
    peak: f32,
}

impl State {
    pub fn new(lfe: bool) -> Self {
        let mut encoder = SilkEncoderState::default();
        silk_init_encoder(&mut encoder, 0);
        control_codec::configure(&mut encoder, if lfe { 8 } else { 16 });
        Self {
            encoder,
            filter: Default::default(),
            delay: [0; 18],
            peak: 0.,
        }
    }
    pub fn packet(
        &mut self,
        pcm: &[f32],
        filtered: &[f32],
        rate: usize,
        activity: Option<f32>,
        out: &mut [u8],
    ) -> Result<(usize, u32), crate::Error> {
        let enc = &mut self.encoder;
        let n = enc.s_cmn.frame_length as usize;
        let delay = if n == 80 { 18 } else { 12 };
        let mut input = [0i16; 498];
        input[..delay].copy_from_slice(&self.delay[..delay]);
        for (x, pair) in input[delay..]
            .iter_mut()
            .zip(filtered.chunks_exact(filtered.len() / 480))
        {
            let v = (pair.iter().sum::<f32>() * 32768.).round_ties_even() as i16;
            *x = if pair.len() == 2 {
                ((v as i32 + 1) >> 1) as i16
            } else {
                v
            };
        }
        self.delay[..delay].copy_from_slice(&input[480..480 + delay]);
        let mut samples = [0i16; 162];
        samples[..2].copy_from_slice(&enc.previous);
        resampler::decimate(
            480 / n,
            &mut self.filter,
            &mut samples[2..n + 2],
            &input[..480],
        );
        enc.previous.copy_from_slice(&samples[n..n + 2]);
        let mut rc = RangeCoder::new_encoder(1275);
        rc.encode_icdf(0, &[192, 0], 8);
        let bits = rate as i32 / 100 - 8;
        let target =
            (bits * 100 - enc.n_bits_exceeded * 1000 / BITRESERVOIR_DECAY_TIME_MS).max(5000);
        let active = if crate::celt::analysis::is_digital_silence(pcm, 24) {
            false
        } else {
            let energy = crate::celt::pitch::celt_inner_prod(pcm, pcm) / pcm.len() as f32;
            if activity.unwrap_or(1.) > 0.1 {
                self.peak = (0.999 * self.peak).max(energy);
            }
            activity.unwrap_or(1.) >= 0.1 || self.peak < 316.23 * energy
        };
        let frame = &samples[1..=n];
        let voice = detect_voice(enc, frame, active);
        silk_control_snr(&mut enc.s_cmn, target);
        encode_frame(enc, frame, &mut rc);
        rc.patch_initial_bits((voice as u32) << 1, 2);
        let mut bytes = ((rc.tell() + 7) / 8) as usize;
        enc.n_bits_exceeded = (enc.n_bits_exceeded + 8 * bytes as i32 - bits).clamp(0, 10000);
        rc.done();
        if rc.error != 0 {
            return Err(crate::Error::NoSpace);
        }
        while bytes > 2 && rc.buf[bytes - 1] == 0 {
            bytes -= 1;
        }
        out[0] = if n == 80 { 0 } else { 0x40 };
        out[1..1 + bytes].copy_from_slice(&rc.buf[..bytes]);
        Ok((bytes + 1, rc.rng))
    }
}
