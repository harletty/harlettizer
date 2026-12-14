/* Adapted from opus1 0.3.0, src/silk/control_codec.rs.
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

use crate::silk::define::*;
use crate::silk::macros::silk_fix_const;
use crate::silk::structs::*;
use crate::silk::tables_nlsf::*;

// silk_setup_fs and silk_setup_complexity for one 10 ms frame at
// complexity 10. The encoder never changes its internal rate.
pub fn configure(ps_enc: &mut SilkEncoderState, fs_khz: i32) {
    let cmn = &mut ps_enc.s_cmn;
    cmn.nb_subfr = 2;
    cmn.prev_lag = 100;
    cmn.first_frame_after_reset = 1;
    ps_enc.s_shape.last_gain_index = 10;
    ps_enc.s_nsq.lag_prev = 100;
    ps_enc.s_nsq.prev_gain_q16 = 65536;
    cmn.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;

    cmn.fs_khz = fs_khz;

    if fs_khz == 8 {
        cmn.predict_lpc_order = MIN_LPC_ORDER as i32;
        ps_enc.ps_nlsf_cb = Some(&SILK_NLSF_CB_NB_MB);
    } else {
        cmn.predict_lpc_order = MAX_LPC_ORDER as i32;
        ps_enc.ps_nlsf_cb = Some(&SILK_NLSF_CB_WB);
    }

    cmn.subfr_length = SUB_FRAME_LENGTH_MS as i32 * fs_khz;
    cmn.frame_length = cmn.subfr_length * cmn.nb_subfr;
    cmn.ltp_mem_length = LTP_MEM_LENGTH_MS as i32 * fs_khz;
    cmn.la_pitch = LA_PITCH_MS as i32 * fs_khz;

    cmn.pitch_lpc_win_length = (10 + 2 * LA_PITCH_MS as i32) * fs_khz;
    cmn.pitch_estimation_complexity = SILK_PE_MAX_COMPLEX as i32;
    cmn.pitch_estimation_threshold_q16 = silk_fix_const(0.7, 16);

    cmn.shaping_lpc_order = 24;
    cmn.la_shape = 5 * cmn.fs_khz;
    cmn.n_states_delayed_decision = 4;
    cmn.use_interpolated_nlsfs = 1;
    cmn.n_nlsf_survivors = 16;
    cmn.warping_q16 = cmn.fs_khz * 983;

    ps_enc.pitch_estimation_lpc_order = cmn.predict_lpc_order;
    cmn.shape_win_length = cmn.subfr_length + 2 * cmn.la_shape;
}
