/* Adapted from opus1 0.3.0, src/silk/shell_coder.rs.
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

use crate::celt::range_coder::RangeCoder;
use crate::silk::tables::*;

#[inline]
fn combine_pulses(out: &mut [i32], input: &[i32], len: usize) {
    for k in 0..len {
        out[k] = input[2 * k] + input[2 * k + 1];
    }
}

#[inline]
fn encode_split(ps_range_enc: &mut RangeCoder, p_child1: i32, p: i32, shell_table: &[u8]) {
    if p > 0 {
        ps_range_enc.encode_icdf(
            p_child1,
            &shell_table[SILK_SHELL_CODE_TABLE_OFFSETS[p as usize] as usize..],
            8,
        );
    }
}

pub fn silk_shell_encoder(ps_range_enc: &mut RangeCoder, pulses0: &[i32]) {
    let mut pulses1 = [0i32; 8];
    let mut pulses2 = [0i32; 4];
    let mut pulses3 = [0i32; 2];
    let mut pulses4 = [0i32; 1];

    combine_pulses(&mut pulses1, pulses0, 8);
    combine_pulses(&mut pulses2, &pulses1, 4);
    combine_pulses(&mut pulses3, &pulses2, 2);
    combine_pulses(&mut pulses4, &pulses3, 1);

    encode_split(
        ps_range_enc,
        pulses3[0],
        pulses4[0],
        &SILK_SHELL_CODE_TABLE3,
    );

    encode_split(
        ps_range_enc,
        pulses2[0],
        pulses3[0],
        &SILK_SHELL_CODE_TABLE2,
    );

    encode_split(
        ps_range_enc,
        pulses1[0],
        pulses2[0],
        &SILK_SHELL_CODE_TABLE1,
    );
    encode_split(
        ps_range_enc,
        pulses0[0],
        pulses1[0],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses0[2],
        pulses1[1],
        &SILK_SHELL_CODE_TABLE0,
    );

    encode_split(
        ps_range_enc,
        pulses1[2],
        pulses2[1],
        &SILK_SHELL_CODE_TABLE1,
    );
    encode_split(
        ps_range_enc,
        pulses0[4],
        pulses1[2],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses0[6],
        pulses1[3],
        &SILK_SHELL_CODE_TABLE0,
    );

    encode_split(
        ps_range_enc,
        pulses2[2],
        pulses3[1],
        &SILK_SHELL_CODE_TABLE2,
    );

    encode_split(
        ps_range_enc,
        pulses1[4],
        pulses2[2],
        &SILK_SHELL_CODE_TABLE1,
    );
    encode_split(
        ps_range_enc,
        pulses0[8],
        pulses1[4],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses0[10],
        pulses1[5],
        &SILK_SHELL_CODE_TABLE0,
    );

    encode_split(
        ps_range_enc,
        pulses1[6],
        pulses2[3],
        &SILK_SHELL_CODE_TABLE1,
    );
    encode_split(
        ps_range_enc,
        pulses0[12],
        pulses1[6],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses0[14],
        pulses1[7],
        &SILK_SHELL_CODE_TABLE0,
    );
}
