/* Copyright (c) 2010-2011 Xiph.Org Foundation, Skype Limited
Written by Jean-Marc Valin and Koen Vos */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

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

/* Frame packing: Copyright (c) 2011 Xiph.Org Foundation, Jean-Marc Valin.
Distributed under the same terms as above. */
//! Opus framing and state for the 48 kHz CELT-only IAMF profiles.
mod analysis;
mod bands;
mod celt_lpc;
mod encoder;
mod fixedvec;
mod mathops;
mod modes;
mod pitch;
mod pvq;
mod quant_bands;
mod range_coder;
mod rate;
#[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
mod x86;
use crate::{Error, cwrs::rank, fft as transform, mdct, tables as window};
const OPUS_BITRATE_MAX: i32 = -1;
fn bitrate_to_bits(bitrate: i32, fs: i32, n: usize) -> i32 {
    (bitrate as i64 * 6 / (6 * fs as i64 / n as i64)) as i32
}
fn sort_by<T>(a: &mut [T], f: impl FnMut(&T, &T) -> std::cmp::Ordering) {
    a.sort_unstable_by(f)
}
use crate::Profile;
use analysis::{AnalysisPcm, TonalityAnalysisState};
use encoder::CeltEncoder;
use range_coder::RangeCoder;

#[inline]
fn reject_dc<const CHANNELS: usize>(input: &[f32], output: &mut [f32], state: &mut [f32; 2]) {
    let coef = 6.3f32 * 3. / 48000.;
    let mut dc = *state;
    for (src, dst) in input
        .chunks_exact(CHANNELS)
        .zip(output.chunks_exact_mut(CHANNELS))
    {
        for c in 0..CHANNELS {
            dst[c] = src[c] - dc[c];
            dc[c] = coef * src[c] + 1e-30 + (1. - coef) * dc[c];
        }
    }
    *state = dc;
}

pub(super) struct State {
    encoder: CeltEncoder,
    analysis: TonalityAnalysisState,
    dc: [f32; 2],
    history: [f32; 384],
    rate: usize,
}
impl State {
    pub(super) fn new(profile: Profile) -> Self {
        let mut encoder = CeltEncoder::new(modes::default_mode(), profile.channels());
        let rate = match profile {
            Profile::Lfe => 24000,
            Profile::Mono => 96000,
            Profile::Stereo => 192000,
        };
        encoder.set_end_band(if matches!(profile, Profile::Lfe) {
            13
        } else {
            21
        });
        encoder.complexity = 10;
        encoder.set_bitrate(rate as i32).unwrap();
        encoder.set_vbr(true);
        encoder.set_constrained_vbr(true);
        Self {
            encoder,
            analysis: TonalityAnalysisState::new(48000),
            dc: [0.; 2],
            history: [0.; 384],
            rate,
        }
    }
    pub(super) fn packet(
        &mut self,
        pcm: &[f32],
        n: usize,
        profile: Profile,
        out: &mut [u8],
    ) -> Result<(usize, u32), Error> {
        let ch = profile.channels();
        let frame = n.min(960);
        let count = n / frame;
        let mut frames = [0; 3825];
        let mut lens = [0; 3];
        // Analyse the whole input once. For 40/60 ms packets only rewind
        // the read cursor, so each 20 ms frame sees its own analysis.
        let cursor = self.analysis.read_cursor();
        let mut info = self.analysis.run(
            AnalysisPcm {
                pcm,
                channels: ch,
                frame_size: n,
            },
            n,
            24,
        );
        if count > 1 {
            self.analysis.set_read_cursor(cursor);
        }
        let mut end = 0;
        let mut rng = 0;
        for (i, input) in pcm.chunks_exact(frame * ch).enumerate() {
            if count > 1 {
                info = self.analysis.get_info(frame);
            }
            self.encoder.set_analysis(&info);
            // The Opus audio application adds 4 ms before CELT's 2.5 ms overlap.
            // Retain the tail even when the frame is shorter than that delay.
            let delay = 192 * ch;
            let mut filtered = [0.; 2304];
            filtered[..delay].copy_from_slice(&self.history[..delay]);
            // Keep each DC filter's history in a register across the frame.
            let dst = &mut filtered[delay..delay + input.len()];
            if ch == 1 {
                reject_dc::<1>(input, dst, &mut self.dc);
            } else {
                reject_dc::<2>(input, dst, &mut self.dc);
            }
            self.history[..delay].copy_from_slice(&filtered[input.len()..][..delay]);
            // For long packets libopus limits each 20 ms payload to its
            // nominal byte budget less the TOC byte.
            let max = if count == 1 {
                1275
            } else {
                self.rate / 400 - 1
            };
            let mut rc = RangeCoder::new_encoder(max as u32);
            self.encoder
                .encode(&filtered[..input.len()], frame, &mut rc);
            rc.done();
            if rc.error != 0 {
                return Err(Error::NoSpace);
            }
            rng = rc.rng;
            let size = rc.storage as usize;
            lens[i] = size;
            frames[end..end + size].copy_from_slice(&rc.buf[..size]);
            end += size;
        }
        // RFC 6716 section 3.2, including variable-length frame sizes.
        let same = lens[..count].iter().all(|&l| l == lens[0]);
        let code = match count {
            1 => 0,
            2 if same => 1,
            2 => 2,
            _ => 3,
        };
        let base = if matches!(profile, Profile::Lfe) {
            0x80
        } else {
            0xe0
        };
        out[0] = base | (((frame / 120).ilog2() as u8) << 3) | ((ch as u8 - 1) << 2) | code;
        let mut pos = 1;
        if count == 3 {
            out[1] = 3 | if same { 0 } else { 128 };
            pos += 1;
        }
        if !same {
            for &size in &lens[..count - 1] {
                if size < 252 {
                    out[pos] = size as u8;
                    pos += 1;
                } else {
                    out[pos] = 252 + (size % 4) as u8;
                    out[pos + 1] = ((size - 252) / 4) as u8;
                    pos += 2;
                }
            }
        }
        out[pos..pos + end].copy_from_slice(&frames[..end]);
        Ok((pos + end, rng))
    }
}
#[cfg(not(all(target_arch = "x86_64", not(feature = "scalar"))))]
use crate::pvq::search;
#[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
use x86::search;
