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
//! Opus mode selection, framing and state for 48 kHz IAMF profiles.
pub(crate) mod analysis;
mod bands;
mod celt_lpc;
mod encoder;
mod fixedvec;
mod mathops;
mod modes;
pub(crate) mod pitch;
mod pvq;
mod quant_bands;
pub(crate) mod range_coder;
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

// OPUS_SIGNAL_MUSIC, VBR, complexity 10, fixed allocation. The channel
// and bandwidth hysteresis thresholds cannot be crossed after the first
// packet because rate and duration are constant. The detector still runs
// once per packet, including when a packet contains several CELT frames.
fn end_band(profile: Profile, rate: usize, channels: usize, info: analysis::AnalysisInfo) -> usize {
    if matches!(profile, Profile::Lfe) {
        return 13;
    }
    let automatic = match rate {
        ..=10_999 => 17,
        11_000..=11_999 => 19,
        _ => 21,
    };
    if !info.valid {
        return automatic;
    }
    // CELT uses Wideband for a Mediumband decision.
    let detected = match info.bandwidth {
        ..=12 => 13,
        13..=16 => 17,
        17..=18 => 19,
        _ => 21,
    };
    let floor = if rate <= 18_000 * channels {
        13
    } else if rate <= 30_000 * channels {
        17
    } else if rate <= 44_000 * channels {
        19
    } else {
        21
    };
    automatic.min(detected.max(floor))
}

fn reduce_width(pcm: &mut [f32], rate: usize, previous: &mut f32) {
    let reduction = match rate {
        ..=15_999 => 1.,
        16_000..=32_000 => (2048 * (32_000 - rate) / (rate - 14_000)) as f32 / 16384.,
        _ => 0.,
    };
    for (i, pair) in pcm.chunks_exact_mut(2).enumerate() {
        let gain = if i < 120 {
            let w = window::WINDOW[i] * window::WINDOW[i];
            w * reduction + (1. - w) * *previous
        } else {
            reduction
        };
        let side = gain * (0.5 * (pair[0] - pair[1]));
        pair[0] -= side;
        pair[1] += side;
    }
    *previous = reduction;
}

// At exactly 12,999 bit/s on a 10 ms stereo input, floating-point
// interpolation between two identical music thresholds can truncate
// 10,000 to 9,999. Only the very first packet can change the decision.
fn first_stereo_threshold(pcm: &[f32]) -> usize {
    let (mut xx, mut xy, mut yy) = (0f32, 0f32, 0f32);
    for block in pcm.chunks_exact(8) {
        let (mut l, mut c, mut r) = (0., 0., 0.);
        for pair in block.chunks_exact(2) {
            l += pair[0] * pair[0];
            c += pair[0] * pair[1];
            r += pair[1] * pair[1];
        }
        xx += l;
        xy += c;
        yy += r;
    }
    xx *= 0.25;
    yy *= 0.25;
    if xx.max(yy) <= 8e-4 {
        return 10_000;
    }
    let x = xx.sqrt();
    let y = yy.sqrt();
    let corr = (xy * 0.25).clamp(0., x * y) / (1e-15 + x * y);
    let loudness = (x.sqrt() - y.sqrt()).abs() / (1e-15 + x.sqrt() + y.sqrt());
    let width = 20. * (((1. - corr * corr).sqrt() * loudness) / 100.);
    ((1. - width) * 10_000. + width * 10_000.) as usize
}

enum Mode {
    Undecided,
    Celt(Box<CeltEncoder>),
    Silk(Box<crate::silk::State>),
}
impl Mode {
    fn celt(profile: Profile, rate: usize) -> Self {
        let mut encoder = CeltEncoder::new(modes::default_mode(), profile.channels());
        encoder.set_complexity(10);
        encoder.set_bitrate(rate as i32).unwrap();
        encoder.set_vbr(true);
        encoder.set_constrained_vbr(true);
        Self::Celt(Box::new(encoder))
    }
}

pub(super) struct State {
    mode: Mode,
    analysis: TonalityAnalysisState,
    dc: [f32; 2],
    history: [f32; 384],
    rate: usize,
    previous_reduction: f32,
}
impl State {
    pub(super) fn new(profile: Profile, rate: usize, frame: Option<usize>) -> Self {
        let mode = if frame == Some(480) && rate == 12_999 && profile.channels() == 2 {
            Mode::Undecided
        } else if frame == Some(480) && rate < 13_000 {
            Mode::Silk(Box::new(crate::silk::State::new(matches!(
                profile,
                Profile::Lfe
            ))))
        } else {
            Mode::celt(profile, rate)
        };
        Self {
            mode,
            analysis: TonalityAnalysisState::new(48000),
            dc: [0.; 2],
            history: [0.; 384],
            rate,
            previous_reduction: 0.,
        }
    }
    pub(super) fn packet(
        &mut self,
        pcm: &[f32],
        n: usize,
        profile: Profile,
        prepared: Option<&crate::Prepared>,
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
            prepared,
        );
        if matches!(self.mode, Mode::Undecided) {
            self.mode = if first_stereo_threshold(pcm) == 10_000 {
                Mode::Silk(Box::new(crate::silk::State::new(false)))
            } else {
                Mode::celt(profile, self.rate)
            };
        }
        let encoder = match &mut self.mode {
            Mode::Undecided => unreachable!(),
            Mode::Celt(celt) => celt,
            Mode::Silk(silk) => {
                let mut filtered = [0.; 960];
                let dst = &mut filtered[..pcm.len()];
                if ch == 1 {
                    reject_dc::<1>(pcm, dst, &mut self.dc);
                } else {
                    reject_dc::<2>(pcm, dst, &mut self.dc);
                }
                return silk.packet(
                    pcm,
                    dst,
                    self.rate,
                    info.valid.then_some(info.activity_probability),
                    out,
                );
            }
        };
        let overhead = (48000 / n).saturating_sub(50);
        let coded = if ch == 2 && self.rate <= 16_000 + 100 * overhead {
            1
        } else {
            ch
        };
        let equivalent = self.rate - (40 * coded + 20) * overhead;
        let band = end_band(profile, equivalent, coded, info);
        if count > 1 {
            self.analysis.set_read_cursor(cursor);
        }
        let mut end = 0;
        let mut rng = 0;
        for (i, input) in pcm.chunks_exact(frame * ch).enumerate() {
            if count > 1 {
                info = self.analysis.get_info(frame);
            }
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
            if ch == 2 && equivalent < 32_000 {
                reduce_width(
                    &mut filtered[..input.len()],
                    equivalent,
                    &mut self.previous_reduction,
                );
            }
            // For long packets libopus limits each 20 ms payload to its
            // nominal byte budget less the TOC byte.
            let max = if count == 1 {
                1275
            } else {
                (self.rate / 400 - 1).min(1275)
            };
            let asked = encoder::Asked {
                end_band: band,
                stream_channels: coded,
                analysis: info,
            };
            let rc = RangeCoder::new_encoder(max as u32);
            let rc = encoder.encode(&filtered[..input.len()], frame, asked, rc);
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
        let base = match band {
            13 => 0x80,
            17 => 0xa0,
            19 => 0xc0,
            _ => 0xe0,
        };
        out[0] = base | (((frame / 120).ilog2() as u8) << 3) | ((coded as u8 - 1) << 2) | code;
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
