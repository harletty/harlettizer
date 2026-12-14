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

/* CELT silence flag: Copyright (c) 2007-2008 CSIRO, 2007-2010 Xiph.Org Foundation,
2008 Gregory Maxwell. Frame packing: Copyright (c) 2011 Xiph.Org Foundation.
Both under the BSD terms above. */
//! Work in progress: native 48 kHz Opus encoding for IAMF.
//! The complete packet path covers streams of digital zero only. The
//! non-silent transform and range coder can be tested independently.

#![forbid(unsafe_code)]

pub mod bands;
mod cwrs;
mod fft;
pub mod input;
mod laplace;
pub mod mdct;
pub mod pvq;
pub mod range;
mod tables;

use range::RangeEncoder;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidFrame,
    InvalidSymbol,
    NoSpace,
    AudioNotImplemented,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidFrame => "invalid Opus frame size or channel layout",
            Self::InvalidSymbol => "invalid Opus entropy symbol",
            Self::NoSpace => "Opus payload does not fit",
            Self::AudioNotImplemented => "nonzero PCM is not supported by the native encoder yet",
        })
    }
}
impl std::error::Error for Error {}

/// IAMF defaults: music at 96 kbit/s per channel, 24 kbit/s for mono LFE.
#[derive(Clone, Copy, Debug)]
pub enum Profile {
    Mono,
    Stereo,
    Lfe,
}

impl Profile {
    pub fn channels(self) -> usize {
        if matches!(self, Self::Stereo) { 2 } else { 1 }
    }
}

/// One independent substream. No native library or fallback.
pub struct Encoder {
    profile: Profile,
    packet: [u8; 8],
    final_range: u32,
}

impl Encoder {
    pub fn new(profile: Profile) -> Self {
        Self {
            profile,
            packet: [0; 8],
            final_range: 0,
        }
    }

    /// 4 ms of delay compensation plus the 2.5 ms CELT overlap at 48 kHz.
    pub fn lookahead(&self) -> usize {
        192 + 120
    }

    pub fn final_range(&self) -> u32 {
        self.final_range
    }

    /// One packet from interleaved PCM. An unsupported input is rejected
    /// before touching encoder state. Never substitute silence for audio.
    pub fn encode(&mut self, pcm: &[f32]) -> Result<&[u8], Error> {
        let channels = self.profile.channels();
        let samples = pcm.len() / channels;
        let (period, frames) = match samples {
            120 => (0, 1),
            240 => (1, 1),
            480 => (2, 1),
            960 => (3, 1),
            1920 => (3, 2),
            2880 => (3, 3),
            _ => return Err(Error::InvalidFrame),
        };
        if samples * channels != pcm.len() {
            return Err(Error::InvalidFrame);
        }
        if pcm.iter().any(|&v| v != 0.0) {
            return Err(Error::AudioNotImplemented);
        }

        // CELT-only TOC and equal-size frame packing (codes 0, 1, 3).
        let band = if matches!(self.profile, Profile::Lfe) {
            0
        } else {
            3
        };
        let code = match frames {
            1 => 0,
            2 => 1,
            _ => 3,
        };
        self.packet[0] = 0x80 | (band << 5) | (period << 3) | ((channels as u8 - 1) << 2) | code;
        let header = if frames == 3 {
            self.packet[1] = 3;
            2
        } else {
            1
        };
        let len = header + 2 * frames;
        for payload in self.packet[header..len].chunks_exact_mut(2) {
            let mut enc = RangeEncoder::new(payload);
            enc.bit(true, 15)?;
            self.final_range = enc.final_range();
            enc.finish()?;
        }
        Ok(&self.packet[..len])
    }
}
