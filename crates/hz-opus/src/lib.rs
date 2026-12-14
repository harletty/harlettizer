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
//! Stateful 48 kHz CELT encoding for IAMF music substreams.
//! The default x86-64 arithmetic matches libopus with CPU dispatch.
//! The `scalar` feature selects the portable, non-contracted reference.

#![deny(unsafe_code)]

pub mod bands;
mod celt;
mod cwrs;
mod fft;
pub mod input;
mod laplace;
pub mod mdct;
pub mod pvq;
pub mod range;
mod tables;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidFrame,
    InvalidSymbol,
    NoSpace,
    InvalidSample,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidFrame => "invalid Opus frame size or channel layout",
            Self::InvalidSymbol => "invalid Opus entropy symbol",
            Self::NoSpace => "Opus payload does not fit",
            Self::InvalidSample => "invalid PCM amplitude",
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
    /// Target bitrate in bits per second for the whole substream.
    pub fn bitrate(self) -> u32 {
        match self {
            Self::Mono => 96_000,
            Self::Stereo => 192_000,
            Self::Lfe => 24_000,
        }
    }

    pub fn channels(self) -> usize {
        if matches!(self, Self::Stereo) { 2 } else { 1 }
    }
}

/// Stateful CELT-only encoder, one per 48 kHz IAMF substream.
pub struct Encoder {
    profile: Profile,
    frame: Option<usize>,
    state: Box<celt::State>,
    packet: [u8; 4000],
    final_range: u32,
}
impl Encoder {
    pub fn new(profile: Profile) -> Self {
        Self::configured(profile, profile.bitrate(), None)
    }

    /// Build a fixed-duration IAMF encoder for a validated CELT allocation.
    /// The bitrate is for the whole substream in bits per second. Return
    /// None when the reference may need another mode or bandwidth.
    pub fn for_iamf(profile: Profile, bitrate: u32, frame: usize) -> Option<Self> {
        if !matches!(frame, 480 | 960 | 1920 | 2880) {
            return None;
        }
        // For music, libopus can reduce bandwidth through 44 kbit/s
        // per channel, and switch to SILK below 10 kbit/s. A 10 ms
        // packet costs an extra 3 kbit/s in mono or 5 in stereo.
        // Keep the upper bounds within the tested multiframe budgets.
        let (min, overhead, max) = match profile {
            Profile::Mono => (44_001, 3_000, 192_000),
            Profile::Stereo => (88_001, 5_000, 384_000),
            // IAMF allocates at least 12 kbit/s and forces narrowband.
            Profile::Lfe => (10_000, 3_000, 48_000),
        };
        let min = if frame == 480 { min + overhead } else { min };
        if !(min.max(12_000)..=max).contains(&bitrate) {
            return None;
        }
        Some(Self::configured(profile, bitrate, Some(frame)))
    }

    fn configured(profile: Profile, bitrate: u32, frame: Option<usize>) -> Self {
        Self {
            profile,
            frame,
            state: Box::new(celt::State::new(profile, bitrate as usize)),
            packet: [0; 4000],
            final_range: 0,
        }
    }
    pub fn lookahead(&self) -> usize {
        192 + 120
    }
    pub fn final_range(&self) -> u32 {
        self.final_range
    }
    /// Encode 2.5, 5, 10, 20, 40 or 60 ms of interleaved floating-point PCM.
    /// Full scale is 1.0. Reject non-finite samples and magnitudes above
    /// 2.0 before advancing either the analysis or the coding state.
    pub fn encode(&mut self, pcm: &[f32]) -> Result<&[u8], Error> {
        let channels = self.profile.channels();
        let n = pcm.len() / channels;
        if self.frame.is_some_and(|frame| frame != n)
            || pcm.len() != n * channels
            || !matches!(n, 120 | 240 | 480 | 960 | 1920 | 2880)
        {
            return Err(Error::InvalidFrame);
        }
        if pcm.iter().any(|v| !v.is_finite() || v.abs() > 2.) {
            return Err(Error::InvalidSample);
        }
        let (size, range) = self.state.packet(pcm, n, self.profile, &mut self.packet)?;
        self.final_range = range;
        Ok(&self.packet[..size])
    }
}
