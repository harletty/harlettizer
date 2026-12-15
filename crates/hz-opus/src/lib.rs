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
//! Stateful 48 kHz Opus encoding for IAMF music substreams.
//! The default x86-64 arithmetic matches libopus with CPU dispatch.
//! The `scalar` feature selects the portable, non-contracted reference.

#![deny(unsafe_code)]

pub use celt::analysis::{BedAnalysis, Prepared};

pub mod bands;
mod celt;
mod cwrs;
mod fft;
pub mod input;
mod laplace;
pub mod mdct;
pub mod pvq;
pub mod range;
mod silk;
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

/// Stateful Opus encoder, one per 48 kHz IAMF substream.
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

    /// Build a fixed-duration IAMF encoder for an IAMF substream.
    /// The bitrate is for the whole substream in bits per second. Return
    /// None below the 12 kbit/s substream floor or for unsupported durations.
    pub fn for_iamf(profile: Profile, bitrate: u32, frame: usize) -> Option<Self> {
        if !matches!(frame, 480 | 960 | 1920 | 2880) {
            return None;
        }
        if bitrate < 12_000 {
            return None;
        }
        // OPUS_SET_BITRATE and the 4000-byte packet buffer both cap
        // the allocation before Opus chooses its coding parameters.
        let rate = bitrate
            .min(750_000 * profile.channels() as u32)
            .min(4000 * 8 * 48000 / frame as u32);
        Some(Self::configured(profile, rate, Some(frame)))
    }

    fn configured(profile: Profile, bitrate: u32, frame: Option<usize>) -> Self {
        Self {
            profile,
            frame,
            state: Box::new(celt::State::new(profile, bitrate as usize, frame)),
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
        self.encode_inner(pcm, None)
    }

    /// Encode a frame analysed by [BedAnalysis]. Use the same PCM and lane,
    /// in order, from the first packet through the delay flush. Switching
    /// between shared and independent analysis would lose filter history.
    pub fn encode_prepared(&mut self, pcm: &[f32], prepared: &Prepared) -> Result<&[u8], Error> {
        if self.frame != Some(prepared.frame) || self.profile.channels() != prepared.channels {
            return Err(Error::InvalidFrame);
        }
        self.encode_inner(pcm, Some(prepared))
    }

    fn encode_inner(&mut self, pcm: &[f32], prepared: Option<&Prepared>) -> Result<&[u8], Error> {
        self.check(pcm)?;
        let (size, range) = self.state.packet(pcm, prepared, &mut self.packet)?;
        self.final_range = range;
        Ok(&self.packet[..size])
    }

    /// Analyse each frame on a thread of this encoder's own while the frame
    /// before it is coded, where the stream allows it. The packets are the
    /// same. It pays when a packet's input is pushed before the packet
    /// before it is taken: see [Self::push]. Return whether the encoder
    /// has such a thread.
    pub fn with_helper(&mut self) -> bool {
        self.state.with_helper()
    }

    /// Queue a packet's input, as [Self::encode] takes it, for [Self::take]
    /// to code. Pushing the next packet's before taking this one lets a
    /// helper thread work ahead. With input waiting, [Self::encode] pushes
    /// its own and takes the oldest packet.
    pub fn push(&mut self, pcm: &[f32]) -> Result<(), Error> {
        self.check(pcm)?;
        self.state.push(pcm, None);
        Ok(())
    }

    /// [Self::push] for a frame analysed by [BedAnalysis], on the terms of
    /// [Self::encode_prepared].
    pub fn push_prepared(&mut self, pcm: &[f32], prepared: &Prepared) -> Result<(), Error> {
        if self.frame != Some(prepared.frame) || self.profile.channels() != prepared.channels {
            return Err(Error::InvalidFrame);
        }
        self.check(pcm)?;
        self.state.push(pcm, Some(prepared));
        Ok(())
    }

    /// The packet of the oldest input pushed and not yet taken. An encoder
    /// with a helper thread that fails once fails from then on.
    pub fn take(&mut self) -> Result<&[u8], Error> {
        let (size, range) = self.state.take(&mut self.packet)?;
        self.final_range = range;
        Ok(&self.packet[..size])
    }

    fn check(&self, pcm: &[f32]) -> Result<(), Error> {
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
        Ok(())
    }
}
