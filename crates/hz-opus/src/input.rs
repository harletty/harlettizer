/* Copyright (c) 2007-2008 CSIRO
Copyright (c) 2007-2010 Xiph.Org Foundation
Copyright (c) 2008 Gregory Maxwell
Written by Jean-Marc Valin and Gregory Maxwell */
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

//! CELT pre-emphasis for the 48 kHz floating-point path.

use crate::Error;

/// One filter memory per channel. Takes interleaved samples after delay
/// compensation and writes a single channel at CELT's internal scale.
#[derive(Default)]
pub struct Preemphasis {
    memory: f32,
}

impl Preemphasis {
    pub fn process(
        &mut self,
        pcm: &[f32],
        channels: usize,
        channel: usize,
        out: &mut [f32],
    ) -> Result<(), Error> {
        if !(1..=2).contains(&channels) || channel >= channels || pcm.len() != out.len() * channels
        {
            return Err(Error::InvalidFrame);
        }
        for (frame, x) in pcm.chunks_exact(channels).zip(out) {
            let sample = 32768.0 * frame[channel];
            *x = sample - self.memory;
            self.memory = 0.8500061 * sample;
        }
        Ok(())
    }
}
