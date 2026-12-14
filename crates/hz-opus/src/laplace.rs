/* Copyright (c) 2007 CSIRO
Copyright (c) 2007-2009 Xiph.Org Foundation
Written by Jean-Marc Valin */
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

//! Signed CELT energy residuals, including the finite tail of the model.

use crate::{Error, range::RangeEncoder};

impl RangeEncoder<'_> {
    /// Returns the residual actually sent. Prediction must use this value
    /// when the requested magnitude exceeds the model's representable tail.
    pub fn laplace(&mut self, value: i32, zero: u32, decay: u32) -> Result<i32, Error> {
        if !(1..=32736).contains(&zero) || !(1..=11456).contains(&decay) {
            return Err(Error::InvalidSymbol);
        }
        if value == 0 {
            self.interval(0, zero, 32768)?;
            return Ok(0);
        }
        let mut low = zero;
        let mut width = ((32768 - 32 - zero) * (16384 - decay)) >> 15;
        let mut mag = 1;
        while width > 0 && mag < value.unsigned_abs() {
            low += 2 * (width + 1);
            width = (2 * width * decay) >> 15;
            mag += 1;
        }
        if width == 0 {
            let pairs = (32768 - low + u32::from(value < 0)) / 2;
            let more = (value.unsigned_abs() - mag).min(pairs - 1);
            mag += more;
            low += 2 * more;
        }
        width += 1;
        if value > 0 {
            low += width;
        }
        self.interval(low, low + width, 32768)?;
        Ok(if value < 0 { -(mag as i32) } else { mag as i32 })
    }
}
