/* Copyright (c) 2007-2008 CSIRO
Copyright (c) 2007-2009 Xiph.Org Foundation
Copyright (c) 2007-2009 Timothy B. Terriberry
Written by Timothy B. Terriberry and Jean-Marc Valin */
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

//! Rank a signed vector of K pulses among all vectors of the same norm.
//! The recurrence is the small-footprint variant of libopus's CWRS.
use crate::{
    Error,
    pvq::{MAX_K, MAX_N},
    range::RangeEncoder,
};

impl RangeEncoder<'_> {
    /// Write one unsplit pyramid vector. Reject a codebook that cannot
    /// be represented by the 32-bit uniform symbol coder.
    pub fn pulses(&mut self, y: &[i32]) -> Result<(), Error> {
        if !(2..=MAX_N).contains(&y.len()) {
            return Err(Error::InvalidSymbol);
        }
        let total: u64 = y.iter().map(|x| u64::from(x.unsigned_abs())).sum();
        if !(1..=MAX_K as u64).contains(&total) {
            return Err(Error::InvalidSymbol);
        }
        let mut row = [0u32; MAX_K + 2];
        let u = &mut row[..total as usize + 2];
        // U(1, k) = 1 for k > 0. Advance to the next dimension in
        // place, retaining the old diagonal for the third summand.
        u[1..].fill(1);
        let (&last, rest) = y.split_last().unwrap();
        let mut rank = u32::from(last < 0);
        let mut k = last.unsigned_abs() as usize;
        for &v in rest.iter().rev() {
            let mut diagonal = 0;
            for j in 1..u.len() {
                let old = u[j];
                u[j] = old
                    .checked_add(u[j - 1])
                    .and_then(|s| s.checked_add(diagonal))
                    .ok_or(Error::InvalidSymbol)?;
                diagonal = old;
            }
            rank = rank.checked_add(u[k]).ok_or(Error::InvalidSymbol)?;
            k += v.unsigned_abs() as usize;
            if v < 0 {
                rank = rank.checked_add(u[k + 1]).ok_or(Error::InvalidSymbol)?;
            }
        }
        self.uint(
            rank,
            u[k].checked_add(u[k + 1]).ok_or(Error::InvalidSymbol)?,
        )
    }
}
