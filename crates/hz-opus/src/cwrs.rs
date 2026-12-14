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
        let (index, count) = rank(y)?;
        self.uint(index, count)
    }
}

/// Only the prefix of each U(n, k) row for which V(n,k) = U(n,k) +
/// U(n,k+1) fits the uniform coder is needed. Pack those prefixes together.
/// With the CELT limits they occupy 2009 cells instead of 175 * 130.
struct Codebooks {
    start: [usize; MAX_N + 2],
    cells: [u32; 2048],
}

static BOOKS: Codebooks = {
    let mut books = Codebooks {
        start: [0; MAX_N + 2],
        cells: [0; 2048],
    };
    let mut row = [1u32; MAX_K + 2];
    row[0] = 0;
    let mut end = 0;
    let mut n = 2;
    while n <= MAX_N {
        books.start[n] = end;
        let mut diagonal = 0;
        let mut j = 1;
        // The valid prefix can only shrink when the dimension increases.
        // Keep the first excluded value in row as a saturated sentinel.
        while j < row.len() {
            let old = row[j];
            row[j] = old.saturating_add(row[j - 1]).saturating_add(diagonal);
            if row[j].checked_add(row[j - 1]).is_none() {
                break;
            }
            books.cells[end + j] = row[j];
            diagonal = old;
            j += 1;
        }
        end += j;
        n += 1;
    }
    books.start[n] = end;
    books
};

pub(crate) fn rank(y: &[i32]) -> Result<(u32, u32), Error> {
    let n = y.len();
    if !(2..=MAX_N).contains(&n) {
        return Err(Error::InvalidSymbol);
    }
    let total: u64 = y.iter().map(|x| u64::from(x.unsigned_abs())).sum();
    let start = BOOKS.start[n];
    if total == 0 || total + 1 >= (BOOKS.start[n + 1] - start) as u64 {
        return Err(Error::InvalidSymbol);
    }
    let (&last, rest) = y.split_last().unwrap();
    let mut rank = u32::from(last < 0);
    let mut k = last.unsigned_abs() as usize;
    // Every partial vector belongs to a smaller, representable codebook.
    for (&v, &offset) in rest.iter().rev().zip(&BOOKS.start[2..]) {
        rank += BOOKS.cells[offset + k];
        k += v.unsigned_abs() as usize;
        if v < 0 {
            rank += BOOKS.cells[offset + k + 1];
        }
    }
    Ok((rank, BOOKS.cells[start + k] + BOOKS.cells[start + k + 1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_rows_cover_exactly_the_representable_codebooks() {
        // Count signed vectors directly using V instead of summing two U
        // entries. Stop the count at 2^32, the first invalid alphabet size.
        let mut counts = [2u64; MAX_K + 1];
        counts[0] = 1;
        let mut y = [0; MAX_N];
        for n in 2..=MAX_N {
            let mut diagonal = 1;
            for k in 1..=MAX_K {
                let old = counts[k];
                counts[k] = (old + diagonal + counts[k - 1]).min(1 << 32);
                diagonal = old;
                y[0] = k as i32;
                let expected = u32::try_from(counts[k])
                    .map(|size| (0, size))
                    .map_err(|_| Error::InvalidSymbol);
                assert_eq!(rank(&y[..n]), expected, "N={n} K={k}");
            }
        }
    }
}
