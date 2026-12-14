/* Copyright (c) 2001-2011 Timothy B. Terriberry
Copyright (c) 2008-2009 Xiph.Org Foundation */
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

//! Opus entropy encoder. Range-coded symbols grow from the front of the
//! payload, raw bits from the back. Both may end in the same byte.
//! Discard the encoder and its output on any error.

use crate::Error;
const TOP: u32 = 1 << 31;
const SHIFT: u32 = 23;

pub struct RangeEncoder<'a> {
    buf: &'a mut [u8],
    front: usize,
    back: usize,
    low: u32,
    width: u32,
    pending: Option<u8>,
    run: usize,
    tail: u32,
    tail_bits: u32,
    total: u32,
}

impl<'a> RangeEncoder<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            front: 0,
            back: 0,
            low: 0,
            width: TOP,
            pending: None,
            run: 0,
            tail: 0,
            tail_bits: 0,
            total: 33,
        }
    }

    pub fn final_range(&self) -> u32 {
        self.width
    }

    /// Whole bits charged to this frame, including the initial reserve.
    pub fn tell(&self) -> u32 {
        self.total - (32 - self.width.leading_zeros())
    }

    /// Same budget in eighths of a bit, with the exact ec_tell_frac thresholds.
    pub fn tell_frac(&self) -> u32 {
        const LIMIT: [u32; 8] = [35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535];
        let r = self.width >> (16 - self.width.leading_zeros());
        let index = (r >> 12) - 8;
        self.tell() * 8 - index - u32::from(r > LIMIT[index as usize])
    }

    fn emit(&mut self, byte: u8) -> Result<(), Error> {
        if self.front + self.back >= self.buf.len() {
            return Err(Error::NoSpace);
        }
        self.buf[self.front] = byte;
        self.front += 1;
        Ok(())
    }

    fn carry(&mut self, symbol: u32) -> Result<(), Error> {
        // A run of FF bytes may still turn into zero bytes on carry.
        if symbol == 255 {
            self.run += 1;
            return Ok(());
        }
        let carry = (symbol >> 8) as u8;
        if let Some(byte) = self.pending {
            self.emit(byte.wrapping_add(carry))?;
        }
        while self.run > 0 {
            self.emit(255u8.wrapping_add(carry))?;
            self.run -= 1;
        }
        self.pending = Some(symbol as u8);
        Ok(())
    }

    /// Encode the cumulative probability interval [low, high) / total.
    pub fn interval(&mut self, low: u32, high: u32, total: u32) -> Result<(), Error> {
        if !(low < high && high <= total && total <= self.width) {
            return Err(Error::InvalidSymbol);
        }
        let unit = self.width / total;
        let (mut base, mut width) = if low == 0 {
            (self.low, self.width - unit * (total - high))
        } else {
            (
                self.low + (self.width - unit * (total - low)),
                unit * (high - low),
            )
        };
        while width <= 1 << SHIFT {
            self.carry(base >> SHIFT)?;
            base = (base << 8) & (TOP - 1);
            width <<= 8;
            self.total += 8;
        }
        self.low = base;
        self.width = width;
        Ok(())
    }

    /// True has probability 2^(-logp).
    pub fn bit(&mut self, value: bool, logp: u32) -> Result<(), Error> {
        if !(1..=23).contains(&logp) {
            return Err(Error::InvalidSymbol);
        }
        let total = 1 << logp;
        if value {
            self.interval(total - 1, total, total)
        } else {
            self.interval(0, total - 1, total)
        }
    }

    pub fn icdf<T: Copy + Into<u32>>(
        &mut self,
        symbol: usize,
        table: &[T],
        bits: u32,
    ) -> Result<(), Error> {
        if bits > 16 || symbol >= table.len() {
            return Err(Error::InvalidSymbol);
        }
        let total = 1 << bits;
        let prev = if symbol == 0 {
            total
        } else {
            table[symbol - 1].into()
        };
        let next = table[symbol].into();
        if prev > total || next >= prev {
            return Err(Error::InvalidSymbol);
        }
        self.interval(total - prev, total - next, total)
    }

    /// Uniform symbol in 0..count. Large alphabets split off raw low bits.
    pub fn uint(&mut self, value: u32, count: u32) -> Result<(), Error> {
        if count < 2 || value >= count {
            return Err(Error::InvalidSymbol);
        }
        let shift = (32 - (count - 1).leading_zeros()).saturating_sub(8);
        let top = value >> shift;
        self.interval(top, top + 1, ((count - 1) >> shift) + 1)?;
        if shift > 0 {
            self.bits(value & ((1 << shift) - 1), shift)?;
        }
        Ok(())
    }

    /// Append 1..=25 raw bits, least significant first.
    pub fn bits(&mut self, value: u32, n: u32) -> Result<(), Error> {
        if !(1..=25).contains(&n) || value >= 1 << n {
            return Err(Error::InvalidSymbol);
        }
        let bytes = ((self.tail_bits + n) / 8) as usize;
        if bytes > self.buf.len() - self.front - self.back {
            return Err(Error::NoSpace);
        }
        self.tail |= value << self.tail_bits;
        self.tail_bits += n;
        self.total += n;
        while self.tail_bits >= 8 {
            self.back += 1;
            self.buf[self.buf.len() - self.back] = self.tail as u8;
            self.tail >>= 8;
            self.tail_bits -= 8;
        }
        Ok(())
    }

    /// Replace the first n equiprobable flags after their values are known.
    pub fn patch(&mut self, value: u8, n: u32) -> Result<(), Error> {
        if !(1..=8).contains(&n) || u32::from(value) >= 1 << n {
            return Err(Error::InvalidSymbol);
        }
        let mask = u8::MAX << (8 - n);
        let flags = value << (8 - n);
        if self.front > 0 {
            self.buf[0] = (self.buf[0] & !mask) | flags;
        } else if let Some(byte) = &mut self.pending {
            *byte = (*byte & !mask) | flags;
        } else if self.run > 0 {
            // A leading 0xff is already encoded but still awaits a carry.
            // Separate it from the run without flushing the remaining bytes.
            self.pending = Some(!mask | flags);
            self.run -= 1;
        } else if self.width <= TOP >> n {
            self.low = (self.low & !(u32::from(mask) << SHIFT)) | (u32::from(flags) << SHIFT);
        } else {
            return Err(Error::InvalidSymbol);
        }
        Ok(())
    }

    /// Move the raw bytes to the new end when VBR fixes the payload size.
    pub fn shrink(&mut self, len: usize) -> Result<(), Error> {
        if len > self.buf.len() || len < self.front + self.back {
            return Err(Error::NoSpace);
        }
        let start = self.buf.len() - self.back;
        self.buf.copy_within(start.., len - self.back);
        self.buf = &mut std::mem::take(&mut self.buf)[..len];
        Ok(())
    }

    pub fn finish(mut self) -> Result<&'a [u8], Error> {
        // Smallest prefix whose every possible suffix stays in this interval.
        let mut n = self.width.leading_zeros();
        let mut mask = (TOP - 1) >> n;
        let mut end = (self.low + mask) & !mask;
        if (end | mask) >= self.low + self.width {
            n += 1;
            mask >>= 1;
            end = (self.low + mask) & !mask;
        }
        for _ in 0..n.div_ceil(8) {
            self.carry(end >> SHIFT)?;
            end = (end << 8) & (TOP - 1);
        }
        if self.pending.is_some() || self.run > 0 {
            self.carry(0)?;
        }
        let limit = self.buf.len() - self.back;
        self.buf[self.front..limit].fill(0);
        if self.tail_bits > 0 {
            let spare = (8 - n % 8) % 8;
            if limit == 0 || (self.front == limit && spare < self.tail_bits) {
                return Err(Error::NoSpace);
            }
            self.buf[limit - 1] |= self.tail as u8;
        }
        Ok(self.buf)
    }
}
