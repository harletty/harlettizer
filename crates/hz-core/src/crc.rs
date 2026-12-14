//! Most-significant-bit first CRC-16, with no reflection or final XOR.

/// A table per byte position in a group of eight. Each table includes
/// the effect of shifting its byte through the following zero bytes.
pub struct Crc16 {
    table: [[u16; 256]; 8],
    #[cfg(target_arch = "x86_64")]
    powers: [u16; 2],
}

impl Crc16 {
    /// Build once at compile time, omitting the implicit x^16 term.
    pub const fn new(polynomial: u16) -> Self {
        let mut table = [[0; 256]; 8];
        let mut byte = 0;
        while byte < 256 {
            let mut crc = (byte as u16) << 8;
            let mut pos = 8;
            while pos > 0 {
                pos -= 1;
                let mut bit = 0;
                while bit < 8 {
                    crc = if crc & 0x8000 != 0 {
                        (crc << 1) ^ polynomial
                    } else {
                        crc << 1
                    };
                    bit += 1;
                }
                table[pos][byte] = crc;
            }
            byte += 1;
        }
        Self {
            table,
            #[cfg(target_arch = "x86_64")]
            powers: [power(polynomial, 512), power(polynomial, 576)],
        }
    }

    /// The incoming remainder affects the first two bytes. Linearity
    /// lets us XOR the eight contributions in any order.
    pub fn checksum(&self, crc: u16, bytes: &[u8]) -> u16 {
        #[cfg(target_arch = "x86_64")]
        if bytes.len() >= 512
            && std::is_x86_feature_detected!("pclmulqdq")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: both instructions are available on this CPU.
            return unsafe { self.fold(crc, bytes) };
        }
        self.portable(crc, bytes)
    }

    fn portable(&self, mut crc: u16, bytes: &[u8]) -> u16 {
        let mut groups = bytes.chunks_exact(8);
        let t = &self.table;
        for g in &mut groups {
            let [hi, lo] = crc.to_be_bytes();
            crc = t[0][usize::from(hi ^ g[0])]
                ^ t[1][usize::from(lo ^ g[1])]
                ^ t[2][usize::from(g[2])]
                ^ t[3][usize::from(g[3])]
                ^ t[4][usize::from(g[4])]
                ^ t[5][usize::from(g[5])]
                ^ t[6][usize::from(g[6])]
                ^ t[7][usize::from(g[7])];
        }
        for &byte in groups.remainder() {
            crc = (crc << 8) ^ t[7][usize::from((crc >> 8) as u8 ^ byte)];
        }
        crc
    }

    /// Treat 64 bytes as a polynomial, highest degree first. Appending
    /// another block multiplies it by x^512 and XORs the next bytes.
    /// Apply this to four independent 128-bit pieces in place. The
    /// low and high halves of each piece need x^512 and x^576 modulo
    /// the generator. Each 64 by 16 bit product fits in its piece.
    /// The table finishes the last 64 bytes and any partial block.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    fn fold(&self, crc: u16, bytes: &[u8]) -> u16 {
        use std::arch::x86_64::*;
        let reverse = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        let powers = _mm_set_epi64x(i64::from(self.powers[1]), i64::from(self.powers[0]));
        let mut acc = [_mm_setzero_si128(); 4];
        let mut blocks = bytes.chunks_exact(64);
        let first = blocks.next().expect("at least one complete block");
        let read = |chunk: &[u8]| {
            // SAFETY: every caller supplies a full 16-byte chunk.
            let data = unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) };
            _mm_shuffle_epi8(data, reverse)
        };
        for (lane, chunk) in acc.iter_mut().zip(first.chunks_exact(16)) {
            *lane = read(chunk);
        }
        acc[0] = _mm_xor_si128(acc[0], _mm_set_epi64x(i64::from(crc) << 48, 0));
        for block in &mut blocks {
            for (lane, chunk) in acc.iter_mut().zip(block.chunks_exact(16)) {
                let lo = _mm_clmulepi64_si128::<0x00>(*lane, powers);
                let hi = _mm_clmulepi64_si128::<0x11>(*lane, powers);
                *lane = _mm_xor_si128(_mm_xor_si128(lo, hi), read(chunk));
            }
        }
        let mut last = [0u8; 64];
        for (chunk, lane) in last.chunks_exact_mut(16).zip(acc) {
            // SAFETY: each output chunk has space for the whole store.
            unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast(), _mm_shuffle_epi8(lane, reverse)) };
        }
        self.portable(self.portable(0, &last), blocks.remainder())
    }
}

/// x^n reduced by the same recurrence used for the byte tables.
#[cfg(target_arch = "x86_64")]
const fn power(poly: u16, n: usize) -> u16 {
    let mut value = 1u16;
    let mut i = 0;
    while i < n {
        value = (value << 1) ^ if value & 0x8000 != 0 { poly } else { 0 };
        i += 1;
    }
    value
}

/// x¹⁶ + x¹⁵ + x² + 1, starting at zero, shared by A/52 and FLAC.
pub fn crc16(bytes: &[u8]) -> u16 {
    static TABLE: Crc16 = Crc16::new(0x8005);
    TABLE.checksum(0, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_unaligned_inputs_match_the_tables() {
        let data: Vec<_> = (0..16448u32)
            .map(|x| (x.wrapping_mul(2654435761) >> 19) as u8)
            .collect();
        for poly in [0x8005, 0x1021, 0x0000, 0x1d0f] {
            let table = Crc16::new(poly);
            for len in (500..640).chain(16320..16384) {
                let start = len % 17;
                let bytes = &data[start..start + len];
                let crc = (len as u16).wrapping_mul(113);
                assert_eq!(table.checksum(crc, bytes), table.portable(crc, bytes));
            }
        }
    }

    #[test]
    fn every_tail_matches_the_bit_recurrence() {
        let input: Vec<_> = (0..4096u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        for (poly, init) in [(0x8005, 0), (0x1021, 0xffff)] {
            let table = Crc16::new(poly);
            let mut crc = init;
            for len in 0..=input.len() {
                if len < 256 || len >= input.len() - 8 {
                    assert_eq!(table.checksum(init, &input[..len]), crc);
                }
                if let Some(&byte) = input.get(len) {
                    crc ^= u16::from(byte) << 8;
                    for _ in 0..8 {
                        crc = (crc << 1) ^ if crc & 0x8000 != 0 { poly } else { 0 };
                    }
                }
            }
        }
    }
}
