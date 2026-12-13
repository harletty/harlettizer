//! Most-significant-bit first CRC-16, with no reflection or final XOR.

/// A table per byte position in a group of eight. Each table includes
/// the effect of shifting its byte through the following zero bytes.
pub struct Crc16([[u16; 256]; 8]);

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
        Self(table)
    }

    /// The incoming remainder affects the first two bytes. Linearity
    /// lets us XOR the eight contributions in any order.
    pub fn checksum(&self, mut crc: u16, bytes: &[u8]) -> u16 {
        let mut groups = bytes.chunks_exact(8);
        let t = &self.0;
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
