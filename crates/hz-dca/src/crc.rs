//! The CRC-16 the format protects its headers with.
//!
//! CCITT polynomial `0x1021`, initial value `0xffff`, most significant bit
//! first, no reflection and no final XOR (ETSI TS 102 114, the extension
//! substream header's `nCRC16ExtSSHeader`). Written so that the residue over a
//! protected range *including* its two checksum bytes is zero, which is how a
//! decoder checks it and how [`check`] does.

use hz_core::crc::Crc16;

/// The checksum of `bytes`, to be stored big-endian after them.
pub fn crc16(bytes: &[u8]) -> u16 {
    static TABLE: Crc16 = Crc16::new(0x1021);
    TABLE.checksum(0xffff, bytes)
}

/// Whether `protected` — data followed by its two checksum bytes — is intact.
pub fn check(protected: &[u8]) -> bool {
    protected.len() >= 2 && crc16(protected) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_standard_check_value() {
        // CRC-16/CCITT-FALSE of "123456789".
        assert_eq!(crc16(b"123456789"), 0x29b1);
    }

    #[test]
    fn the_residue_over_data_and_checksum_is_zero() {
        let data = [0x12u8, 0x34, 0x56, 0x78, 0x9a];
        let crc = crc16(&data);
        let mut protected = data.to_vec();
        protected.extend_from_slice(&crc.to_be_bytes());
        assert!(check(&protected));
        protected[2] ^= 0x10;
        assert!(!check(&protected));
    }
}
