//! Codewords of the codebooks in [`crate::tables`] and [`crate::asf_tables`].

use hz_core::bits::BitWriter;

/// Length in bits, and the bits.
pub(crate) type Codeword = (u8, u32);

pub(crate) fn put(book: &[Codeword], index: usize, out: &mut BitWriter) {
    let (length, word) = book[index];
    out.put(u32::from(length), word);
}

#[cfg(test)]
mod tests {
    use crate::{asf_tables, aspx_tables, tables};

    /// No codeword starts another, and together they leave no sequence of bits
    /// without a meaning: what a mistyped length or word would break.
    #[test]
    fn every_codebook_is_a_complete_prefix_code() {
        let all = [tables::BOOKS, asf_tables::BOOKS, aspx_tables::BOOKS];
        assert_eq!(all.map(<[_]>::len), [12, 12, 6]);
        for (name, book) in all.into_iter().flatten() {
            // Each word is an interval of the 32-bit fractions it starts;
            // sorted, they have to touch from 0 to 1.
            let mut intervals: Vec<(u64, u64)> = book
                .iter()
                .map(|&(length, word)| {
                    assert!((1..=32).contains(&length), "{name}");
                    let width = 1 << (32 - length);
                    assert!(u64::from(word) < 1 << length, "{name}");
                    (u64::from(word) * width, width)
                })
                .collect();
            intervals.sort_unstable();
            let mut end = 0;
            for (start, width) in intervals {
                assert_eq!(start, end, "{name}");
                end = start + width;
            }
            assert_eq!(end, 1 << 32, "{name}");
        }
    }
}
