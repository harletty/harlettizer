//! `raw_ac4_frame()`, TS 103 190-1 §4.2.1, and the sync frame around it,
//! annex G of the same (TS 103 190-2 annex C refers to it).

use crate::toc::{Substream, Toc};
use crate::{Refused, SIZE_LIMIT, bytes_of};
use hz_core::bits::BitWriter;
use hz_core::crc::crc16;

/// A frame: the table of contents, the fill it announces, and the substreams,
/// in [`Substream`] order.
pub fn raw_frame(toc: &Toc, substreams: [&[u8]; Substream::COUNT]) -> Result<Vec<u8>, Refused> {
    let mut raw = Vec::new();
    raw_frame_into(toc, substreams, &mut BitWriter::new(), &mut raw)?;
    Ok(raw)
}

/// [`raw_frame`] in place of what `raw` holds, with a writer for the table of
/// contents: neither needs a new buffer once it has held a frame as large.
///
/// `raw` is as it was after an error.
pub fn raw_frame_into(
    toc: &Toc,
    substreams: [&[u8]; Substream::COUNT],
    table: &mut BitWriter,
    raw: &mut Vec<u8>,
) -> Result<(), Refused> {
    toc.check()?;
    let mut sizes = [0; Substream::COUNT];
    for (size, substream) in sizes.iter_mut().zip(substreams) {
        *size = bytes_of(substream)?;
    }
    let base = toc.payload_base as usize;
    let rest = sizes
        .iter()
        .try_fold(base, |sum, &size| sum.checked_add(size as usize));
    let whole = |table: usize| {
        rest.and_then(|rest| rest.checked_add(table))
            .filter(|&size| size < SIZE_LIMIT)
            .ok_or_else(|| Refused(format!("a frame of {base} + {sizes:?} bytes and its table")))
    };
    table.clear();
    toc.write(sizes, table);
    let size = whole(table.byte_position())?;
    raw.clear();
    raw.reserve(size);
    raw.extend_from_slice(table.bytes());
    raw.resize(raw.len() + base, 0);
    for substream in substreams {
        raw.extend_from_slice(substream);
    }
    Ok(())
}

/// Append `ac4_syncframe()`, annex G.3, with its checksum.
///
/// The checksum covers `frame_size()` and the raw frame, not the sync word
/// (G.4.2). It is the CRC-16 of A/52: same polynomial, same start.
pub fn sync_frame(raw: &[u8], out: &mut Vec<u8>) -> Result<(), Refused> {
    let size = bytes_of(raw)?;
    out.reserve(raw.len() + 9);
    out.extend([0xAC, 0x41]);
    let covered = out.len();
    if size < 0xFFFF {
        out.extend((size as u16).to_be_bytes());
    } else {
        out.extend([0xFF, 0xFF]);
        out.extend(&size.to_be_bytes()[1..]);
    }
    out.extend_from_slice(raw);
    let crc = crc16(&out[covered..]);
    out.extend(crc.to_be_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    use crate::toc::Wait;

    #[test]
    fn the_substreams_follow_the_table_and_its_fill() {
        let toc = Toc {
            shape: Shape::new(1, 1, false).unwrap(),
            sequence_counter: 0,
            wait: Some(Wait::VARIABLE_RATE),
            independent: true,
            payload_base: 3,
            presentation_id: None,
            content: None,
        };
        let raw = raw_frame(&toc, [&[1], &[2, 2], &[3, 3, 3]]).unwrap();
        let mut table = BitWriter::new();
        toc.write([1, 2, 3], &mut table);
        assert_eq!(raw, [table.bytes(), &[0, 0, 0, 1, 2, 2, 3, 3, 3]].concat());
    }

    #[test]
    fn a_sync_frame_checks_out_to_nothing() {
        for length in [0, 1, 0xFFFE, 0xFFFF, 0x1_2345] {
            let raw: Vec<u8> = (0..length).map(|i| (i * 7 + 1) as u8).collect();
            let mut out = vec![9];
            sync_frame(&raw, &mut out).unwrap();
            assert_eq!(out[1..3], [0xAC, 0x41]);
            // "Decoders should verify that the algorithm yields 0x0000", G.4.2.
            assert_eq!(crc16(&out[3..]), 0);
            let header = if length < 0xFFFF { 2 } else { 5 };
            assert_eq!(out.len(), 1 + 2 + header + length + 2);
            let size = out[3..3 + header].iter().skip(header / 5 * 2);
            assert_eq!(size.fold(0, |n, &b| n << 8 | usize::from(b)), length);
        }
    }

    #[test]
    fn a_frame_its_size_field_cannot_say_is_refused() {
        assert!(sync_frame(&vec![0; 1 << 24], &mut Vec::new()).is_err());
        let toc = Toc {
            shape: Shape::new(1, 1, false).unwrap(),
            sequence_counter: 0,
            wait: None,
            independent: true,
            payload_base: u32::MAX,
            presentation_id: None,
            content: None,
        };
        assert!(raw_frame(&toc, [&[], &[], &[]]).is_err());
    }

    /// The table and its padding count: what is written always goes into a
    /// sync frame, up to the last byte its size can say.
    #[test]
    fn the_table_counts_in_the_size_of_a_frame() {
        let substreams: [&[u8]; 3] = [&[1], &[2, 2], &[3, 3]];
        let frame = |payload_base| {
            let toc = Toc {
                shape: Shape::new(1, 1, false).unwrap(),
                sequence_counter: 0,
                wait: None,
                independent: true,
                payload_base,
                presentation_id: None,
                content: None,
            };
            raw_frame(&toc, substreams)
        };
        let whole = (1 << 24) - 1;
        // The length of the table is the same for all these fills.
        let table = frame(whole - 1000).unwrap().len() - (whole as usize - 1000) - 5;
        let largest = whole - 5 - table as u32;
        let raw = frame(largest).unwrap();
        assert_eq!(raw.len(), whole as usize);
        assert!(sync_frame(&raw, &mut Vec::new()).is_ok());
        for beyond in [largest + 1, whole - 5, whole] {
            assert!(frame(beyond).is_err(), "{beyond}");
        }
    }
}
