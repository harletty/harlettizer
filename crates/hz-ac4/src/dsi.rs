//! `ac4_dsi_v1()`, TS 103 190-2 annex E.6: what an MP4 track says of the
//! stream before its first frame, in the `dac4` box.

use crate::toc::{Toc, Wait};
use crate::{Refused, Shape};
use hz_core::bits::BitWriter;

/// The sample entry of an AC-4 track, and the box in it that [`write()`] fills
/// (annexes E.4 and E.5).
pub const SAMPLE_ENTRY: [u8; 4] = *b"ac-4";
pub const SPECIFIC_BOX: [u8; 4] = *b"dac4";

/// Describe a stream whose frames have this table of contents, apart from
/// what changes from one to the next.
///
/// The bit rate is given as unknown, which the syntax allows, and its mode
/// follows `wait_frames` (table E.7).
///
/// A table that [`Toc::check`] refuses is refused here too: its values would
/// be cut to the width of their fields, and describe another stream.
pub fn write(toc: &Toc) -> Result<Vec<u8>, Refused> {
    toc.check()?;
    let mut out = BitWriter::with_capacity(32);
    out.put(3, 1); // ac4_dsi_version
    out.put(7, 2); // bitstream_version
    out.put(1, 1); // fs_index
    out.put(4, 13); // frame_rate_index
    out.put(9, 1); // n_presentations
    out.put(1, 0); // b_program_id
    // ac4_bitrate_dsi(), E.7
    out.put(
        2,
        match toc.wait {
            Some(Wait { frames: 0, .. }) => 1,
            Some(Wait { frames: 1..=6, .. }) => 2,
            _ => 3,
        },
    );
    out.put(32, 0); // bit_rate
    out.put(32, u32::MAX); // bit_rate_precision
    out.align_to(8);
    let presentation = presentation(toc);
    out.put(8, 1); // presentation_version
    out.put(8, presentation.len() as u32); // pres_bytes
    out.put_bytes(&presentation);
    Ok(out.finish())
}

/// `ac4_presentation_v1_dsi()`, E.10.
///
/// The byte of indicators at its end is there only if `pres_bytes` leaves room
/// for it (how that is counted is a shared reading: docs/ac4-notes.md), and is
/// left out: the presentation substream has none of them, and
/// presentation identifiers above 31, which need it, are refused.
fn presentation(toc: &Toc) -> Vec<u8> {
    let mut out = BitWriter::with_capacity(16);
    out.put(5, 0x1F); // presentation_config_v1: a single substream group
    out.put(3, u32::from(toc.shape.level())); // md_compat
    out.put_bit(toc.presentation_id.is_some());
    if let Some(id) = toc.presentation_id {
        out.put(5, u32::from(id));
    }
    out.put(2, 0); // dsi_frame_rate_multiply_info
    out.put(2, 0); // dsi_frame_rate_fraction_info
    out.put(5, 0); // presentation_emdf_version
    out.put(10, 0); // presentation_key_id
    out.put(1, 0); // b_presentation_channel_coded
    out.put(1, 1); // b_presentation_core_differs
    out.put(1, 0); // b_presentation_core_channel_coded
    out.put(1, 0); // b_presentation_filter
    substream_group(toc.shape, toc.content, &mut out);
    out.put(1, 0); // b_pre_virtualized
    out.put(1, 0); // b_add_emdf_substreams
    out.put(1, 0); // b_presentation_bitrate_info
    out.put(1, 0); // b_alternative
    out.align_to(8);
    out.finish()
}

/// `ac4_substream_group_dsi()`, E.11. The counts leave the LFE out, as those
/// of the table of contents do.
fn substream_group(shape: Shape, content: Option<u8>, out: &mut BitWriter) {
    out.put(1, 1); // b_substreams_present
    out.put(1, 0); // b_hsf_ext
    out.put(1, 0); // b_channel_coded
    out.put(8, 1); // n_substreams
    out.put(2, 0); // dsi_sf_multiplier
    out.put(1, 0); // b_substream_bitrate_indicator
    out.put(1, 1); // b_ajoc
    out.put(1, 0); // b_static_dmx
    out.put(4, shape.downmix() as u32 - 1);
    out.put(6, shape.objects() as u32 - 1);
    out.put(1, 0); // b_substream_contains_bed_objects
    out.put(1, 1); // b_substream_contains_dynamic_objects
    out.put(1, 0); // b_substream_contains_ISF_objects
    out.put(1, 0); // reserved
    out.put_bit(content.is_some());
    if let Some(classifier) = content {
        out.put(3, u32::from(classifier));
        out.put(1, 0); // b_language_indicator
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fields_are_where_the_syntax_puts_them() {
        let toc = Toc {
            shape: Shape::new(7, 15, true).unwrap(),
            sequence_counter: 0,
            wait: Some(Wait::VARIABLE_RATE),
            independent: true,
            payload_base: 0,
            presentation_id: Some(3),
            content: Some(0),
        };
        let stream = format!(
            "001 0000010 1 1101 000000001 0 11 {:032b} {:032b}",
            0, !0u32
        );
        let presentation = [
            "11111 010 1 00011 00 00 00000 0000000000 0 1 0 0",
            "1 0 0 00000001 00 0 1 0 0110 001110 0 1 0 0 1 000 0",
            "0 0 0 0",
        ];
        let bits = |spaced: &str| {
            let mut bits = spaced.replace(' ', "");
            bits.extend(std::iter::repeat_n('0', bits.len().wrapping_neg() % 8));
            let byte = |i: usize| u8::from_str_radix(&bits[i..i + 8], 2).unwrap();
            (0..bits.len()).step_by(8).map(byte).collect::<Vec<_>>()
        };
        let presentation = bits(&presentation.concat());
        let expected = [bits(&stream), vec![1, 10], presentation].concat();
        assert_eq!(write(&toc), Ok(expected));
    }

    #[test]
    fn a_table_no_frame_can_have_is_not_described() {
        let good = Toc {
            shape: Shape::new(1, 1, false).unwrap(),
            sequence_counter: 0,
            wait: None,
            independent: true,
            payload_base: 0,
            presentation_id: Some(0),
            content: Some(0),
        };
        assert!(write(&good).is_ok());
        let wait = |frames, rate_code| Some(Wait { frames, rate_code });
        for wrong in [
            Toc {
                presentation_id: Some(32),
                ..good
            },
            Toc {
                content: Some(8),
                ..good
            },
            Toc {
                wait: wait(8, 0),
                ..good
            },
            Toc {
                sequence_counter: 1021,
                ..good
            },
        ] {
            assert_eq!(write(&wrong), Err(wrong.check().unwrap_err()));
        }
    }

    #[test]
    fn the_rate_mode_follows_the_frames_to_wait_for() {
        let mode = |frames: Option<u8>| {
            let toc = Toc {
                shape: Shape::new(1, 1, false).unwrap(),
                sequence_counter: 0,
                wait: frames.map(|frames| Wait {
                    frames,
                    rate_code: 0,
                }),
                independent: true,
                payload_base: 0,
                presentation_id: None,
                content: None,
            };
            // After 25 bits.
            write(&toc).unwrap()[3] >> 5 & 3
        };
        assert_eq!(
            [Some(0), Some(1), Some(6), Some(7), None].map(mode),
            [1, 2, 2, 3, 3]
        );
    }
}
