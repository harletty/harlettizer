//! `ac4_toc()`, TS 103 190-2 §6.2.1, for the one shape this crate writes:
//! bitstream version 2, one version-1 presentation, one substream group, one
//! A-JOC substream with a dynamic downmix.

use crate::{Refused, Shape};
use hz_core::bits::BitWriter;

/// The substreams of a frame, in the order they are written and indexed.
///
/// Any order is valid: the info elements name them by index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Substream {
    Presentation,
    ObjectMetadata,
    Audio,
}

impl Substream {
    pub const COUNT: usize = 3;

    fn index(self) -> u32 {
        self as u32
    }
}

/// `wait_frames` and the `br_code` that follows it unless it is 0: how the bit
/// rate is held, TS 103 190-1 §4.3.3.2.4 and TS 103 190-2 §6.3.2.1.2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wait {
    pub frames: u8,
    pub rate_code: u8,
}

impl Wait {
    /// "Stream is CBR", table 81.
    pub const CONSTANT_RATE: Self = Self {
        frames: 0,
        rate_code: 0,
    };

    /// "Stream is VBR; no statement on wait frames can be made", table 81.
    pub const VARIABLE_RATE: Self = Self {
        frames: 7,
        rate_code: 0,
    };

    /// Whether the fields hold it: the code is not there after a wait of 0.
    fn can_be_written(&self) -> bool {
        self.frames <= 7 && self.rate_code <= 3 && (self.frames > 0 || self.rate_code == 0)
    }
}

/// The largest `sequence_counter` an encoder writes; 1 follows it, 0 being the
/// mark of a splice (TS 103 190-1 §4.3.3.2.2).
pub const MAX_SEQUENCE: u16 = 1020;

/// What of a table of contents is not fixed by the shape of stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Toc {
    pub shape: Shape,
    pub sequence_counter: u16,
    pub wait: Option<Wait>,
    /// Whether nothing in the frame depends on an earlier one:
    /// `b_iframe_global` and the `ndot` flag of each substream.
    pub independent: bool,
    /// Bytes between the table of contents and the first substream.
    pub payload_base: u32,
    /// Below 32, which is what `ac4_presentation_v1_dsi()` holds without its
    /// extension.
    pub presentation_id: Option<u8>,
    /// `content_classifier`, without a language: 0 is a complete main
    /// (TS 103 190-2 table 54).
    pub content: Option<u8>,
}

impl Toc {
    pub fn check(&self) -> Result<(), Refused> {
        let refuse = |what: String| Err(Refused(what));
        if self.sequence_counter > MAX_SEQUENCE {
            return refuse(format!("sequence counter {}", self.sequence_counter));
        }
        if let Some(wait) = self.wait.filter(|wait| !wait.can_be_written()) {
            return refuse(format!("no such rate signalling: {wait:?}"));
        }
        if self.presentation_id.is_some_and(|id| id > 31) {
            return refuse("a presentation identifier above 31".into());
        }
        if self.content.is_some_and(|c| c > 7) {
            return refuse("a content classifier above 7".into());
        }
        Ok(())
    }

    /// Write the table of contents of a frame whose substreams have these
    /// sizes in bytes, and its padding.
    ///
    /// # Panics
    /// If `out` is not at a byte boundary, or [`Self::check`] would refuse
    /// this table.
    pub fn write(&self, sizes: [u32; Substream::COUNT], out: &mut BitWriter) {
        assert!(out.is_aligned());
        self.check().expect("a table that was checked");
        out.put(2, 2); // bitstream_version
        out.put(10, u32::from(self.sequence_counter));
        out.put_bit(self.wait.is_some());
        if let Some(wait) = self.wait {
            out.put(3, u32::from(wait.frames));
            if wait.frames > 0 {
                out.put(2, u32::from(wait.rate_code));
            }
        }
        out.put(1, 1); // fs_index: 48 kHz
        out.put(4, 13); // frame_rate_index
        out.put_bit(self.independent); // b_iframe_global
        out.put(1, 1); // b_single_presentation
        out.put_bit(self.payload_base > 0);
        if self.payload_base > 0 {
            let minus1 = (self.payload_base - 1).min(31);
            out.put(5, minus1);
            if minus1 == 31 {
                out.put_variable(3, 11, self.payload_base - 32);
            }
        }
        out.put(1, 0); // b_program_id
        self.presentation_info(out);
        self.substream_group_info(out);
        index_table(sizes, out);
        out.align_to(8);
    }

    /// `ac4_presentation_v1_info()`, §6.2.1.3. `frame_rate_multiply_info()`
    /// and `frame_rate_fractions_info()` are empty at this frame rate.
    fn presentation_info(&self, out: &mut BitWriter) {
        out.put(1, 1); // b_single_substream_group
        out.put(2, 0b10); // presentation_version: 1, in unary
        out.put(3, u32::from(self.shape.level()));
        out.put_bit(self.presentation_id.is_some());
        if let Some(id) = self.presentation_id {
            out.put_variable(2, 3, u32::from(id));
        }
        // emdf_info(), TS 103 190-1 §4.2.3.5: version 0, no authentication
        // identifier, no payload substream, no reserved bytes.
        out.put(2, 0);
        out.put(3, 0);
        out.put(1, 0);
        out.put(2, 0);
        out.put(2, 0);
        out.put(1, 0); // b_presentation_filter
        out.put(3, 0); // group_index
        out.put(1, 0); // b_pre_virtualized
        out.put(1, 0); // b_add_emdf_substreams
        // ac4_presentation_substream_info(), §6.2.1.12.
        out.put(1, 0); // b_alternative
        out.put_bit(self.independent); // b_pres_ndot
        out.put(2, Substream::Presentation.index());
    }

    /// `ac4_substream_group_info()`, §6.2.1.6.
    fn substream_group_info(&self, out: &mut BitWriter) {
        out.put(1, 1); // b_substreams_present
        out.put(1, 0); // b_hsf_ext
        out.put(1, 1); // b_single_substream
        out.put(1, 0); // b_channel_coded
        out.put(1, 1); // b_oamd_substream
        out.put_bit(self.independent); // b_oamd_ndot
        out.put(2, Substream::ObjectMetadata.index());
        out.put(1, 1); // b_ajoc
        self.ajoc_info(out);
        out.put_bit(self.content.is_some());
        if let Some(classifier) = self.content {
            out.put(3, u32::from(classifier));
            out.put(1, 0); // b_language_indicator
        }
    }

    /// `ac4_substream_info_ajoc()`, §6.2.1.9.
    fn ajoc_info(&self, out: &mut BitWriter) {
        out.put_bit(self.shape.lfe());
        out.put(1, 0); // b_static_dmx
        out.put(4, self.shape.downmix() as u32 - 1);
        out.put(1, 1); // b_dyn_objects_only
        out.put(1, 0); // b_oamd_common_data_present: it is in oamd_substream()
        out.put(4, self.shape.objects() as u32 - 1);
        out.put(1, 1); // b_dyn_objects_only
        out.put(1, 0); // b_sf_multiplier
        out.put(1, 0); // b_bitrate_info
        out.put_bit(self.independent); // b_audio_ndot
        out.put(2, Substream::Audio.index());
    }
}

/// `substream_index_table()`, TS 103 190-1 §4.2.3.11. The sizes are always
/// there when there is more than one substream.
fn index_table(sizes: [u32; Substream::COUNT], out: &mut BitWriter) {
    out.put(2, Substream::COUNT as u32);
    for size in sizes {
        let more = size >> 10;
        out.put_bit(more > 0);
        out.put(10, size & 0x3FF);
        if more > 0 {
            out.put_variable(2, 11, more);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hz_core::bits_read::BitReader;

    fn toc() -> Toc {
        Toc {
            shape: Shape::new(7, 15, true).unwrap(),
            sequence_counter: 1020,
            wait: Some(Wait {
                frames: 6,
                rate_code: 3,
            }),
            independent: true,
            payload_base: 1,
            presentation_id: Some(0),
            content: Some(0),
        }
    }

    /// Every field, by hand from the syntax tables of §6.2.1.
    #[test]
    fn the_fields_are_where_the_syntax_puts_them() {
        let mut out = BitWriter::new();
        toc().write([8, 5, 0x1C05], &mut out);
        let bits: String = [
            "10 1111111100 1 110 11 1 1101 1 1 1 00000 0", // ac4_toc
            "1 10 010 1 00 0",                             // presentation, id 0
            "00 000 0 00 00 0 000 0 0 0 1 00",             // emdf_info … substream info
            "1 0 1 0 1 1 01 1",                            // group, oamd info, b_ajoc
            "1 0 0110 1 0 1110 1 0 0 1 10",                // ac4_substream_info_ajoc
            "1 000 0",                                     // content_type
            "11 0 0000001000 0 0000000101",                // index table
            "1 0000000101 00 1 11 0",                      // 0x1C05 = 5 + (7 << 10)
        ]
        .concat()
        .replace(' ', "");
        assert_eq!(out.byte_position(), bits.len().div_ceil(8));
        let mut read = BitReader::new(out.bytes());
        let written: String = (0..bits.len())
            .map(|_| if read.get_bit().unwrap() { '1' } else { '0' })
            .collect();
        assert_eq!(written, bits);
        while read.bits_left() > 0 {
            assert!(!read.get_bit().unwrap(), "padding");
        }
    }

    #[test]
    fn a_payload_base_past_its_field_goes_on() {
        let bits = |payload_base| {
            let mut out = BitWriter::new();
            Toc {
                payload_base,
                ..toc()
            }
            .write([1, 1, 1], &mut out);
            let mut read = BitReader::at_bit(out.bytes(), 25);
            assert!(read.get_bit().unwrap(), "b_payload_base");
            match read.get(5).unwrap() + 1 {
                32 => 32 + read.get_variable(3, 11).unwrap(),
                base => base,
            }
        };
        for base in [1, 31, 32, 33, 40, 4000] {
            assert_eq!(bits(base), base);
        }
    }

    #[test]
    fn values_the_fields_cannot_say_are_refused() {
        assert!(toc().check().is_ok());
        let wait = |frames, rate_code| Some(Wait { frames, rate_code });
        for wrong in [
            Toc {
                sequence_counter: 1021,
                ..toc()
            },
            Toc {
                wait: wait(8, 0),
                ..toc()
            },
            Toc {
                wait: wait(0, 1),
                ..toc()
            },
            Toc {
                presentation_id: Some(32),
                ..toc()
            },
            Toc {
                content: Some(8),
                ..toc()
            },
        ] {
            assert!(wrong.check().is_err(), "{wrong:?}");
        }
    }
}
