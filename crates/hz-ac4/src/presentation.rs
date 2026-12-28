//! `ac4_presentation_substream()`, TS 103 190-2 §6.2.2.3.

use crate::Refused;
use hz_core::bits::BitWriter;

/// The programme's level, in quarters of a decibel below full scale:
/// `dialnorm_bits`, TS 103 190-1 §4.3.12.2.1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dialnorm(u8);

impl Dialnorm {
    /// The nearest level to `dbfs`, which has to be within an eighth of a
    /// decibel of the range 0 to −31.75.
    pub fn from_dbfs(dbfs: f64) -> Result<Self, Refused> {
        let code = (-4.0 * dbfs).round();
        if !(0.0..=127.0).contains(&code) {
            return Err(Refused(format!(
                "a dialogue level of {dbfs} dBFS; 0 to -31.75 can be written"
            )));
        }
        Ok(Self(code as u8))
    }

    pub fn code(self) -> u8 {
        self.0
    }

    /// The level it says.
    pub fn dbfs(self) -> f64 {
        -f64::from(self.0) / 4.0
    }
}

/// Which curves a decoder that turns down what is loud, and up what is quiet, is to
/// do it by: `drc_eac3_profile`, TS 103 190-1 table 160, those of E-AC-3. What they
/// do is in table 162, against the dialogue level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    FilmStandard = 1,
    FilmLight = 2,
    MusicStandard = 3,
    MusicLight = 4,
    Speech = 5,
}

/// The kinds of device the text has a mode for, by `drc_decoder_mode_id` from 0
/// on: home theatre, flat-panel television, portable by loudspeakers and by
/// headphones (table 161).
const DEVICES: u32 = 4;

/// `drc_frame()`, TS 103 190-1 §4.2.14.5: that there is none, or that a device of
/// each kind goes by the curve of a profile. That is said where decoding can start,
/// and holds until it is said again. No gain is: one that applies no curve plays
/// what was coded.
fn write_drc(profile: Option<Profile>, independent: bool, out: &mut BitWriter) {
    out.put(1, u32::from(profile.is_some())); // b_drc_present
    let Some(profile) = profile else {
        return;
    };
    if independent {
        // drc_config()
        out.put(3, DEVICES - 1); // drc_decoder_nr_modes
        for device in 0..DEVICES {
            out.put(3, device); // drc_decoder_mode_id
            out.put(1, 0); // drc_repeat_profile_flag
            out.put(1, 1); // drc_default_profile_flag
        }
        out.put(3, profile as u32); // drc_eac3_profile
    }
    // drc_data(), of modes with a curve.
    out.put(1, 0); // drc_reset_flag
    out.put(2, 0); // drc_reserved
}

/// The bits of [`write_drc`]: the flag, then `drc_data()`, then what `drc_config()`
/// says of each device and the profile.
fn drc_bits(profile: Option<Profile>, independent: bool) -> u32 {
    match profile {
        None => 1,
        Some(_) if independent => 1 + 3 + 3 + DEVICES * (3 + 1 + 1) + 3,
        Some(_) => 1 + 3,
    }
}

/// Have a substream that [`write`] wrote, or a frame from its first byte on, say
/// another level: its first byte is that and nothing else.
pub(crate) fn restate(dialnorm: Dialnorm, written: &mut [u8]) {
    written[0] = dialnorm.code();
}

/// Write the substream of a presentation that is one group of objects, in a frame
/// that decoding can start at or in another.
///
/// With objects and a dynamic downmix `pres_ch_mode` and `pres_ch_mode_core`
/// are both −1 (pseudocodes 25 and 26), which empties `custom_dmx_data()` and
/// leaves one bit of `loud_corr()`. Without a profile `drc_frame()` is the one bit
/// that says so, a size of 0 leaving no room for it (a shared reading:
/// docs/ac4-notes.md).
pub fn write(dialnorm: Dialnorm, profile: Option<Profile>, independent: bool, out: &mut BitWriter) {
    // b_alternative is false in the table of contents: no name, no targets.
    out.put(1, 0); // b_additional_data
    out.put(7, u32::from(dialnorm.code()));
    out.put(1, 0); // b_further_loudness_info
    // The 30 bits there are at most need no more.
    let bits = drc_bits(profile, independent);
    out.put(5, bits); // drc_metadata_size_value
    out.put(1, 0); // b_more_bits
    let start = out.bit_position();
    write_drc(profile, independent, out);
    debug_assert_eq!(out.bit_position() - start, bits as usize);
    out.put(1, 0); // b_associated
    out.put(1, 0); // b_obj_loud_corr
    out.align_to(8);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dialogue_level_is_rounded_to_a_quarter_of_a_decibel() {
        let code = |dbfs| Dialnorm::from_dbfs(dbfs).map(Dialnorm::code);
        assert_eq!(code(-31.0), Ok(124));
        assert_eq!(code(-27.1), Ok(108));
        assert_eq!(code(0.0), Ok(0));
        assert_eq!(code(-31.75), Ok(127));
        for out_of_range in [-32.0, 1.0, f64::NAN, f64::NEG_INFINITY] {
            assert!(code(out_of_range).is_err());
        }
    }

    #[test]
    fn the_substream_is_eighteen_bits() {
        let mut out = BitWriter::new();
        write(Dialnorm::from_dbfs(-31.0).unwrap(), None, true, &mut out);
        assert_eq!(out.bytes(), [0b0_1111100, 0b0_00001_0_0, 0b0_0_000000]);
    }

    #[test]
    fn a_level_stated_later_is_as_if_it_had_been_known() {
        let written = |dbfs, independent| {
            let mut out = BitWriter::new();
            let dialnorm = Dialnorm::from_dbfs(dbfs).unwrap();
            write(dialnorm, Some(Profile::Speech), independent, &mut out);
            out.finish()
        };
        for independent in [false, true] {
            for dbfs in [0.0, -23.25, -31.75] {
                let mut other = written(-31.0, independent);
                restate(Dialnorm::from_dbfs(dbfs).unwrap(), &mut other);
                assert_eq!(other, written(dbfs, independent));
            }
        }
    }

    /// A frame that decoding cannot start at has the three bits of `drc_data()` more,
    /// and is no longer; one that it can has the modes too.
    #[test]
    fn a_profile_is_said_of_every_device_where_decoding_can_start() {
        let written = |independent| {
            let mut out = BitWriter::new();
            let dialnorm = Dialnorm::from_dbfs(-31.0).unwrap();
            write(dialnorm, Some(Profile::Speech), independent, &mut out);
            out.finish()
        };
        assert_eq!(written(false), [0b0_1111100, 0b0_00100_0_1, 0b0_00_0_0_000]);
        #[rustfmt::skip]
        let independent = [
            0b0_1111100, // b_additional_data, dialnorm_bits
            0b0_11110_0_1, // b_further_loudness_info, 30 bits, b_drc_present
            0b011_000_0_1, // four modes; each its number, no repeat, by default
            0b001_0_1_010, 0b0_1_011_0_1_1, 0b01_0_00_0_0_0, // the profile, no reset
        ];
        assert_eq!(written(true), independent);
    }
}
