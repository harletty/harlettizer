//! What a stream carries, for its whole length.

use crate::Refused;

/// Samples of a frame: `frame_rate_index` 13 at 48 kHz (TS 103 190-1
/// table 83).
pub const FRAME_LENGTH: u32 = 2048;

pub const SAMPLE_RATE: u32 = 48_000;

/// The most full-band objects table 55 of TS 103 190-2 allows at every level
/// that carries A-JOC.
pub const MAX_OBJECTS: usize = 15;

/// The most full-band downmix signals this crate writes. Table 55 goes to ten.
pub const MAX_DOWNMIX: usize = 9;

/// The signals of the one A-JOC substream: a coded downmix, the objects made
/// of it, and an LFE that goes past A-JOC and counts in neither.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    downmix: usize,
    objects: usize,
    lfe: bool,
}

impl Shape {
    /// The LFE and every object: the longest track of metadata.
    pub(crate) const MOST_SIGNALS: usize = MAX_OBJECTS + 1;

    pub fn new(downmix: usize, objects: usize, lfe: bool) -> Result<Self, Refused> {
        if !(1..=MAX_DOWNMIX).contains(&downmix) {
            return Err(Refused(format!(
                "{downmix} downmix signals; 1 to {MAX_DOWNMIX} are written"
            )));
        }
        if !(1..=MAX_OBJECTS).contains(&objects) {
            return Err(Refused(format!(
                "{objects} objects; 1 to {MAX_OBJECTS} are written"
            )));
        }
        Ok(Self {
            downmix,
            objects,
            lfe,
        })
    }

    pub fn downmix(self) -> usize {
        self.downmix
    }

    pub fn objects(self) -> usize {
        self.objects
    }

    pub fn lfe(self) -> bool {
        self.lfe
    }

    /// `md_compat`: the lowest decoder level that takes these counts,
    /// TS 103 190-2 §6.3.2.2.3, table 55.
    ///
    /// The "tracks" of the table are read as the coded signals. Were they the
    /// objects, no level could reach the 15 reconstructed ones it lists beside
    /// 6 or 8 tracks. The table's note leaves the LFE out.
    pub fn level(self) -> u8 {
        match self.downmix {
            0..=6 => 1,
            7..=8 => 2,
            _ => 3,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_level_follows_the_coded_signals() {
        let level = |downmix| Shape::new(downmix, 15, true).unwrap().level();
        assert_eq!(
            [1, 5, 6, 7, 8, 9].map(level),
            [1, 1, 1, 2, 2, 3],
            "table 55"
        );
    }

    #[test]
    fn counts_no_level_takes_are_refused() {
        for (downmix, objects) in [(0, 1), (10, 10), (1, 0), (9, 16)] {
            assert!(Shape::new(downmix, objects, false).is_err());
        }
    }
}
