//! Object audio metadata, TS 103 190-2 §6.2.8 and §6.3.9: from values with
//! units to codes, and the codes that changed to bits.
//!
//! What can be said of an object and is not said here: divergence, distance,
//! screen scaling, extended precision and the tables after them. Three forms
//! the syntax offers are never written, because they save little and leave
//! something to interpretation: positions as differences, the gain "of the
//! previous object", and `b_object_not_active`, which takes the position of a
//! silent object away.

use crate::{FRAME_LENGTH, Refused, Shape};
use hz_core::bits::BitWriter;

/// The most updates one frame holds: `num_obj_info_blocks` has 3 bits.
pub const MAX_UPDATES: usize = 7;

/// The longest transition, in samples: index 15 of table 95.
pub const MAX_RAMP: u32 = 2048;

/// What a signal has whether it moves or not; all there is for an LFE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// In decibels, at most 15. Coded to the nearest whole one down to −49;
    /// −49.5 and anything below is silence, as is −∞.
    pub gain_db: f64,
    /// 0 to 1, 1 the most important. Coded in steps of 1/31.
    pub priority: f64,
}

impl Default for Level {
    fn default() -> Self {
        Self {
            gain_db: 0.0,
            priority: 1.0,
        }
    }
}

/// Which speakers may render an object: `zone_mask`, table 104.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Zones {
    #[default]
    All,
    NoBack,
    NoSide,
    CentreAndBack,
    Screen,
    Surround,
    Proscenium,
}

/// An object at a moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Object {
    pub level: Level,
    /// x from the left wall (0) to the right (1), y from the front wall (0) to
    /// the back (1), z from the floor (−1) through the screen's height (0) to
    /// the ceiling (1). Coded in steps of 1/62, 1/62 and 1/15, to the nearest.
    pub position: [f64; 3],
    /// Width, depth and height, 0 to 1. Coded in steps of 1/31, to the nearest.
    pub size: [f64; 3],
    /// Play from one speaker rather than spread between several.
    pub snap: bool,
    /// Whether the height speakers may be used.
    pub elevation: bool,
    pub zones: Zones,
}

impl Default for Object {
    /// The middle of the room at the height of the screen, a point.
    fn default() -> Self {
        Self {
            level: Level::default(),
            position: [0.5, 0.5, 0.0],
            size: [0.0; 3],
            snap: false,
            elevation: true,
            zones: Zones::All,
        }
    }
}

/// New values for every signal of a track, taken together.
#[derive(Clone, Debug, PartialEq)]
pub struct Update {
    /// The first sample of the frame, below 2048, at which values start to
    /// move from the old ones to these.
    pub at: u32,
    /// Samples it takes, 0 to [`MAX_RAMP`].
    pub ramp: u32,
    /// The LFE, if the stream has one.
    pub lfe: Option<Level>,
    pub objects: Vec<Object>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Basic {
    /// Decibels; `None` for silence.
    gain: Option<i8>,
    priority: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Render {
    x: u8,
    y: u8,
    /// Fifteenths of the height, with its sign.
    z: i8,
    zone: (bool, bool, Zones),
    size: [u8; 3],
}

impl Level {
    fn check(&self) -> Result<(), Refused> {
        if self.gain_db.is_nan() || self.gain_db > 15.0 {
            return Err(Refused(format!(
                "a gain of {} dB; at most 15 can be written",
                self.gain_db
            )));
        }
        within("priority", self.priority, 0.0)
    }

    fn code(&self) -> Basic {
        let gain = self.gain_db.round();
        Basic {
            gain: (gain >= -49.0).then_some(gain as i8),
            priority: steps(self.priority, 31.0),
        }
    }
}

impl Object {
    fn check(&self) -> Result<(), Refused> {
        self.level.check()?;
        let [x, y, z] = self.position;
        within("x", x, 0.0)?;
        within("y", y, 0.0)?;
        within("z", z, -1.0)?;
        self.size.iter().try_for_each(|&s| within("size", s, 0.0))
    }

    fn code(&self) -> Render {
        let [x, y, z] = self.position;
        Render {
            x: steps(x, 62.0),
            y: steps(y, 62.0),
            z: (z * 15.0).round() as i8,
            zone: (self.snap, self.elevation, self.zones),
            size: self.size.map(|s| steps(s, 31.0)),
        }
    }

    /// Where a decoder has it: [`Self::position`], to the step it is coded in.
    pub fn coded_position(&self) -> [f64; 3] {
        let Render { x, y, z, .. } = self.code();
        [
            f64::from(x) / 62.0,
            f64::from(y) / 62.0,
            f64::from(z) / 15.0,
        ]
    }
}

fn within(what: &str, value: f64, least: f64) -> Result<(), Refused> {
    if (least..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(Refused(format!("{what} {value}, outside {least} to 1")))
    }
}

fn steps(value: f64, count: f64) -> u8 {
    (value * count).round() as u8
}

/// Whether a frame can carry these updates of a track.
///
/// There has to be one in an independent frame, where nothing can be left as
/// it was. They come in order, less than 2048 samples into the frame, and all
/// at the same remainder modulo 32: they share one `sample_offset`, and
/// `block_offset_factor` counts in 32 samples (§5.9.2).
pub(crate) fn check(
    updates: &[Update],
    count: usize,
    shape: Shape,
    independent: bool,
) -> Result<(), Refused> {
    let refuse = |what: String| Err(Refused(what));
    if updates.is_empty() && independent {
        return refuse("an independent frame without object metadata".into());
    }
    if updates.len() > MAX_UPDATES {
        return refuse(format!("{} updates in a frame", updates.len()));
    }
    if updates.windows(2).any(|pair| pair[0].at >= pair[1].at) {
        return refuse("updates that are not in order".into());
    }
    for update in updates {
        if update.at >= FRAME_LENGTH || update.at % 32 != updates[0].at % 32 {
            return refuse(format!(
                "an update at sample {}: they are 32 samples apart, or a multiple, in 0 to {}",
                update.at,
                FRAME_LENGTH - 1
            ));
        }
        if update.ramp > MAX_RAMP {
            return refuse(format!("a transition of {} samples", update.ramp));
        }
        if update.objects.len() != count || update.lfe.is_some() != shape.lfe() {
            return refuse(format!(
                "an update of {} objects{}, for a track of {count}{}",
                update.objects.len(),
                if update.lfe.is_some() { " + LFE" } else { "" },
                if shape.lfe() { " + LFE" } else { "" },
            ));
        }
        update.lfe.iter().try_for_each(Level::check)?;
        update.objects.iter().try_for_each(Object::check)?;
    }
    Ok(())
}

/// The most bits that [`write_timing`] and [`Track::write`] can take together
/// for a track of so many objects and so many updates.
pub(crate) fn most_bits(objects: usize, lfe: bool, updates: usize) -> usize {
    const TIMING: usize = 2 + 5 + 3;
    const TIME: usize = 6 + 2 + 1 + 11;
    /// The flag at each end of a block, and that nothing of the level is
    /// reused; then what [`write_basic`] writes for a gain and a priority.
    const LEVEL: usize = 3 + 1 + 2 + (1 + 6) + 5;
    /// The two reuse flags, then the position with its own flag, the zones and
    /// the size: leaving one out costs three bits and saves more.
    const RENDER: usize = 2 + (1 + 6 + 6 + 1 + 4) + (1 + 3 + 3) + (1 + 4 + 1 + 15);
    let lfe = usize::from(lfe) * LEVEL;
    TIMING + updates * (TIME + lfe + objects * (LEVEL + RENDER))
}

/// `oamd_timing_data()`, §6.2.8.2.
pub(crate) fn write_timing(updates: &[Update], out: &mut BitWriter) {
    match updates.first().map_or(0, |update| update.at % 32) {
        0 => out.put(1, 0),
        16 => out.put(3, 0b10_0),
        8 => out.put(4, 0b10_10),
        24 => out.put(4, 0b10_11),
        offset => {
            out.put(2, 0b11);
            out.put(5, offset);
        }
    }
    out.put(3, updates.len() as u32); // num_obj_info_blocks
    for update in updates {
        out.put(6, update.at / 32); // block_offset_factor
        write_ramp(update.ramp, out);
    }
}

/// Table 95, whose last value the 11 bits of `ramp_duration` cannot hold. That
/// it is valid all the same is a shared reading: docs/ac4-notes.md.
const RAMPS: [u32; 16] = [
    32, 64, 128, 256, 320, 480, 1000, 1001, 1024, 1600, 1601, 1602, 1920, 2000, 2002, 2048,
];

fn write_ramp(ramp: u32, out: &mut BitWriter) {
    match ramp {
        0 => out.put(2, 0),
        512 => out.put(2, 1),
        1536 => out.put(2, 2),
        _ => {
            out.put(2, 3);
            let index = RAMPS.iter().position(|&r| r == ramp);
            out.put_bit(index.is_some()); // b_use_ramp_table
            match index {
                Some(index) => out.put(4, index as u32),
                None => out.put(11, ramp),
            }
        }
    }
}

/// The codes each signal of a track had last, which the next ones are written
/// against: the LFE first, as in the stream.
#[derive(Clone, Debug, Default)]
pub(crate) struct Track {
    last: [Option<(Basic, Render)>; Shape::MOST_SIGNALS],
}

impl Track {
    /// `oamd_dyndata_single()`, §6.2.8.3, of updates that [`check`] accepts:
    /// all the updates of a signal, then those of the next.
    pub(crate) fn write(&mut self, updates: &[Update], independent: bool, out: &mut BitWriter) {
        let Some(first) = updates.first() else {
            return;
        };
        let lfe = usize::from(first.lfe.is_some());
        for signal in 0..lfe + first.objects.len() {
            for (block, update) in updates.iter().enumerate() {
                let (basic, render) = match signal.checked_sub(lfe) {
                    Some(object) => {
                        let object = &update.objects[object];
                        (object.level.code(), Some(object.code()))
                    }
                    None => (update.lfe.unwrap_or_default().code(), None),
                };
                let last = &mut self.last[signal];
                // b_no_delta. A signal never written cannot be referred to, but
                // the first frame of a stream is independent.
                let old = last.filter(|_| !(independent && block == 0));
                write_block(basic, render, old, out);
                *last = Some((basic, render.unwrap_or_else(|| Object::default().code())));
            }
        }
    }
}

/// `object_info_block()`, §6.2.8.5. `old` is absent where nothing may be
/// reused, `render` for an LFE.
fn write_block(
    basic: Basic,
    render: Option<Render>,
    old: Option<(Basic, Render)>,
    out: &mut BitWriter,
) {
    out.put(1, 0); // b_object_not_active
    let reuse = old.is_some_and(|(old, _)| old == basic);
    if old.is_some() {
        out.put_bit(reuse); // b_basic_info_reuse
    }
    if !reuse {
        write_basic(basic, out);
    }
    if let Some(render) = render {
        write_render(render, old.map(|(_, old)| old), out);
    }
    out.put(1, 0); // b_add_table_data
}

/// `object_basic_info()`, §6.2.8.6. Default is 0 dB and priority 1 (§6.3.9.7.2),
/// and 0 dB has no other code.
fn write_basic(basic: Basic, out: &mut BitWriter) {
    let gain = basic.gain != Some(0);
    let priority = basic.priority != 31;
    out.put_bit(!gain && !priority); // b_default_basic_info_md
    match (gain, priority) {
        (false, false) => {}
        (true, false) => out.put(1, 0), // basic_info_md, table 100
        (true, true) => out.put(2, 0b10),
        (false, true) => out.put(2, 0b11),
    }
    if gain {
        match basic.gain {
            None => out.put(2, 0b10), // object_gain_code: silence
            Some(gain) => {
                out.put(1, 0);
                let gain = i32::from(gain);
                let value = if gain > 0 { 15 - gain } else { 14 - gain };
                out.put(6, value as u32); // object_gain_value, table 102
            }
        }
    }
    if priority {
        out.put(5, u32::from(basic.priority));
    }
}

/// The reuse flags of §6.2.8.5 and `object_render_info()`, §6.2.8.7.
fn write_render(render: Render, old: Option<Render>, out: &mut BitWriter) {
    let position = |r: &Render| (r.x, r.y, r.z);
    let (mut other, mut zone, mut place) = (true, true, true);
    if let Some(old) = old {
        other = old.size != render.size;
        zone = old.zone != render.zone;
        place = position(&old) != position(&render);
        let none = !(other || zone || place);
        out.put_bit(none); // b_render_info_reuse
        if none {
            return;
        }
        let part = !(other && zone && place);
        out.put_bit(part); // b_render_info_partial_reuse
        if part {
            for present in [other, zone, place] {
                out.put_bit(present); // object_render_info_mask
            }
        }
    }
    if place {
        if old.is_some() {
            out.put(1, 0); // b_diff_pos_coding
        }
        out.put(6, u32::from(render.x));
        out.put(6, u32::from(render.y));
        out.put_bit(render.z >= 0); // pos3D_Z_sign
        out.put(4, u32::from(render.z.unsigned_abs()));
    }
    if zone {
        let (snap, elevation, zones) = render.zone;
        let default = !snap && elevation && zones == Zones::All;
        out.put_bit(default); // b_grouped_zone_defaults
        if !default {
            // group_zone_flag[], from [0]: "arrays in the bitstream are sent
            // element by element, where the element with the lowest index is
            // sent first" (§3.4; a shared reading, docs/ac4-notes.md). At least
            // one decoder starts from [2]. With a mask announced beside a snap
            // though it says "all", the flags are the same from either end, but
            // for zones without a snap.
            let mask = snap || zones != Zones::All;
            out.put_bit(snap);
            out.put_bit(!elevation);
            out.put_bit(mask);
            if mask {
                out.put(3, zones as u32); // zone_mask
            }
        }
    }
    if other {
        let default = render.size == [0; 3];
        out.put_bit(default); // b_grouped_other_defaults
        if !default {
            out.put(4, 0b0001); // group_other_mask: width only
            let [x, y, z] = render.size.map(u32::from);
            let same = x == y && y == z;
            out.put_bit(!same); // object_width_mode
            out.put(5, x);
            if !same {
                out.put(5, y);
                out.put(5, z);
            }
        }
    }
}

/// `oamd_substream()`, §6.2.2.4, of a group whose objects are all coded with
/// A-JOC: what they have in common, at its defaults, and nothing of each.
///
/// It is written whole in every frame. The timing is left out because each
/// track in the audio substream states its own.
pub(crate) fn write_common(out: &mut BitWriter) {
    out.put(1, 1); // b_oamd_common_data_present
    out.put(1, 1); // b_default_screen_size_ratio
    out.put(1, 0); // b_bed_object_chan_distribute
    out.put(1, 0); // b_additional_data
    out.put(1, 0); // b_oamd_timing_present
    out.align_to(8);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(write: impl FnOnce(&mut BitWriter)) -> String {
        let mut out = BitWriter::new();
        write(&mut out);
        let length = out.bit_position();
        out.align_to(8);
        let all: String = out.bytes().iter().map(|b| format!("{b:08b}")).collect();
        all[..length].into()
    }

    fn compact(spaced: &str) -> String {
        spaced.replace(' ', "")
    }

    fn update(at: u32, objects: &[Object]) -> Update {
        Update {
            at,
            ramp: 0,
            lfe: None,
            objects: objects.to_vec(),
        }
    }

    fn level(gain_db: f64, priority: f64) -> Level {
        Level { gain_db, priority }
    }

    #[test]
    fn a_first_block_says_everything() {
        let object = Object {
            level: level(-3.2, 0.5),
            position: [1.0, 0.25, -0.5],
            size: [0.1, 0.2, 1.0],
            snap: true,
            elevation: false,
            zones: Zones::Surround,
        };
        let written = bits(|out| Track::default().write(&[update(0, &[object])], true, out));
        let expected = [
            "0",                    // b_object_not_active
            "0 10 0 010001 10000",  // −3 dB is 17, 15.5/31 rounds up to 16
            "111110 010000 0 1000", // 62, 15.5 to 16, −7.5 away from zero to −8
            "0 1 1 1 101",          // snap, no elevation, mask, surround
            "0 0001 1 00011 00110 11111",
            "0", // b_add_table_data
        ];
        assert_eq!(written, compact(&expected.concat()));
    }

    #[test]
    fn a_later_block_says_what_changed() {
        let still = Object::default();
        let moved = Object {
            position: [0.0, 0.0, 1.0],
            ..still
        };
        let wide = Object {
            size: [1.0; 3],
            ..moved
        };
        let anew = Object {
            level: level(f64::NEG_INFINITY, 1.0),
            position: [0.5; 3],
            size: [0.0; 3],
            snap: true,
            ..wide
        };
        let mut track = Track::default();
        let frames = [still, still, moved, wide, anew].map(|object| {
            let independent = track.last[0].is_none();
            bits(|out| track.write(&[update(0, &[object])], independent, out))
        });
        let expected = [
            "0 1 011111 011111 1 0000 1 1 0",
            "0 1 1 0",
            "0 1 0 1 001 0 000000 000000 1 1111 0",
            "0 1 0 1 100 0 0001 0 11111 0",
            "0 0 0 0 10 0 0 0 011111 011111 1 1000 0 1 0 1 000 1 0",
        ];
        assert_eq!(frames.to_vec(), expected.map(compact).to_vec());
    }

    #[test]
    fn zone_flags_read_the_same_from_both_ends_when_they_can() {
        let zone = |snap, elevation, zones| {
            let object = Object {
                snap,
                elevation,
                zones,
                ..Object::default()
            };
            // Nothing else changed since the default object.
            let written = bits(|out| {
                write_render(object.code(), Some(Object::default().code()), out);
            });
            written.strip_prefix("01010").unwrap().to_string()
        };
        assert_eq!(zone(false, false, Zones::All), "0010");
        assert_eq!(zone(true, true, Zones::All), "0101000");
        assert_eq!(zone(true, false, Zones::NoBack), "0111001");
        assert_eq!(zone(false, true, Zones::Proscenium), "0001110");
    }

    #[test]
    fn an_independent_frame_refers_only_to_itself() {
        let object = Object::default();
        let mut track = Track::default();
        let updates = [update(0, &[object]), update(64, &[object])];
        let first = bits(|out| track.write(&updates, true, out));
        assert_eq!(first, compact("0 1 011111 011111 1 0000 1 1 0  0 1 1 0"));
        assert_eq!(bits(|out| track.write(&updates, true, out)), first);
    }

    #[test]
    fn the_lfe_comes_first_and_has_no_position() {
        let with_lfe = Update {
            lfe: Some(level(15.0, 1.0)),
            ..update(0, &[Object::default()])
        };
        let written = bits(|out| Track::default().write(&[with_lfe], true, out));
        let expected = "0 0 0 0 000000 0  0 1 011111 011111 1 0000 1 1 0";
        assert_eq!(written, compact(expected));
    }

    #[test]
    fn a_gain_is_the_nearest_whole_decibel() {
        let gain = |db| level(db, 1.0).code().gain;
        assert_eq!(gain(0.4), Some(0));
        assert_eq!(gain(14.6), Some(15));
        assert_eq!(gain(-49.4), Some(-49));
        assert_eq!(gain(-49.6), None);
        assert_eq!(gain(f64::NEG_INFINITY), None);
        let written = |db| bits(|out| write_basic(level(db, 1.0).code(), out));
        assert_eq!(written(1.0), "000001110"); // 14
        assert_eq!(written(-1.0), "000001111"); // 15
        assert_eq!(written(-49.0), "000111111"); // 63
    }

    #[test]
    fn timing_is_in_samples() {
        let timing = |updates: &[(u32, u32)]| {
            let updates: Vec<_> = updates
                .iter()
                .map(|&(at, ramp)| Update {
                    ramp,
                    ..update(at, &[])
                })
                .collect();
            bits(|out| write_timing(&updates, out))
        };
        assert_eq!(timing(&[]), "0000");
        assert_eq!(timing(&[(0, 0)]), compact("0 001 000000 00"));
        assert_eq!(
            timing(&[(16, 512), (2032, 1536)]),
            compact("10 0 010 000000 01 111111 10")
        );
        assert_eq!(timing(&[(8, 2048)]), compact("10 10 001 000000 11 1 1111"));
        assert_eq!(timing(&[(56, 32)]), compact("10 11 001 000001 11 1 0000"));
        assert_eq!(
            timing(&[(5, 2047)]),
            compact("11 00101 001 000000 11 0 11111111111")
        );
    }

    #[test]
    fn what_cannot_be_written_is_refused() {
        let shape = Shape::new(1, 1, false).unwrap();
        let object = Object::default();
        let good = update(0, &[object]);
        let refused = |updates: &[Update]| check(updates, 1, shape, false).is_err();
        assert!(!refused(&[]));
        assert!(check(&[], 1, shape, true).is_err());
        assert!(!refused(std::slice::from_ref(&good)));
        assert!(refused(&[update(2048, &[object])]));
        assert!(refused(&[update(0, &[object]), update(33, &[object])]));
        assert!(refused(&[update(32, &[object]), update(0, &[object])]));
        assert!(refused(&[update(0, &[object, object])]));
        assert!(refused(&vec![good.clone(); 8]));
        for bad in [
            Update {
                ramp: 2049,
                ..good.clone()
            },
            Update {
                lfe: Some(Level::default()),
                ..good.clone()
            },
        ] {
            assert!(refused(&[bad]));
        }
        for bad in [
            Object {
                position: [1.01, 0.0, 0.0],
                ..object
            },
            Object {
                position: [0.0, 0.0, f64::NAN],
                ..object
            },
            Object {
                size: [0.0, -0.1, 0.0],
                ..object
            },
            Object {
                level: level(16.0, 1.0),
                ..object
            },
            Object {
                level: level(0.0, 1.1),
                ..object
            },
        ] {
            assert!(refused(&[update(0, &[bad])]), "{bad:?}");
        }
    }

    /// Updates that differ from each other in every field, or in some only.
    #[test]
    fn no_metadata_takes_more_than_the_most_bits() {
        let mut most = [0; 8];
        for seed in 0..4000u32 {
            let pick = |salt: u32, count: u32| {
                (seed.wrapping_mul(2_654_435_761) ^ salt.wrapping_mul(0x9E37_79B1)) % 1009 % count
            };
            let updates = pick(1, 7) + 1;
            let track: Vec<Update> = (0..updates)
                .map(|n| {
                    let turn = |field: u32| match pick(field, 4) {
                        0 => 0.0,
                        _ => f64::from(n + 1) / 8.0,
                    };
                    let level = level(-1.0 - 10.0 * turn(2), turn(3));
                    Update {
                        at: 32 * n + pick(4, 32),
                        ramp: pick(5, 600),
                        lfe: Some(level),
                        objects: vec![
                            Object {
                                level,
                                position: [turn(6), 0.5, 0.0],
                                size: [turn(7), 0.5, 0.0],
                                snap: turn(8) * 8.0 % 2.0 == 1.0,
                                elevation: false,
                                zones: Zones::Screen,
                            };
                            2
                        ],
                    }
                })
                .collect();
            let bits = bits(|out| {
                let mut written = Track::default();
                written.write(&track, false, &mut BitWriter::new());
                write_timing(&track, out);
                written.write(&track, false, out);
            })
            .len();
            assert!(bits <= most_bits(2, true, updates as usize));
            most[updates as usize] = most[updates as usize].max(bits);
        }
        // The bound is reached, or it would not be known to be one.
        assert_eq!(most[2], most_bits(2, true, 2));
    }
}
