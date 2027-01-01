//! The BS.2076 element types an object-based master needs.
//!
//! Not all of the Audio Definition Model — that standard describes matrices,
//! higher-order ambisonics and binaural streams this encoder has no use for.
//! What is modelled is the chain a renderer walks to place an object: a
//! programme selects content, content selects objects, an object names a pack
//! and the track UIDs that feed it, a pack names channel formats, and a
//! channel format is a list of block formats — one per update, each with a
//! time, a position and a gain.
//!
//! Unlike the master format, this model was written from the specification
//! rather than from real files: no third-party ADM file exists on the machine
//! it was developed on. So it is *tolerant* rather than strict — an element it
//! does not model is reported, not rejected and not silently dropped. See
//! [`crate::adm::xml`].

use super::time::Time;
use hz_core::{Error, Result};
use std::fmt;
use std::path::Path;

/// What kind of audio an element describes. The label is the wire form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeDefinition {
    DirectSpeakers,
    Matrix,
    Objects,
    HigherOrderAmbisonics,
    Binaural,
    /// A type this crate does not model, kept so it round-trips.
    Other(u16),
}

impl TypeDefinition {
    pub fn label(self) -> String {
        format!("{:04X}", self.code())
    }

    pub fn code(self) -> u16 {
        match self {
            Self::DirectSpeakers => 1,
            Self::Matrix => 2,
            Self::Objects => 3,
            Self::HigherOrderAmbisonics => 4,
            Self::Binaural => 5,
            Self::Other(code) => code,
        }
    }

    pub fn from_code(code: u16) -> Self {
        match code {
            1 => Self::DirectSpeakers,
            2 => Self::Matrix,
            3 => Self::Objects,
            4 => Self::HigherOrderAmbisonics,
            5 => Self::Binaural,
            other => Self::Other(other),
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        u16::from_str_radix(label.trim(), 16)
            .ok()
            .map(Self::from_code)
    }

    /// The type from its written name, which is the other way a file may say
    /// it — `typeDefinition="Objects"` rather than `typeLabel="0003"`.
    ///
    /// BS.2076 says both attributes are present and agree. Files exist that
    /// carry only one, so both are read; `Undefined` is deliberately not here,
    /// because it names no code and a file that says it has said nothing.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim() {
            "DirectSpeakers" => Self::DirectSpeakers,
            "Matrix" => Self::Matrix,
            "Objects" => Self::Objects,
            "HOA" => Self::HigherOrderAmbisonics,
            "Binaural" => Self::Binaural,
            _ => return None,
        })
    }
}

impl fmt::Display for TypeDefinition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::DirectSpeakers => "DirectSpeakers",
            Self::Matrix => "Matrix",
            Self::Objects => "Objects",
            Self::HigherOrderAmbisonics => "HOA",
            Self::Binaural => "Binaural",
            Self::Other(_) => "Undefined",
        })
    }
}

/// Where an object is. The model allows two coordinate systems and a master
/// set uses the Cartesian one, on a unit cube.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Position {
    Cartesian {
        x: f64,
        y: f64,
        z: f64,
    },
    Polar {
        azimuth: f64,
        elevation: f64,
        distance: f64,
    },
}

impl Position {
    /// Where that is in the room: sphere onto cube, BS.2127-0 §10. Overhead it is
    /// one place whatever the azimuth.
    pub fn on_cube(self) -> [f64; 3] {
        match self {
            Self::Cartesian { x, y, z } => [x, y, z],
            Self::Polar {
                azimuth,
                elevation,
                distance,
            } => hz_core::coords::polar_to_cartesian(azimuth, elevation, distance),
        }
    }
}

/// Whether an object jumps to its next position or slides there.
///
/// The flag alone means "jump instantly"; with an interpolation length it
/// means "get there over this long", which is how a master set's ramp is
/// expressed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JumpPosition {
    pub flag: bool,
    pub interpolation_length: Option<Time>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioProgramme {
    pub id: String,
    pub name: String,
    pub start: Option<Time>,
    pub end: Option<Time>,
    pub content_refs: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioContent {
    pub id: String,
    pub name: String,
    pub object_refs: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioObject {
    pub id: String,
    pub name: String,
    pub start: Option<Time>,
    pub duration: Option<Time>,
    pub pack_format_refs: Vec<String>,
    pub track_uid_refs: Vec<String>,
    /// What it states for all of its tracks at once, how loud, where or how important they are.
    /// Nothing is made of it but to tell two objects apart: it is not written.
    pub overall: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioPackFormat {
    pub id: String,
    pub name: String,
    pub type_definition: TypeDefinition,
    pub channel_format_refs: Vec<String>,
}

/// A channel's band limits.
///
/// This is how an LFE says it is an LFE. Without it a renderer has only the
/// speaker label to go on, and a bed channel that loses its low-pass is a bed
/// channel that will be sent full-range somewhere.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Frequency {
    pub low_pass: Option<f64>,
    pub high_pass: Option<f64>,
}

impl Frequency {
    pub fn is_empty(&self) -> bool {
        self.low_pass.is_none() && self.high_pass.is_none()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioChannelFormat {
    pub id: String,
    pub name: String,
    pub type_definition: TypeDefinition,
    pub frequency: Frequency,
    pub blocks: Vec<AudioBlockFormat>,
}

impl AudioChannelFormat {
    /// The blocks in the order of their times, which is the one that says which
    /// comes before which, whatever order the document has them in; of two at the
    /// same time, that of the document.
    ///
    /// By their times as they are, and not by the samples these come to: once the
    /// start of the object is added, two at one sample can be at two, and two at
    /// two at one. So the samples that [`Self::placed`] has them at are in this
    /// order as well, wherever the object starts.
    pub fn in_order(&self, sample_rate: u32) -> Vec<&AudioBlockFormat> {
        let mut blocks: Vec<_> = self.blocks.iter().collect();
        blocks.sort_by_key(|block| {
            block
                .rtime
                .map_or((0, 0), |time| time.in_parts(sample_rate))
        });
        blocks
    }

    /// The blocks that place an object, in the order of their times, and where:
    /// what the encoders, a conversion to a master set and `--curves` all take of
    /// them. Their times count from `start`, that of the `audioObject`: here they
    /// are added to it, and rounded, and nowhere else.
    ///
    /// They come in the order of the blocks, and their samples with them. An object
    /// arrives before the next block does anything, at the same sample too; of
    /// updates at one sample the last is the one in force.
    ///
    /// # Before the first position
    ///
    /// An object can be told how loud it is before it is told where: a master
    /// switches it off at the start, and says where it is once it sounds. Those
    /// blocks are kept, at the first place it is given, where it is not as loud
    /// in them as it is there. Those before one states a gain say nothing, and
    /// are left out; after it, a block that states none has a gain of 1, as
    /// anywhere else.
    ///
    /// A block without a position after that is left out: the one before it
    /// stays in force.
    ///
    /// # After a move through a block
    ///
    /// An object that moves all through a block does until the block ends, or the
    /// next one starts, and is then said to have arrived, by the block again
    /// without a ramp: at the start of the next one too, if that says of itself how
    /// long it takes. Nothing else tells such a move from the ramp of a master
    /// set's update, which can last to the next one as well. So a ramp that ends
    /// where an update without one follows is the whole of the way, in a master set
    /// too.
    pub fn placed(&self, start: Option<Time>, sample_rate: u32) -> Vec<Placed<'_>> {
        let blocks = self.in_order(sample_rate);
        let clock = Clock { start, sample_rate };
        let first = blocks
            .iter()
            .enumerate()
            .find_map(|(index, block)| Some((index, block.position?)));
        let Some((first, place)) = first else {
            return Vec::new();
        };
        let gain = |block: &AudioBlockFormat| block.gain.unwrap_or(1.0);
        let stated = blocks[..first].iter().position(|b| b.gain.is_some());
        let early = stated.filter(|&stated| {
            let mut before = blocks[stated..first].iter();
            before.any(|block| gain(block) != gain(blocks[first]))
        });
        let mut out: Vec<Placed> = Vec::with_capacity(blocks.len());
        for (index, &block) in blocks.iter().enumerate() {
            let early = early.is_some_and(|early| (early..first).contains(&index));
            let Some(position) = block.position.or(early.then_some(place)) else {
                continue;
            };
            // What the object moves from, if anything: BS.2127-0 § 7.2 has it
            // there at once after a gap. A block that does not say where the
            // object is still says that there is none.
            let touches = index
                .checked_sub(1)
                .is_some_and(|before| !clock.gap(blocks[before], block));
            let start = clock.sample([block.rtime]);
            if let Some(last) = out.last_mut()
                && last.slides()
                && touches
                && std::ptr::eq(last.block, blocks[index - 1])
            {
                // The end of the one and the start of the other are one moment,
                // however the two were rounded.
                last.ramp = u32::try_from(start - last.start).unwrap_or(u32::MAX);
            }
            let ramp = block.ramp(position, out.last().filter(|_| touches), clock);
            if let Some(last) = out.last() {
                let arrives = last.arrives();
                let own = ramp > 0 && block.jumps();
                if start > arrives || start == arrives && own {
                    out.extend(out.last().and_then(Placed::settled));
                }
            }
            out.push(Placed {
                block,
                start,
                position,
                ramp,
            });
        }
        out.extend(out.last().and_then(Placed::settled));
        out
    }
}

/// A block that places an object: see [`AudioChannelFormat::placed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed<'a> {
    pub block: &'a AudioBlockFormat,
    /// The sample of the programme it starts at.
    pub start: u64,
    /// The block's own, or for one that has none the first the object is given.
    pub position: Position,
    /// How many samples it takes to get there, from the block's start; 0 where
    /// it is there at once.
    pub ramp: u32,
}

impl Placed<'_> {
    /// Whether the object moves there all through the block.
    fn slides(&self) -> bool {
        self.ramp > 0 && !self.block.jumps()
    }

    fn arrives(&self) -> u64 {
        self.start.saturating_add(u64::from(self.ramp))
    }

    /// That the object is there, at the end of a move through a block.
    fn settled(&self) -> Option<Self> {
        self.slides().then(|| Self {
            start: self.arrives(),
            ramp: 0,
            ..*self
        })
    }
}

/// Where the times of an object's blocks are in the programme: a time and those
/// it counts from are added up and then rounded to a sample.
#[derive(Clone, Copy)]
struct Clock {
    /// Of the `audioObject`.
    start: Option<Time>,
    sample_rate: u32,
}

impl Clock {
    fn sample<const N: usize>(&self, times: [Option<Time>; N]) -> u64 {
        Time::sum_to_samples(
            self.start.into_iter().chain(times.into_iter().flatten()),
            self.sample_rate,
        )
    }

    /// Whether `before` ends before `block` starts. One of no duration does not
    /// end, and one whose times are cut short may end that much later.
    fn gap(&self, before: &AudioBlockFormat, block: &AudioBlockFormat) -> bool {
        before.duration.is_some() && {
            let short = cut_short([before.rtime, before.duration]);
            self.sample([before.rtime, before.duration, Some(short)]) < self.sample([block.rtime])
        }
    }
}

/// How much later these times can be, added up.
fn cut_short(times: [Option<Time>; 2]) -> Time {
    Time::from_nanos(times.into_iter().flatten().map(Time::cut_short).sum())
}

/// One object update: where it is, how loud, and for how long.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioBlockFormat {
    pub id: String,
    pub rtime: Option<Time>,
    pub duration: Option<Time>,
    /// Whether positions are Cartesian. Stated explicitly because a renderer
    /// reading polar coordinates as Cartesian puts everything in the wrong
    /// place without failing.
    pub cartesian: Option<bool>,
    pub position: Option<Position>,
    pub gain: Option<f64>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub depth: Option<f64>,
    pub diffuse: Option<f64>,
    pub importance: Option<i32>,
    pub jump_position: Option<JumpPosition>,
    /// Present on a `DirectSpeakers` block: which speaker this feeds.
    pub speaker_label: Option<String>,
    /// What a master set says about how the object is to be rendered, beyond
    /// where it is — carried for the fold, not written to the description.
    pub hints: Option<RenderHints>,
}

impl AudioBlockFormat {
    /// Whether it says itself how long the object takes, or that it takes no time.
    fn jumps(&self) -> bool {
        self.jump_position.is_some_and(|jump| jump.flag)
    }

    /// How many samples an object takes to get where this block says, from the
    /// block's start; 0 where it is there at once. BS.2076-2 § 10.3: with
    /// `jumpPosition` set it jumps, or gets there over `interpolationLength`;
    /// without, it moves there all through the block. `previous` is the block it
    /// was placed by before: without one there is nowhere to move from, and
    /// moving to where it has already got is no move. Left a ramp, a still object
    /// cut in blocks would lend its length to the others of a stream that states
    /// one for all.
    fn ramp(&self, position: Position, previous: Option<&Placed>, clock: Clock) -> u32 {
        // One longer than this holds is as long as it holds.
        let length = |samples: u64| u32::try_from(samples).unwrap_or(u32::MAX);
        if let Some(jump) = self.jump_position.filter(|jump| jump.flag) {
            let taken = jump.interpolation_length;
            return length(taken.map_or(0, |taken| taken.to_samples(clock.sample_rate)));
        }
        let Some(last) = previous else {
            return 0;
        };
        let previous = last.block;
        let taken = match previous.jump_position.filter(|jump| jump.flag) {
            Some(jump) => jump.interpolation_length,
            None => previous.duration,
        };
        let start = clock.sample([self.rtime]);
        // A sample over is times rounded to samples as they were written: 1602
        // and 1602 before a block that starts at 3203, at 1001/30000 s each.
        // Those of five digits can be rounded up by more. How many a length had that
        // the block says itself is not told by the number it is written as: as many,
        // it is taken, as the times beside it.
        let beside = [taken, previous.duration, self.rtime].into_iter().flatten();
        let taken_short = beside.max_by_key(|time| time.cut_short());
        let up = Some(cut_short([previous.rtime, taken_short]));
        // Or this block has cut its way short: see [`AudioChannelFormat::placed`].
        let arrived = last.arrives() <= start
            || clock.sample([previous.rtime, taken])
                <= clock.sample([self.rtime, up]).saturating_add(1);
        // An object is no larger than the room: as degrees most widths are more.
        let size = |b: &Self| b.width.unwrap_or(0.0).clamp(0.0, 1.0);
        let state = |b: &Self| (b.gain.unwrap_or(1.0), size(b));
        if arrived
            && last.position.on_cube() == position.on_cube()
            && state(previous) == state(self)
        {
            0
        } else {
            length(clock.sample([self.rtime, self.duration]) - start)
        }
    }
}

/// A master set's own rendering statements for an object, carried through
/// the description in the master's words.
///
/// BS.2076 has fields for some of these — `channelLock` for the snap,
/// `screenRef` for the screen — and a box geometry for the zones that the
/// master's named zones do not map onto without a rendering decision. So
/// they are carried as the master states them and are neither written to
/// nor read from the description; what reads a description from elsewhere
/// gets none of them, and a fold treats every object of such a file as
/// rendered alike.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderHints {
    pub snap: bool,
    pub elevation: bool,
    pub zones: crate::master::Zones,
    pub screen_factor: f64,
    pub depth_factor: f64,
}

impl Default for RenderHints {
    /// What a master states when it states nothing.
    fn default() -> Self {
        Self {
            snap: false,
            elevation: true,
            zones: crate::master::Zones::All,
            screen_factor: 0.0,
            depth_factor: 0.25,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioStreamFormat {
    pub id: String,
    pub name: String,
    /// `PCM` is `0001`; nothing else is written here.
    pub format_definition: String,
    pub channel_format_ref: Option<String>,
    pub pack_format_ref: Option<String>,
    pub track_format_refs: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioTrackFormat {
    pub id: String,
    pub name: String,
    pub format_definition: String,
    pub stream_format_ref: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioTrackUid {
    /// The `UID` attribute, which is what `chna` points at.
    pub uid: String,
    pub sample_rate: Option<u32>,
    pub bit_depth: Option<u32>,
    pub track_format_ref: Option<String>,
    pub pack_format_ref: Option<String>,
    /// BS.2076-2 lets a track UID name a channel format directly, skipping
    /// the stream and track format pair the first edition required.
    pub channel_format_ref: Option<String>,
}

/// A whole `audioFormatExtended` document.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioFormatExtended {
    pub programmes: Vec<AudioProgramme>,
    pub contents: Vec<AudioContent>,
    pub objects: Vec<AudioObject>,
    pub pack_formats: Vec<AudioPackFormat>,
    pub channel_formats: Vec<AudioChannelFormat>,
    pub stream_formats: Vec<AudioStreamFormat>,
    pub track_formats: Vec<AudioTrackFormat>,
    pub track_uids: Vec<AudioTrackUid>,
}

impl AudioFormatExtended {
    pub fn channel_format(&self, id: &str) -> Option<&AudioChannelFormat> {
        self.channel_formats.iter().find(|c| c.id == id)
    }

    pub fn pack_format(&self, id: &str) -> Option<&AudioPackFormat> {
        self.pack_formats.iter().find(|p| p.id == id)
    }

    pub fn track_uid(&self, uid: &str) -> Option<&AudioTrackUid> {
        self.track_uids.iter().find(|t| t.uid == uid)
    }

    /// Refuse a speaker feed that is not as loud as its samples are: nothing
    /// that reads a description has a gain to put on one, and what the
    /// description has turned down or off would come out whole.
    pub fn check_speaker_gains(&self, path: &Path) -> Result<()> {
        for format in &self.channel_formats {
            let gains = format.blocks.iter().filter_map(|block| block.gain);
            if format.type_definition == TypeDefinition::DirectSpeakers
                && let Some(gain) = gains.into_iter().find(|&gain| gain != 1.0)
            {
                return Err(Error::unsupported(
                    path,
                    format!(
                        "the speaker feed `{}` has a gain of {gain}, which cannot be carried",
                        format.id
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The `audioObject`s that a track UID belongs to.
    pub fn objects_of_track<'a>(&'a self, uid: &'a str) -> impl Iterator<Item = &'a AudioObject> {
        let objects = self.objects.iter();
        objects.filter(move |object| object.track_uid_refs.iter().any(|of| of == uid))
    }

    /// Resolve a track UID to the channel format that describes it, following
    /// either the first edition's stream/track chain or the second edition's
    /// direct reference.
    pub fn channel_format_for_track(&self, uid: &str) -> Option<&AudioChannelFormat> {
        let track = self.track_uid(uid)?;
        if let Some(direct) = &track.channel_format_ref {
            return self.channel_format(direct);
        }

        let track_format_id = track.track_format_ref.as_ref()?;
        let track_format = self
            .track_formats
            .iter()
            .find(|t| &t.id == track_format_id)?;
        let stream_id = track_format.stream_format_ref.as_ref()?;
        let stream = self.stream_formats.iter().find(|s| &s.id == stream_id)?;
        self.channel_format(stream.channel_format_ref.as_ref()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_labels_are_four_hex_digits() {
        assert_eq!(TypeDefinition::Objects.label(), "0003");
        assert_eq!(TypeDefinition::DirectSpeakers.label(), "0001");
        assert_eq!(
            TypeDefinition::from_label("0003"),
            Some(TypeDefinition::Objects)
        );
        assert_eq!(
            TypeDefinition::from_label("00ff"),
            Some(TypeDefinition::Other(255))
        );
        assert_eq!(TypeDefinition::from_label("zz"), None);
    }

    /// A type this crate does not model still comes back out as it went in.
    #[test]
    fn an_unmodelled_type_keeps_its_label() {
        let kind = TypeDefinition::from_label("0042").unwrap();
        assert_eq!(kind.label(), "0042");
    }

    fn chained() -> AudioFormatExtended {
        AudioFormatExtended {
            channel_formats: vec![AudioChannelFormat {
                id: "AC_00031001".into(),
                name: "obj".into(),
                type_definition: TypeDefinition::Objects,
                frequency: Frequency::default(),
                blocks: Vec::new(),
            }],
            stream_formats: vec![AudioStreamFormat {
                id: "AS_00031001".into(),
                channel_format_ref: Some("AC_00031001".into()),
                track_format_refs: vec!["AT_00031001_01".into()],
                ..Default::default()
            }],
            track_formats: vec![AudioTrackFormat {
                id: "AT_00031001_01".into(),
                stream_format_ref: Some("AS_00031001".into()),
                ..Default::default()
            }],
            track_uids: vec![AudioTrackUid {
                uid: "ATU_00000001".into(),
                track_format_ref: Some("AT_00031001_01".into()),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn a_track_resolves_through_the_stream_and_track_chain() {
        let adm = chained();
        let channel = adm.channel_format_for_track("ATU_00000001").unwrap();
        assert_eq!(channel.id, "AC_00031001");
    }

    /// The second edition lets a track UID name its channel format directly.
    /// A resolver that only walks the old chain silently finds nothing.
    #[test]
    fn a_track_resolves_through_a_direct_reference() {
        let mut adm = chained();
        adm.stream_formats.clear();
        adm.track_formats.clear();
        adm.track_uids[0].track_format_ref = None;
        adm.track_uids[0].channel_format_ref = Some("AC_00031001".into());

        let channel = adm.channel_format_for_track("ATU_00000001").unwrap();
        assert_eq!(channel.id, "AC_00031001");
    }

    #[test]
    fn a_broken_chain_resolves_to_nothing_rather_than_panicking() {
        let mut adm = chained();
        adm.stream_formats.clear();
        assert!(adm.channel_format_for_track("ATU_00000001").is_none());
        assert!(adm.channel_format_for_track("ATU_99999999").is_none());
    }
}
