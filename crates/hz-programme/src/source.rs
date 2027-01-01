//! What a run is given, and how it reads it.
//!
//! Every writer takes a master set or a BW64 file and wants the same three things out
//! of either — an ADM description, a sample format, and interleaved frames —
//! before walking the description's tracks. That half lives here, apart from
//! what is built from each track, so the container is decided once.

use crate::cadence::{LONGEST, ended, ramps_by_step, ramps_within, too_long};
use crate::curve::PAYLOAD_GRID;
use crate::part::Redrawn;
use hz_core::speakers::master_name_for_label;
use hz_core::{Error, Result};
use hz_io::adm::bw64;
use hz_io::adm::chna::{AudioId, Chna};
use hz_io::adm::model::{
    AudioBlockFormat, AudioChannelFormat, AudioFormatExtended, AudioObject, JumpPosition, Position,
    TypeDefinition,
};
use hz_io::adm::time::Time;
use hz_io::container::FrameSource;
use hz_io::container::caf::CafReader;
use hz_io::container::mono::MonoSet;
use hz_io::container::pcm::PcmFormat;
use hz_io::container::wav::WavReader;
use hz_io::master::MasterSet;
use hz_io::project;
use hz_render::{Keyframe, Mode};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

/// What both kinds of input boil down to: an ADM description and a reader.
pub struct Described {
    pub chna: Chna,
    pub adm: AudioFormatExtended,
    /// The audio's, which the description's times are written at whatever a
    /// master set's metadata declares.
    pub sample_rate: u32,
}

impl Described {
    /// What sounds on track `number` of a file of `frames`: one for each entry of the
    /// `chna`, and for each `audioObject` that one belongs to.
    fn elements(&self, path: &Path, number: u16, frames: u64) -> Result<Vec<Element<'_>>> {
        let mut elements = Vec::new();
        let ids = self.chna.ids.iter();
        for entry in ids.filter(|id| id.track_index == number && !id.is_silent()) {
            let Some(format) = self.adm.channel_format_for_track(&entry.uid) else {
                return Err(resolves_to_nothing(path, entry));
            };
            let mut objects: Vec<_> = self.adm.objects_of_track(&entry.uid).map(Some).collect();
            if objects.is_empty() {
                objects.push(None);
            }
            for object in objects {
                let span = span_of(object, self.sample_rate, frames);
                let (mut keyframes, mut gains) = (Vec::new(), Vec::new());
                let start = object.and_then(|object| object.start);
                if format.type_definition == TypeDefinition::DirectSpeakers {
                    gains = heard(gains_from(format, start, self.sample_rate), span);
                }
                if format.type_definition == TypeDefinition::Objects {
                    keyframes = unclamped(format, start, self.sample_rate);
                    // Before its first it is as that one has it, wherever that is.
                    let within = keyframes.partition_point(|k| k.sample_pos < span.end);
                    keyframes.truncate(within.max(1));
                }
                elements.push(Element {
                    uid: &entry.uid,
                    object,
                    format,
                    span,
                    keyframes,
                    gains,
                });
            }
        }
        Ok(elements)
    }

    /// Leave each of a file's `channels` tracks one element, the first that is heard:
    /// a writer has one for the sound of a track. The file has `frames`.
    ///
    /// Of elements that share a track, those that are silent all through are left
    /// out, and so are those that say what the first says. Any other is refused: it
    /// would be lost, and nothing would tell. Where nothing is made of either, both
    /// are left out later, and that is told.
    fn settle_tracks(&mut self, path: &Path, channels: u32, frames: u64) -> Result<()> {
        for number in 1..=channels as u16 {
            let ids = self.chna.ids.iter();
            let mut ids = ids.filter(|id| id.track_index == number && !id.is_silent());
            let (first, second) = (ids.next(), ids.next());
            let Some(first) = first else { continue };
            if second.is_none() && self.adm.objects_of_track(&first.uid).count() < 2 {
                continue;
            }
            let elements = self.elements(path, number, frames)?;
            let mut heard = elements.iter().filter(|element| !element.is_silent());
            let kept = heard.next().unwrap_or_else(|| {
                let mut written = elements.iter().filter(|element| is_made(element.format));
                written.next().unwrap_or(&elements[0])
            });
            let lost = |other: &&Element| {
                (is_made(kept.format) || is_made(other.format)) && !other.says_what(kept)
            };
            if let Some(other) = heard.find(lost) {
                return Err(Error::unsupported(
                    path,
                    format!(
                        "track {number} is shared by {} and {}, which are not the same: what \
                         is written has one element for a track, and would leave one of them out",
                        kept.name(),
                        other.name()
                    ),
                ));
            }
            let uid = kept.uid.clone();
            let mut objects = self.adm.objects.iter();
            let index = objects.position(|of| kept.object.is_some_and(|kept| ptr::eq(kept, of)));
            let mut found = false;
            self.chna.ids.retain(|id| {
                let on_it = id.track_index == number && !id.is_silent();
                let keep = !on_it || id.uid == uid && !found;
                found |= on_it && keep;
                keep
            });
            for (other, object) in self.adm.objects.iter_mut().enumerate() {
                if Some(other) != index {
                    object.track_uid_refs.retain(|of| *of != uid);
                }
            }
        }
        Ok(())
    }
}

/// What one entry of a file's `chna` puts on its track, as part of one `audioObject`.
struct Element<'a> {
    uid: &'a String,
    object: Option<&'a AudioObject>,
    format: &'a AudioChannelFormat,
    span: Span,
    /// Of an object, where it is and how loud while it sounds, its first place always.
    keyframes: Vec<Keyframe>,
    /// Of a speaker feed, what is [`heard`] of its gains.
    gains: Vec<(u64, f64)>,
}

impl Element<'_> {
    /// Whether nothing is ever heard of it. An object that is never told where it
    /// is has no keyframes, and is not.
    fn is_silent(&self) -> bool {
        let object = self.format.type_definition == TypeDefinition::Objects;
        self.span.start >= self.span.end
            || object && self.keyframes.iter().all(|k| k.gain == 0.0)
            || matches!(self.gains[..], [(_, 0.0)])
    }

    /// Whether it is the other, for all that is made of either: its importance too,
    /// which a fold weighs an object by and `convert` writes.
    fn says_what(&self, other: &Self) -> bool {
        let kind = self.format.type_definition;
        let speaker = |element: &Self| {
            let block = element.format.blocks.first()?;
            let label = block.speaker_label.clone()?;
            Some(master_name_for_label(&label).map_or(label, str::to_string))
        };
        let overall = |element: &Self| element.object.map_or(&[][..], |object| &object.overall);
        kind == other.format.type_definition
            && overall(self) == overall(other)
            && self.span == other.span
            && match kind {
                TypeDefinition::Objects => self.keyframes == other.keyframes,
                TypeDefinition::DirectSpeakers => {
                    speaker(self) == speaker(other) && self.gains == other.gains
                }
                _ => self.format.blocks == other.format.blocks,
            }
    }

    /// What a message calls it: as its `audioObject` is named, and the ID of that,
    /// since many are named alike, with its track UID, since one can have many.
    fn name(&self) -> String {
        let (name, id) = match self.object {
            Some(object) => (&object.name, &object.id),
            None => (&self.format.name, &self.format.id),
        };
        format!("`{name}` ({id}, {})", self.uid)
    }
}

/// [`keyframes_of`], with the width and the importance as the block has them:
/// `convert` writes those.
fn unclamped(format: &AudioChannelFormat, start: Option<Time>, rate: u32) -> Vec<Keyframe> {
    let mut keyframes = keyframes_of(format, start, rate);
    for (keyframe, placed) in keyframes.iter_mut().zip(format.placed(start, rate)) {
        keyframe.spread = placed.block.width.unwrap_or(0.0);
        keyframe.importance = f64::from(placed.block.importance.unwrap_or(10)) / 10.0;
    }
    keyframes
}

fn resolves_to_nothing(path: &Path, entry: &AudioId) -> Error {
    let (number, uid) = (entry.track_index, &entry.uid);
    Error::malformed(
        path,
        format!("track {number} references `{uid}`, which resolves to nothing"),
    )
}

/// An opened input: its description, its sample layout, and its frames.
///
/// Not an enum over the two containers. Everything below the header is the
/// same for both — see [`FrameSource`] — so the container is decided once, in
/// [`Source::open`], and nothing after it asks again.
pub struct Source {
    reader: Box<dyn FrameSource>,
    audio: Audio,
    described: Arc<Described>,
    format: PcmFormat,
    /// Every file the input is read from.
    files: Vec<PathBuf>,
    sounds: Sounds,
    /// Frames read.
    at: u64,
}

/// What the frames are read from.
#[derive(Clone)]
enum Audio {
    Caf(PathBuf),
    /// By the prefix of their names, so many files.
    Mono(PathBuf, usize),
    Wav(PathBuf),
}

impl Audio {
    fn open(&self) -> Result<Box<dyn FrameSource>> {
        Ok(match self {
            Self::Caf(path) => Box::new(CafReader::open(path)?),
            Self::Mono(prefix, waveforms) => Box::new(MonoSet::open(prefix, *waveforms)?),
            Self::Wav(path) => Box::new(WavReader::open(path)?),
        })
    }
}

impl Source {
    /// Open `path`; `mono_prefix`, for a master set, reads its waveforms from
    /// their own files instead of from the interleaved audio its header
    /// names.
    ///
    /// A speaker feed that a description has turned up, down or off is
    /// refused: see [`Source::open_with_feed_gains`].
    pub fn open(path: &Path, mono_prefix: Option<&Path>) -> Result<Self> {
        Self::opened(path, mono_prefix, false)
    }

    /// [`Source::open`] for a writer that puts the gains of the speaker feeds
    /// on their samples itself, by [`gains_of`]: what is read here is without
    /// them.
    pub fn open_with_feed_gains(path: &Path, mono_prefix: Option<&Path>) -> Result<Self> {
        Self::opened(path, mono_prefix, true)
    }

    fn opened(path: &Path, mono_prefix: Option<&Path>, feed_gains: bool) -> Result<Self> {
        if path.extension().and_then(|e| e.to_str()) == Some("atmos") {
            let set = MasterSet::open(path)?;
            let events = set.read_events(0)?;
            let mut files = vec![path.to_path_buf()];
            for components in &set.components {
                for component in [&components.metadata, &components.audio] {
                    files.extend(component.path().map(Path::to_path_buf));
                }
            }
            let audio =
                match mono_prefix {
                    Some(prefix) => {
                        // As many files as the header declares waveforms: the
                        // header is what says which is which.
                        let presentation = &set.config.presentations[0];
                        let waveforms = presentation
                            .bed_instances
                            .iter()
                            .map(|bed| bed.channels.len())
                            .sum::<usize>()
                            + presentation.objects.len();
                        files.extend((0..waveforms).map(|n| MonoSet::path(prefix, n)));
                        Audio::Mono(prefix.to_path_buf(), waveforms)
                    }
                    None => {
                        let audio = set.components[0].audio.path().ok_or_else(|| {
                            Error::MissingComponent {
                                referenced_by: path.to_path_buf(),
                                reference: set.config.presentations[0].audio.clone(),
                            }
                        })?;
                        Audio::Caf(audio.to_path_buf())
                    }
                };
            let reader = audio.open()?;
            let format = *reader.pcm_format();

            let projected = project::to_adm(
                path,
                &set.config,
                0,
                &events,
                format.channels,
                reader.frame_count(),
                format.sample_rate_hz(),
            )?;
            for note in &projected.notes {
                eprintln!("note: {note}");
            }

            Ok(Self {
                reader,
                audio,
                described: Arc::new(Described {
                    chna: projected.chna,
                    adm: projected.adm,
                    // The projection's times are at the audio's rate, whatever
                    // the metadata declares.
                    sample_rate: format.sample_rate_hz(),
                }),
                format,
                files,
                // A master set's elements last as long as it does.
                sounds: Sounds::default(),
                at: 0,
            })
        } else {
            if mono_prefix.is_some() {
                return Err(Error::unsupported(
                    path,
                    "--mono-prefix reads a master set's waveforms; a BW64 file carries its own",
                ));
            }
            let reader = WavReader::open(path)?;
            reader.check_whole()?;
            let description = bw64::read(path, &reader)?
                .ok_or_else(|| Error::malformed(path, "no ADM: this is a plain WAV"))?;
            if !feed_gains {
                description.adm().check_speaker_gains(path)?;
            }
            let format = reader.format().pcm;
            let mut described = Described {
                chna: description.chna,
                adm: description.parsed.adm,
                sample_rate: format.sample_rate_hz(),
            };
            let sounds = Sounds::of(path, &mut described, format.channels, reader.frame_count())?;
            Ok(Self {
                reader: Box::new(reader),
                audio: Audio::Wav(path.to_path_buf()),
                described: Arc::new(described),
                format,
                files: vec![path.to_path_buf()],
                sounds,
                at: 0,
            })
        }
    }

    /// Every file the input is read from: a master set's config and every
    /// component it resolved, its waveforms' files with a mono prefix, or
    /// the BW64 file. What an output must not be, since writing it would
    /// truncate what is still being read ([`hz_io::paths::aliases`]).
    pub fn files(&self) -> &[PathBuf] {
        &self.files
    }

    pub fn adm(&self) -> &Described {
        &self.described
    }

    pub fn channels(&self) -> usize {
        self.format.channels as usize
    }

    /// How the input's samples are laid out: what scales the integers
    /// [`Source::read`] hands back.
    pub fn pcm_format(&self) -> &PcmFormat {
        &self.format
    }

    pub fn sample_rate(&self) -> u32 {
        self.format.sample_rate_hz()
    }

    /// Frames the input holds, which is what a percentage needs a denominator
    /// for. Both containers state it in their header, so it is known before a
    /// sample is read rather than discovered at the end.
    pub fn frames(&self) -> u64 {
        self.reader.frame_count()
    }

    /// The frames that a channel is not silenced in, as its `audioObject` sounds.
    pub fn sounds(&self, channel: usize) -> Range<u64> {
        let mut spans = self.sounds.spans.iter();
        spans
            .find(|(of, _)| *of == channel)
            .map_or(0..self.frames(), |(_, span)| span.start..span.end)
    }

    /// The same input from its first frame, for what goes through a programme twice or
    /// beside itself: the audio is opened again, and the description is one for both.
    /// Audio that states another length or format than was found is refused; other
    /// samples of the same are not noticed.
    pub fn again(&self) -> Result<Self> {
        let reader = self.audio.open()?;
        let same = |a: &dyn FrameSource, b: &dyn FrameSource| {
            a.frame_count() == b.frame_count() && a.pcm_format() == b.pcm_format()
        };
        if !same(&*reader, &*self.reader) {
            return Err(Error::malformed(
                &self.files[0],
                "its audio has changed since it was opened",
            ));
        }
        Ok(Self {
            reader,
            audio: self.audio.clone(),
            described: self.described.clone(),
            format: self.format,
            files: self.files.clone(),
            sounds: self.sounds.clone(),
            at: 0,
        })
    }

    /// The next frames, as many as were read. What a channel holds while its
    /// `audioObject` does not sound is no part of the programme, and is read as
    /// silence.
    pub fn read(&mut self, into: &mut [i32]) -> Result<usize> {
        let got = self.reader.read_frames(into)?;
        let stride = self.channels();
        self.sounds
            .silence(&mut into[..got * stride], stride, self.at);
        self.at += got as u64;
        Ok(got)
    }

    /// Read up to `want` frames into `into`, as many reads as it takes: how
    /// many landed, fewer only at the end of the input.
    pub fn fill(&mut self, into: &mut [i32], want: usize) -> Result<usize> {
        let stride = self.channels();
        let mut got = 0;
        while got < want {
            let landed = self.read(&mut into[got * stride..want * stride])?;
            if landed == 0 {
                break;
            }
            got += landed;
        }
        Ok(got)
    }
}

/// The samples from `start` to before `end` that an `audioObject` sounds for,
/// none past the end of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    start: u64,
    end: u64,
}

/// When the channels of a file sound.
#[derive(Debug, Clone, Default)]
pub struct Sounds {
    /// The channels whose object does not sound all through, and when it does.
    spans: Vec<(usize, Span)>,
}

impl Sounds {
    /// Of a file of `channels` channels and `frames` frames, by its description.
    ///
    /// First each track is left one element, and refused where that would lose
    /// another: see [`Described`].
    pub fn of(path: &Path, described: &mut Described, channels: u32, frames: u64) -> Result<Self> {
        described.settle_tracks(path, channels, frames)?;
        let mut spans = Vec::new();
        for number in 1..=channels as u16 {
            let mut ids = described.chna.ids.iter();
            let Some(entry) = ids.find(|id| id.track_index == number && !id.is_silent()) else {
                continue;
            };
            let format = described.adm.channel_format_for_track(&entry.uid);
            if !format.is_some_and(is_made) {
                continue;
            }
            let object = described.adm.objects_of_track(&entry.uid).next();
            let span = span_of(object, described.sample_rate, frames);
            if span.start > 0 || span.end < frames {
                spans.push((usize::from(number - 1), span));
            }
        }
        Ok(Self { spans })
    }

    /// Silence what `block`, `stride` channels a frame and its first frame the
    /// sample `at` of the file, holds of a channel while its object does not
    /// sound.
    pub fn silence(&self, block: &mut [i32], stride: usize, at: u64) {
        let count = block.len() / stride;
        for (channel, span) in &self.spans {
            // The frames of these before it starts, and from its end on.
            let within = |sample: u64| sample.saturating_sub(at).min(count as u64) as usize;
            for frames in [0..within(span.start), within(span.end)..count] {
                for frame in frames {
                    block[frame * stride + channel] = 0;
                }
            }
        }
    }
}

/// Whether an `audioObject` that lasts so long can be one to the end of a file of
/// `frames`, its times cut short as they were written. Over 48 kHz a sample is less
/// than what they lose.
fn may_be_to_the_end(object: &AudioObject, duration: Time, frames: u64, rate: u32) -> bool {
    let nanos = |time: Time| u128::from(time.to_nanos());
    let said = object.start.map_or(0, nanos) + nanos(duration);
    let lost = object.start.map_or(0, Time::cut_short) + duration.cut_short();
    let lost = u128::from(lost);
    u128::from(frames) * 1_000_000_000 < (said + lost) * u128::from(rate)
}

/// Whether an element is made of it: of an object and of a speaker feed, and of
/// nothing else.
fn is_made(format: &AudioChannelFormat) -> bool {
    matches!(
        format.type_definition,
        TypeDefinition::Objects | TypeDefinition::DirectSpeakers
    )
}

/// When what is on a track of a file of `frames` sounds: as long as the
/// `audioObject` it belongs to, or always where there is none.
fn span_of(object: Option<&AudioObject>, rate: u32, frames: u64) -> Span {
    let Some(object) = object else {
        return Span {
            start: 0,
            end: frames,
        };
    };
    let start = Time::sum_to_samples(object.start, rate);
    let end = object.duration.map_or(frames, |duration| {
        let end = Time::sum_to_samples(object.start.into_iter().chain([duration]), rate);
        if end >= frames || may_be_to_the_end(object, duration, frames, rate) {
            frames
        } else {
            end
        }
    });
    Span {
        start: start.min(frames),
        end,
    }
}

/// One track of a description, resolved to the channel format that describes
/// it.
pub struct Track<'a> {
    pub number: u16,
    /// Where its `audioObject` starts, from which its blocks count.
    pub start: Option<Time>,
    /// Where its audio is in an interleaved frame.
    pub source_channel: usize,
    pub format: &'a AudioChannelFormat,
}

impl Track<'_> {
    /// The speaker this track names, for a `DirectSpeakers` format. Empty
    /// where the format states none, which is a label to refuse rather than to
    /// guess at.
    pub fn speaker_label(&self) -> &str {
        self.format
            .blocks
            .first()
            .and_then(|b| b.speaker_label.as_deref())
            .unwrap_or_default()
    }
}

/// The tracks of a description, in track order, each resolved to its channel
/// format.
///
/// A track with no `chna` entry, or a silent one, is not here: it carries no
/// audio and there is nothing to describe. A track whose entry names a uid
/// that resolves to nothing is an error rather than a gap — the description is
/// internally inconsistent and any element built from it would be a guess.
pub fn tracks<'a>(
    path: &Path,
    described: &'a Described,
    channels: usize,
) -> Result<Vec<Track<'a>>> {
    let mut out = Vec::with_capacity(channels);
    for number in 1..=channels as u16 {
        let Some(entry) = described
            .chna
            .ids
            .iter()
            .find(|id| id.track_index == number && !id.is_silent())
        else {
            continue;
        };
        let Some(format) = described.adm.channel_format_for_track(&entry.uid) else {
            return Err(resolves_to_nothing(path, entry));
        };
        out.push(Track {
            number,
            // The only one: a track is left one element as its file is opened.
            start: (described.adm.objects_of_track(&entry.uid))
                .next()
                .and_then(|object| object.start),
            source_channel: usize::from(number - 1),
            format,
        });
    }
    Ok(out)
}

/// The gains of a speaker feed, block after block: from a sample on, this
/// factor. Each holds until the next, as nothing moves a speaker feed from one
/// block to another; the first is that of what is before it too. Nothing where
/// all are 1.
pub fn gains_of(track: &Track, sample_rate: u32) -> Vec<(u64, f64)> {
    gains_from(track.format, track.start, sample_rate)
}

/// [`gains_of`] a feed whose `audioObject` starts at `start`.
fn gains_from(
    format: &AudioChannelFormat,
    start: Option<Time>,
    sample_rate: u32,
) -> Vec<(u64, f64)> {
    let blocks = format.in_order(sample_rate);
    let gain = |block: &AudioBlockFormat| block.gain.unwrap_or(1.0);
    if blocks.iter().all(|block| gain(block) == 1.0) {
        return Vec::new();
    }
    let from = |block: &AudioBlockFormat| {
        Time::sum_to_samples(start.into_iter().chain(block.rtime), sample_rate)
    };
    let gains = blocks.into_iter().map(|block| (from(block), gain(block)));
    gains.collect()
}

/// What is heard over `span` of the gains of a feed, however they are written: the one
/// it starts with, and each that another follows. Nothing where that is 1 all through.
fn heard(gains: Vec<(u64, f64)>, span: Span) -> Vec<(u64, f64)> {
    let mut heard: Vec<(u64, f64)> = Vec::new();
    for (from, gain) in gains {
        // The first is that of what is before it too.
        let from = match heard.is_empty() {
            true => span.start,
            false => from.max(span.start),
        };
        if from >= span.end {
            break;
        }
        // Of those at one sample, the last is heard.
        heard.pop_if(|&mut (at, _)| at == from);
        heard.push((from, gain));
    }
    heard.dedup_by_key(|&mut (_, gain)| gain);
    if let [(_, 1.0)] = heard[..] {
        heard.clear();
    }
    heard
}

/// The blocks of one channel format, as the panner's keyframes, their times
/// counted from `start`: those [`AudioChannelFormat::placed`] keeps.
///
/// # `width` is two different quantities
///
/// BS.2076 carries an object's extent as `width`, and what that number *is*
/// depends on the position beside it: for a Cartesian block it is a fraction
/// of the room, 0 to 1, and for a polar block it is an angle in degrees. The
/// panner takes the first of those. A master set's own `size` is also the
/// first of those, and [`hz_io::project`] carries one as the other, which is
/// right for every file this project writes.
///
/// It is not right for a polar ADM file from somewhere else, and there is no
/// conversion here that would be: turning an angular extent into a fraction of
/// a room is a rendering decision BS.2127 makes with three angles and a
/// distance, not with one number. So the width is **clamped** to the panner's
/// domain rather than converted — which bounds a 30° object to the widest
/// spread there is instead of handing the panner a 30 it has no meaning for —
/// and the case is named here rather than silently rendered.
pub fn keyframes_of(
    channel_format: &AudioChannelFormat,
    start: Option<Time>,
    sample_rate: u32,
) -> Vec<Keyframe> {
    let placed = channel_format.placed(start, sample_rate);
    let mut out = Vec::with_capacity(placed.len());
    for placed in placed {
        let block = placed.block;
        out.push(Keyframe {
            sample_pos: placed.start,
            position: placed.position.on_cube(),
            gain: block.gain.unwrap_or(1.0),
            ramp_samples: placed.ramp,
            spread: block.width.unwrap_or(0.0).clamp(0.0, 1.0),
            // The description carries importance as 0 to 10; the fold weighs
            // objects by it as a fraction. Absent is one, not zero: an object
            // nobody ranked is an object that matters.
            importance: block
                .importance
                .map_or(1.0, |rank| f64::from(rank) / 10.0)
                .clamp(0.0, 1.0),
            // How it is to be rendered, in the codes the payload writes. A
            // description from elsewhere carries none of this and every
            // object of it renders alike.
            mode: block.hints.map_or(Mode::default(), |hints| Mode {
                snap: hints.snap,
                zones: hints.zones.code(),
                elevation: hints.elevation,
                screen: hz_io::master::screen_codes(hints.screen_factor, hints.depth_factor),
            }),
        });
    }
    out
}

/// What a description is written for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reader {
    /// One that renders it, fading an object's gains across a block as
    /// [`crate::follow`] does: no block may take it far.
    Renderer,
    /// One that makes payloads of object metadata of it: no block may take
    /// longer than one of those can say.
    Encoder,
}

/// Draw one object's movements as the curves they were, in its description:
/// what [`crate::curve_parts`] does to a programme that is to be encoded, for
/// one that is to be written as a description again.
///
/// The long lines a curve is drawn with are cut to what `reader` makes of
/// them, and so are those of an object that came with them, whose curve was
/// drawn before; an update that is neither is the source's own.
///
/// The blocks are put in order, and count from `start`, that of their object. An
/// object with one that does not say where it is is left alone. The programme is
/// `frames` long.
pub fn curve_blocks(
    channel_format: &mut AudioChannelFormat,
    start: Option<Time>,
    sample_rate: u32,
    frames: u64,
    reader: Reader,
    redrawn: &mut Redrawn,
) {
    // As every reader of them takes them: see [`crate::path::Path::new`].
    let blocks = channel_format.in_order(sample_rate);
    channel_format.blocks = blocks.into_iter().cloned().collect();
    let mut keyframes = keyframes_of(channel_format, start, sample_rate);
    let source = keyframes.clone();
    let blocks = &channel_format.blocks;
    if blocks.iter().any(|block| block.position.is_none()) {
        redrawn.of += 1;
        return;
    }
    if !redrawn.curve(&mut keyframes, sample_rate) && !too_long(&keyframes) {
        return;
    }
    let keyframes = ended(&keyframes, frames);
    let keyframes = match reader {
        Reader::Renderer => ramps_by_step(&keyframes, &PAYLOAD_GRID, frames),
        Reader::Encoder => ramps_within(&keyframes, LONGEST, frames),
    };
    if keyframes == source {
        return;
    }
    let end = blocks.last().and_then(|last| {
        let times = start.into_iter().chain(last.rtime).chain([last.duration?]);
        Some(Time::sum_to_samples(times, sample_rate))
    });
    // A whole number of samples after the start comes to the sample meant, once
    // the two are added up and rounded.
    let before = Time::sum_to_samples(start, sample_rate);
    let since = |sample: u64| Time::at_sample(sample.saturating_sub(before), sample_rate);
    let placed = channel_format.placed(start, sample_rate);
    let prefix = blocks[0]
        .id
        .rsplit_once('_')
        .map_or(blocks[0].id.as_str(), |(prefix, _)| prefix)
        .to_string();
    let drawn = keyframes
        .iter()
        .enumerate()
        .map(|(index, keyframe)| {
            // The block in force there, and the very one where the update is
            // still the source's own.
            let after = source.partition_point(|k| k.sample_pos <= keyframe.sample_pos);
            let here = source.partition_point(|k| k.sample_pos < keyframe.sample_pos);
            let own = (here..after).find(|&i| source[i] == *keyframe);
            let mut block = placed[own.unwrap_or(after.saturating_sub(1))].block.clone();
            if own.is_none() {
                let [x, y, z] = keyframe.position;
                block.cartesian = Some(true);
                block.position = Some(Position::Cartesian { x, y, z });
                block.gain = Some(keyframe.gain);
                // Its size on the way there, of the room. A block that says none is left
                // so where it has none.
                if block.width.unwrap_or(0.0) != keyframe.spread {
                    block.width = Some(keyframe.spread);
                }
            }
            // Of all of them, the source's own too: in whole samples from the start
            // they are in the order, and as far apart, as the updates are.
            block.rtime = Some(since(keyframe.sample_pos));
            // One that states no jump takes as long as it lasts, which is until
            // the next update: a drawn one can come sooner than its own did.
            if own.is_none() || block.jump_position.is_none_or(|jump| !jump.flag) {
                block.jump_position = Some(JumpPosition {
                    flag: true,
                    interpolation_length: (keyframe.ramp_samples > 0)
                        .then(|| Time::at_sample(u64::from(keyframe.ramp_samples), sample_rate)),
                });
            }
            block.id = format!("{prefix}_{:08X}", index + 1);
            block.duration = keyframes
                .get(index + 1)
                .map(|next| next.sample_pos)
                .or(end)
                .map(|end| Time::at_sample(end.saturating_sub(keyframe.sample_pos), sample_rate));
            block
        })
        .collect();
    channel_format.blocks = drawn;
}

#[cfg(test)]
mod tests {
    use super::*;
    use hz_io::adm::model::Frequency;

    fn channel_format(blocks: Vec<AudioBlockFormat>) -> AudioChannelFormat {
        AudioChannelFormat {
            id: "AC_00031001".to_string(),
            name: "one object".to_string(),
            type_definition: TypeDefinition::Objects,
            frequency: Frequency {
                low_pass: None,
                high_pass: None,
            },
            blocks,
        }
    }

    fn block(importance: Option<i32>) -> AudioBlockFormat {
        AudioBlockFormat {
            position: Some(Position::Cartesian {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            }),
            importance,
            ..AudioBlockFormat::default()
        }
    }

    /// An update is at its sample of the audio, whatever rate the metadata
    /// declares, or none.
    #[test]
    fn a_master_moves_at_the_rate_of_its_audio() {
        use hz_io::container::caf::CafWriter;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-fixtures/hz-programme/source-rate");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("t.atmos");
        std::fs::write(
            &config,
            "version: 0.5.1\npresentations:\n  - type: home\n    simplified: false\n    \
             metadata: t.atmos.metadata\n    audio: t.atmos.audio\n    offset: 0.0\n    \
             bedInstances: []\n    objects:\n      - ID: 10\n",
        )
        .unwrap();
        for rate in [48_000, 44_100] {
            let layout = PcmFormat::master(f64::from(rate), 1);
            let mut audio = CafWriter::create(&dir.join("t.atmos.audio"), layout).unwrap();
            audio.write_frames(&[0; 4800]).unwrap();
            audio.finish().unwrap();
            for head in ["", "sampleRate: 48000\n", "sampleRate: 96000\n"] {
                let events = format!(
                    "{head}events:\n  - ID: 10\n    samplePos: 0\n    active: true\n    \
                     pos: [0, 1, 0]\n    rampLength: 0\n  - ID: 10\n    samplePos: 1920\n    \
                     active: true\n    pos: [1, 1, 0]\n    rampLength: 640\n"
                );
                std::fs::write(dir.join("t.atmos.metadata"), events).unwrap();
                let source = Source::open(&config, None).unwrap();
                let described = source.adm();
                let tracks = tracks(&config, described, 1).unwrap();
                let moves: Vec<_> =
                    keyframes_of(tracks[0].format, tracks[0].start, described.sample_rate)
                        .iter()
                        .map(|keyframe| (keyframe.sample_pos, keyframe.ramp_samples))
                        .collect();
                assert_eq!(moves, [(0, 0), (1920, 640)], "{rate}, {head}");
            }
        }
    }

    /// A description says which of its objects matter, and the fold weighs
    /// them by it. Dropping it on the floor here was one half of the two paths
    /// folding different scenes — see `hz_cluster::scene`.
    ///
    /// No master seen states anything but the top rank, so this changes no
    /// measured figure. It changes what the encoder would do with content
    /// that does.
    #[test]
    fn a_ranked_object_carries_its_rank() {
        let keyframes = keyframes_of(&channel_format(vec![block(Some(3))]), None, 48_000);
        assert_eq!(keyframes.len(), 1);
        assert!((keyframes[0].importance - 0.3).abs() < 1e-12);
    }

    /// And an object nobody ranked is an object that matters, not one that
    /// does not: absent has to read as one, or every object seen — none of
    /// which state it — would fold as though it were silent.
    #[test]
    fn an_unranked_object_matters() {
        let keyframes = keyframes_of(&channel_format(vec![block(None)]), None, 48_000);
        assert_eq!(keyframes[0].importance, 1.0);
    }

    /// Blocks out of order are put in order before a ramp too long is cut:
    /// no reader is handed one it cannot state, and the path is the same.
    #[test]
    fn a_long_ramp_out_of_order_is_cut_too() {
        let at = |sample: u64, x: f64, ramp: u64| AudioBlockFormat {
            id: "AB_00031001_00000001".into(),
            rtime: Some(Time::at_sample(sample, 48_000)),
            position: Some(Position::Cartesian { x, y: 0.0, z: 0.0 }),
            width: Some(x.abs()),
            jump_position: Some(JumpPosition {
                flag: true,
                interpolation_length: (ramp > 0).then(|| Time::at_sample(ramp, 48_000)),
            }),
            ..AudioBlockFormat::default()
        };
        let blocks = vec![at(30_000, 0.123, 9_000), at(0, -0.777, 0)];
        let mut format = channel_format(blocks);
        let before = crate::path::Path::new(&keyframes_of(&format, None, 48_000));
        let mut redrawn = Redrawn::default();
        curve_blocks(
            &mut format,
            None,
            48_000,
            48_000,
            Reader::Encoder,
            &mut redrawn,
        );
        let after = keyframes_of(&format, None, 48_000);
        assert_eq!((redrawn.movements, redrawn.of), (0, 1));
        // And that it is there.
        assert_eq!(after.len(), 1 + 5 + 1);
        assert!(after.is_sorted_by_key(|k| k.sample_pos));
        assert!(!too_long(&after));
        assert_eq!(after[0].spread, 0.777);
        assert!(after[5..].iter().all(|k| k.spread == 0.123));
        let after = crate::path::Path::new(&after);
        for t in (0..48_000).step_by(100) {
            let [a, b] = [&before, &after].map(|p| p.segment(t, &mut 0).at(t));
            let off = (a.position[0] - b.position[0]).abs() + (a.spread - b.spread).abs();
            assert!(off < 1e-9, "{t}: {a:?} against {b:?}");
        }
    }

    /// A ramp of 2³² samples and 5 more is not one of 5.
    #[test]
    fn a_ramp_too_long_to_count_is_the_longest_there_is() {
        let long = AudioBlockFormat {
            jump_position: Some(JumpPosition {
                flag: true,
                interpolation_length: Some(Time::at_sample((1 << 32) + 5, 48_000)),
            }),
            ..block(None)
        };
        let keyframes = keyframes_of(&channel_format(vec![long]), None, 48_000);
        assert_eq!(keyframes[0].ramp_samples, u32::MAX);
    }

    #[test]
    fn a_block_without_a_jump_is_moved_to_all_through() {
        let block = |start: u64, x: f64, jump: Option<(bool, u64)>| AudioBlockFormat {
            rtime: Some(Time::at_sample(start, 48_000)),
            duration: Some(Time::at_sample(1000, 48_000)),
            position: Some(Position::Cartesian { x, y: 0.0, z: 0.0 }),
            jump_position: jump.map(|(flag, length)| JumpPosition {
                flag,
                interpolation_length: (length > 0).then(|| Time::at_sample(length, 48_000)),
            }),
            ..AudioBlockFormat::default()
        };
        let ramps = |blocks: Vec<AudioBlockFormat>| -> Vec<u32> {
            keyframes_of(&channel_format(blocks), None, 48_000)
                .iter()
                .map(|k| k.ramp_samples)
                .collect()
        };
        let moving = vec![
            block(0, -1.0, None),
            block(1000, 0.0, None),
            block(2000, 1.0, Some((false, 7))),
            block(3000, -1.0, Some((true, 0))),
            block(4000, 1.0, Some((true, 7))),
        ];
        assert_eq!(ramps(moving), [0, 1000, 1000, 0, 7]);
        // A still one, cut in blocks, does not move through them.
        let still = vec![block(0, 0.5, None), block(1000, 0.5, None)];
        assert_eq!(ramps(still), [0, 0]);
        // One that grows does: from nothing to all of the room, but no further, as
        // the degrees of a polar block have it.
        let sized = |widths: [f64; 3]| {
            let mut blocks = [0, 1000, 2000].map(|start| block(start, 0.5, None));
            for (block, width) in blocks.iter_mut().zip(widths) {
                block.width = Some(width);
            }
            ramps(blocks.to_vec())
        };
        assert_eq!(sized([0.0, 20.0, 45.0]), [0, 1000, 0]);
        assert_eq!(sized([0.0, 0.5, 0.5]), [0, 1000, 0]);
        // After a gap it is there at once, be it of a sample.
        let after = |start| ramps(vec![block(0, 0.5, None), block(start, 1.0, None)]);
        assert_eq!((after(1000), after(1001)), (vec![0, 1000, 0], vec![0, 0]));
        // A length it states is kept, and one that does not end leaves no gap.
        let stated = vec![block(0, 0.5, None), block(5000, 1.0, Some((true, 7)))];
        assert_eq!(ramps(stated), [0, 7]);
        let mut endless = block(0, 0.5, None);
        endless.duration = None;
        assert_eq!(ramps(vec![endless, block(5000, 1.0, None)]), [0, 1000, 0]);
    }

    /// An object that is where a block puts it takes no time to get there: be the
    /// block before cut short by it, or the same place written another way.
    #[test]
    fn a_block_where_the_object_is_already_moves_nothing() {
        let ramps = |blocks: [(u64, u64, Position); 3]| -> Vec<(u64, u32)> {
            let blocks = blocks.map(|(start, length, position)| AudioBlockFormat {
                rtime: Some(Time::at_sample(start, 48_000)),
                duration: Some(Time::at_sample(length, 48_000)),
                position: Some(position),
                ..AudioBlockFormat::default()
            });
            let keyframes = keyframes_of(&channel_format(blocks.to_vec()), None, 48_000);
            let ramp = |k: &Keyframe| (k.sample_pos, k.ramp_samples);
            keyframes.iter().map(ramp).collect()
        };
        let at = |x| Position::Cartesian { x, y: 0.0, z: 0.0 };
        let cut = [
            (0, 1000, at(0.0)),
            (1000, 900, at(1.0)),
            (1500, 1000, at(1.0)),
        ];
        assert_eq!(ramps(cut), [(0, 0), (1000, 500), (1500, 0)]);
        let still = [(0, 1500, at(1.0)), (1000, 900, at(1.0)), (1500, 9, at(1.0))];
        assert_eq!(ramps(still), [(0, 0), (1000, 0), (1500, 0)]);
        for (elevation, azimuths) in [(90.0, [0.0, 90.0, -30.0]), (0.0, [180.0, -180.0, 180.0])] {
            let mut start = 0;
            let same = azimuths.map(|azimuth| {
                let distance = 1.0;
                let place = Position::Polar {
                    azimuth,
                    elevation,
                    distance,
                };
                start += 1000;
                (start - 1000, 1000, place)
            });
            assert_eq!(ramps(same), [(0, 0), (1000, 0), (2000, 0)]);
        }
    }

    /// The gains of a speaker feed are at the samples of its blocks, counted from
    /// the start of its object and in the order of their times.
    #[test]
    fn the_gains_of_a_speaker_feed_step_from_block_to_block() {
        let block = |start: u64, gain| AudioBlockFormat {
            rtime: Some(Time::at_sample(start, 48_000)),
            gain,
            ..AudioBlockFormat::default()
        };
        let gains = |blocks: Vec<AudioBlockFormat>| {
            let track = Track {
                number: 1,
                start: Some(Time::at_sample(100, 48_000)),
                source_channel: 0,
                format: &channel_format(blocks),
            };
            gains_of(&track, 48_000)
        };
        let blocks = vec![
            block(0, Some(2.0)),
            block(9007, None),
            block(3001, Some(0.0)),
        ];
        assert_eq!(gains(blocks), [(100, 2.0), (3101, 0.0), (9107, 1.0)]);
        assert_eq!(gains(vec![block(0, None), block(50, Some(1.0))]), []);
    }

    /// The blocks of an object count from its start.
    #[test]
    fn blocks_count_from_the_start_of_their_object() {
        let late = AudioBlockFormat {
            rtime: Some(Time::at_sample(700, 48_000)),
            ..block(None)
        };
        let format = channel_format(vec![block(None), late]);
        let times = |start| -> Vec<u64> {
            let keyframes = keyframes_of(&format, Some(Time::at_sample(start, 48_000)), 48_000);
            keyframes.iter().map(|k| k.sample_pos).collect()
        };
        assert_eq!(times(0), [0, 700]);
        assert_eq!(times(3000), [3000, 3700]);
        assert_eq!(times(u64::MAX), [u64::MAX; 2]);
        // Rounded once: 1601.6 samples after 1601.6.
        let film = Some(Time::Fractional {
            whole_seconds: 0,
            numerator: 1001,
            denominator: 30_000,
        });
        let block = AudioBlockFormat {
            rtime: film,
            ..block(None)
        };
        let keyframes = keyframes_of(&channel_format(vec![block]), film, 48_000);
        assert_eq!(keyframes[0].sample_pos, 3203);
    }

    /// Times that are cut short as they are written leave no gap between blocks
    /// that touch, and a gap is one if there is more of it than they can lose.
    #[test]
    fn a_gap_is_one_that_no_cut_time_can_leave() {
        let five = |nanos| Some(Time::Decimal { nanos, digits: 5 });
        let nanos = |nanos| Some(Time::from_nanos(nanos));
        let slides = |rate: u32, end: Option<Time>, start: Option<Time>| {
            let block = |rtime, duration, x| AudioBlockFormat {
                rtime,
                duration,
                position: Some(Position::Cartesian { x, y: 0.0, z: 0.0 }),
                ..AudioBlockFormat::default()
            };
            let second = Some(Time::at_sample(48_000, 48_000));
            let format = channel_format(vec![block(None, end, 0.0), block(start, second, 1.0)]);
            keyframes_of(&format, None, rate)[1].ramp_samples > 0
        };
        // 1.123 456 789 s, of which five digits: at 192 kHz a sample is 5.2 µs.
        let whole = nanos(1_123_456_789);
        for rate in [44_100, 48_000, 96_000, 192_000] {
            assert!(slides(rate, five(1_123_450_000), whole), "{rate}");
            assert!(slides(rate, whole, whole), "{rate}");
            assert!(!slides(rate, five(1_123_420_000), whole), "{rate}");
        }
        // Nine digits lose nothing to speak of, but can be on either side of half
        // a sample: 1/24 s is 1837.5 of them at 44.1 kHz.
        assert!(!slides(192_000, nanos(1_123_450_001), whole));
        assert!(slides(44_100, nanos(41_666_666), nanos(41_666_667)));
        // Nor do they if they end in noughts, and six lose up to a microsecond.
        let read = |text: &str| Time::parse(Path::new("a.wav"), text).ok();
        assert!(!slides(
            192_000,
            read("00:00:00.010000000"),
            read("00:00:00.010005208")
        ));
        assert!(slides(
            192_000,
            read("00:00:00.01000"),
            read("00:00:00.010005208")
        ));
        assert!(slides(
            44_100,
            read("00:00:00.124999"),
            read("00:00:00.125000")
        ));
        assert!(!slides(
            44_100,
            read("00:00:00.124900"),
            read("00:00:00.125000")
        ));
        // A fraction loses nothing.
        let at = |sample| Some(Time::at_sample(sample, 48_000));
        assert!(slides(48_000, at(48_000), at(48_000)));
        for start in [48_001, 48_002] {
            assert!(!slides(48_000, at(48_000), at(start)), "{start}");
        }
    }

    /// Five digits of a second are less than a sample short at 48 kHz, and up to
    /// two at 192.
    #[test]
    fn a_duration_cut_short_as_it_is_written_is_to_the_end_of_the_file() {
        let span_of_one = |start: Option<Time>, sample_rate: u32, frames: u64, duration: Time| {
            let object = AudioObject {
                start,
                duration: Some(duration),
                ..AudioObject::default()
            };
            span_of(Some(&object), sample_rate, frames)
        };
        let late = |start, rate, frames, duration| span_of_one(Some(start), rate, frames, duration);
        let span_from = |start, rate, frames, duration| {
            let span = span_of_one(start, rate, frames, duration);
            assert_eq!(span.start, 0);
            span.end
        };
        let end_of = |rate, frames, duration| span_from(None, rate, frames, duration);
        let five = |nanos| Time::Decimal { nanos, digits: 5 };
        let nanos = Time::from_nanos;
        assert_eq!(end_of(96_000, 96_013, five(1_000_130_000)), 96_013);
        assert_eq!(end_of(192_000, 192_023, five(1_000_110_000)), 192_023);
        // Shorter than that, or to the sample, is what it says.
        assert_eq!(end_of(192_000, 192_024, five(1_000_110_000)), 192_021);
        assert_eq!(end_of(48_000, 48_001, five(1_000_000_000)), 48_000);
        let exact = Time::at_sample(96_012, 96_000);
        assert_eq!(end_of(96_000, 96_013, exact), 96_012);
        assert_eq!(end_of(96_000, 96_000, exact), 96_000);
        // Nine digits are enough, and a start at 0 is no shorter than it says.
        assert_eq!(end_of(96_000, 16_000, nanos(166_656_250)), 15_999);
        // Of a sample more, five digits would be 1.00001.
        assert_eq!(end_of(96_000, 96_001, five(1_000_000_000)), 96_000);
        assert_eq!(end_of(96_000, 96_001, five(1_000_010_000)), 96_001);
        // A start and a duration of 1601.6 samples end at 3203.2.
        let film = Time::Fractional {
            whole_seconds: 0,
            numerator: 1001,
            denominator: 30_000,
        };
        assert_eq!(
            late(film, 48_000, 9600, film),
            Span {
                start: 1602,
                end: 3203
            }
        );
        let from_0 = span_from(Some(nanos(0)), 96_000, 96_013, exact);
        assert_eq!(from_0, 96_012);
    }

    /// A block without a position says how loud an object is before its first one.
    /// It is at its place by then: what ramps is the gain.
    #[test]
    fn a_gain_before_the_first_position_is_kept_there() {
        let early = |start: u64, gain: Option<f64>| AudioBlockFormat {
            rtime: Some(Time::at_sample(start, 48_000)),
            duration: Some(Time::at_sample(1000, 48_000)),
            gain,
            ..AudioBlockFormat::default()
        };
        let placed = |start, gain| AudioBlockFormat {
            position: block(None).position,
            ..early(start, gain)
        };
        let said = |blocks: Vec<AudioBlockFormat>| -> Vec<(u64, f64, u32)> {
            let keyframes = keyframes_of(&channel_format(blocks), None, 48_000);
            assert!(keyframes.iter().all(|k| k.position == [0.0, 1.0, 0.0]));
            let said = keyframes.iter();
            said.map(|k| (k.sample_pos, k.gain, k.ramp_samples))
                .collect()
        };
        let silent = vec![early(0, Some(0.0)), placed(1000, Some(1.0))];
        assert_eq!(
            said(silent),
            [(0, 0.0, 0), (1000, 1.0, 1000), (2000, 1.0, 0)]
        );
        // Loud again before it has a place, so that nothing is left to ramp.
        let back = vec![
            early(0, Some(0.0)),
            early(500, Some(1.0)),
            placed(1500, None),
        ];
        assert_eq!(said(back), [(0, 0.0, 0), (500, 1.0, 1000), (1500, 1.0, 0)]);
        // On again, at no gain stated: at a gain of 1. Before a gain, nothing.
        let on = |off| vec![early(0, off), early(500, None), placed(1500, Some(1.0))];
        assert_eq!(
            said(on(Some(0.0))),
            [(0, 0.0, 0), (500, 1.0, 1000), (1500, 1.0, 0)]
        );
        assert_eq!(said(on(None)), [(1500, 1.0, 0)]);
        // Nothing is said there, or nothing else than later.
        for gain in [None, Some(0.5)] {
            let blocks = vec![early(0, gain), placed(1000, Some(0.5))];
            assert_eq!(said(blocks), [(1000, 0.5, 0)]);
        }
        assert_eq!(said(vec![early(0, Some(0.0))]), []);
    }

    /// Which block comes before which is by their times, not by where they are
    /// in the document.
    #[test]
    fn a_ramp_out_of_order_is_the_one_in_order() {
        let block = |start: u64, x: f64| AudioBlockFormat {
            rtime: Some(Time::at_sample(start, 48_000)),
            duration: Some(Time::at_sample(1000, 48_000)),
            position: Some(Position::Cartesian { x, y: 0.0, z: 0.0 }),
            ..AudioBlockFormat::default()
        };
        let sorted = channel_format(vec![block(0, -1.0), block(1000, 0.0), block(2000, 0.0)]);
        let mixed = channel_format(vec![block(2000, 0.0), block(0, -1.0), block(1000, 0.0)]);
        let keyframes = keyframes_of(&sorted, None, 48_000);
        let ramps: Vec<u32> = keyframes.iter().map(|k| k.ramp_samples).collect();
        assert_eq!(ramps, [0, 1000, 0]);
        assert_eq!(keyframes_of(&mixed, None, 48_000), keyframes);
    }

    /// A block that states no jump takes as long as it lasts. Drawn again, it
    /// lasts until the next update, and still takes as long as it did.
    #[test]
    fn a_block_without_a_jump_keeps_its_ramp_when_others_are_drawn() {
        let block = |start: u64, duration: u64, x: f64| AudioBlockFormat {
            id: "AB_00031001_00000001".into(),
            rtime: Some(Time::at_sample(start, 48_000)),
            duration: Some(Time::at_sample(duration, 48_000)),
            position: Some(Position::Cartesian { x, y: 0.0, z: 0.0 }),
            ..AudioBlockFormat::default()
        };
        // One that lasts less than there is to the next, which is there at once,
        // one that lasts into the next, one that stands still, and one that is cut.
        let mut format = channel_format(vec![
            block(0, 1000, -0.7),
            block(1000, 500, 0.1),
            block(3000, 2000, 0.3),
            block(4000, 1000, 0.8),
            block(5000, 1000, 0.8),
            block(6000, 9000, -0.6),
        ]);
        let source = keyframes_of(&format, None, 48_000);
        let ramps: Vec<u32> = source.iter().map(|k| k.ramp_samples).collect();
        assert_eq!(ramps, [0, 500, 0, 0, 1000, 0, 9000, 0]);
        for reader in [Reader::Encoder, Reader::Renderer] {
            let mut drawn = format.clone();
            curve_blocks(
                &mut drawn,
                None,
                48_000,
                48_000,
                reader,
                &mut Redrawn::default(),
            );
            let after = keyframes_of(&drawn, None, 48_000);
            assert!(after.len() > source.len());
            let [a, b] = [&source, &after].map(|k| crate::path::Path::new(k));
            for t in 0..16_000 {
                let [a, b] = [&a, &b].map(|p| p.segment(t, &mut 0).at(t).position[0]);
                assert!((a - b).abs() < 1e-9, "{reader:?}, {t}: {a} against {b}");
            }
        }
        // One that does not say where it is leaves the object alone, though it
        // is heard at its first place.
        format.blocks[0].position = None;
        format.blocks[0].gain = Some(0.0);
        let before = format.clone();
        let reader = Reader::Encoder;
        curve_blocks(
            &mut format,
            None,
            48_000,
            48_000,
            reader,
            &mut Redrawn::default(),
        );
        assert_eq!(format, before);
    }

    /// A move is where it was once it is cut in parts, whatever part of a sample
    /// its object starts at: 1601.6 of them after 1601.6, for 3203.2.
    #[test]
    fn a_move_that_is_cut_stays_at_its_samples() {
        let film = |times: u64| {
            Some(Time::Fractional {
                whole_seconds: 0,
                numerator: 1001 * times,
                denominator: 30_000,
            })
        };
        let block = |rtime, duration, x| AudioBlockFormat {
            id: "AB_00031001_00000001".into(),
            rtime,
            duration,
            position: Some(Position::Cartesian { x, y: 0.0, z: 0.0 }),
            ..AudioBlockFormat::default()
        };
        let blocks = vec![block(None, film(1), -1.0), block(film(1), film(2), 1.0)];
        let mut format = channel_format(blocks);
        let source = keyframes_of(&format, film(1), 48_000);
        let said = |k: &Keyframe| (k.sample_pos, k.ramp_samples, k.position[0]);
        let expected = [(1602, 0, -1.0), (3203, 3203, 1.0), (6406, 0, 1.0)];
        assert!(source.iter().map(said).eq(expected));
        let (reader, redrawn) = (Reader::Encoder, &mut Redrawn::default());
        curve_blocks(&mut format, film(1), 48_000, 48_000, reader, redrawn);
        let cut = keyframes_of(&format, film(1), 48_000);
        let expected = [
            (1602, 0, -1.0),
            (3203, 1601, 2.0 * 1601.0 / 3203.0 - 1.0),
            (4804, 1602, 1.0),
            (6406, 0, 1.0),
        ];
        assert!(cut.iter().map(said).eq(expected), "{cut:?}");
    }

    /// Whatever the blocks it is read in, to the sample.
    #[test]
    fn a_channel_is_silent_while_its_object_does_not_sound() {
        let sounds = Sounds {
            spans: vec![
                (1, Span { start: 5, end: 12 }),
                (2, Span { start: 0, end: 0 }),
            ],
        };
        let expected: Vec<i32> = (0..20)
            .flat_map(|n| [1, i32::from((5..12).contains(&n)), 0])
            .collect();
        for size in [1, 3, 5, 7, 12, 20] {
            let mut samples = vec![1; 60];
            for (index, block) in samples.chunks_mut(size * 3).enumerate() {
                sounds.silence(block, 3, (index * size) as u64);
            }
            assert_eq!(samples, expected, "in blocks of {size}");
        }
    }
}
