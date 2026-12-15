//! A standalone IA sequence (IAMF §5): the descriptors, then one temporal
//! unit per frame.
//!
//! What is written is one codec config, the audio elements asked for, and
//! one mix presentation that plays them all at unity, with the loudness
//! measured on 7.1.4 and on the stereo pair every sub-mix has to state.
//!
//! A single channel-based element — a bed — is the simple profile, which
//! every decoder reads. Objects are IAMF v2.0: each one an element of its
//! own, one mono substream, positioned by a parameter the mix presentation
//! declares and parameter blocks animate (see [`crate::position`]); beside
//! them, a channel-based element for what cannot be an object, the LFE.
//! Those sequences are base-advanced (objects only), advanced-1 (up to
//! eighteen channels in all) or advanced-2 (up to twenty-eight), and the
//! sequence header says which.
//!
//! The loudness is a property of the whole programme and sits in a
//! descriptor at the head of the file, so it is written as a placeholder and
//! patched when the programme ends. The fields are fixed-width, so the patch
//! changes no length and nothing after it moves.
//!
//! The same sequence can be written into Matroska instead, as the one track
//! of an `.mka` ([`Writer::matroska`], see [`crate::matroska`]): the
//! descriptors become the track's codec private data and each temporal unit
//! a block.
//!
//! # Every unit a key frame
//!
//! An object's position blocks each last exactly one unit, and once a block
//! has placed an object every unit after it places it again — the caller
//! states the blocks, the writer checks them. So a decoder that joins the
//! sequence at any unit has every object where it belongs, and in Matroska
//! every block is a key frame. The unit that flushes a codec's delay, which
//! no caller pushes, carries the programme's last samples: it is placed by
//! the blocks the caller hands [`Writer::push_last`] for it — the path going
//! on past the last pushed unit — or, failing those, holds every object
//! where its last block left it.
//!
//! # A codec with a delay
//!
//! Opus hands each sample back a lookahead late, so its timeline is shifted:
//! the first unit trims that many samples off its start (the pre-skip), and
//! the programme's last samples come out only once the encoder has been fed
//! that much more — silence, in a unit of its own if the last one has no room
//! — trimmed off the end. The lossless codecs have no delay and the same
//! arithmetic gives them a trim at the end of a short last unit and nothing
//! else.

use crate::crew::Crew;
use crate::flac;
use crate::layout::{Layout, STEREO_SOUND_SYSTEM};
use crate::matroska;
use crate::obu::{ObuType, put_leb128, put_obu, q7_8};
#[cfg(feature = "opus")]
use crate::opus;
use crate::position::{self, Animation, PositionKind, Subblock};
use hz_matroska::Muxer;
use std::fmt;
use std::io::{self, Seek, SeekFrom, Write};

/// How the substreams are coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// Linear PCM, little-endian: no compression, nothing to get wrong.
    Lpcm,
    /// FLAC, lossless.
    Flac,
    /// Opus, lossy, at `bitrate` bits a second for each channel: a coupled
    /// pair is coded at twice it, the LFE at a quarter. Needs the `opus`
    /// feature; without it [`Writer::new`] refuses it.
    Opus { bitrate: u32 },
}

impl Codec {
    fn four_cc(self) -> &'static [u8; 4] {
        match self {
            Self::Lpcm => b"ipcm",
            Self::Flac => b"fLaC",
            Self::Opus { .. } => b"Opus",
        }
    }
}

/// The LFE's share of a channel's bitrate. It carries a band a few hundred
/// hertz wide; coded narrowband, a quarter is generous.
#[cfg(feature = "opus")]
const LFE_SHARE: u32 = 4;

/// Minimum rate per Opus substream, including LFE and coupled pairs.
#[cfg(feature = "opus")]
const MIN_SUBSTREAM_BITRATE: u32 = 12_000;

/// How a decoder playing to headphones renders the bed (IAMF §3.7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Headphones {
    /// Fold it to the stereo pair, as for two loudspeakers.
    Stereo,
    /// Hand it to the decoder's binaural renderer.
    Binaural,
}

/// One audio element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Element {
    /// Channels on a loudspeaker layout, one layer.
    Channels(Layout),
    /// One object: a mono substream, positioned by a parameter coded as
    /// `kind`, at `default` — ADM Cartesian — wherever no parameter block
    /// says otherwise.
    Object {
        kind: PositionKind,
        default: [f64; 3],
    },
}

impl Element {
    pub fn channels(&self) -> usize {
        match self {
            Self::Channels(layout) => layout.channels(),
            Self::Object { .. } => 1,
        }
    }

    fn substreams(&self) -> usize {
        match self {
            Self::Channels(layout) => layout.substreams(),
            Self::Object { .. } => 1,
        }
    }
}

/// A run of an object's positions: what one parameter block states.
#[derive(Debug, Clone, Copy)]
pub struct PositionBlock<'a> {
    /// Which element, an object, in the order of [`Config::elements`].
    pub element: usize,
    /// Its subblocks, in order: the block starts with the unit it is pushed
    /// with and lasts exactly as long — their durations sum to the frame.
    pub subblocks: &'a [Subblock],
}

/// One substream, as the writer codes it.
#[derive(Debug, Clone)]
pub(crate) struct Substream {
    /// Channels it carries, as indices into a pushed frame: one, or a
    /// coupled pair.
    pub(crate) channels: Vec<usize>,
    /// Coded narrowband by a lossy codec.
    #[cfg_attr(not(feature = "opus"), allow(dead_code))]
    lfe: bool,
}

/// What the mix presentation says beyond which elements it plays: labels, a
/// gain a listener may move, and a loudness anchored on part of the mix.
/// The default says none of it, which is what every sequence said before.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Presentation {
    /// Labels in one language — the mix's and every element's, since a mix
    /// presentation states as many for each element as for itself (IAMF
    /// §3.7, `count_label`). `None` writes no annotations at all.
    pub labels: Option<Labels>,
    /// Element gain offsets (IAMF v2.0, in the rendering config): the
    /// element, by its index in [`Config::elements`], and its offset.
    pub gain_offsets: Vec<(usize, GainOffset)>,
    /// What the loudness is anchored on beside the whole mix — see
    /// [`Writer::finish_anchored`]. `None` anchors nothing.
    pub anchor: Option<Anchor>,
}

/// One language's labels for a mix presentation.
#[derive(Debug, Clone, PartialEq)]
pub struct Labels {
    /// The language they are in, as a BCP 47 tag: `en-us`.
    pub language: String,
    /// The mix presentation's own.
    pub mix: String,
    /// One per element, in the order of [`Config::elements`].
    pub elements: Vec<String>,
}

/// An element gain offset (IAMF v2.0 `ElementGainOffsetConfig`), in
/// decibels, coded Q7.8.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GainOffset {
    /// `value_type`: one offset, applied.
    Value(f64),
    /// `range_type`: an offset applied by default, and the range a player
    /// may let a listener move it in. `min` and `max` are stated as they
    /// are given; libiamf's vector `test_000854` states −3 dB within −6 and
    /// 0 and reads them as the bounds themselves.
    Range { default: f64, min: f64, max: f64 },
}

/// What a loudness is anchored on (IAMF §3.7.7 `anchor_element`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    /// The dialogue, coded 1. (iamf-tools' proto numbers it 2, its own
    /// enumeration starting at an invalid 0; libiamf's vector `test_000062`
    /// carries the byte 1 for its `ANCHOR_TYPE_DIALOGUE`.)
    Dialogue,
}

impl Anchor {
    fn code(self) -> u8 {
        match self {
            Self::Dialogue => 1,
        }
    }
}

/// What the sequence is.
#[derive(Debug, Clone)]
pub struct Config {
    /// The audio elements, in the order a pushed frame's channels follow
    /// them: each element's channels in its own order.
    pub elements: Vec<Element>,
    pub codec: Codec,
    pub sample_rate: u32,
    /// Bits a sample, which the samples pushed are already at.
    pub bits: u32,
    /// `num_samples_per_frame`: samples a channel per temporal unit.
    pub frame: usize,
    pub headphones: Headphones,
    /// Labels, gain offsets and an anchored loudness, when the mix states
    /// any.
    pub presentation: Presentation,
}

/// The loudness of the programme on one layout, as the mix presentation
/// states it: BS.1770 integrated loudness in LKFS, and the sample and true
/// peaks in dBFS.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loudness {
    pub integrated: f64,
    pub digital_peak: f64,
    pub true_peak: f64,
}

/// A sequence that could not be written.
#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    /// A configuration IAMF, the profile or the codec cannot carry.
    Unsupported(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Unsupported(what) => write!(f, "{what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<flac::Unsupported> for Error {
    fn from(e: flac::Unsupported) -> Self {
        Self::Unsupported(e.0)
    }
}

#[cfg(feature = "libopus")]
impl From<opus::OpusError> for Error {
    fn from(e: opus::OpusError) -> Self {
        Self::Unsupported(e.to_string())
    }
}

/// The coder behind each codec, with whatever state it keeps.
pub(crate) enum Coder {
    Lpcm,
    Flac(flac::Encoder),
    #[cfg(feature = "opus")]
    Opus {
        /// One per substream: Opus is stateful.
        encoders: Vec<opus::StreamEncoder>,
        /// One substream's samples, interleaved and scaled to ±1.
        scratch: Vec<f32>,
    },
}

/// Identifiers. One of each, so any distinct values would do; these are
/// kept apart from each other so that a dump reads unambiguously.
const CODEC_CONFIG_ID: u64 = 0;
/// The first element's; the rest follow it.
const AUDIO_ELEMENT_ID: u64 = 1;
const MIX_PRESENTATION_ID: u64 = 2;
const OUTPUT_MIX_GAIN_ID: u64 = 101;
/// The first element's mix gain parameter. Each element has its own, above
/// the output's, so that no two parameter substreams share an id.
const ELEMENT_MIX_GAIN_ID: u64 = 1000;
/// The first object's position parameter, likewise.
const POSITION_ID: u64 = 2000;

/// The most elements and channels a v2.0 profile carries: advanced-1, then
/// advanced-2.
const ADVANCED_1: usize = 18;
const ADVANCED_2: usize = 28;

/// A `LoudnessInfo`'s three Q7.8 fields: integrated loudness, digital peak,
/// true peak.
const LOUDNESS_FIELDS: usize = 6;

/// `info_type` bits: a true peak, and an anchored loudness.
const TRUE_PEAK: u8 = 1;
const ANCHORED: u8 = 2;

/// Where the substreams are coded.
enum Coding {
    /// On the caller's thread, one after another.
    Here(Coder),
    /// On threads of their own, a share each: see [`Writer::with_threads`].
    Crew(Crew),
}

/// How the sequence is laid out in the output.
enum Framing {
    /// A standalone IA sequence: the descriptors, then every unit opened by
    /// a temporal delimiter.
    Standalone,
    /// The one track of a Matroska file.
    Matroska(Muxer),
}

/// Prefix OBUs and trim fields live until the group's packets return.
/// Store already serialised positions so no input borrows cross a push.
#[derive(Default)]
struct Pending {
    prefix: Vec<u8>,
    start: usize,
    end: usize,
}

/// Writes one IA sequence to `out`.
pub struct Writer<W: Write + Seek> {
    out: W,
    framing: Framing,
    config: Config,
    substreams: Vec<Substream>,
    width: usize,
    coding: Coding,
    /// Samples a channel the codec's output lags its input by.
    delay: usize,
    /// Where, in `out`, each layout's loudness fields start: stereo, then
    /// the element's own layout.
    loudness_at: [u64; 2],
    /// One channel of the unit being written, deinterleaved.
    channels: Vec<Vec<i32>>,
    unit: Vec<u8>,
    payload: Vec<u8>,
    /// Where each element's blocks last left it — the end of the last
    /// subblock of its last block — or `None` for an element no block has
    /// placed: a channel element, or an object standing at its default.
    placed: Vec<Option<[f64; 3]>>,
    /// One flag an element, for checking a unit's blocks.
    seen: Vec<bool>,
    units: u64,
    written: u64,
    pending: Vec<Pending>,
    /// Samples the last unit trims off its end.
    end_trim: usize,
    /// Whether the substreams are closed: a unit trimmed at its end has
    /// been written, and nothing may follow it.
    ended: bool,
}

impl<W: Write + Seek> Writer<W> {
    /// Check `config` and write the descriptors: a standalone IA sequence.
    pub fn new(out: W, config: Config) -> Result<Self, Error> {
        Self::open_with(config, None, || Ok(out))
    }

    /// Check `config` and start a Matroska file whose one track, `A_IAMF`,
    /// is the sequence; `writing_app` names what wrote it.
    pub fn matroska(out: W, config: Config, writing_app: &str) -> Result<Self, Error> {
        Self::open_with(config, Some(writing_app), || Ok(out))
    }

    /// Validate the layout and initialise all encoders before opening the
    /// output. Pass the writing application for Matroska or None for IAMF.
    /// A rejected configuration never calls `create`.
    pub fn open_with(
        config: Config,
        matroska: Option<&str>,
        create: impl FnOnce() -> io::Result<W>,
    ) -> Result<Self, Error> {
        let profile = profile(
            &config.elements,
            !config.presentation.gain_offsets.is_empty(),
        )?;
        let substreams = substreams(&config.elements);
        if substreams.len() > 1 << 16 {
            return Err(Error::Unsupported("that many substreams".into()));
        }
        if config.frame == 0 {
            return Err(Error::Unsupported("an empty frame".into()));
        }
        let coder = match config.codec {
            Codec::Lpcm => {
                if ![16, 24, 32].contains(&config.bits) {
                    return Err(Error::Unsupported(format!(
                        "{}-bit LPCM; IAMF takes 16, 24 or 32",
                        config.bits
                    )));
                }
                if ![16_000, 32_000, 44_100, 48_000, 96_000].contains(&config.sample_rate) {
                    return Err(Error::Unsupported(format!(
                        "{} Hz LPCM; IAMF takes 16, 32, 44.1, 48 or 96 kHz",
                        config.sample_rate
                    )));
                }
                Coder::Lpcm
            }
            Codec::Flac => Coder::Flac(flac::Encoder::new(
                config.sample_rate,
                config.bits,
                config.frame,
            )?),
            Codec::Opus { bitrate } => opus_coder(&config, &substreams, bitrate)?,
        };
        let delay = match &coder {
            #[cfg(feature = "opus")]
            Coder::Opus { encoders, .. } => encoders[0].lookahead(),
            _ => 0,
        };
        if delay >= config.frame {
            return Err(Error::Unsupported(format!(
                "{}-sample frames under a codec delay of {delay}; a frame has to be longer than \
                 the samples its first one trims",
                config.frame
            )));
        }

        let (descriptors, offsets) = descriptors(&config, profile, &coder, delay);
        let mut out = create()?;
        let (framing, start) = match matroska {
            None => {
                let start = out.stream_position()?;
                out.write_all(&descriptors)?;
                (Framing::Standalone, start)
            }
            Some(writing_app) => {
                let track = matroska::Track {
                    descriptors: &descriptors,
                    sample_rate: config.sample_rate,
                    frame: config.frame,
                    trimmed: delay,
                    roll_units: roll_units(&coder, config.frame),
                    bits: (!matches!(config.codec, Codec::Opus { .. })).then_some(config.bits),
                    writing_app,
                };
                let (muxer, start) = matroska::start(&mut out, &track)?;
                (Framing::Matroska(muxer), start)
            }
        };
        let width = config.elements.iter().map(Element::channels).sum();
        let elements = config.elements.len();
        Ok(Self {
            channels: vec![vec![0; config.frame]; width],
            out,
            framing,
            config,
            substreams,
            width,
            coding: Coding::Here(coder),
            delay,
            loudness_at: offsets.map(|at| start + at as u64),
            unit: Vec::new(),
            payload: Vec::new(),
            placed: vec![None; elements],
            seen: vec![false; elements],
            units: 0,
            written: 0,
            pending: Vec::new(),
            end_trim: 0,
            ended: false,
        })
    }

    /// Code each unit's substreams on up to `threads` threads of their own,
    /// a share of them each, every unit written once all its shares are
    /// back: the same bytes as on the caller's thread, since each substream
    /// is coded by the same calls in the same order and its frames are laid
    /// out where they always are. A push still returns once its unit is
    /// written, and fails where it would have.
    ///
    /// The coding stays on the caller's thread with `threads` under two, for
    /// a sequence of one substream, for LPCM — copying samples is no work to
    /// share — and where a thread cannot be started. There are never more
    /// threads than substreams.
    ///
    /// A push that fails leaves the writer spent, threads or not: push
    /// nothing more, and do not finish it. On one thread the substreams after
    /// the one that failed have not coded that unit; on threads, those of the
    /// other shares have, so a stateful codec's state differs from there on.
    pub fn with_threads(self, threads: usize) -> Self {
        self.with_opus_batch(threads, 1)
    }

    /// Like [Self::with_threads], but optionally buffer up to two groups of
    /// units for offline encoding, FLAC's as well as Opus's. Pass 1 for
    /// synchronous pushes. LPCM and single-threaded encoding stay
    /// synchronous.
    ///
    /// For larger groups, a push may return before its unit is written.
    /// Errors surface in output order on a later push, drain or finish.
    /// Call [Self::drain] before reporting an upstream error. A writer
    /// that returned an error is spent. Dropping it discards pending units.
    ///
    /// Unlike [Self::with_threads], this can start more threads than there
    /// are substreams, though never more than `threads`: with groups of two
    /// units or more, the threads `threads` counts past one a substream each
    /// analyse the next frame for one substream's
    /// native Opus encoder while its own thread codes the current one
    /// (`hz_opus::Encoder::with_helper`), a coupled pair's first. The
    /// packets are the same.
    ///
    /// # Panics
    /// Panics if `batch` is outside 1..=16.
    pub fn with_opus_batch(self, threads: usize, batch: usize) -> Self {
        self.with_batch(threads, batch, false)
    }

    /// Like [Self::with_opus_batch] for a rendered presentation. On a
    /// supported host a single 7.1.4 element can share Opus analysis across
    /// its seven substreams. Object exports use [Self::with_opus_batch]
    /// even when the input ends up contributing no objects.
    pub fn with_rendered_opus_batch(self, threads: usize, batch: usize) -> Self {
        self.with_batch(threads, batch, true)
    }

    fn with_batch(mut self, threads: usize, batch: usize, rendered: bool) -> Self {
        assert!((1..=16).contains(&batch));
        let hands = threads.min(self.substreams.len());
        let coding = std::mem::replace(&mut self.coding, Coding::Here(Coder::Lpcm));
        self.coding = match coding {
            Coding::Here(coder) if hands > 1 && !matches!(coder, Coder::Lpcm) => {
                match Crew::start(
                    coder,
                    &self.substreams,
                    hands,
                    &self.config,
                    rendered && self.units == 0,
                    batch,
                    threads - hands,
                ) {
                    Ok(crew) => {
                        if batch > 1 {
                            self.pending.resize_with(2 * batch, Pending::default);
                        }
                        Coding::Crew(crew)
                    }
                    Err(coder) => Coding::Here(*coder),
                }
            }
            coding => coding,
        };
        self
    }

    /// Whether the substreams are coded on threads of their own.
    pub fn threaded(&self) -> bool {
        matches!(self.coding, Coding::Crew(_))
    }

    /// Samples a channel each push takes.
    pub fn frame(&self) -> usize {
        self.config.frame
    }

    /// Temporal units accepted so far, including buffered units.
    pub fn units(&self) -> u64 {
        self.units
    }

    /// Samples a channel the codec's output lags what was pushed: the
    /// pre-skip. A sample pushed at `t` is at `t + delay` on the sequence's
    /// timeline, which is the timeline parameter blocks count on.
    pub fn delay(&self) -> usize {
        self.delay
    }

    /// Write one temporal unit from `interleaved` frames — the elements'
    /// channels in order, each sample already at the configured depth — with
    /// the position blocks that place its objects: one for each object a
    /// block has ever placed, each lasting the unit (see the module note).
    ///
    /// A full frame unless it is the last: a short one is padded with
    /// silence and the padding trimmed at the end, which closes the
    /// substreams — nothing may follow it. A unit a codec's delay has to be
    /// flushed after is placed as [`Writer::push_last`] says with no blocks.
    pub fn push(&mut self, interleaved: &[i32], blocks: &[PositionBlock]) -> io::Result<()> {
        self.write(interleaved, blocks, None)
    }

    /// [`Writer::push`] for the programme's last unit, full or short. `after`
    /// places the objects over the unit that follows it on the sequence's
    /// timeline, for the unit that flushes a codec's delay when the padding
    /// has no room for it: that unit carries the programme's last `delay`
    /// samples, where an object may still be moving, so the path goes on
    /// there rather than stopping where the last pushed unit left it. An
    /// object a block has placed and `after` does not is held where its
    /// last block left it. Nothing may follow.
    pub fn push_last(
        &mut self,
        interleaved: &[i32],
        blocks: &[PositionBlock],
        after: &[PositionBlock],
    ) -> io::Result<()> {
        self.write(interleaved, blocks, Some(after))
    }

    fn write(
        &mut self,
        interleaved: &[i32],
        blocks: &[PositionBlock],
        after: Option<&[PositionBlock]>,
    ) -> io::Result<()> {
        let width = self.width;
        for block in blocks {
            assert!(
                matches!(
                    self.config.elements.get(block.element),
                    Some(Element::Object { .. })
                ),
                "element {} has no position to animate",
                block.element
            );
        }
        let frame = self.config.frame;
        assert!(
            !self.ended,
            "a short frame ends the sequence; nothing follows it"
        );
        assert_eq!(interleaved.len() % width, 0, "whole frames only");
        let frames = interleaved.len() / width;
        assert!(
            (1..=frame).contains(&frames),
            "a unit is one to {frame} frames"
        );

        for (c, channel) in self.channels.iter_mut().enumerate() {
            for (out, chunk) in channel.iter_mut().zip(interleaved.chunks_exact(width)) {
                *out = chunk[c];
            }
            channel[frames..].fill(0);
        }
        let start = if self.units == 0 { self.delay } else { 0 };
        let pad = frame - frames;
        if pad == 0 {
            self.write_unit(start, 0, blocks)?;
            if let Some(after) = after {
                // The programme ends on a whole unit: the codec's delay is
                // flushed in a unit of its own.
                if self.delay > 0 {
                    self.write_flush_unit(frame - self.delay, after)?;
                }
                self.ended = true;
            }
            return Ok(());
        }
        // The programme ends here. What is still inside the codec has to
        // come out too, in this unit if the padding has room for it.
        if pad >= self.delay {
            self.write_unit(start, pad - self.delay, blocks)?;
        } else {
            self.write_unit(start, 0, blocks)?;
            self.write_flush_unit(frame - (self.delay - pad), after.unwrap_or(&[]))?;
        }
        self.ended = true;
        Ok(())
    }

    /// A unit of silence, trimmed by `end` at its end: what flushes a
    /// codec's delay out after the programme, carrying its last `delay`
    /// samples. The objects are placed by `after`; one `after` leaves out
    /// stays where its last block left it — a unit no block covers would put
    /// it at its default.
    fn write_flush_unit(&mut self, end: usize, after: &[PositionBlock]) -> io::Result<()> {
        for channel in &mut self.channels {
            channel.fill(0);
        }
        let frame = self.config.frame as u32;
        let held: Vec<(usize, Subblock)> = self
            .placed
            .iter()
            .enumerate()
            .filter_map(|(element, at)| {
                let given = after.iter().any(|block| block.element == element);
                at.filter(|_| !given).map(|at| {
                    let step = Subblock {
                        duration: frame,
                        animation: Animation::Step(at),
                    };
                    (element, step)
                })
            })
            .collect();
        let mut blocks: Vec<PositionBlock> = after.to_vec();
        blocks.extend(held.iter().map(|(element, step)| PositionBlock {
            element: *element,
            subblocks: std::slice::from_ref(step),
        }));
        self.write_unit(0, end, &blocks)
    }

    /// Code the channels as one unit, trimming `start` samples off its start
    /// and `end` off its end.
    fn write_unit(&mut self, start: usize, end: usize, blocks: &[PositionBlock]) -> io::Result<()> {
        let frame = self.config.frame;
        // Every unit places every object a block has ever placed, once, for
        // exactly the unit: see the module note.
        self.seen.fill(false);
        for block in blocks {
            assert!(
                !self.seen[block.element],
                "element {} is placed twice in one unit",
                block.element
            );
            self.seen[block.element] = true;
            let lasts: u64 = block.subblocks.iter().map(|s| u64::from(s.duration)).sum();
            assert_eq!(
                lasts, frame as u64,
                "element {}'s block lasts {lasts} samples in a unit of {frame}",
                block.element
            );
        }
        for (element, (placed, seen)) in self.placed.iter().zip(&self.seen).enumerate() {
            assert!(
                placed.is_none() || *seen,
                "element {element} was placed by a block, and this unit has none for it"
            );
        }
        for block in blocks {
            let last = block.subblocks.last().expect("a block has a subblock");
            self.placed[block.element] = Some(match last.animation {
                Animation::Step(at) | Animation::Linear(_, at) => at,
            });
        }
        self.unit.clear();
        // A temporal delimiter opens every unit, which lets a reader find the
        // unit boundaries without knowing how many substreams there are. In
        // Matroska the block is the boundary, and the delimiter is left out.
        if let Framing::Standalone = self.framing {
            put_obu(&mut self.unit, ObuType::TemporalDelimiter, None, &[]);
        }
        // The parameter blocks start where the unit does, and come before
        // its audio (IAMF §5.1.2: in order of their implied timestamps).
        for block in blocks {
            let Element::Object { kind, .. } = self.config.elements[block.element] else {
                unreachable!("checked in push");
            };
            self.payload.clear();
            position::put_block(
                &mut self.payload,
                kind,
                POSITION_ID + block.element as u64,
                block.subblocks,
            );
            put_obu(&mut self.unit, ObuType::ParameterBlock, None, &self.payload);
        }
        let ready = match &mut self.coding {
            Coding::Crew(crew) => crew.code(&self.channels, self.units, &self.substreams),
            Coding::Here(_) => 1,
        };
        if self.pending.is_empty() {
            self.emit(0, start, end)?;
        } else {
            debug_assert!(self.units - self.written < self.pending.len() as u64);
            let slot = (self.units % self.pending.len() as u64) as usize;
            let pending = &mut self.pending[slot];
            std::mem::swap(&mut self.unit, &mut pending.prefix);
            pending.start = start;
            pending.end = end;
        }
        self.units += 1;
        if end > 0 {
            self.end_trim = end;
            self.ended = true;
        }
        if !self.pending.is_empty() {
            self.emit_group(ready)?;
        }
        Ok(())
    }

    /// Write every accepted unit without inserting a codec flush or
    /// closing the sequence. A subsequent push starts a fresh group.
    pub fn drain(&mut self) -> io::Result<()> {
        while self.written < self.units {
            let Coding::Crew(crew) = &mut self.coding else {
                unreachable!()
            };
            let ready = crew.advance();
            self.emit_group(ready)?;
        }
        Ok(())
    }

    fn emit_group(&mut self, count: usize) -> io::Result<()> {
        for frame in 0..count {
            let slot = (self.written % self.pending.len() as u64) as usize;
            let pending = &mut self.pending[slot];
            std::mem::swap(&mut self.unit, &mut pending.prefix);
            let (start, end) = (pending.start, pending.end);
            self.emit(frame, start, end)?;
        }
        Ok(())
    }

    fn emit(&mut self, frame: usize, start: usize, end: usize) -> io::Result<()> {
        let trim = (start > 0 || end > 0).then_some((end as u32, start as u32));
        for (substream, coded) in self.substreams.iter().enumerate() {
            self.payload.clear();
            // Past the eighteen ids a frame's type can carry, the id leads
            // the payload.
            if substream > 17 {
                put_leb128(&mut self.payload, substream as u64);
            }
            match &mut self.coding {
                Coding::Here(coder) => {
                    let (slices, count) = carried(&self.channels, &coded.channels);
                    code(
                        coder,
                        substream,
                        &slices[..count],
                        self.written,
                        self.config.bits,
                        &mut self.payload,
                    )?;
                }
                Coding::Crew(crew) => self
                    .payload
                    .extend_from_slice(crew.coded(frame, substream)?),
            }
            let kind = if substream > 17 {
                ObuType::AudioFrame
            } else {
                ObuType::AudioFrameId(substream as u8)
            };
            put_obu(&mut self.unit, kind, trim, &self.payload);
        }
        match &mut self.framing {
            Framing::Standalone => self.out.write_all(&self.unit)?,
            Framing::Matroska(muxer) => {
                muxer.block(&mut self.out, self.written, &self.unit, end)?
            }
        }
        self.written += 1;
        Ok(())
    }

    /// State the programme's loudness — on the stereo pair, then on the
    /// element's own layout — and hand back the output.
    pub fn finish(self, loudness: [Loudness; 2]) -> io::Result<W> {
        self.finish_anchored(loudness, None)
    }

    /// As [`Writer::finish`], with the integrated loudness of what the
    /// presentation's [`Anchor`] names, on the stereo pair and on the
    /// element's own layout, in LKFS. A sequence configured with an anchor
    /// and finished without one states the lowest loudness the field holds.
    pub fn finish_anchored(
        mut self,
        loudness: [Loudness; 2],
        anchored: Option<[f64; 2]>,
    ) -> io::Result<W> {
        // A programme that ended on a whole unit pushed without
        // [`Writer::push_last`] still has the codec's delay to flush.
        if !self.ended && self.units > 0 && self.delay > 0 {
            self.write_flush_unit(self.config.frame - self.delay, &[])?;
        }
        self.drain()?;
        if let Framing::Matroska(muxer) = &mut self.framing {
            let coded = self.units * self.config.frame as u64;
            let presented = coded.saturating_sub((self.delay + self.end_trim) as u64);
            muxer.finish(&mut self.out, presented)?;
        }
        let end = self.out.stream_position()?;
        let anchor = self.config.presentation.anchor;
        for (index, (at, loudness)) in self.loudness_at.iter().zip(loudness).enumerate() {
            let mut fields = [0u8; LOUDNESS_FIELDS];
            for (slot, db) in fields.chunks_exact_mut(2).zip([
                loudness.integrated,
                loudness.digital_peak,
                loudness.true_peak,
            ]) {
                slot.copy_from_slice(&q7_8(db).to_be_bytes());
            }
            self.out.seek(SeekFrom::Start(*at))?;
            self.out.write_all(&fields)?;
            if let Some(anchor) = anchor {
                // num_anchored_loudness and the anchor are stated already;
                // after them, the loudness.
                let db = anchored.map_or(f64::NEG_INFINITY, |both| both[index]);
                let mut tail = [1u8, anchor.code(), 0, 0];
                tail[2..].copy_from_slice(&q7_8(db).to_be_bytes());
                self.out.write_all(&tail)?;
            }
        }
        self.out.seek(SeekFrom::Start(end))?;
        self.out.flush()?;
        Ok(self.out)
    }
}

/// A substream's channels out of a unit's, as slices: one, or a coupled
/// pair, and how many.
pub(crate) fn carried<'a>(channels: &'a [Vec<i32>], indices: &[usize]) -> ([&'a [i32]; 2], usize) {
    assert!(
        matches!(indices.len(), 1 | 2),
        "a substream carries one channel or a pair"
    );
    let second = indices.get(1).map_or(&[][..], |&c| channels[c].as_slice());
    ([channels[indices[0]].as_slice(), second], indices.len())
}

/// Prepare a whole mono or coupled frame at once. The channel count
/// stays fixed, and each iterator gives the exact output length.
#[cfg(feature = "opus")]
pub(crate) fn opus_samples(scratch: &mut Vec<f32>, carried: &[&[i32]], bits: u32) {
    let scale = 1.0 / f64::from(1u32 << (bits - 1));
    let convert = |&x: &i32| (f64::from(x) * scale) as f32;
    scratch.clear();
    match carried {
        [mono] => scratch.extend(mono.iter().map(convert)),
        [left, right] => {
            assert_eq!(left.len(), right.len());
            scratch.extend(
                left.iter()
                    .zip(*right)
                    .flat_map(|(l, r)| [convert(l), convert(r)]),
            );
        }
        _ => unreachable!("a substream carries one channel or a pair"),
    }
}

/// Append a mono or coupled frame with a fixed number of bytes per sample.
fn lpcm_samples<const N: usize>(
    out: &mut Vec<u8>,
    carried: &[&[i32]],
    bytes: impl Fn(i32) -> [u8; N],
) {
    match carried {
        [mono] => out.extend(mono.iter().flat_map(|&x| bytes(x))),
        [left, right] => {
            assert_eq!(left.len(), right.len());
            out.extend(
                left.iter()
                    .zip(*right)
                    .flat_map(|(&l, &r)| [bytes(l), bytes(r)])
                    .flatten(),
            );
        }
        _ => unreachable!("a substream carries one channel or a pair"),
    }
}

/// Code one substream's frame, `number`, appending it to `out`. `carried`
/// is its channels, a frame each; `index` is its encoder among `coder`'s
/// for a codec that keeps one a substream.
#[cfg_attr(not(feature = "opus"), allow(unused_variables))]
pub(crate) fn code(
    coder: &mut Coder,
    index: usize,
    carried: &[&[i32]],
    number: u64,
    bits: u32,
    out: &mut Vec<u8>,
) -> io::Result<()> {
    match coder {
        Coder::Lpcm => match bits {
            16 => lpcm_samples(out, carried, |x| (x as i16).to_le_bytes()),
            24 => lpcm_samples(out, carried, |x| {
                let [a, b, c, _] = x.to_le_bytes();
                [a, b, c]
            }),
            32 => lpcm_samples(out, carried, i32::to_le_bytes),
            _ => unreachable!("LPCM depth checked when opening the stream"),
        },
        Coder::Flac(encoder) => out.extend_from_slice(encoder.encode(number, carried)),
        #[cfg(feature = "opus")]
        Coder::Opus { encoders, scratch } => {
            opus_samples(scratch, carried, bits);
            let packet = encoders[index].encode(scratch)?;
            out.extend_from_slice(packet);
        }
    }
    Ok(())
}

/// Units a decoder has to decode before a seek point to be right at it:
/// minus the codec config's `audio_roll_distance`.
#[cfg_attr(not(feature = "opus"), allow(unused_variables))]
fn roll_units(coder: &Coder, frame: usize) -> usize {
    match coder {
        #[cfg(feature = "opus")]
        Coder::Opus { .. } => usize::from(opus::roll_distance(frame).unsigned_abs()),
        _ => 0,
    }
}

/// An encoder per substream, at the rate each one's channels earn.
#[cfg(feature = "opus")]
fn opus_coder(config: &Config, substreams: &[Substream], bitrate: u32) -> Result<Coder, Error> {
    if config.sample_rate != opus::SAMPLE_RATE {
        return Err(Error::Unsupported(format!(
            "{} Hz into Opus; IAMF runs Opus at 48 kHz and this does not resample",
            config.sample_rate
        )));
    }
    if !matches!(config.frame, 480 | 960 | 1920 | 2880) {
        return Err(Error::Unsupported(format!(
            "{}-sample Opus frames; IAMF needs 480, 960, 1920 or 2880 samples to cover the pre-skip",
            config.frame
        )));
    }
    if ![16, 24, 32].contains(&config.bits) {
        return Err(Error::Unsupported(format!(
            "{}-bit samples into Opus; 16, 24 or 32",
            config.bits
        )));
    }
    let mut encoders = Vec::with_capacity(substreams.len());
    for substream in substreams {
        let lfe = substream.lfe;
        let rate = if lfe {
            bitrate / LFE_SHARE
        } else {
            bitrate
                .checked_mul(substream.channels.len() as u32)
                .ok_or_else(|| Error::Unsupported("Opus substream bitrate overflow".into()))?
        };
        encoders.push(opus::StreamEncoder::new(
            opus::Settings {
                channels: substream.channels.len(),
                bitrate: rate.max(MIN_SUBSTREAM_BITRATE),
                lfe,
            },
            config.frame,
        )?);
    }
    // Every substream trims the same pre-skip, so every encoder has to have
    // the same delay, regardless of which encoder handles it.
    let delay = encoders[0].lookahead();
    if encoders.iter().any(|e| e.lookahead() != delay) {
        return Err(Error::Unsupported(
            "Opus encoders with different delays in one element".into(),
        ));
    }
    Ok(Coder::Opus {
        encoders,
        scratch: Vec::with_capacity(config.frame * 2),
    })
}

#[cfg(not(feature = "opus"))]
fn opus_coder(_: &Config, _: &[Substream], _: u32) -> Result<Coder, Error> {
    Err(Error::Unsupported(
        "Opus; this build has no Opus encoder — build with the `opus` feature".into(),
    ))
}

/// The sequence header's profile for these elements, or why there is none.
///
/// A bed alone is the simple profile. With objects — or with what only v2.0
/// states, an element gain offset — it is v2.0: base-advanced when
/// everything is an object, advanced-1 up to eighteen elements and channels,
/// advanced-2 up to twenty-eight. Channel elements alone, more than one, are
/// v1.1's base profile up to two elements and eighteen channels, base-enhanced
/// up to twenty-eight — and base-enhanced in any case for an expanded layout,
/// which the base profile does not take.
fn profile(elements: &[Element], v2: bool) -> Result<u8, Error> {
    let channels: usize = elements.iter().map(Element::channels).sum();
    let objects = elements
        .iter()
        .filter(|e| matches!(e, Element::Object { .. }))
        .count();
    if elements.is_empty() {
        return Err(Error::Unsupported("a sequence with nothing in it".into()));
    }
    let size = elements.len().max(channels);
    if objects == 0 && !v2 {
        let expanded = elements
            .iter()
            .any(|e| matches!(e, Element::Channels(layout) if layout.expanded.is_some()));
        if elements.len() == 1 && channels <= 16 && !expanded {
            return Ok(0);
        }
        if elements.len() <= 2 && channels <= ADVANCED_1 && !expanded {
            return Ok(1);
        }
        if size <= ADVANCED_2 {
            return Ok(2);
        }
        return Err(Error::Unsupported(format!(
            "{} channel elements and {channels} channels; IAMF v1.1's largest profile, \
             base-enhanced, carries {ADVANCED_2}",
            elements.len()
        )));
    }
    if size <= ADVANCED_1 {
        Ok(if objects == elements.len() { 3 } else { 4 })
    } else if size <= ADVANCED_2 {
        Ok(5)
    } else {
        Err(Error::Unsupported(format!(
            "{} elements and {channels} channels; IAMF's largest profile, advanced-2, carries \
             {ADVANCED_2}",
            elements.len()
        )))
    }
}

/// Every element's substreams, in order, with the channels each carries.
fn substreams(elements: &[Element]) -> Vec<Substream> {
    let mut out = Vec::new();
    let mut first = 0;
    for element in elements {
        match element {
            Element::Channels(layout) => {
                for substream in 0..layout.substreams() {
                    out.push(Substream {
                        channels: layout
                            .substream_channels(substream)
                            .iter()
                            .map(|c| first + c)
                            .collect(),
                        lfe: layout.is_lfe(substream),
                    });
                }
            }
            Element::Object { .. } => out.push(Substream {
                channels: vec![first],
                lfe: false,
            }),
        }
        first += element.channels();
    }
    out
}

/// The descriptors, and where in them each layout's loudness fields start.
/// `delay` is the pre-skip, which only Opus states.
#[cfg_attr(not(feature = "opus"), allow(unused_variables))]
fn descriptors(config: &Config, profile: u8, coder: &Coder, delay: usize) -> (Vec<u8>, [usize; 2]) {
    let mut out = Vec::with_capacity(256);
    let mut payload = Vec::with_capacity(128);

    // IA sequence header: the one profile it complies with, twice.
    payload.extend_from_slice(b"iamf");
    payload.extend_from_slice(&[profile, profile]);
    put_obu(&mut out, ObuType::SequenceHeader, None, &payload);

    // Codec config.
    payload.clear();
    put_leb128(&mut payload, CODEC_CONFIG_ID);
    payload.extend_from_slice(config.codec.four_cc());
    put_leb128(&mut payload, config.frame as u64);
    match coder {
        Coder::Lpcm => {
            // audio_roll_distance: nought for a lossless codec (IAMF §3.11).
            payload.extend_from_slice(&0i16.to_be_bytes());
            // Little-endian, the depth, the rate.
            payload.push(1);
            payload.push(config.bits as u8);
            payload.extend_from_slice(&config.sample_rate.to_be_bytes());
        }
        Coder::Flac(encoder) => {
            payload.extend_from_slice(&0i16.to_be_bytes());
            payload.extend_from_slice(&encoder.decoder_config());
        }
        #[cfg(feature = "opus")]
        Coder::Opus { .. } => {
            payload.extend_from_slice(&opus::roll_distance(config.frame).to_be_bytes());
            payload.extend_from_slice(&opus::decoder_config(delay as u16, config.sample_rate));
        }
    }
    put_obu(&mut out, ObuType::CodecConfig, None, &payload);

    // The audio elements, their substreams numbered in order across them.
    let mut substream_id = 0u64;
    for (index, element) in config.elements.iter().enumerate() {
        payload.clear();
        put_leb128(&mut payload, AUDIO_ELEMENT_ID + index as u64);
        let element_type = match element {
            Element::Channels(_) => 0,
            Element::Object { .. } => 2,
        };
        payload.push(element_type << 5);
        put_leb128(&mut payload, CODEC_CONFIG_ID);
        put_leb128(&mut payload, element.substreams() as u64);
        for _ in 0..element.substreams() {
            put_leb128(&mut payload, substream_id);
            substream_id += 1;
        }
        // No parameters: a single layer has nothing to demix and nothing to
        // recon, and an object's position belongs to the mix presentation.
        put_leb128(&mut payload, 0);
        match element {
            Element::Channels(layout) => {
                payload.push(1 << 5); // num_layers
                // loudspeaker_layout, no output gain, no recon gain.
                payload.push(layout.loudspeaker_layout << 4);
                payload.push(layout.substreams() as u8);
                payload.push(layout.coupled as u8);
                if let Some(expanded) = layout.expanded {
                    payload.push(expanded);
                }
            }
            Element::Object { .. } => {
                // ObjectsConfig: its size, then one object.
                put_leb128(&mut payload, 1);
                payload.push(1);
            }
        }
        put_obu(&mut out, ObuType::AudioElement, None, &payload);
    }

    // Mix presentation: every element at unity, measured on stereo and on
    // the layout the programme was rendered to for it.
    payload.clear();
    put_leb128(&mut payload, MIX_PRESENTATION_ID);
    let labels = config.presentation.labels.as_ref();
    match labels {
        // count_label, the languages, then the mix's own annotations.
        Some(labels) => {
            put_leb128(&mut payload, 1);
            put_string(&mut payload, &labels.language);
            put_string(&mut payload, &labels.mix);
        }
        None => put_leb128(&mut payload, 0),
    }
    put_leb128(&mut payload, 1); // num_sub_mixes
    put_leb128(&mut payload, config.elements.len() as u64);
    let headphones = match config.headphones {
        Headphones::Stereo => 0u8,
        Headphones::Binaural => 1,
    };
    let mut extension = Vec::with_capacity(16);
    for (index, element) in config.elements.iter().enumerate() {
        put_leb128(&mut payload, AUDIO_ELEMENT_ID + index as u64);
        if let Some(labels) = labels {
            put_string(
                &mut payload,
                labels.elements.get(index).map_or("", String::as_str),
            );
        }
        let offset = config
            .presentation
            .gain_offsets
            .iter()
            .find(|(element, _)| *element == index)
            .map(|(_, offset)| *offset);
        // headphones_rendering_mode; element_gain_offset_flag (v2.0, a
        // reserved bit to v1.1); the ambient binaural filter profile;
        // reserved.
        payload.push(headphones << 6 | u8::from(offset.is_some()) << 5);
        // The rendering config's extension, which is where v2.0 put an
        // object's position and an element's gain offset, so that a v1.1
        // parser steps over them.
        extension.clear();
        if let Element::Object { kind, default } = element {
            put_leb128(&mut extension, 1); // num_parameters
            put_leb128(&mut extension, kind.param_definition_type());
            position::put_definition(
                &mut extension,
                *kind,
                POSITION_ID + index as u64,
                config.sample_rate,
                *default,
            );
        } else if offset.is_some() {
            put_leb128(&mut extension, 0); // num_parameters
        }
        match offset {
            Some(GainOffset::Value(db)) => {
                extension.push(0); // element_gain_offset_type: value
                extension.extend_from_slice(&q7_8(db).to_be_bytes());
            }
            Some(GainOffset::Range { default, min, max }) => {
                extension.push(1); // element_gain_offset_type: range
                for db in [default, min, max] {
                    extension.extend_from_slice(&q7_8(db).to_be_bytes());
                }
            }
            None => {}
        }
        put_leb128(&mut payload, extension.len() as u64);
        payload.extend_from_slice(&extension);
        put_mix_gain(
            &mut payload,
            ELEMENT_MIX_GAIN_ID + index as u64,
            config.sample_rate,
        );
    }
    put_mix_gain(&mut payload, OUTPUT_MIX_GAIN_ID, config.sample_rate);
    put_leb128(&mut payload, 2); // num_layouts
    // A bed is measured on its own layout; anything with objects on the
    // 7.1.4 it was rendered to for the measurement.
    let measured = match config.elements.as_slice() {
        [Element::Channels(layout)] => layout.sound_system,
        _ => crate::layout::SEVEN_ONE_FOUR.sound_system,
    };
    let mut offsets = [0usize; 2];
    for (offset, sound_system) in offsets.iter_mut().zip([STEREO_SOUND_SYSTEM, measured]) {
        // layout_type LOUDSPEAKERS_SS_CONVENTION, the sound system, reserved.
        payload.push((2 << 6) | (sound_system << 2));
        let anchor = config.presentation.anchor;
        payload.push(TRUE_PEAK | if anchor.is_some() { ANCHORED } else { 0 });
        *offset = payload.len();
        payload.extend_from_slice(&[0; LOUDNESS_FIELDS]);
        if let Some(anchor) = anchor {
            // One anchored loudness, patched with the rest.
            payload.extend_from_slice(&[1, anchor.code(), 0, 0]);
        }
    }
    // No mix presentation tags. v1.1 added them at the end of the OBU, a
    // v1.0 parser — FFmpeg's, among others — reports the byte it did not
    // expect, and a v1.1 parser has to read a v1.0 stream without them. An
    // empty list says nothing that absence does not.
    let before = out.len();
    put_obu(&mut out, ObuType::MixPresentation, None, &payload);
    // The payload sits after the header byte and its size.
    let payload_start = before + (out.len() - before - payload.len());
    (out, offsets.map(|at| payload_start + at))
}

/// A null-terminated string, as IAMF's `string` type is.
fn put_string(out: &mut Vec<u8>, text: &str) {
    out.extend(text.bytes().filter(|b| *b != 0));
    out.push(0);
}

/// A mix gain that never changes: its parameter blocks are never sent, so
/// the definition states no durations (mode 1) and the default is all a
/// decoder applies — unity.
fn put_mix_gain(out: &mut Vec<u8>, id: u64, sample_rate: u32) {
    put_leb128(out, id);
    put_leb128(out, u64::from(sample_rate));
    out.push(1 << 7); // param_definition_mode 1
    out.extend_from_slice(&0i16.to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::SEVEN_ONE_FOUR;
    use std::io::Cursor;

    fn config(codec: Codec) -> Config {
        Config {
            elements: vec![Element::Channels(SEVEN_ONE_FOUR)],
            codec,
            sample_rate: 48_000,
            bits: 24,
            frame: 256,
            headphones: Headphones::Stereo,
            presentation: Presentation::default(),
        }
    }

    #[test]
    fn lpcm_appends_interleaved_low_bytes_at_every_depth() {
        let left = [
            i32::MIN,
            -8388608,
            -32768,
            -1,
            0,
            1,
            32767,
            8388607,
            i32::MAX,
        ];
        let right = left.map(|x| !x);
        let channels = [&left[..], &right[..]];
        for count in [1, 2] {
            let carried = &channels[..count];
            for bits in [16, 24, 32] {
                let mut expected = vec![0x42];
                for i in 0..left.len() {
                    for channel in carried {
                        expected.extend_from_slice(&channel[i].to_le_bytes()[..bits as usize / 8]);
                    }
                }
                let mut out = vec![0x42];
                code(&mut Coder::Lpcm, 0, carried, 0, bits, &mut out).unwrap();
                assert_eq!(out, expected);
            }
        }
    }

    #[cfg(feature = "opus")]
    #[test]
    fn opus_input_matches_sample_order_at_every_depth() {
        let left = [
            i32::MIN,
            -8388608,
            -32768,
            -1,
            0,
            1,
            32767,
            8388607,
            i32::MAX,
        ];
        let right = left.map(|x| !x);
        let channels = [&left[..], &right[..]];
        let mut scratch = vec![1.0; 2 * left.len()];
        for count in [2, 1] {
            let frame = &channels[..count];
            for bits in [16, 24, 32] {
                let mut expected = Vec::new();
                let scale = 1.0 / f64::from(1u32 << (bits - 1));
                for i in 0..left.len() {
                    for channel in frame {
                        expected.push((f64::from(channel[i]) * scale) as f32);
                    }
                }
                opus_samples(&mut scratch, frame, bits);
                assert_eq!(scratch, expected);
            }
        }
    }

    /// One OBU as read back: its type, its trim, its payload.
    type Read = (u8, Option<(u64, u64)>, Vec<u8>);

    /// Split a sequence into its OBUs.
    fn obus(bytes: &[u8]) -> Vec<Read> {
        fn leb(bytes: &[u8], at: &mut usize) -> u64 {
            let mut value = 0;
            let mut shift = 0;
            loop {
                let b = bytes[*at];
                *at += 1;
                value |= u64::from(b & 0x7f) << shift;
                if b & 0x80 == 0 {
                    return value;
                }
                shift += 7;
            }
        }
        let mut out = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            let header = bytes[at];
            at += 1;
            let size = leb(bytes, &mut at) as usize;
            let end = at + size;
            let trim = (header & 0b10 != 0).then(|| {
                let e = leb(bytes, &mut at);
                let s = leb(bytes, &mut at);
                (e, s)
            });
            out.push((header >> 3, trim, bytes[at..end].to_vec()));
            at = end;
        }
        out
    }

    /// Descriptors in the order §5.1.1 requires, then units of a delimiter
    /// and one frame per substream, the last one trimmed.
    #[test]
    fn the_sequence_has_the_shape_the_spec_requires() {
        let config = config(Codec::Lpcm);
        let channels = 12;
        let mut writer = Writer::new(Cursor::new(Vec::new()), config.clone()).unwrap();
        let full: Vec<i32> = (0..256 * channels as i32).collect();
        writer.push(&full, &[]).unwrap();
        writer.push(&full[..100 * channels], &[]).unwrap();
        let loudness = Loudness {
            integrated: -23.0,
            digital_peak: -1.0,
            true_peak: -0.5,
        };
        let bytes = writer.finish([loudness; 2]).unwrap().into_inner();

        let obus = obus(&bytes);
        let types: Vec<u8> = obus.iter().map(|o| o.0).collect();
        let unit: Vec<u8> = std::iter::once(4).chain(6..13).collect();
        let mut expected = vec![31, 0, 1, 2];
        expected.extend(&unit);
        expected.extend(&unit);
        assert_eq!(types, expected);

        // Every frame of the last unit trims the padding off its end.
        for (_, trim, payload) in &obus[obus.len() - 7..] {
            assert_eq!(*trim, Some((156, 0)));
            assert_eq!(payload.len() % 3, 0);
        }
        // The first substream is the front pair, interleaved: channel 0 and
        // channel 1 of the first frame, three bytes each, little-endian.
        let first = &obus[5].2;
        assert_eq!(&first[..6], &[0, 0, 0, 1, 0, 0]);
        // The LFE substream, the last one, is mono: channel 3.
        let lfe = &obus[11].2;
        assert_eq!(lfe.len(), 256 * 3);
        assert_eq!(&lfe[..3], &[3, 0, 0]);
    }

    /// The patched loudness lands in the mix presentation's fields.
    #[test]
    fn the_loudness_is_patched_into_the_mix_presentation() {
        let config = config(Codec::Flac);
        let mut writer = Writer::new(Cursor::new(Vec::new()), config.clone()).unwrap();
        writer.push(&vec![0; 256 * 12], &[]).unwrap();
        let stereo = Loudness {
            integrated: -24.5,
            digital_peak: -2.0,
            true_peak: -1.75,
        };
        let native = Loudness {
            integrated: -23.0,
            ..stereo
        };
        let bytes = writer.finish([stereo, native]).unwrap().into_inner();
        let mix = &obus(&bytes)[3];
        assert_eq!(mix.0, 2);
        let tail = &mix.2[mix.2.len() - 2 * 8..];
        let q = |b: &[u8]| i16::from_be_bytes([b[0], b[1]]);
        // Stereo first: its layout byte, the type, three fields.
        assert_eq!(tail[0], 2 << 6);
        assert_eq!(tail[1], 1);
        assert_eq!(q(&tail[2..]), -24 * 256 - 128);
        assert_eq!(q(&tail[6..]), -448);
        assert_eq!(tail[8], (2 << 6) | (9 << 2));
        assert_eq!(q(&tail[10..]), -23 * 256);
    }

    #[cfg(feature = "opus")]
    #[test]
    fn opus_selects_native_profiles_across_music_bitrates() {
        for bitrate in [
            0, 12_000, 32_000, 45_000, 48_000, 64_000, 95_000, 96_000, 97_000, 192_000,
        ] {
            let config = Config {
                frame: 960,
                ..config(Codec::Opus { bitrate })
            };
            let writer = Writer::new(Cursor::new(Vec::new()), config).unwrap();
            let Coding::Here(Coder::Opus { encoders, .. }) = writer.coding else {
                panic!("expected Opus substreams");
            };
            assert_eq!(encoders.len(), 7);
            assert!(
                encoders
                    .iter()
                    .all(|e| matches!(e, opus::StreamEncoder::Native(_))),
                "{bitrate}"
            );
        }
    }

    #[cfg(feature = "opus")]
    #[test]
    fn short_low_rate_lfe_uses_native_opus() {
        let config = Config {
            frame: 480,
            ..config(Codec::Opus { bitrate: 48_000 })
        };
        let writer = Writer::new(Cursor::new(Vec::new()), config).unwrap();
        let Coding::Here(Coder::Opus { encoders, .. }) = writer.coding else {
            panic!("expected Opus substreams");
        };
        assert!(
            encoders
                .iter()
                .all(|e| matches!(e, opus::StreamEncoder::Native(_)))
        );
    }

    #[cfg(feature = "libopus")]
    #[test]
    #[ignore = "requires the matching libopus 1.6.1 build (scripts/opus-packets.sh)"]
    fn native_iamf_matches_libopus() {
        for bitrate in [
            0, 6_000, 12_000, 12_999, 13_000, 32_000, 45_000, 48_000, 52_000, 64_000, 95_000,
            96_000, 128_000, 192_000, 224_000,
        ] {
            for frame in [480, 960, 1920, 2880] {
                let config = Config {
                    frame,
                    ..config(Codec::Opus { bitrate })
                };
                let native = Writer::new(Cursor::new(Vec::new()), config.clone()).unwrap();
                let mut reference = Writer::new(Cursor::new(Vec::new()), config).unwrap();
                let Coding::Here(Coder::Opus { encoders, .. }) = &mut reference.coding else {
                    panic!("expected Opus substreams");
                };
                for (slot, stream) in encoders.iter_mut().zip(&reference.substreams) {
                    let channels = stream.channels.len();
                    let encoder = opus::Encoder::new(opus::Settings {
                        channels,
                        bitrate: if stream.lfe {
                            (bitrate / 4).max(12_000)
                        } else {
                            (bitrate * channels as u32).max(12_000)
                        },
                        lfe: stream.lfe,
                    })
                    .unwrap();
                    assert_eq!(encoder.lookahead(), reference.delay);
                    *slot = opus::StreamEncoder::Libopus(encoder);
                }
                let samples = programme(12, frame * 6 - 100);
                let write = |mut writer: Writer<Cursor<Vec<u8>>>| {
                    for unit in samples.chunks(frame * 12) {
                        writer.push(unit, &[]).unwrap();
                    }
                    let levels = Loudness {
                        integrated: -20.,
                        digital_peak: -1.,
                        true_peak: -1.,
                    };
                    writer.finish([levels; 2]).unwrap().into_inner()
                };
                assert!(
                    write(native) == write(reference),
                    "rate {bitrate}, frame size {frame}"
                );
            }
        }
    }

    /// Opus's timeline: the first unit trims the pre-skip off its start, the
    /// last trims whatever overhangs the programme off its end, and what is
    /// left is exactly the programme — whether it ends with room in its last
    /// unit for the delay, without room, or on a whole unit.
    #[cfg(feature = "opus")]
    #[test]
    fn opus_trims_its_delay_at_both_ends() {
        let config = Config {
            codec: Codec::Opus { bitrate: 64_000 },
            frame: 960,
            ..config(Codec::Lpcm)
        };
        let width = 12;
        for length in [960 * 3 + 100, 960 * 3 + 900, 960 * 3, 500] {
            let mut writer = Writer::new(Cursor::new(Vec::new()), config.clone()).unwrap();
            let delay = writer.delay;
            let mut left = length;
            while left > 0 {
                let n = left.min(960);
                writer.push(&vec![1000; n * width], &[]).unwrap();
                left -= n;
            }
            let silence = Loudness {
                integrated: -70.0,
                digital_peak: -70.0,
                true_peak: -70.0,
            };
            let bytes = writer.finish([silence; 2]).unwrap().into_inner();
            let frames: Vec<_> = obus(&bytes).into_iter().filter(|o| o.0 == 6).collect();
            let kept: u64 = frames
                .iter()
                .map(|(_, trim, _)| {
                    let (end, start) = trim.unwrap_or((0, 0));
                    960 - end - start
                })
                .sum();
            assert_eq!(kept, length as u64, "{length}");
            assert_eq!(frames[0].1.map(|t| t.1), Some(delay as u64), "{length}");
            // Only the last unit trims its end.
            for (i, (_, trim, _)) in frames.iter().enumerate() {
                let end = trim.map_or(0, |t| t.0);
                assert_eq!(end > 0, i + 1 == frames.len(), "{length}: unit {i}");
            }
        }
    }

    fn object_config(codec: Codec, frame: usize) -> Config {
        Config {
            elements: vec![
                Element::Object {
                    kind: PositionKind::Cart16,
                    default: [0.0, 1.0, 0.0],
                };
                2
            ],
            codec,
            frame,
            ..config(codec)
        }
    }

    fn step(at: [f64; 3], duration: u32) -> Subblock {
        Subblock {
            duration,
            animation: Animation::Step(at),
        }
    }

    /// The unit that flushes the codec's delay — after a short last unit the
    /// delay does not fit in, or after a programme of whole units — carries
    /// the programme's last samples, and places the objects by the blocks
    /// `push_last` is given for it: here a line that goes on moving. An
    /// object no `after` block places, or a flush `finish` has to write for
    /// a programme pushed without `push_last`, is held where its last block
    /// left it.
    #[cfg(feature = "opus")]
    #[test]
    fn the_flush_unit_carries_the_path_on() {
        let config = object_config(Codec::Opus { bitrate: 64_000 }, 960);
        let silence = Loudness {
            integrated: -70.0,
            digital_peak: -70.0,
            true_peak: -70.0,
        };
        let line = |from: f64, to: f64| Subblock {
            duration: 960,
            animation: Animation::Linear([from, 1.0, 0.0], [to, 1.0, 0.0]),
        };
        // Parameter 2001, 960 samples in one constant subblock, then: a
        // line from x = 1 to x = 0 (type 1, each axis from then to), or a
        // step at x = 1 (type 0).
        let head = [0xd1, 0x0f, 0xc0, 0x07, 0xc0, 0x07];
        let mut moved = head.to_vec();
        moved.extend([1, 0x7f, 0xff, 0, 0, 0x7f, 0xff, 0x7f, 0xff, 0, 0, 0, 0]);
        let mut held = head.to_vec();
        held.extend([0, 0x7f, 0xff, 0x7f, 0xff, 0, 0]);
        // Three whole units, then 900 samples: 60 of padding, under the
        // 312-sample delay, so the flush is a unit of its own; three whole
        // units ended by `push_last`; three whole units ended by `finish`.
        for (lengths, hand_over, want) in [
            (vec![960, 960, 960, 900], true, &moved),
            (vec![960, 960, 960], true, &moved),
            (vec![960, 960, 960], false, &held),
        ] {
            let mut writer = Writer::new(Cursor::new(Vec::new()), config.clone()).unwrap();
            let last = lengths.len() - 1;
            for (n, &length) in lengths.iter().enumerate() {
                // Still at x = -1, then to x = 1 over the second unit,
                // still there; and on past the end, back towards x = 0.
                let subblocks = match n {
                    0 => [step([-1.0, 1.0, 0.0], 960)],
                    1 => [line(-1.0, 1.0)],
                    _ => [step([1.0, 1.0, 0.0], 960)],
                };
                let block = PositionBlock {
                    element: 1,
                    subblocks: &subblocks,
                };
                let samples = vec![0; length * 2];
                if n == last && hand_over {
                    let on = [line(1.0, 0.0)];
                    let after = PositionBlock {
                        element: 1,
                        subblocks: &on,
                    };
                    writer.push_last(&samples, &[block], &[after]).unwrap();
                } else {
                    writer.push(&samples, &[block]).unwrap();
                }
            }
            let bytes = writer.finish([silence; 2]).unwrap().into_inner();
            let obus = obus(&bytes);
            let delimiters: Vec<usize> = (0..obus.len()).filter(|&i| obus[i].0 == 4).collect();
            assert_eq!(delimiters.len(), lengths.len() + 1, "{lengths:?}");
            // Every unit: a delimiter, one block, two frames.
            for (n, &at) in delimiters.iter().enumerate() {
                assert_eq!(obus[at + 1].0, 3, "unit {n}");
                assert_eq!(obus[at + 2].0, 6, "unit {n}");
                assert_eq!(obus[at + 3].0, 7, "unit {n}");
            }
            let flush = &obus[delimiters[lengths.len()] + 1].2;
            assert_eq!(flush, want, "{lengths:?} hand over {hand_over}");
            // And the flush unit trims the delay's worth at its end.
            let (_, trim, _) = &obus[delimiters[lengths.len()] + 2];
            let length: usize = lengths.iter().sum();
            assert_eq!(
                trim.map(|t| t.0),
                Some((960 * lengths.len() + 960 - length - 312) as u64)
            );
        }
    }

    /// A block lasts its unit, no more and no less.
    #[test]
    #[should_panic(expected = "lasts 100 samples in a unit of 256")]
    fn a_block_that_does_not_last_its_unit_is_refused() {
        let config = object_config(Codec::Lpcm, 256);
        let mut writer = Writer::new(Cursor::new(Vec::new()), config).unwrap();
        let short = [step([0.0, 1.0, 0.0], 100)];
        let block = PositionBlock {
            element: 0,
            subblocks: &short,
        };
        writer.push(&vec![0; 256 * 2], &[block]).unwrap();
    }

    /// Once a block has placed an object, every unit places it.
    #[test]
    #[should_panic(expected = "element 1 was placed by a block, and this unit has none")]
    fn an_object_once_placed_is_placed_every_unit() {
        let config = object_config(Codec::Lpcm, 256);
        let mut writer = Writer::new(Cursor::new(Vec::new()), config).unwrap();
        let held = [step([0.0, 1.0, 0.0], 256)];
        let block = PositionBlock {
            element: 1,
            subblocks: &held,
        };
        writer.push(&vec![0; 256 * 2], &[block]).unwrap();
        writer.push(&vec![0; 256 * 2], &[]).unwrap();
    }

    /// Labels for the mix and every element, a ranged gain offset on a
    /// channel element in its rendering config's extension, and a loudness
    /// anchored on the dialogue patched beside the rest — laid out as
    /// libiamf's vectors lay them out (`test_000062`, `test_000854`).
    #[test]
    fn a_presentation_states_labels_an_offset_and_an_anchored_loudness() {
        use crate::layout::{LFE, SEVEN_ONE};
        let config = Config {
            elements: vec![Element::Channels(LFE), Element::Channels(SEVEN_ONE)],
            presentation: Presentation {
                labels: Some(Labels {
                    language: "en-us".into(),
                    mix: "Main".into(),
                    elements: vec!["M&E".into(), "Dialogue".into()],
                }),
                gain_offsets: vec![(
                    1,
                    GainOffset::Range {
                        default: 0.0,
                        min: -12.0,
                        max: 12.0,
                    },
                )],
                anchor: Some(Anchor::Dialogue),
            },
            ..config(Codec::Lpcm)
        };
        let mut writer = Writer::new(Cursor::new(Vec::new()), config).unwrap();
        writer.push(&vec![0; 256 * 9], &[]).unwrap();
        let loudness = Loudness {
            integrated: -20.0,
            digital_peak: -1.0,
            true_peak: -0.5,
        };
        let bytes = writer
            .finish_anchored([loudness; 2], Some([-27.0, -26.5]))
            .unwrap()
            .into_inner();
        let mix = obus(&bytes)
            .into_iter()
            .find(|o| o.0 == 2)
            .expect("a mix presentation")
            .2;
        // The id, count_label 1, the language and the mix's label.
        assert_eq!(&mix[..15], b"\x02\x01en-us\x00Main\x00\x01\x02");
        let at = |needle: &[u8]| {
            mix.windows(needle.len())
                .position(|w| w == needle)
                .unwrap_or_else(|| panic!("{needle:?} in {mix:?}"))
        };
        // The first element: its label, no offset flag, no extension.
        let first = at(b"M&E\x00");
        assert_eq!(&mix[first + 4..first + 6], &[0, 0]);
        // The dialogue: the flag, then an extension of no parameters and a
        // range of 0, -12 and +12 dB in Q7.8.
        let dialogue = at(b"Dialogue\x00") + 9;
        assert_eq!(mix[dialogue], 1 << 5);
        assert_eq!(
            &mix[dialogue + 1..dialogue + 10],
            &[8, 0, 1, 0, 0, 0xf4, 0x00, 0x0c, 0x00]
        );
        // Each layout: true peak and anchored, three fields, then one
        // anchored loudness on the dialogue.
        let tail = &mix[mix.len() - 2 * 12..];
        for (layout, anchored) in tail.chunks_exact(12).zip([-27.0f64, -26.5]) {
            assert_eq!(layout[1], TRUE_PEAK | ANCHORED);
            assert_eq!(&layout[2..4], &q7_8(-20.0).to_be_bytes());
            assert_eq!(&layout[8..10], &[1, 1]);
            assert_eq!(&layout[10..12], &q7_8(anchored).to_be_bytes());
        }
    }

    fn object(kind: PositionKind) -> Element {
        Element::Object {
            kind,
            default: [0.0, 1.0, 0.0],
        }
    }

    /// The header names the profile the elements need: a bed alone is
    /// simple, objects alone base-advanced, objects beside a channel element
    /// advanced-1 up to eighteen channels and advanced-2 up to twenty-eight,
    /// and past that there is none.
    #[test]
    fn the_profile_follows_the_elements() {
        use crate::layout::LFE;
        let objects = |n: usize| vec![object(PositionKind::Cart8); n];
        assert_eq!(
            profile(&[Element::Channels(SEVEN_ONE_FOUR)], false).unwrap(),
            0
        );
        assert_eq!(profile(&objects(18), false).unwrap(), 3);
        let mut mixed = vec![Element::Channels(LFE)];
        mixed.extend(objects(17));
        assert_eq!(profile(&mixed, false).unwrap(), 4);
        mixed.push(object(PositionKind::Cart8));
        assert_eq!(profile(&mixed, false).unwrap(), 5);
        mixed.extend(objects(9));
        assert_eq!(mixed.len(), 28);
        assert_eq!(profile(&mixed, false).unwrap(), 5);
        mixed.push(object(PositionKind::Cart8));
        assert!(profile(&mixed, false).is_err());
        // A 7.1.4 bed counts its twelve channels: sixteen objects beside it
        // fill advanced-2, a seventeenth does not fit.
        let mut bed = vec![Element::Channels(SEVEN_ONE_FOUR)];
        bed.extend(objects(16));
        assert_eq!(profile(&bed, false).unwrap(), 5);
        bed.push(object(PositionKind::Cart8));
        assert!(profile(&bed, false).is_err());
    }

    /// A tone under noise that differs from channel to channel and from
    /// unit to unit, so that every substream codes something of its own and
    /// a frame given another's samples, number or encoder shows.
    fn programme(width: usize, frames: usize) -> Vec<i32> {
        let mut state = 0x2545_f491_u32;
        (0..width * frames)
            .map(|i| {
                let (channel, n) = (i % width, i / width);
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let hz = 55.0 * (channel + 1) as f64;
                let tone = (std::f64::consts::TAU * hz * n as f64 / 48_000.0).sin();
                let noise = f64::from(state >> 8) / f64::from(1u32 << 24) - 0.5;
                ((tone * 0.4 + noise * 0.05 * (channel % 3) as f64) * f64::from(1 << 22)) as i32
            })
            .collect()
    }

    #[cfg(feature = "opus")]
    #[test]
    fn only_a_rendered_seven_one_four_bed_can_share_analysis() {
        let shared = |elements, rendered| {
            let config = Config {
                frame: 960,
                elements,
                ..config(Codec::Opus { bitrate: 96_000 })
            };
            let writer = Writer::new(Cursor::new(Vec::new()), config).unwrap();
            let writer = if rendered {
                writer.with_rendered_opus_batch(3, 2)
            } else {
                writer.with_opus_batch(3, 2)
            };
            let Coding::Crew(crew) = &writer.coding else {
                panic!("expected worker threads")
            };
            crew.shared_analysis()
        };
        let bed = Element::Channels(SEVEN_ONE_FOUR);
        let obj = object(PositionKind::Cart16);
        assert_eq!(
            shared(vec![bed], true),
            hz_opus::BedAnalysis::new(960).is_some()
        );
        assert!(!shared(vec![bed], false)); // Object export with no retained objects.
        assert!(!shared(vec![obj; 7], true));
        assert!(!shared(vec![bed, obj], true));
        assert!(!shared(
            vec![Element::Channels(crate::layout::SEVEN_ONE_TWO)],
            true
        ));
    }

    #[cfg(feature = "opus")]
    #[test]
    fn rendered_opus_matches_independent_packets_at_every_duration() {
        for frame in [480, 960, 1920, 2880] {
            for bits in [16, 24, 32] {
                let mut samples = programme(12, 4 * frame + 125);
                for sample in &mut samples {
                    *sample = ((*sample as i64) << bits >> 24) as i32;
                }
                let write = |rendered, threads| {
                    let config = Config {
                        frame,
                        bits,
                        ..config(Codec::Opus { bitrate: 96_000 })
                    };
                    let writer = Writer::new(Cursor::new(Vec::new()), config).unwrap();
                    let mut writer = if rendered {
                        writer.with_rendered_opus_batch(threads, 2)
                    } else {
                        writer.with_opus_batch(threads, 2)
                    };
                    for unit in samples.chunks(frame * 12) {
                        writer.push(unit, &[]).unwrap();
                    }
                    let meter = Loudness {
                        integrated: -15.,
                        digital_peak: -3.,
                        true_peak: -2.,
                    };
                    writer.finish([meter; 2]).unwrap().into_inner()
                };
                let independent = write(false, 7);
                assert!(
                    write(true, 7) == independent,
                    "{bits} bits, {frame} samples"
                );
                // With a thread analysing ahead for each substream too.
                for rendered in [false, true] {
                    assert!(
                        write(rendered, 14) == independent,
                        "{bits} bits, {frame} samples, analysed ahead, rendered {rendered}"
                    );
                }
            }
        }
    }

    /// Each unit's substreams coded on threads write what one thread writes:
    /// a 7.1.4 bed's seven substreams, and twenty — ids past eighteen, one
    /// object moving — beside an LFE; standalone and in Matroska; on two
    /// threads, three, seven, and more than there are substreams. The
    /// programme ends in a short unit with room for Opus's delay, in one
    /// without — the delay flushed in a unit of its own, placed by the blocks
    /// `push_last` is given — and on a whole unit, flushed by `finish`.
    #[test]
    fn substreams_on_threads_write_what_one_thread_writes() {
        use crate::layout::LFE;
        #[allow(unused_mut)]
        let mut codecs = vec![Codec::Flac, Codec::Lpcm];
        #[cfg(feature = "opus")]
        codecs.extend([
            Codec::Opus { bitrate: 64_000 },
            Codec::Opus { bitrate: 96_000 },
        ]);
        #[cfg(feature = "opus")]
        codecs.push(Codec::Opus { bitrate: 32_000 });
        let mut objects = vec![Element::Channels(LFE)];
        objects.extend(vec![object(PositionKind::Cart16); 19]);
        let loudness = Loudness {
            integrated: -20.0,
            digital_peak: -1.0,
            true_peak: -1.0,
        };
        for codec in codecs {
            let opus = matches!(codec, Codec::Opus { .. });
            let frame = if opus { 960 } else { 256 };
            // Ending with room for a delay of 312, without, and whole.
            let endings = [(frame / 3, false), (frame - 100, true), (frame, true)];
            for elements in [vec![Element::Channels(SEVEN_ONE_FOUR)], objects.clone()] {
                let width: usize = elements.iter().map(Element::channels).sum();
                for (last, flushed) in endings {
                    let samples = programme(width, 5 * frame + last);
                    for matroska in [false, true] {
                        let write = |threads: usize, depth: usize| {
                            let config = Config {
                                elements: elements.clone(),
                                frame,
                                ..config(codec)
                            };
                            let out = Cursor::new(Vec::new());
                            let writer = if matroska {
                                Writer::matroska(out, config, "test")
                            } else {
                                Writer::new(out, config)
                            };
                            let mut writer = if depth == 1 {
                                writer.unwrap().with_threads(threads)
                            } else {
                                writer.unwrap().with_rendered_opus_batch(threads, depth)
                            };
                            assert_eq!(
                                writer.threaded(),
                                threads > 1 && codec != Codec::Lpcm,
                                "{codec:?} on {threads}"
                            );
                            let units = samples.chunks(frame * width).count();
                            for (n, unit) in samples.chunks(frame * width).enumerate() {
                                let at = |n: usize| [n as f64 / 10.0 - 0.2, 1.0, 0.0];
                                let here = [step(at(n), frame as u32)];
                                let next = [step(at(n + 1), frame as u32)];
                                let block = |subblocks| PositionBlock {
                                    element: 3,
                                    subblocks,
                                };
                                let moving = width > 12;
                                let blocks = if moving { vec![block(&here)] } else { vec![] };
                                if n + 1 == units && last < frame {
                                    let after = if moving { vec![block(&next)] } else { vec![] };
                                    writer.push_last(unit, &blocks, &after).unwrap();
                                } else {
                                    writer.push(unit, &blocks).unwrap();
                                }
                            }
                            writer.finish([loudness; 2]).unwrap().into_inner()
                        };
                        let alone = write(1, 1);
                        if !matroska {
                            let units = obus(&alone).iter().filter(|o| o.0 == 4).count();
                            assert_eq!(units, 6 + usize::from(opus && flushed), "{codec:?}");
                        }
                        // In groups of units, for every codec. Three
                        // threads; then more than there are substreams, the
                        // rest analysing ahead for Opus: for some of them,
                        // and for each.
                        for (threads, depths) in
                            [(3, &[2, 3, 4, 8, 16][..]), (24, &[2, 3]), (64, &[2, 4, 16])]
                        {
                            for &depth in depths {
                                assert!(
                                    write(threads, depth) == alone,
                                    "{codec:?}, batch {depth} on {threads}, {width} channels, \
                                     ending {last}, Matroska {matroska}"
                                );
                            }
                        }
                        for threads in [2, 3, 7, 64] {
                            assert!(
                                write(threads, 1) == alone,
                                "{codec:?}, {width} channels, ending {last}, Matroska \
                                 {matroska}: {threads} threads"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn draining_partial_groups_preserves_state_and_can_resume() {
        draining_partial_groups(Codec::Flac);
        #[cfg(feature = "opus")]
        draining_partial_groups(Codec::Opus { bitrate: 96_000 });
    }

    fn draining_partial_groups(codec: Codec) {
        let config = Config {
            frame: 480,
            ..config(codec)
        };
        let pcm = programme(12, 31 * 480 + 419);
        let loudness = Loudness {
            integrated: -15.0,
            digital_peak: -3.0,
            true_peak: -2.0,
        };
        let encode = |threads, depth| {
            let mut writer = Writer::new(Cursor::new(Vec::new()), config.clone())
                .unwrap()
                .with_rendered_opus_batch(threads, depth);
            writer.drain().unwrap();
            for (i, samples) in pcm.chunks(480 * 12).enumerate() {
                writer.push(samples, &[]).unwrap();
                if matches!(i, 0 | 4 | 12 | 23 | 31) {
                    writer.drain().unwrap();
                    writer.drain().unwrap();
                    assert_eq!(writer.units(), writer.written);
                }
            }
            writer.finish([loudness; 2]).unwrap().into_inner()
        };
        let reference = encode(3, 1);
        for depth in [2, 4, 7, 16] {
            assert!(reference == encode(3, depth));
            // With threads analysing ahead, which a drain leaves waiting.
            assert!(reference == encode(14, depth));
        }
    }

    /// A sink that fails takes the same bytes before it does, whatever the
    /// groups the units are coded in, and the failure reaches the caller: by
    /// a push, or by the drain that follows the last.
    #[test]
    fn a_failing_sink_takes_the_same_bytes_in_groups_of_units() {
        struct Short<'a>(Cursor<&'a mut Vec<u8>>, usize);
        impl Write for Short<'_> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.0.get_ref().len() + bytes.len() > self.1 {
                    return Err(io::Error::other("full"));
                }
                self.0.write(bytes)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        impl Seek for Short<'_> {
            fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
                self.0.seek(to)
            }
        }
        #[allow(unused_mut)]
        let mut codecs = vec![Codec::Flac];
        #[cfg(feature = "opus")]
        codecs.push(Codec::Opus { bitrate: 96_000 });
        for codec in codecs {
            let config = Config {
                frame: 960,
                ..config(codec)
            };
            let pcm = programme(12, 11 * 960);
            let write = |threads, depth, room| {
                let mut out = Vec::new();
                let mut writer = Writer::new(Short(Cursor::new(&mut out), room), config.clone())
                    .unwrap()
                    .with_opus_batch(threads, depth);
                let mut failed = false;
                for unit in pcm.chunks(960 * 12) {
                    if writer.push(unit, &[]).is_err() {
                        failed = true;
                        break;
                    }
                }
                let failed = failed || writer.drain().is_err();
                drop(writer);
                (failed, out)
            };
            let (failed, whole) = write(1, 1, usize::MAX);
            assert!(!failed);
            // Room for the descriptors and a few units; for all but the last.
            for room in [whole.len() / 3, whole.len() - 1] {
                let (failed, alone) = write(1, 1, room);
                assert!(failed && alone.len() <= room && whole.starts_with(&alone));
                for (threads, depth) in [(7, 1), (7, 2), (3, 4), (64, 16)] {
                    let (failed, out) = write(threads, depth, room);
                    assert!(failed, "{codec:?}: {threads} threads, groups of {depth}");
                    assert!(
                        out == alone,
                        "{codec:?}: {threads} threads, groups of {depth}"
                    );
                }
            }
        }
    }

    /// A unit Opus refuses fails where it does on one thread, with every
    /// unit before it written, whether or not threads analyse ahead.
    #[cfg(feature = "opus")]
    #[test]
    fn a_refused_unit_fails_in_its_place_with_threads_analysing_ahead() {
        let config = Config {
            frame: 960,
            bits: 16,
            ..config(Codec::Opus { bitrate: 96_000 })
        };
        let mut pcm = programme(12, 9 * 960);
        for sample in &mut pcm {
            *sample >>= 8;
        }
        // Past twice full scale, in the sixth unit's fourth channel.
        pcm[(5 * 960 + 17) * 12 + 3] = 1 << 17;
        let write = |threads, depth| {
            let mut out = Vec::new();
            let mut writer = Writer::new(Cursor::new(&mut out), config.clone())
                .unwrap()
                .with_opus_batch(threads, depth);
            let mut failed = None;
            for (n, unit) in pcm.chunks(960 * 12).enumerate() {
                if writer.push(unit, &[]).is_err() {
                    failed = Some(n);
                    break;
                }
            }
            if failed.is_none() {
                assert!(writer.drain().is_err());
            }
            drop(writer);
            let units = obus(&out).iter().filter(|o| o.0 == 4).count();
            (failed, units, out)
        };
        let (failed, units, alone) = write(1, 1);
        assert_eq!((failed, units), (Some(5), 5));
        for (threads, depth) in [(7, 2), (14, 2), (14, 4), (64, 16)] {
            let (_, units, out) = write(threads, depth);
            assert_eq!(units, 5, "{threads} threads, groups of {depth}");
            assert!(out == alone, "{threads} threads, groups of {depth}");
        }
    }

    /// An LFE and nineteen objects: twenty substreams, so the last two
    /// state their ids; position blocks before the audio of the unit they
    /// start in; the LFE element an expanded layout.
    #[test]
    fn objects_beside_an_lfe_are_written_as_v2_elements() {
        use crate::layout::LFE;
        let mut elements = vec![Element::Channels(LFE)];
        elements.extend(vec![object(PositionKind::Cart16); 19]);
        let config = Config {
            elements,
            ..config(Codec::Lpcm)
        };
        let mut writer = Writer::new(Cursor::new(Vec::new()), config).unwrap();
        let subblocks = [Subblock {
            duration: 256,
            animation: crate::position::Animation::Linear([-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]),
        }];
        writer
            .push(
                &vec![7; 256 * 20],
                &[PositionBlock {
                    element: 3,
                    subblocks: &subblocks,
                }],
            )
            .unwrap();
        let bytes = writer
            .finish(
                [Loudness {
                    integrated: -20.0,
                    digital_peak: -1.0,
                    true_peak: -1.0,
                }; 2],
            )
            .unwrap()
            .into_inner();
        let obus = obus(&bytes);
        // Header (profile advanced-2), codec, 20 elements, the mix.
        assert_eq!(obus[0].0, 31);
        assert_eq!(&obus[0].2[4..], &[5, 5]);
        assert!(obus[2..22].iter().all(|o| o.0 == 1));
        // The LFE element: channel-based, one layer, layout 15, one mono
        // substream, expanded layout 0.
        let lfe = &obus[2].2;
        assert_eq!(&lfe[lfe.len() - 5..], &[1 << 5, 15 << 4, 1, 0, 0]);
        // An object element: type 2, then ObjectsConfig of size 1 holding 1.
        let first_object = &obus[3].2;
        assert_eq!(first_object[1], 2 << 5);
        assert_eq!(&first_object[first_object.len() - 2..], &[1, 1]);
        // The unit: a delimiter, the block, then twenty frames, ids 0 to 17
        // in the type and the last two in the payload.
        let unit = &obus[23..];
        assert_eq!(unit[0].0, 4);
        assert_eq!(unit[1].0, 3);
        let block = &unit[1].2;
        // POSITION_ID + 3 = 2003, a two-byte LEB128.
        assert_eq!(&block[..2], &[0xd3, 0x0f]);
        let types: Vec<u8> = unit[2..].iter().map(|o| o.0).collect();
        let mut expected: Vec<u8> = (6..24).collect();
        expected.extend([5, 5]);
        assert_eq!(types, expected);
        assert_eq!(unit[20].2[0], 18);
        assert_eq!(unit[21].2[0], 19);
    }
}
