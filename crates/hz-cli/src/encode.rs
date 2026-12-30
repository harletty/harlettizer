//! Encoding a programme as a TrueHD stream.
//!
//! Everything this needs already existed and nothing joined it up. [`hz_io`]
//! reads a master set and projects its delta stream of events into absolute
//! per-update state; [`hz_meta`] writes object audio metadata to the bit;
//! [`hz_mlp`] writes the immersive bitstream. This is the join: it walks the
//! projected updates alongside the audio and hands the encoder, for each
//! access unit that needs one, the payload describing where everything is.
//!
//! # What decides when a payload is written
//!
//! An access unit is forty samples. Object updates are hundreds of times
//! rarer than that — a shipped stream carries one payload per thirty or forty
//! units — so writing one every unit would spend bitrate restating a
//! programme that has not moved. A payload goes out when some element's state
//! changes, and otherwise every [`REFRESH`] units so that a decoder joining
//! mid-stream is never long without one.
//!
//! A **folding** encode is decided on the same clock. It used to run the
//! clusterer once per access unit and write a payload every time, which cost
//! +22 % on a master whose fold is the identity and handed a decoder a
//! metadata file a thousand times larger than the one that went in. It now
//! decides once per [`BLOCK_UNITS`] — one block of object metadata, the span
//! the reference's own payloads cover — and writes on the same two conditions
//! as everything else: the payload changed, or it is due. Which also makes the
//! energy that steers the clustering an average over a block instead of over
//! forty samples, and lets the weights cross-fade over the same span the
//! payload gives a decoder to ramp its positions across.
//!
//! # As many elements as the master has
//!
//! An object programme is any channel count above the 7.1 bed, and shipped
//! streams carry twelve, fourteen and sixteen. So a master's elements are
//! coded as they come, and the stream says how many there are; padding them
//! out to sixteen would spend framing on channels carrying nothing.
//!
//! Nine is the fewest the shape allows, since the fourth substream has to
//! carry something. A master with fewer elements than that is padded up to
//! nine with silent elements marked inactive, which is what the syntax has
//! the flag for.

use hz_cluster::scene::{Loudness as Weighing, Scene, Source as SceneSource};
use hz_cluster::smooth::{SMOOTHING, Smoothing};
use hz_cluster::{Clusterer, Weighting};
use hz_core::{Error, Result};
use hz_meta::oamd::{Block, Gain, Object, ObjectAudioMetadata, Precision, Ramp, Render, Size};
use hz_mlp::hierarchy::Presentation;
use hz_mlp::{Config as StreamConfig, Encoder, SampleBits};
use hz_programme::cadence;
use hz_programme::fold::Placer;
use hz_programme::mix::{Mixer, Mixing};
use hz_programme::overlay::{self, Overlaid};
use hz_programme::part::Redrawn;
use hz_programme::path::{self, Gains};
use hz_programme::progress::Progress;
use hz_programme::quantise::{Levels, Quantiser};
use hz_programme::source::Source;
use hz_render::{Keyframe, Layout, ObjectFold};
use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;

/// The Evolution payload identifier object audio metadata travels under.
const OAMD_PAYLOAD: u32 = 11;

/// The fewest elements an object programme can be written with.
///
/// Below this the fourth substream, which is what carries elements at all,
/// would have nothing in it.
const MIN_ELEMENTS: usize = 9;

/// How many access units one block of object metadata covers.
///
/// The reference streams write a payload every thirty to forty access units —
/// 940 over 36 106 units on one slice measured, 38.4 apart. Thirty-two is
/// inside that and divides the encoder's own restart interval exactly, so a
/// metadata block never straddles two intervals. At forty-eight kilohertz it
/// is 1280 samples, or 26.7 ms: long enough that the block's power is an
/// estimate rather than a sample of noise, short enough that a decoder's
/// position ramp still tracks a moving object.
const BLOCK_UNITS: usize = 32;

/// Samples in one access unit at the base rate of a family.
const BASE_UNIT_SAMPLES: f64 = 40.0;

/// How long one access unit lasts, in seconds, at a given sample rate.
///
/// Written as a duration because the ruler that wants it —
/// `hz_cluster::motion` — is a listener's and measures in time.
///
/// The format's frame is forty samples at the *base* rate of each family and
/// doubles with every doubling of it, so the duration is a property of the
/// family and not of the rate: a twelve-hundredth of a second across 48, 96
/// and 192 kHz, and a 1102.5th across 44.1, 88.2 and 176.4. This was a
/// constant twelve-hundredth, which is right for one family and seven per
/// cent out for the other — and every figure `motion` reports is a rate, so
/// it carried straight into them.
fn unit_seconds(sample_rate: u32) -> f64 {
    let base = if sample_rate % 44100 == 0 && sample_rate % 48000 != 0 {
        44100.0
    } else {
        48000.0
    };
    BASE_UNIT_SAMPLES / base
}

/// Restate the programme at least this often, in access units.
///
/// The reference streams measured for [`docs/fold.md`](../../../docs/fold.md)
/// refresh their dynamic range word every 128 units; this follows them rather
/// than picking a number.
const REFRESH: u64 = 128;

pub struct Config {
    /// Whether to check accelerated results against CPU, when requested.
    pub gpu: Option<bool>,
    pub input: PathBuf,
    pub out: PathBuf,
    /// Stop after this many frames of audio.
    pub frames: Option<u64>,
    /// Read a master set's waveforms from `<prefix>_<n>.wav` rather than
    /// from its interleaved audio: see [`hz_io::container::mono`].
    pub mono_prefix: Option<PathBuf>,
    /// How hard to search: see [`hz_mlp::Effort`].
    pub effort: hz_mlp::Effort,
    /// Fold the master's objects into this many elements rather than giving
    /// each one an element of its own.
    ///
    /// A delivery bitstream carries twelve, fourteen or sixteen, and a mix has
    /// as many objects as it needs. Without this the stream is one element per
    /// object, which is only possible because every master seen is already
    /// the output of somebody else's clustering.
    pub cluster: Option<usize>,
    /// Keep the master's elements as they are and pan its last this-many
    /// objects onto them — see [`hz_cluster::overlay`]. Mutually exclusive
    /// with [`Config::cluster`].
    pub overlay: Option<usize>,
    /// What shapes `--overlay` beyond its sources — see
    /// [`overlay::Options`]. Only means anything with `--overlay`.
    pub overlaying: overlay::Options,
    /// What dynamic range word the stream states — see [`Drc`].
    pub drc: Option<Drc>,
    /// How a bed channel other than the low frequency one is folded — see
    /// [`Beds`]. Only means anything with `--cluster`.
    pub beds: Beds,
    /// What a mix does to the elements it makes — see [`Mixing`]: what they
    /// are rounded to (see [`FOLD_DEPTHS`] for the bounds), what counts as
    /// audible, how they are kept inside the codec's domain and how a
    /// block's power is weighed before it steers the fold. Only means
    /// anything with `--cluster` or `--overlay`.
    pub mixing: Mixing,
    /// Blocks behind the one being placed whose energies steady it — see
    /// `hz_cluster::smooth`. The blocks ahead are the constant's; only the
    /// reach behind is a knob, because it is the half of that window the
    /// synthesised scenes and a real contested fold disagree about. Only
    /// means anything with `--cluster`.
    pub smooth_behind: usize,
    /// How much better somewhere else has to be before an element goes there
    /// — the dead band of `hz_cluster::place::HOLDING`. Nought turns it off.
    /// Only means anything with `--cluster`.
    pub fold_hold: f64,
    /// Make the stream carry real folds rather than the leading elements: the
    /// channels become a hierarchy of presentations. See the command's help.
    pub presentations: bool,
    /// Refuse the stream, once written, if any restart interval was written
    /// with the leading elements in place of the folds `presentations` asks
    /// for.
    pub strict_presentations: bool,
    /// Redraw the movements the payload's grid cut into steps — see
    /// [`hz_programme::curve`] — and state every position to a fifth of a
    /// step.
    pub curves: bool,
    /// Report progress on standard error — see [`Progress`].
    pub progress: bool,
    /// Passes of the search that places each element on the fold's own cost —
    /// see [`hz_cluster::place`]. Zero declines it and takes the positions the
    /// clustering of directions settled on.
    ///
    /// A knob and not a flag because there is a whole curve here, and the two
    /// ends of it are not the only useful points: the error stops falling at
    /// four passes, but two already have most of it for half the time.
    pub fold_search: usize,
    /// What this machine's settings file says — the key Evolution frames'
    /// protection fields are signed with, when it holds one. See
    /// [`hz_mlp::protection`].
    pub settings: hz_io::settings::Settings,
}

/// How a bed channel other than the low frequency one is carried by a fold.
///
/// A bed channel is a speaker feed: audio that belongs at one speaker and
/// nowhere else. Folded, it is an object that never moves from that
/// speaker's place in the cube — see `hz_render::fold::bed_position` — and
/// there are two things a fold can do with it. **Pin** it, so it takes an
/// element of its own at that place and is left out of the fit entirely,
/// which costs nothing while there is an element to spare and starves the
/// objects when there is not; or leave it **free**, an ordinary object of
/// the bed class — see `hz_cluster::class::BED` — that snaps to its speaker
/// and shares the elements with everything else by the metric's own rule.
///
/// The low frequency channel is neither: it has no place in the cube and it
/// keeps an element of its own whatever this says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Beds {
    /// Pinned while an element is left for every object as well, free
    /// otherwise: the elements have to be shared, and a bed that takes them
    /// all leaves the objects nothing.
    #[default]
    Auto,
    Pinned,
    Free,
}

/// One element of the programme, and what the master says about it.
enum Part {
    /// The low frequency channel, which has no position of its own.
    Lfe { source_channel: usize },
    /// A dynamic object and the updates that place it — or a bed channel,
    /// which is an object that never moves from its speaker's place and may
    /// be pinned there. See [`Beds`].
    Object {
        source_channel: usize,
        keyframes: Vec<Keyframe>,
        /// The speaker's place in the cube, for a bed channel.
        bed: Option<[f64; 3]>,
    },
    /// Padding, so that the programme is sixteen elements wide.
    Absent,
}

/// What a block-at-a-time encode does with the objects it reads.
///
/// Both shapes read a whole block, decide a weight matrix, mix it and write
/// one payload, and everything in [`Fold`] serves both. What differs is where
/// the weights come from: a clustering *places* elements and folds every
/// object into them; an overlay takes the elements the master already has and
/// pans the last few objects onto them. See [`hz_cluster::overlay`].
enum Shape {
    Clustered(Box<Clustered>),
    Overlaid(Box<Overlaid>),
}

/// Folding the master's objects into fewer elements — `--cluster`.
struct Clustered {
    /// The clusterer, steered by the energies of the window around each
    /// block, and the block it placed last — see [`Placer`].
    placer: Placer,
    /// Elements the objects are folded into, which is the stream's elements
    /// less the low frequency channel when there is one.
    clustered: usize,
    /// Whether the bed channels take elements of their own — see [`Beds`] —
    /// and how many there are.
    pin_beds: bool,
    beds: usize,
    /// What of the elements' movement a listener would notice, taken on the
    /// positions as they are written and not as the fold holds them — see
    /// `hz_cluster::motion`. The harness has the same ruler, and this is the
    /// one that reports on the stream that ships.
    motion: hz_cluster::motion::Motion,
    /// How closely they are written.
    precision: Precision,
    written: Vec<[f64; 3]>,
    /// What each element carries, for the ruler above. Refilled rather than
    /// rebuilt: it was an allocation a block.
    carried: Vec<f64>,
}

/// What a folding encode carries between blocks.
struct Fold {
    shape: Shape,
    /// The scene, the objects' samples and the elements' mix, kept across
    /// blocks, and what the fold has cost so far over every presentation the
    /// stream will be played through — see [`Mixer`].
    mixer: Mixer,
    /// The gains of the objects that have theirs on their samples: those that do
    /// not keep one.
    gains: Gains,
    /// The sample the next block starts at.
    at: u64,
    /// What a mixed sample is rounded to — see [`hz_programme::mix::FOLD_BITS`]
    /// — in the codec's twenty-four bit domain.
    quantiser: Quantiser,
    /// What the mixed samples came to: the samples pushed outside the codec's
    /// domain, and the loudest, as a fraction of full scale — what decides
    /// whether a cascade can be carried: it stores more than it was given,
    /// and the programme's own peak says how much of the codec's domain is
    /// left to store it in.
    levels: Levels,
    /// The last payload handed to the encoder, so that a block which says the
    /// same thing says nothing.
    last_payload: Vec<u8>,
}

impl Fold {
    /// Blocks of energy the placement wants to see beyond the one it is
    /// folding. An overlay wants none: it places nothing, so nothing about it
    /// depends on what a later block does.
    fn look_ahead(&self) -> usize {
        match &self.shape {
            Shape::Clustered(clustered) => clustered.placer.look_ahead(),
            Shape::Overlaid(_) => 0,
        }
    }

    /// Whether a bed channel takes an element of its own — see [`Beds`].
    fn pin_beds(&self) -> bool {
        match &self.shape {
            Shape::Clustered(clustered) => clustered.pin_beds,
            Shape::Overlaid(_) => false,
        }
    }

    /// What the span just read does, for the window the placement looks over.
    fn record(&mut self, energies: &[f64]) {
        if let Shape::Clustered(clustered) = &mut self.shape {
            clustered.placer.record(energies);
        }
    }

    /// Where the elements the stream carries are, the low frequency channel
    /// left out because it has no position — which is the order
    /// [`presentations_of`] reads them in.
    fn positions(&self) -> Option<&[[f64; 3]]> {
        match &self.shape {
            Shape::Clustered(clustered) => clustered.placer.previous().map(|at| &at.positions[..]),
            Shape::Overlaid(overlaid) => Some(&overlaid.positions[..]),
        }
    }

    /// The gain the payload states for each of those elements, in the same
    /// order, where it states any but unity. A cluster is a mix the fold made
    /// at the level it renders at, so it has none; an overlay's elements are
    /// the master's, at the master's gains.
    fn stated(&self) -> Option<&[f64]> {
        match &self.shape {
            Shape::Clustered(_) => None,
            Shape::Overlaid(overlaid) => Some(&overlaid.stated[..]),
        }
    }
}

/// A span read but not yet folded, waiting to see what the next ones do.
///
/// As many of these are held as the fold looks ahead — see
/// [`hz_cluster::smooth::SMOOTHING`] — and that is the whole of the
/// look-ahead: a span's own samples, how many of them are real, and where
/// every object was at its end.
struct Waiting {
    block: Vec<i32>,
    frames: usize,
    /// Which part each live entry is, and its state at the end of each access
    /// unit of the span — one row per unit, the last of which is the span's.
    ///
    /// A *fold* wants only that last row: it decides one answer for the whole
    /// block and gives a decoder the block to reach it. An **overlay** wants
    /// them all, because the elements' metadata is the master's and the
    /// master states it per unit. Reading it once a block put every keyframe
    /// on a block boundary — one at sample 48 000 landed at 47 360, thirteen
    /// milliseconds early — and skipped any that shared a block with another.
    units: Vec<Vec<(usize, Keyframe)>>,
    /// The sample the span starts at, from which each unit's own start — and
    /// so where inside a unit the master moved something — is counted.
    at: u64,
}

impl Waiting {
    /// The state at the end of the span, which is what a fold is placed on.
    fn states(&self) -> &[(usize, Keyframe)] {
        self.units.last().map_or(&[], |states| &states[..])
    }
}

/// What each object does over one span, in the unit the clustering weighs by.
///
/// Built by the same `hz_cluster::scene` the fold itself uses, as each span
/// is read and before it is folded, so that the number the placement looks
/// ahead at is the number the fold steers by — a second way of computing it
/// would be the very defect that module exists to close. Only the energy: the
/// geometry a span is folded with is its own.
///
/// Its own `Scene`, because the filter a weighted scene carries has state and
/// the two are reading different spans. Both see a contiguous stream, one an
/// span ahead of the other.
#[allow(clippy::too_many_arguments)]
fn energies_of(
    scene: &mut Scene,
    block: &[i32],
    source_channels: usize,
    frames: usize,
    at: u64,
    gains: &mut Gains,
    live: &[Live],
    parts: &[Part],
    pin_beds: bool,
    out: &mut Vec<f64>,
) {
    scene.start();
    for entry in live {
        let Part::Object {
            source_channel,
            bed,
            ..
        } = &parts[entry.part_index]
        else {
            continue;
        };
        let mut gain = gains.of(entry.part_index, at);
        scene.push(
            &SceneSource {
                position: entry.state.position,
                gain: gain.as_ref().map_or(entry.state.gain, |_| 1.0),
                size: entry.state.spread,
                importance: entry.state.importance,
                pinned: bed.filter(|_| pin_beds),
                mode: entry.state.mode,
            },
            (0..frames).map(|sample| {
                let gain = gain.as_mut().map_or(1.0, |gain| gain(sample));
                f64::from(block[sample * source_channels + source_channel]) / FULL_SCALE * gain
            }),
        );
    }
    out.clear();
    out.extend(scene.finish().iter().map(|object| object.energy));
}

/// Everything a block-at-a-time encode carries that is the same whichever
/// shape it is, so that the two constructions state only what differs.
fn blank_fold(config: &Config, sample_rate: f64, width: usize) -> Result<Fold> {
    let mixing = &config.mixing;
    let fail = |why: hz_core::Error| Error::unsupported(&config.input, why.to_string());
    Ok(Fold {
        // Replaced by the caller; a shape is the one thing this cannot guess.
        shape: Shape::Clustered(Box::new(Clustered {
            placer: Placer::new(
                Clusterer::new(hz_cluster::MIN_ELEMENTS, Weighting::Fitted).map_err(fail)?,
                SMOOTHING,
            ),
            clustered: 0,
            pin_beds: false,
            beds: 0,
            motion: hz_cluster::motion::Motion::new(
                hz_cluster::motion::HEARING,
                BLOCK_UNITS as f64 * unit_seconds(sample_rate as u32),
            ),
            precision: Precision::Standard,
            written: Vec::new(),
            carried: Vec::new(),
        })),
        mixer: Mixer::new(
            sample_rate,
            mixing.weighing,
            mixing.dialnorm,
            mixing.headroom.limits(),
            width,
        )
        .map_err(fail)?,
        gains: Gains::default(),
        at: 0,
        quantiser: Quantiser::new(FULL_SCALE, fold_step(mixing.fold_depth)),
        levels: Levels::default(),
        last_payload: Vec::new(),
    })
}

/// Which of the master's elements are bed channels, whether or not the master
/// says so — see [`overlay::beds_among`] for why that cannot be read off the
/// declaration and what counts as one.
///
/// Judged on the wire's own grid — the positions a payload can code, a
/// sixty-second of the room across and a fifteenth up. Two positions that
/// code to the same triple are the same position as far as any decoder is
/// concerned, so that is the right resolution to ask the question at.
fn beds_among(parts: &[Part], elements: usize) -> Vec<bool> {
    let described: Vec<Option<(&[Keyframe], bool)>> = (0..elements)
        .map(|element| match parts.get(element) {
            Some(Part::Object { keyframes, bed, .. }) => Some((&keyframes[..], bed.is_some())),
            _ => None,
        })
        .collect();
    overlay::beds_among(&described, hz_meta::oamd::Position::from_master)
}

/// Which sources take a spare element of their own, in the order those
/// elements are written — see [`overlay::spare_slots`].
///
/// A stream carries sixteen elements and a master being re-voiced usually
/// brings sixteen, so this is normally empty and everything is panned. When
/// the master brings fewer, a source can have an element to itself instead —
/// which is exactly what a plain encode would have written for it — and then
/// it is not panned at all, costs nothing, and is carried bit for bit. A
/// twelve-element original re-voiced with four sources would ship as sixteen,
/// which is why it is only done when asked for.
fn spare_slots(parts: &[Part], elements: usize, sources: usize, allowed: bool) -> Vec<usize> {
    let origins: Vec<Option<[f64; 3]>> = (0..sources)
        .map(|index| match parts.get(elements + index) {
            Some(Part::Object { keyframes, .. }) => {
                Some(keyframes.first().copied().unwrap_or_default().position)
            }
            _ => None,
        })
        .collect();
    let spare = hz_mlp::format::MAX_CHANNELS.saturating_sub(elements);
    overlay::spare_slots(&origins, spare, allowed)
}

/// Where one element is now, and which update said so.
struct Live {
    part_index: usize,
    /// Next keyframe to act on.
    next: usize,
    state: Keyframe,
}

/// Only allocation state may survive across files. Each job opens its own
/// input, reads its own settings and constructs a new stream encoder.
#[derive(Default)]
pub struct Session {
    #[cfg(hz_gpu)]
    workspace: hz_mlp::Workspace,
}

impl Session {
    pub fn run(&mut self, config: Config) -> Result<()> {
        run_on(config, true, self)
    }
}

/// [`Session::run`], a folding encode's spans read and folded on a thread of their own
/// when `threads` and one can be started, and a plain encode's units read
/// on one, or on the caller's, between the writes: the same stream either
/// way.
fn run_on(config: Config, threads: bool, _session: &mut Session) -> Result<()> {
    let mut source = Source::open(&config.input, config.mono_prefix.as_deref())?;
    // Creating the output truncates it, and every file of the input is still
    // to be read: refuse one that is the input, before any work is done. Or
    // that is the settings, which hold a key there may be no other copy of.
    // Named as a device, there are none: Windows calls its own a file, but
    // has no path to it.
    let settings = config
        .settings
        .from
        .iter()
        .filter(|from| from.canonicalize().is_ok_and(|at| at.is_file()));
    let read: Vec<_> = source.files().iter().chain(settings).cloned().collect();
    hz_io::paths::refuse_inputs(&read, &config.out)?;
    if config.cluster.is_some() && config.overlay.is_some() {
        return Err(Error::unsupported(
            &config.input,
            "`--cluster` and `--overlay` at once; one folds the master's objects into fewer              elements and the other keeps them, so a stream is one or the other".to_string(),
        ));
    }
    // Both shapes read a whole block, carry a bed other than the LFE, and take
    // a master wider than a plain encode would: a clustering because it folds
    // it down, an overlay because the sources ride after the elements.
    let folding = config.cluster.is_some() || config.overlay.is_some();
    let mut parts = parts_of(&config.input, &source, folding)?;
    if config.curves {
        curve(&mut parts, source.sample_rate());
    }
    // How loud each object of a mix is, before its updates are restated for a
    // payload.
    let updates = parts.iter().map(|part| match part {
        Part::Object { keyframes, .. } => Some(&keyframes[..]),
        _ => None,
    });
    // A mix alone reads them.
    let gains = match folding {
        true => Gains::new(updates, source.frames()),
        false => Gains::default(),
    };
    let precision = if config.curves {
        in_step(&mut parts, &source, config.cluster.is_some());
        Precision::Extended
    } else {
        in_blocks(&mut parts, source.frames());
        Precision::Standard
    };
    if let (Some(sources), true, false) = (config.overlay, config.overlaying.spare, config.curves) {
        let kept = parts.len().saturating_sub(sources);
        for part in &mut parts[kept..] {
            drop_still_ramps(part, precision);
        }
    }
    let parts = parts;
    let source_channels = source.channels();
    let lfe_channel = parts.iter().find_map(|part| match part {
        Part::Lfe { source_channel } => Some(*source_channel),
        _ => None,
    });
    // Folding: the low frequency channel is a bed and is not clustered, so it
    // takes the first element and the objects share what is left.
    let beds = parts
        .iter()
        .filter(|part| matches!(part, Part::Object { bed: Some(_), .. }))
        .count();
    let mut folded = match config.cluster {
        Some(wanted) => {
            let clustered = wanted - usize::from(lfe_channel.is_some());
            let moving = parts
                .iter()
                .filter(|part| matches!(part, Part::Object { bed: None, .. }))
                .count();
            // See [`Beds`]: pinned while every object can still have an
            // element of its own beside the bed, free otherwise.
            let pin_beds = match config.beds {
                Beds::Pinned => true,
                Beds::Free => false,
                Beds::Auto => beds + moving <= clustered,
            };
            if pin_beds && beds >= clustered {
                return Err(Error::unsupported(
                    &config.input,
                    format!(
                        "{beds} bed channels pinned into {clustered} elements leaves nothing \
                         for the objects; fold with more elements or `--beds free`"
                    ),
                ));
            }
            if !(hz_cluster::MIN_ELEMENTS..=hz_cluster::MAX_ELEMENTS).contains(&clustered) {
                return Err(Error::unsupported(
                    &config.input,
                    format!("{wanted} elements to fold into"),
                ));
            }
            if !FOLD_DEPTHS.contains(&config.mixing.fold_depth) {
                return Err(Error::unsupported(
                    &config.input,
                    format!(
                        "a fold depth of {} bits; {} to {} — below that the format's own \
                         dead-bit field cannot say what was rounded away, and above it there \
                         is nothing finer to keep",
                        config.mixing.fold_depth,
                        FOLD_DEPTHS.start(),
                        FOLD_DEPTHS.end()
                    ),
                ));
            }
            // A band is a fraction of what staying costs, so at one it asks
            // moving to be better than free and every element is frozen
            // wherever the first block put it — silently, since a frozen fold
            // still writes a stream and still reports an error the metric is
            // content with.
            if !(0.0..1.0).contains(&config.fold_hold) {
                return Err(Error::unsupported(
                    &config.input,
                    format!(
                        "a dead band of {}; it is a fraction of what staying costs, so nought \
                         to just under one — at one nothing can ever pay to move and every \
                         element freezes where the first block put it",
                        config.fold_hold
                    ),
                ));
            }
            if !FOLD_SEARCHES.contains(&config.fold_search) {
                return Err(Error::unsupported(
                    &config.input,
                    format!(
                        "{} passes of the placement search; {} to {} — beyond that it looks \
                         finer than the wire codes a position to and moves nothing",
                        config.fold_search,
                        FOLD_SEARCHES.start(),
                        FOLD_SEARCHES.end()
                    ),
                ));
            }
            Some(Fold {
                shape: Shape::Clustered(Box::new(Clustered {
                    placer: Placer::new(
                        Clusterer::new(clustered, Weighting::Fitted)
                            .map_err(|why| Error::unsupported(&config.input, why.to_string()))?
                            .searching(hz_cluster::place::Search {
                                passes: config.fold_search,
                                holding: config.fold_hold,
                                ..hz_cluster::place::Search::default()
                            })
                            .flooring(hz_cluster::floor::Floor::for_dialnorm(
                                config.mixing.dialnorm,
                            ))
                            .bounding(config.mixing.headroom.bounds()),
                        Smoothing {
                            behind: config.smooth_behind,
                            ..SMOOTHING
                        },
                    ),
                    clustered,
                    pin_beds,
                    beds,
                    precision,
                    motion: hz_cluster::motion::Motion::new(
                        hz_cluster::motion::HEARING,
                        BLOCK_UNITS as f64 * unit_seconds(source.sample_rate()),
                    ),
                    written: Vec::new(),
                    carried: Vec::new(),
                })),
                ..blank_fold(&config, f64::from(source.sample_rate()), clustered)?
            })
        }
        None => match config.overlay {
            // Keeping the master's elements and panning its last few objects
            // onto them. The stream is as wide as the master's elements —
            // plus, when `--overlay-spare` asks for it, whatever spare slots
            // the sources could take.
            Some(sources) => {
                let element_parts = overlay::kept(&config.input, parts.len(), sources)?;
                if !(hz_cluster::MIN_ELEMENTS..=hz_mlp::format::MAX_CHANNELS)
                    .contains(&element_parts)
                {
                    return Err(Error::unsupported(
                        &config.input,
                        format!(
                            "{element_parts} elements to overlay onto; {} to {}",
                            hz_cluster::MIN_ELEMENTS,
                            hz_mlp::format::MAX_CHANNELS
                        ),
                    ));
                }
                if !FOLD_DEPTHS.contains(&config.mixing.fold_depth) {
                    return Err(Error::unsupported(
                        &config.input,
                        format!(
                            "a fold depth of {} bits; {} to {}",
                            config.mixing.fold_depth,
                            FOLD_DEPTHS.start(),
                            FOLD_DEPTHS.end()
                        ),
                    ));
                }
                let options = &config.overlaying;
                options.check(&config.input, &read, &config.out)?;
                let slots = spare_slots(&parts, element_parts, sources, options.spare);
                let width = element_parts + slots.len();
                let channels = (0..element_parts)
                    .chain(slots.iter().map(|index| element_parts + index))
                    .map(|part| parts[part].source_channel())
                    .collect();
                Some(Fold {
                    shape: Shape::Overlaid(Box::new(Overlaid::new(
                        &config.input,
                        overlay::Setup {
                            sources,
                            elements: element_parts,
                            beds: beds_among(&parts, element_parts),
                            declared_beds: parts[..element_parts]
                                .iter()
                                .filter(|part| matches!(part, Part::Object { bed: Some(_), .. }))
                                .count(),
                            slots,
                            channels,
                            bounds: options.bounds,
                            beds_first: options.beds_first,
                            report: options.report.as_deref(),
                            seconds_a_block: BLOCK_UNITS as f64
                                * unit_seconds(source.sample_rate()),
                            passages: options.passages.is_some(),
                        },
                    )?)),
                    ..blank_fold(&config, f64::from(source.sample_rate()), width)?
                })
            }
            None => None,
        },
    };
    if let Some(fold) = &mut folded {
        fold.gains = gains;
    }
    let elements = match &folded {
        Some(fold) => match &fold.shape {
            Shape::Clustered(clustered) => clustered.clustered + usize::from(lfe_channel.is_some()),
            Shape::Overlaid(overlaid) => overlaid.elements + overlaid.slots.len(),
        },
        None => parts.len(),
    };

    let stream_config = StreamConfig {
        sample_rate: source.sample_rate(),
        channels: elements,
        bits: SampleBits::TwentyFour,
    };
    let mut encoder = match config.gpu {
        #[cfg(hz_gpu)]
        Some(false) => _session.workspace.start(stream_config),
        #[cfg(hz_gpu)]
        Some(true) => Encoder::new_accelerated(stream_config, true),
        #[cfg(not(hz_gpu))]
        Some(_) => unreachable!("GPU options require a backend"),
        None => Encoder::new(stream_config),
    }
    .map_err(|why| Error::unsupported(&config.input, why.0))?;
    encoder.set_effort(config.effort);
    if let Some(key) = &config.settings.evolution_key {
        encoder.set_evolution_key(key);
    }

    // The dynamic range word, on every substream a decoder may stop after.
    //
    // Without it the stream states no schedule at all, which is what a decoder
    // asked for compressed output finds: nothing to apply. The reference
    // streams state one on all four of their substreams and restate it every
    // 128 units — 282 words over 36 106 units on one slice measured — so
    // that is the cadence, and it is the same one this encoder already
    // refreshes its object metadata on.
    //
    // **What gain to ask for is not decided here.** A/52 specifies the wire
    // format of a gain and the intent behind it and stops; the named
    // characteristics are the reference encoder's own curves, and matching
    // them means measuring them. So the default states unity — "no reduction
    // asked for" — which is a stated profile rather than an absent one, and
    // `--drc` states something else when a caller knows better. See
    // `docs/drc.md`.
    // Stated per unit from the measured curve, unless a caller asked for a
    // constant — see [`Loudness`].
    let mut loudness = match config.drc {
        Some(Drc::Measured) => {
            let widths: Vec<usize> = encoder
                .presentations()
                .iter()
                .copied()
                .filter(|width| *width > 0)
                .collect();
            Some(Loudness::new(
                &widths,
                f64::from(source.sample_rate()) / encoder.frame_size() as f64,
            ))
        }
        Some(Drc::Constant(db)) => {
            let gain = hz_mlp::format::DynamicRange::from_db(db, DRC_REFRESH).ok_or_else(|| {
                Error::unsupported(
                    &config.input,
                    format!("a dynamic range of {db} dB; the field spans about ±24"),
                )
            })?;
            for substream in 0..hz_mlp::format::MAX_SUBSTREAMS {
                encoder.set_dynamic_range(substream, Some(gain));
            }
            None
        }
        None => None,
    };
    let frame = encoder.frame_size();

    // Seeded with each object's first update rather than with a default, so
    // that the payload written before any update has arrived already puts
    // everything where the master will first say it is. Starting at the centre
    // and jumping on the first update would be a move the master never asked
    // for.
    let mut live: Vec<Live> = parts
        .iter()
        .enumerate()
        .map(|(part_index, part)| Live {
            part_index,
            next: 0,
            state: match part {
                Part::Object { keyframes, .. } => path::start(keyframes),
                _ => Keyframe::default(),
            },
        })
        .collect();

    // A folding encode reads a whole block of object metadata at a time,
    // because the clustering that block declares is decided on all of it; a
    // plain one reads an access unit, which is all it ever needed.
    let span_units = if folded.is_some() { BLOCK_UNITS } else { 1 };
    let span = frame * span_units;
    let mut block = vec![0i32; span * source_channels];
    let mut unit = vec![0i32; frame * elements];
    // Written as the units come out rather than held whole: a two-hour
    // programme is a couple of gigabytes and there is no reason for any of it
    // to be in memory at once.
    let file = std::fs::File::create(&config.out).map_err(|e| Error::io(&config.out, e))?;
    let mut stream = std::io::BufWriter::new(file);
    let mut at = 0u64;
    let mut units = 0u64;
    let mut since_payload = REFRESH;
    // Whether the channels are a hierarchy of presentations rather than the
    // elements. Read once, because the folding thread borrows it.
    let carries_folds = config.presentations;
    let mut payloads = 0u64;
    let limit = config.frames.unwrap_or(u64::MAX);
    // What the encode is a fraction *of*: the input's own length, capped by
    // `--frames` when that is what the run will actually do.
    let mut progress = Progress::new(config.progress, source.frames().min(limit));
    if let Some(progress) = &mut progress {
        progress.at(0);
    }

    // Without a fold the presentations follow the master's own elements, on
    // the cadence a folding encode restates them at: once the elements have
    // moved, and no more often than once a block. The encoder takes whichever
    // it was last given at its next restart, so folds stated every unit would
    // be thrown away all but once an interval.
    let mut folds_due = carries_folds;
    let mut fold_positions = Vec::with_capacity(parts.len());
    let mut fold_stated = Vec::with_capacity(parts.len());

    match folded.as_mut() {
        // Folding, the span is read, mixed and turned into a payload on a
        // thread of its own, one span ahead of the writer.
        //
        // The two halves want different things — the fold is a mix and a
        // clustering over a block, the encoder is a filter search over an
        // interval — and neither waits on the other for anything but the
        // samples. One after the other they alternate, and the fold is a ninth
        // of the wall clock; side by side it hides behind the encoder, which
        // has the machine to spare.
        //
        // Two buffers, handed back to be refilled, so this is two spans of
        // memory for the whole encode rather than one an iteration. The
        // producer owns everything it touches: the source, the fold and its
        // running cost, the live objects, and the count that says when a
        // payload is due — which is why nothing here decides that any more.
        //
        // Where no thread can be started (a task limit), the producer runs on
        // this one instead and hands each span to the writer as it folds it:
        // the same payloads and units written, and the same error first when
        // one fails — only nothing is ahead. And the same spans folded, which
        // an overlay's report records block by block: on its thread the
        // producer folds the span after the one a writer failed on, where
        // there is one and the read its fold waits for succeeds, before it
        // finds the writer gone; so here a writer that fails lets the producer
        // go on to its next hand-over, and drops it.
        Some(fold) => {
            let (spans, from_fold) = std::sync::mpsc::sync_channel::<Result<Produced>>(1);
            let (free, spare) = std::sync::mpsc::channel::<Vec<i32>>();
            for _ in 0..2 {
                let _ = free.send(vec![0i32; span * elements]);
            }
            let input = &config.input;
            // Whether every object is stated at moments they share: [`curve`].
            let in_step = config.curves;
            let sample_rate = f64::from(source.sample_rate());
            let parts = &parts;
            let source = &mut source;
            let live = &mut live;
            let pin_beds = fold.pin_beds();
            // The scene one span ahead, built by the same thing the fold's
            // own is: a second `Scene` because a weighted one carries filter
            // state and these two are reading different spans, each of them
            // contiguous.
            // And so do the paths it reads the gains of, for a clustering: an
            // overlay looks at nothing ahead.
            let mut ahead_gains = match &fold.shape {
                Shape::Clustered(_) => fold.gains.clone(),
                Shape::Overlaid(_) => Gains::default(),
            };
            let mut ahead_scene = Scene::weighed(sample_rate, config.mixing.weighing)
                .map_err(|why| Error::unsupported(input, why.to_string()))?;

            std::thread::scope(|scope| -> Result<()> {
                // Each span folded, or what stopped the producer, goes to
                // `hand`, which says whether the writer wants any more.
                let produce = move |hand: &mut dyn FnMut(Result<Produced>) -> bool| {
                    let mut block = vec![0i32; span * source_channels];
                    let mut since_payload = REFRESH;
                    let mut at = 0u64;
                    let fail = |hand: &mut dyn FnMut(Result<Produced>) -> bool, why| {
                        let _ = hand(Err(why));
                    };
                    // Some spans of latency, in the *energy* only — as many
                    // as the fold looks ahead. A span is read, what its
                    // objects do in it is measured and recorded, and the span
                    // that many behind it is then folded knowing what follows
                    // — so an element that has to move because a sound
                    // appears starts moving before it arrives rather than
                    // reaching it as the block ends. The geometry is still
                    // the folded span's own, so nothing that merely moves
                    // leads the audio. See `hz_cluster::smooth`.
                    let look_ahead = fold.look_ahead();
                    // Whether the elements have to be read once an access unit
                    // rather than once a span. Only an overlay does.
                    let per_unit_wanted = matches!(fold.shape, Shape::Overlaid(_));
                    let mut waiting: VecDeque<Waiting> = VecDeque::with_capacity(look_ahead + 1);
                    // Where every element stood at the end of each unit of the
                    // span just read, handed to the queue and swapped for an
                    // empty one rather than built afresh.
                    let mut per_unit: Vec<Vec<(usize, Keyframe)>> = Vec::new();
                    // And the elements a payload states, reused across units,
                    // beside what the last one said — so that a unit in which
                    // nothing moved is dismissed by comparing states rather
                    // than by serialising a payload to discover it.
                    let mut stated = ObjectAudioMetadata {
                        lfe: false,
                        blocks: Vec::new(),
                    };
                    let mut said: Vec<Keyframe> = Vec::new();
                    // Which of the states a payload is made of.
                    let watched = match &fold.shape {
                        Shape::Overlaid(overlaid) => watched(overlaid),
                        Shape::Clustered(_) => Vec::new(),
                    };
                    // And which say where in its unit it takes effect: those
                    // too, a source that is panned and not stated having no
                    // say in it. At moments they all share, any that moves
                    // names the one there is, and all of them are asked.
                    let placing = if in_step {
                        (0..parts.len()).collect()
                    } else {
                        watched.clone()
                    };
                    let mut ahead: Vec<f64> = Vec::new();

                    // Record what the span just read does, if one was, and
                    // fold and send the span that has waited long enough, if
                    // there is one. Returns false if the writer has gone away.
                    let mut give =
                        |read: Option<&[f64]>,
                         waiting: Option<&Waiting>,
                         since_payload: &mut u64,
                         hand: &mut dyn FnMut(Result<Produced>) -> bool|
                         -> std::result::Result<bool, hz_core::Error> {
                            if let Some(read) = read {
                                fold.record(read);
                            }
                            let Some(waiting) = waiting else {
                                return Ok(true);
                            };
                            let Ok(mut samples) = spare.recv() else {
                                return Ok(false);
                            };
                            samples.clear();
                            samples.resize(span * elements, 0);
                            let payload = fold_span(
                                fold,
                                input,
                                waiting.states(),
                                parts,
                                &waiting.block,
                                source_channels,
                                waiting.frames,
                                lfe_channel,
                                elements,
                                &mut samples,
                            )?;

                            // The same two conditions as a plain encode: it
                            // changed, or it is due.
                            let units = waiting.frames.div_ceil(frame);
                            let mut payloads: Vec<Option<Stated>> = vec![None; units];
                            let mut any = false;
                            match &fold.shape {
                                // A fold decides one answer for the whole
                                // block, and a payload can only ride the unit
                                // its ramp starts on. Due is measured against
                                // the *next* chance to say it.
                                Shape::Clustered(_) => {
                                    if payload != fold.last_payload
                                        || *since_payload + span_units as u64 > REFRESH
                                    {
                                        fold.last_payload.clear();
                                        fold.last_payload.extend_from_slice(&payload);
                                        payloads[0] = Some(Stated {
                                            bytes: payload,
                                            sample_offset: 0,
                                        });
                                        any = true;
                                        // What the writer's own count would
                                        // have reached: nothing on the unit
                                        // that carries it, then one for each
                                        // of the rest.
                                        *since_payload = units as u64 - 1;
                                    } else {
                                        *since_payload += units as u64;
                                    }
                                }
                                // An overlay's elements are the master's, and
                                // the master states them per unit. So each
                                // unit is offered its own, on exactly the two
                                // conditions a plain encode uses — and where
                                // nothing moved, nothing is written, which is
                                // what keeps a static bed from restating
                                // itself forty times a second.
                                Shape::Overlaid(overlaid) => {
                                    for (unit, states) in waiting.units.iter().enumerate() {
                                        // Nothing moved, and nothing is due:
                                        // no payload, and no *serialisation*
                                        // to find that out. Comparing the
                                        // states asks the same question the
                                        // plain path asks with `moved`, and it
                                        // is the whole of the work in the
                                        // units where a programme is still —
                                        // which, on a dub, is nearly all of
                                        // them.
                                        if held(&said, states, &watched) && *since_payload < REFRESH
                                        {
                                            *since_payload += 1;
                                            continue;
                                        }
                                        remember(&mut said, states, &watched);
                                        let unit_start = waiting.at + (unit * frame) as u64;
                                        let sample_offset = sample_offset_of(
                                            placing.iter().map(|&part| (part, &states[part].1)),
                                            parts,
                                            unit_start,
                                            frame,
                                        );
                                        let one = overlay_payload(
                                            overlaid,
                                            input,
                                            parts,
                                            states,
                                            precision,
                                            (!in_step)
                                                .then(|| unit_start + u64::from(sample_offset)),
                                            &mut stated,
                                        )?;
                                        if one != fold.last_payload || *since_payload >= REFRESH {
                                            fold.last_payload.clear();
                                            fold.last_payload.extend_from_slice(&one);
                                            payloads[unit] = Some(Stated {
                                                bytes: one,
                                                sample_offset,
                                            });
                                            any = true;
                                            *since_payload = 0;
                                        } else {
                                            *since_payload += 1;
                                        }
                                    }
                                }
                            }
                            let due = any.then_some(());

                            // On the same cadence as the payload, and for the
                            // same reason: a payload goes out when the
                            // elements have moved, and a fold of elements that
                            // have moved is a different fold. Between them the
                            // stream keeps the arrangement it has.
                            let mut presentations = None;
                            if due.is_some()
                                && carries_folds
                                && let Some(positions) = fold.positions()
                            {
                                presentations = presentations_of(
                                    positions,
                                    fold.stated(),
                                    lfe_channel.is_some(),
                                );
                            }

                            Ok(hand(Ok(Produced {
                                frames: waiting.frames,
                                samples,
                                payloads,
                                presentations,
                            })))
                        };

                    loop {
                        let done = at >= limit || {
                            let frames = match source.read(&mut block) {
                                Ok(frames) => frames,
                                Err(why) => return fail(hand, why),
                            };
                            if frames == 0 {
                                true
                            } else {
                                // Everything past the real samples is silence,
                                // so a folded element's mix and a copied
                                // channel both come out right.
                                block[frames * source_channels..].fill(0);
                                // The objects are advanced to the end of each
                                // access unit in turn, and where they stood at
                                // each is kept. The *fold* is placed on the
                                // last of those — the payload it writes states
                                // where the elements finish up and gives a
                                // decoder the span to ramp there across, which
                                // is what the mixer does with the weights —
                                // and an overlay, whose element metadata is
                                // the master's rather than its own, writes one
                                // from each.
                                //
                                // A fold wants only the last, so a fold walks
                                // no units and keeps one row: the per-unit
                                // work is the overlay's and the clustering
                                // path does not pay for it.
                                //
                                // The rows are the previous span's, handed
                                // back when its buffers were, so a span of
                                // this costs no allocation once the shapes
                                // have settled.
                                let units = if per_unit_wanted {
                                    frames.div_ceil(frame)
                                } else {
                                    1
                                };
                                if per_unit.len() < units {
                                    per_unit.resize_with(units, Vec::new);
                                }
                                per_unit.truncate(units);
                                for (unit, row) in per_unit.iter_mut().enumerate() {
                                    let ends = if per_unit_wanted {
                                        at + ((unit + 1) * frame).min(frames) as u64 - 1
                                    } else {
                                        at + frames as u64 - 1
                                    };
                                    advance(live, parts, ends);
                                    row.clear();
                                    row.extend(
                                        live.iter().map(|entry| (entry.part_index, entry.state)),
                                    );
                                }
                                energies_of(
                                    &mut ahead_scene,
                                    &block,
                                    source_channels,
                                    frames,
                                    at,
                                    &mut ahead_gains,
                                    live,
                                    parts,
                                    pin_beds,
                                    &mut ahead,
                                );
                                at += frames as u64;
                                let states = std::mem::take(&mut per_unit);
                                // `per_unit` is refilled from the span that
                                // leaves the queue below, so this is a swap
                                // and not a loss.
                                // The span just read joins the queue; the one
                                // that has waited its turn goes out, placed
                                // knowing what comes next. Their buffers trade
                                // places, so this is one more span of source
                                // than the look-ahead for the whole encode
                                // rather than one an iteration.
                                let kept = std::mem::take(&mut block);
                                let ready = if waiting.len() >= look_ahead {
                                    waiting.pop_front()
                                } else {
                                    None
                                };
                                match give(Some(&ahead), ready.as_ref(), &mut since_payload, hand) {
                                    Ok(true) => {}
                                    Ok(false) => return,
                                    Err(why) => return fail(hand, why),
                                }
                                match ready {
                                    Some(ready) => {
                                        block = ready.block;
                                        per_unit = ready.units;
                                    }
                                    // Nothing sent yet: the queue is still
                                    // filling.
                                    None => block = vec![0i32; span * source_channels],
                                }
                                waiting.push_back(Waiting {
                                    block: kept,
                                    frames,
                                    units: states,
                                    at: at - frames as u64,
                                });
                                false
                            }
                        };
                        if done {
                            // The last spans have less after them to look at,
                            // and are placed for what there is.
                            while let Some(ready) = waiting.pop_front() {
                                match give(None, Some(&ready), &mut since_payload, hand) {
                                    Ok(true) => {}
                                    Ok(false) => return,
                                    Err(why) => return fail(hand, why),
                                }
                            }
                            return;
                        }
                    }
                };

                // One span written, a unit at a time: whether the writer
                // wants the next one.
                let mut write = |produced: Result<Produced>| -> Result<bool> {
                    if produced.is_err() {
                        stream
                            .write_all(&encoder.stop_on_input_error())
                            .map_err(|e| Error::io(&config.out, e))?;
                    }
                    let produced = produced?;
                    if let Some(presentations) = &produced.presentations {
                        encoder.set_presentations(presentations);
                        if let Some(loudness) = &mut loudness {
                            loudness.fold(presentations);
                        }
                    }
                    let mut due = produced.payloads.into_iter();
                    let mut done = 0usize;
                    while done < produced.frames {
                        if at >= limit {
                            return Ok(false);
                        }
                        let unit_frames = frame.min(produced.frames - done);
                        let tail = unit_frames < frame;
                        unit.fill(0);
                        unit[..unit_frames * elements].copy_from_slice(
                            &produced.samples[done * elements..(done + unit_frames) * elements],
                        );
                        // Each unit takes its own, where it has one. A fold
                        // puts one on the first unit of its block, which is
                        // where the ramp it declares starts; an overlay puts
                        // one wherever the master moved something, which is
                        // the cadence a plain encode writes at.
                        if let Some(stated) = due.next().flatten() {
                            encoder.set_evolution_at(
                                OAMD_PAYLOAD,
                                &stated.bytes,
                                stated.sample_offset,
                            );
                            payloads += 1;
                        }
                        if let Some(loudness) = &mut loudness {
                            loudness.state(&mut encoder, &unit, elements, unit_frames);
                        }
                        emit(
                            &mut encoder,
                            &mut stream,
                            &config.out,
                            &unit,
                            elements,
                            unit_frames,
                            tail,
                        )?;
                        done += unit_frames;
                        at += unit_frames as u64;
                        units += 1;
                        if let Some(progress) = &mut progress {
                            progress.at(at);
                        }
                        if tail {
                            return Ok(false);
                        }
                    }
                    let _ = free.send(produced.samples);
                    Ok(true)
                };
                // What stopped the writer, if anything did: the spans come in
                // the order they were folded, and the producer's own failure
                // after the last of them.
                let mut failed = None;
                // The producer on a thread of its own, one span ahead; or
                // still here, where none could be started.
                let left = crate::lane::beside(scope, threads, produce, move |mut produce| {
                    produce(&mut |produced: Result<Produced>| spans.send(produced).is_ok())
                });
                match left {
                    None => {
                        while let Ok(produced) = from_fold.recv() {
                            match write(produced) {
                                Ok(true) => {}
                                Ok(false) => break,
                                Err(why) => {
                                    failed = Some(why);
                                    break;
                                }
                            }
                        }
                    }
                    // No thread: each span is written as soon as it is
                    // folded. Where the writer is done the producer stops at
                    // once; where it failed, after its next hand-over, if it
                    // has one. On its thread the producer has a second buffer
                    // whichever span the writer failed on — the one the span
                    // before it was written from, or for the first the one
                    // never taken out — and folds the span after the failed
                    // one into it if there is one and the read its fold
                    // waits for succeeds. What it hands then, that span or
                    // what stopped its read or fold, is never read: the send
                    // fails, or lands in the channel's empty slot and is
                    // dropped with it. No buffer comes back for another.
                    Some(mut produce) => produce(&mut |produced| {
                        if failed.is_some() {
                            return false;
                        }
                        match write(produced) {
                            Ok(more) => more,
                            Err(why) => {
                                failed = Some(why);
                                true
                            }
                        }
                    }),
                }
                // Whichever end stopped first, the other is waiting on a
                // channel: dropping both is what lets the producer finish
                // rather than block on a buffer that will never come back.
                drop(free);
                drop(from_fold);
                failed.map_or(Ok(()), Err)
            })?;
        }

        // No fold: a unit at a time, straight from the source — read, spread
        // across the elements, given its metadata and its level measured on
        // a thread of its own, a few runs of units ahead of the encoder.
        //
        // The encoder's own stages are already on threads of theirs and what
        // it does on this one is short, so with the reading here too this
        // thread was what an encode waited for once the filter search had
        // moved to a device: five minutes at twelve elements took 1.79 s so
        // and 1.56 s with the reading beside it, 4.65 s and 3.44 s carrying
        // folds; and with the search on the CPU 3.54 s and 3.21 s, 6.69 s
        // and 5.53 s carrying folds.
        //
        // The reader owns everything it touches: the source, the live
        // objects, the level detectors and the count that says when a payload
        // is due. What it decides rides each unit to the encoder, which is
        // told it in the order it always was: the presentations, the payload,
        // the dynamic range, then the samples. The same stream.
        //
        // Where no thread can be started the reader runs on this one and
        // hands each run to the writer as it fills it: the same units
        // written, and the same error said when one fails — only the reader
        // is never more than the run it is filling ahead.
        None => {
            let (runs, from_reader) = std::sync::mpsc::sync_channel::<
                std::result::Result<Vec<Ready>, Stopped>,
            >(RUNS_AHEAD);
            let (free, spare) = std::sync::mpsc::channel::<Vec<Ready>>();
            let input = &config.input;
            let parts = &parts;
            let source = &mut source;
            let block = &mut block;
            let live = &mut live;
            let read = &mut at;
            let units = &mut units;
            let payloads = &mut payloads;
            let folds_due = &mut folds_due;
            let fold_positions = &mut fold_positions;
            let fold_stated = &mut fold_stated;
            let loudness = &mut loudness;

            std::thread::scope(|scope| -> Result<()> {
                // Each run read, or what stopped the reader, goes to `hand`,
                // which says whether the writer wants any more.
                let produce = move |hand: &mut dyn FnMut(
                    std::result::Result<Vec<Ready>, Stopped>,
                ) -> bool| {
                    let mut run: Vec<Ready> = Vec::with_capacity(RUN_UNITS);
                    // Units the writer is done with, to be refilled: a few
                    // runs of memory for the whole encode.
                    let mut used: Vec<Ready> = Vec::new();
                    // A run the writer handed back, its units all taken out
                    // again: the next run is filled into it, so that once
                    // the first few have gone round nothing is allocated.
                    let mut emptied: Option<Vec<Ready>> = None;
                    // What stopped the reader goes after the units read
                    // before it, which are written first.
                    let stop = |run: Vec<Ready>,
                                why: Stopped,
                                hand: &mut dyn FnMut(
                        std::result::Result<Vec<Ready>, Stopped>,
                    ) -> bool| {
                        if run.is_empty() || hand(Ok(run)) {
                            hand(Err(why));
                        }
                    };
                    while *read < limit {
                        let frames = match source.read(block) {
                            Ok(0) => break,
                            Ok(frames) => frames,
                            Err(why) => return stop(run, Stopped::Read(why), hand),
                        };
                        block[frames * source_channels..].fill(0);
                        if used.is_empty()
                            && let Ok(back) = spare.try_recv()
                        {
                            let drained = std::mem::replace(&mut used, back);
                            if drained.capacity() >= RUN_UNITS {
                                emptied = Some(drained);
                            }
                        }
                        let mut ready = used.pop().unwrap_or_else(|| Ready {
                            samples: vec![0i32; frame * elements],
                            frames: 0,
                            presentations: None,
                            payload: None,
                            gains: [None; hz_mlp::format::MAX_SUBSTREAMS],
                        });
                        ready.frames = frames;
                        ready.presentations = None;
                        ready.payload = None;
                        ready.gains = [None; hz_mlp::format::MAX_SUBSTREAMS];

                        // To the end of the unit, so that a keyframe inside
                        // it is stated in it — at its own sample, below — and
                        // not a unit late.
                        let moved = advance(live, parts, *read + frames as u64 - 1);
                        *folds_due |= carries_folds && moved;
                        if *folds_due && units.is_multiple_of(BLOCK_UNITS as u64) {
                            if let Some(presentations) =
                                plain_presentations(live, parts, fold_positions, fold_stated)
                            {
                                if let Some(loudness) = loudness.as_mut() {
                                    loudness.fold(&presentations);
                                }
                                ready.presentations = Some(presentations);
                            }
                            *folds_due = false;
                        }
                        // Spread the master's channels across the elements
                        // the stream carries, leaving the padding silent.
                        ready.samples.fill(0);
                        for (index, part) in parts.iter().enumerate() {
                            let Some(source_channel) = part.source_channel() else {
                                continue;
                            };
                            for sample in 0..frame {
                                ready.samples[sample * elements + index] =
                                    block[sample * source_channels + source_channel];
                            }
                        }
                        if moved || since_payload >= REFRESH {
                            let sample_offset = sample_offset_of(
                                live.iter().map(|entry| (entry.part_index, &entry.state)),
                                parts,
                                *read,
                                frame,
                            );
                            let at = *read + u64::from(sample_offset);
                            let bytes = match programme(live, parts, precision, at).write() {
                                Ok(bytes) => bytes,
                                Err(why) => {
                                    let why = Error::unsupported(input, format!("metadata: {why}"));
                                    return stop(run, Stopped::Metadata(why), hand);
                                }
                            };
                            ready.payload = Some(Stated {
                                bytes,
                                sample_offset,
                            });
                            since_payload = 0;
                            *payloads += 1;
                        } else {
                            since_payload += 1;
                        }
                        if let Some(loudness) = loudness.as_mut() {
                            loudness.measure(&ready.samples, elements, frames, &mut ready.gains);
                        }
                        run.push(ready);
                        *read += frames as u64;
                        *units += 1;
                        // A short unit is the stream's last.
                        if frames < frame {
                            break;
                        }
                        if run.len() == RUN_UNITS {
                            let next = emptied
                                .take()
                                .unwrap_or_else(|| Vec::with_capacity(RUN_UNITS));
                            let full = std::mem::replace(&mut run, next);
                            if !hand(Ok(full)) {
                                return;
                            }
                        }
                    }
                    if !run.is_empty() {
                        hand(Ok(run));
                    }
                };

                // One run written, a unit at a time: whether the writer
                // wants the next one.
                let mut written = 0u64;
                let mut write = |run: std::result::Result<Vec<Ready>, Stopped>| -> Result<bool> {
                    let run = match run {
                        Ok(run) => run,
                        Err(Stopped::Read(why)) => {
                            stream
                                .write_all(&encoder.stop_on_input_error())
                                .map_err(|e| Error::io(&config.out, e))?;
                            return Err(why);
                        }
                        Err(Stopped::Metadata(why)) => return Err(why),
                    };
                    for ready in &run {
                        if let Some(presentations) = &ready.presentations {
                            encoder.set_presentations(presentations);
                        }
                        if let Some(stated) = &ready.payload {
                            encoder.set_evolution_at(
                                OAMD_PAYLOAD,
                                &stated.bytes,
                                stated.sample_offset,
                            );
                        }
                        Loudness::state_gains(&mut encoder, &ready.gains);
                        let tail = ready.frames < frame;
                        emit(
                            &mut encoder,
                            &mut stream,
                            &config.out,
                            &ready.samples,
                            elements,
                            ready.frames,
                            tail,
                        )?;
                        written += ready.frames as u64;
                        if let Some(progress) = &mut progress {
                            progress.at(written);
                        }
                        if tail {
                            return Ok(false);
                        }
                    }
                    let _ = free.send(run);
                    Ok(true)
                };
                // What stopped the writer, if anything did: the runs come in
                // the order they were read, and the reader's own failure
                // after the last of them.
                let mut failed = None;
                // The reader on a thread of its own, or still here, where
                // none could be started.
                let left = crate::lane::beside(scope, threads, produce, move |mut produce| {
                    produce(&mut |run| runs.send(run).is_ok())
                });
                match left {
                    None => {
                        while let Ok(run) = from_reader.recv() {
                            match write(run) {
                                Ok(true) => {}
                                Ok(false) => break,
                                Err(why) => {
                                    failed = Some(why);
                                    break;
                                }
                            }
                        }
                    }
                    // No thread: each run is written as soon as it is read,
                    // and the reader stops where the writer does.
                    Some(mut produce) => produce(&mut |run| match write(run) {
                        Ok(more) => more,
                        Err(why) => {
                            failed = Some(why);
                            false
                        }
                    }),
                }
                // Whichever end stopped first, the other may be waiting on
                // the channel: dropping this end is what lets the reader
                // finish.
                drop(free);
                drop(from_reader);
                failed.map_or(Ok(()), Err)
            })?;
        }
    }

    stream
        .write_all(&encoder.finish(&[]))
        .map_err(|e| Error::io(&config.out, e))?;
    stream.flush().map_err(|e| Error::io(&config.out, e))?;

    let objects = parts
        .iter()
        .filter(|p| matches!(p, Part::Object { .. }))
        .count();
    println!("{}", config.input.display());
    let padding = parts.iter().filter(|p| matches!(p, Part::Absent)).count();
    println!(
        "  programme    {objects} objects{}, {elements} elements{}",
        if parts.iter().any(|p| matches!(p, Part::Lfe { .. })) {
            " and an LFE"
        } else {
            ""
        },
        if padding > 0 {
            format!(", {padding} of them padding")
        } else {
            String::new()
        }
    );
    println!("  encoded      {units} access units, {at} samples");
    println!(
        "  metadata     {payloads} payloads, one every {:.0} units",
        units as f64 / payloads.max(1) as f64
    );
    match (&config.settings.evolution_key, &config.settings.from) {
        (Some(_), Some(from)) => println!(
            "  protection   each payload's frame signed with the key from {}",
            from.display()
        ),
        (Some(_), None) => println!("  protection   each payload's frame signed"),
        (None, _) => println!(
            "  protection   no key configured, so a constant stands in the field; \
             see docs/encode.md"
        ),
    }
    if let Some(fold) = &folded
        && fold.mixer.cost.blocks > 0
    {
        if let Shape::Clustered(_) = &fold.shape {
            println!(
                "  fold         {:.4} mean over the presentations, {:.3} at its worst, \
                 as a fraction of the object's own gains",
                fold.mixer.cost.mean(),
                fold.mixer.cost.worst
            );
        }
        println!(
            "  weighed by   {}",
            match config.mixing.weighing {
                Weighing::Flat => "the plain power, what a meter reads".to_string(),
                Weighing::KWeighted => "the K-weighted power of BS.1770".to_string(),
                Weighing::Perceptual(perception) => format!(
                    "the perceptual importance: what each object adds to the loudness of the \
                     scene over {} ERB-rate bands, {} masker",
                    perception.bands,
                    match perception.masker {
                        hz_cluster::scene::Masker::Global => "a global",
                        hz_cluster::scene::Masker::Local => "a local",
                    }
                ),
            }
        );
        if let Shape::Clustered(clustered) = &fold.shape {
            if clustered.motion.windows() > 0 {
                println!(
                    "  noticed      {:.2} % of the element-windows wobble past the blur, {:.2} % \
                     of what is playing sitting in one; {:.2}°/s of movement the mix never asked \
                     for, against {:.2}°/s it did — see hz_cluster::motion",
                    100.0 * clustered.motion.wobbling(),
                    100.0 * clustered.motion.wobbling_energy(),
                    clustered.motion.invented(),
                    clustered.motion.asked(),
                );
            }
            println!(
                "  held by      {}",
                if config.fold_hold > 0.0 {
                    format!(
                        "a dead band: an element stays where it was unless moving pays {:.0} % of \
                         what staying costs",
                        100.0 * config.fold_hold
                    )
                } else {
                    "nothing: an element moves for any gain the metric sees".to_string()
                }
            );
            let smoothing = clustered.placer.smoothing();
            println!(
                "  steadied by  a hold over {} block{} behind and {} ahead",
                smoothing.behind,
                if smoothing.behind == 1 { "" } else { "s" },
                smoothing.ahead
            );
        }
        match &fold.shape {
            // `inaudible` is the clustering's count over the whole scene, and
            // an overlay never fills it — it judges sources, not objects — so
            // the line read "0.00 objects a block under it" whatever the
            // programme did. What the floor decides here is which blocks a
            // source's guards are counted over, and that is what it says.
            Shape::Clustered(_) => println!(
                "  floor        {:.1} dBFS at the playback level a dialnorm of {:.0} implies; \
                 {:.2} objects a block under it",
                fold.mixer.floor.threshold_dbfs(),
                config.mixing.dialnorm,
                fold.mixer.cost.inaudible as f64 / fold.mixer.cost.blocks as f64
            ),
            Shape::Overlaid(overlaid) => println!(
                "  floor        {:.1} dBFS at the playback level a dialnorm of {:.0} implies; a \
                 source was above it in {:.1} % of the blocks, and is guarded in those",
                fold.mixer.floor.threshold_dbfs(),
                config.mixing.dialnorm,
                100.0 * overlaid.voiced as f64 / fold.mixer.cost.blocks.max(1) as f64
            ),
        }
        if let Shape::Clustered(clustered) = &fold.shape
            && clustered.beds > 0
        {
            println!(
                "  beds         {} channels besides the LFE, {}",
                clustered.beds,
                if clustered.pin_beds {
                    "each pinned to its speaker with an element of its own"
                } else {
                    "free objects of the bed class, sharing the elements"
                }
            );
        }
        if let Shape::Overlaid(overlaid) = &fold.shape {
            overlay::summary(
                overlaid,
                fold.mixer.cost.blocks,
                config.overlaying.beds_first,
            );
        }
        println!(
            "  depth        {} rounded to {} bits{}",
            match &fold.shape {
                Shape::Clustered(_) => "elements",
                Shape::Overlaid(_) => "the elements a source reached",
            },
            config.mixing.fold_depth,
            if config.mixing.fold_depth == 24 {
                ", which is every bit the mix made"
            } else {
                ""
            }
        );

        println!(
            "  headroom     {} blocks where an element's coherent peak was bounded in the fit, {}",
            match &fold.shape {
                Shape::Clustered(clustered) => clustered.placer.bounded(),
                Shape::Overlaid(_) => 0,
            },
            match &fold.mixer.limiter {
                Some(limiter) => format!(
                    "{} blocks where the limiter brought every element down, the mix peaking at \
                     {:.2} of full scale before it",
                    limiter.limited, limiter.peak
                ),
                None => "no limiter".to_string(),
            }
        );
        if fold.levels.clipped > 0 {
            println!(
                "  clipped      {} samples of the mix went outside the codec's domain \
                 and were clamped",
                fold.levels.clipped
            );
        }
    }
    match config.drc {
        Some(Drc::Measured) => println!(
            "  drc          from the measured curve, per presentation, restated every {} units",
            1u32 << DRC_REFRESH
        ),
        Some(Drc::Constant(db)) => println!(
            "  drc          {db:+.2} dB stated on every substream, restated every {} units",
            1u32 << DRC_REFRESH
        ),
        None => println!("  drc          none stated"),
    }
    let refused_folds = if config.presentations {
        let stats = encoder.stats();
        presentations_summary(&stats, source.sample_rate());
        stats.folds_refused
    } else {
        Vec::new()
    };
    println!("  wrote        {}", config.out.display());
    // And what the guards make of it. Last, because it is a verdict on
    // everything above it, and because a caller reading the tail of a log
    // should find the answer there.
    if let Some(fold) = &folded
        && let Shape::Overlaid(overlaid) = &fold.shape
    {
        let remarks = overlay::remarks(
            overlaid,
            &overlay::Totals {
                blocks: fold.mixer.cost.blocks,
                mean: fold.mixer.cost.sum,
                clipped: fold.levels.clipped,
                limiter: fold.mixer.limiter.as_ref(),
            },
            BLOCK_UNITS as f64 * unit_seconds(source.sample_rate()),
        );
        let listed = config.overlaying.passages.as_ref().map_or(Ok(()), |path| {
            overlay::write_passages(
                overlaid,
                BLOCK_UNITS as f64 * unit_seconds(source.sample_rate()),
                at as f64 / f64::from(source.sample_rate()),
                path,
            )
        });
        overlay::verdict(&remarks, &config.out, listed)?;
    }
    if config.strict_presentations && !refused_folds.is_empty() {
        return Err(Error::refused(
            &config.out,
            format!(
                "`--strict-presentations`: {} of the restart intervals carry the leading \
                 elements in place of the folds, the first {} — see the summary",
                refused_folds.len(),
                refused_folds
                    .first()
                    .map(|first| describe_refused(first, source.sample_rate()))
                    .unwrap_or_default()
            ),
        ));
    }
    #[cfg(hz_gpu)]
    if config.gpu == Some(false) {
        _session.workspace.recycle(encoder);
    }
    Ok(())
}

impl Part {
    fn source_channel(&self) -> Option<usize> {
        match self {
            Self::Lfe { source_channel } | Self::Object { source_channel, .. } => {
                Some(*source_channel)
            }
            Self::Absent => None,
        }
    }
}

/// What the master set's tracks are, in the order the stream will carry them
/// — see [`hz_programme::parts_of`].
///
/// The low frequency channel goes first because the payload's own flag says it
/// does: when a programme declares one, it is the first element and everything
/// after it is a dynamic object.
fn parts_of(path: &std::path::Path, source: &Source, folding: bool) -> Result<Vec<Part>> {
    let mut parts = Vec::with_capacity(MIN_ELEMENTS);
    for part in hz_programme::parts_of(path, source)? {
        parts.push(match part {
            hz_programme::Part::Lfe { channel } => Part::Lfe {
                source_channel: channel,
            },
            // A bed channel is an object that never leaves its speaker's
            // place, and the fold decides what to do with it — see [`Beds`].
            hz_programme::Part::Bed {
                channel, position, ..
            } if folding => Part::Object {
                source_channel: channel,
                keyframes: vec![Keyframe {
                    position,
                    mode: hz_cluster::class::BED,
                    ..Keyframe::default()
                }],
                bed: Some(position),
            },
            hz_programme::Part::Bed { name, .. } => {
                return Err(Error::unsupported(
                    path,
                    format!(
                        "`{name}` is a bed channel; a bed other than the LFE is carried only by \
                         a folding encode, `--cluster`"
                    ),
                ));
            }
            hz_programme::Part::Object {
                channel, keyframes, ..
            } => Part::Object {
                source_channel: channel,
                keyframes,
                bed: None,
            },
        });
    }
    // A master with more objects than a stream has elements is exactly what
    // `--cluster` is for, so the cap only applies when nothing is folding
    // them.
    if !folding && parts.len() > hz_mlp::format::MAX_CHANNELS {
        return Err(Error::unsupported(
            path,
            format!(
                "{} elements; an object programme carries at most {}, so this master needs \
                 `--cluster`",
                parts.len(),
                hz_mlp::format::MAX_CHANNELS
            ),
        ));
    }
    // Below nine the fourth substream, which is what carries elements, would
    // have nothing in it. A folding encode says how many elements it wants and
    // does not need padding to reach them.
    while !folding && parts.len() < MIN_ELEMENTS {
        parts.push(Part::Absent);
    }
    Ok(parts)
}

/// Every object as a block takes it: see [`cadence::in_blocks`].
fn in_blocks(parts: &mut [Part], frames: u64) {
    for part in parts {
        if let Part::Object { keyframes, .. } = part {
            *keyframes = cadence::in_blocks(keyframes, cadence::SPAN, frames);
        }
    }
}

/// Every object's path redrawn as the movement behind it: see
/// [`hz_programme::curve`].
fn curve(parts: &mut [Part], sample_rate: u32) {
    let mut redrawn = Redrawn::default();
    for part in parts {
        if let Part::Object {
            keyframes,
            bed: None,
            ..
        } = part
        {
            redrawn.curve(keyframes, sample_rate);
        }
    }
    eprintln!("note: {redrawn}");
}

/// The paths [`curve`] drew, stated as the encode can use them.
///
/// A clustering reads where its objects are at the end of each block, and
/// states nothing of theirs: they go in ramps that end there. Everything else
/// writes the objects themselves, and a payload has one ramp for all it says:
/// they are all stated at moments they share.
///
/// Whether or not anything was redrawn: a path that was redrawn before it got
/// here is in lines as long, or in short ones that fall at a different moment
/// for each object, and it needs both as much.
fn in_step(parts: &mut [Part], source: &Source, clustering: bool) {
    let (sample_rate, frames) = (source.sample_rate(), source.frames());
    if clustering {
        for part in parts {
            if let Part::Object {
                keyframes,
                bed: None,
                ..
            } = part
            {
                *keyframes = cadence::short_ramps(keyframes, cadence::SPAN, frames);
            }
        }
        return;
    }
    let paths: Vec<&[Keyframe]> = parts
        .iter()
        .map(|part| match part {
            Part::Object { keyframes, .. } => &keyframes[..],
            _ => &[],
        })
        .collect();
    let unit = (overlay::block_samples(sample_rate) / BLOCK_UNITS) as u64;
    let stated = cadence::in_step(&paths, unit, cadence::SPAN, frames);
    for (part, stated) in parts.iter_mut().zip(stated) {
        if let Part::Object { keyframes, .. } = part {
            *keyframes = stated;
        }
    }
}

/// Move every element to the state the master gives it at `at`.
///
/// Returns whether anything changed, which is what decides that a payload is
/// worth writing.
fn advance(live: &mut [Live], parts: &[Part], at: u64) -> bool {
    let mut moved = false;
    for entry in live.iter_mut() {
        let Part::Object { keyframes, .. } = &parts[entry.part_index] else {
            continue;
        };
        moved |= path::advance(keyframes, &mut entry.next, &mut entry.state, at);
    }
    moved
}

/// One payload, and the sample of its unit it takes effect at.
#[derive(Clone)]
struct Stated {
    bytes: Vec<u8>,
    /// Where inside the unit the master moved what this states — see
    /// [`sample_offset_of`]. Nought for a fold, whose positions are its own
    /// and decided once a block.
    sample_offset: u32,
}

/// The sample of the unit starting at `unit_start` that a payload stated from
/// these states takes effect at: where inside the unit the master moved what
/// the payload restates.
///
/// One payload states one moment, so the elements that moved inside the unit
/// have to agree on it. On every master seen they do — a reference stream
/// moves everything it moves in a unit at one sample, five, thirteen,
/// twenty-one or twenty-nine into it — and where they do not, the moment most
/// of them moved at is taken, the earliest on a tie, so that what is stated
/// off its sample is the fewest elements by the least. A unit nothing moved
/// in restates a scene already in force, at its start. Only an element with
/// keyframes of its own can have moved; a default state at sample nought is
/// not a move.
fn sample_offset_of<'a>(
    states: impl IntoIterator<Item = (usize, &'a Keyframe)>,
    parts: &[Part],
    unit_start: u64,
    frame: usize,
) -> u32 {
    // The unit at the highest rate the format carries is 160 samples.
    let mut moved = [0u16; 160];
    for (part, state) in states {
        let Some(Part::Object { keyframes, .. }) = parts.get(part) else {
            continue;
        };
        if keyframes.is_empty() || state.sample_pos < unit_start {
            continue;
        }
        let offset = (state.sample_pos - unit_start) as usize;
        if offset < frame.min(moved.len()) {
            moved[offset] += 1;
        }
    }
    let mut chosen = 0usize;
    let mut most = 0u16;
    for (offset, count) in moved.iter().enumerate().take(frame) {
        if *count > most {
            most = *count;
            chosen = offset;
        }
    }
    chosen as u32
}

/// One span of audio, mixed and ready, and what its block of metadata says.
///
/// What crosses from the thread that folds to the thread that writes — or,
/// where there is only the one, from the fold to the writer.
struct Produced {
    frames: usize,
    samples: Vec<i32>,
    /// What each access unit of this span writes, or nothing where it says
    /// what the last one said. Decided by the producer, which is what owns
    /// the count.
    ///
    /// A fold fills only the first: its answer is one for the whole block and
    /// a payload can only ride the unit its ramp starts on. An overlay fills
    /// as many as the master moved something in, because the elements'
    /// metadata is the master's.
    payloads: Vec<Option<Stated>>,
    /// What each presentation of the stream is, over the elements, when this
    /// block moved them enough to be worth restating.
    ///
    /// The folds and not the matrices: the matrices depend on the dead bits,
    /// which only the encoder knows. Computed here because this is where the
    /// elements' positions are — the writer sees samples and has no idea where
    /// they came from.
    presentations: Option<Vec<Presentation>>,
}

/// One access unit of a plain encode, read and spread across the elements,
/// and what is stated with it.
///
/// What crosses from the thread that reads to the thread that writes — or,
/// where there is only the one, from the reader to the writer.
struct Ready {
    samples: Vec<i32>,
    frames: usize,
    /// What each presentation of the stream is, over the elements, when the
    /// master moved them enough to be worth restating.
    presentations: Option<Vec<Presentation>>,
    /// The payload this unit writes, or nothing where it says what the last
    /// one said.
    payload: Option<Stated>,
    /// What each presentation asks of the dynamic range from this unit on,
    /// in decibels, where the level is measured.
    gains: [Option<f64>; hz_mlp::format::MAX_SUBSTREAMS],
}

/// What stopped a plain encode's reader.
enum Stopped {
    /// The source: the encoder is told, so that what it leaves behind does
    /// not depend on what a device still held.
    Read(Error),
    /// The metadata of a unit, which would not serialise.
    Metadata(Error),
}

/// How many access units a plain encode's reader hands its writer at once: a
/// tenth of a second at 48 kHz, a restart interval, so that the two threads
/// meet once an interval rather than at every unit.
const RUN_UNITS: usize = 128;

/// How many runs a plain encode's reader may be ahead of its writer by.
const RUNS_AHEAD: usize = 2;

/// What each presentation states, and the detector that decides it.
///
/// One detector per presentation, held across the whole stream: the level a
/// measured curve answers to is a leaky integral over about 700 ms, which is
/// twenty-six access units, so it cannot be recomputed per unit from nothing.
///
/// # What level, and which curve
///
/// **The level is the one a decoder stopping at that presentation plays.**
/// Where the stream carries folds, that is the fold — every element through
/// the presentation's rows — and not the leading elements, which is what the
/// narrow presentations were before there were folds to carry. Reading the
/// leading elements then measured two quiet objects for a stereo that sums
/// twelve, and the word boosted where the reference cuts: on the programme
/// slice a constant +1.13 dB, 2.67 dB above what the stereo curve asks for at
/// the level a decoder actually hands back.
///
/// **The curve is the one shipped streams state for that presentation.**
/// [`hz_analysis::drc::STEREO`] for a two-channel fold: much steeper than the
/// wide one, because the fewer the channels the more the sum needs holding
/// back. [`hz_analysis::drc::WIDE`] for everything wider, which is also what
/// shipped streams state for their six-channel presentation, and for a
/// two-channel presentation that is not a fold — a copy of two elements has
/// had no summation to hold back.
///
/// # When the word is stated, and why that is early
///
/// The encoder holds a restart interval before writing it and states the word
/// as it stands when the interval is complete, so a word answers to the level
/// at the end of its interval: up to 107 ms ahead of the unit it is stated
/// on. That is what shipped streams do too — their words match the level 80 to
/// 120 ms ahead best, measured with `cargo xtask drc --against` on two
/// reference streams — so it is kept.
struct Loudness {
    detectors: Vec<hz_analysis::drc::Level>,
    /// How many channels each presentation carries, cumulative.
    widths: Vec<usize>,
    /// The narrow presentations' rows over the elements, the latest the
    /// stream was handed, where it carries folds; empty where it does not.
    /// Keep only nonzero sources in their original order. Each row
    /// retains its capacity between position updates.
    folds: Vec<Vec<Vec<(usize, f64)>>>,
}

impl Loudness {
    fn new(widths: &[usize], rate: f64) -> Self {
        Self {
            detectors: widths
                .iter()
                .map(|_| hz_analysis::drc::Level::new(rate))
                .collect(),
            widths: widths.to_vec(),
            folds: Vec::new(),
        }
    }

    /// The presentations the stream was just handed. The narrow ones are what
    /// their levels are measured through from now on; the widest is the
    /// elements, which are measured as they are.
    fn fold(&mut self, presentations: &[Presentation]) {
        let narrow = presentations.len().saturating_sub(1);
        self.folds.resize_with(narrow, Vec::new);
        for (into, presentation) in self.folds.iter_mut().zip(presentations) {
            into.resize_with(presentation.rows.len(), Vec::new);
            for (sparse, row) in into.iter_mut().zip(&presentation.rows) {
                sparse.clear();
                sparse.extend(row.iter().copied().enumerate().filter(|&(_, g)| g != 0.0));
            }
        }
    }

    /// Feed one access unit and state what each presentation now asks for.
    fn state(&mut self, encoder: &mut Encoder, unit: &[i32], elements: usize, frames: usize) {
        let mut gains = [None; hz_mlp::format::MAX_SUBSTREAMS];
        self.measure(unit, elements, frames, &mut gains);
        Self::state_gains(encoder, &gains);
    }

    /// State what [`Loudness::measure`] said each presentation asks for.
    /// Apart from the measuring, which a plain encode does on the thread
    /// that reads.
    fn state_gains(encoder: &mut Encoder, gains: &[Option<f64>; hz_mlp::format::MAX_SUBSTREAMS]) {
        for (substream, gain) in gains.iter().enumerate() {
            if let Some(word) =
                gain.and_then(|gain| hz_mlp::format::DynamicRange::from_db(gain, DRC_REFRESH))
            {
                encoder.set_dynamic_range(substream, Some(word));
            }
        }
    }

    /// Feed one access unit, and say in decibels what each presentation now
    /// asks for.
    ///
    /// The power is summed over the presentation's channels and averaged over
    /// the unit, which is how the curve was measured and so how it has to be
    /// fed.
    fn measure(
        &mut self,
        unit: &[i32],
        elements: usize,
        frames: usize,
        gains: &mut [Option<f64>; hz_mlp::format::MAX_SUBSTREAMS],
    ) {
        if frames == 0 {
            return;
        }
        let mut powers = [0.0; hz_mlp::format::MAX_SUBSTREAMS];
        if !self.folds.is_empty() {
            // Transpose once for all folds. Each lane accumulates the same
            // sources in order. Reduce power in frame then channel order.
            const LANES: usize = 8;
            let mut samples = [[0.0; LANES]; hz_mlp::MAX_CHANNELS];
            let mut outputs = [[0.0; LANES]; hz_mlp::MAX_CHANNELS];
            for group in unit[..frames * elements].chunks(LANES * elements) {
                for (lane, frame) in group.chunks_exact(elements).enumerate() {
                    for (dst, &x) in samples.iter_mut().zip(frame) {
                        dst[lane] = f64::from(x);
                    }
                }
                for (power, rows) in powers.iter_mut().zip(&self.folds) {
                    for (out, row) in outputs.iter_mut().zip(rows) {
                        let mut sums = [0.0; LANES];
                        for &(channel, gain) in row {
                            for (sum, &x) in sums.iter_mut().zip(&samples[channel]) {
                                *sum += gain * x;
                            }
                        }
                        *out = sums;
                    }
                    for lane in 0..group.len() / elements {
                        for out in &outputs[..rows.len()] {
                            let value = out[lane] / FULL_SCALE;
                            *power += value * value;
                        }
                    }
                }
            }
        }
        for (substream, width) in self.widths.iter().enumerate() {
            let width = (*width).min(elements);
            if width == 0 {
                continue;
            }
            let mut power = powers[substream];
            let curve = match self.folds.get(substream) {
                Some(rows) if rows.len() == 2 => hz_analysis::drc::STEREO,
                Some(rows) if !rows.is_empty() => hz_analysis::drc::WIDE,
                _ => {
                    for frame in 0..frames {
                        for channel in 0..width {
                            let value = f64::from(unit[frame * elements + channel]) / FULL_SCALE;
                            power += value * value;
                        }
                    }
                    hz_analysis::drc::WIDE
                }
            };
            let level = self.detectors[substream].feed(power / frames as f64);
            gains[substream] = Some(curve.gain_db(level));
        }
    }
}

/// Hand one access unit to the encoder and write what comes back.
///
/// The last unit of a stream is short and is *kept*: the format pads it and
/// marks how many of its samples to throw away, which is what `finish` writes.
fn emit(
    encoder: &mut Encoder,
    stream: &mut impl Write,
    out: &std::path::Path,
    unit: &[i32],
    elements: usize,
    frames: usize,
    tail: bool,
) -> Result<()> {
    let bytes = if tail {
        encoder.finish(&unit[..frames * elements])
    } else {
        encoder.push(unit)
    };
    stream.write_all(&bytes).map_err(|e| Error::io(out, e))
}

/// Fold one block of object metadata into the elements, and say where they
/// went.
///
/// The scene is the live objects at the *end* of the block: where the master
/// has put each one, how loud it is, at each sample if that changes, and how wide. The
/// clustering decides which elements carry it; [`hz_cluster::mix`] makes their
/// audio, ramping the weights across the block from what the previous one
/// ended at so that a weight changing is a crossfade and not a step — over the
/// same span the payload gives a decoder to ramp its positions across.
///
/// # A block, not an access unit
///
/// This ran once per access unit. Forty samples is a poor estimate of a
/// signal's power, and a payload every forty samples cost +22 % of stream on a
/// master whose fold is the identity. A block is [`BLOCK_UNITS`] of them,
/// which is what the reference's own payloads span.
///
/// The low frequency channel is not clustered. It is a bed: it goes to the
/// first element untouched and the payload says so.
///
/// Returns the payload this block *would* write. Whether it is written is the
/// caller's: an unchanged one is not.
#[allow(clippy::too_many_arguments)]
fn fold_span(
    fold: &mut Fold,
    path: &std::path::Path,
    states: &[(usize, Keyframe)],
    parts: &[Part],
    block: &[i32],
    source_channels: usize,
    frames: usize,
    lfe_channel: Option<usize>,
    elements: usize,
    out: &mut [i32],
) -> Result<Vec<u8>> {
    // The scene, and each object's signal for this block. The buffers are the
    // fold's own and are refilled, not reallocated.
    let pin_beds = matches!(&fold.shape, Shape::Clustered(clustered) if clustered.pin_beds);
    // The elements an overlay keeps, whose gain is in their metadata: weighed as
    // loud as they are, and mixed without it.
    let kept = match &fold.shape {
        Shape::Clustered(_) => 0,
        Shape::Overlaid(overlaid) => overlaid.elements,
    };
    fold.mixer.scene.start();
    fold.mixer.gains.clear();
    fold.mixer.signals.resize_with(states.len(), Vec::new);
    let mut object = 0usize;
    for (part_index, state) in states {
        let Part::Object {
            source_channel,
            bed,
            ..
        } = &parts[*part_index]
        else {
            continue;
        };
        let signal = &mut fold.mixer.signals[object];
        signal.clear();
        signal.reserve(frames);
        let samples = block[*source_channel..].iter().step_by(source_channels);
        let samples = samples.take(frames).map(|s| f64::from(*s) / FULL_SCALE);
        let mut gain = fold.gains.of(*part_index, fold.at);
        signal.extend(samples.clone().enumerate().map(|(sample, value)| {
            let gain = gain.as_mut().map_or(1.0, |gain| gain(sample));
            (value * gain) as f32
        }));
        let faded = gain.is_some();
        let level = if faded { 1.0 } else { state.gain };
        // The energy is not computed here: it is what the clustering is
        // steered by, and two places computing it is two answers. Averaged
        // over a block rather than over forty samples, which is the difference
        // between an estimate and a sample of noise, and weighted the way a
        // listener weighs it — see `hz_cluster::scene`.
        fold.mixer.scene.push(
            &SceneSource {
                position: state.position,
                gain: level,
                size: state.spread,
                importance: state.importance,
                pinned: bed.filter(|_| pin_beds),
                mode: state.mode,
            },
            signal.iter().map(|sample| f64::from(*sample)),
        );
        if faded && *part_index < kept {
            signal.clear();
            signal.extend(samples.map(|value| value as f32));
        }
        fold.mixer.gains.push(level);
        object += 1;
    }
    fold.at += frames as u64;
    fold.mixer.signals.truncate(object);
    // Weighed against each other, now that every object is in — which is a
    // step only the perceptual rule has anything to do in.
    fold.mixer.scene.finish();

    // Which shape this is decides where the weights come from and what the
    // payload says; everything either side of that is the same work.
    match &fold.shape {
        Shape::Clustered(_) => cluster_span(
            fold,
            path,
            block,
            source_channels,
            frames,
            lfe_channel,
            elements,
            out,
        ),
        Shape::Overlaid(_) => overlay_span(
            fold,
            path,
            states,
            parts,
            block,
            source_channels,
            frames,
            lfe_channel,
            elements,
            out,
        ),
    }
}

/// Keep the master's elements and pan its last few objects onto them, for one
/// block — see [`Overlaid::span`], which decides it. This states what a
/// decoder of this stream applies to each element — the gain its payload
/// states, in the whole decibels the syntax carries, which a source added to
/// the element is divided by — and writes what was decided: an element copied
/// from the master's block as it is, or mixed and rounded to `--fold-depth`.
#[allow(clippy::too_many_arguments)]
fn overlay_span(
    fold: &mut Fold,
    path: &std::path::Path,
    states: &[(usize, Keyframe)],
    parts: &[Part],
    block: &[i32],
    source_channels: usize,
    frames: usize,
    lfe_channel: Option<usize>,
    elements: usize,
    out: &mut [i32],
) -> Result<Vec<u8>> {
    let Fold {
        shape,
        mixer,
        gains,
        at,
        quantiser,
        levels,
        ..
    } = fold;
    let Shape::Overlaid(overlaid) = shape else {
        unreachable!("an overlay span over an overlay fold")
    };
    let kept_elements = overlaid.elements;
    let sources = overlaid.sources;
    overlaid.kept.clear();
    overlaid.kept.extend(
        states
            .iter()
            .take(kept_elements)
            .map(|(part_index, state)| match parts[*part_index] {
                Part::Object { .. } => Some(overlay::Kept {
                    position: state.position,
                    stated: stated_gain(state.gain),
                }),
                _ => None,
            }),
    );
    overlaid.voices.clear();
    overlaid.voices.extend(
        states[kept_elements..kept_elements + sources]
            .iter()
            .map(|(_, state)| overlay::Voice::of(state, stated_gain(state.gain))),
    );
    overlaid.faded(gains, *at - frames as u64, frames);
    mixer
        .overlay(
            overlaid,
            overlay::Block {
                first: usize::from(lfe_channel.is_some()),
                elements,
                frames,
            },
            CEILING / FULL_SCALE,
        )
        .map_err(|e| Error::io(path, e))?;

    // Element by element rather than sample by sample: which of the two an
    // element is was decided once for the whole block, so asking again at
    // every sample is a branch a million times a second that always answers
    // the same. Most elements are the copy, which is now a strided run.
    for element in 0..elements {
        match overlaid.copy_from[element] {
            Some(channel) => {
                for sample in 0..frames {
                    out[sample * elements + element] = block[sample * source_channels + channel];
                }
            }
            None => {
                let signal = &mixer.mixed[element];
                for sample in 0..frames {
                    out[sample * elements + element] =
                        quantiser.code(f64::from(signal[sample]), levels);
                }
            }
        }
    }

    // No payload from here. An overlay's element metadata is the master's and
    // the master states it once an access unit, so the producer writes one per
    // unit from `Waiting::units`; building a thirty-third one from the block's
    // last state would be the same bytes computed twice.
    Ok(Vec::new())
}

/// Fold the block's objects into fewer elements, and say where they went.
#[allow(clippy::too_many_arguments)]
fn cluster_span(
    fold: &mut Fold,
    path: &std::path::Path,
    block: &[i32],
    source_channels: usize,
    frames: usize,
    lfe_channel: Option<usize>,
    elements: usize,
    out: &mut [i32],
) -> Result<Vec<u8>> {
    let Fold {
        shape,
        mixer,
        quantiser,
        levels,
        ..
    } = fold;
    let Shape::Clustered(clustered) = shape else {
        unreachable!("a clustering span over a clustering fold")
    };

    // The elements are placed for the energies of the window around this
    // block, so that one moving because a sound *appears* is already there
    // when it does — the geometry is this block's, and only the energy looks
    // around it. See `hz_cluster::smooth`. Every span's energies were
    // recorded as it was read, ahead of the fold, so the window is already
    // in; the last blocks of a stream have less after them, and are placed
    // for what there is.
    let clustering = clustered
        .placer
        .place(mixer.scene.objects())
        .map_err(|why| Error::unsupported(path, why.to_string()))?;

    // What of the elements' movement a listener would notice, on the
    // positions as the stream will carry them rather than as the fold holds
    // them — see `hz_cluster::motion`.
    clustered.written.clear();
    clustered.written.extend(
        clustering
            .positions
            .iter()
            .map(|at| Render::at(*at, clustered.precision).to_master()),
    );
    clustered.carried.clear();
    clustered
        .carried
        .extend((0..clustering.elements()).map(|element| {
            clustering
                .weights
                .iter()
                .zip(mixer.scene.objects())
                .map(|(row, object)| {
                    let weight = row[element];
                    object.energy.max(0.0) * weight * weight
                })
                .sum::<f64>()
        }));
    clustered
        .motion
        .record(&clustered.written, &clustered.carried);

    // The weights ramp from the previous block's, and whatever the bound
    // left goes through a limiter with one gain for every element — see
    // `hz_cluster::headroom`. The limiter counts its own blocks.
    mixer.fold(
        &clustering,
        clustered.placer.previous(),
        frames,
        CEILING / FULL_SCALE,
    );

    // The low frequency channel is *copied*, not mixed, so it is not rounded:
    // the fold is the lossy step and a pass-through is not part of it.
    let first = usize::from(lfe_channel.is_some());
    for sample in 0..frames {
        if let Some(channel) = lfe_channel {
            out[sample * elements] = block[sample * source_channels + channel];
        }
        for (element, signal) in mixer.mixed.iter().enumerate() {
            out[sample * elements + first + element] =
                quantiser.code(f64::from(signal[sample]), levels);
        }
    }

    // What it cost, over every presentation the stream will be played through.
    mixer.judge(&clustering);

    // The whole block to reach the new positions, which is what stops an
    // element's position stepping — the same argument as the weights', and the
    // same span, so a decoder's ramp and the mixer's are one movement.
    let ramp = Ramp::from_samples(frames as u16).unwrap_or(Ramp::Long);
    let payload = clustering
        .to_metadata(lfe_channel.is_some(), 0, ramp, clustered.precision)
        .write()
        .map_err(|why| Error::unsupported(path, format!("metadata: {why}")))?;
    clustered.placer.keep(clustering);
    Ok(payload)
}

/// Whether the elements say what they said at the unit before.
///
/// The cheap half of deciding a payload. Two states that differ still often
/// *write* the same bytes — the wire codes a position to a sixty-second of the
/// room — so this is a fast reject and not the decision: where it says nothing
/// moved, nothing is written and nothing is serialised; where it says
/// something did, the bytes are compared as before and may still turn out
/// equal. The answer is therefore exactly what it was, at a fraction of the
/// work, and on a dub nearly every unit takes the cheap path.
fn held(said: &[Keyframe], states: &[(usize, Keyframe)], watched: &[usize]) -> bool {
    said.len() == watched.len()
        && said
            .iter()
            .zip(watched)
            .all(|(before, &part)| *before == states[part].1)
}

fn remember(said: &mut Vec<Keyframe>, states: &[(usize, Keyframe)], watched: &[usize]) {
    said.clear();
    said.extend(watched.iter().map(|&part| states[part].1));
}

/// The parts whose states say whether an overlay has anything new to state:
/// the ones it states, which are the kept elements and the sources in the
/// spare slots — not the first of the sources, which need not be those.
fn watched(overlaid: &Overlaid) -> Vec<usize> {
    let kept = overlaid.elements;
    let slots = overlaid.slots.iter().map(|index| kept + index);
    (0..kept).chain(slots).collect()
}

/// What an overlay states for its elements at one instant.
///
/// The elements the master brought, each saying exactly what the master said
/// of it, and then the sources that took a spare element, each saying what it
/// says of itself. Nothing here is derived from the fold: an overlay places no
/// element, so its metadata is a copy and not a result — which is why this can
/// be called once an access unit while the mix is decided once a block.
///
/// It has one ramp for all of them, and that is the longest any wants: to
/// arrive late is a slower move than the master wanted, to arrive early a jump
/// it did not. `at` is the sample the payload takes effect at, and a source in
/// a spare element wants what is left of its ramp there: once it has arrived it
/// slows no kept element down, and it stays on its path when one is what the
/// payload is for. Unless a kept element asks for longer: they want the ramp of
/// their last update, over or not. A payload that says what the last one said is not
/// written, so an update that changes nothing leaves them on their way.
///
/// `at` is `None` when every object is stated at moments they all share, as
/// [`curve`] states them: the ramp of the last update is then the sources' as
/// much as the kept elements'.
fn overlay_payload(
    overlaid: &Overlaid,
    path: &std::path::Path,
    parts: &[Part],
    states: &[(usize, Keyframe)],
    precision: Precision,
    at: Option<u64>,
    stated: &mut ObjectAudioMetadata,
) -> Result<Vec<u8>> {
    // The caller's payload, refilled: the one block it holds and that block's
    // element list are the caller's and are reused unit after unit, never
    // taken. What is allocated here is the bytes the payload serialises to,
    // and those are the payload's own — they travel with it to the writer —
    // so a unit in which nothing moved (which `held` decides before this is
    // reached) allocates nothing at all.
    let kept = states[..overlaid.elements]
        .iter()
        .filter(|(part_index, _)| matches!(parts[*part_index], Part::Object { .. }))
        .map(|(_, state)| state.ramp_samples);
    let slotted = overlaid.slots.iter().map(|index| {
        let (_, state) = &states[overlaid.elements + index];
        match at {
            Some(at) => ramp_left(state, at),
            None => state.ramp_samples,
        }
    });
    let ramp = ramp_over(kept.chain(slotted));
    stated.lfe = matches!(parts.first(), Some(Part::Lfe { .. }));
    if stated.blocks.is_empty() {
        stated.blocks.push(Block {
            offset: 0,
            ramp,
            objects: Vec::new(),
        });
    }
    let block = &mut stated.blocks[0];
    block.ramp = ramp;
    block.objects.clear();
    for (part_index, state) in states.iter().take(overlaid.elements) {
        block
            .objects
            .push(object_of(&parts[*part_index], state, precision));
    }
    for index in &overlaid.slots {
        let part = overlaid.elements + index;
        block
            .objects
            .push(object_of(&parts[part], &states[part].1, precision));
    }
    stated
        .write()
        .map_err(|why| Error::unsupported(path, format!("metadata: {why}")))
}

/// Take away the ramps that lead nowhere: those of the updates that say what
/// the one before said, once it has arrived, and of the first, which is where
/// an encode has an element from the start.
///
/// For the sources an overlay may give a spare element, whose ramp is the one
/// of the whole payload: what stands still has no time to ask of the rest.
fn drop_still_ramps(part: &mut Part, precision: Precision) {
    let Part::Object { keyframes, .. } = &*part else {
        return;
    };
    let (mut before, mut arrives) = (None, 0u64);
    let still: Vec<bool> = keyframes
        .iter()
        .map(|k| {
            let now = object_of(part, k, precision);
            let same = before.as_ref().is_none_or(|before| *before == now);
            let still = same && arrives <= k.sample_pos;
            if !still {
                arrives = k
                    .sample_pos
                    .saturating_add(u64::from(ramp_left(k, k.sample_pos)));
            }
            before = Some(now);
            still
        })
        .collect();
    if let Part::Object { keyframes, .. } = part {
        for (k, still) in keyframes.iter_mut().zip(still) {
            if still {
                k.ramp_samples = 0;
            }
        }
    }
}

/// What is left at sample `at` of the ramp of an update, as a payload stated
/// it: one that asked for more than a payload can say has arrived by then.
fn ramp_left(state: &Keyframe, at: u64) -> u32 {
    let gone = at.saturating_sub(state.sample_pos);
    u64::from(state.ramp_samples.min(cadence::LONGEST)).saturating_sub(gone) as u32
}

/// What an element wants of a payload at sample `at`: what is left of its ramp, for
/// one that is on its way to go on as it was. One that is over still counts whole.
fn ramp_on(state: &Keyframe, at: u64) -> u32 {
    match ramp_left(state, at) {
        0 => state.ramp_samples,
        left => left,
    }
}

/// The ramp of a payload whose elements ask for these.
///
/// One ramp covers the whole block, so the longest any element asked for wins:
/// arriving late is a slower move than the master wanted, arriving early is a
/// jump it did not.
fn ramp_over(asked: impl Iterator<Item = u32>) -> Ramp {
    match asked.max().unwrap_or(0) {
        0 => Ramp::None,
        longest => Ramp::Samples(longest.min(cadence::LONGEST) as u16),
    }
}

/// Whether the stream carries the folds `--presentations` asked for, and why
/// the intervals that do not could not.
///
/// An interval whose folds are refused is written with the leading elements
/// in its presentations instead, which is a stream that plays and is lossless
/// and is not what was asked for — so it is said here rather than only under
/// `HZ_FOLD`.
fn presentations_summary(stats: &hz_mlp::encoder::Stats, sample_rate: u32) {
    let refused = stats.folds_asked - stats.folds_carried;
    // Carried only because the outputs other rows already make were written
    // last — see `hz_mlp::hierarchy::Dependents` — which used to be refused.
    let dependents = if stats.folds_with_dependents > 0 {
        format!(
            ", {} of them with outputs the other rows already make written last",
            stats.folds_with_dependents
        )
    } else {
        String::new()
    };
    if stats.folds_asked == 0 {
        println!(
            "  presentations none: the programme is no wider than the widest fold, so the \
             leading elements are its presentations"
        );
    } else if refused == 0 {
        println!(
            "  presentations the folds themselves, in every one of {} restart intervals{dependents}",
            stats.folds_asked
        );
    } else {
        let over = stats.folds_over_the_domain;
        let unwritable = refused - over;
        let mut why = Vec::with_capacity(2);
        if over > 0 {
            why.push(format!(
                "{over} would have left the codec's twenty-four bits"
            ));
        }
        if unwritable > 0 {
            why.push(format!("{unwritable} had rows no cascade could write"));
        }
        println!(
            "  presentations the folds in {} of {} restart intervals{dependents}; the other \
             {refused} carry the leading elements — {} — see HZ_FOLD=1",
            stats.folds_carried,
            stats.folds_asked,
            why.join(" and ")
        );
        for line in refused_runs(&stats.folds_refused, sample_rate, REFUSED_RUNS_LISTED) {
            println!("                {line}");
        }
    }
}

/// How many runs of refused intervals the summary lists before it counts the
/// rest: enough for a programme that refuses in a few places, and a line
/// count that stays readable for one that refuses all through.
const REFUSED_RUNS_LISTED: usize = 12;

/// The refused intervals as lines, consecutive ones refused for the same
/// reason as one: `intervals 260–262, 27.733–28.053 s: the reason`. Past
/// `most` runs, one line counts what is not listed.
fn refused_runs(
    refused: &[hz_mlp::encoder::RefusedFolds],
    sample_rate: u32,
    most: usize,
) -> Vec<String> {
    let mut runs: Vec<(hz_mlp::encoder::RefusedFolds, hz_mlp::encoder::RefusedFolds)> = Vec::new();
    for interval in refused {
        match runs.last_mut() {
            Some((_, last))
                if last.interval + 1 == interval.interval && last.why == interval.why =>
            {
                *last = *interval;
            }
            _ => runs.push((*interval, *interval)),
        }
    }
    let seconds = |frame: u64| frame as f64 / f64::from(sample_rate.max(1));
    let mut lines: Vec<String> = runs
        .iter()
        .take(most)
        .map(|(first, last)| {
            let which = if first.interval == last.interval {
                format!("interval {}", first.interval)
            } else {
                format!("intervals {}–{}", first.interval, last.interval)
            };
            format!(
                "{which}, {:.3}–{:.3} s: {}",
                seconds(first.first_frame),
                seconds(last.first_frame + last.frames),
                first.why
            )
        })
        .collect();
    if runs.len() > most {
        let rest: usize = runs[most..]
            .iter()
            .map(|(first, last)| (last.interval - first.interval + 1) as usize)
            .sum();
        lines.push(format!(
            "and {rest} more intervals in {} more runs",
            runs.len() - most
        ));
    }
    lines
}

/// One refused interval, for a message that names only the first.
fn describe_refused(refused: &hz_mlp::encoder::RefusedFolds, sample_rate: u32) -> String {
    let seconds = |frame: u64| frame as f64 / f64::from(sample_rate.max(1));
    format!(
        "interval {} at {:.3}–{:.3} s, where {}",
        refused.interval,
        seconds(refused.first_frame),
        seconds(refused.first_frame + refused.frames),
        refused.why
    )
}

/// What the stream's presentations are, over the elements it carries.
///
/// A decoder may stop after any substream, and what it gets when it does is a
/// fold of the programme onto the layout that substream's presentation names —
/// 2.0, 5.1, 7.1, and then the elements themselves. The rows are the gains that
/// fold asks for, one row per channel, over the elements as this block's
/// clustering placed them.
///
/// The low frequency element is not folded. It is a bed: it goes to the low
/// frequency channel of any presentation that has one, at unity, and to nothing
/// at all in a presentation that has none — a stereo fold discards it, which is
/// what every stereo fold does.
///
/// `stated` is the gain a decoder gives each positioned element before it
/// renders it, when that is not unity — the master's own, for a stream that
/// carries the master's elements as they are. `None` is unity throughout,
/// which is what an element whose audio a fold has already mixed at its
/// objects' gains states.
fn presentations_of(
    positions: &[[f64; 3]],
    stated: Option<&[f64]>,
    lfe: bool,
) -> Option<Vec<Presentation>> {
    let first = usize::from(lfe);
    let elements = first + positions.len();
    let mut out = Vec::with_capacity(4);
    for layout in [
        Layout::stereo(),
        Layout::surround_5_1(),
        Layout::surround_7_1(),
    ] {
        let width = layout.channels();
        // A presentation as wide as the programme is the programme, and the
        // last one already is.
        if width >= elements {
            return None;
        }
        let fold = ObjectFold::for_layout(&layout).ok()?;
        let low = layout.index_of("LFE1");
        // An element's column at a time: the fold answers for every channel
        // of the layout at once.
        let mut rows = vec![vec![0.0f64; elements]; width];
        let mut gains = vec![0.0f64; width];
        for element in 0..elements {
            if lfe && element == 0 {
                if let Some(low) = low {
                    rows[low][element] = 1.0;
                }
                continue;
            }
            let index = element - first;
            let stated = stated.map_or(1.0, |stated| stated[index]);
            if stated == 0.0 {
                continue;
            }
            fold.gains(positions[index], &mut gains);
            for (row, gain) in rows.iter_mut().zip(&gains) {
                row[element] = gain * stated;
            }
        }
        out.push(Presentation {
            channels: width,
            rows,
        });
    }
    out.push(Presentation {
        channels: elements,
        rows: (0..elements)
            .map(|element| {
                let mut row = vec![0.0; elements];
                row[element] = 1.0;
                row
            })
            .collect(),
    });
    Some(out)
}

/// The presentations of a stream that carries the master's elements as they
/// are: each folded from where the master puts it, at the gain the master
/// states for it, which is what a decoder rendering the elements applies.
///
/// A padding element is silent and folds to nothing, and so does an element
/// the master has switched off. `positions` and `stated` are the caller's, so
/// that restating the folds as the elements move allocates nothing for them.
fn plain_presentations(
    live: &[Live],
    parts: &[Part],
    positions: &mut Vec<[f64; 3]>,
    stated: &mut Vec<f64>,
) -> Option<Vec<Presentation>> {
    let lfe = matches!(parts.first(), Some(Part::Lfe { .. }));
    positions.clear();
    stated.clear();
    for (part, entry) in parts.iter().zip(live).skip(usize::from(lfe)) {
        debug_assert!(std::ptr::eq(part, &parts[entry.part_index]));
        match part {
            Part::Object { .. } => {
                positions.push(entry.state.position);
                stated.push(stated_gain(entry.state.gain));
            }
            Part::Absent => {
                positions.push([0.0; 3]);
                stated.push(0.0);
            }
            // Only ever the first part, which is skipped.
            Part::Lfe { .. } => return None,
        }
    }
    presentations_of(positions, Some(stated), lfe)
}

/// Full scale for the codec's twenty-four bit domain, and its two ends.
const FULL_SCALE: f64 = 8_388_608.0;
const CEILING: f64 = 8_388_607.0;
#[cfg(test)]
const FLOOR: f64 = -8_388_608.0;

/// What the stream states as its dynamic range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Drc {
    /// A gain per access unit, from the curve measured off shipped streams and
    /// the level of each presentation — see [`Loudness`] and `docs/drc.md`.
    Measured,
    /// One gain, stated once and never moved, for a caller that knows better
    /// or is comparing.
    Constant(f64),
}

/// How long a dynamic range word stands, as a power of two access units.
///
/// Seven is 128 units, which is what the reference streams use and what this
/// encoder already restates its object metadata on. The field holds three
/// bits, so seven is also as long as a word may stand at all.
pub const DRC_REFRESH: u32 = hz_mlp::format::DynamicRange::MAX_REFRESH;

/// The passes `--fold-search` will accept.
///
/// Each pass looks half as far as the last, so eight takes the reach from a
/// tenth of the cube to a two-thousand-five-hundred-and-sixtieth — finer than
/// the wire codes a position to, which means the passes past it cannot move an
/// element anywhere the payload could say. Zero declines the search.
pub const FOLD_SEARCHES: std::ops::RangeInclusive<usize> = 0..=8;

/// The depths `--fold-depth` will accept, and why they end where they do.
///
/// Twenty-four is the codec's own domain: there is nothing finer to keep.
///
/// Seventeen is where the *format* stops being able to say what was rounded
/// away. A block declares its dead low bits in a field capped at
/// [`hz_mlp::format::MAX_OUTPUT_SHIFT`] — seven — so twenty-four less seven is
/// the coarsest grid whose zeroes the stream can still decline to write.
/// Rounding below that throws away signal and buys nothing: the eighth dead
/// bit is coded as a zero like any other.
pub const FOLD_DEPTHS: std::ops::RangeInclusive<u32> =
    (24 - hz_mlp::format::MAX_OUTPUT_SHIFT as u32)..=24;

/// The step those bits leave, and the top of the range that lands on it.
///
/// The ceiling matters: rounding a sample near full scale *up* would put it
/// outside the codec's domain, and clamping it back to `CEILING` would leave
/// one sample that is not on the step — which takes the whole block's dead
/// bits with it, for one sample in a hundred million.
const fn fold_step(bits: u32) -> f64 {
    (1u32 << (24 - bits)) as f64
}

/// What every element says at sample `at`.
fn programme(live: &[Live], parts: &[Part], precision: Precision, at: u64) -> ObjectAudioMetadata {
    let lfe = matches!(parts.first(), Some(Part::Lfe { .. }));
    let objects = live
        .iter()
        .map(|entry| object_of(&parts[entry.part_index], &entry.state, precision))
        .collect();

    ObjectAudioMetadata {
        lfe,
        blocks: vec![Block {
            // An access unit is forty samples and the offset counts
            // thirty-twos, so the only offset inside one is the first.
            offset: 0,
            ramp: ramp_of(live, parts, at),
            objects,
        }],
    }
}

/// What one element states, from the master's own keyframe.
///
/// The whole of an element's metadata for a stream that is not folding: where
/// the master put it, how loud it said it was, and how it asked to be
/// rendered. An overlay writes exactly this for the elements it keeps, which
/// is what makes its payload the master's rather than a regeneration of it —
/// unlike `hz_cluster::Clustering::to_metadata`, which states positions the
/// fold settled on and carries no size, snap or zone at all.
fn object_of(part: &Part, state: &Keyframe, precision: Precision) -> Object {
    match part {
        Part::Lfe { .. } => Object {
            active: true,
            gain: Gain::Unity,
            render: None,
        },
        Part::Absent => Object {
            active: false,
            gain: Gain::Silent,
            render: None,
        },
        Part::Object { .. } => Object {
            active: true,
            gain: gain_of(state.gain),
            render: Some(Render {
                size: size_of(state.spread),
                elevation: state.mode.elevation && state.position[2].abs() > f64::EPSILON,
                zones: state.mode.zones,
                screen: state.mode.screen,
                snap: state.mode.snap,
                ..Render::at(state.position, precision)
            }),
        },
    }
}

/// What a decoder will actually apply for an element, in linear amplitude.
///
/// **Not the master's own number.** The syntax carries whole decibels, so an
/// element asking for −5.4 dB is written as −5 and a decoder applies −5. An
/// overlay divides a source's contribution by this gain so that the sum comes
/// out where it was asked for — see `hz_cluster::overlay` — and dividing by
/// the master's un-quantised figure would leave up to half a decibel of the
/// error the compensation exists to remove.
fn stated_gain(linear: f64) -> f64 {
    gain_of(linear)
        .decibels()
        .map_or(0.0, |db| 10f64.powf(f64::from(db) / 20.0))
}

/// The gain in the whole decibels the syntax carries.
fn gain_of(linear: f64) -> Gain {
    if linear <= 1e-5 {
        return Gain::Silent;
    }
    let db = 20.0 * linear.log10();
    if db.abs() < 0.5 {
        return Gain::Unity;
    }
    Gain::Decibels(db.round().clamp(-49.0, 15.0) as i8)
}

/// Object size, which the master carries as a width from 0 to 1.
pub(crate) fn size_of(spread: f64) -> Size {
    if spread <= 0.0 {
        return Size::Point;
    }
    Size::Uniform((spread * 31.0).round().clamp(1.0, 31.0) as u8)
}

/// How long this block takes to arrive, from sample `at`.
fn ramp_of(live: &[Live], parts: &[Part], at: u64) -> Ramp {
    let objects = live
        .iter()
        .filter(|entry| matches!(parts[entry.part_index], Part::Object { .. }));
    ramp_over(objects.map(|entry| ramp_on(&entry.state, at)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hz_io::adm::Time;
    use hz_io::adm::model::{
        AudioBlockFormat, AudioChannelFormat, Frequency, Position, TypeDefinition,
    };
    use hz_programme::source::keyframes_of;

    /// A 7.1 bed and one source after it, as a master being re-voiced brings
    /// them: the low frequency channel first because the payload's flag says
    /// it is, the bed elements after it, and the sources last.
    fn overlay_parts(sources: &[[f64; 3]]) -> Vec<Part> {
        let mut parts = vec![Part::Lfe { source_channel: 0 }];
        for (index, label) in ["L", "R", "C", "Lss", "Rss", "Lrs", "Rrs"]
            .iter()
            .enumerate()
        {
            let position = hz_render::fold::bed_position(label).expect("a bed channel");
            parts.push(Part::Object {
                source_channel: index + 1,
                keyframes: vec![Keyframe {
                    position,
                    mode: hz_cluster::class::BED,
                    ..Keyframe::default()
                }],
                bed: Some(position),
            });
        }
        for (index, position) in sources.iter().enumerate() {
            parts.push(Part::Object {
                source_channel: 8 + index,
                keyframes: vec![Keyframe {
                    position: *position,
                    ..Keyframe::default()
                }],
                bed: None,
            });
        }
        parts
    }

    fn overlay_fold(parts: &[Part], sources: usize, width: usize) -> Fold {
        let elements = parts.len() - sources;
        Fold {
            shape: Shape::Overlaid(Box::new(
                Overlaid::new(
                    std::path::Path::new("a master"),
                    overlay::Setup {
                        sources,
                        elements,
                        slots: Vec::new(),
                        beds: beds_among(parts, elements),
                        declared_beds: parts[..elements]
                            .iter()
                            .filter(|part| matches!(part, Part::Object { bed: Some(_), .. }))
                            .count(),
                        channels: parts[..elements].iter().map(Part::source_channel).collect(),
                        bounds: overlay::Bounds::default(),
                        beds_first: Some(hz_cluster::overlay::BEDS_FIRST),
                        report: None,
                        seconds_a_block: BLOCK_UNITS as f64 * unit_seconds(48_000),
                        passages: true,
                    },
                )
                .expect("an overlay"),
            )),
            mixer: Mixer {
                floor: hz_cluster::floor::Floor::relative_only(),
                ..Mixer::new(48_000.0, Weighing::Flat, -31.0, false, width).expect("a mixer")
            },
            gains: Gains::default(),
            at: 0,
            // Every bit the mix made: a test about what the arithmetic does
            // should not be reading the fold's rounding noise.
            quantiser: Quantiser::new(FULL_SCALE, fold_step(24)),
            levels: Levels::default(),
            last_payload: Vec::new(),
        }
    }

    /// A block of distinct, deliberately low-bit-noisy samples, so that
    /// "unchanged" means unchanged and not merely "close".
    fn noisy_block(channels: usize, frames: usize) -> Vec<i32> {
        (0..channels * frames)
            .map(|n| {
                let n = n as i64;
                (((n * 2_654_435_761) % 4_000_000) - 2_000_000) as i32
            })
            .collect()
    }

    fn states_of(parts: &[Part]) -> Vec<(usize, Keyframe)> {
        parts
            .iter()
            .enumerate()
            .map(|(index, part)| {
                let state = match part {
                    Part::Object { keyframes, .. } => {
                        keyframes.first().copied().unwrap_or_default()
                    }
                    _ => Keyframe::default(),
                };
                (index, state)
            })
            .collect()
    }

    /// **The point of the whole mode.** A centre source lands on the centre
    /// element with weight one, so every other element — the low frequency
    /// channel included — is copied out of the master's block sample for
    /// sample: not summed with a row of zeroes, and above all not rounded to
    /// the fold's depth.
    #[test]
    fn an_element_no_source_reaches_is_copied_bit_for_bit() {
        let parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 256;
        let block = noisy_block(channels, frames);
        let states = states_of(&parts);
        let mut fold = overlay_fold(&parts, 1, elements);
        let mut out = vec![0i32; frames * elements];

        fold_span(
            &mut fold,
            std::path::Path::new("a master"),
            &states,
            &parts,
            &block,
            channels,
            frames,
            Some(0),
            elements,
            &mut out,
        )
        .expect("the span folds");

        let centre = 3usize; // the LFE, then L, R, C
        for element in 0..elements {
            let same = (0..frames).all(|sample| {
                out[sample * elements + element] == block[sample * channels + element]
            });
            if element == centre {
                assert!(!same, "the element the source landed on was not mixed");
            } else {
                assert!(same, "element {element} was not copied through unchanged");
            }
        }
        assert_eq!(fold.levels.clipped, 0);
    }

    /// An element a decoder will turn down by 6 dB has the source's
    /// contribution pushed up by 6 dB before it is added, so that what comes
    /// out of the decoder is the element as it was plus the source at the
    /// level it asked for. Without the compensation a dub would follow every
    /// gain the original mix wrote for something else.
    #[test]
    fn a_sources_share_is_divided_by_the_gain_the_element_states() {
        let mut quiet = overlay_parts(&[[0.0, 1.0, 0.0]]);
        // The centre element, at half amplitude.
        if let Part::Object { keyframes, .. } = &mut quiet[3] {
            keyframes[0].gain = 0.5;
        }
        let loud = overlay_parts(&[[0.0, 1.0, 0.0]]);

        let elements = loud.len() - 1;
        let channels = loud.len();
        let frames = 256;
        let block = noisy_block(channels, frames);

        let run = |parts: &[Part]| -> Vec<i32> {
            let states = states_of(parts);
            let mut fold = overlay_fold(parts, 1, elements);
            let mut out = vec![0i32; frames * elements];
            fold_span(
                &mut fold,
                std::path::Path::new("a master"),
                &states,
                parts,
                &block,
                channels,
                frames,
                Some(0),
                elements,
                &mut out,
            )
            .expect("the span folds");
            out
        };
        let at_unity = run(&loud);
        let at_half = run(&quiet);

        // The element's own audio is the same in both; what differs is the
        // source added to it, which has to be twice as large where the
        // decoder will halve it.
        let centre = 3usize;
        let mut ratio = 0.0f64;
        let mut counted = 0u32;
        for sample in 0..frames {
            let own = f64::from(block[sample * channels + centre]);
            let unity = f64::from(at_unity[sample * elements + centre]) - own;
            let half = f64::from(at_half[sample * elements + centre]) - own;
            if unity.abs() > 1000.0 {
                ratio += half / unity;
                counted += 1;
            }
        }
        assert!(counted > 100, "the source was audible in {counted} samples");
        let ratio = ratio / f64::from(counted);
        assert!(
            (ratio - 2.0).abs() < 0.01,
            "the source went in at {ratio:.4} of its level, not twice it"
        );
    }

    /// An overlay's presentations fold each element at the gain the payload
    /// states for it, as a plain encode's do: a decoder rendering the
    /// elements turns the centre down by 6 dB, so a 2.0, 5.1 or 7.1 that
    /// folded it at unity would play it 6 dB louder than the full programme.
    /// Every master seen states 0 dB throughout, which is how this went
    /// unwired without anything sounding wrong.
    #[test]
    fn an_overlays_folds_take_the_gain_each_element_states() {
        // A 7.1 bed and one overhead object before the source: nine elements,
        // so that every fold is narrower than the programme and is written.
        let wider = || {
            let mut parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
            if let Some(Part::Object { source_channel, .. }) = parts.last_mut() {
                *source_channel += 1;
            }
            parts.insert(
                8,
                Part::Object {
                    source_channel: 8,
                    keyframes: vec![Keyframe {
                        position: [0.0, 0.0, 1.0],
                        ..Keyframe::default()
                    }],
                    bed: None,
                },
            );
            parts
        };
        let mut quiet = wider();
        if let Part::Object { keyframes, .. } = &mut quiet[3] {
            keyframes[0].gain = 0.5;
        }
        let loud = wider();

        let elements = loud.len() - 1;
        let channels = loud.len();
        let frames = 256;
        let block = noisy_block(channels, frames);

        let folds = |parts: &[Part]| -> Vec<Presentation> {
            let states = states_of(parts);
            let mut fold = overlay_fold(parts, 1, elements);
            let mut out = vec![0i32; frames * elements];
            fold_span(
                &mut fold,
                std::path::Path::new("a master"),
                &states,
                parts,
                &block,
                channels,
                frames,
                Some(0),
                elements,
                &mut out,
            )
            .expect("the span folds");
            let positions = fold.positions().expect("an overlay has positions");
            let stated = fold.stated().expect("and gains");
            assert_eq!(stated.len(), positions.len(), "one gain an element");
            presentations_of(positions, fold.stated(), true).expect("wider than every fold")
        };
        let at_unity = folds(&loud);
        let at_half = folds(&quiet);

        let centre = 3usize; // the LFE, then L, R, C
        let six_down = stated_gain(0.5);
        let mut reached = 0;
        for (unity, half) in at_unity.iter().zip(&at_half).take(3) {
            for (row_unity, row_half) in unity.rows.iter().zip(&half.rows) {
                for element in 0..row_unity.len() {
                    let wanted = if element == centre {
                        row_unity[element] * six_down
                    } else {
                        row_unity[element]
                    };
                    assert!(
                        (row_half[element] - wanted).abs() < 1e-12,
                        "{} channels, element {element}: {} against {wanted}",
                        unity.channels,
                        row_half[element]
                    );
                }
                if row_unity[centre] > 0.0 {
                    reached += 1;
                }
            }
        }
        assert!(reached >= 3, "the centre reached a channel of every fold");
    }

    #[test]
    fn batched_levels_match_the_dense_mix_after_movement_and_on_short_tails() {
        let mut meter = Loudness::new(&[2, 6, 8, 16], 1200.0);
        let mut reference = hz_analysis::drc::Level::new(1200.0);
        let samples: Vec<i32> = (0..640i32)
            .map(|i| (i * 93187 % 15485863) - 8000000)
            .collect();
        for frames in (1..=40).cycle().take(240) {
            let rows: Vec<Vec<f64>> = (0..2)
                .map(|r| {
                    (0..16)
                        .map(|c| {
                            if (r + c + frames) % 3 == 0 {
                                0.0
                            } else {
                                ((r + c + frames) as f64).sin()
                            }
                        })
                        .collect()
                })
                .collect();
            let stereo = Presentation { channels: 2, rows };
            let full = Presentation {
                channels: 16,
                rows: Vec::new(),
            };
            let mut power = 0.0;
            for frame in samples.chunks_exact(16).take(frames) {
                for row in &stereo.rows {
                    let mut sum = 0.0;
                    for (g, &x) in row.iter().zip(frame) {
                        sum += g * f64::from(x);
                    }
                    power += (sum / FULL_SCALE) * (sum / FULL_SCALE);
                }
            }
            meter.fold(&[stereo, full]);
            let mut gains = [None; hz_mlp::format::MAX_SUBSTREAMS];
            meter.measure(&samples, 16, frames, &mut gains);
            let level = reference.feed(power / frames as f64);
            assert_eq!(meter.detectors[0].level_db().to_bits(), level.to_bits());
            assert_eq!(
                gains[0].unwrap().to_bits(),
                hz_analysis::drc::STEREO.gain_db(level).to_bits()
            );
        }
    }

    /// With folds, a narrow presentation's word answers to the fold's level
    /// through the curve measured for it — the stereo curve for two channels,
    /// the wide one above — and not to the leading elements. Here the leading
    /// two elements are silent and the rest loud, so reading them would ask
    /// for the wide curve's boost where the fold is loud enough to cut.
    #[test]
    fn a_folds_word_answers_to_the_fold_through_its_own_curve() {
        const ELEMENTS: usize = 12;
        const FRAMES: usize = 40;
        let rate = 48_000.0 / FRAMES as f64;
        // Every element into both channels of the stereo, and each of six
        // channels taking two elements.
        let stereo = Presentation {
            channels: 2,
            rows: vec![vec![0.3; ELEMENTS]; 2],
        };
        let surround = Presentation {
            channels: 6,
            rows: (0..6)
                .map(|channel| {
                    let mut row = vec![0.0; ELEMENTS];
                    row[2 * channel] = 1.0;
                    row[2 * channel + 1] = 1.0;
                    row
                })
                .collect(),
        };
        let identity = |channels: usize| Presentation {
            channels,
            rows: (0..channels)
                .map(|channel| {
                    let mut row = vec![0.0; ELEMENTS];
                    row[channel] = 1.0;
                    row
                })
                .collect(),
        };
        let presentations = [stereo, surround, identity(8), identity(ELEMENTS)];
        let widths = [2, 6, 8, ELEMENTS];

        // The leading two elements silent, the rest a constant at a tenth of
        // full scale.
        let level = 0.1 * FULL_SCALE;
        let mut unit = vec![0i32; FRAMES * ELEMENTS];
        for frame in unit.chunks_exact_mut(ELEMENTS) {
            for sample in &mut frame[2..] {
                *sample = level as i32;
            }
        }
        let sample = f64::from(level as i32) / FULL_SCALE;

        let settle = |loudness: &mut Loudness| {
            let mut gains = [None; hz_mlp::format::MAX_SUBSTREAMS];
            for _ in 0..2_000 {
                loudness.measure(&unit, ELEMENTS, FRAMES, &mut gains);
            }
            gains
        };
        // What a detector fed a constant power settles at, through a curve.
        let settled = |power: f64, curve: hz_analysis::drc::Measured| {
            let mut detector = hz_analysis::drc::Level::new(rate);
            let mut level = 0.0;
            for _ in 0..2_000 {
                level = detector.feed(power);
            }
            curve.gain_db(level)
        };

        let mut folded = Loudness::new(&widths, rate);
        folded.fold(&presentations);
        let gains = settle(&mut folded);
        // Stereo: each channel is 0.3 of ten loud elements.
        let stereo_power = 2.0 * (0.3 * 10.0 * sample).powi(2);
        let wanted = settled(stereo_power, hz_analysis::drc::STEREO);
        assert!(
            (gains[0].unwrap() - wanted).abs() < 1e-9,
            "{:?} against {wanted}",
            gains[0]
        );
        assert!(wanted < 0.0, "a fold this loud is cut, not boosted");
        // Six channels: the first silent, five carrying two loud elements.
        let surround_power = 5.0 * (2.0 * sample).powi(2);
        let wanted = settled(surround_power, hz_analysis::drc::WIDE);
        assert!((gains[1].unwrap() - wanted).abs() < 1e-9);

        // Without folds, the leading elements and the wide curve, as a stream
        // whose narrow presentations are copies of them plays.
        let mut copied = Loudness::new(&widths, rate);
        let gains = settle(&mut copied);
        assert!((gains[0].unwrap() - settled(0.0, hz_analysis::drc::WIDE)).abs() < 1e-9);
        assert!(gains[0].unwrap() > 0.0, "two silent elements are boosted");
    }

    /// **The other half of the point.** What an overlay writes for the
    /// elements it kept is byte for byte what a plain encode of those elements
    /// alone would have written — the master's own metadata, not a
    /// regeneration of it. A clustering cannot do this: it states the
    /// positions its own fold settled on and carries no size, snap or zone at
    /// all.
    #[test]
    fn the_elements_state_exactly_what_the_master_said_of_them() {
        let parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 256;
        let block = noisy_block(channels, frames);
        let states = states_of(&parts);
        let mut fold = overlay_fold(&parts, 1, elements);
        let mut out = vec![0i32; frames * elements];

        fold_span(
            &mut fold,
            std::path::Path::new("a master"),
            &states,
            &parts,
            &block,
            channels,
            frames,
            Some(0),
            elements,
            &mut out,
        )
        .expect("the span folds");
        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        let mut scratch = ObjectAudioMetadata {
            lfe: false,
            blocks: Vec::new(),
        };
        let written = overlay_payload(
            overlaid,
            std::path::Path::new("a master"),
            &parts,
            &states,
            Precision::Standard,
            Some(0),
            &mut scratch,
        )
        .expect("a payload");

        // The same elements through the path that does no folding at all,
        // which is the master's metadata by definition.
        let kept = &parts[..elements];
        let live: Vec<Live> = kept
            .iter()
            .enumerate()
            .map(|(part_index, part)| Live {
                part_index,
                next: 0,
                state: match part {
                    Part::Object { keyframes, .. } => {
                        keyframes.first().copied().unwrap_or_default()
                    }
                    _ => Keyframe::default(),
                },
            })
            .collect();
        let plain = programme(&live, kept, Precision::Standard, 0)
            .write()
            .expect("metadata");
        assert_eq!(written, plain, "the payload is not the master's own");
    }

    /// Run a sequence of blocks through one fold, each with its own source
    /// gain, and give back what each block wrote. Every other test here folds
    /// a single block, which is exactly how the fade below went unseen: it
    /// only exists at the seam between two.
    fn overlay_blocks(
        parts: &[Part],
        sources: usize,
        gains: &[f64],
        frames: usize,
    ) -> (Vec<Vec<i32>>, Vec<i32>, Fold) {
        let elements = parts.len() - sources;
        let channels = parts.len();
        let block = noisy_block(channels, frames);
        let mut fold = overlay_fold(parts, sources, elements);
        let mut written = Vec::new();
        for gain in gains {
            let mut states = states_of(parts);
            for state in states.iter_mut().skip(elements) {
                state.1.gain = *gain;
            }
            let mut out = vec![0i32; frames * elements];
            fold_span(
                &mut fold,
                std::path::Path::new("a master"),
                &states,
                parts,
                &block,
                channels,
                frames,
                Some(0),
                elements,
                &mut out,
            )
            .expect("the span folds");
            written.push(out);
        }
        (written, block, fold)
    }

    /// An element that an overlay keeps is weighed as loud as it is at each sample,
    /// and written without its gain, which its metadata has.
    #[test]
    fn a_kept_element_is_weighed_as_it_fades() {
        let mut parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let update = |sample_pos, gain| Keyframe {
            sample_pos,
            position: [0.0, 1.0, 0.0],
            gain,
            ..Keyframe::default()
        };
        let (kept, elements, channels, frames) = (3, parts.len() - 1, parts.len(), 1280);
        parts[kept] = Part::Object {
            source_channel: kept,
            keyframes: vec![update(0, 1.0), update(960, 0.0)],
            bed: None,
        };
        let block = vec![1 << 20; channels * frames];
        let mut states = states_of(&parts);
        states[kept].1 = update(960, 0.0);
        let mut fold = overlay_fold(&parts, 1, elements);
        let updates = parts.iter().map(|part| match part {
            Part::Object { keyframes, .. } => Some(&keyframes[..]),
            _ => None,
        });
        fold.gains = Gains::new(updates, frames as u64);
        let mut out = vec![0i32; frames * elements];
        fold_span(
            &mut fold,
            std::path::Path::new("a master"),
            &states,
            &parts,
            &block,
            channels,
            frames,
            Some(0),
            elements,
            &mut out,
        )
        .expect("the span folds");
        // The low frequency channel is no object of the scene.
        let objects = fold.mixer.scene.objects();
        let (faded, whole) = (objects[kept - 1].energy, objects[kept - 2].energy);
        assert!((faded / whole - 0.75).abs() < 1e-6, "{faded} {whole}");
        assert!(fold.mixer.signals[kept - 1] == fold.mixer.signals[kept - 2]);
    }

    /// **An element's own audio is never ramped.** A copied element has no row
    /// in the mix matrix, so the block after a source first reaches it the
    /// previous matrix holds a nought on its diagonal and this one a one.
    /// Read as a weight, that fades the programme's own audio up from silence
    /// across the block — a hole and a click in material nobody touched, at
    /// every change of carrier set.
    ///
    /// Two blocks: the source silent in the first, so the centre is copied,
    /// and audible in the second, so it is mixed. The centre's own samples
    /// must be there at full scale from the very first sample of block two.
    #[test]
    fn a_kept_element_does_not_fade_in_when_it_becomes_a_carrier() {
        let parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 1280;
        let centre = 3usize;
        let (written, block, _) = overlay_blocks(&parts, 1, &[0.0, 1.0], frames);

        // Block one: the source is silent, so every element is copied.
        for element in 0..elements {
            assert!(
                (0..frames).all(|sample| written[0][sample * elements + element]
                    == block[sample * channels + element]),
                "element {element} was not copied while the source was silent"
            );
        }

        // Block two: the centre carries the source. Its own audio is whole
        // from the first sample, and so is the source — the weights did not
        // change, so there is nothing to crossfade. A voice fading up over
        // 27 ms at every phrase onset was what zeroing them cost.
        let source = channels - 1;
        let share = |sample: usize| -> f64 {
            let own = f64::from(block[sample * channels + centre]);
            let got = f64::from(written[1][sample * elements + centre]);
            (got - own) / f64::from(block[sample * channels + source])
        };
        let at_first = share(0);
        assert!(
            at_first.abs() > 0.05,
            "the source arrived at {at_first} of itself in the first sample, which is a fade"
        );
        for sample in [1usize, 2, frames / 4, frames / 2, frames - 1] {
            let now = share(sample);
            assert!(
                (now - at_first).abs() < 1e-3,
                "the weight moved across the block: {at_first} at the first sample and {now} \
                 at {sample}, so the source is being ramped when nothing asked it to be"
            );
        }
    }

    /// **A block costs no allocation once the shapes have settled.** A dub is
    /// forty blocks a second for the length of a feature, so a buffer that
    /// grows per block is a buffer that grows a couple of million times.
    ///
    /// Counted as capacity rather than through a global allocator: what is
    /// being asserted is that the fold's own buffers are *reused*, and a
    /// capacity that never changes after the first block is exactly that
    /// statement, without a shim that every other test in the workspace would
    /// then have to live with.
    #[test]
    fn a_block_grows_no_buffer_after_the_first() {
        let parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 1280;
        let block = noisy_block(channels, frames);
        let mut fold = overlay_fold(&parts, 1, elements);
        let mut out = vec![0i32; frames * elements];

        // Vary the source's level so the block alternates between mixing and
        // copying, which is the path that used to reallocate.
        let mut sizes: Vec<Vec<usize>> = Vec::new();
        for turn in 0..24 {
            let mut states = states_of(&parts);
            for state in states.iter_mut().skip(elements) {
                state.1.gain = if turn % 4 < 2 { 1.0 } else { 0.0 };
            }
            fold_span(
                &mut fold,
                std::path::Path::new("a master"),
                &states,
                &parts,
                &block,
                channels,
                frames,
                Some(0),
                elements,
                &mut out,
            )
            .expect("the span folds");
            let Shape::Overlaid(overlaid) = &fold.shape else {
                panic!("an overlay")
            };
            sizes.push(vec![
                overlaid.row.capacity(),
                overlaid.carriers.capacity(),
                overlaid.panned.capacity(),
                overlaid.judged.weights.capacity(),
                overlaid.copy_from.capacity(),
                overlaid.touched.capacity(),
                overlaid.live.capacity(),
                overlaid.resultants.capacity(),
                overlaid.energies.capacity(),
                fold.mixer.from.capacity(),
                fold.mixer.signals.capacity(),
                fold.mixer.gains.capacity(),
            ]);
        }

        // Whatever the first few blocks had to reach, nothing grows after
        // them: the buffers are refilled, not rebuilt.
        let settled = &sizes[3];
        for (turn, sizes) in sizes.iter().enumerate().skip(4) {
            assert_eq!(
                sizes, settled,
                "a buffer grew on block {turn}: {sizes:?} against {settled:?}"
            );
        }
    }

    /// **Silence must not fade the voice.** A source audible, then silent for
    /// a stretch, then audible again — which is every phrase of a dub.
    ///
    /// Through the silence its carriers are copied out of the master whole,
    /// which is the fast path; and when it comes back it comes back at full
    /// weight in the first sample, because its weights were never touched.
    /// Zeroing them while silent made the fast path work and put a 27 ms fade
    /// on every onset. What decides an element is copied is now whether a
    /// source reaching it was *audible*, not what its weights say.
    #[test]
    fn a_voice_returning_after_a_pause_is_not_faded_in() {
        let parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 1280;
        let centre = 3usize;
        // Ten blocks of voice, ten of silence, ten of voice: a phrase, a
        // pause, a phrase.
        let mut levels = vec![1.0; 10];
        levels.extend(std::iter::repeat_n(0.0, 10));
        levels.extend(std::iter::repeat_n(1.0, 10));
        let (written, block, _) = overlay_blocks(&parts, 1, &levels, frames);

        // The blocks inside the silence — all but the first, which still
        // carries the previous block's mix — are copied, every element of
        // them, sample for sample.
        for silent in 11..=19 {
            for element in 0..elements {
                assert!(
                    (0..frames).all(|sample| written[silent][sample * elements + element]
                        == block[sample * channels + element]),
                    "block {silent} element {element} was not copied through the silence"
                );
            }
        }

        // And the voice comes back whole in the first sample of block twenty,
        // at exactly the weight it had before the pause: the pause changed
        // nothing about where the voice goes, so the fit's answer — and the
        // hysteresis it was holding — are the ones it left with.
        let source = channels - 1;
        let share = |turn: usize, sample: usize| -> f64 {
            let own = f64::from(block[sample * channels + centre]);
            let got = f64::from(written[turn][sample * elements + centre]);
            (got - own) / f64::from(block[sample * channels + source])
        };
        let before = share(9, frames - 1);
        let at_first = share(20, 0);
        let settled = share(20, frames - 1);
        assert!(
            (at_first - before).abs() < 1e-3,
            "the voice came back at {at_first} of itself against {before} before the pause, \
             which is a fade at the onset"
        );
        assert!(
            (at_first - settled).abs() < 1e-3,
            "the weight walked across the block after the pause: {at_first} then {settled}"
        );
    }

    /// **The silence of a dub is not a gain of nought.** Every other silence
    /// test here mutes the source by its gain, and `hz_cluster::mix::mix`
    /// skips a row whose gain is nought, so the block that stops carrying it
    /// comes out bit-exact. A separated voice track is not like that: its
    /// gain is one and its "silence" is a residual a few steps above zero,
    /// under the audibility floor but not nothing. That block is mixed —
    /// `w · residual` is added and the element is rounded to `--fold-depth`
    /// — and only the block after it is copied. So the bound on what a pause
    /// costs is: **one block of `w · residual`, then nothing**, and this pins
    /// both halves at the depth the dub is encoded at.
    #[test]
    fn a_residual_under_the_floor_costs_one_mixed_block_and_then_nothing() {
        let parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 1280;
        let centre = 3usize;
        let source = channels - 1;
        let loud = noisy_block(channels, frames);
        // The same programme with the source down to a residual: a few
        // steps either side of nought, some hundred decibels under the
        // elements around it, which is under the floor.
        let mut faint = loud.clone();
        for sample in 0..frames {
            faint[sample * channels + source] = loud[sample * channels + source].rem_euclid(7) - 3;
        }
        let residual = faint
            .iter()
            .skip(source)
            .step_by(channels)
            .map(|v| v.abs())
            .max()
            .unwrap_or(0);
        assert!(residual > 0 && residual <= 3, "a residual, not silence");

        let mut fold = overlay_fold(&parts, 1, elements);
        // The room's own floor, as an encode has it: the other tests here
        // decline it because they silence by gain, and this one is about a
        // source that is quiet rather than off.
        fold.mixer.floor = hz_cluster::floor::Floor::for_dialnorm(-31.0);
        let states = states_of(&parts);
        let mut written = Vec::new();
        for block in [&loud, &faint, &faint] {
            let mut out = vec![0i32; frames * elements];
            fold_span(
                &mut fold,
                std::path::Path::new("a master"),
                &states,
                &parts,
                block,
                channels,
                frames,
                Some(0),
                elements,
                &mut out,
            )
            .expect("the span folds");
            written.push(out);
        }

        // Block one: the source is under the floor but the block before was
        // not, so the centre is mixed — its own samples plus the weight times
        // the residual, which is within a few steps of its own samples and
        // not, in general, exactly them.
        let apart = |turn: usize| -> i64 {
            (0..frames)
                .map(|sample| {
                    i64::from(written[turn][sample * elements + centre])
                        - i64::from(faint[sample * channels + centre])
                })
                .map(i64::abs)
                .max()
                .unwrap_or(0)
        };
        let first = apart(1);
        assert!(
            first <= i64::from(residual) + 1,
            "the first faint block strayed {first} steps, more than the residual it carried"
        );
        // Block two: the source was under the floor in this block and the
        // one before, so the centre is copied — bit-exact, residual and all.
        assert_eq!(apart(2), 0, "the second faint block was not copied whole");
    }

    /// The mirror: an element that stops being a carrier is copied whole from
    /// its first sample, because the weight ramping to nothing belongs to the
    /// last block that mixed it and not to the first that copies it.
    #[test]
    fn a_kept_element_is_whole_again_from_the_first_sample_it_is_copied() {
        let parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 1280;
        let centre = 3usize;
        // Audible, then silent for two blocks: the first silent block still
        // mixes (the weight ramps down across it), the second copies.
        let (written, block, _) = overlay_blocks(&parts, 1, &[1.0, 0.0, 0.0], frames);

        assert!(
            (0..frames).all(|sample| written[2][sample * elements + centre]
                == block[sample * channels + centre]),
            "the centre was not copied whole once the source had gone"
        );
        // And the block between — mixed, because the source was audible in the
        // one before it — is **bit-exact** too, every sample of it. There is
        // no residual to tolerate: a source under the floor contributes
        // `w · 0` whatever its weights are, and `hz_cluster::mix::mix` skips a
        // row whose gain is nought outright. This once allowed four steps of
        // slack; it does not need any.
        assert!(
            (0..frames).all(|sample| written[1][sample * elements + centre]
                == block[sample * channels + centre]),
            "the block that stopped carrying the source is not its own audio exactly"
        );
    }

    /// **A pause is not movement.** A static source, audible then silent then
    /// audible again, over carriers that never move: the ruler must say
    /// nothing wobbled.
    ///
    /// It used to say a great deal. `Motion` judges a window by the loudest
    /// the source got anywhere in it, so a window straddling a phrase boundary
    /// was judged — and the silent blocks pushed the direction the source
    /// *asked* for while the voiced ones pushed where its carriers actually
    /// put it, which is an out-and-back of twice the drift at every onset and
    /// release. The 5 % refusal was reachable with nothing moving at all.
    #[test]
    fn a_pause_is_not_movement() {
        let parts = overlay_parts(&[[-1.0, -0.4, 0.0]]);
        let frames = 1280;
        // Ten blocks voiced, ten silent, ten voiced. The carriers are the bed
        // and never move, so any wobble the ruler finds is invented.
        let mut gains = Vec::new();
        gains.extend(std::iter::repeat_n(1.0, 10));
        gains.extend(std::iter::repeat_n(0.0, 10));
        gains.extend(std::iter::repeat_n(1.0, 10));
        let (_, _, fold) = overlay_blocks(&parts, 1, &gains, frames);

        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        assert!(
            overlaid.motion.windows() > 0,
            "no window was ever judged, so this test proves nothing"
        );
        assert_eq!(
            overlaid.motion.wobbling(),
            0.0,
            "a pause was read as movement over {} windows",
            overlaid.motion.windows()
        );
        assert_eq!(overlaid.motion.invented(), 0.0);
    }

    /// Every element down the left side and a source after them: put at
    /// [`HARD_RIGHT`], the fit cannot place it, so every block it is heard in
    /// is past the drift bound.
    fn left_side_parts() -> Vec<Part> {
        let mut parts = vec![Part::Lfe { source_channel: 0 }];
        for (index, label) in ["L", "Lss", "Lrs"].iter().enumerate() {
            let position = hz_render::fold::bed_position(label).expect("a bed channel");
            parts.push(Part::Object {
                source_channel: index + 1,
                keyframes: vec![Keyframe {
                    position,
                    mode: hz_cluster::class::BED,
                    ..Keyframe::default()
                }],
                bed: Some(position),
            });
        }
        parts.push(Part::Object {
            source_channel: 4,
            keyframes: vec![Keyframe {
                position: HARD_RIGHT,
                ..Keyframe::default()
            }],
            bed: None,
        });
        parts
    }

    const HARD_RIGHT: [f64; 3] = [1.0, 0.0, 0.0];

    /// Fold `blocks` blocks through one overlay of `parts`, whose last
    /// `sources` objects are the sources, with the fallback off so the drift
    /// stays where the fit put it; `set` shapes each block's states, by the
    /// block's index. And what each block wrote.
    fn fold_blocks(
        parts: &[Part],
        sources: usize,
        masking: f64,
        blocks: usize,
        set: impl Fn(usize, &mut [(usize, Keyframe)]),
    ) -> (Fold, Vec<Vec<i32>>) {
        let elements = parts.len() - sources;
        let mut fold = overlay_fold(parts, sources, elements);
        if let Shape::Overlaid(overlaid) = &mut fold.shape {
            overlaid.bounds.fallback = false;
            overlaid.bounds.masking = masking;
        }
        let frames = 1280;
        let block = noisy_block(parts.len(), frames);
        let mut written = Vec::new();
        for index in 0..blocks {
            let mut states = states_of(parts);
            set(index, &mut states);
            let mut out = vec![0i32; frames * elements];
            fold_span(
                &mut fold,
                std::path::Path::new("a master"),
                &states,
                parts,
                &block,
                parts.len(),
                frames,
                Some(0),
                elements,
                &mut out,
            )
            .expect("the span folds");
            written.push(out);
        }
        (fold, written)
    }

    /// Fold one block per entry of `blocks` through one overlay of
    /// [`left_side_parts`], the source at that gain and asking to be there.
    fn fold_adrift(blocks: &[(f64, [f64; 3])], masking: f64) -> (Fold, Vec<Vec<i32>>) {
        let parts = left_side_parts();
        let elements = parts.len() - 1;
        fold_blocks(&parts, 1, masking, blocks.len(), |index, states| {
            let (gain, position) = blocks[index];
            for state in states.iter_mut().skip(elements) {
                state.1.gain = gain;
                state.1.position = position;
            }
        })
    }

    /// And a pause ends a **run**: two stretches of drift either side of one
    /// are two runs, not a single long one. A run is what refuses on its own,
    /// whatever the share, so joining two across a silence would refuse a
    /// programme for a fault it does not have.
    #[test]
    fn a_pause_ends_a_run_of_drift() {
        // Three blocks adrift, one silent, three adrift: the longest run is
        // three, not six.
        let gains = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0];
        let blocks: Vec<_> = gains.iter().map(|gain| (*gain, HARD_RIGHT)).collect();
        let (fold, _) = fold_adrift(&blocks, overlay::OVERLAY_MASKING);

        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        assert!(overlaid.over_drift >= 6, "the source was not adrift at all");
        assert_eq!(
            overlaid.worst_run, 3,
            "the silence did not end the run: it reached {}",
            overlaid.worst_run
        );
        // Two runs of three: the first is the one named, ending on its third
        // block, so that a refusal points at where it started going wrong.
        assert_eq!(
            overlaid.worst_run_at,
            Some(overlay::RunAt {
                source: 0,
                first: 0,
                last: 2
            })
        );
    }

    /// The passages say what the guards counted, block for block, whose it
    /// was and how far it went, and are written in the programme's seconds.
    #[test]
    fn every_passage_past_a_bound_is_written() {
        // Two blocks adrift, forty silent, one adrift: more than a second
        // apart, so two passages.
        let mut blocks = vec![(1.0, HARD_RIGHT); 2];
        blocks.extend(std::iter::repeat_n((0.0, HARD_RIGHT), 40));
        blocks.push((1.0, HARD_RIGHT));
        let (fold, _) = fold_adrift(&blocks, overlay::OVERLAY_MASKING);
        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        let passages = overlaid.passages.as_ref().expect("asked for").list();
        let of = |bound| {
            passages
                .iter()
                .filter(move |passage| passage.bound == bound)
        };
        let drift: Vec<_> = of(overlay::Bound::Drift)
            .map(|passage| (passage.source, passage.first, passage.last))
            .collect();
        assert_eq!(drift, [(Some(0), 0, 1), (Some(0), 42, 42)]);
        let counted = |bound| of(bound).map(|passage| passage.blocks).sum::<u64>();
        assert_eq!(counted(overlay::Bound::Drift), overlaid.over_drift);
        assert_eq!(counted(overlay::Bound::Cost), overlaid.over_cost);
        assert!(of(overlay::Bound::Cost).all(|passage| passage.source == Some(0)));

        let path = crate::fixtures::scratch("encode", "overlay-passages").join("passages.tsv");
        let block = BLOCK_UNITS as f64 * unit_seconds(48_000);
        overlay::write_passages(overlaid, block, 43.0 * block, &path).expect("the list is written");
        let text = std::fs::read_to_string(&path).expect("the list is read");
        let mut lines = text.lines();
        assert_eq!(
            lines.next(),
            Some("bound\tsource\tfrom\tto\tpast\tworst\tat\tlimit")
        );
        assert_eq!(lines.count(), passages.len());
        let last = text
            .lines()
            .rfind(|line| line.starts_with("drift"))
            .expect("a drift passage");
        let fields: Vec<&str> = last.split('\t').collect();
        assert_eq!(fields[1..5], ["1", "1.120000", "1.146667", "0.026667"]);
        assert_eq!(fields[6..], ["1.120000", "30"]);
    }

    /// What the drift guard refuses, if anything: the remarks on where a
    /// source is, which all say how far it was from where it asked to be.
    fn drift_refusals(fold: &Fold) -> Vec<String> {
        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        let totals = overlay::Totals {
            blocks: overlaid.reported_blocks,
            mean: 0.0,
            clipped: 0,
            limiter: None,
        };
        overlay::remarks(overlaid, &totals, BLOCK_UNITS as f64 * unit_seconds(48_000))
            .into_iter()
            .filter(|remark| remark.refused && remark.said.contains("from where it asked to be"))
            .map(|remark| remark.said)
            .collect()
    }

    /// **A masked voice is not judged on where it is.** The same source,
    /// adrift for longer than a refused run, thirty decibels under the
    /// elements and then ten: masked, nobody can hear where it is and the
    /// guard passes it; ten under, it is heard and refused. With the margin
    /// declined the masked one is refused as it always was. And the mix is
    /// the same bit for bit whatever the margin, because only the count
    /// changes: a masked voice is still a voice.
    #[test]
    fn a_masked_source_is_not_judged_on_where_it_is() {
        let blocks = 80;
        let at = |decibels: f64| vec![(10f64.powf(decibels / 20.0), HARD_RIGHT); blocks];

        let (masked, written) = fold_adrift(&at(-30.0), overlay::OVERLAY_MASKING);
        let Shape::Overlaid(overlaid) = &masked.shape else {
            panic!("an overlay")
        };
        assert_eq!(overlaid.drifted, blocks as u64, "the source was audible");
        assert_eq!(overlaid.exposed, 0, "a masked block was judged");
        assert_eq!((overlaid.over_drift, overlaid.worst_run), (0, 0));
        assert_eq!(overlaid.worst_run_at, None);
        assert!(
            overlaid.worst_drift > overlay::OVERLAY_DRIFT,
            "the source was not adrift, so this proves nothing"
        );
        assert_eq!(drift_refusals(&masked), Vec::<String>::new());

        let (declined, unmasked) = fold_adrift(&at(-30.0), 0.0);
        assert_eq!(written, unmasked, "the margin changed what was written");
        assert_eq!(drift_refusals(&declined).len(), 1);

        let (heard, _) = fold_adrift(&at(-10.0), overlay::OVERLAY_MASKING);
        let Shape::Overlaid(overlaid) = &heard.shape else {
            panic!("an overlay")
        };
        assert_eq!(overlaid.exposed, blocks as u64);
        assert_eq!(overlaid.worst_run, blocks as u64);
        assert_eq!(drift_refusals(&heard).len(), 1);
    }

    /// **A masked block inside a run neither extends it nor ends it**, and
    /// the stretch named says how long of it the source was masked in. A
    /// masked block that shows the source back in place does end it: where
    /// the carriers put a source is geometry, whatever its level.
    #[test]
    fn a_masked_block_holds_a_run_unless_the_source_is_back() {
        let heard = (10f64.powf(-10.0 / 20.0), HARD_RIGHT);
        let masked = (10f64.powf(-30.0 / 20.0), HARD_RIGHT);
        let left = hz_render::fold::bed_position("L").expect("a bed channel");
        let back = (10f64.powf(-30.0 / 20.0), left);

        let (fold, _) = fold_adrift(
            &[heard, heard, heard, masked, masked, heard, heard, heard],
            overlay::OVERLAY_MASKING,
        );
        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        assert_eq!(overlaid.worst_run, 6, "two masked blocks broke the run");
        let at = overlaid.worst_run_at.expect("a run");
        assert_eq!((at.first, at.last), (0, 7));
        let block = BLOCK_UNITS as f64 * unit_seconds(48_000);
        assert_eq!(
            at.when(overlaid.worst_run, block),
            "from 0:00:00.0 to 0:00:00.2, not counting the 0.1 s it was masked in"
        );

        let (fold, _) = fold_adrift(
            &[heard, heard, heard, back, heard, heard, heard],
            overlay::OVERLAY_MASKING,
        );
        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        assert_eq!(
            overlaid.worst_run, 3,
            "the source came back in place and the run went on"
        );
    }

    /// **A masked block with nowhere to go holds a drift run too.** It has
    /// not shown the source back in place, so it is no more a break than a
    /// masked block adrift is. Two sources: the first adrift and heard,
    /// except for one block in which every element is muted and it is
    /// masked under the second, which sits at the left front and is the
    /// loudest thing left. Ending the run there split one refusable run into
    /// two that each pass.
    #[test]
    fn a_masked_block_with_no_carrier_holds_a_drift_run() {
        let mut parts = left_side_parts();
        let left = hz_render::fold::bed_position("L").expect("a bed channel");
        parts.push(Part::Object {
            source_channel: 5,
            keyframes: vec![Keyframe {
                position: left,
                ..Keyframe::default()
            }],
            bed: None,
        });
        let elements = parts.len() - 2;
        let muted = 3;
        let (fold, _) = fold_blocks(&parts, 2, overlay::OVERLAY_MASKING, 7, |index, states| {
            let quiet = if index == muted { -30.0 } else { -10.0 };
            states[elements].1.gain = 10f64.powf(quiet / 20.0);
            if index == muted {
                for state in &mut states[1..elements] {
                    state.1.gain = 0.0;
                }
            }
        });
        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        assert_eq!(overlaid.stranded, 2, "both sources had nowhere to go once");
        assert_eq!(
            overlaid.over_stranded, 1,
            "only the loud source was judged stranded"
        );
        assert_eq!(
            overlaid.worst_run, 6,
            "the masked block with no carrier broke the run"
        );
        assert_eq!(
            overlaid.worst_run_at,
            Some(overlay::RunAt {
                source: 0,
                first: 0,
                last: 6
            })
        );
    }

    /// **A dub's master declares no bed.** A programme decoded back out of a
    /// delivery stream carries its 7.1 bed as ordinary objects that never
    /// leave their speakers' places, and declares only the low frequency
    /// channel — so every mechanism that asks "is this a bed?" was inert on
    /// the one input this mode exists for. They are worked out instead.
    #[test]
    fn a_bed_that_the_master_never_declared_is_still_a_bed() {
        // The same seven places, as plain objects with one static keyframe
        // each: what `truehdd decode` hands back.
        let mut parts = vec![Part::Lfe { source_channel: 0 }];
        for (index, label) in ["L", "R", "C", "Lss", "Rss", "Lrs", "Rrs"]
            .iter()
            .enumerate()
        {
            parts.push(Part::Object {
                source_channel: index + 1,
                keyframes: vec![Keyframe {
                    position: hz_render::fold::bed_position(label).expect("a place"),
                    ..Keyframe::default()
                }],
                bed: None,
            });
        }
        // An object that is still but nowhere near a speaker: not a bed.
        parts.push(Part::Object {
            source_channel: 8,
            keyframes: vec![Keyframe {
                position: [0.4, 0.3, 0.2],
                ..Keyframe::default()
            }],
            bed: None,
        });
        // And one that visits a speaker's place but moves: not a bed either.
        parts.push(Part::Object {
            source_channel: 9,
            keyframes: vec![
                Keyframe {
                    position: [0.0, 1.0, 0.0],
                    ..Keyframe::default()
                },
                Keyframe {
                    sample_pos: 4800,
                    position: [0.0, -1.0, 0.0],
                    ..Keyframe::default()
                },
            ],
            bed: None,
        });

        let beds = beds_among(&parts, parts.len());
        assert!(!beds[0], "the low frequency channel is not panned onto");
        for element in 1..=7 {
            assert!(
                beds[element],
                "element {element} is at a speaker's place and still"
            );
        }
        assert!(!beds[8], "a still object away from a speaker is not a bed");
        assert!(
            !beds[9],
            "an object that moves is not a bed, wherever it starts"
        );
    }

    /// And the carriers say so, so that the beds-first preference and the
    /// fallback have something to work with on a real dub.
    #[test]
    fn the_carriers_of_an_undeclared_bed_are_marked_as_beds() {
        let mut parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        // Strip every declaration: the positions stay, the claim goes.
        for part in parts.iter_mut() {
            if let Part::Object { bed, .. } = part {
                *bed = None;
            }
        }
        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 256;
        let block = noisy_block(channels, frames);
        let states = states_of(&parts);
        let mut fold = overlay_fold(&parts, 1, elements);
        let mut out = vec![0i32; frames * elements];
        fold_span(
            &mut fold,
            std::path::Path::new("a master"),
            &states,
            &parts,
            &block,
            channels,
            frames,
            Some(0),
            elements,
            &mut out,
        )
        .expect("the span folds");

        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        assert_eq!(overlaid.declared_beds, 0, "the master declares none");
        assert_eq!(
            overlaid.carriers.iter().filter(|c| c.bed).count(),
            7,
            "the seven bed channels were not recognised without a declaration"
        );
    }

    /// And they are used as beds, which is the half that matters. A source
    /// between the left side and the left rear, on a master that declares no
    /// bed at all and has a moving object sitting on the source, goes to the
    /// two beds either side of it and to nothing else.
    ///
    /// This is the case the whole of `beds_among` exists for: before it, the
    /// preference had no bed to prefer, and the object took the voice.
    #[test]
    fn an_undeclared_bed_still_wins_a_source_from_a_moving_object() {
        let mut parts = overlay_parts(&[]);
        // The object that would otherwise take it, sitting exactly on the
        // source, and then the source.
        let between = [-1.0, -0.5, 0.0];
        parts.push(Part::Object {
            source_channel: 8,
            keyframes: vec![
                Keyframe {
                    position: between,
                    ..Keyframe::default()
                },
                // It moves, so it is not mistaken for a bed itself.
                Keyframe {
                    sample_pos: 4800,
                    position: [0.9, 0.9, 0.0],
                    ..Keyframe::default()
                },
            ],
            bed: None,
        });
        parts.push(Part::Object {
            source_channel: 9,
            keyframes: vec![Keyframe {
                position: between,
                ..Keyframe::default()
            }],
            bed: None,
        });
        // Every declaration stripped: this is the shape a decoded master has.
        for part in parts.iter_mut() {
            if let Part::Object { bed, .. } = part {
                *bed = None;
            }
        }

        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 256;
        let block = noisy_block(channels, frames);
        let states = states_of(&parts);
        let mut fold = overlay_fold(&parts, 1, elements);
        let mut out = vec![0i32; frames * elements];
        fold_span(
            &mut fold,
            std::path::Path::new("a master"),
            &states,
            &parts,
            &block,
            channels,
            frames,
            Some(0),
            elements,
            &mut out,
        )
        .expect("the span folds");

        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        let moving = elements - 1;
        assert!(
            overlaid.previous[0][moving] < 1e-9,
            "the moving object took {} of a source the beds reach",
            overlaid.previous[0][moving]
        );
        let carried: Vec<usize> = (0..elements)
            .filter(|element| overlaid.previous[0][*element] != 0.0)
            .collect();
        assert!(
            !carried.is_empty() && carried.len() <= 2,
            "the source went to {} elements: {carried:?}",
            carried.len()
        );
        for element in &carried {
            assert!(
                overlaid.beds[*element],
                "element {element} carried the source and is not a bed"
            );
        }
    }

    /// A source that took a spare element of its own is **not folded** — it
    /// *is* an element, carried whole and rendered from its own place — so
    /// judging its unused pan let something that costs nothing by
    /// construction push the guards around. Fourteen elements and three
    /// sources: two take slots, one is panned, and only the panned one is
    /// measured.
    #[test]
    fn a_source_with_an_element_of_its_own_is_not_judged_as_though_it_were_folded() {
        let mut parts = overlay_parts(&[]);
        for index in 0..6 {
            parts.push(Part::Object {
                source_channel: 8 + index,
                keyframes: vec![Keyframe {
                    position: [0.5, -0.5, 0.5],
                    ..Keyframe::default()
                }],
                bed: None,
            });
        }
        let element_parts = parts.len();
        assert_eq!(element_parts, 14);
        // A rear source, then a *high* centre and the left: the two nearest
        // the front take the two spare elements and the rear is panned. The
        // rear is at a place the bed reaches, so it costs nothing; the raised
        // centre — half way up, still nearer the front than the left is, so
        // it keeps its slot — is at a place no floor bed can reach, so if its unused pan
        // were still being judged the cost guard would trip on it. That is
        // what makes this test able to tell "not judged" from "judged and
        // cheap": the slotted source is the one that would be expensive.
        for (index, position) in [[-1.0, -1.0, 0.0], [0.0, 1.0, 0.5], [-0.577, 1.0, 0.0]]
            .into_iter()
            .enumerate()
        {
            parts.push(Part::Object {
                source_channel: 14 + index,
                keyframes: vec![Keyframe {
                    position,
                    ..Keyframe::default()
                }],
                bed: None,
            });
        }
        let slots = spare_slots(&parts, element_parts, 3, true);
        assert_eq!(
            slots,
            vec![1, 2],
            "the two nearest the front take the slots"
        );

        let elements = element_parts + slots.len();
        let channels = parts.len();
        let frames = 256;
        let block = noisy_block(channels, frames);
        let states = states_of(&parts);
        let mut fold = overlay_fold(&parts, 3, elements);
        if let Shape::Overlaid(overlaid) = &mut fold.shape {
            overlaid.elements = element_parts;
            overlaid.slotted = vec![false, true, true];
            overlaid.channels = (0..element_parts)
                .chain(slots.iter().map(|index| element_parts + index))
                .map(|part| parts[part].source_channel())
                .collect();
            overlaid.slots = slots;
            overlaid.previous = vec![vec![0.0; elements]; 3];
        }
        let mut out = vec![0i32; frames * elements];
        fold_span(
            &mut fold,
            std::path::Path::new("a master"),
            &states,
            &parts,
            &block,
            channels,
            frames,
            Some(0),
            elements,
            &mut out,
        )
        .expect("the span folds");

        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        // Only the panned source is judged.
        assert_eq!(overlaid.panned.len(), 1, "a slotted source was judged");
        assert_eq!(overlaid.judged.weights.len(), 1);
        // And the two that took elements move neither guard: a source carried
        // whole and rendered from its own place costs nothing by construction,
        // so letting its unused pan into the metric was letting a certainty
        // vote on a measurement. The panned one is at a speaker's place, and
        // the high one — which a pan over a floor bed would have priced far
        // past the bound — took a slot, so nothing is over either bound.
        assert_eq!(
            overlaid.over_cost, 0,
            "a slotted source pushed the cost guard"
        );
        assert_eq!(
            overlaid.over_level, 0,
            "a slotted source pushed the level guard"
        );

        // And the slotted sources' own elements are bit-exact copies of their
        // channels: an element of one's own is not a fold.
        for (slot, index) in overlaid.slots.iter().enumerate() {
            let element = element_parts + slot;
            let channel = 14 + index;
            assert!(
                (0..frames).all(|s| out[s * elements + element] == block[s * channels + channel]),
                "the element given to source {index} is not its own channel"
            );
        }
    }

    /// **A keyframe lands where the master put it.** An overlay states its
    /// elements once an access unit, not once a block, because their metadata
    /// is the master's and the master states it per unit. Read once a block,
    /// a keyframe at sample 48 000 landed at 47 360 — thirteen milliseconds
    /// early, on the nearest block boundary — and any that shared a block with
    /// another was dropped altogether.
    ///
    /// Two elements moving inside one block, at different samples: both
    /// arrive, and each at its own.
    #[test]
    fn an_element_is_restated_at_the_unit_the_master_moved_it_in() {
        let mut parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        // Two of the bed elements become movers, a unit apart and neither on
        // a block boundary.
        if let Part::Object { keyframes, bed, .. } = &mut parts[1] {
            *bed = None;
            keyframes.push(Keyframe {
                sample_pos: 200,
                position: [-0.5, 0.5, 0.0],
                ..Keyframe::default()
            });
        }
        if let Part::Object { keyframes, bed, .. } = &mut parts[2] {
            *bed = None;
            keyframes.push(Keyframe {
                sample_pos: 600,
                position: [0.5, 0.5, 0.0],
                ..Keyframe::default()
            });
        }

        // Walk the units the way the producer does, and ask what each states.
        let elements = parts.len() - 1;
        let frame = 40usize;
        let mut live: Vec<Live> = parts
            .iter()
            .enumerate()
            .map(|(part_index, part)| Live {
                part_index,
                next: 0,
                state: match part {
                    Part::Object { keyframes, .. } => {
                        keyframes.first().copied().unwrap_or_default()
                    }
                    _ => Keyframe::default(),
                },
            })
            .collect();
        let fold = overlay_fold(&parts, 1, elements);
        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        let mut scratch = ObjectAudioMetadata {
            lfe: false,
            blocks: Vec::new(),
        };
        let mut last: Vec<u8> = Vec::new();
        let mut restated = Vec::new();
        for unit in 0..BLOCK_UNITS {
            advance(&mut live, &parts, ((unit + 1) * frame) as u64 - 1);
            let states: Vec<(usize, Keyframe)> = live
                .iter()
                .map(|entry| (entry.part_index, entry.state))
                .collect();
            let payload = overlay_payload(
                overlaid,
                std::path::Path::new("a master"),
                &parts,
                &states,
                Precision::Standard,
                Some((unit * frame) as u64),
                &mut scratch,
            )
            .expect("a payload");
            if payload != last {
                last = payload;
                restated.push(unit);
            }
        }

        // The first unit states the scene, then the two moves in the units
        // that hold them: sample 200 is unit 5, sample 600 is unit 15.
        assert_eq!(
            restated,
            vec![0, 5, 15],
            "the moves were not stated in the units that hold them"
        );
    }

    /// **And at the sample the master moved it at.** A unit is forty samples
    /// and a master moves things between its boundaries, so the payload says
    /// how far into the unit it takes effect: the moment the movers share,
    /// the one most of them share where they do not, the earliest on a tie,
    /// and the start of the unit where nothing moved.
    #[test]
    fn a_payload_takes_effect_at_the_sample_the_master_moved_at() {
        let mut parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let frame = 40usize;
        let at = |sample_pos: u64| Keyframe {
            sample_pos,
            ..Keyframe::default()
        };
        // Element one moves at sample 205, element two at 613, and element
        // three has no keyframes of its own: its default state at nought is
        // not a move.
        if let Part::Object { keyframes, .. } = &mut parts[1] {
            keyframes.push(at(205));
        }
        if let Part::Object { keyframes, .. } = &mut parts[2] {
            keyframes.push(at(613));
        }
        if let Part::Object { keyframes, .. } = &mut parts[3] {
            keyframes.clear();
        }
        let states = |one: u64, two: u64| [(1usize, at(one)), (2usize, at(two)), (3usize, at(0))];

        // Unit five holds sample 205: five samples in. Unit fifteen holds
        // 613: thirteen in. Between them nothing moved, and the unit starts.
        let offset = |unit: usize, states: &[(usize, Keyframe)]| {
            sample_offset_of(
                states.iter().map(|(part, state)| (*part, state)),
                &parts,
                (unit * frame) as u64,
                frame,
            )
        };
        assert_eq!(offset(5, &states(205, 0)), 5);
        assert_eq!(offset(15, &states(205, 613)), 13);
        assert_eq!(offset(10, &states(205, 0)), 0, "nothing moved in unit ten");
        assert_eq!(
            offset(0, &states(0, 0)),
            0,
            "the start, and a default state is not a move"
        );

        // Two movers in one unit at different samples: the one most share
        // wins, and the earliest on a tie.
        let tie = [(1usize, at(207)), (2usize, at(209))];
        assert_eq!(offset(5, &tie), 7);
        let three_to_two = [
            (1usize, at(221)),
            (2usize, at(221)),
            (1usize, at(221)),
            (2usize, at(200)),
            (1usize, at(200)),
        ];
        assert_eq!(offset(5, &three_to_two), 21);
    }

    /// **A programme stranded throughout says so as a hundred per cent.** Every
    /// element muted, so the source has no carrier in any block and no bed to
    /// fall back to; the share the guard refuses on is stranded blocks over
    /// audible blocks, and with the stranded blocks counted in the
    /// denominator — which they once were not — that is one, not
    /// `stranded / 1`.
    #[test]
    fn a_source_stranded_in_every_block_is_a_full_share() {
        let mut parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let elements = parts.len() - 1;
        for part in parts.iter_mut().take(elements) {
            if let Part::Object { keyframes, bed, .. } = part {
                keyframes[0].gain = 0.0;
                *bed = None;
            }
        }
        let channels = parts.len();
        let frames = 256;
        let block = noisy_block(channels, frames);
        let states = states_of(&parts);
        let mut fold = overlay_fold(&parts, 1, elements);
        let mut out = vec![0i32; frames * elements];
        let blocks = 5;
        for _ in 0..blocks {
            fold_span(
                &mut fold,
                std::path::Path::new("a master"),
                &states,
                &parts,
                &block,
                channels,
                frames,
                Some(0),
                elements,
                &mut out,
            )
            .expect("the span folds");
        }
        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        assert!(
            overlaid.carriers.is_empty(),
            "a muted element was a carrier"
        );
        assert_eq!(overlaid.stranded, blocks, "every block stranded the source");
        assert_eq!(
            overlaid.drifted, blocks,
            "the stranded blocks are not in the denominator, so the share is not a share"
        );
    }

    /// An element a decoder will silence is not a place to put a voice: it
    /// leaves the candidate set for the block, so nothing is routed through
    /// it and nothing is divided by its gain. The source still lands
    /// somewhere, so nothing is stranded.
    #[test]
    fn a_muted_element_carries_nothing_and_strands_nothing() {
        let mut parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        // The centre, silenced — where a centre source would otherwise go.
        if let Part::Object { keyframes, .. } = &mut parts[3] {
            keyframes[0].gain = 0.0;
        }
        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 256;
        let block = noisy_block(channels, frames);
        let states = states_of(&parts);
        let mut fold = overlay_fold(&parts, 1, elements);
        let mut out = vec![0i32; frames * elements];
        fold_span(
            &mut fold,
            std::path::Path::new("a master"),
            &states,
            &parts,
            &block,
            channels,
            frames,
            Some(0),
            elements,
            &mut out,
        )
        .expect("the span folds");

        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        assert!(
            overlaid.carriers.iter().all(|carrier| carrier.element != 3),
            "the muted element is still a candidate"
        );
        // `previous` holds this block's answer once the span has swapped.
        assert_eq!(overlaid.previous[0][3], 0.0, "it was routed through anyway");
        assert_eq!(overlaid.stranded, 0, "the source went nowhere");
        assert!(
            overlaid.previous[0].iter().any(|weight| *weight != 0.0),
            "the source found no carrier at all"
        );
    }

    /// A source no element can reach is put on the nearest bed outright:
    /// audible and a little misplaced beats diffuse and wandering. The
    /// counter says how often that happened, because a fallback taken often
    /// is a programme the mode is wrong for.
    #[test]
    fn a_source_the_fit_cannot_place_is_put_on_the_nearest_bed() {
        // Every element down the left side, and a source at hard right: no
        // fit over these can put it where it asked to be.
        let mut parts = vec![Part::Lfe { source_channel: 0 }];
        for (index, label) in ["L", "Lss", "Lrs"].iter().enumerate() {
            let position = hz_render::fold::bed_position(label).expect("a bed channel");
            parts.push(Part::Object {
                source_channel: index + 1,
                keyframes: vec![Keyframe {
                    position,
                    mode: hz_cluster::class::BED,
                    ..Keyframe::default()
                }],
                bed: Some(position),
            });
        }
        parts.push(Part::Object {
            source_channel: 4,
            keyframes: vec![Keyframe {
                position: [1.0, 0.0, 0.0],
                ..Keyframe::default()
            }],
            bed: None,
        });

        let elements = parts.len() - 1;
        let channels = parts.len();
        let frames = 256;
        let block = noisy_block(channels, frames);
        let states = states_of(&parts);
        let mut fold = overlay_fold(&parts, 1, elements);
        let mut out = vec![0i32; frames * elements];
        fold_span(
            &mut fold,
            std::path::Path::new("a master"),
            &states,
            &parts,
            &block,
            channels,
            frames,
            Some(0),
            elements,
            &mut out,
        )
        .expect("the span folds");

        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        assert_eq!(overlaid.fell_back, 1, "the fallback did not take it");
        assert_eq!(overlaid.stranded, 0, "and it is not stranded either");
        // One bed, outright: sharp rather than smeared over the three.
        let reached: Vec<f64> = overlaid.previous[0]
            .iter()
            .copied()
            .filter(|weight| *weight != 0.0)
            .collect();
        assert_eq!(reached.len(), 1, "it went to {} elements", reached.len());
        assert!((reached[0] - 1.0).abs() < 1e-9);
    }

    /// The spare elements go to the sources nearest the front centre, which is
    /// where a dub's dialogue is. Stated as an angle and not as a channel
    /// name, so a master that names its channels differently still gets it
    /// right.
    #[test]
    fn a_spare_element_goes_to_the_source_nearest_the_front() {
        // A master of fourteen elements — the bed of eight and six objects of
        // the mix — and three sources after them: a rear, the centre and a
        // left.
        let mut parts = overlay_parts(&[]);
        for index in 0..6 {
            parts.push(Part::Object {
                source_channel: 8 + index,
                keyframes: vec![Keyframe {
                    position: [0.5, -0.5, 0.5],
                    ..Keyframe::default()
                }],
                bed: None,
            });
        }
        let elements = parts.len();
        assert_eq!(elements, 14);
        for (index, position) in [[-1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [-0.577, 1.0, 0.0]]
            .into_iter()
            .enumerate()
        {
            parts.push(Part::Object {
                source_channel: 14 + index,
                keyframes: vec![Keyframe {
                    position,
                    ..Keyframe::default()
                }],
                bed: None,
            });
        }

        // Two elements spare, so the centre takes one and the left the other;
        // the rear has no room and is panned.
        assert_eq!(spare_slots(&parts, elements, 3, true), vec![1, 2]);

        // With no room at all, nothing takes a slot and everything is panned.
        assert!(spare_slots(&parts, hz_mlp::format::MAX_CHANNELS, 3, true).is_empty());
    }

    /// A spare element is taken only when asked for. By default a re-voiced
    /// programme keeps the original's width: a fourteen-element master ships
    /// as fourteen however much room there was, and every source is panned
    /// onto the elements it brought.
    #[test]
    fn a_spare_element_is_taken_only_when_asked_for() {
        let mut parts = overlay_parts(&[]);
        for index in 0..6 {
            parts.push(Part::Object {
                source_channel: 8 + index,
                keyframes: vec![Keyframe {
                    position: [0.5, -0.5, 0.5],
                    ..Keyframe::default()
                }],
                bed: None,
            });
        }
        let elements = parts.len();
        assert_eq!(elements, 14);
        for (index, position) in [[-1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [-0.577, 1.0, 0.0]]
            .into_iter()
            .enumerate()
        {
            parts.push(Part::Object {
                source_channel: 14 + index,
                keyframes: vec![Keyframe {
                    position,
                    ..Keyframe::default()
                }],
                bed: None,
            });
        }

        // The same master and the same room: asked for, two sources take a
        // slot; not asked for, none does.
        assert_eq!(spare_slots(&parts, elements, 3, true), vec![1, 2]);
        assert!(spare_slots(&parts, elements, 3, false).is_empty());
    }

    /// The gain used to compensate is the one a decoder will apply, which the
    /// syntax carries in whole decibels — not the master's own figure.
    #[test]
    fn the_compensating_gain_is_the_one_the_syntax_can_say() {
        assert!((stated_gain(1.0) - 1.0).abs() < 1e-12);
        assert!((stated_gain(0.5) - 0.5011872).abs() < 1e-6, "−6 dB exactly");
        // −5.4 dB is written as −5 and applied as −5, so that is what the
        // compensation has to divide by.
        assert!((stated_gain(0.5370) - stated_gain(0.5623)).abs() < 1e-12);
        assert_eq!(stated_gain(0.0), 0.0);
    }

    #[test]
    fn a_gain_of_one_is_written_as_unchanged_rather_than_as_zero_decibels() {
        // The syntax has a code for "unchanged" and its index cannot express
        // zero, so a unity gain has to take the first and not the second.
        assert_eq!(gain_of(1.0), Gain::Unity);
        assert_eq!(gain_of(0.0), Gain::Silent);
        assert_eq!(gain_of(0.5), Gain::Decibels(-6));
        assert_eq!(gain_of(2.0), Gain::Decibels(6));
    }

    #[test]
    fn a_gain_beyond_what_the_syntax_reaches_is_clamped_not_wrapped() {
        assert_eq!(gain_of(1e-4), Gain::Decibels(-49));
        assert_eq!(gain_of(100.0), Gain::Decibels(15));
    }

    #[test]
    fn object_size_maps_the_masters_width_onto_the_wires_thirty_firsts() {
        assert_eq!(size_of(0.0), Size::Point);
        assert_eq!(size_of(1.0), Size::Uniform(31));
        assert_eq!(size_of(0.5), Size::Uniform(16));
        // Anything audible rounds up rather than down to a point: a width the
        // master stated is a width it wanted.
        assert_eq!(size_of(0.001), Size::Uniform(1));
    }

    #[test]
    fn a_block_takes_the_longest_ramp_any_element_asked_for() {
        let parts = vec![
            Part::Object {
                source_channel: 0,
                keyframes: Vec::new(),
                bed: None,
            },
            Part::Object {
                source_channel: 1,
                keyframes: Vec::new(),
                bed: None,
            },
            Part::Absent,
        ];
        let live = |ramps: [u32; 2]| {
            vec![
                Live {
                    part_index: 0,
                    next: 0,
                    state: Keyframe {
                        ramp_samples: ramps[0],
                        ..Keyframe::default()
                    },
                },
                Live {
                    part_index: 1,
                    next: 0,
                    state: Keyframe {
                        ramp_samples: ramps[1],
                        ..Keyframe::default()
                    },
                },
                Live {
                    part_index: 2,
                    next: 0,
                    state: Keyframe::default(),
                },
            ]
        };
        assert_eq!(ramp_of(&live([0, 0]), &parts, 0), Ramp::None);
        assert_eq!(ramp_of(&live([0, 1536]), &parts, 0), Ramp::Samples(1536));
        assert_eq!(ramp_of(&live([512, 1536]), &parts, 0), Ramp::Samples(1536));
        // The field is eleven bits; a longer ramp is stated as the longest it
        // can say rather than wrapping to a jump.
        assert_eq!(ramp_of(&live([9000, 0]), &parts, 0), Ramp::Samples(2047));
    }

    /// An object that has slid to its place asks for no time: what another does
    /// later is not slowed down by it. While it moves, it does.
    #[test]
    fn a_slide_that_is_over_slows_no_later_jump() {
        let update = |sample_pos, x, ramp_samples| Keyframe {
            sample_pos,
            position: [x, 0.0, 0.0],
            ramp_samples,
            ..Keyframe::default()
        };
        let object = |keyframes| Part::Object {
            source_channel: 0,
            keyframes,
            bed: None,
        };
        let mut parts = vec![
            object(vec![update(0, -1.0, 0), update(4800, 1.0, 2560)]),
            object(vec![update(0, 0.0, 0), update(20_000, 1.0, 0)]),
        ];
        in_blocks(&mut parts, 48_000);
        let mut live: Vec<Live> = (0..parts.len())
            .map(|part_index| Live {
                part_index,
                next: 0,
                state: Keyframe::default(),
            })
            .collect();
        let mut ramp_at = |at| {
            advance(&mut live, &parts, at);
            let since = live
                .iter()
                .map(|entry| entry.state.sample_pos)
                .max()
                .unwrap();
            (ramp_of(&live, &parts, since), live[0].state.position[0])
        };
        assert_eq!(ramp_at(4799), (Ramp::None, -1.0));
        let (ramp, x) = ramp_at(5119);
        assert_eq!(ramp, Ramp::Samples(320));
        assert!((x - (-1.0 + 2.0 * 320.0 / 2560.0)).abs() < 1e-12);
        assert_eq!(ramp_at(7359).0, Ramp::Samples(960));
        assert_eq!(ramp_at(7360), (Ramp::None, 1.0));
        assert_eq!(ramp_at(20_000), (Ramp::None, 1.0));
    }

    /// What is written while an object is on its way does not send it off anew: it
    /// is there when it was to be. Another says the place it has again, or is put
    /// there first, by the start its object states, or jumps.
    #[test]
    fn a_payload_on_the_way_leaves_an_object_on_it() {
        let update = |sample_pos, x, ramp_samples| Keyframe {
            sample_pos,
            position: [x, 0.0, 0.0],
            ramp_samples,
            ..Keyframe::default()
        };
        let object = |keyframes| Part::Object {
            source_channel: 0,
            keyframes,
            bed: None,
        };
        let block = AudioBlockFormat {
            position: Some(Position::Cartesian {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }),
            ..AudioBlockFormat::default()
        };
        let format = AudioChannelFormat {
            id: String::new(),
            name: String::new(),
            type_definition: TypeDefinition::Objects,
            frequency: Frequency::default(),
            blocks: vec![block],
        };
        let late = keyframes_of(&format, Some(Time::at_sample(1920, 48_000)), 48_000);
        assert_eq!(late[0].sample_pos, 1920);
        let again = vec![update(0, 0.0, 0), update(1920, 0.0, 0)];
        let jump = vec![update(0, 0.0, 0), update(1925, 1.0, 0)];
        for other in [late, again, jump] {
            let mut parts = vec![
                object(vec![update(0, -1.0, 0), update(1280, 1.0, 1280)]),
                object(other),
            ];
            in_blocks(&mut parts, 48_000);
            let live = |part_index| Live {
                part_index,
                next: 0,
                state: Keyframe::default(),
            };
            let mut live = [0, 1].map(live);
            // Where it is said to go, and from where, when and for how long.
            let (mut from, mut to, mut start, mut ramp) = (-1.0, -1.0, 0, 0);
            let mut written = 0;
            for unit in (0..4000).step_by(40) {
                if !advance(&mut live, &parts, unit + 39) {
                    continue;
                }
                let states = live.iter().map(|entry| (entry.part_index, &entry.state));
                let at = unit + u64::from(sample_offset_of(states, &parts, unit, 40));
                let way = ((at - start) as f64 / f64::max(ramp as f64, 1.0)).min(1.0);
                from += (to - from) * way;
                (to, start) = (live[0].state.position[0], at);
                ramp = match ramp_of(&live, &parts, at) {
                    Ramp::Samples(samples) => u64::from(samples),
                    _ => 0,
                };
                written += 1;
            }
            assert_eq!(written, 3);
            assert_eq!((to, start + ramp), (1.0, 2560));
            assert!((from - (2.0 * (start - 1280) as f64 / 1280.0 - 1.0)).abs() < 1e-9);
        }
    }

    /// An overlay writes nothing where an element says again what it said, so one on
    /// its way goes on: also where the last ramp of another, long over, is longer than
    /// what is left to go.
    #[test]
    fn an_overlay_leaves_an_element_on_its_way() {
        let mut parts = overlay_parts(&[[0.0, 1.0, 0.0]]);
        let update = |sample_pos, x, ramp_samples| Keyframe {
            sample_pos,
            position: [x, 0.0, 0.0],
            ramp_samples,
            ..Keyframe::default()
        };
        let kept = [
            [update(0, -1.0, 0), update(1280, 1.0, 1280)],
            [update(0, 0.0, 0), update(160, 1.0, 960)],
            [update(0, 0.0, 0), update(1920, 0.0, 0)],
        ];
        for (part, path) in parts[1..].iter_mut().zip(kept) {
            let Part::Object { keyframes, .. } = part else {
                panic!("an object")
            };
            *keyframes = path.to_vec();
        }
        let fold = overlay_fold(&parts, 1, parts.len() - 1);
        let Shape::Overlaid(overlaid) = &fold.shape else {
            panic!("an overlay")
        };
        let mut live: Vec<Live> = (0..parts.len())
            .map(|part_index| Live {
                part_index,
                next: 0,
                state: Keyframe::default(),
            })
            .collect();
        let mut written = |at| {
            assert!(advance(&mut live, &parts, at));
            let states: Vec<_> = live.iter().map(|e| (e.part_index, e.state)).collect();
            let mut scratch = ObjectAudioMetadata {
                lfe: false,
                blocks: Vec::new(),
            };
            let (path, precision) = (std::path::Path::new("a master"), Precision::Standard);
            overlay_payload(
                overlaid,
                path,
                &parts,
                &states,
                precision,
                Some(at),
                &mut scratch,
            )
            .expect("a payload")
        };
        assert!(written(1280) == written(1920));
    }

    #[test]
    fn padding_elements_are_marked_inactive_rather_than_parked_somewhere() {
        let parts = vec![
            Part::Lfe { source_channel: 0 },
            Part::Object {
                source_channel: 1,
                keyframes: Vec::new(),
                bed: None,
            },
            Part::Absent,
        ];
        let live: Vec<Live> = (0..3)
            .map(|part_index| Live {
                part_index,
                next: 0,
                state: Keyframe::default(),
            })
            .collect();
        let programme = programme(&live, &parts, Precision::Standard, 0);
        assert!(programme.lfe, "the first element is the low frequency one");
        assert!(
            programme.blocks[0].objects[0].render.is_none(),
            "the LFE has no position"
        );
        assert!(programme.blocks[0].objects[1].active);
        assert!(
            !programme.blocks[0].objects[2].active,
            "padding is inactive"
        );
        assert_eq!(programme.blocks[0].objects[2].gain, Gain::Silent);
    }

    /// Without a fold the presentations are the master's own elements folded
    /// from where it puts them, at the gain it states for them: padding and an
    /// element it switched off contribute nothing, and the low frequency
    /// element goes to a presentation's own low frequency channel and nowhere
    /// else.
    #[test]
    fn a_plain_programme_folds_each_element_where_the_master_puts_it() {
        let object = |source_channel| Part::Object {
            source_channel,
            keyframes: Vec::new(),
            bed: None,
        };
        let mut parts = vec![
            Part::Lfe { source_channel: 0 },
            object(1),
            object(2),
            object(3),
        ];
        parts.resize_with(MIN_ELEMENTS, || Part::Absent);
        let placed = [
            ([-1.0, 1.0, 0.0], 1.0),
            ([1.0, 1.0, 0.0], 0.5),
            ([0.0, -1.0, 0.0], 0.0),
        ];
        let live: Vec<Live> = (0..parts.len())
            .map(|part_index| Live {
                part_index,
                next: 0,
                state: match placed.get(part_index.wrapping_sub(1)) {
                    Some((position, gain)) => Keyframe {
                        position: *position,
                        gain: *gain,
                        ..Keyframe::default()
                    },
                    None => Keyframe::default(),
                },
            })
            .collect();

        let mut positions = Vec::new();
        let mut stated = Vec::new();
        let presentations = plain_presentations(&live, &parts, &mut positions, &mut stated)
            .expect("nine elements are wider than every fold");
        assert_eq!(
            presentations.iter().map(|p| p.channels).collect::<Vec<_>>(),
            [2, 6, 8, MIN_ELEMENTS]
        );
        for (presentation, layout) in presentations.iter().zip([
            Layout::stereo(),
            Layout::surround_5_1(),
            Layout::surround_7_1(),
        ]) {
            let fold = ObjectFold::for_layout(&layout).expect("a fold");
            let low = layout.index_of("LFE1");
            let mut gains = vec![0.0; layout.channels()];
            for (channel, row) in presentation.rows.iter().enumerate() {
                let lfe = if low == Some(channel) { 1.0 } else { 0.0 };
                assert_eq!(row[0], lfe, "{}: the LFE, channel {channel}", layout.name);
                for (index, (position, gain)) in placed.iter().enumerate() {
                    fold.gains(*position, &mut gains);
                    let wanted = gains[channel] * stated_gain(*gain);
                    assert!(
                        (row[1 + index] - wanted).abs() < 1e-12,
                        "{}: object {index}, channel {channel}: {} against {wanted}",
                        layout.name,
                        row[1 + index]
                    );
                }
                assert!(
                    row[1 + placed.len()..].iter().all(|gain| *gain == 0.0),
                    "{}: padding folds to nothing",
                    layout.name
                );
            }
        }
        // Not vacuously: the half-level object is folded at the six decibels
        // the syntax says of it, and the switched-off one folds to nothing
        // from a place the 7.1 does reach — so its gain is what silenced it.
        assert!((stated_gain(0.5) - 10f64.powf(-6.0 / 20.0)).abs() < 1e-12);
        let seven = &presentations[2];
        assert!(seven.rows.iter().all(|row| row[3] == 0.0));
        let fold = ObjectFold::for_layout(&Layout::surround_7_1()).expect("a fold");
        let mut gains = vec![0.0; 8];
        fold.gains(placed[2].0, &mut gains);
        assert!(gains.iter().any(|gain| *gain > 0.1), "{gains:?}");
    }
}

#[cfg(test)]
mod thread_tests {
    use super::*;
    use std::path::Path;

    /// A span is a block of access units, an access unit forty samples at
    /// 48 kHz.
    const SPAN: usize = BLOCK_UNITS * 40;

    /// Thirty-eight spans and a short one: enough for the fold's look-ahead
    /// to fill and drain, for the last unit to be a tail — twenty-five
    /// units and ten samples — and for a read that fails part way to leave
    /// a stream: the encoder hands an interval of four spans back six
    /// intervals after it is complete.
    const SAMPLES: usize = 38 * SPAN + 1010;

    /// The master's objects: with its 7.1 bed, thirteen with a position and
    /// fourteen elements, more than any of the folds below keep.
    const OBJECTS: usize = 6;

    /// The objects of the master a plain encode carries as it is: with its
    /// LFE, eleven elements, wider than the 7.1 its presentations fold to —
    /// narrower, and it would state none.
    const PLAIN_OBJECTS: usize = 10;

    /// How a test encodes the master: `--cluster`, `--overlay`,
    /// `--presentations`, `--frames`, whether an overlay keeps the guards it
    /// refuses a stream by, whether the dynamic range is measured, and
    /// `--curves`.
    #[derive(Clone, Copy)]
    struct Case {
        name: &'static str,
        cluster: Option<usize>,
        overlay: Option<usize>,
        presentations: bool,
        frames: Option<u64>,
        guarded: bool,
        measured: bool,
        curves: bool,
    }

    const PLAIN: Case = Case {
        name: "plain",
        cluster: None,
        overlay: None,
        presentations: false,
        frames: None,
        guarded: false,
        measured: false,
        curves: false,
    };

    /// A clustering, one with presentations, one stopped by `--frames` part
    /// way through a span, and an overlay of the last two objects onto the
    /// other twelve elements — which, with its guards, is refused once its
    /// stream is written. And the master's own elements with no fold, whose
    /// units are read on a thread of their own rather than folded on one:
    /// as they are, with presentations, with the dynamic range measured
    /// where they are read, and stopped part way through a run of units.
    fn cases() -> [Case; 12] {
        [
            PLAIN,
            Case {
                name: "plain-presentations",
                presentations: true,
                ..PLAIN
            },
            Case {
                name: "plain-measured",
                presentations: true,
                measured: true,
                ..PLAIN
            },
            Case {
                name: "plain-frames",
                frames: Some(4 * SPAN as u64 + 700),
                ..PLAIN
            },
            Case {
                name: "cluster",
                cluster: Some(9),
                ..PLAIN
            },
            Case {
                name: "cluster-presentations",
                cluster: Some(12),
                presentations: true,
                ..PLAIN
            },
            Case {
                name: "cluster-frames",
                cluster: Some(9),
                frames: Some(4 * SPAN as u64 + 700),
                ..PLAIN
            },
            Case {
                name: "overlay",
                overlay: Some(2),
                ..PLAIN
            },
            Case {
                name: "overlay-refused",
                overlay: Some(2),
                guarded: true,
                ..PLAIN
            },
            Case {
                name: "plain-curves",
                curves: true,
                ..PLAIN
            },
            Case {
                name: "cluster-curves",
                cluster: Some(9),
                curves: true,
                ..PLAIN
            },
            Case {
                name: "overlay-curves",
                overlay: Some(2),
                curves: true,
                ..PLAIN
            },
        ]
    }

    fn config(input: &Path, out: &Path, case: &Case) -> Config {
        let declined = overlay::Bounds {
            drift: 0.0,
            spread: 0.0,
            wobble: 0.0,
            level: 0.0,
            cost: 0.0,
            ..overlay::Bounds::default()
        };
        Config {
            gpu: None,
            input: input.to_path_buf(),
            out: out.to_path_buf(),
            frames: case.frames,
            mono_prefix: None,
            effort: hz_mlp::Effort::Fast,
            cluster: case.cluster,
            overlay: case.overlay,
            overlaying: overlay::Options {
                bounds: if case.guarded {
                    overlay::Bounds::default()
                } else {
                    declined
                },
                ..overlay::Options::default()
            },
            drc: case.measured.then_some(Drc::Measured),
            beds: Beds::Auto,
            mixing: Mixing::default(),
            smooth_behind: SMOOTHING.behind,
            fold_hold: hz_cluster::place::HOLDING,
            presentations: case.presentations,
            strict_presentations: false,
            curves: case.curves,
            progress: false,
            fold_search: hz_cluster::place::PASSES,
            settings: hz_io::settings::Settings::default(),
        }
    }

    /// The two masters the cases encode, each in a directory of its own: a
    /// 7.1 bed and objects for the folds, and the LFE and more objects for
    /// the encodes that carry a master's elements as they are, which take
    /// no other bed.
    struct Masters {
        folded: (std::path::PathBuf, std::path::PathBuf),
        plain: (std::path::PathBuf, std::path::PathBuf),
    }

    impl Masters {
        fn new(name: &str) -> Self {
            let folded = crate::fixtures::scratch("encode", name);
            let plain = crate::fixtures::scratch("encode", &format!("{name}-plain"));
            Self {
                folded: (
                    crate::fixtures::master_with(&folded, SAMPLES, OBJECTS),
                    folded,
                ),
                plain: (
                    crate::fixtures::master_of_objects(&plain, SAMPLES, PLAIN_OBJECTS),
                    plain,
                ),
            }
        }

        /// The master `case` encodes and the directory it is in.
        fn of(&self, case: &Case) -> (&Path, &Path) {
            let (input, dir) = if case.cluster.is_none() && case.overlay.is_none() {
                &self.plain
            } else {
                &self.folded
            };
            (input, dir)
        }

        /// Both masters' audio cut to end at sample `at`.
        fn cut(&self, at: usize) {
            cut(&self.folded.1, SAMPLES, at, 8 + OBJECTS);
            cut(&self.plain.1, SAMPLES, at, 1 + PLAIN_OBJECTS);
        }
    }

    /// What an encode left: how it ended, the stream, and an overlay's
    /// report of every block it folded (empty without one).
    type Left = (std::result::Result<(), String>, Vec<u8>, Vec<u8>);

    /// `input` encoded as `case` says to `out`, its spans folded on a thread
    /// of their own when `threads`, on the writer's otherwise, and an
    /// overlay reporting each block it folds to a file in `dir`: what it
    /// left, the stream read back from `out` when `read_out`.
    fn encoded(
        input: &Path,
        dir: &Path,
        out: &Path,
        case: &Case,
        threads: bool,
        read_out: bool,
    ) -> Left {
        let report = dir.join(format!("{}.report", case.name));
        let mut config = config(input, out, case);
        if case.overlay.is_some() {
            config.overlaying.report = Some(report.clone());
        }
        let ended = run_on(config, threads, &mut Session::default()).map_err(|e| e.to_string());
        let stream = if read_out {
            std::fs::read(out).unwrap()
        } else {
            Vec::new()
        };
        (ended, stream, std::fs::read(&report).unwrap_or_default())
    }

    /// [`encoded`] into `dir`. On threads or not, to the same files, which
    /// an error may name.
    fn coded(input: &Path, dir: &Path, case: &Case, threads: bool) -> Left {
        let out = dir.join(format!("{}.thd", case.name));
        encoded(input, dir, &out, case, threads, true)
    }

    /// The audio of the master in `dir`, `samples` long and `width` channels
    /// wide, cut to end at sample `at`: the header still says `samples`, so
    /// the read there fails.
    fn cut(dir: &Path, samples: usize, at: usize, width: usize) {
        let audio = dir.join("m.atmos.audio");
        let length = std::fs::metadata(&audio).unwrap().len();
        // Each channel 24 bits.
        let missing = ((samples - at) * width * 3) as u64;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&audio)
            .unwrap()
            .set_len(length - missing)
            .unwrap();
    }

    /// The last block an overlay's report records, by its number. Only the
    /// tests that write to a full device read it, and they run on Linux.
    #[cfg(target_os = "linux")]
    fn last_block(report: &[u8]) -> usize {
        String::from_utf8_lossy(report)
            .lines()
            .filter_map(|line| line.strip_prefix("block "))
            .next_back()
            .and_then(|rest| rest.split(' ').next())
            .and_then(|number| number.parse().ok())
            .expect("a block reported")
    }

    /// A folding encode's spans folded on the writer's thread — which is
    /// where they are folded when no thread can be started — code to what
    /// they code folded on a thread of their own, a span ahead: the same
    /// bytes, clustered, with presentations, stopped short and overlaid,
    /// and the same blocks reported; and an overlay outside its bounds
    /// refused the same way, once the same stream is written.
    #[test]
    fn a_fold_on_the_writers_thread_codes_what_its_own_thread_codes() {
        let masters = Masters::new("fold");
        let mut streams = Vec::new();
        for case in cases() {
            let name = case.name;
            let (input, dir) = masters.of(&case);
            let [(inline, alone, told), (threaded, beside, retold)] =
                [false, true].map(|threads| coded(input, dir, &case, threads));
            if case.guarded {
                let refused = inline.as_ref().expect_err("refused");
                assert!(refused.contains("outside"), "{name}: {refused}");
            } else {
                assert_eq!(inline, Ok(()), "{name}");
            }
            assert_eq!(threaded, inline, "{name}: said the same way");
            assert!(!alone.is_empty(), "{name}: a stream");
            assert!(alone == beside, "{name}: the same stream on one thread");
            assert_eq!(told.is_empty(), case.overlay.is_none(), "{name}: a report");
            assert!(told == retold, "{name}: the same blocks folded");
            streams.push((name, alone));
        }
        // What the reader decides for the writer reaches the stream: the
        // presentations it states, and the dynamic range it measures.
        let stream = |name: &str| &streams.iter().find(|(case, _)| *case == name).unwrap().1;
        assert!(stream("plain-presentations") != stream("plain"));
        assert!(stream("plain-measured") != stream("plain-presentations"));
    }

    /// A plain encode's read failing on the first unit of a run, the run
    /// before it handed over whole: what was read before is written and the
    /// same error said, on one thread as with the reader on its own.
    #[test]
    fn a_read_that_fails_between_runs_stops_a_reader_where_one_thread_stops() {
        let masters = Masters::new("cut-between");
        masters.cut(6 * RUN_UNITS * 40);
        for case in cases().iter().filter(|case| {
            case.cluster.is_none() && case.overlay.is_none() && case.frames.is_none()
        }) {
            let name = case.name;
            let (input, dir) = masters.of(case);
            let (inline, alone, _) = coded(input, dir, case, false);
            assert!(inline.is_err(), "{name}: the read fails");
            assert!(
                !alone.is_empty(),
                "{name}: what was read before it is written"
            );
            for run in 0..8 {
                let (threaded, beside, _) = coded(input, dir, case, true);
                assert_eq!(threaded, inline, "{name}, run {run}: said the same way");
                assert!(alone == beside, "{name}, run {run}: the same stream left");
            }
        }
    }

    /// Audio that ends before its header says, in the twenty-third span: the
    /// encode stops there with the same error on one thread as with the fold
    /// on its own, and leaves the same stream behind — what was folded
    /// before the failed read written, and nothing after it — and the same
    /// blocks reported. A fold ahead of the writer that left more or less
    /// behind by how far it got is given a few runs to show it.
    #[test]
    fn a_read_that_fails_stops_a_fold_where_one_thread_stops() {
        const CUT: usize = 22 * SPAN + 300;
        let masters = Masters::new("cut");
        let whole: Vec<Vec<u8>> = cases()
            .iter()
            .map(|case| {
                let (input, dir) = masters.of(case);
                coded(input, dir, case, false).1
            })
            .collect();
        masters.cut(CUT);
        // `--frames` stops that case before the cut.
        for (case, whole) in cases()
            .iter()
            .zip(&whole)
            .filter(|(case, _)| case.frames.is_none())
        {
            let name = case.name;
            let (input, dir) = masters.of(case);
            let (inline, alone, told) = coded(input, dir, case, false);
            assert!(inline.is_err(), "{name}: the read fails");
            assert!(
                !alone.is_empty(),
                "{name}: what was folded before it is written"
            );
            assert!(alone.len() < whole.len(), "{name}: and no more");
            for run in 0..8 {
                let (threaded, beside, retold) = coded(input, dir, case, true);
                assert_eq!(threaded, inline, "{name}, run {run}: said the same way");
                assert!(alone == beside, "{name}, run {run}: the same stream left");
                assert!(told == retold, "{name}, run {run}: the same blocks folded");
            }
        }
    }

    /// A stream that cannot be written stops the encode with the same error
    /// whether the fold is on its own thread or the writer's, and with the
    /// same blocks folded: an overlay's report the same to the byte. The
    /// span after the one that failed is in it — the fold on its thread
    /// folds it into its second buffer before it finds the writer gone, and
    /// the fold on the writer's goes on to it for that — and nothing after
    /// it is.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_write_that_fails_stops_a_fold_where_its_thread_stops() {
        let masters = Masters::new("full");
        let full = Path::new("/dev/full");
        for case in cases() {
            let name = case.name;
            let (input, dir) = masters.of(&case);
            let (inline, _, told) = encoded(input, dir, full, &case, false, false);
            assert!(inline.is_err(), "{name}: the write fails");
            assert_eq!(told.is_empty(), case.overlay.is_none(), "{name}: a report");
            for run in 0..4 {
                let (threaded, _, retold) = encoded(input, dir, full, &case, true, false);
                assert_eq!(threaded, inline, "{name}, run {run}: said the same way");
                assert!(told == retold, "{name}, run {run}: the same blocks folded");
            }
        }
    }

    /// The two ways the span after a failed write is not folded, by the
    /// fold on its thread or on the writer's: the read its fold waits for
    /// fails — an overlay folds a span once the next is read — or there is
    /// no such span, the write failing on the master's last. Either way the
    /// report ends at the span the write failed on, and the write's error is
    /// the one said. Where the write fails is found from the whole master's
    /// report, which ends one span after it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_fold_after_a_failed_write_needs_its_read_and_its_span() {
        let overlay = cases()
            .into_iter()
            .find(|case| case.name == "overlay")
            .unwrap();
        let full = Path::new("/dev/full");
        let dir = crate::fixtures::scratch("encode", "full-then");
        let input = crate::fixtures::master_with(&dir, SAMPLES, OBJECTS);
        let (whole, _, told) = encoded(&input, &dir, full, &overlay, false, false);
        let after = last_block(&told);
        let failed = after - 1;
        let write = whole.expect_err("the write fails");

        // The audio cut in the span read before the one after is folded.
        cut(&dir, SAMPLES, (after + 1) * SPAN + 300, 8 + OBJECTS);
        // And a master that ends with the span the write fails on.
        let short = crate::fixtures::scratch("encode", "full-at-end");
        let ends = crate::fixtures::master_with(&short, after * SPAN, OBJECTS);
        for (name, input, dir) in [("cut", &input, &dir), ("ends", &ends, &short)] {
            let [(inline, _, told), (threaded, _, retold)] =
                [false, true].map(|threads| encoded(input, dir, full, &overlay, threads, false));
            assert_eq!(inline.as_ref(), Err(&write), "{name}: the write's error");
            assert_eq!(threaded, inline, "{name}: said the same way");
            assert_eq!(last_block(&told), failed, "{name}: nothing after it folded");
            assert!(told == retold, "{name}: the same blocks folded");
        }
    }
}

#[cfg(test)]
mod depth_tests {
    use super::*;
    use hz_programme::mix::FOLD_BITS;

    /// Twenty bits is a step of sixteen, twenty-four is a step of one.
    #[test]
    fn the_step_is_what_the_bits_leave() {
        assert_eq!(fold_step(24), 1.0);
        assert_eq!(fold_step(20), 16.0);
        assert_eq!(fold_step(FOLD_BITS), 16.0);
    }

    /// Every value the fold can write lands on the step — including the ones
    /// at the ends.
    ///
    /// This is the whole point: the encoder takes a block's dead low bits by
    /// looking for the bits that are zero in *every* sample of it, so one
    /// sample off the step costs the block all four. Rounding a value near
    /// full scale up would put it past `CEILING`, and clamping it back there
    /// would be exactly that one sample — 8 388 607 is not a multiple of
    /// sixteen.
    #[test]
    fn nothing_the_fold_writes_falls_off_the_step() {
        let step = fold_step(FOLD_BITS);
        let ceiling = (CEILING / step).floor() * step;
        assert_eq!(ceiling, 8_388_592.0, "the last multiple of sixteen inside");

        let written = |raw: f64| ((raw / step).round() * step).clamp(FLOOR, ceiling) as i32;
        for raw in [
            FLOOR,
            FLOOR + 1.0,
            -8.0,
            -7.0,
            0.0,
            7.0,
            8.0,
            9.0,
            CEILING - 16.0,
            CEILING - 1.0,
            CEILING,
            // And past the domain, which the mix can reach before it is
            // clamped.
            CEILING + 1000.0,
            FLOOR - 1000.0,
        ] {
            let value = written(raw);
            assert_eq!(value % 16, 0, "{raw} was written as {value}");
            assert!((FLOOR as i32..=CEILING as i32).contains(&value), "{value}");
            // And it is the nearest step, not a truncation towards zero: the
            // rounding has to be unbiased or the fold gains a DC offset.
            if (FLOOR..=CEILING - 16.0).contains(&raw) {
                assert!(
                    (f64::from(value) - raw).abs() <= step / 2.0,
                    "{raw} -> {value}"
                );
            }
        }
    }

    /// The bounds are the format's, not a taste: twenty-four is the codec's
    /// domain and seventeen is where its dead-bit field runs out.
    #[test]
    fn the_depths_end_where_the_format_does() {
        assert_eq!(*FOLD_DEPTHS.end(), 24, "the codec's own width");
        assert_eq!(
            *FOLD_DEPTHS.start(),
            24 - u32::from(hz_mlp::format::MAX_OUTPUT_SHIFT),
            "the coarsest grid a block can still declare"
        );
        assert!(FOLD_DEPTHS.contains(&FOLD_BITS), "the default is inside");
        // And the step at each end is what it should be.
        assert_eq!(fold_step(*FOLD_DEPTHS.end()), 1.0);
        assert_eq!(fold_step(*FOLD_DEPTHS.start()), 128.0);
    }

    /// The word stands as long as the format lets it, which is the cadence the
    /// reference streams use.
    ///
    /// Not decoration: the deadline is what tells a decoder the schedule is
    /// still live, and a word restated more often than it needs to be is
    /// bitrate spent saying the same thing. The reference writes 282 words
    /// over 36 106 units, which is one every 128.
    #[test]
    fn the_dynamic_range_word_stands_for_a_hundred_and_twenty_eight_units() {
        assert_eq!(DRC_REFRESH, hz_mlp::format::DynamicRange::MAX_REFRESH);
        assert_eq!(1u32 << DRC_REFRESH, 128);
        assert_eq!(u64::from(1u32 << DRC_REFRESH), REFRESH);
    }

    /// Unity is a gain the field can say exactly, and it is what the default
    /// states: a stated profile rather than an absent one.
    #[test]
    fn the_default_gain_is_unity_and_the_field_says_it_exactly() {
        let unity = hz_mlp::format::DynamicRange::from_db(0.0, DRC_REFRESH)
            .expect("unity is inside the field");
        assert_eq!(unity.gain, 0);
        assert_eq!(unity.db(), 0.0);
        // And a reduction is expressible, to a tenth of a decibel or so: the
        // field steps in sixty-fourths of a power of two, about 0.094 dB.
        let cut = hz_mlp::format::DynamicRange::from_db(-3.5, DRC_REFRESH).expect("inside");
        assert!((cut.db() + 3.5).abs() < 0.05, "{} dB", cut.db());
        // What does not fit is refused rather than clamped, so a caller that
        // asks for something the field cannot say hears about it.
        assert!(hz_mlp::format::DynamicRange::from_db(40.0, DRC_REFRESH).is_none());
    }

    /// Full depth writes what it was given, to the sample.
    #[test]
    fn full_depth_rounds_to_nothing_at_all() {
        let step = fold_step(24);
        let ceiling = (CEILING / step).floor() * step;
        assert_eq!(ceiling, CEILING);
        for raw in [FLOOR, -1.0, 0.0, 1.0, 8_388_591.0, CEILING] {
            assert_eq!(((raw / step).round() * step).clamp(FLOOR, ceiling), raw);
        }
    }
}

#[cfg(test)]
mod arrangement_tests {
    use hz_mlp::hierarchy::{self, Presentation};
    use hz_render::{Layout, ObjectFold};

    /// Twelve elements around a room, as a fold of a real scene leaves them:
    /// a ring at ear height and four overhead.
    fn scene() -> Vec<[f64; 3]> {
        (0..12)
            .map(|n| {
                if n < 8 {
                    let angle = n as f64 * std::f64::consts::TAU / 8.0;
                    [angle.sin(), angle.cos(), 0.0]
                } else {
                    let angle =
                        (n - 8) as f64 * std::f64::consts::TAU / 4.0 + std::f64::consts::FRAC_PI_4;
                    [angle.sin(), angle.cos(), 1.0]
                }
            })
            .collect()
    }

    /// What each presentation's channels are, over those elements.
    fn presentations(elements: &[[f64; 3]]) -> Vec<Presentation> {
        let mut out: Vec<Presentation> = [
            Layout::stereo(),
            Layout::surround_5_1(),
            Layout::surround_7_1(),
        ]
        .into_iter()
        .map(|layout| {
            let width = layout.channels();
            let fold = ObjectFold::for_layout(&layout).expect("a fold");
            let mut gains = vec![0.0f64; width];
            let rows = (0..width)
                .map(|channel| {
                    elements
                        .iter()
                        .map(|position| {
                            fold.gains(*position, &mut gains);
                            gains[channel]
                        })
                        .collect()
                })
                .collect();
            Presentation {
                channels: width,
                rows,
            }
        })
        .collect();

        // And the last one, which wants the elements themselves.
        out.push(Presentation {
            channels: elements.len(),
            rows: (0..elements.len())
                .map(|element| {
                    let mut row = vec![0.0; elements.len()];
                    row[element] = 1.0;
                    row
                })
                .collect(),
        });
        out
    }

    /// Arranging the elements cannot carry a 7.1, and the hierarchy can.
    ///
    /// The measurement that decided the design. Both halves are here because
    /// the second only means something against the first: storing the elements
    /// in a clever order gets six of the seven rows in and stops, for a reason
    /// no better order fixes — the two rows the 7.1 adds reach the height
    /// elements, which are stored in channels 8 to 11 and outside the eight the
    /// 7.1 carries. Storing the presentations instead gets all of them.
    #[test]
    fn the_hierarchy_carries_what_an_element_order_cannot() {
        let elements = scene();
        let presentations = presentations(&elements);

        // What arranging elements gives: each channel an element, and the
        // narrow presentations unable to reach past their own.
        let as_elements = hierarchy::Hierarchy {
            rows: (0..elements.len())
                .map(|element| {
                    let mut row = vec![0.0; elements.len()];
                    row[element] = 1.0;
                    row
                })
                .collect(),
            within: presentations
                .iter()
                .flat_map(|p| std::iter::repeat_n(p.channels, p.rows.len()))
                .take(elements.len())
                .collect(),
            filled: vec![false; elements.len()],
        };
        let (which, channel) = hierarchy::unreachable(&as_elements, &presentations)
            .expect("elements in channels cannot carry a fold");
        println!("  elements in channels: presentation {which} cannot reach its channel {channel}");
        assert_eq!(which, 0, "the stereo is the first that cannot");

        // And what the hierarchy gives.
        let built = hierarchy::build(&presentations, elements.len()).expect("a hierarchy");
        assert_eq!(built.rows.len(), elements.len(), "one row per element");
        assert_eq!(
            hierarchy::unreachable(&built, &presentations),
            None,
            "a presentation cannot reach one of its own channels"
        );
        println!("  hierarchy: {:?}", built.within);

        // Which presentation pays for which channel. The stereo takes two, the
        // 5.1 four more, the 7.1 two, and the rest restore the elements.
        let mut paid: Vec<usize> = built.within.clone();
        paid.dedup();
        assert_eq!(paid, vec![2, 6, 8, 12], "each presentation adds its own");

        // And the cascade that builds it exists: every row can be brought into
        // the channel that carries it, which is what an encoder has to write.
        let arrangement = hz_mlp::arrange::arrange(&built.rows, &built.within, elements.len())
            .expect("a cascade for the hierarchy");
        println!(
            "  cascade: {} steps, {} of {} channels brought in",
            arrangement.steps.len(),
            arrangement.hosts.iter().flatten().count(),
            built.rows.len()
        );

        let mut hosts: Vec<usize> = arrangement.hosts.iter().flatten().copied().collect();
        let brought = hosts.len();
        hosts.sort_unstable();
        hosts.dedup();
        assert_eq!(hosts.len(), brought, "two channels shared a host");

        // 🔴 And what the cascade *leaves* still carries every presentation.
        // Six of the twelve rows needed no channel of their own, so six
        // channels hold what they always held; the claim is not that the
        // channels equal the hierarchy's rows but that a presentation reading
        // its prefix can still produce its own. That is the property, and it is
        // checked against what the arithmetic actually left there.
        let stored_as = hierarchy::Hierarchy {
            rows: arrangement.held.clone(),
            within: built.within.clone(),
            filled: built.filled.clone(),
        };
        let through_order: Vec<Presentation> = presentations
            .iter()
            .map(|presentation| Presentation {
                channels: presentation.channels,
                rows: presentation.rows.clone(),
            })
            .collect();
        for (which, presentation) in through_order.iter().enumerate() {
            let one = hierarchy::leak(&stored_as, std::slice::from_ref(presentation));
            println!(
                "    presentation {which} ({} ch): {one:.2e} of its own rows out of reach",
                presentation.channels
            );
        }
        let leak = hierarchy::leak(&stored_as, &through_order);
        println!("  what a presentation cannot reach of its own rows: {leak:.2e}");
        // Measured: 2.9e-5, 1.0e-4, 1.5e-4, 0. Fourteen-bit coefficients put
        // the floor at about 6e-5 and a cascade accumulates a few of them, so
        // this is that floor and nothing else. It is not zero and is not meant
        // to be: a fold is carried to the precision of the field it is written
        // with. What is exact is the programme, and the round trip below is
        // what says so.
        assert!(
            leak < 1e-3,
            "the cascade left a presentation unable to reach its own channels: {leak:.2e}"
        );

        // And it costs the programme nothing, which is the only thing never
        // traded. The encoder undoes the declared steps, last to first; a
        // decoder applies them in order and has the elements back.
        let source: Vec<Vec<i32>> = (0..elements.len())
            .map(|channel| {
                (0..193)
                    .map(|frame| {
                        let n = (frame * 7919 + channel * 104_729) as i32;
                        (n % 16_777_216) - 8_388_608
                    })
                    .collect()
            })
            .collect();
        let mut stored = source.clone();
        for step in arrangement.steps.iter().rev() {
            hz_mlp::arrange::unapply(step, &mut stored);
        }
        assert_ne!(stored, source, "the cascade did nothing at all");
        for step in &arrangement.steps {
            hz_mlp::arrange::apply(step, &mut stored);
        }
        assert_eq!(stored, source, "the round trip lost a sample");
    }
}

#[cfg(test)]
mod refused_folds_tests {
    use super::refused_runs;
    use hz_mlp::encoder::{FoldRefusal, RefusedFolds};

    fn at(interval: u64, why: FoldRefusal) -> RefusedFolds {
        RefusedFolds {
            interval,
            first_frame: interval * 5120,
            frames: 5120,
            why,
        }
    }

    /// Consecutive intervals refused for one reason are one line, with the
    /// time they span; a change of reason or a gap starts another.
    #[test]
    fn refused_intervals_are_listed_as_runs() {
        let refused = [
            at(260, FoldRefusal::Presentation(6)),
            at(261, FoldRefusal::Presentation(6)),
            at(262, FoldRefusal::Presentation(6)),
            at(263, FoldRefusal::OverTheDomain),
            at(265, FoldRefusal::Cascade),
        ];
        assert_eq!(
            refused_runs(&refused, 48_000, 12),
            [
                "intervals 260–262, 27.733–28.053 s: the 6-channel presentation could not be \
                 written over what the channels hold",
                "interval 263, 28.053–28.160 s: the cascade would have left the codec's \
                 twenty-four bits",
                "interval 265, 28.267–28.373 s: no cascade could host the rows",
            ]
        );
    }

    /// Past the runs it lists, one line counts the rest.
    #[test]
    fn the_runs_not_listed_are_counted() {
        let refused: Vec<RefusedFolds> =
            (0..10).map(|n| at(n * 2, FoldRefusal::Hierarchy)).collect();
        let lines = refused_runs(&refused, 48_000, 3);
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[3], "and 7 more intervals in 7 more runs");
    }
}
