//! `--overlay`: keeping a programme's elements and panning its last few
//! objects onto them, whatever the stream is written as.
//!
//! The mode is the encoder's and not a format's. Its arithmetic — which
//! elements a source may be panned onto, the fit, the fallback, the guards,
//! which elements are copied and which mixed, the ramps, the limiter — is
//! decided here block by block, and a writer is handed the decision: an
//! element to copy from a master channel, or an element's mixed samples.
//! What differs between the formats is only what a decoder applies to an
//! element before rendering it, which a writer states per element per block:
//! a TrueHD stream's element gain is metadata a decoder applies, so a source
//! added to it is divided by it first; an IAMF object carries its gain in its
//! samples, so nothing is divided. See [`Kept::stated`].
//!
//! See [`hz_cluster::overlay`] for what the mode is for, and `docs/encode.md`
//! for what it guarantees and why it refuses.

use crate::part::Part;
use hz_cluster::Clustering;
use hz_cluster::mix::Limiter;
use hz_cluster::scene::Scene;
use hz_core::{Error, Result};
use hz_io::paths::{aliases, refuse_inputs};
use hz_render::Keyframe;
use hz_render::Mode;
use std::path::{Path, PathBuf};

/// What an overlay refuses to write, and what it only remarks on.
///
/// # Why an encoder refuses at all
///
/// Every other thing this encoder measures it *reports*: the fold's cost, the
/// wobble, the clipped samples. A caller reads the summary and decides. An
/// overlay is different in one way that matters — it is run by a pipeline, on
/// a programme nobody has listened to yet, and the failure it can produce is
/// **a line of dialogue in the wrong place or missing from a downmix**. That
/// is not a number a log should carry quietly past a caller who did not think
/// to grep for it. So the bounds below stop the encode: `error: …` on standard
/// error and a non-zero exit, which a process host already turns into a failed
/// step.
///
/// Each bound is a flag, and nought turns that one off — because a bound
/// chosen here is chosen without a programme to choose it on, and a caller who
/// has listened knows better than this does. See `docs/encode.md`.
///
/// # Voiced blocks
///
/// Every count below is over the blocks in which the source was **above the
/// audibility floor** — see [`hz_cluster::floor`]. A dub is silent most of the
/// time, and a guard that counted silent blocks would measure how much of the
/// programme nobody is speaking in.
#[derive(Debug, Clone, Copy)]
pub struct Bounds {
    /// How far a source may be from where it asked to be, in degrees, before
    /// the block counts against it. Refused past [`OVERLAY_SHARE`] of the
    /// voiced blocks, or on any run longer than [`OVERLAY_RUN`].
    ///
    /// Thirty degrees is not a localisation bound — it is far past one. It is
    /// the point at which a voice is in a different part of the room from the
    /// picture, which is what a dub cannot ship with. Half of it is remarked
    /// on, which is about where the rear blur stops forgiving.
    pub drift: f64,
    /// The least the strongest element carrying a source may hold, as a
    /// fraction of the source's own level. Under it the source is diffuse:
    /// no one element is rendering it, so it arrives from everywhere the fit
    /// reached and moves whenever any of those elements does.
    ///
    /// A half is one element holding three quarters of the power. Refused past
    /// [`OVERLAY_SHARE`] of the voiced blocks.
    pub spread: f64,
    /// How much of the source's movement may be movement nobody asked for, as
    /// a percentage of the windows it was heard in — `hz_cluster::motion`'s
    /// `wobbling`, measured on where the carriers actually put the source.
    ///
    /// The sources of a dub are **static**, so every out-and-back in that
    /// measurement is the breathing the mode's own documentation warns about:
    /// a still voice carried by moving elements. This is the guard that
    /// catches it, and it is the only one that needs a time axis to see the
    /// defect at all.
    pub wobble: f64,
    /// How far a source's rendered level may be from what it asked for, in
    /// decibels, on any presentation the stream is played through.
    ///
    /// The guard the note that specified this mode called for in loudness
    /// terms, and it is computed from geometry rather than from BS.1770 over
    /// the audio: what a source comes out at on a presentation is a linear
    /// function of its weights and the elements' positions, which
    /// `hz_cluster::metric` already reports per presentation as `energy`. No
    /// filter, no block of audio, exact rather than estimated — and it
    /// catches the case the note was worried about, a voice landed on an
    /// element with a small stereo fold coefficient and vanishing from the
    /// downmix.
    pub level: f64,
    /// The worst a source's fold may cost, as a fraction of its own gain
    /// vector — `hz_cluster::metric`'s own measure, restricted to the sources.
    /// The elements are not in it: they are not folded.
    pub cost: f64,
    /// Whether a source the fit could not place acceptably is routed to the
    /// nearest bed element outright. See [`Overlaid::fell_back`].
    pub fallback: bool,
    /// How far under the block's loudest object a source may be, in
    /// decibels, and still be judged by the guards on where it is: drift,
    /// spread, and no carrier at all. Nought judges every audible block.
    ///
    /// # Masked is not silent
    ///
    /// Those three guards are about *where* a voice is heard. A voice twenty
    /// decibels under the loudest thing playing is at the edge of being
    /// noticed and is no longer localised, so nobody can hear that it is in
    /// the wrong place either; a programme refused for it is refused for
    /// something no listener will notice. That is a different question from
    /// whether the voice is there, which [`hz_cluster::floor`] answers, and
    /// deliberately not by its neighbours: a voice under an explosion is
    /// still a voice. So a masked source is mixed, carried and fallen back
    /// exactly as before. Only the count against it changes.
    ///
    /// Twenty is an estimate from what masking is known to do, not a
    /// measure. The relative floor's forty would be too lenient for this: a
    /// surround voice thirty under the centre's dialogue is already one
    /// nobody can place.
    ///
    /// The loudest object is any object of the block, a kept element or a
    /// source, since a voice is masked by whatever plays. A masked block counts
    /// neither for a source nor against it: it is out of the shares'
    /// denominators as well as their numerators, and it neither extends a run
    /// nor breaks one, except that a block that shows the source back in
    /// place ends its run whatever its level, since that is geometry and
    /// not hearing.
    pub masking: f64,
}

/// The bounds as they ship — see [`Bounds`], which says where each comes
/// from. One place, so the flag's default and the struct's cannot drift apart.
pub const OVERLAY_DRIFT: f64 = 30.0;
pub const OVERLAY_SPREAD: f64 = 0.5;
pub const OVERLAY_WOBBLE: f64 = 5.0;
pub const OVERLAY_LEVEL: f64 = 2.0;
pub const OVERLAY_COST: f64 = 0.5;
pub const OVERLAY_MASKING: f64 = 20.0;

impl Default for Bounds {
    fn default() -> Self {
        Self {
            drift: OVERLAY_DRIFT,
            spread: OVERLAY_SPREAD,
            wobble: OVERLAY_WOBBLE,
            level: OVERLAY_LEVEL,
            cost: OVERLAY_COST,
            fallback: true,
            masking: OVERLAY_MASKING,
        }
    }
}

impl Bounds {
    /// [`Bounds::masking`] as the fraction of the loudest object's power a
    /// source has to carry to be judged; nought when the margin is declined,
    /// which every source carries.
    pub fn masked_under(&self) -> f64 {
        if self.masking > 0.0 {
            10f64.powf(-self.masking / 10.0)
        } else {
            0.0
        }
    }
}

/// What shapes an overlay beyond its sources: the same options, with the
/// same defaults, whichever stream it is written into, because it is the
/// same computation.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// How far a bed-only fit may land from a source before the moving
    /// elements are let in — `hz_cluster::overlay::BEDS_FIRST`. `None`
    /// declines the preference and fits over every element.
    pub beds_first: Option<f64>,
    /// What the caller actually typed for it, so that a negative reach can be
    /// refused rather than read as the preference declined.
    pub beds_asked: f64,
    /// What an overlay refuses to write — see [`Bounds`].
    pub bounds: Bounds,
    /// Whether a source may take a spare element of its own when the stream
    /// has room for more elements than the master brings — see
    /// [`spare_slots`]. Off, the stream is exactly as wide as the master and
    /// every source is panned.
    pub spare: bool,
    /// Where the block-by-block account goes — see [`Setup::report`].
    pub report: Option<PathBuf>,
    /// Where the list of the passages past a bound goes — see
    /// [`write_passages`].
    pub passages: Option<PathBuf>,
}

impl Options {
    /// Refuse what no overlay can be asked for.
    ///
    /// Only the asked-for reach can be negative: the command line turns
    /// anything not above nought into `None`, so testing the option as well
    /// would be testing a thing that cannot happen.
    ///
    /// Nor may two of what the encode writes — the stream at `out`, the block
    /// report and the list of passages — be one file: the list is written
    /// last, over a stream that took hours. And neither of the last two may
    /// be one of `read`, every file the encode reads, the stream being
    /// checked against them as any command's is.
    pub fn check(&self, input: &Path, read: &[PathBuf], out: &Path) -> Result<()> {
        if self.beds_asked < 0.0 {
            return Err(Error::unsupported(
                input,
                format!(
                    "a bed reach of {}; it is a distance, so nought declines the preference \
                     and anything below that is a typed minus sign",
                    self.beds_asked
                ),
            ));
        }
        for path in [&self.report, &self.passages].into_iter().flatten() {
            refuse_inputs(read, path)?;
        }
        let written = [
            ("--out", Some(out)),
            ("--overlay-report", self.report.as_deref()),
            ("--overlay-passages", self.passages.as_deref()),
        ];
        for (index, (flag, path)) in written.iter().enumerate() {
            for (other, beside) in &written[..index] {
                if let (Some(path), Some(beside)) = (path, beside)
                    && one_file(path, beside)?
                {
                    return Err(Error::unsupported(
                        *path,
                        format!(
                            "`{other}` and `{flag}` are the same file; one would overwrite the other"
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Whether writing to `a` and to `b` would write to one file, whether or not
/// it is there yet. Something that is there and keeps nothing — `/dev/null`,
/// a pipe — is not a file to overwrite.
///
/// Two new names in one directory that differ by case alone are taken for
/// one: they are on a volume that does not tell case apart, any system mounts
/// such volumes, and nothing says so before a file is made. Nobody is known
/// to want a stream and its list told apart by that. Files that are there are
/// compared as the files they are.
fn one_file(a: &Path, b: &Path) -> Result<bool> {
    let (a, b) = (destination(a), destination(b));
    if a.exists() && b.exists() {
        return Ok(a.is_file() && aliases(&a, &b)?);
    }
    if a.exists() || b.exists() {
        return Ok(false);
    }
    // The directory is there, or nothing is written: the file it is, since
    // its own name may be spelt two ways too.
    let name = |path: &Path| path.file_name().map(|n| n.to_string_lossy().to_lowercase());
    Ok(match (a.parent(), b.parent()) {
        (Some(dir), Some(beside)) if dir.exists() && beside.exists() => {
            name(&a) == name(&b) && aliases(dir, beside)?
        }
        _ => false,
    })
}

/// The file that creating `path` would write to: through its links, the last
/// of which may name a file that is not there yet.
fn destination(path: &Path) -> PathBuf {
    let mut path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    // As many links as Linux follows before it gives up.
    for _ in 0..40 {
        if let Ok(there) = path.canonicalize() {
            return there;
        }
        let Ok(target) = std::fs::read_link(&path) else {
            break;
        };
        path = path.parent().unwrap_or(Path::new("")).join(target);
    }
    match (path.parent().map(Path::canonicalize), path.file_name()) {
        (Some(Ok(dir)), Some(name)) => dir.join(name),
        _ => path,
    }
}

/// How many of a master's `parts` an overlay of its last `sources` objects
/// keeps as elements: the ones before the sources, of which there has to be
/// at least one.
pub fn kept(input: &Path, parts: usize, sources: usize) -> Result<usize> {
    if sources == 0 {
        return Err(Error::unsupported(
            input,
            "`--overlay 0`; an overlay with no sources is a plain encode of the master, which is \
             what leaving the flag off already does",
        ));
    }
    parts
        .checked_sub(sources)
        .filter(|kept| *kept > 0)
        .ok_or_else(|| {
            Error::unsupported(
                input,
                format!(
                    "{sources} overlay sources out of {parts} objects; the sources are the \
                     master's *last* objects and the ones before them are the elements they are \
                     panned onto, so there has to be at least one of those"
                ),
            )
        })
}

/// What [`beds_among`] reads of each of `parts`: its keyframes and whether
/// the master declared it a bed channel, or `None` for the LFE.
pub fn described(parts: &[Part]) -> Vec<Option<(&[Keyframe], bool)>> {
    parts
        .iter()
        .map(|part| match part {
            Part::Lfe { .. } => None,
            Part::Bed { .. } => Some((&[][..], true)),
            Part::Object { keyframes, .. } => Some((&keyframes[..], false)),
        })
        .collect()
}

/// What [`spare_slots`] reads of each source: where it starts.
pub fn origins(sources: &[Part]) -> Vec<Option<[f64; 3]>> {
    sources.iter().map(Part::origin).collect()
}

/// What share of the voiced blocks a bound may be exceeded in before the
/// encode is refused.
///
/// A twentieth. Not nought, because a bound crossed in one block of a
/// programme is a block, and a dub that is refused for one block is a dub
/// nobody can ship; not more, because a twentieth of the voiced blocks is
/// already several seconds of dialogue in the wrong place over a feature.
pub const OVERLAY_SHARE: f64 = 0.05;

/// The longest unbroken run a bound may be exceeded for, in seconds, whatever
/// the share.
///
/// Two seconds is a sentence. A share says how much of a programme is wrong
/// and says nothing about whether it is wrong *all at once*, and those are
/// different failures: a twentieth scattered over a feature is a fault nobody
/// localises, and a twentieth in one place is a scene.
pub const OVERLAY_RUN: f64 = 2.0;

/// Samples in one overlay block: thirty-two forty-sample units, 1280 at
/// 48 kHz (26.7 ms) and as many more as the rate is a multiple of its family's
/// base — long enough that a block's power is an estimate rather than noise,
/// short enough that a weight's ramp still tracks what it carries.
///
/// The same block whatever the stream is written as, because the block is
/// where the fit is decided and the weights ramp across: two writers with
/// different blocks would write different overlays of one programme.
pub fn block_samples(sample_rate: u32) -> usize {
    let base = if sample_rate.is_multiple_of(44_100) && !sample_rate.is_multiple_of(48_000) {
        44_100
    } else {
        48_000
    };
    1280 * (sample_rate / base).max(1) as usize
}

/// One kept element as a block ends: where the master has put it, and what a
/// decoder applies to its own samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kept {
    pub position: [f64; 3],
    /// What a decoder multiplies the element's samples by before rendering
    /// it, so what a source's weight onto it is divided by for the sum to
    /// come out where the source asked; nought for an element a decoder
    /// silences, which carries nothing a source could be heard through.
    ///
    /// The writer's to say: a TrueHD element's gain is in its metadata, in
    /// the whole decibels the syntax carries; an IAMF object's is in its
    /// samples already, and this is one while it is heard at all.
    pub stated: f64,
}

/// One source as a block ends: where it asks to be, how wide, how it asks to
/// be rendered, and — for a source that took a spare element of its own —
/// what a decoder applies to that element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Voice {
    pub position: [f64; 3],
    pub spread: f64,
    pub mode: Mode,
    pub stated: f64,
}

impl Voice {
    pub fn of(state: &Keyframe, stated: f64) -> Self {
        Self {
            position: state.position,
            spread: state.spread,
            mode: state.mode,
            stated,
        }
    }
}

/// What an overlay is set up with, once for the programme.
pub struct Setup<'a> {
    /// How many trailing objects of the master are sources.
    pub sources: usize,
    /// Elements the master brought, the low frequency channel included.
    pub elements: usize,
    /// Which sources take a spare element of their own — see
    /// [`spare_slots`].
    pub slots: Vec<usize>,
    /// Which elements are bed channels — see [`beds_among`].
    pub beds: Vec<bool>,
    /// How many of those the master declared.
    pub declared_beds: usize,
    /// The master channel of each element, slots included: see
    /// [`Overlaid::channels`].
    pub channels: Vec<Option<usize>>,
    pub bounds: Bounds,
    /// How far a bed-only fit may land before the moving elements are let in;
    /// `None` declines the preference. See `hz_cluster::overlay::BEDS_FIRST`.
    pub beds_first: Option<f64>,
    /// Where the block-by-block account goes, if anywhere.
    pub report: Option<&'a Path>,
    /// How long one block lasts, for the ruler that measures movement.
    pub seconds_a_block: f64,
    /// Whether to keep every passage past a bound ([`Overlaid::passages`]),
    /// which costs a little every block and room for as long as it runs.
    pub passages: bool,
}

/// One block, as the writer hands it over.
#[derive(Debug, Clone, Copy)]
pub struct Block {
    /// One when element 0 is the low frequency channel, which has no signal
    /// among the objects; nought otherwise. The other kept elements are the
    /// objects in order, element `first + o` carrying object `o`.
    pub first: usize,
    /// Elements the stream carries: the kept ones, then the spare slots.
    pub elements: usize,
    pub frames: usize,
}

/// What a block mixes through: the writer's buffers, kept across blocks.
pub struct Buffers<'a> {
    /// The block's scene, every object in it — the kept elements' and the
    /// sources' — pushed and finished: where the energies the fit and the
    /// guards weigh by come from.
    pub scene: &'a Scene,
    /// Every object's samples for the block, as the mix takes them: the kept
    /// elements', then the sources'.
    pub signals: &'a [Vec<f32>],
    /// Each object's gain, applied before its weights: the sources' are the
    /// caller's, the elements' are set to one here.
    pub gains: &'a mut [f64],
    pub mixed: &'a mut Vec<Vec<f32>>,
    /// The previous block's mix matrix, which this one ramps from.
    pub from: &'a mut Vec<Vec<f64>>,
    pub limiter: Option<&'a mut Limiter>,
    /// The top of the writer's domain, as a fraction of full scale, for the
    /// limiter.
    pub ceiling: f64,
    pub floor: &'a hz_cluster::floor::Floor,
    pub renderers: &'a [Box<dyn hz_render::Renderer>],
}

/// What a block cost, for the writer's running totals.
#[derive(Debug, Clone, Copy, Default)]
pub struct Spent {
    /// The sources' fold cost over the presentations, mean and worst, when
    /// any source was judged.
    pub cost: Option<(f64, f64)>,
}

/// The writer's running totals, which the guards read beside their own.
pub struct Totals<'a> {
    pub blocks: u64,
    /// The sources' fold cost, summed over the blocks.
    pub mean: f64,
    pub clipped: u64,
    pub limiter: Option<&'a Limiter>,
}

/// Keeping the master's elements and panning its last few objects onto them
/// — `--overlay`. See [`hz_cluster::overlay`] for what this is for.
pub struct Overlaid {
    pub overlay: hz_cluster::overlay::Overlay,
    /// How many trailing objects of the master are sources rather than
    /// elements.
    pub sources: usize,
    /// Elements the master brought, the low frequency channel included. The
    /// sources that took a spare slot are written after these.
    pub elements: usize,
    /// One source's weights over this block's carriers, and the elements'
    /// metadata for the payload. Both are refilled rather than rebuilt: a
    /// block is 27 ms, and an allocation a block is an allocation forty times
    /// a second for the length of a feature.
    pub row: Vec<f64>,
    /// Which elements this block mixed, for the limiter.
    pub live: Vec<bool>,
    /// The sources that were panned rather than given an element, and their
    /// rows, rebuilt each block — what the metric judges.
    pub panned: Vec<hz_cluster::Object>,
    /// Whether each source took a spare element, by index. The same fact as
    /// [`Overlaid::slots`], in the shape three hot loops a block want it in.
    pub slotted: Vec<bool>,
    /// Which source took which spare element of its own, in the order the
    /// slots are written. See [`spare_slots`] and `docs/encode.md`.
    pub slots: Vec<usize>,
    /// The elements a source may be panned onto this block: active, not
    /// muted, and not the low frequency channel. Refilled every block.
    pub carriers: Vec<hz_cluster::overlay::Carrier>,
    /// Which elements are bed channels — see [`beds_among`], which works it
    /// out rather than trusting the master to declare it. Decided once, since
    /// it is a property of the whole programme and not of a block.
    pub beds: Vec<bool>,
    /// How many of them the master declared, so the summary can say which
    /// regime a run was in.
    pub declared_beds: usize,
    /// `weights[source][element]` as the fit gave them: what the held set is
    /// judged on and what the mix is built from.
    ///
    /// Two buffers that **swap** at the end of every block, so that a block
    /// costs no allocation. Between blocks `previous` therefore holds the
    /// latest answer and `weights` is the spare the next fit will fill —
    /// which is the right way round for the next block and the wrong way
    /// round for anything reading them afterwards.
    pub weights: Vec<Vec<f64>>,
    pub previous: Vec<Vec<f64>>,
    /// The sources as the fit sees them, rebuilt each block from the master's
    /// state and the block's own energies.
    pub fitting: Vec<hz_cluster::Object>,
    /// The mix matrix over every object of the master: an element carrying
    /// itself, a source spread over the carriers and divided by their gains.
    pub mix: Vec<Vec<f64>>,
    /// Where every element is this block, for the presentations.
    pub positions: Vec<[f64; 3]>,
    /// And the gain the payload states for each, in the same order: what a
    /// decoder rendering the elements applies, so what the presentations
    /// have to fold them at to sound like it.
    pub stated: Vec<f64>,
    /// Which elements a source reaches this block or reached last — the rest
    /// are copied through rather than mixed, and so are not rounded either.
    pub touched: Vec<bool>,
    /// Per element, the source channel it is copied from, or `None` when it is
    /// one of the few that this block actually mixes.
    pub copy_from: Vec<Option<usize>>,
    /// Element-blocks copied through untouched, and element-blocks mixed.
    pub copied: u64,
    pub remixed: u64,
    /// Blocks where an audible source had no carrier at all.
    pub stranded: u64,
    /// And the ones of those the guards judged — see [`Overlaid::exposed`].
    pub over_stranded: u64,
    /// How far the carriers put the audible sources from where they asked to
    /// be, summed and at its worst — see `hz_cluster::overlay::drift`.
    pub drift: f64,
    pub drifted: u64,
    pub worst_drift: f64,
    /// What the encode refuses to write, and what it only remarks on.
    pub bounds: Bounds,
    /// Source-blocks the guards on where a source is judged: audible, and
    /// within [`Bounds::masking`] of the block's loudest object. A share of
    /// [`Overlaid::drifted`], which counts every audible one; the rest were
    /// masked.
    pub exposed: u64,
    /// The worst drift over those, which is what the remark on drift quotes.
    pub worst_exposed_drift: f64,
    /// Blocks in which each bound was exceeded. Drift and spread count
    /// source-blocks, over [`Overlaid::exposed`]: a source is counted once a
    /// block, in the blocks it was judged in. Level and cost count blocks,
    /// over [`Overlaid::voiced`], since the metric judges every panned
    /// source at once.
    pub over_drift: u64,
    /// And over half of it, which is what the remark is about — a remark that
    /// quotes the refusal's share beside the half bound contradicts itself.
    pub over_half_drift: u64,
    pub over_spread: u64,
    pub over_level: u64,
    pub over_cost: u64,
    /// The longest unbroken run of blocks a source was past the drift bound
    /// for, and the run each source is in now, with the block it began on.
    /// In judged blocks: a masked one inside a run is in its stretch and not
    /// in its length. The summary turns them into seconds.
    pub run: Vec<u64>,
    pub run_from: Vec<u64>,
    pub worst_run: u64,
    /// Whose the longest run is and where it ends, so that a refusal can say
    /// where to listen: a stream left on disk "so it can be heard" is no use
    /// without the minute to hear. The first of two equal runs is the one
    /// named.
    pub worst_run_at: Option<RunAt>,
    /// The same for a source with nowhere at all to go, and the run it is in.
    pub stranded_run: Vec<u64>,
    pub stranded_from: Vec<u64>,
    pub worst_stranded_run: u64,
    pub worst_stranded_run_at: Option<RunAt>,
    /// How far a source's rendered level strayed on any presentation, at its
    /// worst, in decibels; and the worst a source's fold cost, with what each
    /// presentation cost in the block that was worst.
    pub worst_level: f64,
    pub worst_cost: f64,
    pub worst_cost_where: String,
    /// Every passage a source was past a bound in, the shares and the longest
    /// run above being what they add up to; `None` unless asked for
    /// ([`Setup::passages`]).
    pub passages: Option<Passages>,
    /// What each panned source's fold cost in a block, for the passages.
    fared: Vec<Option<f64>>,
    /// Where the carriers actually put each source, block after block, and
    /// what of that movement nobody asked for — `hz_cluster::motion`. The
    /// sources are static, so all of it is invented.
    pub motion: hz_cluster::motion::Motion,
    pub resultants: Vec<[f64; 3]>,
    pub energies: Vec<f64>,
    /// Where each source was last heard, held through the silence after it so
    /// that a phrase boundary is not read as movement. `None` before a source
    /// has ever been audible.
    pub resting: Vec<Option<[f64; 3]>>,
    /// Whether each source was above the floor this block and the last, which
    /// is what decides an element is copied rather than what its weights say.
    pub audible: Vec<bool>,
    pub was_audible: Vec<bool>,
    /// Blocks in which nothing at all was mixed — every element copied — which
    /// is the share of the *running time* the fast path took, as against the
    /// share of element-blocks it took.
    pub whole: u64,
    /// Blocks in which at least one source was above the audibility floor,
    /// which is what every share below is a share *of*. A dub is silent most
    /// of the time, and a guard counting silent blocks would measure how much
    /// of the programme nobody is speaking in.
    pub voiced: u64,
    /// Source-blocks routed to the nearest bed because the fit could not place
    /// them acceptably — see `--overlay-fallback`.
    pub fell_back: u64,
    /// The clustering the sources are judged as, rebuilt each block: the
    /// elements where the master put them, and the sources' own weights.
    pub judged: Clustering,
    /// Where the block-by-block account goes, when one was asked for.
    ///
    /// # Why an encoder writes down its own workings
    ///
    /// The invariants this mode rests on are statements about *arithmetic*:
    /// an element no source reached is the master's samples unchanged, and one
    /// a source reached is those samples plus the sources under the weights
    /// the fit chose, ramped across the block. A checker holding only the
    /// master and the decoded stream can verify the first and can only guess
    /// at the second — it would have to re-derive the fit, which is the very
    /// thing being checked.
    ///
    /// So the encoder says what it did: which elements it copied, which it
    /// mixed, and with what. `cargo xtask overlay-check` then recomputes the
    /// mix with `hz_cluster::mix::mix` — the same function, not a second
    /// implementation of it — and compares sample for sample.
    ///
    /// Off by default and free when off: a run that asks for no account
    /// touches none of this.
    pub report: Option<std::io::BufWriter<std::fs::File>>,
    /// Blocks and samples written so far, so the account can say where it is
    /// without the span loop having to tell it.
    pub reported_blocks: u64,
    pub reported_at: u64,
    /// The master channel each element's own audio is — the kept elements',
    /// then the spare slots' sources' — or `None` for an element that has
    /// none. What a copied element is copied from, and what the account names.
    pub channels: Vec<Option<usize>>,
    /// What a decoder applies to each element this block, by element: what a
    /// source's weight onto it is divided by, nought for one it silences.
    pub by_element: Vec<f64>,
    /// The block's kept elements and sources, as the caller states them —
    /// see [`Overlaid::span`]. Filled by the caller and refilled every block.
    pub kept: Vec<Option<Kept>>,
    pub voices: Vec<Voice>,
}

impl Overlaid {
    pub fn new(input: &Path, setup: Setup<'_>) -> Result<Self> {
        let Setup {
            sources,
            elements,
            slots,
            beds,
            declared_beds,
            channels,
            bounds,
            beds_first,
            report,
            seconds_a_block,
            passages,
        } = setup;
        let width = elements + slots.len();
        debug_assert_eq!(channels.len(), width);
        Ok(Self {
            overlay: hz_cluster::overlay::Overlay::new()
                .map_err(|why| Error::unsupported(input, why.to_string()))?
                .preferring(beds_first),
            sources,
            elements,
            row: Vec::new(),
            live: Vec::new(),
            slotted: {
                let mut flags = vec![false; sources];
                for index in &slots {
                    flags[*index] = true;
                }
                flags
            },
            panned: Vec::new(),
            slots,
            beds,
            declared_beds,
            carriers: Vec::new(),
            weights: Vec::new(),
            previous: vec![vec![0.0; width]; sources],
            fitting: Vec::new(),
            mix: Vec::new(),
            positions: Vec::new(),
            stated: Vec::new(),
            touched: Vec::new(),
            copy_from: Vec::new(),
            copied: 0,
            remixed: 0,
            stranded: 0,
            over_stranded: 0,
            drift: 0.0,
            drifted: 0,
            worst_drift: 0.0,
            bounds,
            exposed: 0,
            worst_exposed_drift: 0.0,
            over_drift: 0,
            over_half_drift: 0,
            over_spread: 0,
            over_level: 0,
            over_cost: 0,
            run: vec![0; sources],
            run_from: vec![0; sources],
            worst_run: 0,
            worst_run_at: None,
            stranded_run: Vec::new(),
            stranded_from: Vec::new(),
            worst_stranded_run: 0,
            worst_stranded_run_at: None,
            worst_level: 0.0,
            worst_cost: 0.0,
            worst_cost_where: String::new(),
            passages: passages.then(|| Passages::new(seconds_a_block)),
            fared: Vec::new(),
            motion: hz_cluster::motion::Motion::new(hz_cluster::motion::HEARING, seconds_a_block),
            resultants: Vec::new(),
            energies: Vec::new(),
            resting: Vec::new(),
            audible: Vec::new(),
            was_audible: Vec::new(),
            whole: 0,
            voiced: 0,
            fell_back: 0,
            judged: Clustering {
                positions: Vec::new(),
                directions: Vec::new(),
                weights: Vec::new(),
                owners: Vec::new(),
                modes: Vec::new(),
                bounded: 0,
            },
            report: match report {
                Some(path) => Some(std::io::BufWriter::new(
                    std::fs::File::create(path).map_err(|e| Error::io(path, e))?,
                )),
                None => None,
            },
            reported_blocks: 0,
            reported_at: 0,
            channels,
            by_element: Vec::new(),
            kept: Vec::new(),
            voices: Vec::new(),
        })
    }

    /// Keep the master's elements and pan its last few objects onto them, for
    /// one block.
    ///
    /// The elements arrive as they are: element `e` carries its own channel,
    /// under its own metadata. A source is panned onto the elements that are
    /// live this block — see [`hz_cluster::overlay`] — and added to them,
    /// divided by what a decoder applies to each ([`Kept::stated`]) so that
    /// what a decoder renders is the element as it was plus the source where
    /// it asked to be.
    ///
    /// The caller fills [`Overlaid::kept`] — every kept element as the block
    /// ends, `None` for the low frequency channel, which is never panned onto
    /// — and [`Overlaid::voices`], every source, and is handed back, per
    /// element, either [`Overlaid::copy_from`] — the master channel to copy —
    /// or its mixed samples in `buffers.mixed`.
    ///
    /// # The fast path is the point
    ///
    /// An element no source reaches this block, and reached by none last block
    /// either, is **copied**. Not summed with a row of zeroes and not rounded to
    /// `--fold-depth`: the samples the master brought, written out unchanged. On a
    /// dub that is most of the programme, and it is the difference between a
    /// re-voiced stream and a re-encoded one. The low frequency channel is always
    /// copied, and so is an element a source took a spare slot in, which
    /// carries that source alone.
    pub fn span(&mut self, block: Block, buffers: Buffers<'_>) -> std::io::Result<Spent> {
        let Block {
            first,
            elements,
            frames,
        } = block;
        let Buffers {
            scene,
            signals,
            gains,
            mixed,
            from,
            limiter,
            ceiling,
            floor,
            renderers,
        } = buffers;
        let kept = std::mem::take(&mut self.kept);
        let voices = std::mem::take(&mut self.voices);
        let sources = self.sources;
        let objects = signals.len();
        // The master's own objects, which are the elements, and the ones
        // appended after them, which are the sources. An object's index among
        // the signals is its element's, less the low frequency channel that
        // has no signal of its own here.
        let carried = objects.saturating_sub(sources);
        let mut cost = None;

        // Where each element is, and what a decoder will apply to it. Both are
        // the master's, read off this block's state; the elements are the
        // ones before the sources, and a spare slot's element is the source
        // that took it.
        self.carriers.clear();
        self.positions.clear();
        self.stated.clear();
        self.by_element.clear();
        self.by_element.resize(elements, 1.0);
        for (element, state) in kept.iter().enumerate().take(self.elements) {
            // The low frequency channel has no position and is never panned
            // onto: vector-base panning needs a direction and it has none, and
            // the presentations fold it by its own rule.
            let Some(state) = state else {
                continue;
            };
            self.positions.push(state.position);
            // An element a decoder will silence carries nothing a source could
            // be heard through, and dividing by its gain would divide by
            // nought. *Muted*, and not "inactive": the master's keyframes carry
            // no active flag, so a silenced element is one whose stated gain is
            // nought and nothing here can see any other kind.
            self.by_element[element] = state.stated;
            self.stated.push(state.stated);
            if state.stated <= 0.0 {
                continue;
            }
            self.carriers.push(hz_cluster::overlay::Carrier {
                element,
                position: state.position,
                bed: self.beds.get(element).copied().unwrap_or(false),
            });
        }
        // A source that took a spare element of its own is an element the
        // presentations fold like any other, and it is never a carrier: the
        // scene a source is panned onto is the master's, not the other
        // sources'. Its audio is the source's own, and what a decoder applies
        // to it is the source's.
        for index in &self.slots {
            let voice = &voices[*index];
            self.positions.push(voice.position);
            self.stated.push(voice.stated);
        }

        // Fit the sources onto them.
        let scene_objects = scene.objects();
        self.fitting.clear();
        for (index, voice) in voices.iter().enumerate().take(sources) {
            let object = carried + index;
            self.fitting.push(hz_cluster::Object {
                position: voice.position,
                energy: scene_objects.get(object).map_or(0.0, |o| o.energy),
                size: voice.spread,
                pinned: None,
                mode: voice.mode,
                peak: 0.0,
            });
        }
        self.overlay.fit(
            elements,
            &self.carriers,
            &self.fitting,
            Some(&self.previous),
            &mut self.weights,
        );

        // What the fit did to each source, and whether it is good enough to ship.
        //
        // This runs *before* the mix, because the fallback changes the weights:
        // a source the fit could not place acceptably is routed to the nearest
        // bed outright, which is audible and slightly misplaced rather than
        // diffuse and wandering. See [`Bounds`].
        self.resultants.clear();
        self.energies.clear();
        self.run.resize(self.sources, 0);
        self.run_from.resize(self.sources, 0);
        self.resting.resize(self.sources, None);
        self.stranded_run.resize(self.sources, 0);
        self.stranded_from.resize(self.sources, 0);
        // What a source has to carry for where it is to be heard: within the
        // masking margin of the loudest thing playing, an element or a source.
        // See [`Bounds::masking`]. Nought, the margin declined, is carried by
        // every source.
        let exposure = scene_objects
            .iter()
            .map(|object| object.energy)
            .fold(0.0f64, f64::max)
            * self.bounds.masked_under();
        std::mem::swap(&mut self.was_audible, &mut self.audible);
        self.audible.clear();
        self.audible.resize(self.sources, false);
        self.was_audible.resize(self.sources, false);
        for index in 0..self.sources {
            let source = self.fitting[index];
            let slotted = self.slotted[index];
            // A source with an element of its own is exactly where it asked to
            // be, and a source nobody can hear is not a fact about the
            // programme. Neither is judged, and silence ends a run: see below.
            let voiced = !slotted && floor.heard(source.energy.max(0.0));
            self.audible[index] = voiced;
            self.energies
                .push(if voiced { source.energy.max(0.0) } else { 0.0 });
            if !voiced {
                // **A source nobody can hear carries nothing** — but its weights
                // are left exactly as they were.
                //
                // Zeroing them was the first answer, and it put a fade at every
                // phrase onset: the next audible block then ramped the voice up
                // from nought over 27 ms, because a weight that changed is a
                // weight the mixer crossfades. The weights were never the problem.
                // A silent source contributes `w · 0` whatever `w` is, so what has
                // to change for an element to be *copied* is not the weight but
                // the question asked of it — which is now whether any source
                // reaching it was **audible**, this block or the last. See where
                // `touched` is decided.
                //
                // Keeping them also keeps the held set: the fit is handed the last
                // real answer rather than a row of noughts, so hysteresis survives
                // a pause instead of restarting after every phrase.
                // Where it went is held at the last place it was heard, not reset
                // to where it asked to be. `Motion` judges a window by the
                // loudest the source got anywhere in it, so a window straddling a
                // phrase boundary is judged — and pushing the asked direction
                // through the silence would show it leaving its carriers and
                // coming back, an out-and-back of twice the drift at every
                // onset and release. That is the guard reporting punctuation.
                let held = self
                    .resting
                    .get(index)
                    .copied()
                    .flatten()
                    .unwrap_or_else(|| hz_cluster::direction(source.position));
                self.resultants.push(held);
                // And silence ends a run: two phrases either side of a pause are
                // two runs, not one long one.
                self.run[index] = 0;
                self.stranded_run[index] = 0;
                continue;
            }

            // The source's weights over this block's carriers rather than over
            // every element, which is the shape the measures want. One buffer,
            // refilled: this runs once per audible source per block.
            let row = &mut self.row;
            row.clear();
            row.extend(
                self.carriers
                    .iter()
                    .map(|carrier| self.weights[index][carrier.element]),
            );
            let mut drift = hz_cluster::overlay::drift(source.position, &self.carriers, row);
            let mut spread = hz_cluster::overlay::spread(row);

            // The fallback, on the two conditions a fallback can fix: the source
            // went nowhere at all, or it went somewhere far enough off, or it
            // went everywhere at once. Where it went slightly wrong the fit's
            // answer is better than a bed's, and it is left alone.
            let unplaceable = drift.is_none()
                || drift.is_some_and(|at| self.bounds.drift > 0.0 && at > self.bounds.drift)
                || (self.bounds.spread > 0.0 && spread.strongest < self.bounds.spread);
            if unplaceable && self.bounds.fallback {
                if let Some(slot) =
                    hz_cluster::overlay::nearest_bed(&self.carriers, source.position)
                {
                    row.iter_mut().for_each(|weight| *weight = 0.0);
                    row[slot] = 1.0;
                    for (carrier, weight) in self.carriers.iter().zip(row.iter()) {
                        self.weights[index][carrier.element] = *weight;
                    }
                    drift = hz_cluster::overlay::drift(source.position, &self.carriers, row);
                    spread = hz_cluster::overlay::spread(row);
                    self.fell_back += 1;
                }
            }

            // Whether where the source is can be heard, which is what the
            // guards below judge. Everything else this block does to it — the
            // fit, the fallback above, the mix — is the same either way.
            let exposed = source.energy.max(0.0) >= exposure;
            if exposed {
                self.exposed += 1;
            }

            match drift {
                Some(at) => {
                    self.drift += at;
                    self.drifted += 1;
                    self.worst_drift = self.worst_drift.max(at);
                    let past = self.bounds.drift > 0.0 && at > self.bounds.drift;
                    if exposed {
                        self.worst_exposed_drift = self.worst_exposed_drift.max(at);
                        if self.bounds.drift > 0.0 && at > self.bounds.drift / 2.0 {
                            self.over_half_drift += 1;
                        }
                    }
                    if past && exposed {
                        self.over_drift += 1;
                        note(
                            &mut self.passages,
                            Bound::Drift,
                            Some(index),
                            self.reported_blocks,
                            at,
                        );
                        if self.run[index] == 0 {
                            self.run_from[index] = self.reported_blocks;
                        }
                        self.run[index] += 1;
                        if self.run[index] > self.worst_run {
                            self.worst_run = self.run[index];
                            self.worst_run_at = Some(RunAt {
                                source: index,
                                first: self.run_from[index],
                                last: self.reported_blocks,
                            });
                        }
                    } else if !past {
                        // Back in place ends a run, heard or masked: where the
                        // carriers put a source is geometry, whatever its level.
                        self.run[index] = 0;
                    }
                    self.stranded_run[index] = 0;
                    let went = hz_cluster::overlay::resultant(&self.carriers, row)
                        .unwrap_or_else(|| hz_cluster::direction(source.position));
                    self.resting[index] = Some(went);
                    self.resultants.push(went);
                }
                // Audible, and carried by nothing at all: every element silenced
                // by the gain it states, and no bed to fall back to either.
                // Counted rather than guessed at.
                None => {
                    // A source that went nowhere was still *audible*, so it counts
                    // towards the blocks the shares are over. Without this the
                    // denominator was the blocks that were placed, and a run
                    // stranded throughout divided by one.
                    self.stranded += 1;
                    self.drifted += 1;
                    if exposed {
                        // A drift run ends where a stranded one begins. A masked
                        // block with nowhere to go does neither: it has not shown
                        // the source back in place, so the run it is in holds.
                        self.run[index] = 0;
                        self.over_stranded += 1;
                        note(
                            &mut self.passages,
                            Bound::Stranded,
                            Some(index),
                            self.reported_blocks,
                            0.0,
                        );
                        if self.stranded_run[index] == 0 {
                            self.stranded_from[index] = self.reported_blocks;
                        }
                        self.stranded_run[index] += 1;
                        if self.stranded_run[index] > self.worst_stranded_run {
                            self.worst_stranded_run = self.stranded_run[index];
                            self.worst_stranded_run_at = Some(RunAt {
                                source: index,
                                first: self.stranded_from[index],
                                last: self.reported_blocks,
                            });
                        }
                    }
                    let held = self
                        .resting
                        .get(index)
                        .copied()
                        .flatten()
                        .unwrap_or_else(|| hz_cluster::direction(source.position));
                    self.resultants.push(held);
                }
            }
            if exposed && self.bounds.spread > 0.0 && spread.strongest < self.bounds.spread {
                self.over_spread += 1;
                note(
                    &mut self.passages,
                    Bound::Spread,
                    Some(index),
                    self.reported_blocks,
                    spread.strongest,
                );
            }
        }

        // What the sources cost and what level they come out at, on every
        // presentation the stream is played through — the elements as the master
        // placed them, the sources' own weights, and `hz_cluster::metric`'s own
        // measures over the two. The elements are not in this: they are not
        // folded, so they cost nothing by construction.
        self.judged.positions.clear();
        self.judged
            .positions
            .extend(self.carriers.iter().map(|carrier| carrier.position));
        // Only the sources that were actually panned. One that took a spare
        // element of its own is not folded at all — it *is* an element, carried
        // whole and rendered from its own place — so judging its unused pan lets
        // a source that costs nothing by construction push the guards around.
        self.panned.clear();
        let mut judged = 0usize;
        for index in 0..self.sources {
            if self.slotted[index] {
                continue;
            }
            // Filled in place: the rows are the same shape block after block once
            // the carrier count settles, so this allocates on the first block and
            // never again.
            if self.judged.weights.len() <= judged {
                self.judged.weights.push(Vec::new());
            }
            let row = &mut self.judged.weights[judged];
            row.clear();
            row.extend(
                self.carriers
                    .iter()
                    .map(|carrier| self.weights[index][carrier.element]),
            );
            self.panned.push(self.fitting[index]);
            judged += 1;
        }
        self.judged.weights.truncate(judged);
        if !self.carriers.is_empty()
            && !self.panned.is_empty()
            && let Ok(report) = if self.passages.is_some() {
                hz_cluster::metric::error_of_each(
                    &self.panned,
                    &self.judged,
                    renderers,
                    floor,
                    &mut self.fared,
                )
            } else {
                hz_cluster::metric::error_with(&self.panned, &self.judged, renderers, floor)
            }
        {
            cost = Some((report.mean, report.worst));
            if report.worst > self.worst_cost {
                self.worst_cost = report.worst;
                // Which presentation it was worst on, and what the source asked
                // for there. A cost is a *relative* error — how far the carriers
                // land from the source, over what the source itself radiates on
                // that layout — so a refusal that does not name the layout leaves
                // a caller unable to tell a real geometric miss from a small
                // denominator. Kept only for the worst block, which is the one
                // the refusal quotes.
                self.worst_cost_where.clear();
                for layer in &report.layouts {
                    if !self.worst_cost_where.is_empty() {
                        self.worst_cost_where.push_str(", ");
                    }
                    // The cost *and* its denominator. A relative error cannot be
                    // read without the vector it is relative to: a presentation
                    // the source barely reaches has a small own norm, and a small
                    // absolute error over it is a large relative one. Printing
                    // both is what lets a caller tell that case from a real miss
                    // without taking anybody's word for it.
                    self.worst_cost_where.push_str(&format!(
                        "{} {:.2} of {:.2}",
                        layer.name, layer.worst, layer.own
                    ));
                }
            }
            if self.bounds.cost > 0.0 && report.worst > self.bounds.cost {
                // Once a block, however many sources are past it: the share
                // is of the blocks. Whose they are is the passages' to say.
                self.over_cost += 1;
                // The metric counts the panned sources alone: back to each
                // source's own index, past the ones that took an element.
                let panned = (0..self.sources).filter(|index| !self.slotted[*index]);
                for (source, fared) in panned.zip(&self.fared) {
                    if let Some(cost) = fared.filter(|cost| *cost > self.bounds.cost) {
                        note(
                            &mut self.passages,
                            Bound::Cost,
                            Some(source),
                            self.reported_blocks,
                            cost,
                        );
                    }
                }
            }
            // The level on the *worst* presentation and not the mean of them: a
            // voice that survives 7.1.4 and vanishes in stereo has vanished.
            let strayed = report
                .layouts
                .iter()
                .map(|layer| {
                    if layer.energy > 1e-6 {
                        (20.0 * layer.energy.log10()).abs()
                    } else {
                        0.0
                    }
                })
                .fold(0.0f64, f64::max);
            self.worst_level = self.worst_level.max(strayed);
            if self.bounds.level > 0.0 && strayed > self.bounds.level {
                self.over_level += 1;
                note(
                    &mut self.passages,
                    Bound::Level,
                    None,
                    self.reported_blocks,
                    strayed,
                );
            }
        }
        // Where the carriers put the sources, block after block. The sources are
        // static, so anything this calls movement is movement nobody asked for.
        self.motion.record(&self.resultants, &self.energies);
        if self.energies.iter().any(|energy| *energy > 0.0) {
            self.voiced += 1;
        }

        // Which elements are mixed and which are copied. An element is mixed if a
        // source reaches it now *or* reached it last block, because the weights
        // ramp across the boundary and a ramp from something to nothing is still
        // something for most of the block.
        self.copy_from.clear();
        self.copy_from.resize(elements, None);
        self.touched.clear();
        self.touched.resize(elements, false);
        for (index, row) in self.weights.iter().enumerate() {
            if self.slotted[index] {
                continue;
            }
            // A source that nobody could hear in this block or the last reaches
            // nothing, whatever its weights say: it contributed `w · 0` to both,
            // so the elements it names are the master's own samples and are
            // copied. One block of memory because the weights ramp across a
            // boundary — the block after a source falls silent still carries the
            // tail of the block before it.
            if !self.audible[index] && !self.was_audible[index] {
                continue;
            }
            let was = self.previous.get(index);
            for element in 0..elements {
                if row[element] != 0.0 || was.is_some_and(|was| was[element] != 0.0) {
                    self.touched[element] = true;
                }
            }
        }
        for element in 0..self.elements {
            if !self.touched[element]
                && let Some(channel) = self.channels[element]
            {
                self.copy_from[element] = Some(channel);
            }
        }
        // A source that took a spare slot is an element of its own carrying
        // nothing else, so it is copied too, and its metadata is its own.
        for slot in 0..self.slots.len() {
            let element = self.elements + slot;
            if let Some(channel) = self.channels[element] {
                self.copy_from[element] = Some(channel);
            }
        }

        // The mix matrix over every object: an element carries itself at unity
        // when it is mixed at all, and a source is spread over the carriers,
        // divided by each one's stated gain so the sum renders where it asked to.
        self.mix.clear();
        self.mix.resize_with(objects, Vec::new);
        for row in self.mix.iter_mut() {
            row.clear();
            row.resize(elements, 0.0);
        }
        for (object, gain) in gains.iter_mut().enumerate().take(carried) {
            let element = object + first;
            if self.copy_from[element].is_none() {
                self.mix[object][element] = 1.0;
            }
            // An element's own audio goes through as it is: the level a decoder
            // applies is the writer's to state — in a TrueHD stream's metadata,
            // in an IAMF object's samples — so applying it here as well would
            // apply it twice.
            *gain = 1.0;
        }
        for index in 0..sources {
            if self.slotted[index] {
                continue;
            }
            for element in 0..elements {
                let weight = self.weights[index][element];
                let stated = self.by_element[element];
                if weight != 0.0 && stated > 0.0 {
                    self.mix[carried + index][element] = weight / stated;
                }
            }
        }

        // What the weights ramp from: the previous block's matrix, or this one's
        // where there is nothing to ramp from.
        if from.len() != objects || from.first().is_none_or(|row| row.len() != elements) {
            from.clear();
            from.extend(self.mix.iter().cloned());
        }
        // **An element's own signal is never ramped.** Only a source's weight is.
        //
        // A copied element has no row in the matrix at all — that is what makes it
        // free — so the block after a source first reaches it, the previous
        // matrix has a nought on its diagonal and this one has a one. Left alone,
        // `hz_cluster::mix::mix` reads that as a weight to interpolate and fades
        // the element's *own* audio up from silence across the block: 27 ms of
        // the programme nobody touched, arriving at 0.13, 0.38, 0.62 and 0.88 of
        // itself over the four quarters of the block, with a step at each end.
        // Every change of carrier set does it — a held set flipping, a fallback
        // taken, a moving carrier arriving, an element unmuting — so on a dub it
        // is a hole and a click in the M&E at every phrase.
        //
        // The diagonal is therefore forced to what this block asks for before the
        // ramp is applied. A source's weights still ramp, which is what the
        // crossfade is for; the audio that was already there does not.
        for (object, (asked, ramped)) in self
            .mix
            .iter()
            .zip(from.iter_mut())
            .enumerate()
            .take(carried)
        {
            let carries_itself = asked[object + first];
            if carries_itself != 0.0 {
                ramped[object + first] = carries_itself;
            }
        }
        hz_cluster::mix::mix(signals, gains, from, &self.mix, frames, mixed);
        let mut limited = false;
        if let Some(limiter) = limiter {
            // Only the elements this block actually mixed. The rest are copied
            // straight out of the master and never reach `mixed` at all, so their
            // rows are noughts the limiter would otherwise scan twice a block.
            self.live.clear();
            self.live.extend(self.copy_from.iter().map(Option::is_none));
            limited = limiter.apply_to(mixed, ceiling, &self.live);
        }

        if self.copy_from.iter().all(Option::is_some) {
            self.whole += 1;
        }
        self.copied += self.copy_from.iter().filter(|from| from.is_some()).count() as u64;
        self.remixed += self.copy_from.iter().filter(|from| from.is_none()).count() as u64;

        // What this block did, for a checker that has to reproduce it. Written
        // before the buffers are swapped, while `self.mix` still holds the
        // weights this block ended at.
        if self.report.is_some() {
            self.write_report(gains, from, carried, frames, elements, limited)?;
        }
        self.reported_blocks += 1;
        self.reported_at += frames as u64;

        std::mem::swap(from, &mut self.mix);
        std::mem::swap(&mut self.previous, &mut self.weights);

        self.kept = kept;
        self.voices = voices;
        Ok(Spent { cost })
    }

    /// One block of the account described at [`Overlaid::report`].
    ///
    /// A line-based format on purpose: it is read by one tool, it has to survive
    /// being looked at by eye when that tool and this disagree, and a structured
    /// one would put a parser between the encoder's answer and the question being
    /// asked of it.
    ///
    /// ```text
    /// element <index> <source channel>    once, before any block: which master
    ///                                     channel the element's own audio is —
    ///                                     a copy names it too, but an element
    ///                                     mixed on every block is never copied
    /// block <index> <first sample> <frames> <limited>
    /// copy <element> <source channel>     an element taken from the master whole
    /// mix <element>                       an element the block summed
    /// w <source> <element> <from> <to>    a weight, already divided by the
    ///                                     element's stated gain, ramped across
    ///                                     the block from `from` to `to`
    /// g <source> <gain>                   the source's own gain, applied before
    ///                                     the weight, as `hz_cluster::mix` does
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn write_report(
        &mut self,
        gains: &[f64],
        from: &[Vec<f64>],
        carried: usize,
        frames: usize,
        elements: usize,
        limited: bool,
    ) -> std::io::Result<()> {
        use std::io::Write as _;
        let block = self.reported_blocks;
        let at = self.reported_at;
        // Split the borrow: the writer is one field and everything it reads is
        // another, which is what lets this take `&mut Overlaid` and still read.
        let Overlaid {
            report,
            copy_from,
            mix,
            sources,
            slotted,
            channels,
            ..
        } = self;
        let Some(out) = report.as_mut() else {
            return Ok(());
        };
        if block == 0 {
            for (element, channel) in channels.iter().enumerate().take(elements) {
                if let Some(channel) = channel {
                    writeln!(out, "element {element} {channel}")?;
                }
            }
        }
        writeln!(out, "block {block} {at} {frames} {}", u8::from(limited))?;
        for (element, from) in copy_from.iter().enumerate().take(elements) {
            match from {
                Some(channel) => writeln!(out, "copy {element} {channel}")?,
                None => writeln!(out, "mix {element}")?,
            }
        }
        for (index, slotted) in slotted.iter().enumerate().take(*sources) {
            if *slotted {
                continue;
            }
            let row = carried + index;
            writeln!(out, "g {index} {:.17e}", gains[row])?;
            for (element, &to) in mix[row].iter().enumerate().take(elements) {
                let was = from
                    .get(row)
                    .and_then(|row| row.get(element))
                    .copied()
                    .unwrap_or(to);
                if to != 0.0 || was != 0.0 {
                    writeln!(out, "w {index} {element} {was:.17e} {to:.17e}")?;
                }
            }
        }
        Ok(())
    }
}

/// Where a run of blocks was: the source it was, by its index among the
/// sources, and its first block and its last, counted from the programme's
/// first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunAt {
    pub source: usize,
    pub first: u64,
    pub last: u64,
}

impl RunAt {
    /// `source 7 of 7`: counted from one, among the last `sources` objects of
    /// the master, which is what the sources are.
    pub fn who(&self, sources: usize) -> String {
        format!("source {} of {sources}", self.source + 1)
    }

    /// `from 1:02:03.4 to 1:02:05.8`, in the programme's own time, for a run
    /// `blocks` long; and how much of the stretch it was masked in, when a
    /// masked block inside it made the stretch longer than the run.
    pub fn when(&self, blocks: u64, seconds_a_block: f64) -> String {
        let end = self.last + 1;
        let masked = end.saturating_sub(self.first).saturating_sub(blocks);
        let mut said = format!(
            "from {} to {}",
            clock(self.first as f64 * seconds_a_block),
            clock(end as f64 * seconds_a_block)
        );
        if masked > 0 {
            said.push_str(&format!(
                ", not counting the {:.1} s it was masked in",
                masked as f64 * seconds_a_block
            ));
        }
        said
    }
}

/// `seconds` as `h:mm:ss.t`, the way a player shows where it is.
fn clock(seconds: f64) -> String {
    let tenths = (seconds.max(0.0) * 10.0).round() as u64;
    format!(
        "{}:{:02}:{:02}.{}",
        tenths / 36_000,
        tenths / 600 % 60,
        tenths / 10 % 60,
        tenths % 10
    )
}

/// A bound that is judged block by block, and so can say where it was
/// exceeded. [`Bounds::wobble`] is not one: it is judged on windows of
/// movement, over the programme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// [`Bounds::drift`], in degrees.
    Drift,
    /// A source with no element to carry it, which no flag declines and
    /// which has no measure: it is so or it is not.
    Stranded,
    /// [`Bounds::spread`], the fraction the strongest element held.
    Spread,
    /// [`Bounds::level`], in decibels.
    Level,
    /// [`Bounds::cost`], as a fraction of the source's own gains.
    Cost,
}

impl Bound {
    /// Its name in the list of passages, which is its flag's.
    pub fn name(self) -> &'static str {
        match self {
            Self::Drift => "drift",
            Self::Stranded => "stranded",
            Self::Spread => "spread",
            Self::Level => "level",
            Self::Cost => "cost",
        }
    }

    /// What it is set to in `bounds`.
    fn limit(self, bounds: &Bounds) -> f64 {
        match self {
            Self::Drift => bounds.drift,
            Self::Stranded => 0.0,
            Self::Spread => bounds.spread,
            Self::Level => bounds.level,
            Self::Cost => bounds.cost,
        }
    }

    /// Whether `value` is further past the bound than `than`: under it for
    /// the spread, which is a least, and over it for the others.
    fn worse(self, value: f64, than: f64) -> bool {
        match self {
            Self::Spread => value < than,
            _ => value > than,
        }
    }
}

/// A stretch of the programme in which one source was past one bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Passage {
    pub bound: Bound,
    /// Whose it is, by its index among the sources; `None` for the level,
    /// which is measured on all of them at once.
    pub source: Option<usize>,
    /// Its first block and its last, counted from the programme's first.
    pub first: u64,
    pub last: u64,
    /// How many of its blocks were past the bound: fewer than it spans when
    /// two stretches a pause apart were joined.
    pub blocks: u64,
    /// The furthest past the bound it went, and the block it did in.
    pub worst: f64,
    pub worst_at: u64,
}

/// How long a source has to be back inside a bound, or silent, for what
/// follows to be another passage, in seconds.
///
/// This decides how the list reads and nothing else: the guards count blocks
/// and runs of their own. A second is a breath between two phrases, and a
/// listener sent to one hears the other.
pub const PASSAGE_GAP: f64 = 1.0;

/// Every passage past a bound, in the order they began.
#[derive(Debug, Clone, Default)]
pub struct Passages {
    list: Vec<Passage>,
    /// The latest passage of each bound and source, by its index in `list`.
    latest: Vec<usize>,
    seconds_a_block: f64,
}

impl Passages {
    pub fn new(seconds_a_block: f64) -> Self {
        Self {
            seconds_a_block,
            ..Self::default()
        }
    }

    pub fn list(&self) -> &[Passage] {
        &self.list
    }

    /// Whether `block` goes on with a passage whose last was `last`: less
    /// than [`PASSAGE_GAP`] between the end of the one and the start of the
    /// other. A gap of exactly that is not less, whatever the block's length
    /// lost to rounding.
    fn joins(&self, last: u64, block: u64) -> bool {
        let between = block.saturating_sub(last + 1);
        between as f64 * self.seconds_a_block < PASSAGE_GAP - 1e-9
    }

    /// `source` was past `bound` in `block`, by `value`. Blocks come in
    /// order.
    fn note(&mut self, bound: Bound, source: Option<usize>, block: u64, value: f64) {
        let latest = self.latest.iter().position(|at| {
            let passage = &self.list[*at];
            passage.bound == bound && passage.source == source
        });
        if let Some(at) = latest.map(|latest| self.latest[latest]) {
            let joins = self.joins(self.list[at].last, block);
            let passage = &mut self.list[at];
            if joins {
                passage.last = block;
                passage.blocks += 1;
                if bound.worse(value, passage.worst) {
                    passage.worst = value;
                    passage.worst_at = block;
                }
                return;
            }
        }
        let next = self.list.len();
        match latest {
            Some(latest) => self.latest[latest] = next,
            None => self.latest.push(next),
        }
        self.list.push(Passage {
            bound,
            source,
            first: block,
            last: block,
            blocks: 1,
            worst: value,
            worst_at: block,
        });
    }
}

/// Note a block in the passages, if they are asked for ([`Passages::note`]).
fn note(
    passages: &mut Option<Passages>,
    bound: Bound,
    source: Option<usize>,
    block: u64,
    value: f64,
) {
    if let Some(passages) = passages {
        passages.note(bound, source, block, value);
    }
}

/// Write every passage past a bound to `path`, a line each, in the order they
/// began — `--overlay-passages`.
///
/// A share says how much of a programme is past a bound and a refusal names
/// one stretch; a caller that keeps the stream, or wants to listen to what is
/// wrong with it, needs all of them. Tab-separated, after a line naming the
/// columns:
///
/// ```text
/// bound  source  from  to  past  worst  at  limit
/// ```
///
/// `bound` is [`Bound::name`]; `source` counts from one, among the sources,
/// and is `-` where the bound is not one source's; `from`, `to` and `at`,
/// where it was worst, are seconds of the programme; `past` is how many
/// seconds of the stretch were past the bound; `worst` and `limit` are in the
/// bound's own unit. The times are to the microsecond, which tells any two
/// samples apart, and the other two in full: read back, `worst` is past
/// `limit` as it was here.
///
/// `duration` is how many seconds were encoded: the programme may end part way
/// through its last block, and a passage that reaches it ends there too.
pub fn write_passages(
    overlaid: &Overlaid,
    seconds_a_block: f64,
    duration: f64,
    path: &Path,
) -> Result<()> {
    let mut text = String::from("bound\tsource\tfrom\tto\tpast\tworst\tat\tlimit\n");
    for passage in overlaid.passages.iter().flat_map(Passages::list) {
        let source = passage
            .source
            .map_or_else(|| "-".to_string(), |index| (index + 1).to_string());
        let seconds = |block: u64| block as f64 * seconds_a_block;
        let to = seconds(passage.last + 1);
        let unencoded = (to - duration).max(0.0);
        text.push_str(&format!(
            "{}\t{source}\t{:.6}\t{:.6}\t{:.6}\t{}\t{:.6}\t{}\n",
            passage.bound.name(),
            seconds(passage.first),
            to - unencoded,
            seconds(passage.blocks) - unencoded,
            passage.worst,
            seconds(passage.worst_at),
            passage.bound.limit(&overlaid.bounds),
        ));
    }
    std::fs::write(path, text).map_err(|e| Error::io(path, e))
}

/// One thing the guards found, and how seriously.
pub struct Remark {
    pub refused: bool,
    pub said: String,
}

/// What the guards say about the stream that was just written.
///
/// Every share of drift, spread and stranding is over the blocks a source was
/// **judged** in: audible, and not masked by the block's loudest object (see
/// [`Bounds::masking`]). The sources that took a spare element of their own
/// are not judged at all: they are exactly where they asked to be, by
/// construction.
///
/// The stream is **left on disk** when this refuses. A refusal is a statement
/// about what is in the file, and the fastest way to check a bound nobody has
/// listened to yet is to listen to what it stopped.
pub fn remarks(overlaid: &Overlaid, totals: &Totals, seconds_a_block: f64) -> Vec<Remark> {
    let mut out = Vec::new();
    let bounds = overlaid.bounds;
    let voiced = overlaid.voiced.max(1) as f64;
    let judged = overlaid.exposed.max(1) as f64;
    let mut say = |refused: bool, said: String| out.push(Remark { refused, said });

    if bounds.drift > 0.0 && overlaid.exposed > 0 {
        let share = overlaid.over_drift as f64 / judged;
        let run = overlaid.worst_run as f64 * seconds_a_block;
        if share > OVERLAY_SHARE {
            say(
                true,
                format!(
                    "{:.1} % of the blocks a source was judged in put it more than {:.0}° from \
                     where it asked to be, which is past the {:.0} % this refuses at",
                    100.0 * share,
                    bounds.drift,
                    100.0 * OVERLAY_SHARE
                ),
            );
        } else if run > OVERLAY_RUN {
            // Which source and when: the stream is left so that it can be
            // heard, and a feature is too long to find two seconds in.
            let (who, when) = match overlaid.worst_run_at {
                Some(at) => (
                    at.who(overlaid.sources),
                    format!(", {}", at.when(overlaid.worst_run, seconds_a_block)),
                ),
                None => ("a source".to_string(), String::new()),
            };
            say(
                true,
                format!(
                    "{who} stayed more than {:.0}° from where it asked to be for {run:.1} s \
                     without a break{when}, which is past the {OVERLAY_RUN:.0} s this refuses at \
                     — a share says how much of a programme is wrong and not whether it is wrong \
                     all at once",
                    bounds.drift
                ),
            );
        } else if overlaid.worst_exposed_drift > bounds.drift / 2.0 {
            say(
                false,
                format!(
                    "a source reached {:.1}° from where it asked to be, past the {:.0}° a rear \
                     blur stops forgiving; {:.1} % of the judged blocks are over that",
                    overlaid.worst_exposed_drift,
                    bounds.drift / 2.0,
                    // The share over the *half* bound, which is what this
                    // sentence is about. Printing the share over the refusal
                    // bound here said "0.0 % over 15°" on a run whose mean
                    // drift was 15.4°, which is a number that contradicts the
                    // sentence around it.
                    100.0 * overlaid.over_half_drift as f64 / judged
                ),
            );
        }
    }

    if bounds.spread > 0.0 && overlaid.exposed > 0 {
        let share = overlaid.over_spread as f64 / judged;
        if share > OVERLAY_SHARE {
            say(
                true,
                format!(
                    "{:.1} % of the blocks a source was judged in left no element holding {:.2} \
                     of it, so it is rendered from everywhere the fit reached rather than from \
                     somewhere",
                    100.0 * share,
                    bounds.spread
                ),
            );
        } else if share > 0.0 {
            say(
                false,
                format!(
                    "{:.1} % of the judged blocks spread a source with no element holding {:.2} \
                     of it",
                    100.0 * share,
                    bounds.spread
                ),
            );
        }
    }

    if bounds.wobble > 0.0 && overlaid.motion.windows() > 0 {
        let wobbling = 100.0 * overlaid.motion.wobbling();
        if wobbling > bounds.wobble {
            say(
                true,
                format!(
                    "{wobbling:.2} % of the windows a source was heard in carry movement nobody \
                     asked for — a carrier moved under a source that did not — which is past the \
                     {:.0} % this refuses at; {:.2}°/s of it",
                    bounds.wobble,
                    overlaid.motion.invented()
                ),
            );
        } else if wobbling > bounds.wobble / 5.0 {
            say(
                false,
                format!(
                    "{wobbling:.2} % of the windows a source was heard in carry movement nobody \
                     asked for, {:.2}°/s of it — see hz_cluster::motion",
                    overlaid.motion.invented()
                ),
            );
        }
    }

    if overlaid.stranded > 0 {
        // On the same share and the same run as drift. A source-block with
        // nowhere to go is a hole in the dub, but one of them is 27 ms and a
        // programme is not unshippable for it; what makes it unshippable is
        // that it keeps happening, or that it happens for a whole phrase.
        let share = overlaid.over_stranded as f64 / judged;
        let run = overlaid.worst_stranded_run as f64 * seconds_a_block;
        let at = overlaid
            .worst_stranded_run_at
            .map(|at| {
                format!(
                    ", {} {}",
                    at.who(overlaid.sources),
                    at.when(overlaid.worst_stranded_run, seconds_a_block)
                )
            })
            .unwrap_or_default();
        // Counted as the drift is: a masked block with nowhere to go is a
        // voice nobody could have placed missing from where nobody could
        // have placed it.
        let masked = overlaid.stranded - overlaid.over_stranded;
        let said = format!(
            "{} source-blocks ({:.1} %) were judged with no element to carry them at all — \
             every candidate muted, and no bed to fall back to — the longest stretch \
             {run:.1} s{at}{}",
            overlaid.over_stranded,
            100.0 * share,
            if masked > 0 {
                format!("; {masked} more were masked, and not judged")
            } else {
                String::new()
            }
        );
        say(share > OVERLAY_SHARE || run > OVERLAY_RUN, said);
    }

    if bounds.level > 0.0 && overlaid.voiced > 0 {
        let share = overlaid.over_level as f64 / voiced;
        if share > OVERLAY_SHARE {
            say(
                true,
                format!(
                    "{:.1} % of the voiced blocks render a source more than {:.1} dB from the \
                     level it asked for on some presentation, {:.2} dB at its worst — a voice \
                     that survives the wide layout and vanishes in the downmix",
                    100.0 * share,
                    bounds.level,
                    overlaid.worst_level
                ),
            );
        } else if overlaid.worst_level > bounds.level / 2.0 {
            say(
                false,
                format!(
                    "a source's rendered level strayed {:.2} dB on some presentation",
                    overlaid.worst_level
                ),
            );
        }
    }

    if bounds.cost > 0.0 && overlaid.voiced > 0 {
        let share = overlaid.over_cost as f64 / voiced;
        if share > OVERLAY_SHARE {
            say(
                true,
                format!(
                    "{:.1} % of the voiced blocks cost the worst source more than {:.2} of its \
                     own gain vector, {:.3} at its worst ({}). A source at a speaker's place \
                     costs nothing; this much means the elements the master brought cannot \
                     reach where the source asked to be",
                    100.0 * share,
                    bounds.cost,
                    overlaid.worst_cost,
                    overlaid.worst_cost_where
                ),
            );
        } else if totals.blocks > 0 && totals.mean / totals.blocks as f64 > 0.05 {
            say(
                false,
                format!(
                    "the sources cost {:.4} of their own gains on average",
                    totals.mean / totals.blocks as f64
                ),
            );
        }
    }

    if totals.clipped > 0 {
        say(
            true,
            format!(
                "{} samples went outside the codec's domain and were clamped; an overlay that \
                 clips is one whose elements had no headroom left for what was added to them",
                totals.clipped
            ),
        );
    } else if let Some(limiter) = totals.limiter
        && limiter.limited > 0
    {
        say(
            false,
            format!(
                "{} blocks where the limiter brought every element down, the mix peaking at \
                 {:.2} of full scale before it",
                limiter.limited, limiter.peak
            ),
        );
    }
    out
}

/// What an overlay did, in the encoder's own summary.
///
/// The two numbers that matter are how much of the programme came through
/// untouched and how far the sources ended up from where they asked to be.
/// Everything else an overlay could report is the clustering's and is not
/// stated here, because an overlay does not do it.
pub fn summary(overlaid: &Overlaid, blocks: u64, beds_reach: Option<f64>) {
    let element_blocks = overlaid.copied + overlaid.remixed;
    println!(
        "  overlay      {} elements kept, {} sources panned onto them{}",
        overlaid.elements,
        overlaid.sources - overlaid.slots.len(),
        if overlaid.slots.is_empty() {
            String::new()
        } else {
            format!(
                ", {} taking a spare element of its own",
                overlaid.slots.len()
            )
        }
    );
    if element_blocks > 0 {
        println!(
            "  untouched    {:.1} % of the element-blocks copied through, neither mixed nor \
             rounded ({} of {}); {:.1} % of the programme's blocks touched nothing at all",
            100.0 * overlaid.copied as f64 / element_blocks as f64,
            overlaid.copied,
            element_blocks,
            // The share of *time*, beside the share of element-blocks. They
            // answer different questions: how much of the scene came through
            // untouched, and how much of the running time nothing was mixed
            // in at all — which on a dub is the silence between the phrases,
            // and is what the fast path is worth.
            100.0 * overlaid.whole as f64 / blocks.max(1) as f64
        );
    }
    if overlaid.drifted > 0 {
        println!(
            "  drift        {:.2}° mean between where a source asked to be and where its \
             carriers put it, {:.2}° at its worst, over {:.2} audible sources a block",
            overlaid.drift / overlaid.drifted as f64,
            overlaid.worst_drift,
            overlaid.drifted as f64 / blocks.max(1) as f64,
        );
    }
    let beds = overlaid.beds.iter().filter(|bed| **bed).count();
    println!(
        "  beds         {} of {} elements are bed channels, {}",
        beds,
        overlaid.elements,
        match (beds, overlaid.declared_beds) {
            (0, _) => "so nothing prefers one and the fallback has nowhere to go".to_string(),
            (found, 0) => format!(
                "all {found} of them worked out from the master — static, and exactly at a \
                 speaker's place on the wire's own grid — since it declares none"
            ),
            (found, declared) if found == declared => format!("all {found} declared by the master"),
            (found, declared) => format!(
                "{declared} declared by the master and {} worked out from being static at a \
                 speaker's place",
                found - declared
            ),
        }
    );
    println!(
        "  carried by   {}",
        match beds_reach {
            Some(reach) => format!(
                "the beds wherever a bed-only fit lands within {reach:.2} of what the source \
                 radiates, and the moving elements only where it does not"
            ),
            None => "whatever fits best, the moving elements included".to_string(),
        }
    );
    let masked = overlaid.drifted - overlaid.exposed;
    if masked > 0 {
        println!(
            "  masked       {:.1} % of the audible source-blocks were more than {:.0} dB under the \
             block's loudest object, too far under it for anyone to hear where they are, and \
             were not judged on drift, spread or stranding ({} of {})",
            100.0 * masked as f64 / overlaid.drifted as f64,
            overlaid.bounds.masking,
            masked,
            overlaid.drifted
        );
    }
    if overlaid.fell_back > 0 && overlaid.drifted > 0 {
        println!(
            "  fell back    {:.1} % of the audible source-blocks were put on the nearest bed \
             outright, the fit having placed them too far off or too widely ({} of {})",
            100.0 * overlaid.fell_back as f64 / overlaid.drifted as f64,
            overlaid.fell_back,
            overlaid.drifted
        );
    }
    if overlaid.motion.windows() > 0 {
        println!(
            "  unasked      {:.2} % of the windows a source was heard in carry movement nobody \
             asked for, {:.2}°/s of it — a carrier moved under a source that did not",
            100.0 * overlaid.motion.wobbling(),
            overlaid.motion.invented(),
        );
    }
    if overlaid.stranded > 0 {
        println!(
            "  stranded     {} source-blocks were audible with every element \
             silenced by their stated gain, and went nowhere",
            overlaid.stranded
        );
    }
}

/// What the guards make of a finished stream, said: the remarks as `note`
/// lines, and the refusals on standard error as `error: overlay: …` with an
/// error that says how many — the shape every other refusal here takes, and
/// the line a process host greps for.
///
/// The stream is left where it was written: a refusal is a statement about
/// what is in the file, and the fastest way to check a bound nobody has
/// listened to yet is to listen to what it stopped.
///
/// `listed` is how writing the list of passages went ([`write_passages`]). Its
/// failure is the encode's, and never instead of a refusal: a caller that
/// keeps a refused stream has to be told that it was one.
pub fn verdict(remarks: &[Remark], out: &Path, listed: Result<()>) -> Result<()> {
    for remark in remarks.iter().filter(|remark| !remark.refused) {
        println!("  note         {}", remark.said);
    }
    let refusals: Vec<&Remark> = remarks.iter().filter(|remark| remark.refused).collect();
    if refusals.is_empty() {
        return listed;
    }
    for refusal in &refusals {
        eprintln!("error: overlay: {}", refusal.said);
    }
    Err(Error::refused(
        out,
        format!(
            "the overlay is outside {} of its bounds; the stream was written and left \
             in place so that it can be heard, and every bound is a flag that turns it \
             off — see docs/encode.md{}",
            refusals.len(),
            match listed {
                Ok(()) => String::new(),
                Err(e) => format!(". Nor could the list of its passages be written: {e}"),
            }
        ),
    ))
}

/// Which of a master's elements are bed channels, whether or not the master
/// says so.
///
/// `elements` holds, per element, its keyframes and whether the master
/// declared it a bed channel, or `None` for an element with no position — the
/// low frequency channel. `grid` is the writer's own coding of a position:
/// two positions that code to the same value are the same position as far as
/// any decoder of that stream is concerned, so that is the resolution to ask
/// "exactly at a speaker's place" at, and it needs no tolerance invented here.
///
/// # Why this cannot be read off the declaration
///
/// **A dub's master declares no bed.** A programme decoded back out of a
/// delivery stream carries its 7.1 bed as ordinary objects that never move
/// from their speakers' places, and declares only the low frequency channel
/// as a bed; that is what a decoder can reconstruct, and it is what arrives
/// here. Read off the declaration, every bed-related mechanism of the overlay
/// was inert on the one input it exists for: the beds-first preference, the
/// fallback, a source with every carrier muted rescued to a bed.
///
/// # What counts as a bed
///
/// An element that **never moves** and sits **exactly at a speaker's place**,
/// both judged on the writer's grid. A static object somewhere that is *not*
/// a speaker's place is not a bed: it is an object that happens to be still,
/// and pinning a source to it would be choosing a place the mix never called a
/// speaker.
pub fn beds_among<Q: PartialEq>(
    elements: &[Option<(&[Keyframe], bool)>],
    grid: impl Fn([f64; 3]) -> Q,
) -> Vec<bool> {
    let places: Vec<Q> = hz_core::speakers::SPEAKERS
        .iter()
        .filter(|speaker| !speaker.is_lfe())
        .filter_map(|speaker| hz_render::fold::bed_position(speaker.master))
        .map(&grid)
        .collect();
    elements
        .iter()
        .map(|element| match element {
            Some((_, true)) => true,
            Some((keyframes, false)) => {
                let Some(first) = keyframes.first() else {
                    return false;
                };
                let at = grid(first.position);
                keyframes.iter().all(|frame| grid(frame.position) == at) && places.contains(&at)
            }
            None => false,
        })
        .collect()
}

/// Which sources take a spare element of their own, in the order those
/// elements are written: `origins` is where each source starts, `spare` how
/// many more elements the stream has room for than the master brings.
///
/// # Only when asked for
///
/// A spare element makes the stream wider than the master. By default a
/// re-voiced programme keeps the original's width — `allowed` is false, this
/// is empty however much room there was, and every source is panned onto the
/// elements the master brought. `--overlay-spare` is what lets the sources
/// take the room.
///
/// # Which sources get them
///
/// The ones nearest the front centre, which is where a dub's dialogue is and
/// so where an error is least forgiven. Stated as an angle rather than as a
/// channel name on purpose: the sources are objects at speaker places and
/// what makes one the centre is where it is, not what a master called it.
pub fn spare_slots(origins: &[Option<[f64; 3]>], spare: usize, allowed: bool) -> Vec<usize> {
    let sources = origins.len();
    if !allowed || spare == 0 || sources == 0 {
        return Vec::new();
    }
    let ahead = |index: usize| -> f64 {
        let Some(at) = origins[index] else {
            return f64::MIN;
        };
        let length = (at[0] * at[0] + at[1] * at[1] + at[2] * at[2]).sqrt();
        if length < 1e-12 { -1.0 } else { at[1] / length }
    };
    let mut order: Vec<usize> = (0..sources).collect();
    // Nearest the front first, and a stable tie broken by the master's own
    // order so that the same input always writes the same stream.
    order.sort_by(|a, b| {
        ahead(*b)
            .partial_cmp(&ahead(*a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });
    order.truncate(spare.min(sources));
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block is the TrueHD encode's thirty-two units of forty samples,
    /// on either family of rates.
    #[test]
    fn a_block_is_thirty_two_units_of_forty_samples() {
        assert_eq!(block_samples(48_000), 1280);
        assert_eq!(block_samples(96_000), 2560);
        assert_eq!(block_samples(44_100), 1280);
        assert_eq!(block_samples(88_200), 2560);
    }

    /// The margin is in decibels of power under the loudest object, and
    /// nought declines it.
    #[test]
    fn the_masking_margin_is_a_fraction_of_the_loudest_power() {
        let bounds = |masking| Bounds {
            masking,
            ..Bounds::default()
        };
        assert!((bounds(20.0).masked_under() - 0.01).abs() < 1e-12);
        assert!((bounds(10.0).masked_under() - 0.1).abs() < 1e-12);
        assert_eq!(bounds(0.0).masked_under(), 0.0);
        assert_eq!(Bounds::default().masking, OVERLAY_MASKING);
    }

    /// Stretches less than a second apart are one passage and further apart
    /// two, each source and each bound has its own, and a passage keeps the
    /// furthest it went: the most of a drift, the least of a spread.
    #[test]
    fn passages_are_joined_over_a_breath_and_keep_their_worst() {
        let mut passages = Passages::new(0.1);
        for (block, value) in [(10, 31.0), (11, 47.0), (15, 35.0), (25, 33.0)] {
            passages.note(Bound::Drift, Some(3), block, value);
        }
        passages.note(Bound::Spread, Some(3), 25, 0.4);
        passages.note(Bound::Spread, Some(3), 26, 0.3);
        passages.note(Bound::Drift, Some(1), 26, 60.0);
        passages.note(Bound::Drift, Some(3), 36, 32.0);
        let passage = |bound, source, first, last, blocks, worst, worst_at| Passage {
            bound,
            source: Some(source),
            first,
            last,
            blocks,
            worst,
            worst_at,
        };
        assert_eq!(
            passages.list(),
            [
                passage(Bound::Drift, 3, 10, 25, 4, 47.0, 11),
                passage(Bound::Spread, 3, 25, 26, 2, 0.3, 26),
                passage(Bound::Drift, 1, 26, 26, 1, 60.0, 26),
                passage(Bound::Drift, 3, 36, 36, 1, 32.0, 36),
            ]
        );
    }

    /// What is compared to a second is the time between the two stretches,
    /// whatever a block lasts: at 44.1 kHz thirty-four blocks are less and
    /// thirty-five more, and a second exactly is not less than one.
    #[test]
    fn a_second_apart_is_measured_between_the_stretches() {
        let passages = |seconds_a_block: f64, second: u64| {
            let mut passages = Passages::new(seconds_a_block);
            passages.note(Bound::Drift, Some(0), 0, 40.0);
            passages.note(Bound::Drift, Some(0), second, 40.0);
            passages.list().len()
        };
        let at_44_1 = block_samples(44_100) as f64 / 44_100.0;
        assert_eq!([35, 36].map(|second| passages(at_44_1, second)), [1, 2]);
        let at_48 = block_samples(48_000) as f64 / 48_000.0;
        assert_eq!([38, 39].map(|second| passages(at_48, second)), [1, 2]);
        for blocks in [10u64, 49, 50, 93, 100] {
            let block = 1.0 / blocks as f64;
            assert_eq!(passages(block, blocks), 1, "{blocks} blocks a second");
            assert_eq!(passages(block, blocks + 1), 2, "{blocks} blocks a second");
        }
    }

    /// A run is named the way a player shows where it is, so that the
    /// stretch a refusal names can be found in the stream it left.
    #[test]
    fn a_run_says_whose_and_when() {
        assert_eq!(clock(0.0), "0:00:00.0");
        assert_eq!(clock(59.96), "0:01:00.0");
        assert_eq!(clock(3_723.44), "1:02:03.4");

        // Ninety blocks of 1280 at 48 kHz, 2.4 s, the last of them block
        // 139 649: it began on block 139 560, at 3 721.6 s.
        let block = 1280.0 / 48_000.0;
        let at = RunAt {
            source: 6,
            first: 139_560,
            last: 139_649,
        };
        assert_eq!(at.who(7), "source 7 of 7");
        assert_eq!(at.when(90, block), "from 1:02:01.6 to 1:02:04.0");
        // Thirty of those blocks masked: the stretch is the same and the run
        // is 0.8 s shorter than it.
        assert_eq!(
            at.when(60, block),
            "from 1:02:01.6 to 1:02:04.0, not counting the 0.8 s it was masked in"
        );
    }
}
