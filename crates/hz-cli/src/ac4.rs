//! `harlettizer ac4`: a master's objects as an AC-4 stream, by A-JOC.
//!
//! Every element of the master, an object or a bed channel, is one signal of
//! the coded downmix and one object made of it at unity gain: nothing is
//! estimated, so an object comes out as it was coded. That takes a signal an
//! element, nine at most. The LFE goes beside them.
//!
//! A master with more elements has fewer signals than objects ([`parametric`]).
//! Its objects, fifteen at most, are folded into the signals, and
//! `hz_ac4::Parametric` fits the gains that rebuild them. Elements past the
//! objects there are, or are asked for, are folded into those by `hz-cluster`
//! first, a frame at a time. Where the rate asked for does not hold all there would
//! be, and nobody asked for a number, they are folded into nine.
//!
//! An object's gain is on its samples, where it can follow the master's to the
//! sample; its position is in the object metadata ([`updates`]), twice: for the
//! objects, and for a decoder that plays the downmix.

mod level;
mod output;
mod parametric;
mod updates;

use crate::lane::{LANE_DEPTH, Lane, Stage};
use crate::stop;
use hz_ac4::ajoc::MAX_DECORRELATORS;
use hz_ac4::encoder::{self, Encoder, MOST_RESERVE, Settings};
use hz_ac4::extension::Extension;
use hz_ac4::oamd::{MAX_UPDATES, Update};
use hz_ac4::presentation::{Dialnorm, Profile};
use hz_ac4::toc::Toc;
use hz_ac4::{
    FRAME_LENGTH, INPUT_LIMIT, MAX_DOWNMIX, MAX_OBJECTS, METADATA_LEAD, OUTPUT_DELAY, Parametric,
    Refused, SAMPLE_RATE, Shape, Signals,
};
use hz_cluster::MIN_ELEMENTS;
use hz_cluster::mix::Limiter;
use hz_cluster::scene::Source as Told;
use hz_core::{Error, Result};
use hz_io::adm::model::TypeDefinition;
use hz_io::container::SampleFormat;
use hz_programme::fold::{Folder, Member, Weights};
use hz_programme::mix::{Mixer, Mixing};
use hz_programme::path::Path as Trajectory;
use hz_programme::progress::Progress;
use hz_programme::source::{Source, gains_of, tracks};
use hz_programme::{Part, parts_of};
use hz_render::Keyframe;
use level::Measuring;
use output::{Container, MOST_WAITING, Output, Stated, Waiting};
use std::ops::Range;
use std::path::{Path, PathBuf};
use updates::{Blocks, Moves};

/// What `ac4` was asked to do.
pub struct Config {
    pub input: PathBuf,
    /// An `.mp4`, or an `.ac4` of sync frames.
    pub out: PathBuf,
    pub frames: Option<u64>,
    pub mono_prefix: Option<PathBuf>,
    /// kb/s; [`default_rate`] when not given.
    pub bit_rate: Option<u32>,
    /// The objects of the stream, at most: [`MAX_OBJECTS`] when not given, or
    /// [`MAX_DOWNMIX`] where the rate does not hold all there would be.
    pub objects: Option<usize>,
    /// The signals they are made from, at most: [`MAX_DOWNMIX`] when not given, or
    /// [`default_signals`] where the objects are more than that.
    pub signals: Option<usize>,
    /// What fills in the energy that objects lose where they are made from fewer
    /// signals, [`hz_ac4::ajoc::MAX_DECORRELATORS`] at most.
    pub decorrelators: usize,
    /// Hz from which on the signals are not coded as spectrum, 0 for nowhere;
    /// [`default_crossover`] when not given, or nowhere where the rate holds no
    /// crossover.
    pub crossover: Option<u32>,
    /// The dialogue level; measured when not given.
    pub dialnorm: Option<f64>,
    /// The curves for a decoder that controls the dynamic range, if any.
    pub profile: Option<Profile>,
    /// Threads to encode on; [`default_threads`] when not given.
    pub threads: Option<usize>,
    pub progress: bool,
}

const FRAME: usize = FRAME_LENGTH as usize;

/// Frames from one that decoding can start at to the next: about a second.
const INDEPENDENT_EVERY: u32 = 24;

/// What fills in where it is not asked: a second and a third decorrelator bring
/// energies little closer, for as much noise again. docs/ac4.md has the figures.
pub const DEFAULT_DECORRELATORS: usize = 1;

/// The signals that more objects than there can be signals are made from, at a rate
/// if one is asked for. More of them keep objects better apart, and have fewer bits
/// each.
fn default_signals(kilobits: Option<u32>) -> usize {
    match kilobits {
        Some(..640) => 7,
        _ => MAX_DOWNMIX,
    }
}

/// Kilobits a second for so many signals beside the LFE: 1536 for nine with it.
fn default_rate(signals: usize, lfe: bool) -> u32 {
    168 * signals as u32 + if lfe { 24 } else { 0 }
}

/// The crossover for signals at a rate, 0 for none, by the kilobits a second there
/// are for a signal, of which an LFE is a seventh as in [`default_rate`]: about
/// where the noise is least over what it hides in all, and the lower of two that
/// are within half a decibel. docs/ac4.md has the figures.
fn default_crossover(signals: usize, lfe: bool, kilobits: u32) -> u32 {
    let sevenths = 7 * signals as u64 + u64::from(lfe);
    match 7 * u64::from(kilobits) / sevenths {
        0..40 => 9_000,
        40..56 => 10_500,
        56..96 => 12_000,
        96..128 => 13_500,
        _ => 0,
    }
}

fn independent(frame: u64) -> bool {
    frame.is_multiple_of(u64::from(INDEPENDENT_EVERY))
}

/// The dialogue level that says what a fold may leave out as too quiet, unless one is
/// given: the lowest there is in other formats, at which the least is. What is
/// measured is said, and changes nothing of the sound.
const FLOOR_LEVEL: f64 = -31.0;

/// Past it a gain is a slip, and sums of what it makes are no numbers any more, whose
/// level would be that of silence.
const MOST_GAIN: f64 = 1e20;

/// How many frames are measured in the time that one is encoded, for the progress.
const MEASURED: u64 = 10;

/// The threads a frame is shared out among unless asked otherwise, at most: more
/// are at times a little faster and at times slower, and wait more than they work.
const USUAL_THREADS: usize = 4;

/// The most that can be asked for. Nothing in a frame is in more parts, and each
/// that waits costs those that work.
const MOST_THREADS: usize = 64;

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(USUAL_THREADS))
}

/// Encode. The stream is the same, to the byte, on any number of threads.
pub fn run(config: Config) -> Result<()> {
    // Nothing is to be cleared up of a FIFO or a device, and one can keep a write
    // waiting for good: whoever asks the process to stop then ends it there and then.
    if !std::fs::metadata(&config.out).is_ok_and(|there| !there.is_file()) {
        stop::watch();
    }
    let threads = config.threads.unwrap_or_else(default_threads);
    if !(1..=MOST_THREADS).contains(&threads) {
        return Err(Error::unsupported(
            &config.input,
            format!("{threads} threads to encode on: 1 to {MOST_THREADS}"),
        ));
    }
    if threads == 1 {
        return encode_on(config, false, MOST_WAITING);
    }
    // `hz-ac4` shares a frame out among the threads of the pool it is run in. One
    // that cannot be started, under a limit on tasks, is done without.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|n| format!("ac4-{n}"))
        // The stack the encode has on the main thread.
        .stack_size(8 << 20)
        .build();
    match pool {
        Ok(pool) => pool.install(|| encode_on(config, true, MOST_WAITING)),
        Err(error) => {
            if config.threads.is_some() {
                eprintln!("note: encoding on one thread, as no more can be started: {error}");
            }
            encode_on(config, true, MOST_WAITING)
        }
    }
}

/// Encode, reading the programme and folding it on a thread of its own when
/// `threads`, on the caller's otherwise. At most `waiting` bytes of frames wait for the
/// level: [`MOST_WAITING`], but in a test.
fn encode_on(config: Config, threads: bool, waiting: usize) -> Result<()> {
    let path = config.input.as_path();
    let out = config.out.as_path();
    let container = Container::of(out)?;
    let source = Source::open_with_feed_gains(path, config.mono_prefix.as_deref())?;
    hz_io::paths::refuse_inputs(source.files(), out)?;
    if source.pcm_format().sample_format == SampleFormat::Float {
        return Err(Error::unsupported(
            path,
            "floating-point audio; the master formats this reads are integer PCM",
        ));
    }
    // As the file says it: a master set may have one that is no whole number.
    let rate = source.pcm_format().sample_rate;
    if rate != f64::from(SAMPLE_RATE) {
        let why = format!("{rate} Hz; AC-4 is written at {SAMPLE_RATE}");
        return Err(Error::unsupported(path, why));
    }
    let total = config
        .frames
        .map_or(source.frames(), |limit| limit.min(source.frames()));
    if total == 0 {
        return Err(Error::unsupported(path, "no audio to encode"));
    }

    let mut lfe = None;
    let mut elements = Vec::new();
    for part in parts_of(path, &source)? {
        match part {
            Part::Lfe { channel } => lfe = Some(channel),
            element => elements.push(element),
        }
    }
    let count = elements.len();
    if count == 0 {
        return Err(Error::unsupported(
            path,
            "no object or bed channel in it, beside the LFE",
        ));
    }
    // A polar place so far out that it is none in the room, still.
    let finite = |k: &Keyframe| {
        let numbers = [k.spread, k.importance];
        k.gain.abs() <= MOST_GAIN && k.position.iter().chain(&numbers).all(|n| n.is_finite())
    };
    for part in &elements {
        let Part::Object { channel, keyframes } = part else {
            continue;
        };
        for keyframe in keyframes {
            let why = if !finite(keyframe) {
                "that is not a number, or has a gain past all sound"
            } else if !updates::in_time(keyframe) {
                "that ends later than a stream can say"
            } else {
                continue;
            };
            return Err(Error::malformed(
                path,
                format!(
                    "the object on channel {channel} has an event at sample {} {why}",
                    keyframe.sample_pos
                ),
            ));
        }
    }
    let feeds = feeds_of(path, &source)?;
    // What is left out of the stream is to part no elements of a fold, nor to
    // take an update.
    let mut losing = 0;
    for part in &mut elements {
        if let Part::Object { keyframes, .. } = part {
            let mut loses = false;
            for keyframe in keyframes {
                let carried = updates::carried(keyframe.mode);
                loses |= carried != keyframe.mode;
                keyframe.mode = carried;
            }
            losing += usize::from(loses);
        }
    }

    let Plan {
        objects,
        carried,
        kilobits,
        crossover,
        settings,
        mut encoder,
    } = Plan::new(&config, count, lfe.is_some())?;
    let parametric = carried < objects;
    let folded = count > objects;
    let weighing = (folded || parametric).then(|| Weighing::of(&elements, &source, total));
    let frames = (total + OUTPUT_DELAY as u64).div_ceil(FRAME as u64);
    // Before what takes time, as it can be refused.
    let mut output = Output::create(container, out, &encoder.toc(), total)?;

    let to_measure = match config.dialnorm {
        Some(_) => 0,
        None => total.div_ceil(FRAME as u64),
    };
    let mut progress = Progress::new(config.progress, to_measure + MEASURED * frames);
    let mut done = |frames| {
        if let Some(progress) = &mut progress {
            progress.at(frames);
        }
        go_on(out)
    };
    let master = Master::new(source, feeds, total);
    let mut stated = match config.dialnorm {
        Some(_) => Stated::As(settings.dialnorm, None),
        None => {
            let measure = level::Measure::new(&master, &elements, lfe)?;
            match threads {
                true => Stated::Later(Measuring::new(measure, out), Waiting::up_to(waiting)),
                false => Stated::measured(measure.run(&mut done)?, out)?,
            }
        }
    };
    let floor = config.dialnorm.unwrap_or(FLOOR_LEVEL);

    let shape = (objects, carried);
    let feed = Feed::new(
        elements,
        lfe.is_some(),
        shape,
        floor,
        weighing.as_ref(),
        path,
    )?;
    let programme = Programme {
        master,
        lfe,
        feed,
        frames: 0,
    };

    let mut lane = Lane::new(programme, "ac4-programme", threads);
    for _ in 0..(LANE_DEPTH as u64).min(frames) {
        lane.send(Block::default());
    }
    let mut peak = 0.0f32;
    let mut peak_of_objects = 0.0f32;
    let mut raw = Vec::new();
    let mut next = Some(lane.recv());
    for index in 0..frames {
        let block = next.take().expect("a block for each frame")?;
        // The one after it, which its frame leaves threads for. What is wrong with
        // that is said in its turn.
        next = (index + 1 < frames).then(|| lane.recv());
        for &sample in block.signals.iter().chain(&block.lfe).flatten() {
            peak = peak.max(sample.abs());
        }
        for &sample in block.objects.iter().flatten() {
            peak_of_objects = peak_of_objects.max(sample.abs());
        }
        let ahead = next.as_ref().and_then(|next| next.as_ref().ok());
        let written = encoder
            .frame(&block, ahead, &mut raw)
            .map_err(|refused| Error::refused(out, refused.0))?;
        if let Some(independent) = written {
            stated.frame(&mut raw, encoder.level_at(), independent, &mut output)?;
        }
        done(stated.measured_of(to_measure) + MEASURED * (index + 1))?;
        // Its buffers, for a frame more.
        if index + (LANE_DEPTH as u64) < frames {
            lane.send(block);
        }
    }
    if let Coder::Parametric(encoder) = &mut encoder {
        while let Some(independent) = encoder.flush(&mut raw) {
            stated.frame(&mut raw, encoder.level_at(), independent, &mut output)?;
        }
    }
    let (level, measured) = stated.finish(&mut output)?;
    // The last there is: putting it in its place is not to be cut short.
    done(to_measure + MEASURED * frames)?;
    output.finish()?;
    let programme = lane.into_stage();

    println!(
        "  programme    {count} element{}{}",
        if count == 1 { "" } else { "s" },
        if lfe.is_some() { " and the LFE" } else { "" },
    );
    match &programme.feed {
        Feed::Direct(direct) => report_moves(direct.moves.latest),
        Feed::Refolded(refolded) => refolded.report(),
        Feed::Folded(folded) => {
            report("fold", objects, &folded.folder.mixer, 1.0);
        }
    }
    if losing > 0 {
        eprintln!(
            "note: {losing} object{} with a screen factor, or zones without a snap, which are \
             left out",
            if losing == 1 { "" } else { "s" }
        );
    }
    if let Some(over) = over_full_scale(peak) {
        eprintln!("warning: {over}");
    }
    // The signals are held under that, whatever is in them.
    if peak_of_objects > INPUT_LIMIT {
        eprintln!(
            "warning: an object peaks at {peak_of_objects:.2} of full scale; it is taken as \
             clipped at {INPUT_LIMIT} where the objects are made from the signals, and the \
             others may come out too quiet"
        );
    }
    println!(
        "  encoded      {frames} frames of 2048 samples, {total} samples of the master, \
         {kilobits} kb/s"
    );
    match &measured {
        Some(level) => println!("  dialogue     {}", level.report()),
        None => println!("  dialogue     as asked, not measured"),
    }
    println!(
        "  stated       a dialogue level of {} dB, {}",
        // Not −0.
        level.dbfs() + 0.0,
        match config.profile {
            Some(profile) => format!("and the {} curves for its range", name_of(profile)),
            None => "and no curve for its range".to_string(),
        }
    );
    if let Some(hertz) = crossover {
        println!("  crossover    {hertz} Hz: a decoder makes what is above from what is below");
    }
    match std::fs::metadata(out) {
        Ok(file) if file.is_file() => {
            println!("  wrote        {}, {} bytes", out.display(), file.len());
        }
        // A FIFO or a device has no size, and who reads a FIFO may have removed its name.
        _ => println!("  wrote        {}", out.display()),
    }
    Ok(())
}

/// What the stream of a master is to be, and what writes it.
struct Plan {
    objects: usize,
    /// The signals they are made from.
    carried: usize,
    kilobits: u32,
    /// Hz, where there is one.
    crossover: Option<u32>,
    /// What `encoder` has been made with.
    settings: Settings,
    encoder: Coder,
}

impl Plan {
    /// For a master of `count` elements beside the LFE.
    ///
    /// Objects past [`MAX_DOWNMIX`] take bytes of every frame for their moves and
    /// their gains. Where nobody asked for them, they are not to refuse a rate that
    /// does without them: the master is then folded, as if that many were asked for.
    fn new(config: &Config, count: usize, lfe: bool) -> Result<Self> {
        let plan = Self::of(config, config.objects, count, lfe);
        if plan.is_err() && config.objects.is_none() && count > MAX_DOWNMIX {
            return Self::of(config, Some(MAX_DOWNMIX), count, lfe);
        }
        plan
    }

    /// With so many objects at most, whatever the configuration says of them.
    fn of(config: &Config, objects: Option<usize>, count: usize, lfe: bool) -> Result<Self> {
        let path = config.input.as_path();
        let out = config.out.as_path();
        let (objects, carried) = shape_of(count, objects, config.signals, config.bit_rate)
            .map_err(|why| Error::unsupported(path, why))?;
        if config.decorrelators > MAX_DECORRELATORS {
            let detail = format!(
                "{} decorrelators; there are {MAX_DECORRELATORS} at most",
                config.decorrelators
            );
            return Err(Error::unsupported(path, detail));
        }
        let kilobits = config
            .bit_rate
            .unwrap_or_else(|| default_rate(carried, lfe));
        let crossover = config
            .crossover
            .unwrap_or_else(|| default_crossover(carried, lfe, kilobits));
        if crossover != 0 && !Extension::CROSSOVERS.contains(&crossover) {
            let (least, most) = Extension::CROSSOVERS.into_inner();
            let why =
                format!("a crossover at {crossover} Hz; it is {least} to {most}, or 0 for none");
            return Err(Error::unsupported(out, why));
        }
        let refused = |refused: Refused| Error::unsupported(out, refused.0);
        let mut settings = Settings {
            shape: Shape::new(carried, objects, lfe).map_err(refused)?,
            // One to go by until it is measured.
            dialnorm: Dialnorm::from_dbfs(config.dialnorm.unwrap_or(FLOOR_LEVEL))
                .map_err(refused)?,
            profile: config.profile,
            independent_every: INDEPENDENT_EVERY,
            routing: (0..carried).collect(),
            frame_bytes: encoder::frame_bytes(kilobits.saturating_mul(1000)),
            reserve_frames: MOST_RESERVE,
            most_updates: if count > objects { 1 } else { MAX_UPDATES },
            extension: (crossover > 0).then(|| Extension::above(crossover)),
        };
        let mut built = coder(settings.clone(), config.decorrelators);
        // A crossover takes some bytes of every frame. One that was not asked for is
        // not to refuse a rate that does without it.
        if built.is_err() && config.crossover.is_none() && settings.extension.is_some() {
            settings.extension = None;
            built = coder(settings.clone(), config.decorrelators);
        }
        Ok(Self {
            objects,
            carried,
            kilobits,
            crossover: settings.extension.map(|extension| extension.crossover()),
            settings,
            encoder: built.map_err(refused)?,
        })
    }
}

/// What writes a stream of these settings.
fn coder(settings: Settings, decorrelators: usize) -> std::result::Result<Coder, Refused> {
    Ok(if settings.shape.downmix() < settings.shape.objects() {
        let most = settings.frame_bytes * 8 * MATRIX_PERCENT / 100;
        let encoder = Parametric::with_decorrelators(settings, most, decorrelators)?;
        Coder::Parametric(Box::new(encoder))
    } else {
        Coder::Routed(Box::new(Encoder::new(settings)?))
    })
}

/// The curves there are, by the names [`profile_named`] knows them by.
const PROFILES: [(&str, Profile); 5] = [
    ("film-standard", Profile::FilmStandard),
    ("film-light", Profile::FilmLight),
    ("music-standard", Profile::MusicStandard),
    ("music-light", Profile::MusicLight),
    ("speech", Profile::Speech),
];

/// What `--drc` asks for; None is `off`.
pub fn profile_named(name: &str) -> std::result::Result<Option<Profile>, String> {
    if name == "off" {
        return Ok(None);
    }
    let found = PROFILES.iter().find(|(known, _)| *known == name);
    found.map(|&(_, profile)| Some(profile)).ok_or_else(|| {
        let known = PROFILES.map(|(known, _)| known).join(", ");
        format!("`{name}` for the curves; {known} or off")
    })
}

fn name_of(profile: Profile) -> &'static str {
    let found = PROFILES.iter().find(|(_, known)| *known == profile);
    found.expect("all of them are named").0
}

/// Say how far from its sample of the master any change was taken.
fn report_moves(latest: u32) {
    println!(
        "  positions    {}",
        match latest {
            0 => "every move at its sample of the master".to_string(),
            samples => format!("every move within {samples} samples of the master's"),
        }
    );
}

/// Say what a fold into so many elements came to, held under `ceiling`.
fn report(what: &str, into: usize, mixer: &Mixer, ceiling: f64) {
    println!(
        "  {what:<12} into {into}: {:.4} mean over the presentations, {:.3} at its worst, as a \
         fraction of the object's own gains",
        mixer.cost.mean(),
        mixer.cost.worst,
    );
    if let Some(limiter) = &mixer.limiter {
        println!("  headroom     {}", headroom(limiter, ceiling));
    }
}

/// What a limiter came to that held a mix under `ceiling`, 1 being full scale.
fn headroom(limiter: &Limiter, ceiling: f64) -> String {
    format!(
        "{} frames where the limiter brought every element down, the mix peaking at {:.2} of \
         full scale",
        limiter.limited,
        limiter.peak * ceiling
    )
}

/// What to say of signals that peak at `peak`, 1 being full scale.
fn over_full_scale(peak: f32) -> Option<String> {
    let said = format!("a signal peaks at {peak:.2} of full scale;");
    if peak > INPUT_LIMIT {
        Some(format!(
            "{said} it is clipped at {INPUT_LIMIT}, the most that is coded, and what plays it \
             may clip too"
        ))
    } else if peak > 1.0 {
        Some(format!(
            "{said} it is coded as it is, and what plays it may clip"
        ))
    } else {
        None
    }
}

/// Whether nobody has asked for the encode of `out` to stop.
fn go_on(out: &Path) -> Result<()> {
    match stop::asked() {
        true => Err(Error::refused(out, "stopped before it was whole")),
        false => Ok(()),
    }
}

/// Have an object stay as it is at the last sample before `end`: no update from
/// there on, and a ramp that goes on stops. One that has no update before is as
/// its first says, as it is before any.
fn until(keyframes: &mut Vec<Keyframe>, end: u64) {
    keyframes.sort_by_key(|k| k.sample_pos);
    let before = keyframes.partition_point(|k| k.sample_pos < end);
    keyframes.truncate(before.max(1));
    let Some(&held) = keyframes.last() else {
        return;
    };
    let last = end.saturating_sub(1);
    let path = Trajectory::new(keyframes);
    let segment = path.segment(last, &mut 0);
    if segment.from != segment.to {
        keyframes.push(Keyframe {
            sample_pos: last,
            ramp_samples: 0,
            ..segment.at(last).update(&held)
        });
    }
}

/// The next block of a fold, whose first sample is the master's sample `start`, of
/// `total`. What it comes to is counted if it has any of them: the silence before and
/// after would make the mean error less.
fn next_block<T: Default>(
    folder: &mut Folder<T>,
    ceiling: f64,
    start: i64,
    total: u64,
) -> Result<hz_programme::fold::Block<T>> {
    let cost = folder.mixer.cost;
    let limited = folder.mixer.limiter.as_ref().map(|limiter| limiter.limited);
    let block = folder.fold(ceiling)?;
    if start + FRAME as i64 <= 0 || start >= total as i64 {
        folder.mixer.cost = cost;
        for (limiter, limited) in folder.mixer.limiter.iter_mut().zip(limited) {
            limiter.limited = limited;
        }
    }
    Ok(block.expect("a block, once the fold is ready"))
}

/// What an object matters to a fold at the least, of 1: a step of the scale of 10
/// that ADM has. An element goes nowhere for one that matters nothing, and it is
/// heard where the others are: voices added to a programme whose own objects state
/// 0 took the error of the scene from 0.001 to 0.05.
const LEAST_IMPORTANCE: f64 = 0.1;

/// What an encode has to know of its objects to weigh each of them.
#[derive(Debug, Clone)]
struct Weighing {
    /// Whether one that sounds in it has an importance above 0, by what is stated: one
    /// whose samples are all 0 is not told from others.
    ranked: bool,
    /// How many samples of the master are coded.
    end: u64,
    /// The channels of objects that stop before that, and the sample they do at.
    stops: Vec<(usize, u64)>,
}

impl Weighing {
    fn of(elements: &[Part], source: &Source, end: u64) -> Self {
        let ranked = elements.iter().any(|part| match part {
            Part::Object { channel, keyframes } => {
                let sounds = source.sounds(*channel);
                Self::ranks(keyframes, sounds.start..sounds.end.min(end))
            }
            _ => false,
        });
        let channels = elements.iter().map(Part::channel);
        let stops = channels.map(|channel| (channel, source.sounds(channel).end));
        Self {
            ranked,
            end,
            stops: stops.filter(|&(_, stop)| stop < end).collect(),
        }
    }

    /// Whether an object has an importance above 0 where it is heard, `within` these
    /// samples.
    fn ranks(keyframes: &[Keyframe], within: Range<u64>) -> bool {
        let mut says = keyframes.to_vec();
        says.sort_by_key(|k| k.sample_pos);
        let (path, mut hint) = (Trajectory::new(&says), 0);
        says.iter().enumerate().any(|(index, k)| {
            // The first is what it is before that, too.
            let from = if index == 0 { 0 } else { k.sample_pos };
            let to = says.get(index + 1).map_or(u64::MAX, |next| next.sample_pos);
            let to = to.min(within.end);
            let heard = from.max(within.start) < to && k.gain != 0.0;
            // A ramp from silence may not have left it.
            heard && k.importance > 0.0 && path.gain(to - 1, &mut hint) != 0.0
        })
    }
}

/// What a fold weighs each of these by, and have each stay as it is at the last sample
/// there is to code: either fold goes by whole blocks, past that one.
///
/// Where no object that sounds has an importance above 0, nobody has ranked them, and
/// they all matter alike: decoders write that for streams that have no importance to
/// state. Beside objects that have one, they matter by [`LEAST_IMPORTANCE`].
fn weigh(parts: &mut [Part], weighing: &Weighing) -> Vec<Weights> {
    let mut stops = weighing.stops.iter().peekable();
    let of = |part: &mut Part| {
        let stop = stops.next_if(|(channel, _)| *channel == part.channel());
        let end = stop.map_or(weighing.end, |&(_, stop)| stop);
        let Part::Object { keyframes, .. } = part else {
            return Weights::new(Vec::new(), end);
        };
        keyframes.sort_by_key(|k| k.sample_pos);
        let worth = |k: &Keyframe| match weighing.ranked {
            true => k.importance.max(LEAST_IMPORTANCE),
            false => 1.0,
        };
        let weighed = keyframes.iter().map(|k| Keyframe {
            importance: worth(k),
            ..*k
        });
        let weights = Weights::new(weighed.collect(), end);
        until(keyframes, weighing.end);
        weights
    };
    parts.iter_mut().map(of).collect()
}

/// The elements of a master as a fold takes them.
fn members(mut parts: Vec<Part>, weighing: &Weighing) -> Vec<(usize, Member)> {
    let weights = weigh(&mut parts, weighing);
    // The bed channels are folded as any object is, as `ac3 --joc` folds them: a
    // 7.1.2 bed would take every signal there is. Nor are they kept in the class
    // that snaps: the elements it shares out among them would snap a channel to
    // a speaker that is not its own.
    parts
        .into_iter()
        .zip(weights)
        .map(|(part, weights)| match part {
            Part::Object { channel, keyframes } => (channel, Member::weighed(keyframes, weights)),
            Part::Bed {
                channel, position, ..
            } => (
                channel,
                Member::Bed {
                    position,
                    pinned: false,
                },
            ),
            Part::Lfe { .. } => unreachable!("the LFE is no element"),
        })
        .collect()
}

/// What one frame of the stream is made of.
#[derive(Default)]
struct Block {
    signals: Vec<Vec<f32>>,
    lfe: Option<Vec<f32>>,
    updates: Vec<Update>,
    /// Where the objects are rebuilt from fewer signals: their own samples, and
    /// where the signals are. The updates above are then the objects'.
    objects: Vec<Vec<f32>>,
    downmix_updates: Vec<Update>,
}

/// Writes the frames of a stream of either kind.
enum Coder {
    /// Each object is one of the signals.
    Routed(Box<Encoder>),
    /// The objects are rebuilt from fewer signals.
    Parametric(Box<Parametric>),
}

impl Coder {
    fn toc(&self) -> Toc {
        match self {
            Self::Routed(encoder) => encoder.toc(),
            Self::Parametric(encoder) => encoder.toc(),
        }
    }

    /// Where the frame last put in `raw` says the level.
    fn level_at(&self) -> usize {
        match self {
            Self::Routed(encoder) => encoder.level_at(),
            Self::Parametric(encoder) => encoder.level_at(),
        }
    }

    /// Take a frame, and put one in `raw` if there is one to write: whether that
    /// is independent. `next` is the frame after it, if it is there.
    fn frame(
        &mut self,
        block: &Block,
        next: Option<&Block>,
        raw: &mut Vec<u8>,
    ) -> std::result::Result<Option<bool>, Refused> {
        fn slices<const MOST: usize>(of: &[Vec<f32>]) -> [&[f32]; MOST] {
            let mut slices = [&[][..]; MOST];
            for (to, samples) in slices.iter_mut().zip(of) {
                *to = samples;
            }
            slices
        }
        let full_band = slices::<MAX_DOWNMIX>(&block.signals);
        let signals = &Signals {
            full_band: &full_band[..block.signals.len()],
            lfe: block.lfe.as_deref(),
        };
        match self {
            Self::Routed(encoder) => encoder
                .frame_into(signals, &block.updates, &block.updates, raw)
                .map(Some),
            Self::Parametric(encoder) => {
                let objects = slices::<MAX_OBJECTS>(&block.objects);
                let objects = &objects[..block.objects.len()];
                let Block {
                    updates,
                    downmix_updates,
                    ..
                } = block;
                let ahead = next.map(|next| slices::<MAX_DOWNMIX>(&next.signals));
                let next = next.zip(ahead.as_ref()).map(|(next, ahead)| Signals {
                    full_band: &ahead[..next.signals.len()],
                    lfe: next.lfe.as_deref(),
                });
                let updates = [&downmix_updates[..], updates];
                encoder.frame_before(signals, objects, updates, next.as_ref(), raw)
            }
        }
    }
}

/// The objects of a stream and the signals they are made from, for so many
/// elements of a master, at a rate if one is asked for. What was asked for is a most.
fn shape_of(
    count: usize,
    objects: Option<usize>,
    signals: Option<usize>,
    kilobits: Option<u32>,
) -> std::result::Result<(usize, usize), String> {
    if let Some(objects) = objects.filter(|objects| !(1..=MAX_OBJECTS).contains(objects)) {
        return Err(format!(
            "{objects} objects; a stream has 1 to {MAX_OBJECTS}"
        ));
    }
    if let Some(signals) = signals.filter(|signals| !SIGNALS.contains(signals)) {
        let (least, most) = (SIGNALS.start(), SIGNALS.end());
        return Err(format!(
            "{signals} signals to make the objects from; {least} to {most} are written"
        ));
    }
    let objects = count.min(objects.unwrap_or(MAX_OBJECTS));
    if objects < count && objects < MIN_ELEMENTS {
        return Err(format!(
            "{count} elements in {objects} object{}; no fewer than {MIN_ELEMENTS} are folded into",
            if objects == 1 { "" } else { "s" }
        ));
    }
    // As many as a stream has signals are each one, unless fewer are asked for.
    let signals = signals.unwrap_or_else(|| match objects > MAX_DOWNMIX {
        true => default_signals(kilobits),
        false => MAX_DOWNMIX,
    });
    Ok((objects, objects.min(signals)))
}

/// The signals that more objects are made from.
const SIGNALS: std::ops::RangeInclusive<usize> = 5..=MAX_DOWNMIX;

/// The most of a frame that matrices take, of a hundred.
const MATRIX_PERCENT: usize = 18;

/// The programme a frame at a time, and silence after its end.
struct Programme {
    master: Master,
    /// The master's channel that is the LFE.
    lfe: Option<usize>,
    feed: Feed,
    /// Frames made.
    frames: u64,
}

/// The master's samples, up to `total` of them.
struct Master {
    source: Source,
    raw: Vec<i32>,
    stride: usize,
    /// What brings a sample to a fraction of full scale.
    scale: f64,
    feeds: Vec<Feeding>,
    total: u64,
    read: u64,
}

/// A speaker feed, the LFE's among them, whose blocks do not all have a gain of 1:
/// its channel, its gain, and where the walk along that is.
type Feeding = (usize, Trajectory, usize);

/// Those of a master.
fn feeds_of(path: &Path, source: &Source) -> Result<Vec<Feeding>> {
    let mut feeds = Vec::new();
    for track in tracks(path, source.adm(), source.channels())? {
        if track.format.type_definition != TypeDefinition::DirectSpeakers {
            continue;
        }
        let gains = gains_of(&track, source.sample_rate());
        if let Some((at, gain)) = gains.iter().find(|(_, gain)| gain.abs() > MOST_GAIN) {
            let said = format!(
                "track {} has a gain of {gain:e} at sample {at}, past all sound",
                track.number
            );
            return Err(Error::malformed(path, said));
        }
        if !gains.is_empty() {
            let still = |(sample_pos, gain)| Keyframe {
                sample_pos,
                gain,
                ..Keyframe::default()
            };
            let gains: Vec<Keyframe> = gains.into_iter().map(still).collect();
            feeds.push((track.source_channel, Trajectory::new(&gains), 0));
        }
    }
    Ok(feeds)
}

/// Where the signals come from.
enum Feed {
    /// Each one of the master's elements.
    Direct(Box<Direct>),
    /// More of them than there are signals, folded.
    Folded(Box<Folded>),
    /// Objects that are rebuilt from fewer signals.
    Refolded(Box<parametric::Refolded>),
}

impl Feed {
    /// For a stream of so many objects, made from so many signals.
    fn new(
        elements: Vec<Part>,
        lfe: bool,
        (objects, carried): (usize, usize),
        floor: f64,
        weighing: Option<&Weighing>,
        path: &Path,
    ) -> Result<Self> {
        let Some(weighing) = weighing else {
            return Ok(Self::Direct(Box::new(Direct::new(elements, lfe, None))));
        };
        Ok(if carried < objects {
            let shape = (objects, carried);
            let made = parametric::Refolded::new(elements, shape, floor, lfe, weighing);
            let made = made.map_err(|why| Error::unsupported(path, why.to_string()))?;
            Self::Refolded(Box::new(made))
        } else {
            Self::Folded(Box::new(Folded::new(
                elements, objects, floor, weighing, path,
            )?))
        })
    }
}

/// The master's elements as they are, their gains on their samples.
struct Direct {
    /// Of each, its channel and its path, and where the walk along it is.
    elements: Vec<(usize, Trajectory, usize)>,
    /// What of each a fold is told beside where it is, if they are folded.
    weights: Vec<Weights>,
    moves: Moves,
    /// The master's samples of a frame.
    samples: Vec<f32>,
}

/// The master's elements folded into as many as there are signals.
///
/// A block of the fold is a frame's samples of the master, its elements going
/// in a straight line from where the block before left them; the object
/// metadata, whose clock is [`hz_ac4::METADATA_LEAD`] ahead, has them go
/// across those same samples.
struct Folded {
    /// Each block with the master's samples it was read from, for the LFE.
    folder: Folder<Vec<f32>>,
    blocks: Blocks,
    /// Blocks read, and folded.
    read: u64,
    folded: u64,
}

impl Master {
    fn new(source: Source, feeds: Vec<Feeding>, total: u64) -> Self {
        let stride = source.channels();
        Self {
            raw: vec![0; FRAME * stride],
            stride,
            scale: 1.0 / f64::from(1u32 << (source.pcm_format().bits_per_channel - 1)),
            source,
            feeds,
            total,
            read: 0,
        }
    }

    /// The same master from its first sample.
    fn again(&self) -> Result<Self> {
        Ok(Self::new(
            self.source.again()?,
            self.feeds.clone(),
            self.total,
        ))
    }

    /// The next frame's samples, interleaved.
    fn frame(&mut self, into: &mut Vec<f32>) -> Result<()> {
        self.frame_after(&mut 0, into)
    }

    /// The next frame's samples behind `silent` ones, or as many of those as
    /// there is room for, which are taken off it.
    fn frame_after(&mut self, silent: &mut usize, into: &mut Vec<f32>) -> Result<()> {
        let before = (*silent).min(FRAME);
        *silent -= before;
        let want = (self.total - self.read).min((FRAME - before) as u64) as usize;
        let got = match want {
            0 => 0,
            _ => self.source.fill(&mut self.raw, want)?,
        };
        let first = self.read;
        self.read += got as u64;
        if got < want {
            return Err(Error::malformed(
                &self.source.files()[0],
                format!("its audio ends at sample {} of {}", self.read, self.total),
            ));
        }
        into.clear();
        into.resize(before * self.stride, 0.0);
        let samples = &self.raw[..got * self.stride];
        into.extend(samples.iter().map(|&s| (f64::from(s) * self.scale) as f32));
        for (channel, gains, hint) in &mut self.feeds {
            let mut n = 0;
            while n < got {
                // A feed's gain steps from block to block, and stands in between.
                let segment = gains.segment(first + n as u64, hint);
                let until = (segment.end - first).min(got as u64) as usize;
                let frames = into[before * self.stride..].chunks_exact_mut(self.stride);
                for frame in frames.take(until).skip(n) {
                    frame[*channel] = (f64::from(frame[*channel]) * segment.from.gain) as f32;
                }
                n = until;
            }
        }
        into.resize(FRAME * self.stride, 0.0);
        Ok(())
    }
}

/// One channel of interleaved samples.
fn channel(samples: &[f32], stride: usize, channel: usize) -> impl Iterator<Item = &f32> {
    samples.iter().skip(channel).step_by(stride)
}

impl Direct {
    fn new(mut parts: Vec<Part>, lfe: bool, weighing: Option<&Weighing>) -> Self {
        let mut weights = Vec::new();
        if let Some(weighing) = weighing {
            weights = weigh(&mut parts, weighing);
        }
        // A bed channel is an object that never moves, at its speaker's place.
        let elements: Vec<(usize, Vec<Keyframe>)> = parts
            .into_iter()
            .map(|part| match part {
                Part::Object { channel, keyframes } if !keyframes.is_empty() => {
                    (channel, keyframes)
                }
                // One that is never said to be anywhere is silent.
                other => (other.channel(), vec![other.initial()]),
            })
            .collect();
        Self {
            elements: elements
                .iter()
                .map(|(channel, keyframes)| (*channel, Trajectory::new(keyframes), 0))
                .collect(),
            weights,
            moves: Moves::new(elements.into_iter().map(|(_, k)| k).collect(), lfe),
            samples: Vec::new(),
        }
    }

    /// The elements' samples in a frame's worth from sample `start` of the
    /// master on, the master's being in `samples`.
    fn signals(&mut self, stride: usize, start: i64, into: &mut Vec<Vec<f32>>) {
        into.resize_with(self.elements.len(), Vec::new);
        for ((from, path, hint), signal) in self.elements.iter_mut().zip(into) {
            signal.clear();
            signal.extend(
                (start..)
                    .zip(channel(&self.samples, stride, *from))
                    .map(|(t, &sample)| {
                        (f64::from(sample) * path.gain(t.max(0) as u64, hint)) as f32
                    }),
            );
        }
    }
}

impl Direct {
    /// What a fold is told of the elements at sample `at` of the master, no earlier
    /// than what [`Self::signals`] last went to.
    fn told(&mut self, at: i64, into: &mut Vec<Told>) {
        let at = at.max(0) as u64;
        let elements = self.elements.iter_mut().zip(&mut self.weights);
        into.extend(elements.map(|((_, path, hint), weights)| {
            let (size, importance) = weights.at(at);
            Told {
                position: path.segment(at, hint).at(at).position,
                size,
                importance,
                ..Told::default()
            }
        }));
    }
}

impl Folded {
    fn new(
        parts: Vec<Part>,
        into: usize,
        dialnorm: f64,
        weighing: &Weighing,
        path: &Path,
    ) -> Result<Self> {
        let members = members(parts, weighing);
        let mixing = Mixing {
            dialnorm,
            ..Mixing::default()
        };
        Ok(Self {
            folder: Folder::new(members, into, f64::from(SAMPLE_RATE), &mixing)
                .map_err(|why| Error::unsupported(path, why.to_string()))?,
            blocks: Blocks::new(METADATA_LEAD),
            read: 0,
            folded: 0,
        })
    }

    /// Fold the next frame, once what the fold looks ahead at is read.
    fn fold(
        &mut self,
        master: &mut Master,
        lfe: Option<usize>,
        independent: bool,
        into: &mut Block,
    ) -> Result<()> {
        let stride = master.stride;
        while !self.folder.ready() {
            let mut block = self.folder.block();
            master.frame(&mut block.carry)?;
            let at = (self.read * FRAME as u64) as i64;
            self.folder.read(block, at, FRAME, |samples, n, channel| {
                f64::from(samples[n * stride + channel])
            });
            self.read += 1;
        }
        let start = (self.folded * FRAME as u64) as i64;
        let block = next_block(&mut self.folder, 1.0, start, master.total)?;
        self.folded += 1;
        into.take_lfe(&block.carry, stride, lfe);
        self.folder.recycle(block);
        let mixed = &self.folder.mixer.mixed;
        into.signals.resize_with(mixed.len(), Vec::new);
        for (signal, mixed) in into.signals.iter_mut().zip(mixed) {
            signal.clear();
            signal.extend_from_slice(mixed);
        }
        let objects = self
            .folder
            .positions()
            .iter()
            .zip(self.folder.modes())
            .map(|(&position, &mode)| updates::object(position, mode, 0.0, 1.0));
        let updates = &mut into.updates;
        self.blocks
            .frame(objects, independent, lfe.is_some(), updates);
        Ok(())
    }
}

impl Block {
    fn take_lfe(&mut self, samples: &[f32], stride: usize, from: Option<usize>) {
        if let Some(from) = from {
            let lfe = self.lfe.get_or_insert_default();
            lfe.clear();
            lfe.extend(channel(samples, stride, from));
        }
    }
}

impl Stage for Programme {
    type In = Block;
    type Out = Result<Block>;

    /// The next frame, in the buffers of one that is written.
    fn run(&mut self, mut block: Block) -> Result<Block> {
        let frame = self.frames;
        self.frames += 1;
        let stride = self.master.stride;
        match &mut self.feed {
            Feed::Direct(direct) => {
                self.master.frame(&mut direct.samples)?;
                block.take_lfe(&direct.samples, stride, self.lfe);
                direct.signals(stride, (frame * FRAME as u64) as i64, &mut block.signals);
                block.updates = direct
                    .moves
                    .frame(independent(frame), independent(frame + 1));
            }
            Feed::Folded(folded) => {
                folded.fold(&mut self.master, self.lfe, independent(frame), &mut block)?;
            }
            Feed::Refolded(refolded) => {
                refolded.frame(&mut self.master, self.lfe, &mut block)?;
            }
        }
        Ok(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use hz_io::adm::chna::Chna;
    use hz_io::adm::model::{AudioBlockFormat, AudioFormatExtended, Position};
    use hz_io::adm::time::Time;
    use hz_io::adm::xml;
    use hz_io::container::pcm::PcmFormat;
    use hz_io::container::wav::{RiffKind, WavFormat, WavWriter};

    fn config(input: PathBuf, out: PathBuf) -> Config {
        Config {
            input,
            out,
            frames: None,
            mono_prefix: None,
            bit_rate: None,
            objects: None,
            signals: None,
            decorrelators: DEFAULT_DECORRELATORS,
            crossover: None,
            dialnorm: Some(-31.0),
            profile: None,
            threads: None,
            progress: false,
        }
    }

    /// What has more than nine elements in nine objects.
    fn folded(input: PathBuf, out: PathBuf) -> Config {
        Config {
            objects: Some(MAX_DOWNMIX),
            ..config(input, out)
        }
    }

    fn encode(config: Config, threads: bool) -> std::result::Result<Vec<u8>, String> {
        let out = config.out.clone();
        // Elsewhere than on Unix an output that is there is refused.
        #[cfg(not(unix))]
        let _ = std::fs::remove_file(&out);
        encode_on(config, threads, MOST_WAITING).map_err(|e| e.to_string())?;
        Ok(std::fs::read(out).unwrap())
    }

    /// The frames of a stream, each in 4 bytes and a checksum of 2.
    fn frames(mut stream: &[u8]) -> Vec<&[u8]> {
        let mut frames = Vec::new();
        while !stream.is_empty() {
            assert_eq!(stream[..2], [0xAC, 0x41]);
            let size = usize::from(u16::from_be_bytes([stream[2], stream[3]]));
            frames.push(&stream[4..4 + size]);
            stream = &stream[6 + size..];
        }
        frames
    }

    /// Nine elements as they are, and more, folded: the same on threads, and
    /// long enough for a decoder to put out the last sample.
    #[test]
    fn a_master_is_coded_to_its_end_on_threads_or_not() {
        for objects in [2, 3] {
            let dir = fixtures::scratch("ac4", &format!("threads-{objects}"));
            let samples = 5 * FRAME - OUTPUT_DELAY;
            for (samples, expected) in [(samples, 5), (samples + 1, 6), (1, 3)] {
                let input = fixtures::master_with(&dir, samples, objects);
                let [alone, beside] = [false, true]
                    .map(|on| encode(folded(input.clone(), dir.join("o.ac4")), on).unwrap());
                assert_eq!(frames(&alone).len(), expected, "{samples} samples");
                assert!(alone == beside, "{samples} samples, the same on threads");
            }
        }
    }

    /// The level is measured first, or beside the encode, which then waits for it from
    /// the first frame on, from the second at the latest, or not before the last.
    #[test]
    fn a_stream_is_the_same_however_many_frames_wait_for_the_level() {
        let dir = fixtures::scratch("ac4", "waiting");
        for (objects, out) in [(2, "o.ac4"), (12, "o.mp4")] {
            let input = fixtures::master_of_objects(&dir, 9 * FRAME, objects);
            let coded = |threads, waiting| {
                let config = Config {
                    dialnorm: None,
                    ..config(input.clone(), dir.join(out))
                };
                let out = config.out.clone();
                #[cfg(not(unix))]
                let _ = std::fs::remove_file(&out);
                encode_on(config, threads, waiting).unwrap();
                std::fs::read(out).unwrap()
            };
            let first = coded(false, MOST_WAITING);
            for waiting in [0, 1, MOST_WAITING] {
                assert!(coded(true, waiting) == first, "{objects}, {waiting}");
            }
            let given = config(input.clone(), dir.join(out));
            assert!(encode(given, true).unwrap() != first, "it says a level");
        }
    }

    #[test]
    fn a_stream_has_the_objects_and_signals_asked_for_at_most() {
        let shape = |count, objects, signals| shape_of(count, objects, signals, None).unwrap();
        assert_eq!(shape(7, None, None), (7, 7));
        assert_eq!(shape(9, None, None), (9, 9));
        assert_eq!(shape(10, None, None), (10, 9));
        assert_eq!(shape(40, None, None), (15, 9));
        assert_eq!(shape(40, Some(9), None), (9, 9));
        assert_eq!(shape(40, Some(6), None), (6, 6));
        assert_eq!(shape(40, Some(12), None), (12, 9));
        assert_eq!(shape(40, None, Some(7)), (15, 7));
        assert_eq!(shape(11, None, Some(7)), (11, 7));
        assert_eq!(shape(4, None, Some(7)), (4, 4));
        assert_eq!(shape(11, Some(6), Some(7)), (6, 6));
        for (objects, signals) in [
            (Some(0), None),
            (Some(16), None),
            (None, Some(4)),
            (None, Some(10)),
        ] {
            assert!(shape_of(20, objects, signals, None).is_err());
        }
    }

    /// Fewer bits are for fewer signals, where nobody says how many and there are
    /// more objects than signals anyway.
    #[test]
    fn the_signals_go_by_the_rate() {
        let shape = |count, objects, kilobits| shape_of(count, objects, None, Some(kilobits));
        for (kilobits, signals) in [(256, 7), (448, 7), (639, 7), (640, 9), (1536, 9)] {
            assert_eq!(shape(20, None, kilobits), Ok((15, signals)));
            assert_eq!(shape(20, Some(9), kilobits), Ok((9, 9)));
            assert_eq!(shape(9, None, kilobits), Ok((9, 9)));
        }
        assert_eq!(shape_of(20, None, Some(5), Some(1536)), Ok((15, 5)));
    }

    /// And the rate asked for is the one they go by.
    #[test]
    fn a_low_rate_has_seven_signals_unless_asked() {
        let dir = fixtures::scratch("ac4", "rate-signals");
        let input = fixtures::master_of_objects(&dir, 3000, 10);
        let coded = |bit_rate, signals| {
            let config = Config {
                bit_rate: Some(bit_rate),
                signals,
                ..config(input.clone(), dir.join("o.ac4"))
            };
            encode(config, false).unwrap()
        };
        for (kilobits, signals) in [(448, 7), (768, 9)] {
            let unasked = coded(kilobits, None);
            assert!(unasked == coded(kilobits, Some(signals)), "{kilobits}");
            assert!(unasked != coded(kilobits, Some(16 - signals)), "{kilobits}");
        }
    }

    /// Fewer signals than objects, that are the master's or are folded first:
    /// the same on threads, and as long as any other.
    #[test]
    fn objects_from_fewer_signals_are_coded_to_the_end() {
        for (elements, objects, signals) in [(7, None, 5), (17, None, 9), (12, Some(8), 6)] {
            let dir = fixtures::scratch("ac4", &format!("fitted-{elements}"));
            let samples = 5 * FRAME - OUTPUT_DELAY;
            for (samples, expected) in [(samples, 5), (samples + 1, 6), (1, 3)] {
                let input = fixtures::master_of_objects(&dir, samples, elements);
                let [alone, beside] = [false, true].map(|on| {
                    let config = Config {
                        objects,
                        signals: Some(signals),
                        ..config(input.clone(), dir.join("o.ac4"))
                    };
                    encode(config, on).unwrap()
                });
                assert_eq!(frames(&alone).len(), expected, "{samples} samples");
                assert!(alone == beside, "{samples} samples, the same on threads");
            }
        }
    }

    /// Past the frames that can be decoded from, where all there is has to be said again.
    #[test]
    fn a_fold_is_coded_for_longer_than_a_second() {
        let dir = fixtures::scratch("ac4", "second");
        for (elements, objects) in [(12, None), (17, None), (12, Some(9))] {
            let input = fixtures::master_of_objects(&dir, 26 * FRAME - OUTPUT_DELAY, elements);
            // That stand still and are silent, so that nothing else has them said.
            change_events(&input, |text| {
                let moves = |event: &&str| event.contains("samplePos: 0\n");
                let mut events = text.split("  - ID: ");
                let head = events.next().unwrap().to_string();
                let still = events.filter(moves).map(|event| format!("  - ID: {event}"));
                (head + &still.collect::<String>()).replace("gain: 0\n", "gain: -inf\n")
            });
            let config = Config {
                objects,
                ..config(input, dir.join("o.ac4"))
            };
            assert_eq!(frames(&encode(config, true).unwrap()).len(), 26);
        }
    }

    /// What a fold may leave out as too quiet goes by the level that is given.
    #[test]
    fn a_fold_goes_by_the_level_that_is_given() {
        let dir = fixtures::scratch("ac4", "floor-level");
        let input = fixtures::master_of_objects(&dir, 9000, 12);
        change_events(&input, |text| {
            // About 61 and 85 dB under full scale: the one is over what can be heard at
            // either level, and the other at the lower one alone.
            let gain = |n| {
                if n % 2 == 0 {
                    "gain: -40\n"
                } else {
                    "gain: -64\n"
                }
            };
            let events = text.split("  - ID: ").map(|event| {
                let id = event.lines().next().and_then(|id| id.parse().ok());
                event.replace("gain: 0\n", gain(id.unwrap_or(0u32)))
            });
            events.collect::<Vec<_>>().join("  - ID: ")
        });
        let coded = |dialnorm| {
            let config = Config {
                dialnorm: Some(dialnorm),
                ..folded(input.clone(), dir.join("o.ac4"))
            };
            encode(config, true).unwrap()
        };
        // The level itself is in two bytes of a frame at most.
        let (quiet, loud) = (coded(-31.0), coded(0.0));
        let mut differ = frames(&quiet).into_iter().zip(frames(&loud)).map(|(a, b)| {
            a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(a, b)| a != b).count()
        });
        assert!(differ.any(|count| count > 2));
    }

    #[test]
    fn a_rate_goes_by_the_signals_and_not_by_the_objects() {
        let plan = |bit_rate, signals| {
            let config = Config {
                bit_rate,
                signals,
                ..config("m.atmos".into(), "o.ac4".into())
            };
            let plan = Plan::new(&config, 12, true).unwrap();
            (plan.objects, plan.carried, plan.kilobits, plan.crossover)
        };
        assert_eq!(plan(None, None), (12, 9, 1536, None));
        assert_eq!(plan(None, Some(5)), (12, 5, 864, None));
        assert_eq!(plan(Some(448), None), (12, 7, 448, Some(12_000)));
    }

    /// More decorrelators than there are is said to be, and not less than was
    /// asked for given instead.
    #[test]
    fn decorrelators_are_as_many_as_asked_for() {
        let dir = fixtures::scratch("ac4", "decorrelators");
        let input = fixtures::master_of_objects(&dir, 9 * FRAME, 12);
        let coded = |decorrelators| {
            let config = Config {
                signals: Some(5),
                decorrelators,
                ..config(input.clone(), dir.join("o.ac4"))
            };
            encode(config, true)
        };
        let coded_with = [0, 1, 2, 3].map(|n| coded(n).unwrap());
        for (n, one) in coded_with.iter().enumerate() {
            assert!(!coded_with[..n].contains(one), "{n}");
        }
        let refused = coded(4).unwrap_err().to_string();
        assert!(refused.contains("4 decorrelators"), "{refused}");
        // Where none are of any use too.
        let config = Config {
            decorrelators: 4,
            ..config(input, dir.join("o.ac4"))
        };
        assert!(encode(config, true).is_err());
    }

    /// Asking for what there is anyway: up to nine elements are a signal each, as more
    /// are if they are folded into nine, and those are fifteen from nine unless asked.
    #[test]
    fn a_signal_an_object_is_the_same_stream_however_it_is_asked_for() {
        let dir = fixtures::scratch("ac4", "routed");
        for (elements, objects, signals) in [(6, 9, 9), (12, 9, 9), (12, 15, 9)] {
            let input = fixtures::master_of_objects(&dir, 20_000, elements);
            let coded = |objects, signals| {
                let config = Config {
                    objects,
                    signals,
                    ..config(input.clone(), dir.join("o.ac4"))
                };
                encode(config, true).unwrap()
            };
            let asked = coded(Some(objects), Some(signals));
            assert!(asked == coded(Some(objects), None));
            assert!((asked == coded(None, None)) == (elements == 6 || objects == 15));
        }
    }

    #[test]
    fn an_mp4_holds_the_same_frames() {
        let dir = fixtures::scratch("ac4", "mp4");
        let input = fixtures::master_of_objects(&dir, 9000, 3);
        let stream = encode(config(input.clone(), dir.join("o.ac4")), true).unwrap();
        let packed = encode(config(input, dir.join("o.MP4")), true).unwrap();
        let raw = frames(&stream).concat();
        assert!(packed.windows(raw.len()).any(|w| w == raw));
        // The one edit is the master: what a decoder puts out before it, and after,
        // is no part of it.
        let at = packed.windows(4).position(|w| w == b"elst").unwrap();
        let edit = [0, 1, 9000, OUTPUT_DELAY as u32, 0x1_0000].map(u32::to_be_bytes);
        assert_eq!(packed[at + 4..][..20], *edit.as_flattened());
    }

    #[test]
    fn a_crossover_goes_by_the_rate() {
        let at = |kilobits| [5, 7, 9].map(|signals| default_crossover(signals, true, kilobits));
        assert_eq!(at(256), [10_500, 9_000, 9_000]);
        assert_eq!(at(448), [12_000, 12_000, 10_500]);
        assert_eq!(at(768), [0, 13_500, 12_000]);
        // Unless a rate is asked, there is none.
        for signals in 1..=9 {
            for lfe in [false, true] {
                let kilobits = default_rate(signals, lfe);
                assert_eq!(default_crossover(signals, lfe, kilobits), 0);
            }
        }

        let dir = fixtures::scratch("ac4", "crossover");
        let input = fixtures::master_of_objects(&dir, 9000, 3);
        let with = |bit_rate, crossover| {
            let config = config(input.clone(), dir.join("o.ac4"));
            let config = Config {
                bit_rate: Some(bit_rate),
                crossover,
                ..config
            };
            encode(config, true).unwrap()
        };
        let asked = with(200, Some(12_000));
        assert_eq!(with(200, None), asked);
        assert_ne!(with(200, Some(0)), asked);
        assert_eq!(with(504, None), with(504, Some(0)));
    }

    /// At the lowest rates there are, what a crossover takes is too much: the one
    /// of the rate is left out, and one that is asked for is refused.
    #[test]
    fn a_crossover_that_is_not_asked_refuses_no_rate() {
        let dir = fixtures::scratch("ac4", "floor");
        let input = fixtures::master_of_objects(&dir, 9000, 3);
        let with = |bit_rate, crossover| {
            let config = config(input.clone(), dir.join("o.ac4"));
            let config = Config {
                bit_rate: Some(bit_rate),
                crossover,
                ..config
            };
            encode(config, true)
        };
        let least = (1..200).find(|&rate| with(rate, Some(0)).is_ok()).unwrap();
        let by_rate = default_crossover(3, false, least);
        assert!(with(least, Some(by_rate)).is_err(), "at {least}");
        assert!(with(least, None).unwrap() == with(least, Some(0)).unwrap());
        // Nor is it said to be there.
        let mut config = config(input.clone(), dir.join("o.ac4"));
        config.bit_rate = Some(least);
        assert_eq!(Plan::new(&config, 3, true).unwrap().crossover, None);
    }

    /// Nor do more objects than nine: at a rate that does not hold them the master is
    /// folded, unless they are asked for.
    #[test]
    fn objects_that_are_not_asked_for_refuse_no_rate() {
        let dir = fixtures::scratch("ac4", "objects-floor");
        // Those that are folded into fifteen move once a frame, and need less.
        for (elements, held, refused) in [(12, 192, &[12, 15][..]), (17, 50, &[15])] {
            let input = fixtures::master_of_objects(&dir, 9000, elements);
            let with = |bit_rate, objects| {
                let config = Config {
                    bit_rate: Some(bit_rate),
                    objects,
                    ..config(input.clone(), dir.join("o.ac4"))
                };
                encode(config, true)
            };
            let least = (1..200).find(|&rate| with(rate, Some(9)).is_ok()).unwrap();
            // Without room for the crossover of the rate, and with it.
            for rate in [least, held] {
                assert!(with(rate, None).unwrap() == with(rate, Some(9)).unwrap());
                for &objects in refused {
                    let said = with(rate, Some(objects)).unwrap_err();
                    assert!(said.contains("kbit/s"), "{objects} at {rate}: {said}");
                }
            }
            // What is said is what the least there is takes.
            let said = with(least - 1, None).unwrap_err();
            assert_eq!(said, with(least - 1, Some(9)).unwrap_err());
            // And a rate that holds them has them.
            assert!(with(256, None).unwrap() == with(256, Some(15)).unwrap());
        }
    }

    #[test]
    fn what_cannot_be_written_is_refused() {
        let dir = fixtures::scratch("ac4", "refused");
        let input = fixtures::master_of_objects(&dir, 3000, 2);
        let refusal = |change: &dyn Fn(&mut Config)| {
            let mut config = config(input.clone(), dir.join("o.ac4"));
            change(&mut config);
            encode(config, false).unwrap_err()
        };
        let said = refusal(&|c| c.out = dir.join("o.mkv"));
        assert!(said.contains("`.mp4` or `.ac4`"), "{said}");
        let said = refusal(&|c| c.frames = Some(0));
        assert!(said.contains("no audio"), "{said}");
        refusal(&|c| c.bit_rate = Some(8));
        refusal(&|c| c.bit_rate = Some(u32::MAX));
        refusal(&|c| c.dialnorm = Some(3.0));
        for threads in [0, MOST_THREADS + 1] {
            let mut config = config(input.clone(), dir.join("o.ac4"));
            config.threads = Some(threads);
            let said = run(config).unwrap_err().to_string();
            assert!(said.contains("1 to 64"), "{said}");
        }
        let said = refusal(&|c| c.crossover = Some(3_000));
        assert!(said.contains("6750 to 21000"), "{said}");
        let said = refusal(&|c| c.signals = Some(4));
        assert!(said.contains("5 to 9"), "{said}");
        let said = refusal(&|c| c.objects = Some(16));
        assert!(said.contains("1 to 15"), "{said}");
        assert!(!dir.join("o.ac4").exists(), "refused before it is written");

        let dir = fixtures::scratch("ac4", "lfe-alone");
        let input = fixtures::master_of_objects(&dir, 3000, 0);
        let said = encode(config(input, dir.join("o.ac4")), false).unwrap_err();
        assert!(said.contains("no object or bed channel"), "{said}");
    }

    /// Whatever the value, and those that are clamped or rounded away too.
    #[test]
    fn an_event_that_is_no_number_is_refused_before_anything_is_written() {
        let dir = fixtures::scratch("ac4", "nan");
        for (value, wrong) in [
            ("pos: [.nan, 0, 0]", Some("the position")),
            ("pos: [0, .inf, 0]", Some("the position")),
            ("size: .inf", Some("the size")),
            ("size3D: [0, 0, .nan]", Some("the size")),
            ("importance: .nan", Some("the importance")),
            ("distance: .inf", Some("the distance")),
            ("screenFactor: .nan", Some("the screen factor")),
            ("depthFactor: -.inf", Some("the depth factor")),
            ("gain: .nan", Some("the gain")),
            ("gain: .inf", Some("the gain")),
            ("gain: 99999", Some("the gain")),
            ("gain: -inf", None),
        ] {
            let taken = wrong.is_none();
            let input = fixtures::master_of_objects(&dir, 3000, 2);
            change_events(&input, |text| {
                format!("{text}  - ID: 4\n    samplePos: 3100\n    {value}\n")
            });
            let done = encode(config(input, dir.join("o.ac4")), false);
            assert_eq!(done.is_ok(), taken, "{value}");
            assert_eq!(dir.join("o.ac4").exists(), taken, "{value}");
            if let Err(said) = done {
                assert!(said.contains("sample 3100"), "{said}");
                assert!(said.contains(wrong.unwrap()), "{said}");
            }
        }
    }

    /// Finite as it is stated, and nowhere in the room.
    #[test]
    fn a_polar_place_that_is_no_number_in_the_room_is_refused() {
        let dir = fixtures::scratch("ac4", "polar");
        let input = fixtures::master_of_objects(&dir, 3000, 2);
        let at = |distance| {
            let edit = move |adm: &mut AudioFormatExtended| {
                adm.channel_formats[1].blocks[1].position = Some(Position::Polar {
                    azimuth: 30.0,
                    elevation: 210.0,
                    distance,
                });
            };
            let bw64 = bw64_with(&input, "polar.wav", edit, as_it_is);
            encode(config(bw64, dir.join("o.ac4")), false)
        };
        at(1.0).unwrap();
        std::fs::remove_file(dir.join("o.ac4")).unwrap();
        let said = at(1e300).unwrap_err();
        assert!(said.contains("not a number"), "{said}");
        assert!(!dir.join("o.ac4").exists());
    }

    /// The events of the master `input`, changed.
    fn change_events(input: &Path, change: impl FnOnce(String) -> String) {
        let events = input.with_extension("atmos.metadata");
        let text = std::fs::read_to_string(&events).unwrap();
        std::fs::write(&events, change(text)).unwrap();
    }

    /// With the time the metadata is ahead by, as they are and folded.
    #[test]
    fn an_event_past_what_the_clock_counts_is_refused() {
        let lead = u64::from(hz_ac4::METADATA_LEAD);
        for objects in [2, 10] {
            for (at, ramp, taken) in [
                (u64::MAX, 0, false),
                (u64::MAX, 512, false),
                (u64::MAX - lead + 1, 0, false),
                (u64::MAX - lead - 511, 512, false),
                (u64::MAX - lead - 512, 512, true),
            ] {
                let dir = fixtures::scratch("ac4", "late");
                let input = fixtures::master_of_objects(&dir, 3000, objects);
                change_events(&input, |text| {
                    format!(
                        "{text}  - ID: 4\n    samplePos: {at}\n    pos: [0, 0, 0]\n    \
                         rampLength: {ramp}\n"
                    )
                });
                let done = encode(folded(input, dir.join("o.ac4")), false);
                assert_eq!(done.is_ok(), taken, "{at}, a ramp of {ramp}");
                assert_eq!(dir.join("o.ac4").exists(), taken);
                if let Err(said) = done {
                    assert!(said.contains(&format!("sample {at} that ends")), "{said}");
                }
            }
        }
    }

    /// Screen factors, and zones without a snap, as they are and folded: ten
    /// objects that differ in nothing else are of one class, not of ten.
    #[test]
    fn what_is_left_out_of_the_stream_changes_nothing_in_it() {
        let dir = fixtures::scratch("ac4", "left-out");
        for objects in [2, 10] {
            // Between two moves, where nothing else happens.
            let coded = [false, true].map(|factors| {
                let input = fixtures::master_of_objects(&dir, 9000, objects);
                change_events(&input, |mut text| {
                    for k in 0..objects {
                        let next = format!("  - ID: {}\n    samplePos: 4000\n", 4 + k);
                        let mut event = next.replace("4000", "3700");
                        if factors {
                            let screen = (k % 8 + 1) as f64 / 8.0;
                            let depth = (k / 8 + 1) as f64 / 4.0;
                            let zones = ["no back", "no sides", "screen only"][k % 3];
                            event += &format!(
                                "    screenFactor: {screen}\n    depthFactor: {depth}\n    \
                                 zones: {zones}\n"
                            );
                        }
                        assert!(text.contains(&next));
                        text = text.replace(&next, &(event + &next));
                    }
                    text
                });
                encode(folded(input, dir.join("o.ac4")), false).unwrap()
            });
            assert!(coded[0] == coded[1], "{objects} objects");
        }
    }

    /// Of the audio, that is, whatever the metadata has for a rate.
    #[test]
    fn events_are_at_samples_of_the_audio() {
        let dir = fixtures::scratch("ac4", "rates");
        let input = fixtures::master_of_objects(&dir, 9000, 2);
        let as_declared = encode(config(input.clone(), dir.join("o.ac4")), false).unwrap();
        change_events(&input, |text| {
            text.replace("sampleRate: 48000", "sampleRate: 96000")
        });
        let otherwise = encode(config(input, dir.join("o.ac4")), false).unwrap();
        assert!(otherwise == as_declared);
    }

    /// A master of more elements than so few objects, which no fold makes, leaves
    /// what is there as it was; one that has no more is coded.
    #[cfg(unix)]
    #[test]
    fn a_fold_into_one_or_two_objects_is_refused_before_anything_is_written() {
        let dir = fixtures::scratch("ac4", "few");
        let out = dir.join("o.ac4");
        for elements in 1..=4 {
            let input = fixtures::master_of_objects(&dir, 3000, elements);
            for (objects, signals) in [(1, None), (2, None), (3, None), (2, Some(5))] {
                std::fs::write(&out, "earlier").unwrap();
                let config = Config {
                    objects: Some(objects),
                    signals,
                    ..config(input.clone(), out.clone())
                };
                let done = encode(config, false);
                let what = format!("{elements} into {objects}");
                assert_eq!(done.is_ok(), elements <= objects || objects == 3, "{what}");
                if let Err(said) = done {
                    assert!(said.contains("no fewer than 3"), "{said}");
                    assert_eq!(std::fs::read(&out).unwrap(), b"earlier", "{what}");
                }
            }
        }
    }

    /// The level measured is what is stated, and the sound is that of a stream that
    /// states another.
    #[test]
    fn a_level_that_is_not_given_is_measured() {
        let dir = fixtures::scratch("ac4", "measured");
        for objects in [2, 11] {
            let input = fixtures::master_of_objects(&dir, 48_000, objects);
            let coded = |dialnorm| {
                let config = Config {
                    dialnorm,
                    ..config(input.clone(), dir.join("o.ac4"))
                };
                encode(config, true).unwrap()
            };
            let source = Source::open(&input, None).unwrap();
            let parts = parts_of(&input, &source).unwrap();
            let lfe = parts.iter().find_map(|part| match part {
                Part::Lfe { channel } => Some(*channel),
                _ => None,
            });
            let measure =
                level::Measure::new(&Master::new(source, Vec::new(), 48_000), &parts, lfe);
            let level = measure.unwrap().run(|_| Ok(())).unwrap();
            assert!((-30.0..-5.0).contains(&level.stated()), "{level:?}");
            let (measured, floor) = (coded(None), coded(Some(FLOOR_LEVEL)));
            let said = |stream: &[u8]| -> Vec<Vec<u8>> {
                frames(stream).into_iter().map(<[u8]>::to_vec).collect()
            };
            let (measured, floor) = (said(&measured), said(&floor));
            assert_eq!(measured.len(), floor.len());
            for (one, other) in measured.iter().zip(&floor) {
                // `dialnorm_bits`, over a byte's end or not.
                let differ: Vec<usize> = (0..one.len()).filter(|&n| one[n] != other[n]).collect();
                assert_eq!(one.len(), other.len());
                assert!((1..=2).contains(&differ.len()), "{differ:?}");
            }
            // With a fold, what is as good as silent in it goes by the level asked for.
            if objects == 2 {
                assert!(measured == said(&coded(Some(level.stated()))));
            }
        }
    }

    #[cfg(not(unix))]
    #[test]
    fn an_output_that_is_there_is_refused_and_left_as_it_is() {
        let dir = fixtures::scratch("ac4", "there");
        let input = fixtures::master_of_objects(&dir, 3000, 2);
        let out = dir.join("o.ac4");
        std::fs::write(&out, "earlier").unwrap();
        let said = encode_on(config(input, out.clone()), true, MOST_WAITING).unwrap_err();
        assert!(
            said.to_string().contains("remove it or name another"),
            "{said}"
        );
        assert_eq!(std::fs::read(&out).unwrap(), b"earlier");
    }

    /// A master of so many objects, each rendering as no other does from sample
    /// `at` on.
    fn master_of_classes(dir: &Path, samples: usize, objects: usize, at: usize) -> PathBuf {
        let input = fixtures::master_of_objects(dir, samples, objects);
        change_events(&input, |text| {
            let (mut id, mut sample) = (0, 0);
            let lines = text.lines().map(|line| {
                let (key, value) = line.split_once(": ").unwrap_or((line, ""));
                match key.trim_start() {
                    "- ID" => id = value.parse().unwrap(),
                    "samplePos" => sample = value.parse().unwrap(),
                    _ => {}
                }
                // The first object is numbered from past the LFE.
                let other = (id > 3 && sample >= at).then(|| {
                    let k = id - 4;
                    let zones = ["all", "no back", "no sides"][(k / 2 + 2) % 3];
                    match key.trim_start() {
                        "snap" => Some((k > 1).to_string()),
                        "elevation" => Some((k % 2 == 0).to_string()),
                        "zones" if k > 1 => Some(zones.to_string()),
                        _ => None,
                    }
                });
                let value = other.flatten().unwrap_or(value.to_string());
                match line.contains(": ") {
                    true => format!("{key}: {value}\n"),
                    false => format!("{line}\n"),
                }
            });
            lines.collect()
        });
        input
    }

    /// Whether there are too many classes from the start or from a later block
    /// on, what was there is kept, and nothing is left beside it.
    #[cfg(unix)]
    #[test]
    fn a_fold_that_fails_leaves_the_output_as_it_was() {
        for (elements, objects, signals, name) in [(4, 3, None, "o.ac4"), (7, 6, Some(5), "o.mp4")]
        {
            for at in [0, 20_000] {
                let dir = fixtures::scratch("ac4", "fold-fails");
                let input = master_of_classes(&dir, 30_000, elements, at);
                let out = dir.join(name);
                let files = || std::fs::read_dir(&dir).unwrap().count();
                let before = files();
                let coded = |objects| {
                    let config = Config {
                        objects: Some(objects),
                        signals,
                        ..config(input.clone(), out.clone())
                    };
                    encode(config, true)
                };
                let said = coded(objects).unwrap_err();
                assert!(said.contains("classes"), "{said}");
                assert_eq!(files(), before, "none where there was none");
                std::fs::write(&out, "earlier").unwrap();
                coded(objects).unwrap_err();
                assert_eq!(std::fs::read(&out).unwrap(), b"earlier");
                assert_eq!(files(), before + 1);
                // One that can be made replaces it.
                assert!(coded(elements).unwrap().len() > 1000);
                assert_eq!(files(), before + 1);
            }
        }
    }

    /// What a master has from the last sample coded on is not folded, though a
    /// block of it goes past that.
    #[test]
    fn a_fold_ends_with_what_is_coded() {
        for (elements, objects, signals) in [(4, 3, None), (7, 6, Some(5))] {
            let dir = fixtures::scratch("ac4", "fold-ends");
            let input = master_of_classes(&dir, 20_000, elements, 12_000);
            let coded = |frames| {
                let config = Config {
                    objects: Some(objects),
                    signals,
                    frames: Some(frames),
                    ..config(input.clone(), dir.join("o.ac4"))
                };
                encode(config, true)
            };
            for frames in [11_000, 11_500, 12_000] {
                coded(frames).unwrap();
            }
            assert!(coded(12_001).unwrap_err().contains("classes"));
        }
    }

    /// Nor does where its objects are after that change anything: the same up to
    /// there is the same stream, folded once, twice, or only into the signals.
    #[test]
    fn a_fold_is_of_what_comes_before_the_last_sample_coded() {
        let dir = fixtures::scratch("ac4", "fold-after");
        for (objects, signals) in [(Some(9), None), (Some(8), Some(5)), (None, Some(5))] {
            let coded = |samples, frames, change: &dyn Fn(String) -> String| {
                let input = fixtures::master_of_objects(&dir, samples, 10);
                change_events(&input, change);
                let config = Config {
                    objects,
                    signals,
                    frames: Some(frames),
                    ..config(input, dir.join("o.ac4"))
                };
                encode(config, true).unwrap()
            };
            let shape = format!("{objects:?} objects, {signals:?} signals");
            // An update after the last sample.
            let moved = |text: String| {
                let mut after = false;
                let lines = text.lines().map(|line| {
                    if let Some(at) = line.trim_start().strip_prefix("samplePos: ") {
                        after = at.parse::<u32>().unwrap() >= 8000;
                    }
                    match after && line.trim_start().starts_with("pos: ") {
                        true => "    pos: [0.5, -0.5, 0.25]\n".to_string(),
                        false => format!("{line}\n"),
                    }
                });
                lines.collect()
            };
            assert!(
                coded(20_000, 7800, &|text| text) == coded(20_000, 7800, &moved),
                "{shape}"
            );
            // Ramps that go on after it, along one line and at one speed.
            let ramp = |length: u32, x: f64| {
                coded(7999, 7513, &move |text| {
                    format!(
                        "{text}  - ID: 4\n    samplePos: 7300\n    pos: [0.5, 0.5, 0.5]\n    \
                         rampLength: 0\n  - ID: 4\n    samplePos: 7385\n    \
                         pos: [{x}, 0.5, 0.5]\n    rampLength: {length}\n"
                    )
                })
            };
            let short = ramp(256, 0.0);
            assert!(short == ramp(512, -0.5), "{shape}");
            assert!(
                short != ramp(256, -0.5),
                "{shape}: another before it is not"
            );
        }
    }

    #[test]
    fn an_object_stays_where_it_is_at_the_last_sample() {
        let event = |sample_pos, x, gain, ramp_samples| Keyframe {
            sample_pos,
            position: [x, 0.0, 0.0],
            gain,
            ramp_samples,
            spread: 1.0 - x,
            ..Keyframe::default()
        };
        let whole = vec![
            event(0, 0.0, 1.0, 0),
            event(100, 1.0, 0.0, 100),
            event(180, 0.5, 0.5, 50),
        ];
        let path = Trajectory::new(&whole);
        for end in [1, 100, 101, 150, 200, 230, 231, 1000] {
            let mut kept = whole.clone();
            until(&mut kept, end);
            let kept = Trajectory::new(&kept);
            for t in 0..1200 {
                let (is, was) = (
                    kept.segment(t, &mut 0).at(t),
                    path.segment(t.min(end - 1), &mut 0).at(t.min(end - 1)),
                );
                let off = (is.position[0] - was.position[0]).abs()
                    + (is.gain - was.gain).abs()
                    + (is.spread - was.spread).abs();
                assert!(off < 1e-12, "until {end}, at {t}: {is:?}, not {was:?}");
            }
        }
    }

    #[test]
    fn an_object_is_somewhere_before_its_first_update() {
        let event = |sample_pos| Keyframe {
            sample_pos,
            ..Keyframe::default()
        };
        let until = |events: &[u64], end| -> Vec<u64> {
            let mut events = events.iter().map(|&at| event(at)).collect();
            super::until(&mut events, end);
            events.iter().map(|k| k.sample_pos).collect()
        };
        assert_eq!(until(&[0, 9, 10, 11], 10), [0, 9]);
        assert_eq!(until(&[30, 20], 10), [20]);
        assert_eq!(until(&[], 10), [0; 0]);
    }

    /// Where it has come to in a ramp, as its place is; its importance has no ramp.
    #[test]
    fn what_an_object_is_weighed_by_follows_its_size() {
        let event = |sample_pos, spread, importance| Keyframe {
            sample_pos,
            spread,
            importance,
            ramp_samples: 100,
            ..Keyframe::default()
        };
        let mut weights = Weights::new(vec![event(0, 0.0, 1.0), event(100, 1.0, 0.5)], u64::MAX);
        let said = [0, 99, 100, 125, 150, 200, 900].map(|at| weights.at(at));
        let expected = [
            (0.0, 1.0),
            (0.0, 1.0),
            (0.0, 0.5),
            (0.25, 0.5),
            (0.5, 0.5),
            (1.0, 0.5),
            (1.0, 0.5),
        ];
        assert_eq!(said, expected);
        assert_eq!(Weights::new(Vec::new(), u64::MAX).at(5), (0.0, 1.0));
    }

    /// Of full scale, whatever the mix was held under.
    #[test]
    fn a_peak_is_told_of_full_scale() {
        for ceiling in [1.0, f64::from(INPUT_LIMIT)] {
            let mut limiter = Limiter::new();
            limiter.apply(&mut [vec![0.0, -1.5, 0.5]], ceiling);
            let said = headroom(&limiter, ceiling);
            assert!(said.contains("peaking at 1.50 of full scale"), "{said}");
        }
    }

    #[test]
    fn what_the_encoder_clips_is_not_said_to_be_as_it_was() {
        assert_eq!(over_full_scale(1.0), None);
        for whole in [1.5, INPUT_LIMIT] {
            let said = over_full_scale(whole).unwrap();
            assert!(said.contains("coded as it is"), "{said}");
        }
        for clipped in [12.5, f32::INFINITY] {
            let said = over_full_scale(clipped).unwrap();
            assert!(said.contains("it is clipped at 8,"), "{said}");
            assert!(!said.contains("as it is"), "{said}");
        }
    }

    /// An error and no crash, from every input that states its rate.
    #[test]
    fn a_master_at_no_rate_is_refused() {
        let dir = fixtures::scratch("ac4", "no-rate");
        let refused = |input: &Path, mono: Option<PathBuf>| {
            let mut config = config(input.to_path_buf(), dir.join("o.ac4"));
            config.mono_prefix = mono;
            let said = encode(config, false).unwrap_err();
            assert!(said.contains("sample rate"), "{said}");
            assert!(!dir.join("o.ac4").exists());
        };
        for rate in [0.0, f64::NAN] {
            let input = fixtures::master_of_objects(&dir, 3000, 2);
            let bw64 = dir.join("m.wav");
            crate::convert::run(&input, &bw64, 0, false).unwrap();
            patch(&input.with_extension("atmos.audio"), b"desc", |at| {
                at.copy_from_slice(&rate.to_be_bytes())
            });
            refused(&input, None);
            let said = crate::convert::run(&input, &dir.join("again.wav"), 0, false).unwrap_err();
            assert!(said.to_string().contains("sample rate"), "{said}");

            if rate == 0.0 {
                patch(&bw64, b"fmt ", |at| at[..4].fill(0));
                refused(&bw64, None);
                let prefix = dir.join("mono");
                for n in 0..3 {
                    let path = hz_io::container::mono::MonoSet::path(&prefix, n);
                    let format = WavFormat::plain(PcmFormat::wav(48_000.0, 1, 24));
                    let mut writer = WavWriter::create(&path, RiffKind::Riff, format).unwrap();
                    writer.write_frames(&[0; 3000]).unwrap();
                    writer.finish().unwrap();
                    patch(&path, b"fmt ", |at| at[..4].fill(0));
                }
                refused(&input, Some(prefix));
            }
        }
    }

    /// Change the sample rate of the file at `path`, which its chunk `id`
    /// states 12 bytes in: a CAF's `desc` past its size of eight bytes, a
    /// WAVE's `fmt ` past its size of four, its tag and its channel count.
    fn patch(path: &Path, id: &[u8; 4], change: impl FnOnce(&mut [u8])) {
        let mut bytes = std::fs::read(path).unwrap();
        let at = bytes.windows(4).position(|w| w == id).unwrap() + 12;
        change(&mut bytes[at..at + 8]);
        std::fs::write(path, bytes).unwrap();
    }

    /// A BW64 file of the master `input`, its description as `edit` leaves it.
    fn bw64_of(input: &Path, name: &str, edit: impl Fn(&str) -> String) -> PathBuf {
        let written = |_: &mut Chna, adm: &mut AudioFormatExtended| edit(&xml::to_xml(adm));
        fixtures::bw64_written(&converted(input), name, written, as_it_is)
    }

    /// The same by the description's model, and with the sample `n` of a channel as
    /// `sound(n, channel, sample)` has it.
    fn bw64_with(
        input: &Path,
        name: &str,
        edit: impl Fn(&mut AudioFormatExtended),
        sound: impl Fn(u64, usize, i32) -> i32,
    ) -> PathBuf {
        fixtures::bw64_with(&converted(input), name, edit, sound)
    }

    /// The master `input` as a BW64 file.
    fn converted(input: &Path) -> PathBuf {
        let converted = input.with_file_name("converted.wav");
        crate::convert::run(input, &converted, 0, false).unwrap();
        converted
    }

    /// As they are and folded, a BW64 object's gain is in its unit, and one
    /// whose height is left out is on the floor, not silent.
    #[test]
    fn a_bw64_object_is_coded_from_what_its_blocks_state() {
        let dir = fixtures::scratch("ac4", "bw64-blocks");
        for objects in [2, 10] {
            let input = fixtures::master_of_objects(&dir, 9000, objects);
            // On the floor throughout, so that a height of 0 is left to say.
            change_events(&input, |text| {
                let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
                for line in &mut lines {
                    if line.trim_start().starts_with("pos:") {
                        let (place, _) = line.rsplit_once(',').unwrap();
                        *line = format!("{place}, 0]");
                    }
                }
                lines.join("\n") + "\n"
            });
            let coded = |from: &str, to: &str| {
                let bw64 = bw64_of(&input, "edited.wav", |text| {
                    assert!(text.contains(from), "{from}");
                    text.replace(from, to)
                });
                encode(folded(bw64, dir.join("o.ac4")), false)
            };
            let gain = "<gain>1</gain>";
            let unity = coded(gain, gain).unwrap();
            let silent = coded(gain, "<gain>0</gain>").unwrap();
            assert!(unity != silent);
            let decibels = |db: &str| format!("<gain gainUnit=\"dB\">{db}</gain>");
            assert!(coded(gain, &decibels("0")).unwrap() == unity);
            assert!(coded(gain, &decibels("-inf")).unwrap() == silent);
            let said = coded(gain, "<gain gainUnit=\"B\">0</gain>").unwrap_err();
            assert!(said.contains("gainUnit"), "{said}");

            let height = "<position coordinate=\"Z\">0</position>";
            assert!(coded(height, "").unwrap() == unity);
            let said = coded("coordinate=\"Y\"", "coordinate=\"Z\"").unwrap_err();
            assert!(said.contains("needs X and Y"), "{said}");
            let said = coded("coordinate=\"Y\"", "coordinate=\"other\"").unwrap_err();
            assert!(said.contains("coordinate `other`"), "{said}");
        }
    }

    /// The ways there are from so many elements to a stream: each a signal, folded
    /// into nine, made from fewer signals, and both.
    const WAYS: [(usize, Option<usize>); 4] = [(3, None), (12, Some(9)), (12, None), (17, None)];

    /// What is coded of a master: its samples, be they the signals' or the LFE's or
    /// the objects', and the updates.
    #[derive(PartialEq)]
    struct Made(Vec<Vec<f32>>, Vec<Update>);

    fn made(input: &Path, objects: Option<usize>, signals: Option<usize>) -> Result<Made> {
        made_until(input, objects, signals, u64::MAX)
    }

    /// That of an encode of the first `frames` of it.
    fn made_until(
        input: &Path,
        objects: Option<usize>,
        signals: Option<usize>,
        frames: u64,
    ) -> Result<Made> {
        let mut made = Made(Vec::new(), Vec::new());
        for block in blocks(input, objects, signals, frames)? {
            made.0.extend(block.signals);
            made.0.extend(block.lfe);
            made.0.extend(block.objects);
            made.1.extend(block.updates);
            made.1.extend(block.downmix_updates);
        }
        Ok(made)
    }

    /// The same, frame by frame.
    fn blocks(
        input: &Path,
        objects: Option<usize>,
        signals: Option<usize>,
        frames: u64,
    ) -> Result<Vec<Block>> {
        Ok(run_of(input, objects, signals, frames)?.0)
    }

    /// And what made them.
    fn run_of(
        input: &Path,
        objects: Option<usize>,
        signals: Option<usize>,
        frames: u64,
    ) -> Result<(Vec<Block>, Feed)> {
        let source = Source::open_with_feed_gains(input, None)?;
        let (mut lfe, mut elements) = (None, Vec::new());
        for part in parts_of(input, &source)? {
            match part {
                Part::Lfe { channel } => lfe = Some(channel),
                element => elements.push(element),
            }
        }
        let total = source.frames().min(frames);
        let feeds = feeds_of(input, &source)?;
        let shape = shape_of(elements.len(), objects, signals, None).unwrap();
        let folds = elements.len() > shape.1;
        let weighing = folds.then(|| Weighing::of(&elements, &source, total));
        let mut programme = Programme {
            master: Master::new(source, feeds, total),
            lfe,
            feed: Feed::new(
                elements,
                lfe.is_some(),
                shape,
                FLOOR_LEVEL,
                weighing.as_ref(),
                input,
            )?,
            frames: 0,
        };
        let frames = (total + OUTPUT_DELAY as u64).div_ceil(FRAME as u64);
        let blocks = (0..frames).map(|_| programme.run(Block::default()));
        Ok((blocks.collect::<Result<_>>()?, programme.feed))
    }

    /// What is told of a fold is of the blocks that have some of the master in them, and
    /// not of the silence before and after.
    #[test]
    fn a_fold_tells_of_the_programme_only() {
        let dir = fixtures::scratch("ac4", "told");
        let input = fixtures::master_of_objects(&dir, 9000, 17);
        // All loud enough to be held down, which goes on for longer than a block.
        change_events(&input, |text| text.replace("gain: 0\n", "gain: 24\n"));
        let told = |objects, signals, frames| {
            let mixers = match run_of(&input, objects, signals, frames).unwrap().1 {
                Feed::Folded(folded) => vec![folded.folder.mixer],
                Feed::Refolded(refolded) => refolded.into_mixers(),
                Feed::Direct(_) => unreachable!("17 in fewer"),
            };
            let of = |mixer: Mixer| (mixer.cost.blocks, mixer.limiter.unwrap().limited);
            mixers.into_iter().map(of).collect::<Vec<_>>()
        };
        for (frames, blocks) in [(1, 1), (2048, 1), (2049, 2), (9000, 5)] {
            assert_eq!(told(Some(9), None, frames)[0].0, blocks, "{frames}");
        }
        assert_eq!(told(Some(9), None, 9000)[0].1, 5);
        // The blocks begin 3073 samples before the master: its first 1023 are in one.
        for (frames, blocks) in [(1, 1), (1023, 1), (1024, 2), (9000, 5)] {
            let of_both = told(None, Some(9), frames);
            assert_eq!([of_both[0].0, of_both[1].0], [blocks; 2], "{frames}");
        }
        assert_eq!(told(None, Some(9), 9000)[0].1, 5);
    }

    fn at(sample: u64) -> Option<Time> {
        Some(Time::at_sample(sample, SAMPLE_RATE))
    }

    fn as_it_is(_: u64, _: usize, sample: i32) -> i32 {
        sample
    }

    /// An object that starts late and stops early is one whose blocks are as much
    /// later, and that is silent before and after.
    #[test]
    fn a_bw64_object_sounds_when_it_says() {
        let dir = fixtures::scratch("ac4", "bw64-span");
        const START: u64 = 3001;
        const END: u64 = START + 9007;
        // Behind the LFE, on the channel of the same number.
        const OBJECT: usize = 2;
        for (elements, objects) in WAYS {
            let input = fixtures::master_of_objects(&dir, 16_000, elements);
            let stated = |start, duration| {
                let edit = move |adm: &mut AudioFormatExtended| {
                    let object = &mut adm.objects[OBJECT];
                    (object.start, object.duration) = (start, duration);
                };
                let input = bw64_with(&input, "span.wav", edit, as_it_is);
                made(&input, objects, None).unwrap()
            };
            let later = |adm: &mut AudioFormatExtended| {
                for block in &mut adm.channel_formats[OBJECT].blocks {
                    block.rtime = at(START + block.rtime.unwrap().to_samples(SAMPLE_RATE));
                }
            };
            let same = |edit: &dyn Fn(&mut AudioFormatExtended), from: u64, to: u64| {
                let heard = |n, channel, sample| match channel != OBJECT || (from..to).contains(&n)
                {
                    true => sample,
                    false => 0,
                };
                let input = bw64_with(&input, "same.wav", edit, heard);
                made(&input, objects, None).unwrap()
            };
            let whole = stated(at(0), at(16_000));
            assert!(whole == stated(None, None), "{elements}: it says nothing");
            let span = stated(at(START), at(END - START));
            assert!(span != whole);
            assert!(span == same(&later, START, END), "{elements}: a part");
            let from = stated(at(START), None);
            assert!(from == same(&later, START, u64::MAX), "{elements}: the end");
            let to = stated(None, at(END));
            assert!(to == same(&|_| (), 0, END), "{elements}: the start");
        }
    }

    /// Two objects of one track have one sound, which a stream has once: where they
    /// do not sound together, that of one would be lost.
    #[test]
    fn a_bw64_track_of_objects_at_different_times_is_refused() {
        let dir = fixtures::scratch("ac4", "bw64-shared");
        let input = fixtures::master_of_objects(&dir, 3000, 2);
        let shared_as = |of: TypeDefinition, start, durations: [Option<Time>; 2]| {
            let edit = move |adm: &mut AudioFormatExtended| {
                let mut again = adm.objects[1].clone();
                again.id = "AO_1fff".into();
                again.start = at(start);
                [adm.objects[1].duration, again.duration] = durations;
                adm.objects.push(again);
                adm.channel_formats[1].type_definition = of;
            };
            let bw64 = bw64_with(&input, "shared.wav", edit, as_it_is);
            encode(config(bw64, dir.join("o.ac4")), false)
        };
        let shared = |start, durations| shared_as(TypeDefinition::Objects, start, durations);
        shared(0, [None, None]).unwrap();
        for (start, durations) in [(1000, [None, None]), (0, [None, at(2000)])] {
            let said = shared(start, durations).unwrap_err();
            assert!(said.contains("track 2 is shared"), "{said}");
        }
        // To the end of the file, however that is said.
        shared(0, [None, at(3000)]).unwrap();
        shared(0, [at(3000), at(4000)]).unwrap();
        // One that is left out is no reason to refuse the others.
        shared_as(TypeDefinition::HigherOrderAmbisonics, 1000, [None, None]).unwrap();
    }

    /// What the samples of the master are, at any depth, and where its objects are:
    /// each its own, in the master's order, and its gain from its sample on.
    #[test]
    fn a_master_goes_to_the_encoder_as_it_is() {
        let dir = fixtures::scratch("ac4", "as-it-is");
        const FROM: usize = 3001;
        let input = fixtures::master_on(&dir, 5000, &[("LFE", 3), ("L", 0)], 4);
        let quieter = |adm: &mut AudioFormatExtended| {
            let blocks = &mut adm.channel_formats[3].blocks;
            let first = AudioBlockFormat {
                jump_position: Some(hz_io::adm::model::JumpPosition {
                    flag: true,
                    interpolation_length: None,
                }),
                ..blocks[0].clone()
            };
            let (rtime, gain) = (at(FROM as u64), Some(0.5));
            let then = AudioBlockFormat {
                rtime,
                gain,
                ..first.clone()
            };
            *blocks = vec![first, then];
        };
        let plain = WavFormat::plain(PcmFormat::wav(48_000.0, 6, 24));
        for bits in [16, 24, 32] {
            let mut format = plain;
            format.pcm.bits_per_channel = bits;
            let deep = |sample: i32| match bits {
                16 => sample >> 8,
                24 => sample,
                _ => sample << 8,
            };
            let written = |_: &mut Chna, adm: &mut AudioFormatExtended| {
                quieter(adm);
                xml::to_xml(adm)
            };
            let sound = |_, _, sample| deep(sample);
            let bw64 = fixtures::bw64_as(&converted(&input), "deep.wav", format, written, sound);
            let Made(signals, updates) = made(&bw64, None, None).unwrap();
            // The bed channel, the objects, and the LFE after them.
            for (k, channel) in [1, 2, 3, 4, 5, 0].into_iter().enumerate() {
                let signal = signals.iter().skip(k).step_by(6).flatten();
                for (n, &is) in signal.enumerate() {
                    let gain = match (n, channel) {
                        (5000.., _) => 0.0,
                        (FROM.., 3) => 0.5,
                        _ => 1.0,
                    };
                    let was = f64::from(deep(tone(channel, n).round() as i32))
                        / 2f64.powi(bits as i32 - 1);
                    assert!(
                        (f64::from(is) - was * gain).abs() < 1e-7,
                        "{bits}, {k}, {n}"
                    );
                }
            }
            let places: Vec<[f64; 3]> = updates[0]
                .objects
                .iter()
                .map(|object| object.position)
                .collect();
            // In front on the left, and then the four from the front on, each the other way.
            let round = [[0.5, 0.0], [0.0, 0.5], [0.5, 1.0], [1.0, 0.5]];
            let expected = [[0.0, 0.0]].into_iter().chain(round);
            for (is, [x, y]) in places.iter().zip(expected) {
                let off = (is[0] - x).abs() + (is[1] - y).abs();
                assert!(off < 1e-3, "{places:?}");
            }
            assert_eq!(places.len(), 5);
        }
    }

    /// The sound of a channel of the fixtures, before it is rounded.
    fn tone(channel: usize, n: usize) -> f64 {
        let turns = 110.0 * (channel + 1) as f64 * 1.37 * n as f64 / 48_000.0;
        (turns * std::f64::consts::TAU).sin() * f64::from(1 << 20)
    }

    /// Objects that are made from fewer signals go to the encoder as they are in the
    /// master, sample for sample, and the LFE too.
    #[test]
    fn objects_from_fewer_signals_are_those_of_the_master() {
        let dir = fixtures::scratch("ac4", "fitted-samples");
        const FROM: usize = 3001;
        let input = fixtures::master_of_objects(&dir, 9000, 12);
        // The gain of the one on channel 3 halves at a sample.
        let halved = |adm: &mut AudioFormatExtended| {
            let blocks = &mut adm.channel_formats[3].blocks;
            let first = AudioBlockFormat {
                jump_position: Some(hz_io::adm::model::JumpPosition {
                    flag: true,
                    interpolation_length: None,
                }),
                ..blocks[0].clone()
            };
            let then = AudioBlockFormat {
                rtime: at(FROM as u64),
                gain: Some(0.5),
                ..first.clone()
            };
            *blocks = vec![first, then];
        };
        let bw64 = bw64_with(&input, "halved.wav", halved, as_it_is);
        let Made(made, _) = made(&bw64, None, Some(7)).unwrap();
        // Of each frame seven signals, the LFE and the objects.
        for channel in 0..13 {
            let sound = made.iter().skip(7 + channel).step_by(20).flatten();
            for (n, &is) in sound.enumerate() {
                let gain = match (n, channel) {
                    (9000.., _) => 0.0,
                    (FROM.., 3) => 0.5,
                    _ => 1.0,
                };
                let was = tone(channel, n).round() / f64::from(1 << 23) * gain;
                assert!((f64::from(is) - was).abs() < 1e-7, "{channel}, {n}");
            }
        }
    }

    /// What sounds is where it is said to be, in the objects and in the signals.
    #[test]
    fn what_is_folded_is_where_it_was() {
        let dir = fixtures::scratch("ac4", "fitted-places");
        for (elements, objects, signals) in [(12, 12, 7), (17, 15, 9), (12, 9, 9)] {
            let input = fixtures::master_of_objects(&dir, 9000, elements);
            for of in [1, 4, elements - 1] {
                let still = |adm: &mut AudioFormatExtended| {
                    for channel in &mut adm.channel_formats {
                        channel.blocks.truncate(1);
                    }
                };
                let alone = |_, channel, sample| if channel == of { sample } else { 0 };
                let bw64 = bw64_with(&input, "alone.wav", still, alone);
                let Made(sounds, updates) = made(&bw64, Some(objects), Some(signals)).unwrap();
                let turn = (of - 1) as f64 / elements as f64 * std::f64::consts::TAU;
                let way = if of % 2 == 1 { 1.0 } else { -1.0 };
                let place = [0.5 + 0.5 * way * turn.sin(), 0.5 - 0.5 * turn.cos()];
                let loudest = |sounds: &[Vec<f32>]| {
                    let energy = |s: &Vec<f32>| s.iter().map(|x| x * x).sum::<f32>();
                    let all: Vec<f32> = sounds.iter().map(energy).collect();
                    (0..all.len())
                        .max_by(|&a, &b| all[a].total_cmp(&all[b]))
                        .unwrap()
                };
                let near = |update: &Update, n: usize, what| {
                    let [x, y, _] = update.objects[n].position;
                    let off = (x - place[0]).abs().max((y - place[1]).abs());
                    assert!(off < 0.02, "{what} of {elements}, {of}: {off}");
                };
                // Of the first frame, the signals and the objects if they are others.
                let rebuilt = signals < objects;
                near(
                    &updates[usize::from(rebuilt)],
                    loudest(&sounds[..signals]),
                    "signals",
                );
                if rebuilt {
                    let objects = &sounds[signals + 1..][..objects];
                    near(&updates[0], loudest(objects), "objects");
                }
            }
        }
    }

    /// The sounds of a frame and what is said of where they are.
    type Kind = (Vec<Vec<f32>>, Vec<Update>);

    /// Where and how loud a folded object is, it is at the same samples as in the
    /// master, in the objects and in the signals, and the LFE is as it was.
    #[test]
    fn what_is_folded_is_when_it_was() {
        let dir = fixtures::scratch("ac4", "fitted-times");
        const SAMPLES: usize = 24_000;
        // It climbs from one to the other, and has stopped at the third.
        const CLIMB: [usize; 3] = [1001, 19_001, 21_003];
        for (elements, objects, signals) in [(12, 9, 9), (17, 15, 9), (12, 12, 7)] {
            let input = fixtures::master_of_objects(&dir, SAMPLES, elements);
            for id in (4..).take(elements) {
                say_of(&input, id, &["samplePos: 0; gain: -inf; pos: [-1, 1, 0]"]);
            }
            let [from, to, end] = CLIMB;
            let at_first = "samplePos: 0; gain: 0; pos: [0.5, -0.2, 0]; rampLength: 0";
            let ramp = to - from;
            let climbs = format!("samplePos: {from}; pos: [0.5, -0.2, 1]; rampLength: {ramp}");
            let stops = format!("samplePos: {end}; gain: -inf; rampLength: 0");
            say_of(&input, 5, &[at_first, &climbs, &stops]);
            let blocks = blocks(&input, Some(objects), Some(signals), u64::MAX).unwrap();

            let case = format!("{elements} in {objects} of {signals}");
            let lfe = blocks.iter().flat_map(|block| block.lfe.as_ref().unwrap());
            for (n, &is) in lfe.enumerate() {
                let was = if n < SAMPLES { tone(0, n).round() } else { 0.0 };
                let off = (f64::from(is) - was / f64::from(1 << 23)).abs();
                assert!(off < 1e-7, "{case}: the LFE at {n}");
            }
            let objects_of = |block: &Block| (block.objects.clone(), block.updates.clone());
            let downmix_of = |block: &Block| (block.signals.clone(), block.downmix_updates.clone());
            let signals_of = |block: &Block| (block.signals.clone(), block.updates.clone());
            let kinds: &[fn(&Block) -> Kind] = match signals < objects {
                true => &[objects_of, downmix_of],
                false => &[signals_of],
            };
            for kind in kinds {
                let frames: Vec<Kind> = blocks.iter().map(kind).collect();
                let count = frames[0].0.len();
                let sound = |k: usize| frames.iter().flat_map(move |(sounds, _)| &sounds[k]);
                let last = (0..count).filter_map(|k| {
                    let heard = sound(k).enumerate().filter(|(_, x)| x.abs() > 1e-4);
                    heard.map(|(n, _)| n).last()
                });
                let last = last.max().unwrap();
                assert!((end - 8..end).contains(&last), "{case}: heard to {last}");
                let mut seen = 0;
                for (frame, (_, updates)) in frames.iter().enumerate() {
                    for update in updates {
                        // The sample of the master by which it is there.
                        let by = frame * FRAME + (update.at + update.ramp) as usize;
                        let by = by.saturating_sub(METADATA_LEAD as usize);
                        if !(from..=to).contains(&by) {
                            continue;
                        }
                        let energy = |k: usize| -> f32 {
                            sound(k).skip(by - 200).take(200).map(|x| x * x).sum()
                        };
                        let loudest = (0..count).max_by(|&a, &b| energy(a).total_cmp(&energy(b)));
                        let is = update.objects[loudest.unwrap()].position[2];
                        let was = (by - from) as f64 / ramp as f64;
                        assert!((is - was).abs() < 1e-3, "{case}: {is} at {by}, not {was}");
                        seen += 1;
                    }
                }
                assert!(seen >= 8, "{case}: {seen} places");
            }
        }
    }

    /// How a folded object is rendered is kept, on the clock its frames are on. A bed
    /// channel is as any object, and snaps to no speaker.
    #[test]
    fn what_is_folded_is_rendered_as_it_was() {
        let dir = fixtures::scratch("ac4", "fitted-modes");
        let lead = METADATA_LEAD % FRAME_LENGTH;
        for (objects, at) in [(15, 0), (9, lead)] {
            let snaps = |input: &Path| {
                let Made(_, updates) = made(input, Some(objects), None).unwrap();
                let of_objects = updates.iter().filter(|u| u.objects.len() == objects);
                let of_objects: Vec<&Update> = of_objects.collect();
                assert!(of_objects.iter().any(|update| update.ramp > 0));
                let ramps = of_objects.iter().filter(|update| update.ramp > 0);
                assert!(ramps.clone().all(|update| update.at == at));
                let snaps = of_objects.iter().flat_map(|update| &update.objects);
                snaps.map(|object| object.snap).collect::<Vec<_>>()
            };
            let input = fixtures::master_of_objects(&dir, 9000, 17);
            assert!(!snaps(&input).contains(&true));
            change_events(&input, |text| text.replace("snap: false", "snap: true"));
            assert!(!snaps(&input).contains(&false));
            let bed = fixtures::master_with(&dir, 9000, 9);
            assert!(!snaps(&bed).contains(&true));
        }
    }

    /// A signal renders as the objects in it do if they all do alike, for a whole block,
    /// and as any otherwise. What sounds is the same.
    #[test]
    fn a_signal_is_rendered_as_what_it_carries() {
        const SAMPLES: usize = 20_000;
        // A block begins at the first, and has the two others in it.
        const FIFTH: usize = 5 * FRAME - METADATA_LEAD as usize;
        const WITHIN: [usize; 2] = [7680, 8640];
        let plain = "snap: false; elevation: true; zones: all";
        let other = "snap: true; elevation: false; zones: no back";
        let dir = fixtures::scratch("ac4", "downmix-modes");
        for (elements, signals) in [(12, 5), (17, 7)] {
            let input = fixtures::master_of_objects(&dir, SAMPLES, elements);
            // Two at each place, so that no signal is without, by how each renders
            // from when.
            let of = |says: &dyn Fn(usize) -> Vec<(usize, &'static str)>| {
                for n in 0..elements {
                    let angle = (n / 2) as f64;
                    let place = format!("pos: [{:.3}, {:.3}, 0]", angle.cos(), angle.sin());
                    let event = |(at, says)| format!("samplePos: {at}; gain: 0; {place}; {says}");
                    let events: Vec<String> = says(n).into_iter().map(event).collect();
                    let events: Vec<&str> = events.iter().map(String::as_str).collect();
                    say_of(&input, 4 + n as u32, &events);
                }
                let blocks = blocks(&input, None, Some(signals), u64::MAX).unwrap();
                let sound = |b: &Block| (b.signals.clone(), b.objects.clone());
                let sounds: Vec<_> = blocks.iter().map(sound).collect();
                // Whether each says the other, at the end of its frame's block.
                let mut says = Vec::new();
                let mut last = Vec::new();
                for block in &blocks {
                    for object in block.downmix_updates.iter().flat_map(|u| &u.objects) {
                        let all = (object.snap, object.elevation, object.zones);
                        assert!(
                            [
                                (false, true, hz_ac4::oamd::Zones::All),
                                (true, false, hz_ac4::oamd::Zones::NoBack)
                            ]
                            .contains(&all)
                        );
                    }
                    if let Some(update) = block.downmix_updates.last() {
                        last = update.objects.iter().map(|object| object.snap).collect();
                    }
                    assert_eq!(last.len(), signals);
                    says.push(last.clone());
                }
                (sounds, says)
            };
            let case = format!("{elements} in {signals}");
            let (sounds, says) = of(&|_| vec![(0, plain)]);
            assert!(!says.concat().contains(&true), "{case}");
            // From the first block that the programme is in.
            let (same, says) = of(&|_| vec![(0, other)]);
            assert!(same == sounds, "{case}");
            assert!(!says[1..].concat().contains(&false), "{case}: {says:?}");
            // From the sample that a block begins at, or later in it: then both are heard.
            for (at, from) in [(FIFTH, 5), (WITHIN[0], 6)] {
                let (same, says) = of(&|_| vec![(0, plain), (at, other)]);
                assert!(same == sounds, "{case}");
                for (frame, says) in says.iter().enumerate() {
                    let is = frame >= from;
                    assert!(
                        says.iter().all(|&said| said == is),
                        "{case}, {frame}: {says:?}"
                    );
                }
            }
            // One that does not for a part of a block.
            let [off, on] = WITHIN;
            let (same, says) = of(&|n| match n {
                0 => vec![(0, other), (off, plain), (on, other)],
                _ => vec![(0, other)],
            });
            assert!(same == sounds, "{case}");
            for (frame, says) in says.iter().enumerate().skip(1) {
                assert_eq!(
                    says.contains(&false),
                    frame == 5,
                    "{case}, {frame}: {says:?}"
                );
            }
            // Where no fold keeps them apart before.
            if elements == 12 {
                let (same, says) = of(&|n| vec![(0, [plain, other][n % 2])]);
                assert!(same == sounds, "{case}");
                assert!(!says.concat().contains(&true), "{case}: {says:?}");
                // Those of three places of the six, side by side.
                let (same, says) = of(&|n| vec![(0, [plain, other][usize::from(n < 6)])]);
                assert!(same == sounds, "{case}");
                let says = says[1..].concat();
                assert!(says.contains(&true) && says.contains(&false), "{case}");
            }
        }
    }

    /// An object that goes from a signal to another is in both until the block's end.
    #[test]
    fn a_signal_is_rendered_as_what_leaves_it_too() {
        let dir = fixtures::scratch("ac4", "downmix-moves");
        for (elements, signals) in [(12, 7), (17, 7)] {
            let input = fixtures::master_of_objects(&dir, 30_000, elements);
            // Two at each place, which snap, but for one that goes across the room.
            for n in 0..elements {
                let angle = (n / 2) as f64;
                let place = format!("pos: [{:.3}, {:.3}, 0]", angle.cos(), angle.sin());
                let snap = n > 0;
                let first = format!("samplePos: 0; gain: 0; {place}; snap: {snap}");
                let goes = "samplePos: 15000; pos: [-1, -1, 0]; rampLength: 0";
                let says = [first.as_str(), goes];
                say_of(&input, 4 + n as u32, &says[..1 + usize::from(!snap)]);
            }
            let blocks = blocks(&input, None, Some(signals), u64::MAX).unwrap();
            let snaps = |block: &Block| {
                let update = block.downmix_updates.last()?;
                Some(update.objects.iter().map(|o| o.snap).collect::<Vec<_>>())
            };
            let mut says: Vec<Vec<bool>> = Vec::new();
            for block in &blocks[1..] {
                says.push(snaps(block).unwrap_or_else(|| says.last().unwrap().clone()));
            }
            let case = format!("{elements} in {signals}: {says:?}");
            let mut went = 0;
            for pair in says.windows(2) {
                let (was, is) = (&pair[0], &pair[1]);
                if was.iter().zip(is).any(|(&was, &is)| was && !is) {
                    went += 1;
                    assert!(was.iter().zip(is).all(|(&was, &is)| was || !is), "{case}");
                }
            }
            assert!(went > 0, "{case}");
        }
    }

    /// Objects that are folded are held to full scale, and signals to what is coded.
    #[test]
    fn a_fold_is_held_to_what_it_is_for() {
        let dir = fixtures::scratch("ac4", "ceilings");
        for elements in [12, 17] {
            let input = fixtures::master_of_objects(&dir, 9000, elements);
            change_events(&input, |text| text.replace("gain: 0\n", "gain: 24\n"));
            let Made(sounds, _) = made(&input, None, Some(5)).unwrap();
            let objects = elements.min(15);
            let peak = |from: usize, count: usize| {
                let frames = sounds.chunks(5 + 1 + objects);
                let sounds = frames.flat_map(|frame| &frame[from..][..count]).flatten();
                sounds.fold(0.0f32, |peak, x| peak.max(x.abs()))
            };
            let (signals, objects) = (peak(0, 5), peak(6, objects));
            assert!(signals > 1.5 && signals <= INPUT_LIMIT, "{signals}");
            assert_eq!(objects <= 1.0, elements == 17, "{objects}");
        }
    }

    #[test]
    fn what_is_asked_of_an_encode_is_in_it() {
        let dir = fixtures::scratch("ac4", "asked");
        let input = fixtures::master_of_objects(&dir, 9000, 2);
        let with = |change: &dyn Fn(&mut Config)| {
            let mut config = config(input.clone(), dir.join("o.ac4"));
            change(&mut config);
            encode(config, false).unwrap()
        };
        let whole = with(&|_| ());
        assert!(with(&|c| c.frames = Some(9001)) == whole);
        let part = with(&|c| c.frames = Some(3000));
        let cut = fixtures::bw64_with(
            &converted(&input),
            "cut.wav",
            |_| (),
            |n, _, sample| {
                if n < 3000 { sample } else { 0 }
            },
        );
        assert_eq!(frames(&part).len(), (3000 + OUTPUT_DELAY).div_ceil(FRAME));
        let cut = encode(config(cut, dir.join("o.ac4")), false).unwrap();
        assert!(frames(&part)[0] == frames(&cut)[0] && part.len() < cut.len());
        assert!(with(&|c| c.profile = Some(Profile::Speech)) != whole);

        let prefix = dir.join("mono");
        for n in 0..3 {
            let path = hz_io::container::mono::MonoSet::path(&prefix, n);
            let format = WavFormat::plain(PcmFormat::wav(48_000.0, 1, 24));
            let mut writer = WavWriter::create(&path, RiffKind::Riff, format).unwrap();
            writer.write_frames(&[0; 9000]).unwrap();
            writer.finish().unwrap();
        }
        assert!(
            with(&|c| c.mono_prefix = Some(prefix.clone())) != whole,
            "silent"
        );
    }

    #[test]
    fn a_master_that_is_not_read_as_it_is_is_refused() {
        let dir = fixtures::scratch("ac4", "formats");
        let input = converted(&fixtures::master_of_objects(&dir, 3000, 2));
        let out = dir.join("o.ac4");
        let refused = |rate: f64, bits, float: bool| {
            let format = WavFormat::plain(PcmFormat::wav(rate, 3, bits));
            let written = |_: &mut Chna, adm: &mut AudioFormatExtended| xml::to_xml(adm);
            let bw64 = fixtures::bw64_as(&input, "other.wav", format, written, as_it_is);
            if float {
                let mut bytes = std::fs::read(&bw64).unwrap();
                let at = bytes.windows(4).position(|w| w == b"fmt ").unwrap() + 8;
                bytes[at] = 3;
                std::fs::write(&bw64, bytes).unwrap();
            }
            let said = encode(config(bw64, out.clone()), false).unwrap_err();
            assert!(!out.exists());
            said
        };
        for rate in [44_100.0, 96_000.0] {
            let said = refused(rate, 24, false);
            assert!(said.contains("AC-4 is written at 48000"), "{said}");
        }
        let said = refused(48_000.0, 32, true);
        assert!(said.contains("floating-point"), "{said}");
        // A master set's audio has its rate as a number of any kind.
        let set = fixtures::master_of_objects(&dir, 3000, 2);
        let audio = dir.join("m.atmos.audio");
        let mut bytes = std::fs::read(&audio).unwrap();
        let at = bytes.windows(4).position(|w| w == b"desc").unwrap() + 12;
        bytes[at..at + 8].copy_from_slice(&48_000.49f64.to_be_bytes());
        std::fs::write(&audio, bytes).unwrap();
        let said = encode(config(set, out.clone()), false).unwrap_err();
        assert!(said.contains("48000.49 Hz"), "{said}");
        assert!(!out.exists());

        // What is read is not to be written over, by any name.
        std::fs::rename(&input, &out).unwrap();
        let whole = std::fs::read(&out).unwrap();
        let said = encode_on(config(out.clone(), out.clone()), false, MOST_WAITING);
        let said = said.unwrap_err().to_string();
        assert!(said.contains("would destroy the input"), "{said}");
        assert!(std::fs::read(&out).unwrap() == whole);
    }

    /// A raw stream goes into one whole, also where its reader takes the name away as
    /// soon as it is open. An MP4 cannot, which is said without waiting for a reader.
    #[cfg(unix)]
    #[test]
    fn a_fifo_takes_a_raw_stream_and_no_mp4() {
        let dir = fixtures::scratch("ac4", "fifo");
        let input = fixtures::master_of_objects(&dir, 9000, 2);
        let whole = encode(config(input.clone(), dir.join("o.ac4")), false).unwrap();
        let [raw, mp4] = ["fifo.ac4", "fifo.mp4"].map(|name| {
            let path = dir.join(name);
            let made = std::process::Command::new("mkfifo").arg(&path).status();
            assert!(made.unwrap().success());
            path
        });
        let from = raw.clone();
        let reader = std::thread::spawn(move || {
            let mut fifo = std::fs::File::open(&from).unwrap();
            std::fs::remove_file(&from).unwrap();
            let mut read = Vec::new();
            std::io::Read::read_to_end(&mut fifo, &mut read).unwrap();
            read
        });
        encode_on(config(input.clone(), raw), false, MOST_WAITING).unwrap();
        assert!(reader.join().unwrap() == whole);

        // Open at both ends, so that nothing waits if it is not refused.
        let both = std::fs::File::options().read(true).write(true).open(&mp4);
        let _both = both.unwrap();
        let said = encode(config(input, mp4), false).unwrap_err();
        assert!(said.contains("name an `.ac4`"), "{said}");
    }

    /// A gain that makes of a sound what is no number any more, of an object or a feed.
    #[test]
    fn a_gain_past_all_sound_is_refused() {
        let dir = fixtures::scratch("ac4", "past-sound");
        let input = fixtures::master_on(&dir, 3000, &FEEDS, 1);
        for channel in [0, 4] {
            for (gain, taken) in [(1e20, true), (1e30, false), (1e300, false)] {
                let edit = |adm: &mut AudioFormatExtended| {
                    adm.channel_formats[channel].blocks[0].gain = Some(gain);
                };
                let bw64 = bw64_with(&input, "loud.wav", edit, as_it_is);
                let config = Config {
                    dialnorm: None,
                    ..config(bw64, dir.join("o.ac4"))
                };
                let _ = std::fs::remove_file(&config.out);
                let done = encode(config, true);
                assert_eq!(done.is_ok(), taken, "{channel}, {gain:e}: {:?}", done.err());
                assert_eq!(dir.join("o.ac4").exists(), taken);
            }
        }
    }

    /// The gains of the blocks of a bed channel or of the LFE, which step from one to
    /// the next, and the same on its samples.
    fn stepped(input: &Path, of: usize) -> [PathBuf; 2] {
        const STEPS: [(u64, Option<f64>, i32); 3] =
            [(0, Some(2.0), 2), (3001, Some(0.0), 0), (9007, None, 1)];
        let edit = |adm: &mut AudioFormatExtended| {
            let blocks = &mut adm.channel_formats[of].blocks;
            let block = blocks[0].clone();
            let step = |&(from, gain, _): &(u64, Option<f64>, i32)| AudioBlockFormat {
                rtime: at(from),
                gain,
                ..block.clone()
            };
            *blocks = STEPS.iter().map(step).collect();
        };
        let sound = |n, channel, sample| {
            let step = STEPS.iter().rfind(|&&(from, ..)| from <= n).unwrap();
            if channel == of {
                sample * step.2
            } else {
                sample
            }
        };
        [
            bw64_with(input, "gains.wav", edit, as_it_is),
            bw64_with(input, "samples.wav", |_| (), sound),
        ]
    }

    const FEEDS: [(&str, u32); 4] = [("L", 0), ("C", 2), ("LFE", 3), ("Lss", 4)];

    #[test]
    fn a_bw64_speaker_feed_has_the_gains_of_its_blocks() {
        let dir = fixtures::scratch("ac4", "bw64-feeds");
        for (elements, objects) in WAYS {
            let input = fixtures::master_on(&dir, 16_000, &FEEDS, elements);
            let whole = made(&input, objects, None).unwrap();
            for of in [1, 2] {
                let [gains, samples] =
                    stepped(&input, of).map(|input| made(&input, objects, None).unwrap());
                assert!(gains != whole);
                assert!(gains == samples, "{elements} objects, {}", FEEDS[of].0);
            }
        }
    }

    /// Both are in the level that is measured, too, and so in all of the stream.
    #[test]
    fn a_level_is_of_what_a_bw64_file_says() {
        let dir = fixtures::scratch("ac4", "bw64-level");
        let coded = |input: PathBuf| {
            let config = Config {
                dialnorm: None,
                ..config(input, dir.join("o.ac4"))
            };
            encode(config, true).unwrap()
        };
        let input = fixtures::master_on(&dir, 12_000, &FEEDS, 0);
        let whole = coded(input.clone());
        let [gains, samples] = stepped(&input, 1).map(coded);
        assert!(gains == samples && gains != whole);

        // The bed sounds for a part of the file.
        let part = |adm: &mut AudioFormatExtended| {
            (adm.objects[0].start, adm.objects[0].duration) = (at(3001), at(6006));
        };
        let heard = |n, _, sample| match (3001..9007).contains(&n) {
            true => sample,
            false => 0,
        };
        let stated = coded(bw64_with(&input, "span.wav", part, as_it_is));
        let silenced = coded(bw64_with(&input, "same.wav", |_| (), heard));
        assert!(stated == silenced && stated != whole);
    }

    /// The events of the master `input` of the object numbered `id` are these.
    fn say_of(input: &Path, id: u32, said: &[&str]) {
        change_events(input, |text| {
            let (head, events) = text.split_once("  - ID: ").unwrap();
            let others = events.split("  - ID: ");
            let others = others.filter(|event| event.lines().next() != Some(&id.to_string()));
            let others: Vec<String> = others.map(|event| format!("  - ID: {event}")).collect();
            let said: Vec<String> = said
                .iter()
                .map(|event| format!("  - ID: {id}\n    {}\n", event.replace("; ", "\n    ")))
                .collect();
            format!("{head}{}{}", others.concat(), said.concat())
        });
    }

    /// One that is off, or has no gain, before it is said to be anywhere is silent
    /// until then. One of which nothing is said before is heard from the start.
    #[test]
    fn an_object_is_silent_before_its_first_position_if_it_says_so() {
        let dir = fixtures::scratch("ac4", "early-silence");
        let place = "pos: [0.5, 0.5, 0]; rampLength: 0";
        let placed = &format!("samplePos: 4800; active: true; gain: 0; {place}");
        for (elements, objects) in WAYS {
            let input = fixtures::master_of_objects(&dir, 9000, elements);
            let of = |said: &[&str]| {
                say_of(&input, 5, said);
                made(&input, objects, None).unwrap()
            };
            let always = of(&[&format!("samplePos: 0; active: true; gain: 0; {place}")]);
            let first = format!("samplePos: 0; active: true; gain: -inf; {place}");
            let silent = of(&[&first, placed]);
            assert!(always != silent);
            for early in ["active: false", "gain: -inf", "active: false; gain: 0"] {
                let early = format!("samplePos: 0; {early}; rampLength: 0");
                assert!(of(&[&early, placed]) == silent, "{elements}: {early}");
            }
            assert!(of(&[placed]) == always, "{elements}: nothing before");
            for early in ["snap: false", "active: true", "gain: 0"] {
                let early = format!("samplePos: 0; {early}");
                assert!(of(&[&early, placed]) == always, "{elements}: {early}");
            }
        }
    }

    /// How wide an object is and what it is worth is in the fold, be that into
    /// objects or into the signals they are made from.
    #[test]
    fn a_fold_goes_by_size_and_importance() {
        let dir = fixtures::scratch("ac4", "weighed");
        for (elements, objects, signals) in
            [(12, Some(9), None), (12, None, Some(5)), (17, None, None)]
        {
            let input = fixtures::master_of_objects(&dir, 9000, elements);
            let metadata = input.with_extension("atmos.metadata");
            let plain = std::fs::read_to_string(&metadata).unwrap();
            // The samples alone: the updates have the size and the importance of an
            // object that is not folded into others anyway.
            let folded = |from: &str, to: &str, all: bool| {
                let events = plain.split("  - ID: ").map(|event| {
                    let id = event.lines().next().and_then(|id| id.parse::<u32>().ok());
                    match id.is_some_and(|id| id > 3 && (all || id % 2 == 0)) {
                        true => event.replace(from, to),
                        false => event.to_string(),
                    }
                });
                let events: Vec<String> = events.collect();
                std::fs::write(&metadata, events.join("  - ID: ")).unwrap();
                made(&input, objects, signals).unwrap().0
            };
            let importance = "importance: 1.0";
            let as_it_was = folded("", "", false);
            let wide = folded("size: 0.0", "size: 1.0", false);
            assert!(wide != as_it_was, "{elements}: a size");
            for less in ["importance: 0.4", "importance: 0.0"] {
                let ranked = folded(importance, less, false);
                assert!(ranked != as_it_was, "{elements}: {less}");
            }
            let least = folded(importance, "importance: 0.1", false);
            assert!(folded(importance, "importance: 0.0", false) == least);
            // Nobody ranked these.
            let unranked = folded(importance, "importance: 0.0", true);
            assert!(unranked == as_it_was, "{elements}: no importance at all");
        }
    }

    /// What is said of an object as it is silenced is not of its sound before, and
    /// the least there is to an object that sounds is not nothing.
    #[test]
    fn what_a_fold_weighs_by_is_of_what_sounds() {
        let at = |sample_pos, gain, spread, importance| Keyframe {
            sample_pos,
            gain,
            spread,
            importance,
            ..Keyframe::default()
        };
        // At each of their updates.
        let weighed = |of: &[Vec<Keyframe>]| {
            let parts = of.iter().map(|keyframes| Part::Object {
                channel: 0,
                keyframes: keyframes.clone(),
            });
            let mut parts: Vec<Part> = parts.collect();
            let ranked = of.iter().any(|k| Weighing::ranks(k, 0..100));
            let (end, stops) = (100, Vec::new());
            let weights = weigh(&mut parts, &Weighing { ranked, end, stops });
            let of = |(part, mut weights): (Part, Weights)| match part {
                Part::Object { keyframes, .. } => keyframes
                    .iter()
                    .map(|k| weights.at(k.sample_pos))
                    .collect::<Vec<_>>(),
                _ => unreachable!("they are objects"),
            };
            parts.into_iter().zip(weights).map(of).collect::<Vec<_>>()
        };
        let off = [
            at(0, 1.0, 0.5, 0.7),
            at(10, 0.0, 0.0, 0.0),
            at(20, 1.0, 0.0, 0.3),
        ];
        let least = [at(0, 0.0, 0.0, 0.0), at(10, 1.0, 0.0, 0.0)];
        assert_eq!(
            weighed(&[off.to_vec(), least.to_vec()]),
            [
                vec![(0.5, 0.7), (0.5, 0.7), (0.0, 0.3)],
                vec![(0.0, LEAST_IMPORTANCE); 2]
            ]
        );
        assert_eq!(weighed(&[least.to_vec()]), [vec![(0.0, 1.0); 2]]);
        // Where an excerpt ends in the ramp to silence, which has one more update.
        let mut cut = [at(0, 1.0, 0.5, 0.7), at(90, 0.0, 0.0, 0.0)];
        cut[1].ramp_samples = 20;
        assert_eq!(weighed(&[cut.to_vec()]), [vec![(0.5, 0.7); 3]]);
        // Where the last sample is the first that is heard again.
        let last = [
            at(0, 1.0, 0.5, 0.7),
            at(90, 0.0, 0.0, 0.0),
            at(99, 1.0, 0.0, 0.3),
        ];
        let as_said = vec![(0.5, 0.7), (0.5, 0.7), (0.0, 0.3)];
        assert_eq!(weighed(&[last.to_vec()]), [as_said]);
        // A ramp from silence is heard from its second sample on.
        for (from, heard) in [(97, true), (98, true), (99, false)] {
            let mut rises = [at(0, 0.0, 0.0, 0.0), at(from, 1.0, 0.0, 0.7)];
            rises[1].ramp_samples = 20;
            assert_eq!(Weighing::ranks(&rises, 0..100), heard, "{from}");
        }
    }

    /// What an object is when it is first heard is what it is folded by, at the last
    /// sample too. One that only begins to rise there ranks no other.
    #[test]
    fn what_begins_at_the_last_sample_is_weighed_by_what_is_heard() {
        let dir = fixtures::scratch("ac4", "last-sample");
        const LAST: u64 = 3000;
        let input = fixtures::master_on(&dir, 9000, &FEEDS, 12);
        change_events(&input, |text| {
            text.replace("importance: 1.0", "importance: 0.0")
        });
        let place = "pos: [0.5, 0.5, 0]";
        let begins = |said: &str, frames| {
            let silent = format!("samplePos: 0; active: true; gain: -inf; {place}; size: 0.0");
            say_of(
                &input,
                7,
                &[&silent, &format!("samplePos: {LAST}; gain: 0; {said}")],
            );
            made_until(&input, Some(9), None, frames).unwrap()
        };
        let sized = |size| format!("size: {size}; rampLength: 0");
        assert!(begins(&sized("1.0"), LAST + 1) != begins(&sized("0.0"), LAST + 1));
        let rising = |rank| format!("importance: {rank}; rampLength: 512");
        for (frames, same) in [(LAST + 1, true), (LAST + 2, false)] {
            let ranked = begins(&rising("1.0"), frames);
            assert_eq!(ranked == begins(&rising("0.0"), frames), same, "{frames}");
        }
    }

    /// An object that is silenced keeps the weights that were heard of it, not those it
    /// was on its way to, and what rises from there has its own once it is heard.
    #[test]
    fn what_is_not_reached_is_not_weighed() {
        let dir = fixtures::scratch("ac4", "not-reached");
        let input = fixtures::master_on(&dir, 9000, &FEEDS, 12);
        let place = "pos: [0.5, 0.5, 0]";
        let of = |events: &[&str], frames| {
            let first = format!("samplePos: 0; active: true; gain: 0; {place}; size: 0.0");
            say_of(&input, 7, &[&[first.as_str()], events].concat());
            made_until(&input, Some(9), None, frames).unwrap()
        };
        // Muted, and about to rise where the excerpt ends.
        let off = "samplePos: 2700; gain: -inf; rampLength: 0";
        let rises = |rank| format!("samplePos: 3000; gain: 0; importance: {rank}; rampLength: 512");
        let [low, high] = [0.1, 1.0].map(|rank| of(&[off, &rises(rank)], 3001));
        assert!(low == high, "the importance of a rise that is not heard");
        // On its way to a size, and muted a quarter of the way there.
        let sized = |to: f64, ramp: u32| {
            let grows = format!("samplePos: 1000; size: {to}; rampLength: {ramp}");
            of(
                &[&grows, "samplePos: 1400; gain: -inf; rampLength: 0"],
                9000,
            )
        };
        assert!(
            sized(0.4, 800) == sized(0.8, 1600),
            "a size that is not reached"
        );
    }

    /// What is said of an object where it is not heard, before it starts, once it has
    /// ended or after an excerpt, does not have the others matter less.
    #[test]
    fn an_object_that_is_not_heard_ranks_no_other() {
        let dir = fixtures::scratch("ac4", "unheard");
        const OBJECT: usize = 2;
        let input = fixtures::master_on(&dir, 9000, &FEEDS, 12);
        let ranked = |span: [Option<Time>; 2], last: i32, frames: u64| {
            let edit = move |adm: &mut AudioFormatExtended| {
                let of = |adm: &AudioFormatExtended| {
                    let object = adm
                        .objects
                        .iter()
                        .position(|o| o.name.starts_with("Object"));
                    object.unwrap() + OBJECT
                };
                let index = of(adm);
                [adm.objects[index].start, adm.objects[index].duration] = span;
                for format in &mut adm.channel_formats {
                    for block in &mut format.blocks {
                        block.importance = Some(0);
                    }
                }
                let uid = adm.objects[index].track_uid_refs[0].clone();
                let id = adm.channel_format_for_track(&uid).unwrap().id.clone();
                let formats = &mut adm.channel_formats;
                let format = formats.iter_mut().find(|f| f.id == id).unwrap();
                let first = format.blocks[0].clone();
                let later = AudioBlockFormat {
                    rtime: at(5000),
                    importance: Some(last),
                    ..first.clone()
                };
                format.blocks = vec![first, later];
            };
            let bw64 = bw64_with(&input, "ranked.wav", edit, as_it_is);
            made_until(&bw64, Some(9), None, frames).unwrap()
        };
        for (span, frames) in [
            ([None, at(4000)], 9000),
            ([at(6000), None], 5500),
            ([None, None], 4800),
        ] {
            let said = ranked(span, 10, frames);
            assert!(said == ranked(span, 0, frames), "{span:?} of {frames}");
        }
        assert!(ranked([None; 2], 10, 9000) != ranked([None; 2], 0, 9000));
    }

    /// What is said of an object once it has stopped is not of its sound, though that
    /// is in the same block.
    #[test]
    fn an_object_that_has_stopped_is_weighed_as_it_was() {
        let dir = fixtures::scratch("ac4", "stopped");
        for (elements, objects, signals) in [(12, Some(9), None), (12, None, Some(5))] {
            let input = fixtures::master_of_objects(&dir, 9000, elements);
            let of = |stop: u64, size, rank| {
                let edit = move |adm: &mut AudioFormatExtended| {
                    adm.objects[2].duration = at(stop);
                    let blocks = &mut adm.channel_formats[2].blocks;
                    let first = blocks[0].clone();
                    let later = AudioBlockFormat {
                        rtime: at(5000),
                        width: Some(size),
                        importance: Some(rank),
                        ..first.clone()
                    };
                    *blocks = vec![first, later];
                };
                let bw64 = bw64_with(&input, "stopped.wav", edit, as_it_is);
                made(&bw64, objects, signals).unwrap()
            };
            // The size of an object that is not folded into others is an update's.
            let told = |made: Made| made.0;
            let case = format!("{objects:?} of {signals:?}");
            assert!(told(of(4800, 0.9, 1)) == told(of(4800, 0.0, 10)), "{case}");
            assert!(told(of(9000, 0.9, 1)) != told(of(9000, 0.0, 10)), "{case}");
        }
    }

    /// What silences an object at the end of an excerpt says nothing of the sound
    /// still in it, wherever in the ramp that is cut.
    #[test]
    fn an_excerpt_that_ends_in_a_ramp_to_silence_weighs_what_is_heard() {
        let dir = fixtures::scratch("ac4", "cut-ramp");
        let input = fixtures::master_of_objects(&dir, 9000, 12);
        let place = "pos: [0.5, 0.5, 0]";
        let of = |size: &str, frames| {
            let first = format!("samplePos: 0; active: true; gain: 0; {place}; size: 0.5");
            let off = format!("samplePos: 2000; gain: -inf; size: {size}; rampLength: 512");
            say_of(&input, 5, &[&first, &off]);
            made_until(&input, Some(9), None, frames).unwrap()
        };
        for frames in [2400, 2600] {
            assert!(of("0", frames) == of("0.5", frames), "{frames}");
        }
    }

    #[test]
    fn an_object_without_events_is_silent() {
        let nowhere = Part::Object {
            channel: 0,
            keyframes: Vec::new(),
        };
        let mut direct = Direct::new(vec![nowhere], false, None);
        direct.samples = vec![0.5; FRAME];
        let mut signals = Vec::new();
        direct.signals(1, 0, &mut signals);
        assert_eq!(signals, [vec![0.0; FRAME]]);
    }

    #[test]
    fn a_master_cut_short_is_no_silence() {
        let dir = fixtures::scratch("ac4", "short");
        let input = fixtures::master_of_objects(&dir, 9000, 2);
        let audio = dir.join("m.atmos.audio");
        let bytes = std::fs::read(&audio).unwrap();
        std::fs::write(&audio, &bytes[..bytes.len() / 2]).unwrap();
        encode(config(input, dir.join("o.ac4")), true).unwrap_err();
    }
}
