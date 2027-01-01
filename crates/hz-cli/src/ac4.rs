//! `harlettizer ac4`: a master's objects as an AC-4 stream, by A-JOC.
//!
//! Every element of the master, an object or a bed channel, is one signal of
//! the coded downmix and one object made of it at unity gain: nothing is
//! estimated, so an object comes out as it was coded. That takes a signal an
//! element, nine at most: a master with more is refused. The LFE goes beside
//! them.
//!
//! An object's gain is on its samples, where it can follow the master's to the
//! sample; its position is in the object metadata ([`updates`]), twice: for the
//! objects, and for a decoder that plays the downmix.

mod level;
mod output;
mod updates;

use crate::lane::{LANE_DEPTH, Lane, Stage};
use crate::stop;
use hz_ac4::encoder::{self, Encoder, MOST_RESERVE, Settings};
use hz_ac4::extension::Extension;
use hz_ac4::oamd::{MAX_UPDATES, Update};
use hz_ac4::presentation::{Dialnorm, Profile};
use hz_ac4::{
    FRAME_LENGTH, INPUT_LIMIT, MAX_DOWNMIX, OUTPUT_DELAY, Refused, SAMPLE_RATE, Shape, Signals,
};
use hz_core::{Error, Result};
use hz_io::adm::model::TypeDefinition;
use hz_io::container::SampleFormat;
use hz_programme::path::Path as Trajectory;
use hz_programme::progress::Progress;
use hz_programme::source::{Source, gains_of, tracks};
use hz_programme::{Part, parts_of};
use hz_render::Keyframe;
use level::Measuring;
use output::{Container, MOST_WAITING, Output, Stated, Waiting};
use std::path::{Path, PathBuf};
use updates::Moves;

/// What `ac4` was asked to do.
pub struct Config {
    pub input: PathBuf,
    /// An `.mp4`, or an `.ac4` of sync frames.
    pub out: PathBuf,
    pub frames: Option<u64>,
    pub mono_prefix: Option<PathBuf>,
    /// kb/s; [`default_rate`] when not given.
    pub bit_rate: Option<u32>,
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

/// The dialogue level a frame is made with until there is one that was measured. That
/// is said, and changes nothing of the sound.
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

/// Encode, reading the programme on a thread of its own when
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
    // What is left out of the stream is to take no update.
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
        kilobits,
        crossover,
        settings,
        mut encoder,
    } = Plan::new(&config, count, lfe.is_some())?;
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
    let programme = Programme {
        master,
        lfe,
        direct: Direct::new(elements, lfe.is_some()),
        frames: 0,
    };

    let mut lane = Lane::new(programme, "ac4-programme", threads);
    for _ in 0..(LANE_DEPTH as u64).min(frames) {
        lane.send(Block::default());
    }
    let mut peak = 0.0f32;
    let mut raw = Vec::new();
    for index in 0..frames {
        let block = lane.recv()?;
        for &sample in block.signals.iter().chain(&block.lfe).flatten() {
            peak = peak.max(sample.abs());
        }
        let mut full_band = [&[][..]; MAX_DOWNMIX];
        for (to, signal) in full_band.iter_mut().zip(&block.signals) {
            *to = signal;
        }
        let signals = Signals {
            full_band: &full_band[..block.signals.len()],
            lfe: block.lfe.as_deref(),
        };
        let independent = encoder
            .frame_into(&signals, &block.updates, &block.updates, &mut raw)
            .map_err(|refused| Error::refused(out, refused.0))?;
        stated.frame(&mut raw, encoder.level_at(), independent, &mut output)?;
        done(stated.measured_of(to_measure) + MEASURED * (index + 1))?;
        // Its buffers, for a frame more.
        if index + (LANE_DEPTH as u64) < frames {
            lane.send(block);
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
    report_moves(programme.direct.moves.latest);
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
    kilobits: u32,
    /// Hz, where there is one.
    crossover: Option<u32>,
    /// What `encoder` has been made with.
    settings: Settings,
    encoder: Box<Encoder>,
}

impl Plan {
    /// For a master of `count` elements beside the LFE.
    fn new(config: &Config, count: usize, lfe: bool) -> Result<Self> {
        let path = config.input.as_path();
        let out = config.out.as_path();
        if count > MAX_DOWNMIX {
            let why = format!("{count} objects and bed channels; {MAX_DOWNMIX} are written");
            return Err(Error::unsupported(path, why));
        }
        let kilobits = config.bit_rate.unwrap_or_else(|| default_rate(count, lfe));
        let crossover = config
            .crossover
            .unwrap_or_else(|| default_crossover(count, lfe, kilobits));
        if crossover != 0 && !Extension::CROSSOVERS.contains(&crossover) {
            let (least, most) = Extension::CROSSOVERS.into_inner();
            let why =
                format!("a crossover at {crossover} Hz; it is {least} to {most}, or 0 for none");
            return Err(Error::unsupported(out, why));
        }
        let refused = |refused: Refused| Error::unsupported(out, refused.0);
        let mut settings = Settings {
            shape: Shape::new(count, count, lfe).map_err(refused)?,
            // One to go by until it is measured.
            dialnorm: Dialnorm::from_dbfs(config.dialnorm.unwrap_or(FLOOR_LEVEL))
                .map_err(refused)?,
            profile: config.profile,
            independent_every: INDEPENDENT_EVERY,
            routing: (0..count).collect(),
            frame_bytes: encoder::frame_bytes(kilobits.saturating_mul(1000)),
            reserve_frames: MOST_RESERVE,
            most_updates: MAX_UPDATES,
            extension: (crossover > 0).then(|| Extension::above(crossover)),
        };
        let mut built = Encoder::new(settings.clone());
        // A crossover takes some bytes of every frame. One that was not asked for is
        // not to refuse a rate that does without it.
        if built.is_err() && config.crossover.is_none() && settings.extension.is_some() {
            settings.extension = None;
            built = Encoder::new(settings.clone());
        }
        Ok(Self {
            kilobits,
            crossover: settings.extension.map(|extension| extension.crossover()),
            settings,
            encoder: Box::new(built.map_err(refused)?),
        })
    }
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

/// What one frame of the stream is made of.
#[derive(Default)]
struct Block {
    signals: Vec<Vec<f32>>,
    lfe: Option<Vec<f32>>,
    updates: Vec<Update>,
}

/// The programme a frame at a time, and silence after its end.
struct Programme {
    master: Master,
    /// The master's channel that is the LFE.
    lfe: Option<usize>,
    direct: Direct,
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

/// The master's elements as they are, their gains on their samples.
struct Direct {
    /// Of each, its channel and its path, and where the walk along it is.
    elements: Vec<(usize, Trajectory, usize)>,
    moves: Moves,
    /// The master's samples of a frame.
    samples: Vec<f32>,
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
        let want = (self.total - self.read).min(FRAME as u64) as usize;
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
        let samples = &self.raw[..got * self.stride];
        into.extend(samples.iter().map(|&s| (f64::from(s) * self.scale) as f32));
        for (channel, gains, hint) in &mut self.feeds {
            let mut n = 0;
            while n < got {
                // A feed's gain steps from block to block, and stands in between.
                let segment = gains.segment(first + n as u64, hint);
                let until = (segment.end - first).min(got as u64) as usize;
                let frames = into.chunks_exact_mut(self.stride);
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
    fn new(parts: Vec<Part>, lfe: bool) -> Self {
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
        let direct = &mut self.direct;
        self.master.frame(&mut direct.samples)?;
        block.take_lfe(&direct.samples, stride, self.lfe);
        direct.signals(stride, (frame * FRAME as u64) as i64, &mut block.signals);
        block.updates = direct
            .moves
            .frame(independent(frame), independent(frame + 1));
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
            crossover: None,
            dialnorm: Some(-31.0),
            profile: None,
            threads: None,
            progress: false,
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

    /// Up to nine elements: the same on threads, and long enough for a decoder to put out
    /// the last sample.
    #[test]
    fn a_master_is_coded_to_its_end_on_threads_or_not() {
        for objects in [1, 2] {
            let dir = fixtures::scratch("ac4", &format!("threads-{objects}"));
            let samples = 5 * FRAME - OUTPUT_DELAY;
            for (samples, expected) in [(samples, 5), (samples + 1, 6), (1, 3)] {
                let input = fixtures::master_with(&dir, samples, objects);
                let [alone, beside] = [false, true]
                    .map(|on| encode(config(input.clone(), dir.join("o.ac4")), on).unwrap());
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
        for (objects, out) in [(2, "o.ac4"), (9, "o.mp4")] {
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
        assert!(!dir.join("o.ac4").exists(), "refused before it is written");

        let dir = fixtures::scratch("ac4", "lfe-alone");
        for (objects, why) in [(0, "no object or bed channel"), (10, "9 are written")] {
            let input = fixtures::master_of_objects(&dir, 3000, objects);
            let said = encode(config(input, dir.join("o.ac4")), false).unwrap_err();
            assert!(said.contains(why), "{said}");
        }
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

    /// With the time the metadata is ahead by.
    #[test]
    fn an_event_past_what_the_clock_counts_is_refused() {
        let lead = u64::from(hz_ac4::METADATA_LEAD);
        for objects in [2, 9] {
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
                let done = encode(config(input, dir.join("o.ac4")), false);
                assert_eq!(done.is_ok(), taken, "{at}, a ramp of {ramp}");
                assert_eq!(dir.join("o.ac4").exists(), taken);
                if let Err(said) = done {
                    assert!(said.contains(&format!("sample {at} that ends")), "{said}");
                }
            }
        }
    }

    /// Screen factors, and zones without a snap.
    #[test]
    fn what_is_left_out_of_the_stream_changes_nothing_in_it() {
        let dir = fixtures::scratch("ac4", "left-out");
        for objects in [2, 9] {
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
                encode(config(input, dir.join("o.ac4")), false).unwrap()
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

    /// The level measured is what is stated, and the sound is that of a stream that
    /// states another.
    #[test]
    fn a_level_that_is_not_given_is_measured() {
        let dir = fixtures::scratch("ac4", "measured");
        for objects in [2, 9] {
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
            assert!(measured == said(&coded(Some(level.stated()))));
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

    /// A BW64 object's gain is in its unit, and one whose height is left out is on the floor, not silent.
    #[test]
    fn a_bw64_object_is_coded_from_what_its_blocks_state() {
        let dir = fixtures::scratch("ac4", "bw64-blocks");
        for objects in [2, 9] {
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
                encode(config(bw64, dir.join("o.ac4")), false)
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

    /// What is coded of a master: its samples, be they the signals' or the LFE's, and
    /// the updates.
    #[derive(PartialEq)]
    struct Made(Vec<Vec<f32>>, Vec<Update>);

    fn made(input: &Path) -> Result<Made> {
        let source = Source::open_with_feed_gains(input, None)?;
        let (mut lfe, mut elements) = (None, Vec::new());
        for part in parts_of(input, &source)? {
            match part {
                Part::Lfe { channel } => lfe = Some(channel),
                element => elements.push(element),
            }
        }
        let total = source.frames();
        let feeds = feeds_of(input, &source)?;
        let mut programme = Programme {
            master: Master::new(source, feeds, total),
            lfe,
            direct: Direct::new(elements, lfe.is_some()),
            frames: 0,
        };
        let mut made = Made(Vec::new(), Vec::new());
        for _ in 0..(total + OUTPUT_DELAY as u64).div_ceil(FRAME as u64) {
            let block = programme.run(Block::default())?;
            made.0.extend(block.signals);
            made.0.extend(block.lfe);
            made.1.extend(block.updates);
        }
        Ok(made)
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
        for elements in [3, 9] {
            let input = fixtures::master_of_objects(&dir, 16_000, elements);
            let stated = |start, duration| {
                let edit = move |adm: &mut AudioFormatExtended| {
                    let object = &mut adm.objects[OBJECT];
                    (object.start, object.duration) = (start, duration);
                };
                let input = bw64_with(&input, "span.wav", edit, as_it_is);
                made(&input).unwrap()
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
                made(&input).unwrap()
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
            let Made(signals, updates) = made(&bw64).unwrap();
            // The bed channel, the objects, and the LFE after them.
            for (k, channel) in [1, 2, 3, 4, 5, 0].into_iter().enumerate() {
                let signal = signals.iter().skip(k).step_by(6).flatten();
                for (n, &is) in signal.enumerate() {
                    let turns = 110.0 * (channel + 1) as f64 * 1.37 * n as f64 / 48_000.0;
                    let of = (turns * std::f64::consts::TAU).sin() * f64::from(1 << 20);
                    let gain = match (n, channel) {
                        (5000.., _) => 0.0,
                        (FROM.., 3) => 0.5,
                        _ => 1.0,
                    };
                    let was = f64::from(deep(of.round() as i32)) / 2f64.powi(bits as i32 - 1);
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
        for elements in [3, 9] {
            let input = fixtures::master_on(&dir, 16_000, &FEEDS, elements);
            let whole = made(&input).unwrap();
            for of in [1, 2] {
                let [gains, samples] = stepped(&input, of).map(|input| made(&input).unwrap());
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
        for elements in [3, 9] {
            let input = fixtures::master_of_objects(&dir, 9000, elements);
            let of = |said: &[&str]| {
                say_of(&input, 5, said);
                made(&input).unwrap()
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

    #[test]
    fn an_object_without_events_is_silent() {
        let nowhere = Part::Object {
            channel: 0,
            keyframes: Vec::new(),
        };
        let mut direct = Direct::new(vec![nowhere], false);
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
