//! `harlettizer iamf`: a programme written as an IAMF sequence.
//!
//! Two ways. By default the objects do not survive as objects: IAMF before
//! v2.0 has none, and v2.0 is not yet what a browser or a television decodes.
//! So the master is rendered — its bed channels routed to their speakers, its
//! objects panned on the room's cube ([`hz_render::room`]) — and the 7.1.4 bed
//! is what is coded. With `--objects` the objects are carried as IAMF v2.0
//! objects instead; see [`crate::iamf_objects`].
//!
//! Either way the loudness a decoder normalises by is measured on the two
//! layouts the mix presentation states: 7.1.4, and the stereo pair a decoder
//! folds it to.
//!
//! The bed render and measurement run on their own threads. Each unit's substreams
//! are coded on threads of theirs ([`hz_iamf::Writer::with_threads`]): the
//! meters see every unit in order and each substream's coder the same calls,
//! so the sequence is the same to the byte as on one thread, which is where
//! all of it runs when no thread can be started.

use crate::lane::{LANE_DEPTH, Lane, Stage};
use hz_analysis::loudness::{ChannelWeight, Meter};
use hz_analysis::truepeak::TruePeak;
use hz_core::{Error, Result};
use hz_iamf::{Codec, Element, Headphones, Loudness, PositionKind, Writer};
use hz_io::container::SampleFormat;
use hz_programme::cadence::{SPAN, short_ramps};
use hz_programme::follow::Following;
use hz_programme::mix::Mixing;
use hz_programme::overlay;
use hz_programme::progress::Progress;
use hz_programme::quantise::{Levels, Quantiser};
use hz_programme::source::Source;
use hz_programme::{Part, curve_parts, parts_of};
use hz_render::{Keyframe, Layout, Mixdown};
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;

/// What `iamf` was asked to do.
pub struct Config {
    pub opus_batch: usize,
    pub input: PathBuf,
    pub out: PathBuf,
    pub frames: Option<u64>,
    pub mono_prefix: Option<PathBuf>,
    pub codec: Codec,
    pub bits: u32,
    pub frame: usize,
    pub headphones: Headphones,
    pub progress: bool,
    /// Carry the objects as IAMF v2.0 objects, positions coded this way,
    /// rather than rendering them to a bed.
    pub objects: Option<PositionKind>,
    /// With `objects`: the most object elements to use, folding the master's
    /// objects into them when it has more.
    pub elements: Option<usize>,
    /// With `objects`: keep the master's elements and pan its last this-many
    /// objects onto them — `encode --overlay`, written as IAMF. See
    /// [`hz_programme::overlay`].
    pub overlay: Option<usize>,
    /// With `objects`: render the master's last this-many objects into the
    /// bed element, and carry the rest as objects.
    pub voices_to_bed: Option<usize>,
    /// What shapes an overlay: the same options, with the same defaults, as
    /// `encode --overlay`.
    pub overlaying: overlay::Options,
    /// What a mix does to the elements it makes: the same options, with the
    /// same defaults, as `encode`'s.
    pub mixing: Mixing,
    /// Redraw the movements the payload's grid cut into steps — see
    /// [`hz_programme::curve`].
    pub curves: bool,
}

/// Samples per channel in one temporal unit for all codecs. At 48 kHz
/// this gives the 20 ms frame duration used by IAMF over HDMI.
pub const DEFAULT_FRAME: usize = 960;

/// Opus kilobits a second for each channel unless asked otherwise.
///
/// YouTube's IAMF streams carry about 46 a channel. This is well above, for
/// a programme that is an encode's output rather than a stream's: a coupled
/// pair at 192, past the 128 Xiph calls transparent for stereo, and a mono
/// substream — an object, the centre, with no joint stereo to lean on — at
/// 96. At 64 a channel CELT folds 16 to 20 kHz rather than coding it; at 96
/// it codes it. A 7.1.4 comes to about 1.08 Mbit/s.
pub const OPUS_BITRATE: u32 = 96;

/// The output, open, with its descriptors written.
pub(crate) type Output = Writer<BufWriter<File>>;

/// The most threads a unit's substreams are coded on: one each for up to
/// sixteen substreams, and at the twenty-eight channels a sequence can carry
/// no thread has more than two mono substreams, which is what a coupled
/// pair's thread codes. Those fewer substreams leave over analyse ahead
/// for Opus: a 7.1.4 bed's seven substreams have one each.
pub(crate) const THREADS: usize = 16;

/// Threads for the substreams: as many as there are cores, up to
/// [`THREADS`], or the caller's alone.
pub(crate) fn coding_threads(threads: bool) -> usize {
    if threads {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(THREADS))
    } else {
        1
    }
}

/// Open `config.out` and start a sequence of these elements there.
pub(crate) fn open(config: &Config, sample_rate: u32, elements: Vec<Element>) -> Result<Output> {
    open_presenting(
        config,
        sample_rate,
        elements,
        hz_iamf::Presentation::default(),
        None,
    )
}

/// [`open`], the mix presentation stating `presentation` as well.
pub(crate) fn open_presenting(
    config: &Config,
    sample_rate: u32,
    elements: Vec<Element>,
    presentation: hz_iamf::Presentation,
    overlay: Option<&mut overlay::Overlaid>,
) -> Result<Output> {
    let iamf_config = hz_iamf::Config {
        elements,
        codec: config.codec,
        sample_rate,
        bits: config.bits,
        frame: config.frame,
        headphones: config.headphones,
        presentation,
    };
    let matroska = crate::is_matroska(&config.out).then_some("harlettizer");
    // File::create truncates. Defer both files until the codec accepts
    // every substream, and keep the audio untouched if the report fails.
    let mut io_path = &config.out;
    let writer = Writer::open_with(iamf_config, matroska, || {
        if let (Some(state), Some(report)) = (overlay, &config.overlaying.report) {
            io_path = report;
            state.report = Some(BufWriter::new(File::create(report)?));
            io_path = &config.out;
        }
        File::create(&config.out).map(BufWriter::new)
    });
    writer.map_err(|e| match e {
        hz_iamf::Error::Io(e) => Error::io(io_path, e),
        hz_iamf::Error::Unsupported(what) => Error::unsupported(&config.out, what),
    })
}

/// Keep the six nonzero terms per side in layout order. A layout
/// change that alters the count must fail at compile time.
const fn stereo_taps(side: usize) -> [(usize, f64); 6] {
    let gains = hz_iamf::layout::SEVEN_ONE_FOUR.stereo;
    let mut taps = [(0, 0.0); 6];
    let (mut i, mut n) = (0, 0);
    while i < gains.len() {
        let gain = gains[i][side];
        if gain != 0.0 {
            taps[n] = (i, gain);
            n += 1;
        }
        i += 1;
    }
    assert!(n == taps.len());
    taps
}

/// Temporal units handed to the coding threads at a time where
/// `--opus-batch` does not say: FLAC's, and Opus's by the option's default.
const BATCH: usize = 2;

/// The units a group has: what `--opus-batch` said, or [`BATCH`].
pub fn batch(asked: Option<u8>) -> usize {
    asked.map_or(BATCH, usize::from)
}

/// The loudness of what a decoder hands back, measured as it goes: a 7.1.4
/// bed, and the stereo pair it folds to the decoder's way.
pub(crate) struct Measure {
    meter: Meter,
    stereo_meter: Meter,
    true_peak: TruePeak,
    stereo_true_peak: TruePeak,
    peak: f64,
    stereo_peak: f64,
    stereo: Vec<f32>,
}

impl Measure {
    pub(crate) fn new(sample_rate: u32) -> Self {
        let weights: Vec<ChannelWeight> = Layout::surround_7_1_4()
            .speakers
            .iter()
            .map(|label| ChannelWeight::for_speaker_label(label))
            .collect();
        Self {
            meter: Meter::new(sample_rate, &weights),
            stereo_meter: Meter::new(sample_rate, &[ChannelWeight::Unity; 2]),
            true_peak: TruePeak::new(weights.len()),
            stereo_true_peak: TruePeak::new(2),
            peak: 0.0,
            stereo_peak: 0.0,
            stereo: Vec::new(),
        }
    }

    /// Interleaved 7.1.4 frames, full scale ±1.
    pub(crate) fn push(&mut self, bed: &[f32]) {
        const WIDTH: usize = hz_iamf::layout::SEVEN_ONE_FOUR.labels.len();
        let whole = &bed[..bed.len() / WIDTH * WIDTH];
        self.stereo.resize((bed.len() / WIDTH) * 2, 0.0);
        // Absolute f32 bit patterns sort by magnitude. Any infinity or
        // NaN sorts above every finite value and needs the full matrix.
        let peak = f32::from_bits(whole.iter().map(|x| x.abs().to_bits()).max().unwrap_or(0));
        if peak.is_finite() {
            self.peak = self.peak.max(f64::from(peak));
            const LEFT: [(usize, f64); 6] = stereo_taps(0);
            const RIGHT: [(usize, f64); 6] = stereo_taps(1);
            for (f, stereo) in whole
                .chunks_exact(WIDTH)
                .zip(self.stereo.chunks_exact_mut(2))
            {
                let mut left = 0.0;
                let mut right = 0.0;
                for ((l, a), (r, b)) in LEFT.into_iter().zip(RIGHT) {
                    left += f64::from(f[l]) * a;
                    right += f64::from(f[r]) * b;
                }
                self.stereo_peak = self.stereo_peak.max(left.abs()).max(right.abs());
                stereo.copy_from_slice(&[left as f32, right as f32]);
            }
        } else {
            // A zero gain still propagates NaN or infinity through the product.
            for (frame, stereo) in whole
                .chunks_exact(WIDTH)
                .zip(self.stereo.chunks_exact_mut(2))
            {
                let (mut left, mut right) = (0.0f64, 0.0f64);
                for (&x, gains) in frame.iter().zip(hz_iamf::layout::SEVEN_ONE_FOUR.stereo) {
                    self.peak = self.peak.max(f64::from(x).abs());
                    left += f64::from(x) * gains[0];
                    right += f64::from(x) * gains[1];
                }
                self.stereo_peak = self.stereo_peak.max(left.abs()).max(right.abs());
                stereo.copy_from_slice(&[left as f32, right as f32]);
            }
        }
        self.meter.push(bed);
        self.true_peak.push(bed);
        self.stereo_meter.push(&self.stereo);
        self.stereo_true_peak.push(&self.stereo);
    }

    /// Stereo, then 7.1.4: the order the mix presentation states them in.
    pub(crate) fn finish(mut self) -> [Loudness; 2] {
        self.meter.flush();
        self.stereo_meter.flush();
        [
            Loudness {
                integrated: self.stereo_meter.integrated(),
                digital_peak: decibels(self.stereo_peak),
                true_peak: self.stereo_true_peak.peak_db(),
            },
            Loudness {
                integrated: self.meter.integrated(),
                digital_peak: decibels(self.peak),
                true_peak: self.true_peak.peak_db(),
            },
        ]
    }
}

/// One unit as the measurement takes it: the whole mix as a decoder renders
/// it on 7.1.4, and the dialogue alone when it has an element of its own.
pub(crate) struct Measured {
    pub(crate) whole: Vec<f32>,
    pub(crate) dialogue: Vec<f32>,
    /// The interleaved samples of each that are this unit's.
    pub(crate) len: usize,
}

/// The measurement: the whole mix, and the dialogue alone when there is one.
pub(crate) struct Measuring {
    pub(crate) whole: Measure,
    pub(crate) dialogue: Option<Measure>,
}

impl Stage for Measuring {
    type In = Measured;
    type Out = Measured;

    fn run(&mut self, unit: Measured) -> Measured {
        self.whole.push(&unit.whole[..unit.len]);
        if let Some(dialogue) = &mut self.dialogue {
            dialogue.push(&unit.dialogue[..unit.len]);
        }
        unit
    }
}

/// The measurement on a thread of its own, and the buffers it hands back to
/// be filled again. Each meter sees the units in the order they are pushed,
/// so it measures what it would on the caller's thread.
pub(crate) struct Measurer {
    lane: Lane<Measuring>,
    spare: Vec<Measured>,
}

impl Measurer {
    /// `measuring` on a thread of its own when `threads`, its units up to
    /// `width` interleaved samples.
    pub(crate) fn new(measuring: Measuring, width: usize, threads: bool) -> Self {
        let dialogue = if measuring.dialogue.is_some() {
            width
        } else {
            0
        };
        let spare = (0..=LANE_DEPTH)
            .map(|_| Measured {
                whole: vec![0.0; width],
                dialogue: vec![0.0; dialogue],
                len: 0,
            })
            .collect();
        Self {
            lane: Lane::new(measuring, "iamf-measure", threads),
            spare,
        }
    }

    /// A unit to fill: one not yet handed over, or the oldest measured.
    pub(crate) fn unit(&mut self) -> Measured {
        self.spare.pop().unwrap_or_else(|| self.lane.recv())
    }

    pub(crate) fn push(&mut self, unit: Measured) {
        self.lane.send(unit);
    }

    /// The measurement, every unit pushed measured.
    pub(crate) fn finish(self) -> Measuring {
        self.lane.into_stage()
    }
}

/// How the summary names the coding.
pub(crate) fn coding(config: &Config) -> String {
    match config.codec {
        Codec::Flac => format!("FLAC {}-bit", config.bits),
        Codec::Lpcm => format!("LPCM {}-bit", config.bits),
        Codec::Opus { bitrate } => format!("Opus at {} kbit/s a channel", bitrate / 1000),
    }
}

/// The summary's loudness and peak lines.
pub(crate) fn report_loudness([folded, native]: [Loudness; 2]) {
    println!(
        "  loudness     {} on 7.1.4, {} on stereo",
        lkfs(native.integrated),
        lkfs(folded.integrated)
    );
    println!(
        "  peaks        {:.1} dBFS sampled, {:.1} dBTP on 7.1.4; {:.1} dBFS, {:.1} dBTP on stereo",
        native.digital_peak, native.true_peak, folded.digital_peak, folded.true_peak
    );
}

/// The summary's last line, and the number of bytes it names.
pub(crate) fn report_written(config: &Config, samples: u64, sample_rate: u32) -> Result<()> {
    let bytes = std::fs::metadata(&config.out)
        .map_err(|e| Error::io(&config.out, e))?
        .len();
    let seconds = samples as f64 / f64::from(sample_rate);
    println!(
        "  wrote        {}, {bytes} bytes, {:.0} kbit/s",
        config.out.display(),
        bytes as f64 * 8.0 / seconds / 1000.0
    );
    Ok(())
}

/// Render the next bed while the previous unit's substreams are coded.
/// Each buffer and any read error reach the writer in source order.
struct Bed {
    source: Source,
    following: Following,
    input_scale: f64,
    quantiser: Quantiser,
    levels: Levels,
    raw: Vec<i32>,
    input: Vec<f32>,
    mixed: Vec<f64>,
    at: u64,
    total: u64,
}

impl Stage for Bed {
    type In = Vec<i32>;
    type Out = Result<Vec<i32>>;

    fn run(&mut self, mut unit: Vec<i32>) -> Self::Out {
        let width = self.following.channels();
        let stride = self.source.channels();
        let want = (self.total - self.at).min((unit.len() / width) as u64) as usize;
        let got = if want == 0 {
            0
        } else {
            match self.source.fill(&mut self.raw, want) {
                Ok(got) => got,
                Err(error) => {
                    // Ignore queued requests after the first failed read.
                    self.total = self.at;
                    return Err(error);
                }
            }
        };
        if got < want {
            self.total = self.at + got as u64;
        }
        unit.truncate(got * width);
        if got == 0 {
            return Ok(unit);
        }
        let input = &mut self.input[..got * stride];
        for (x, &r) in input.iter_mut().zip(&self.raw) {
            *x = (f64::from(r) * self.input_scale) as f32;
        }
        let mixed = &mut self.mixed[..unit.len()];
        mixed.fill(0.0);
        self.following.render(input, stride, got, self.at, mixed);
        self.quantiser
            .code_block(mixed, &mut unit, &mut self.levels);
        self.at += got as u64;
        Ok(unit)
    }
}

pub fn run(config: Config) -> Result<()> {
    run_on(config, true)
}

/// [`run`], the measurement and the substreams on threads of their own when
/// `threads`, or all on the caller's.
pub(crate) fn run_on(config: Config, threads: bool) -> Result<()> {
    if config.objects.is_some() {
        return crate::iamf_objects::run(config, threads);
    }
    let path = config.input.as_path();
    let source = Source::open(path, config.mono_prefix.as_deref())?;
    // Creating the output truncates it, and every file of the input is still
    // to be read: refuse one that is the input, before any work is done.
    hz_io::paths::refuse_inputs(source.files(), &config.out)?;
    let format = *source.pcm_format();
    if format.sample_format == SampleFormat::Float {
        return Err(Error::unsupported(
            path,
            "floating-point audio; the master formats this reads are integer PCM",
        ));
    }
    let input_scale = 1.0 / f64::from(1u32 << (format.bits_per_channel - 1));
    let sample_rate = source.sample_rate();
    let stride = source.channels();

    let layout = Layout::surround_7_1_4();
    let coded = hz_iamf::layout::SEVEN_ONE_FOUR;
    debug_assert_eq!(layout.speakers, coded.labels);
    let width = layout.channels();
    let lfe = layout.index_of("LFE1").expect("7.1.4 has an LFE");

    // Every track to a source of the mixdown, in the master's order: a bed
    // channel to its speaker, or — one 7.1.4 does not have, a wide, a top
    // side — an object that never moves from its speaker; an object on its
    // path.
    let mut following = Following::new(Mixdown::new(&layout)?);
    let (mut routed, mut placed, mut objects) = (0usize, 0usize, 0usize);
    let mut parts = parts_of(path, &source)?;
    let mut restate = vec![false; parts.len()];
    if config.curves {
        let (done, which) = curve_parts(&mut parts, source.sample_rate());
        eprintln!("note: {done}");
        restate = which;
    }
    for (part, restate) in parts.into_iter().zip(restate) {
        match part {
            Part::Lfe { channel } => {
                following.mixdown().speaker(channel, lfe);
                routed += 1;
            }
            Part::Bed {
                channel,
                name,
                position,
            } => {
                let label = hz_core::speakers::by_master_name(name).map_or(name, |s| s.label);
                let mixdown = following.mixdown();
                if let Some(speaker) = layout.index_of(label) {
                    mixdown.speaker(channel, speaker);
                    routed += 1;
                } else {
                    let index = mixdown.object(channel);
                    mixdown.update(
                        index,
                        &Keyframe {
                            position,
                            ..Keyframe::default()
                        },
                    );
                    placed += 1;
                }
            }
            Part::Object {
                channel, keyframes, ..
            } => {
                if restate {
                    let short = short_ramps(&keyframes, SPAN, source.frames());
                    following.object(channel, &short);
                } else {
                    following.object(channel, &keyframes);
                }
                objects += 1;
            }
        }
    }
    if routed + placed + objects == 0 {
        return Err(Error::unsupported(path, "nothing in it to render"));
    }

    let mut writer = open(&config, sample_rate, vec![Element::Channels(coded)])?
        .with_rendered_opus_batch(coding_threads(threads), config.opus_batch);

    let frame = config.frame;
    let total = config
        .frames
        .map_or(source.frames(), |limit| limit.min(source.frames()));
    let mut progress = Progress::new(config.progress, total);

    let quantiser = Quantiser::bits(config.bits);
    let full_scale = quantiser.full_scale();
    // On one or two CPUs the writer and measurement already compete
    // for the available cores. Render inline there, with a single buffer.
    let overlap = threads && std::thread::available_parallelism().is_ok_and(|n| n.get() > 2);
    let mut render = Lane::new(
        Bed {
            source,
            following,
            input_scale,
            quantiser,
            levels: Levels::default(),
            raw: vec![0; frame * stride],
            input: vec![0.0; frame * stride],
            mixed: vec![0.0; frame * width],
            at: 0,
            total,
        },
        "iamf-bed",
        overlap,
    );
    let depth = if render.stage().is_some() {
        1
    } else {
        LANE_DEPTH
    };
    for _ in 0..depth {
        render.send(vec![0; frame * width]);
    }

    let measuring = Measuring {
        whole: Measure::new(sample_rate),
        dialogue: None,
    };
    let mut measurer = Measurer::new(measuring, frame * width, threads);

    let mut at = 0u64;
    while at < total {
        let quantised = match render.recv() {
            Ok(unit) => unit,
            Err(e) => {
                // Older units must be written before reporting a read error.
                writer.drain().map_err(|e| Error::io(&config.out, e))?;
                return Err(e);
            }
        };
        let got = quantised.len() / width;
        if got == 0 {
            break;
        }
        let mut measured = measurer.unit();
        for (f, &q) in measured.whole[..got * width].iter_mut().zip(&quantised) {
            *f = (f64::from(q) / full_scale) as f32;
        }
        measured.len = got * width;
        measurer.push(measured);

        writer
            .push(&quantised, &[])
            .map_err(|e| Error::io(&config.out, e))?;
        at += got as u64;
        if let Some(progress) = progress.as_mut() {
            progress.at(at);
        }
        if got < frame {
            break;
        }
        render.send(quantised);
    }
    let levels = render.into_stage().levels;
    if at == 0 {
        return Err(Error::unsupported(path, "no audio to encode"));
    }

    let loudness = measurer.finish().whole.finish();
    let units = writer.units();
    writer
        .finish(loudness)
        .map_err(|e| Error::io(&config.out, e))?;

    let mut parts = Vec::new();
    let plural =
        |n: usize, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
    if objects > 0 {
        parts.push(plural(objects, "object", "objects"));
    }
    if routed > 0 {
        parts.push(format!(
            "{} routed to {}",
            plural(routed, "bed channel", "bed channels"),
            if routed == 1 {
                "its speaker"
            } else {
                "their speakers"
            }
        ));
    }
    if placed > 0 {
        parts.push(format!(
            "{} placed where 7.1.4 has no speaker",
            plural(placed, "bed channel", "bed channels")
        ));
    }
    println!(
        "  programme    {}, rendered to 7.1.4 on the room's cube",
        parts.join(", ")
    );
    println!(
        "  encoded      {units} temporal units of {frame}, {at} samples, {}, {} substreams",
        coding(&config),
        coded.substreams()
    );
    report_loudness(loudness);
    println!(
        "  headroom     {} samples clipped, the bed peaking at {:.2} of full scale before the \
         codec's integers",
        levels.clipped, levels.peak
    );
    if levels.clipped > 0 {
        eprintln!(
            "warning: the render clipped {} samples; the master's objects sum past full scale on \
             7.1.4",
            levels.clipped
        );
    }
    report_written(&config, at, sample_rate)
}

fn decibels(linear: f64) -> f64 {
    20.0 * linear.log10()
}

pub(crate) fn lkfs(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.1} LKFS")
    } else {
        "silence".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use std::path::Path;

    #[test]
    fn stereo_and_peaks_match_the_full_matrix_across_pushes() {
        let layout = hz_iamf::layout::SEVEN_ONE_FOUR;
        let width = layout.labels.len();
        let mut measure = Measure::new(48_000);
        let (mut peak, mut stereo_peak) = (0.0f64, 0.0f64);
        let mut compare = |bed: &[f32]| {
            let mut expected = Vec::new();
            for frame in bed.chunks_exact(width) {
                let (mut left, mut right) = (0.0f64, 0.0f64);
                for (&x, gain) in frame.iter().zip(layout.stereo) {
                    peak = peak.max(f64::from(x).abs());
                    left += f64::from(x) * gain[0];
                    right += f64::from(x) * gain[1];
                }
                stereo_peak = stereo_peak.max(left.abs()).max(right.abs());
                expected.extend([left as f32, right as f32]);
            }
            measure.push(bed);
            assert_eq!(measure.peak.to_bits(), peak.to_bits());
            assert_eq!(measure.stereo_peak.to_bits(), stereo_peak.to_bits());
            assert_eq!(measure.stereo.len(), expected.len());
            for (&actual, want) in measure.stereo.iter().zip(expected) {
                if want.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), want.to_bits());
                }
            }
        };
        compare(&[-0.0; 12]);
        for channel in 0..width {
            let mut frame = [0.0; 12];
            frame[channel] = -1.0;
            compare(&frame);
        }
        let mut samples: Vec<_> = (0..width * 257)
            .map(|i| ((i * 331 % 997) as f32 - 498.0) / 491.0)
            .collect();
        samples.extend([f32::INFINITY, f32::NAN]); // Incomplete frame.
        compare(&samples);
        compare(&[]);
        for value in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            samples[3] = value; // Both gains are zero.
            compare(&samples);
        }
    }

    /// A third of a second and some: sixteen units of 1024 and a short one
    /// to end on, seventeen of Opus's 960.
    const SAMPLES: usize = 16 * 1024 + 300;

    /// How a test codes the master: a name, the codec, the frame, how the
    /// objects travel — rendered to the bed, or as objects with this many
    /// voices rendered into a dialogue element — and the output's extension.
    type Case = (&'static str, Codec, usize, Option<usize>, &'static str);

    fn cases() -> Vec<Case> {
        let mut cases: Vec<Case> = vec![
            ("bed-flac", Codec::Flac, 1024, None, "iamf"),
            ("bed-lpcm", Codec::Lpcm, 1024, None, "iamf"),
            ("objects-flac", Codec::Flac, 1024, Some(0), "mka"),
            ("voices-flac", Codec::Flac, 4096, Some(1), "iamf"),
        ];
        if cfg!(feature = "opus") {
            let opus = Codec::Opus {
                bitrate: OPUS_BITRATE * 1000,
            };
            cases.push((
                "bed-opus-64",
                Codec::Opus { bitrate: 64_000 },
                DEFAULT_FRAME,
                None,
                "iamf",
            ));
            cases.push((
                "bed-opus-32",
                Codec::Opus { bitrate: 32_000 },
                480,
                None,
                "iamf",
            ));
            cases.push(("bed-opus", opus, DEFAULT_FRAME, None, "mka"));
            cases.push(("objects-opus", opus, DEFAULT_FRAME, Some(0), "iamf"));
        }
        cases
    }

    /// `input` coded into `out` as `case` says, the measurement and the
    /// substreams — and with objects the writer — on threads of their own
    /// when `threads`: how the encode ended.
    fn encoded(
        input: &Path,
        out: PathBuf,
        case: &Case,
        threads: bool,
    ) -> std::result::Result<(), String> {
        let (_, codec, frame, voices, _) = *case;
        let config = Config {
            opus_batch: 4,
            input: input.to_path_buf(),
            out,
            frames: None,
            mono_prefix: None,
            codec,
            bits: 24,
            frame,
            headphones: Headphones::Stereo,
            progress: false,
            objects: voices.map(|_| PositionKind::Cart16),
            elements: None,
            overlay: None,
            voices_to_bed: voices.filter(|&n| n > 0),
            overlaying: overlay::Options::default(),
            mixing: Mixing::default(),
            curves: voices.is_some(),
        };
        run_on(config, threads).map_err(|e| e.to_string())
    }

    /// [`encoded`] into `dir`: how the encode ended, and what it wrote.
    fn coded(
        input: &Path,
        dir: &Path,
        case: &Case,
        threads: bool,
    ) -> (std::result::Result<(), String>, Vec<u8>) {
        let (name, .., extension) = *case;
        let out = dir.join(format!("{name}-{threads}.{extension}"));
        let ended = encoded(input, out.clone(), case, threads);
        (ended, std::fs::read(&out).unwrap())
    }

    #[cfg(feature = "opus")]
    #[test]
    fn overlay_outputs_are_opened_only_after_codec_validation() {
        let dir = fixtures::scratch("iamf", "overlay-validation");
        let input = fixtures::master(&dir, 4800);
        let report = dir.join("overlay.jsonl");
        for extension in ["iamf", "mka", "mkv"] {
            let out = dir.join(format!("overlay.{extension}"));
            let encode = |bitrate, frame| {
                let config = Config {
                    opus_batch: 2,
                    input: input.clone(),
                    out: out.clone(),
                    frames: None,
                    mono_prefix: None,
                    codec: Codec::Opus { bitrate },
                    bits: 24,
                    frame,
                    headphones: Headphones::Stereo,
                    progress: false,
                    objects: Some(PositionKind::Cart16),
                    elements: None,
                    overlay: Some(1),
                    voices_to_bed: None,
                    overlaying: overlay::Options {
                        report: Some(report.clone()),
                        // The synthetic bed cannot pan every position accurately.
                        bounds: overlay::Bounds {
                            cost: 0.0,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    mixing: Mixing::default(),
                    curves: false,
                };
                run_on(config, false)
            };
            encode(96_000, 960).unwrap();
            let audio = std::fs::read(&out).unwrap();
            let account = std::fs::read(&report).unwrap();
            assert!(!audio.is_empty());
            assert!(account.starts_with(b"element "));
            encode(32_000, 240).unwrap_err();
            assert_eq!(std::fs::read(&out).unwrap(), audio);
            assert_eq!(std::fs::read(&report).unwrap(), account);
            for (bitrate, frame) in [(32_000, 960), (48_000, 480)] {
                std::fs::write(&report, b"old report").unwrap();
                encode(bitrate, frame).unwrap();
                assert_ne!(std::fs::read(&out).unwrap(), audio);
                assert!(std::fs::read(&report).unwrap().starts_with(b"element "));
            }
        }
    }

    /// The temporal units in a standalone sequence: its temporal delimiters.
    fn units(bytes: &[u8]) -> usize {
        let mut at = 0;
        let mut delimiters = 0;
        while at < bytes.len() {
            let header = bytes[at];
            at += 1;
            let (mut size, mut shift) = (0usize, 0);
            loop {
                let b = bytes[at];
                at += 1;
                size |= usize::from(b & 0x7f) << shift;
                if b & 0x80 == 0 {
                    break;
                }
                shift += 7;
            }
            if header >> 3 == 4 {
                delimiters += 1;
            }
            at += size;
        }
        delimiters
    }

    /// The measurement on a thread of its own, the substreams on theirs and,
    /// with objects, the writer on its own write what one thread writes: the
    /// same bytes, a bed or objects, every codec, standalone or in Matroska,
    /// the loudness patched in at the end the same.
    #[test]
    fn the_threads_write_what_one_thread_writes() {
        let dir = fixtures::scratch("iamf", "threads");
        let input = fixtures::master(&dir, SAMPLES);
        for case in cases() {
            let [(inline, alone), (threaded, beside)] =
                [false, true].map(|threads| coded(&input, &dir, &case, threads));
            let (name, ..) = case;
            assert_eq!(inline, Ok(()), "{name}");
            assert_eq!(threaded, Ok(()), "{name}");
            assert!(!alone.is_empty(), "{name}");
            assert!(alone == beside, "{name}: the same sequence on threads");
        }
    }

    /// Objects the fold tests' master has, beside its 7.1 bed, and the object
    /// elements they are folded into.
    const FOLDED_OBJECTS: u32 = 7;
    const FOLDED_INTO: usize = 4;

    /// `input`'s objects folded ([`FOLDED_INTO`]) into `out`, `frames` of it
    /// when that is given, on threads of their own when `threads`: how the
    /// encode ended.
    fn folded(
        input: &Path,
        out: PathBuf,
        (codec, frame): (Codec, usize),
        frames: Option<u64>,
        threads: bool,
    ) -> std::result::Result<(), String> {
        let config = Config {
            opus_batch: 4,
            input: input.to_path_buf(),
            out,
            frames,
            mono_prefix: None,
            codec,
            bits: 24,
            frame,
            headphones: Headphones::Stereo,
            progress: false,
            objects: Some(PositionKind::Cart16),
            elements: Some(FOLDED_INTO),
            overlay: None,
            voices_to_bed: None,
            overlaying: overlay::Options::default(),
            mixing: Mixing::default(),
            curves: false,
        };
        run_on(config, threads).map_err(|e| e.to_string())
    }

    /// The codecs a fold is coded with in its tests, and their frames.
    fn fold_codecs() -> Vec<(Codec, usize)> {
        let mut codecs = vec![(Codec::Flac, 1024), (Codec::Lpcm, 2048)];
        if cfg!(feature = "opus") {
            codecs.push((Codec::Opus { bitrate: 64_000 }, DEFAULT_FRAME));
        }
        codecs
    }

    /// The fold tests' master, its audio cut to `kept` samples of the ones
    /// its header says it has: its config's path.
    fn folded_master(dir: &Path, kept: Option<usize>) -> PathBuf {
        let input = fixtures::master_of(dir, SAMPLES, FOLDED_OBJECTS);
        if let Some(kept) = kept {
            let audio = dir.join("m.atmos.audio");
            let length = std::fs::metadata(&audio).unwrap().len();
            // The 7.1 bed and the objects, 24 bits each.
            let width = 8 + FOLDED_OBJECTS as usize;
            let missing = ((SAMPLES - kept) * width * 3) as u64;
            std::fs::OpenOptions::new()
                .write(true)
                .open(&audio)
                .unwrap()
                .set_len(length - missing)
                .unwrap();
        }
        input
    }

    /// More objects than elements: the fold, read and placed on lanes of its
    /// own ahead of the loop and mixed on the loop's, writes what one thread
    /// writes — whole, cut short by `--frames` mid-unit, and with audio that
    /// ends before its header says, where it stops with the same error and
    /// the same units left.
    #[test]
    fn a_fold_on_a_lane_of_its_own_writes_what_one_thread_writes() {
        let dir = fixtures::scratch("iamf", "fold");
        let input = folded_master(&dir, None);
        let fold = |out: PathBuf, codec: Codec, frame: usize, frames: Option<u64>, threads| {
            folded(&input, out, (codec, frame), frames, threads)
        };
        let codecs = fold_codecs();
        let mut runs = Vec::new();
        for (n, &(codec, frame)) in codecs.iter().enumerate() {
            for frames in [None, Some(5 * 1024 + 77)] {
                let made = [false, true].map(|threads| {
                    let out = dir.join(format!("fold-{n}-{frames:?}-{threads}.iamf"));
                    let ended = fold(out.clone(), codec, frame, frames, threads);
                    (ended, std::fs::read(&out).unwrap())
                });
                assert_eq!(made[0].0, Ok(()), "{codec:?} {frames:?}");
                assert_eq!(made[1].0, Ok(()), "{codec:?} {frames:?}");
                assert!(
                    made[0].1 == made[1].1,
                    "{codec:?} {frames:?}: the same sequence"
                );
                runs.push(made[0].1.len());
            }
        }
        assert!(runs.iter().all(|&len| len > 0));

        // Cut in the sixth unit of 1024.
        let dir = fixtures::scratch("iamf", "fold-cut");
        let input = folded_master(&dir, Some(5 * 1024 + 300));
        let alone = dir.join("cut-false.iamf");
        let inline = folded(&input, alone.clone(), (Codec::Flac, 1024), None, false);
        assert!(inline.is_err(), "the read fails");
        let alone = std::fs::read(&alone).unwrap();
        assert!(units(&alone) > 0, "the units before it written");
        for run in 0..8 {
            let beside = dir.join("cut-true.iamf");
            let threaded = folded(&input, beside.clone(), (Codec::Flac, 1024), None, true);
            assert_eq!(threaded, inline, "run {run}: said the same way");
            assert!(
                alone == std::fs::read(&beside).unwrap(),
                "run {run}: the same units left"
            );
        }

        // `--frames` stops the encode in the sixth unit of 1024, and the
        // audio ends a few blocks past what one thread reads for it: the
        // reading, a few blocks ahead, may meet the end, and nothing comes of
        // it — the encode ends as one thread ends it, the same units written.
        let dir = fixtures::scratch("iamf", "fold-past");
        let input = folded_master(&dir, Some(10 * 1024 + 300));
        for (n, codec) in fold_codecs().into_iter().enumerate() {
            let frames = Some(5 * 1024 + 77);
            let alone = dir.join(format!("past-{n}-false.iamf"));
            let inline = folded(&input, alone.clone(), codec, frames, false);
            assert_eq!(
                inline,
                Ok(()),
                "{codec:?}: one thread reads short of the end"
            );
            let alone = std::fs::read(&alone).unwrap();
            for run in 0..8 {
                let beside = dir.join(format!("past-{n}-true.iamf"));
                let threaded = folded(&input, beside.clone(), codec, frames, true);
                assert_eq!(threaded, inline, "{codec:?}, run {run}");
                assert!(
                    alone == std::fs::read(&beside).unwrap(),
                    "{codec:?}, run {run}: the same sequence"
                );
            }
        }
    }

    /// Audio that ends before its header says, in the sixth unit of 1024:
    /// the encode stops there with the same error, on threads or not, and
    /// leaves the same units — the five read whole.
    #[test]
    fn a_read_that_fails_stops_the_encode_where_one_thread_stops() {
        const CUT: usize = 5 * 1024 + 300;
        let dir = fixtures::scratch("iamf", "cut");
        let input = fixtures::master(&dir, SAMPLES);
        let audio = dir.join("m.atmos.audio");
        let length = std::fs::metadata(&audio).unwrap().len();
        // Ten channels of 24 bits.
        let missing = ((SAMPLES - CUT) * 10 * 3) as u64;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&audio)
            .unwrap()
            .set_len(length - missing)
            .unwrap();
        for case in cases() {
            let (name, _, frame, _, extension) = case;
            if !matches!(frame, 1024 | DEFAULT_FRAME) {
                continue;
            }
            let (inline, alone) = coded(&input, &dir, &case, false);
            assert!(inline.is_err(), "{name}: the read fails");
            if extension == "iamf" {
                assert_eq!(units(&alone), CUT / frame, "{name}: the units read whole");
            }
            for run in 0..8 {
                let (threaded, beside) = coded(&input, &dir, &case, true);
                assert_eq!(threaded, inline, "{name}, run {run}: said the same way");
                assert!(alone == beside, "{name}, run {run}: the same units left");
            }
        }
    }

    /// A write that fails — the output a full device — stops the encode
    /// where one thread stops, on threads as on one: at the first push that
    /// fails, before the read that would fail in the fourth unit. Units of
    /// 1024 FLAC or LPCM samples outgrow the output's buffer at the first
    /// push; Opus packets fill it a few units in, so there either may come
    /// first, but the same one on threads.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_write_that_fails_stops_the_encode_where_one_thread_stops() {
        const CUT: usize = 3 * 1024 + 300;
        let dir = fixtures::scratch("iamf", "full");
        let input = fixtures::master(&dir, SAMPLES);
        let audio = dir.join("m.atmos.audio");
        let length = std::fs::metadata(&audio).unwrap().len();
        let missing = ((SAMPLES - CUT) * 10 * 3) as u64;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&audio)
            .unwrap()
            .set_len(length - missing)
            .unwrap();
        let full = PathBuf::from("/dev/full");
        for case in cases() {
            let (name, codec, frame, ..) = case;
            let inline = encoded(&input, full.clone(), &case, false);
            assert!(inline.is_err(), "{name}");
            if frame == 1024 && !matches!(codec, Codec::Opus { .. }) {
                assert!(
                    inline
                        .as_ref()
                        .is_err_and(|e| e.contains("No space left on device")),
                    "{name}: the write first, as one thread meets it: {inline:?}"
                );
            }
            for run in 0..8 {
                let threaded = encoded(&input, full.clone(), &case, true);
                assert_eq!(threaded, inline, "{name}, run {run}");
            }
        }

        // And a fold, its blocks read and placed ahead of the writer: the
        // failure the reading meets ahead of the push that fails is held
        // with its block, which the encode never takes.
        let dir = fixtures::scratch("iamf", "full-fold");
        let input = folded_master(&dir, Some(CUT));
        for codec in fold_codecs() {
            let inline = folded(&input, full.clone(), codec, None, false);
            assert!(inline.is_err(), "{codec:?}");
            if codec == (Codec::Flac, 1024) {
                assert!(
                    inline
                        .as_ref()
                        .is_err_and(|e| e.contains("No space left on device")),
                    "a fold: the write first, as one thread meets it: {inline:?}"
                );
            }
            for run in 0..8 {
                let threaded = folded(&input, full.clone(), codec, None, true);
                assert_eq!(threaded, inline, "a fold, {codec:?}, run {run}");
            }
        }
    }
}
