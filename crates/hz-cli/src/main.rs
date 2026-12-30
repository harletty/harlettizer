//! The `harlettizer` command line.

mod ac3;
mod ac4;
mod batch;
mod convert;
#[cfg(test)]
mod curves_tests;
mod dts;
mod encode;
#[cfg(test)]
mod fixtures;
mod iamf;
mod iamf_objects;
mod joc;
mod lane;
mod stop;
mod trace;

use clap::{Parser, Subcommand};
use hz_programme::mix::{self, Headroom, Mixing};
use hz_programme::overlay;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Whether `out` names a Matroska file, which a command then writes its
/// stream into as the one track.
pub(crate) fn is_matroska(out: &Path) -> bool {
    out.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mka") || e.eq_ignore_ascii_case("mkv"))
}

#[derive(Parser)]
#[command(
    name = "harlettizer",
    about = "An open encoding engine for immersive audio",
    version
)]
struct Cli {
    /// Local settings file, for what is this machine's rather than the
    /// programme's: the key Evolution frames are signed with.
    ///
    /// Defaults to `$HARLETTIZER_CONFIG`, then
    /// `$XDG_CONFIG_HOME/harlettizer/config.yaml`, then
    /// `~/.config/harlettizer/config.yaml`; a default that is absent is no
    /// settings, a path given here has to exist.
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

// Shared by the three offline encoders. Never select a device implicitly.
// Keep the parser present on CPU-only builds for an actionable error.
#[derive(Debug, Clone, Copy, Default, clap::Args)]
struct Acceleration {
    #[arg(long, value_name = "BACKEND", value_parser = parse_backend, help = gpu_help())]
    gpu: Option<Backend>,
    /// Compare intermediate GPU results with the CPU (slow).
    #[arg(long, requires = "gpu")]
    gpu_verify: bool,
}

#[derive(Debug, Clone, Copy)]
enum Backend {
    #[cfg(feature = "hip")]
    Hip,
    #[cfg(feature = "cuda")]
    Cuda,
}

/// The backends of this build, by the names `--gpu` takes: the only ones the
/// help and the errors offer.
const BACKENDS: &[(&str, Backend)] = &[
    #[cfg(feature = "hip")]
    ("hip", Backend::Hip),
    #[cfg(feature = "cuda")]
    ("cuda", Backend::Cuda),
];

/// What this build has, in words.
fn compiled() -> String {
    if BACKENDS.is_empty() {
        return "no GPU backend".into();
    }
    let names: Vec<_> = BACKENDS.iter().map(|(name, _)| *name).collect();
    names.join(" or ")
}

fn gpu_help() -> String {
    format!(
        "Explicit GPU backend for this encode; this build has {}. AC-3 requires --eac3 --joc",
        compiled()
    )
}

// `--gpu NAME --help` is how a front end asks for a backend: a name this
// refuses fails before the help is printed. `docs/gpu.md` promises it.
fn parse_backend(name: &str) -> Result<Backend, String> {
    if let Some((_, backend)) = BACKENDS.iter().find(|(known, _)| *known == name) {
        return Ok(*backend);
    }
    let has = compiled();
    Err(match name {
        "hip" | "cuda" => format!(
            "this build has {has}; {name} takes one built with --features {name} (docs/gpu.md)"
        ),
        _ => format!("unknown GPU backend; this build has {has}"),
    })
}

impl Acceleration {
    fn request(self) -> Option<bool> {
        self.gpu.map(|_| self.gpu_verify)
    }
}

#[derive(Subcommand)]
enum Command {
    /// Run sequential encode jobs on stdin (HZB1).
    ///
    /// Each line is a JSON array starting with "encode", followed by its
    /// arguments. Each output stream ends a job with NUL, HZB1, a space,
    /// and OK or ERROR on a line. EOF closes the session.
    EncodeBatch {
        /// Release device allocations between jobs, keeping the process alive.
        #[arg(long)]
        no_reuse: bool,
    },
    /// Convert between a master file set and an ADM BW64 file.
    ///
    /// The direction is taken from the input: a `.atmos` config in, a BW64
    /// file out; a BW64 file in, a master set out.
    Convert {
        /// The master set's `.atmos` config, or an ADM BW64 file.
        input: PathBuf,

        /// The BW64 file to write, or the `.atmos` config of the set to write.
        output: PathBuf,

        /// Draw objects' movements as the curves they were before they were
        /// rounded to the steps object metadata codes a position in: see
        /// `docs/curves.md`. An object that never was rounded keeps its path.
        ///
        /// A converted file has positions of any precision, so nothing of the
        /// curve is lost on the way.
        #[arg(long)]
        curves: bool,

        /// Which presentation of the master set to convert.
        #[arg(long, default_value_t = 0)]
        presentation: usize,
    },

    /// Encode a programme as a TrueHD stream.
    ///
    /// Takes a master set or an ADM BW64 file and writes the immersive
    /// presentation: the elements coded losslessly, and the master's own
    /// object metadata carried in the access units alongside them.
    Encode {
        #[command(flatten)]
        acceleration: Acceleration,
        /// A master set's `.atmos` config, or an ADM BW64 file.
        input: PathBuf,

        /// Write the stream here.
        #[arg(long)]
        out: PathBuf,

        /// Stop after this many frames of audio.
        #[arg(long)]
        frames: Option<u64>,

        /// Draw objects' movements as the curves they were before they were
        /// rounded to the steps object metadata codes a position in: see
        /// `docs/curves.md`. An object that never was rounded keeps its
        /// path.
        ///
        /// The stream then states every position five times more finely, by the
        /// extended object element: a decoder that does not know it plays the
        /// nearest step.
        #[arg(long)]
        curves: bool,

        /// Read the master's audio from one mono WAV per waveform,
        /// `<PREFIX>_<n>.wav` with n from 0 in the master's own order (its
        /// bed, then its objects), rather than from the interleaved file its
        /// header names.
        ///
        /// For a master that is being made rather than one that was
        /// delivered: decoded (`harletty decode --mono-prefix` writes exactly
        /// this), re-voiced, re-mixed. Interleaving the waveforms only for
        /// this to read them back apart costs a copy of the programme — tens
        /// of gigabytes for a film. Every file must be mono integer PCM of
        /// one rate, one width and one length. Only for a master set.
        #[arg(long, value_name = "PREFIX")]
        mono_prefix: Option<PathBuf>,

        /// Search less hard: one second-filter design, decided at every
        /// other restart.
        ///
        /// About a quarter off the time here, for a fraction of a per cent of
        /// stream — the encoder alone halves, but a master set's fold,
        /// metadata and I/O are work this does not touch. Measured in
        /// `docs/encode.md`.
        #[arg(long)]
        fast: bool,

        /// Search harder: choose each channel's filters over a whole restart
        /// interval at once, rather than a block at a time.
        ///
        /// A smaller stream for a longer encode, decoding to the same
        /// samples. Measured in `docs/encode.md`.
        #[arg(long, conflicts_with = "fast")]
        thorough: bool,

        /// Fold the master's objects into this many elements, rather than
        /// giving each object one of its own.
        ///
        /// A delivery bitstream carries twelve, fourteen or sixteen. Without
        /// this the stream is one element per object, which only works because
        /// every master to hand is already the output of somebody else's
        /// clustering.
        #[arg(long, value_name = "ELEMENTS")]
        cluster: Option<usize>,

        /// Keep the master's elements exactly as they are and pan its last
        /// this-many objects onto them.
        ///
        /// For a programme being re-voiced: the master carries the original's
        /// elements, in the original's order and with the original's metadata,
        /// and after them the new sources — a dubbed dialogue, one object per
        /// channel of the track it came from. This says how many of the
        /// trailing objects are those sources; everything before them is an
        /// element and is kept.
        ///
        /// What it buys over `--cluster`: the elements' metadata is the
        /// master's element for element, and an element no source reaches is
        /// *copied* — not mixed, not rounded, the same samples it arrived as.
        /// Handing the whole scene to `--cluster` instead re-places and
        /// re-quantises every element, including the ones nothing was added
        /// to, and lets a source pull a real element away from where the
        /// original put it.
        ///
        /// Mutually exclusive with `--cluster`. See `docs/encode.md`.
        #[arg(long, value_name = "SOURCES", conflicts_with = "cluster")]
        overlay: Option<usize>,

        #[command(flatten)]
        overlaid: OverlayArgs,

        #[command(flatten)]
        mixing: MixArgs,

        /// Passes of the search that places each element where the fold's own
        /// cost is lowest, rather than where the clustering of directions put
        /// it. Zero declines it.
        ///
        /// Only means anything with `--cluster`. It is worth about a fifth of
        /// what the fold costs — 0.044 to 0.036 on a forty-object scene into
        /// twelve elements — and about a twentieth of the stream, because a
        /// better fold spreads an object over more elements and a denser
        /// mixture is harder to code losslessly. Nothing either way on a
        /// master that is not really folded.
        ///
        /// Four is where the error stops falling; the clustering costs 58 µs a
        /// block at zero and 268 at four, which over a two-hour programme is
        /// 48 s against the encoder's own 21 minutes. See `docs/clustering.md`.
        #[arg(long, value_name = "PASSES", default_value_t = hz_cluster::place::PASSES)]
        fold_search: usize,

        /// What a fold does with a bed channel other than the LFE: `pinned`,
        /// an element of its own at its speaker's place; `free`, an object
        /// of the bed class that shares the elements with the rest; or
        /// `auto`, pinned while every object can still have an element
        /// beside the bed and free otherwise.
        ///
        /// Only means anything with `--cluster`; without it a bed other than
        /// the LFE is refused. See `docs/clustering.md`.
        #[arg(long, value_name = "RULE", default_value = "auto")]
        beds: String,

        /// Blocks *behind* the one being placed whose energies steady it.
        ///
        /// The fold is steered by a window of blocks around the one it is
        /// placing rather than by that block alone — see
        /// `hz_cluster::smooth`. The blocks ahead are what an offline encoder
        /// can afford and are always taken; the blocks behind are a hold, and
        /// they are nought by default because on the synthesised scenes of
        /// `docs/clustering.md` they cost error on a contested twelve-element
        /// fold.
        ///
        /// On a real contested fold they do not: measured on a programme
        /// folded from fifteen objects into twelve elements, two blocks
        /// behind take better than a third off the excursions where an
        /// element leaves its place and comes back within a tenth of a
        /// second, for a mean error that does not move. So the window is a
        /// knob rather than a constant until a listening settles it. Only
        /// means anything with `--cluster`.
        #[arg(long, value_name = "N", default_value_t = hz_cluster::smooth::SMOOTHING.behind)]
        smooth_behind: usize,

        /// How much better somewhere else has to be before an element goes
        /// there, as a fraction of what staying costs.
        ///
        /// The dead band of `hz_cluster::place::HOLDING`. An element keeps
        /// the position it had unless the best place the fold's own cost can
        /// find beats staying by this much; it is not a cap on travel — that
        /// was built, measured and rejected — so the element stays exactly
        /// where it was or goes the whole way.
        ///
        /// Measured on a programme folded one element short of its sources,
        /// the shipped quarter takes the elements' wobble — leaving a place
        /// and coming back inside the two tenths of a second the ear takes to
        /// hear a movement — from 3.63 % of the windows an element is heard
        /// in to 0.84 %, for an error that does not move. What it costs is
        /// flips: the fit routes objects through a slightly stale position,
        /// so an element's active set changes oftener, and `--smooth-behind`
        /// is what pays that back. Nought turns the band off, which is how
        /// the two are told apart by ear. Only means anything with
        /// `--cluster`.
        #[arg(long, value_name = "FRACTION", default_value_t = hz_cluster::place::HOLDING)]
        fold_hold: f64,

        /// `measured`, a gain in decibels, or `off`.
        ///
        /// A decoder asked for compressed output applies the stream's dynamic
        /// range word; without one it has nothing to apply, which is what
        /// every stream this wrote before said. Zero — the default — states
        /// unity: no reduction asked for, which is a stated profile rather
        /// than an absent one.
        ///
        /// It is zero and not a curve because A/52 specifies the wire format
        /// of a gain and the intent behind it and stops there. The named
        /// characteristics are the reference encoder's own, and matching them
        /// means measuring them. See `docs/drc.md`.
        // `allow_hyphen_values`, or a negative gain — which is the only kind a
        // reduction is — reads as another flag and the command refuses it.
        #[arg(
            long,
            value_name = "MODE",
            default_value = "measured",
            allow_hyphen_values = true
        )]
        drc: String,

        /// Make the stream carry real folds: a decoder stopping after any
        /// substream is handed a 2.0, a 5.1 or a 7.1 rather than the leading
        /// elements.
        ///
        /// The channels stop being the elements and become a hierarchy of
        /// presentations — the first two carry the stereo fold itself, the next
        /// four what the 5.1 adds, and so on — with the last substream
        /// declaring what turns them back into elements. A full decode is
        /// unchanged and still lossless, and is checked against a real decoder.
        ///
        /// 🔴 Off by default because it cannot always be done. The cascade that
        /// builds the hierarchy amplifies what it is given — up to twice, and
        /// it declines past that — and the codec's domain is twenty-four bits,
        /// so a programme mixed near full scale has nowhere to put it and the
        /// stream is written without one. See `docs/mlp.md`.
        #[arg(long)]
        presentations: bool,

        /// Refuse the stream if any restart interval carries the leading
        /// elements in place of the folds `--presentations` asks for.
        ///
        /// Without it such an interval is written anyway, still lossless, and
        /// the summary lists it with the reason. With it the encode still runs
        /// to the end and lists them, and then fails, leaving what it wrote
        /// in place: for a caller whose partial decoders must hear the 2.0,
        /// 5.1 and 7.1 everywhere. See `docs/encode.md`.
        #[arg(long, requires = "presentations")]
        strict_presentations: bool,

        /// Report how far along the encode is, on standard error.
        ///
        /// One `progress <percent>%` line each time the whole percent
        /// changes, so at most a hundred of them however long the programme
        /// is. For a caller driving a progress bar; the summary still goes to
        /// standard output and says nothing about it.
        #[arg(long)]
        progress: bool,
    },

    /// Render a programme to 5.1 or stereo and code it as AC-3.
    ///
    /// The master's bed channels are routed to their speakers and its objects
    /// panned on the room's cube, as `iamf` renders them, onto the layout
    /// asked for; the render is coded as an AC-3 elementary stream, with the
    /// channel coupling, exponent strategy and bit allocation of FFmpeg's
    /// encoder. A decoder's output lags the input by 256 samples. See
    /// `docs/ac3.md`.
    Ac3 {
        #[command(flatten)]
        acceleration: Acceleration,
        /// A master set's `.atmos` config, or an ADM BW64 file.
        input: PathBuf,

        /// Write the elementary stream here.
        #[arg(long)]
        out: PathBuf,

        /// Stop after this many frames of audio.
        #[arg(long)]
        frames: Option<u64>,

        /// Read the master's audio from one mono WAV per waveform; see
        /// `encode --mono-prefix`.
        #[arg(long, value_name = "PREFIX")]
        mono_prefix: Option<PathBuf>,

        /// `5.1` or `2.0`.
        #[arg(long, default_value = "5.1")]
        layout: String,

        /// Kilobits a second, an AC-3 rate from 32 to 640 — or with `--eac3`
        /// any rate up to 1024; 448 for 5.1 and 192 for stereo unless asked.
        #[arg(long, value_name = "KBPS")]
        bitrate: Option<u32>,

        /// The dialogue level the stream states, −31 to −1. The loudness
        /// measured on the render is reported beside it.
        #[arg(long, value_name = "DB", default_value_t = -31, allow_hyphen_values = true)]
        dialnorm: i8,

        /// Never couple the high band, even where the encoder would.
        #[arg(long)]
        no_coupling: bool,

        /// Write one independent E-AC-3 substream instead, at any rate a
        /// frame can carry (`--bitrate` in kb/s, up to 1024 at 48 kHz).
        #[arg(long)]
        eac3: bool,

        /// With `--eac3` and 5.1: carry the master's objects and bed channels
        /// as objects too, by joint object coding beside the core, their
        /// positions in the object metadata — at most fifteen of them.
        #[arg(long, requires = "eac3")]
        joc: bool,

        /// Draw objects' movements as the curves they were before they were
        /// rounded to the steps object metadata codes a position in: see
        /// `docs/curves.md`. An object that never was rounded keeps its path.
        ///
        /// With `--joc` the stream then states every position five times more
        /// finely, by the extended object element: a decoder that does not know
        /// it plays the nearest step.
        #[arg(long)]
        curves: bool,

        /// Report progress on standard error.
        #[arg(long)]
        progress: bool,
    },

    /// Write a programme's objects as AC-4, by advanced joint object coding.
    ///
    /// Takes a master set or an ADM BW64 file at 48 kHz. Unless asked
    /// otherwise, up to nine objects and bed channels are each coded as a signal
    /// of its own, and more than that, or more than fifteen folded into so many,
    /// are made from nine signals, or from seven at low rates. At a rate that does
    /// not hold them all they are folded into nine. Their positions are in the
    /// object metadata, and the LFE is beside them. Writes an MP4, or a raw stream
    /// of sync frames when `--out` ends in `.ac4`. See `docs/ac4.md`.
    Ac4 {
        /// A master set's `.atmos` config, or an ADM BW64 file.
        input: PathBuf,

        /// Write the stream here: an `.mp4`, or an `.ac4`. A file that is there
        /// is replaced on Unix, and refused elsewhere. A FIFO takes an `.ac4` only.
        #[arg(long)]
        out: PathBuf,

        /// Stop after this many frames of audio.
        #[arg(long)]
        frames: Option<u64>,

        /// Read the master's audio from one mono WAV per waveform; see
        /// `encode --mono-prefix`.
        #[arg(long, value_name = "PREFIX")]
        mono_prefix: Option<PathBuf>,

        /// Kilobits a second; unless asked, 168 for each signal coded and 24
        /// for the LFE, which is 1536 for nine and the LFE.
        #[arg(long, value_name = "KBPS")]
        bitrate: Option<u32>,

        /// The most objects the stream has, 1 to 15: a master with more is
        /// folded into them, into 3 at least. Up to 9 are a signal each without
        /// `--signals`. Unless asked, 15, and 9 where `--bitrate` is too low
        /// for all there would be.
        #[arg(long, value_name = "N")]
        objects: Option<usize>,

        /// The most signals the audio is coded in, 5 to 9. With fewer signals
        /// than objects, the objects are folded into them, and the stream has
        /// the gains that rebuild each object from them. Unless asked, 9, and 7
        /// where there are more objects than 9 and `--bitrate` is under 640.
        #[arg(long, value_name = "N")]
        signals: Option<usize>,

        /// Where objects are rebuilt from fewer signals: how many decorrelators
        /// give them back the energy above 2 kHz that gains alone cannot, 0 to 3. It is noise
        /// that is as loud as what is missing, and less of it where little hides it,
        /// as before an attack. A stream that has a signal for each object has none.
        #[arg(long, value_name = "N", default_value_t = ac4::DEFAULT_DECORRELATORS)]
        decorrelators: usize,

        /// Code the signals as spectrum up to about this many hertz only, 6750
        /// to 21000, and have the decoder make what is above from what is below
        /// (A-SPX); 0 to code all of it. Unless asked, it goes by the rate, and
        /// there is none at the lowest rates, which cannot hold one.
        #[arg(long, value_name = "HZ")]
        crossover: Option<u32>,

        /// The dialogue level the stream states, −31.75 to 0, by which a decoder
        /// sets how loud it plays. Unless asked, it is measured, on 5.1: that
        /// of the voices, or of all of it where there are next to none.
        #[arg(long, value_name = "DB", allow_hyphen_values = true)]
        dialnorm: Option<f64>,

        /// The curves a decoder is told to go by where it narrows the dynamic range,
        /// as a television or a telephone does: film-standard, film-light,
        /// music-standard, music-light or speech; or off, to say none. They take a
        /// few bytes from the sound, which is not narrowed itself.
        #[arg(long, value_name = "CURVES", default_value = "film-light")]
        drc: String,

        /// Encode on this many threads, beside one that reads the programme and one
        /// that measures its level where none is given; with 1 it does all three.
        /// Unless asked, as many as the machine has, up to 4, and at most 64. The
        /// stream is the same on any number.
        #[arg(long, value_name = "N")]
        threads: Option<usize>,

        /// Report progress on standard error.
        #[arg(long)]
        progress: bool,
    },

    /// Render a programme to 5.1, 7.1 or 7.1.4 and write it as DTS-HD Master
    /// Audio — for 7.1.4, with the DTS:X extension's standard profile.
    ///
    /// Takes a master set or an ADM BW64 file at 48 kHz. Its bed channels are
    /// routed to their speakers and its objects panned on the room's cube, as
    /// `iamf` renders them. The render is coded losslessly beside a 5.1 core;
    /// for 7.1.4 each height is folded into the corner below it at −3 dB, the
    /// 7.1 that makes coded losslessly at 24 bits, and the heights carried
    /// losslessly in the extension, and a limiter keeps every corner with its
    /// height in it under full scale. Writes a raw elementary stream, or a
    /// Matroska file whose one track is the stream (`A_DTS`) when `--out`
    /// ends in `.mka` or `.mkv`. See `docs/dts.md`.
    Dts {
        #[command(flatten)]
        acceleration: Acceleration,
        /// A master set's `.atmos` config, or an ADM BW64 file.
        input: PathBuf,

        /// Write the stream here: into Matroska if it ends in `.mka` or
        /// `.mkv`, as a raw elementary stream otherwise.
        #[arg(long)]
        out: PathBuf,

        /// Stop after this many frames of audio.
        #[arg(long)]
        frames: Option<u64>,

        /// Read the master's audio from one mono WAV per waveform; see
        /// `encode --mono-prefix`.
        #[arg(long, value_name = "PREFIX")]
        mono_prefix: Option<PathBuf>,

        /// `7.1.4`, the DTS:X standard profile; `7.1`; or `5.1`.
        #[arg(long, default_value = "7.1.4")]
        layout: String,

        /// Bits of the lossless layer: 24, or 16 for 5.1 and 7.1. A 7.1.4
        /// is 24 bits: a height's share of a corner is a 24-bit quantity.
        #[arg(long, default_value_t = 24)]
        bits: u8,

        /// Code the core's subbands with prediction (ADPCM). The lossless
        /// layers are the same either way.
        #[arg(long)]
        adpcm: bool,

        /// A diagnostic for tests on a receiver: which of the channels the
        /// core carries the lossless layer codes as their difference from
        /// it. `cheapest`: each channel of each frame whichever way is
        /// smaller. `always`: all of them on every frame, as reference
        /// streams do, a little larger. `never`: none. The stream decodes
        /// to the same samples whichever it is.
        #[arg(long, value_name = "MODE", default_value_t)]
        core_residual: hz_dca::lossless::CoreResidual,

        /// Report progress on standard error.
        #[arg(long)]
        progress: bool,
    },

    /// Render a programme to a 7.1.4 bed and write it as an IAMF sequence.
    ///
    /// Takes a master set or an ADM BW64 file. Its bed channels are routed to
    /// their speakers and its objects panned on the room's cube, and the bed is
    /// coded losslessly as one channel-based audio element under the IAMF
    /// v1.1 simple profile — what browsers and televisions decode. The mix
    /// presentation states the loudness measured on 7.1.4 and on the stereo
    /// pair a decoder folds it to. The output is a standalone `.iamf` stream,
    /// or a Matroska file whose one track is the sequence (`A_IAMF`) when
    /// `--out` ends in `.mka` or `.mkv`; `docs/iamf.md` has the FFmpeg line
    /// that puts the standalone stream in MP4.
    Iamf {
        /// A master set's `.atmos` config, or an ADM BW64 file.
        input: PathBuf,

        /// Write the stream here: into Matroska if it ends in `.mka` or
        /// `.mkv`, as a standalone IAMF stream otherwise.
        #[arg(long)]
        out: PathBuf,

        /// Stop after this many frames of audio.
        #[arg(long)]
        frames: Option<u64>,

        /// Draw objects' movements as the curves they were before they were
        /// rounded to the steps object metadata codes a position in: see
        /// `docs/curves.md`. An object that never was rounded keeps its path.
        #[arg(long)]
        curves: bool,

        /// Read the master's audio from one mono WAV per waveform; see
        /// `encode --mono-prefix`.
        #[arg(long, value_name = "PREFIX")]
        mono_prefix: Option<PathBuf>,

        /// `flac`, lossless and about half the size; `lpcm`, the samples as
        /// they are; or `opus`, lossy, what a browser or YouTube is sent —
        /// only in a build with the `opus` feature.
        #[arg(long, default_value = "flac")]
        codec: String,

        /// Bits a sample for the lossless codecs: 16 or 24, and 32 for
        /// LPCM. FLAC stops at 24 because the decoders in use do. Opus has
        /// no depth, and takes the bed at 24.
        #[arg(long)]
        bits: Option<u32>,

        /// Opus only, in kbit/s per channel. A coupled pair is
        /// coded at twice it and the LFE at a quarter, so the default, 96,
        /// puts a 7.1.4 at about 1.08 Mbit/s. YouTube's IAMF streams run at
        /// about 46. Each Opus substream gets at least 12 kbit/s.
        #[arg(long, value_name = "KBPS")]
        bitrate: Option<u32>,

        /// Opus only. Group 1 to 16 temporal units per worker dispatch.
        /// The default of 2 buffers up to four units. Use 1 to wait for
        /// each unit to be written before submitting the next. FLAC's
        /// units go two at a time, on threads.
        #[arg(long, value_name = "UNITS", value_parser = clap::value_parser!(u8).range(1..=16),
              default_value_if("codec", "opus", "2"))]
        opus_batch: Option<u8>,

        /// Samples per channel in one temporal unit. The default gives
        /// 20 ms at 48 kHz. For FLAC this sets the block size (up to 4608).
        /// Use 4096 for the previous lossless default. Opus accepts 480,
        /// 960, 1920 or 2880.
        #[arg(long, value_name = "SAMPLES", default_value_t = iamf::DEFAULT_FRAME)]
        frame_size: usize,

        /// What a decoder playing to headphones does with the bed:
        /// `stereo`, the same fold as for two loudspeakers, or `binaural`,
        /// its own binaural renderer.
        #[arg(long, default_value = "stereo")]
        headphones: String,

        /// Carry the master's objects as IAMF v2.0 objects — each its own
        /// element, its path as position parameter blocks — rather than
        /// rendering them to a 7.1.4 bed. The master's bed channels, the LFE
        /// among them, travel as one channel-based element on the smallest
        /// IAMF layout that has them all; a bed channel no IAMF layout has (a
        /// top side, a wide) as an object that stands at its speaker. At most
        /// twenty-eight channels in all. Few decoders read v2.0 yet.
        #[arg(long)]
        objects: bool,

        /// With `--objects`: how positions are coded. `cart16`, the master's
        /// cube coordinates to a sixty-five-thousandth; `cart8`, to a
        /// hundred-and-twenty-seventh, for a third of the metadata; or
        /// `polar`, the cube put onto the sphere by BS.2127's conversion.
        #[arg(long, value_name = "CODING", default_value = "cart16")]
        positions: String,

        /// With `--objects`: the most object elements to carry — what is left
        /// of twenty-eight channels beside the bed element unless asked,
        /// seventeen beside an LFE element to stay within advanced-1. A master
        /// with more objects than this has them folded into this many
        /// elements, block by block, by the same clustering `encode --cluster`
        /// uses.
        #[arg(long, value_name = "N", conflicts_with = "overlay")]
        elements: Option<usize>,

        /// With `--objects`: keep the master's elements exactly as they are and
        /// pan its last this-many objects onto them — `encode --overlay`, the
        /// same computation, written as IAMF.
        ///
        /// For a programme being re-voiced: everything before the last K
        /// objects is an element and is kept — its bed as the bed element, its
        /// objects as object elements with the master's own paths — and the K
        /// sources (a dubbed dialogue, one object per channel of the track it
        /// came from) are panned onto them by `hz_cluster::overlay`, under the
        /// same guards, which refuse the encode as `encode` does. An element
        /// no source reaches is copied, not mixed. The sequence carries as many
        /// elements as the master brought, within IAMF's own limits. See
        /// `docs/iamf.md`.
        #[arg(
            long,
            value_name = "SOURCES",
            requires = "objects",
            conflicts_with = "voices_to_bed"
        )]
        overlay: Option<usize>,

        /// With `--objects`: render the master's last this-many objects — the
        /// dubbed voices — into a dialogue element of their own, on the room's
        /// cube as the bed mode renders, and carry the rest — the M&E — as
        /// `--objects` alone does, its bed as its bed element.
        ///
        /// The dialogue element's layout is the smallest that holds where the
        /// voices go. The mix presentation labels it `Dialogue`, lets a
        /// listener move it 12 dB either way (an IAMF v2.0 element gain
        /// offset), and states the loudness anchored on dialogue — the element
        /// alone, measured as the mix is. See `docs/iamf.md`.
        #[arg(long, value_name = "VOICES", requires = "objects")]
        voices_to_bed: Option<usize>,

        #[command(flatten)]
        overlaid: OverlayArgs,

        #[command(flatten)]
        mixing: MixArgs,

        /// Report how far along the encode is, on standard error.
        #[arg(long)]
        progress: bool,
    },
}

/// What shapes an overlay beyond which sources it has: its guards, whether a
/// source may take a spare element, and the account of what it did. The same
/// flags, with the same defaults, on `encode` and on `iamf --objects`, because
/// it is the same computation whichever stream it is written into.
#[derive(clap::Args)]
struct OverlayArgs {
    /// How far a fit confined to the bed elements may land from a source,
    /// as a fraction of what the source radiates, before the moving
    /// elements are let in. Zero declines the preference and fits over
    /// every element.
    ///
    /// A bed is still and a dynamic element is wherever the mix put it
    /// this block, so a static source carried by a moving element is
    /// rendered somewhere different every block although it never asked to
    /// move. Preferring the beds is what stops that, and the default is one
    /// step back from where it would start deciding anything: over a 7.1
    /// bed everything the floor ring covers costs under a tenth and
    /// anything with height costs over a half. Only means anything with
    /// `--overlay`. See `hz_cluster::overlay`.
    #[arg(long, value_name = "REACH", default_value_t = hz_cluster::overlay::BEDS_FIRST, allow_hyphen_values = true)]
    overlay_beds: f64,

    /// Refuse the encode if a source ends up more than this many degrees
    /// from where it asked to be, on more than a twentieth of the blocks
    /// it is judged in or for an unbroken run of more than two seconds.
    /// A source is judged where it is audible and not masked: see
    /// `--overlay-masking`.
    ///
    /// Thirty degrees is not a localisation bound — it is far past one.
    /// It is the point at which a voice is in a different part of the room
    /// from the picture, which is what a dub cannot ship with; half of it
    /// is remarked on instead, which is about where the rear blur stops
    /// forgiving. Nought declines the guard.
    #[arg(long, value_name = "DEGREES", default_value_t = overlay::OVERLAY_DRIFT)]
    overlay_drift: f64,

    /// Leave a source out of the drift, spread and no-carrier guards in a
    /// block where it is more than this many decibels under the block's
    /// loudest object, an element or another source.
    ///
    /// Those guards are about where a voice is heard, and a voice this far
    /// under what plays with it is masked: nobody can hear where it is, so
    /// nobody can hear that it is in the wrong place. It is still mixed
    /// and carried exactly as it would be otherwise; only what is counted
    /// against it changes. Twenty is an estimate from what masking is known
    /// to do, not a measure. The summary says how many blocks were left
    /// out. Nought judges every audible block.
    #[arg(long, value_name = "DB", default_value_t = overlay::OVERLAY_MASKING)]
    overlay_masking: f64,

    /// Refuse the encode if the strongest element carrying a source holds
    /// less than this fraction of it, on more than a twentieth of the
    /// blocks it is judged in (see `--overlay-masking`).
    ///
    /// Under it the source is diffuse: no one element is rendering it, so
    /// it arrives from everywhere the fit reached and moves whenever any
    /// of those elements does. A half is one element holding three
    /// quarters of the power. Nought declines the guard.
    #[arg(long, value_name = "WEIGHT", default_value_t = overlay::OVERLAY_SPREAD)]
    overlay_spread: f64,

    /// Refuse the encode if more than this percentage of the windows a
    /// source was heard in carry movement nobody asked for.
    ///
    /// The sources of a dub are static, so every out-and-back in where
    /// the carriers put them is the breathing an overlay can produce: a
    /// still voice carried by moving elements. This is the only guard
    /// with a time axis, and so the only one that can see that defect at
    /// all. Nought declines it. See `hz_cluster::motion`.
    #[arg(long, value_name = "PERCENT", default_value_t = overlay::OVERLAY_WOBBLE)]
    overlay_wobble: f64,

    /// Refuse the encode if a source's rendered level is more than this
    /// many decibels from what it asked for, on any presentation, for
    /// more than a twentieth of the blocks it is audible in.
    ///
    /// The case this is for: a voice landed on an element with a small
    /// stereo fold coefficient, which survives 7.1.4 and vanishes in the
    /// downmix. Computed from the geometry rather than from the audio —
    /// what a source comes out at on a presentation is a linear function
    /// of its weights and the elements' positions — so it is exact rather
    /// than estimated. Nought declines the guard.
    #[arg(long, value_name = "DB", default_value_t = overlay::OVERLAY_LEVEL)]
    overlay_level: f64,

    /// Refuse the encode if the worst source's fold costs more than this,
    /// as a fraction of its own gain vector, on more than a twentieth of
    /// the blocks it is audible in.
    ///
    /// `hz_cluster::metric`'s own measure, restricted to the sources; the
    /// elements are not in it, since an overlay does not fold them.
    /// Nought declines the guard.
    #[arg(long, value_name = "ERROR", default_value_t = overlay::OVERLAY_COST)]
    overlay_cost: f64,

    /// Route a source the fit could not place acceptably to the nearest
    /// bed element outright, rather than leaving it where the fit put it.
    /// On by default; `--overlay-fallback false` leaves the fit alone.
    ///
    /// A source on one bed is slightly misplaced and perfectly sharp,
    /// which is the trade: audible and a little off beats diffuse and
    /// wandering. Borrowing an inactive element for the stretch, or
    /// falling back to a full `--cluster`, are decisions about a
    /// programme and are the caller's, not this.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    overlay_fallback: bool,

    /// Let a source take a spare element of its own when the master
    /// brings fewer than sixteen, rather than being panned onto the
    /// master's elements. Off by default: the stream carries exactly the
    /// elements the master brought, and every source is panned.
    ///
    /// A source with an element of its own is carried bit for bit and
    /// costs nothing, which is the best a source can get — and it makes
    /// the stream wider than the original: a twelve-element master
    /// re-voiced with four sources ships as sixteen. Whether a dub may
    /// change the original's width is a decision about the programme, so
    /// it is asked for rather than assumed. The spares go to the sources
    /// nearest the front centre. Only means anything with `--overlay`.
    /// See `docs/encode.md`.
    #[arg(long, action = clap::ArgAction::SetTrue)]
    overlay_spare: bool,

    /// Write, per block, exactly what the overlay did with it: which
    /// elements were copied and from which channel, which were mixed, and
    /// the weights and gains it mixed them with.
    ///
    /// For `cargo xtask overlay-check`, which has to reproduce the
    /// arithmetic to check it and cannot re-derive the fit without
    /// re-deriving the thing being checked. Not a format anything else
    /// should read; it says what this encoder did and nothing about what
    /// the stream is.
    #[arg(long, value_name = "PATH")]
    overlay_report: Option<PathBuf>,

    /// Write every passage a source was past a bound in, one a line: which
    /// bound and which source, from when to when, how far it went, and the
    /// bound.
    ///
    /// A refusal says how much of the programme is wrong and names one
    /// stretch; this is all of them, for a caller that keeps the stream and
    /// has to say where to listen. It is written whether or not the encode is
    /// refused, and refuses nothing itself. A bound that is declined is not
    /// measured, and movement nobody asked for (`--overlay-wobble`) has no
    /// passages. See `docs/encode.md`.
    #[arg(long, value_name = "PATH")]
    overlay_passages: Option<PathBuf>,
}

/// What a mix does to the elements it makes: how a block's power is weighed,
/// what counts as audible, how the elements are kept inside the codec's
/// domain, and what they are rounded to. Shared by `encode` and `iamf --objects`,
/// a fold and an overlay alike.
#[derive(clap::Args)]
struct MixArgs {
    /// Round the mixed elements to this many bits.
    ///
    /// Only means anything where something is mixed — `encode --cluster`,
    /// `iamf --objects` folding more objects than it has elements, and the
    /// few elements `--overlay` adds a source to. A mix is a sum over
    /// real weights, so its low bits are the noise of the multiplication
    /// rather than signal, and a lossless coder carries them anyway. Under an
    /// overlay the elements nothing was added to are copied and keep every
    /// bit they arrived with, so this decides the depth of part of the stream
    /// and not all of it. Twenty is worth about a third of a TrueHD stream
    /// against twenty-four and puts the rounding noise near −120 dBFS; FLAC
    /// takes the same zeroes off the bottom of a subframe as wasted bits.
    ///
    /// Twenty-four keeps every bit the mix made. A TrueHD stream takes
    /// seventeen to twenty-four, because below seventeen the format's own
    /// dead-bit field can no longer say what was rounded away; an IA sequence
    /// sixteen to twenty-four, and never more than its `--bits`. Match it to
    /// the *source* master rather than guessing: a programme mastered at
    /// eighteen bits gains nothing from twenty. See `docs/encode.md`.
    #[arg(long, value_name = "BITS", default_value_t = mix::FOLD_BITS)]
    fold_depth: u32,

    /// The programme's dialnorm in decibels, −31 to −1, which sets the floor
    /// under what an object has to carry to be heard at the playback level:
    /// full scale at 105 dB SPL less the gain a decoder applies to bring the
    /// dialogue to −31, and the threshold of hearing under that. Below it an
    /// object seeds nothing and sets no worst case in a fold; under
    /// `--overlay` it is what decides a source is audible, and so which
    /// elements are mixed rather than copied and which blocks its guards are
    /// counted over. See `hz_cluster::floor`.
    #[arg(long, value_name = "DB", default_value_t = -31.0, allow_hyphen_values = true)]
    dialnorm: f64,

    /// How a mix keeps its elements inside the codec's domain: `limit`, a
    /// limiter with one gain for every element, ahead of the peak; `bound`,
    /// the fit bounding an element's coherent peak, which costs error and
    /// does not take every clip; `both`; or `off`, which clamps and counts
    /// the clips. `--overlay` uses the limiter half of it on the elements it
    /// mixes into; the bound is the clusterer's own and has nothing to bound
    /// where no element is placed. See `hz_cluster::headroom`.
    #[arg(long, value_name = "RULE", default_value = "limit")]
    headroom: String,

    /// How a block's power is weighed before it steers the mix: `flat`, the
    /// plain power a meter reads; `kweighted`, through the K filter of
    /// BS.1770; or `perceptual`, what each object adds to the loudness of the
    /// scene, band by band, with what is near it masking it.
    ///
    /// Flat is what every measurement in `docs/clustering.md` was made under,
    /// and the perceptual rule did not beat it on the metric; it is here to
    /// be listened to. It costs about a third of a folding encode's time. In
    /// a fold it steers where the elements go; under `--overlay` it is the
    /// energy that decides a source is audible. See
    /// `hz_cluster::scene::Loudness`.
    #[arg(long, value_name = "RULE", default_value = "flat")]
    loudness: String,
}

impl MixArgs {
    fn weighing(&self, input: &std::path::Path) -> hz_core::Result<hz_cluster::scene::Loudness> {
        match self.loudness.as_str() {
            "flat" => Ok(hz_cluster::scene::Loudness::Flat),
            "kweighted" | "k" => Ok(hz_cluster::scene::Loudness::KWeighted),
            "perceptual" => Ok(hz_cluster::scene::Loudness::Perceptual(
                hz_cluster::scene::PERCEPTION,
            )),
            other => Err(hz_core::Error::unsupported(
                input,
                format!("`{other}` for the loudness; flat, kweighted or perceptual"),
            )),
        }
    }

    fn headroom(&self, input: &std::path::Path) -> hz_core::Result<Headroom> {
        match self.headroom.as_str() {
            "both" => Ok(Headroom::Both),
            "bound" => Ok(Headroom::Bound),
            "limit" => Ok(Headroom::Limit),
            "off" => Ok(Headroom::Off),
            other => Err(hz_core::Error::unsupported(
                input,
                format!("`{other}` for the headroom; both, bound, limit or off"),
            )),
        }
    }

    /// The mix as both commands take it.
    fn mixing(&self, input: &std::path::Path) -> hz_core::Result<Mixing> {
        let weighing = self.weighing(input);
        let headroom = self.headroom(input);
        Ok(Mixing {
            fold_depth: self.fold_depth,
            dialnorm: self.dialnorm,
            headroom: headroom?,
            weighing: weighing?,
        })
    }
}

impl OverlayArgs {
    /// Nought is not a reach, it is the preference declined: no bed-only fit
    /// lands within nothing of the source. A negative one is neither, and the
    /// writer refuses it rather than read a typed minus sign as "declined".
    fn beds_first(&self) -> Option<f64> {
        (self.overlay_beds > 0.0).then_some(self.overlay_beds)
    }

    /// The overlay as both commands take it.
    fn options(self) -> overlay::Options {
        overlay::Options {
            beds_first: self.beds_first(),
            beds_asked: self.overlay_beds,
            bounds: overlay::Bounds {
                drift: self.overlay_drift,
                spread: self.overlay_spread,
                wobble: self.overlay_wobble,
                level: self.overlay_level,
                cost: self.overlay_cost,
                fallback: self.overlay_fallback,
                masking: self.overlay_masking,
            },
            spare: self.overlay_spare,
            report: self.overlay_report,
            passages: self.overlay_passages,
        }
    }
}

fn main() -> ExitCode {
    execute(Cli::parse(), &mut encode::Session::default())
}

fn execute(cli: Cli, session: &mut encode::Session) -> ExitCode {
    let result = match cli.command {
        Command::EncodeBatch { no_reuse } => return batch::serve(cli.config, no_reuse),
        Command::Convert {
            curves,
            input,
            output,
            presentation,
        } => convert::run(&input, &output, presentation, curves),
        Command::Encode {
            acceleration,
            curves,
            input,
            out,
            frames,
            mono_prefix,
            fast,
            thorough,
            cluster,
            overlay,
            overlaid,
            mixing,
            fold_search,
            beds,
            smooth_behind,
            fold_hold,
            drc,
            presentations,
            strict_presentations,
            progress,
        } => {
            let mixing = mixing.mixing(&input);
            let beds = match beds.as_str() {
                "auto" => Ok(encode::Beds::Auto),
                "pinned" => Ok(encode::Beds::Pinned),
                "free" => Ok(encode::Beds::Free),
                other => Err(hz_core::Error::unsupported(
                    &input,
                    format!("`{other}` for the beds; auto, pinned or free"),
                )),
            };
            let drc = match drc.as_str() {
                "off" => Ok(None),
                "measured" => Ok(Some(encode::Drc::Measured)),
                db => db
                    .parse::<f64>()
                    .map(|db| Some(encode::Drc::Constant(db)))
                    .map_err(|_| {
                        hz_core::Error::unsupported(
                            &input,
                            format!(
                                "`{db}` as a dynamic range; `measured`, a number of decibels, \
                                 or `off`"
                            ),
                        )
                    }),
            };
            let settings = hz_io::settings::Settings::load(cli.config.as_deref());
            drc.and_then(|drc| {
                session.run(encode::Config {
                    curves,
                    gpu: acceleration.request(),
                    input,
                    out,
                    frames,
                    mono_prefix,
                    effort: match (fast, thorough) {
                        (true, _) => hz_mlp::Effort::Fast,
                        (_, true) => hz_mlp::Effort::Thorough,
                        _ => hz_mlp::Effort::Full,
                    },
                    cluster,
                    overlay,
                    overlaying: overlaid.options(),
                    mixing: mixing?,
                    fold_search,
                    beds: beds?,
                    smooth_behind,
                    fold_hold,
                    drc,
                    presentations,
                    strict_presentations,
                    progress,
                    settings: settings?,
                })
            })
        }
        Command::Ac3 {
            acceleration,
            curves,
            input,
            out,
            frames,
            mono_prefix,
            layout,
            bitrate,
            dialnorm,
            no_coupling,
            eac3,
            joc,
            progress,
        } => {
            let layout = match layout.as_str() {
                "5.1" => Ok(hz_render::Layout::surround_5_1()),
                "2.0" | "stereo" => Ok(hz_render::Layout::stereo()),
                other => Err(hz_core::Error::unsupported(
                    &input,
                    format!("`{other}` for the layout; 5.1 or 2.0"),
                )),
            };
            layout.and_then(|layout| {
                ac3::run(ac3::Config {
                    curves,
                    gpu: acceleration.request(),
                    input,
                    out,
                    frames,
                    mono_prefix,
                    layout,
                    bit_rate: bitrate,
                    dialnorm,
                    coupling: !no_coupling,
                    eac3,
                    joc,
                    progress,
                })
            })
        }
        Command::Ac4 {
            input,
            out,
            frames,
            mono_prefix,
            bitrate,
            objects,
            signals,
            decorrelators,
            crossover,
            dialnorm,
            drc,
            threads,
            progress,
        } => ac4::profile_named(&drc)
            .map_err(|why| hz_core::Error::unsupported(&input, why))
            .and_then(|profile| {
                ac4::run(ac4::Config {
                    input,
                    out,
                    frames,
                    mono_prefix,
                    bit_rate: bitrate,
                    objects,
                    signals,
                    decorrelators,
                    crossover,
                    dialnorm,
                    profile,
                    threads,
                    progress,
                })
            }),
        Command::Dts {
            acceleration,
            input,
            out,
            frames,
            mono_prefix,
            layout,
            bits,
            adpcm,
            core_residual,
            progress,
        } => {
            let layout = match layout.as_str() {
                "7.1.4" => Ok(hz_dca::lossless::Layout::SevenPointOneFour),
                "7.1" => Ok(hz_dca::lossless::Layout::SevenPointOne),
                "5.1" => Ok(hz_dca::lossless::Layout::FivePointOne),
                other => Err(hz_core::Error::unsupported(
                    &input,
                    format!("`{other}` for the layout; 7.1.4, 7.1 or 5.1"),
                )),
            };
            let bits = match (&layout, bits) {
                (Ok(hz_dca::lossless::Layout::SevenPointOneFour), 16) => {
                    Err(hz_core::Error::unsupported(
                        &input,
                        "16 bits for 7.1.4; the DTS:X profile is 24-bit, since a height's share \
                         of a corner is a 24-bit quantity",
                    ))
                }
                (_, 16 | 24) => Ok(bits),
                (_, other) => Err(hz_core::Error::unsupported(
                    &input,
                    format!("{other} bits; 16 or 24"),
                )),
            };
            layout.and_then(|layout| {
                dts::run(dts::Config {
                    gpu: acceleration.request(),
                    input,
                    out,
                    frames,
                    mono_prefix,
                    layout,
                    bits: bits?,
                    adpcm,
                    core_residual,
                    progress,
                })
            })
        }
        Command::Iamf {
            curves,
            input,
            out,
            frames,
            mono_prefix,
            codec,
            bits,
            bitrate,
            opus_batch,
            frame_size,
            headphones,
            objects,
            positions,
            elements,
            overlay,
            voices_to_bed,
            overlaid,
            mixing,
            progress,
        } => {
            let codec = match (codec.as_str(), bitrate) {
                ("opus", rate) => rate
                    .unwrap_or(iamf::OPUS_BITRATE)
                    .checked_mul(1000)
                    .map(|bitrate| hz_iamf::Codec::Opus { bitrate })
                    .ok_or_else(|| hz_core::Error::unsupported(&input, "Opus bitrate overflow")),
                _ if opus_batch.is_some() => Err(hz_core::Error::unsupported(
                    &input,
                    "--opus-batch requires --codec opus",
                )),
                (_, Some(_)) => Err(hz_core::Error::unsupported(
                    &input,
                    "--bitrate with a lossless codec; it is for opus",
                )),
                ("flac", None) => Ok(hz_iamf::Codec::Flac),
                ("lpcm" | "pcm", None) => Ok(hz_iamf::Codec::Lpcm),
                (other, None) => Err(hz_core::Error::unsupported(
                    &input,
                    format!("`{other}` for the codec; flac, lpcm or opus"),
                )),
            };
            let lossy = matches!(codec, Ok(hz_iamf::Codec::Opus { .. }));
            let bits = match (lossy, bits) {
                (true, Some(_)) => Err(hz_core::Error::unsupported(
                    &input,
                    "--bits with opus, which has no depth",
                )),
                (_, bits) => Ok(bits.unwrap_or(24)),
            };
            let objects = if objects {
                match positions.as_str() {
                    "cart16" => Ok(Some(hz_iamf::PositionKind::Cart16)),
                    "cart8" => Ok(Some(hz_iamf::PositionKind::Cart8)),
                    "polar" => Ok(Some(hz_iamf::PositionKind::Polar)),
                    other => Err(hz_core::Error::unsupported(
                        &input,
                        format!("`{other}` for the positions; cart16, cart8 or polar"),
                    )),
                }
            } else {
                Ok(None)
            };
            let headphones = match headphones.as_str() {
                "stereo" => Ok(hz_iamf::Headphones::Stereo),
                "binaural" => Ok(hz_iamf::Headphones::Binaural),
                other => Err(hz_core::Error::unsupported(
                    &input,
                    format!("`{other}` for the headphones; stereo or binaural"),
                )),
            };
            let mixing = mixing.mixing(&input);
            codec.and_then(|codec| {
                iamf::run(iamf::Config {
                    curves,
                    opus_batch: iamf::batch(opus_batch),
                    input,
                    out,
                    frames,
                    mono_prefix,
                    codec,
                    bits: bits?,
                    frame: frame_size,
                    headphones: headphones?,
                    progress,
                    objects: objects?,
                    elements,
                    overlay,
                    voices_to_bed,
                    overlaying: overlaid.options(),
                    mixing: mixing?,
                })
            })
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("harlettizer: {e}");
            match stop::asked() {
                true => ExitCode::from(stop::STATUS),
                false => ExitCode::FAILURE,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iamf_takes_a_batch_only_for_opus() {
        let batch = |args: &[&str]| {
            let cli = Cli::try_parse_from(
                ["harlettizer", "iamf", "input.wav", "--out", "output.iamf"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )?;
            let Command::Iamf { opus_batch, .. } = cli.command else {
                unreachable!()
            };
            Ok::<_, clap::Error>(opus_batch)
        };
        assert_eq!(batch(&[]).unwrap(), None);
        assert_eq!(batch(&["--codec", "lpcm"]).unwrap(), None);
        // What no option says is groups of two: FLAC's.
        assert_eq!(iamf::batch(None), 2);
        assert_eq!(iamf::batch(Some(1)), 1);
        assert_eq!(iamf::batch(Some(16)), 16);
        assert_eq!(batch(&["--codec", "opus"]).unwrap(), Some(2));
        assert_eq!(batch(&["--objects", "--codec", "opus"]).unwrap(), Some(2));
        for n in ["1", "16"] {
            assert_eq!(
                batch(&["--codec", "opus", "--opus-batch", n]).unwrap(),
                Some(n.parse().unwrap())
            );
        }
        for n in ["0", "17"] {
            assert!(batch(&["--codec", "opus", "--opus-batch", n]).is_err());
        }
    }

    #[test]
    fn iamf_frame_size_defaults_to_960_and_respects_overrides() {
        let frame = |args: &[&str]| {
            let cli = Cli::try_parse_from(
                ["harlettizer", "iamf", "input.wav", "--out", "output.iamf"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
            .unwrap();
            let Command::Iamf { frame_size, .. } = cli.command else {
                unreachable!()
            };
            frame_size
        };
        assert_eq!(frame(&[]), 960);
        assert_eq!(frame(&["--codec", "lpcm", "--objects"]), 960);
        assert_eq!(frame(&["--codec", "opus"]), 960);
        assert_eq!(frame(&["--objects", "--frame-size", "4096"]), 4096);
    }
}

#[cfg(test)]
mod gpu_args {
    use super::*;
    #[test]
    fn activation_is_per_command_and_verification_is_explicit() {
        let parse = |extra: &[&str]| {
            Cli::try_parse_from(
                ["harlettizer", "encode", "in", "--out", "out"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
        };
        let request = |c: Cli| match c.command {
            Command::Encode { acceleration, .. } => acceleration.request(),
            _ => unreachable!(),
        };
        assert_eq!(request(parse(&[]).unwrap()), None);
        assert!(parse(&["--gpu-verify"]).is_err());
        assert!(parse(&["--thorough"]).is_ok());
        assert!(parse(&["--thorough", "--fast"]).is_err());
        assert!(parse(&["--gpu", "unsupported"]).is_err());
        for (backend, enabled) in [
            ("cuda", cfg!(feature = "cuda")),
            ("hip", cfg!(feature = "hip")),
        ] {
            let normal = parse(&["--gpu", backend]);
            assert_eq!(parse(&["--thorough", "--gpu", backend]).is_ok(), enabled);
            let checked = parse(&["--gpu", backend, "--gpu-verify"]);
            if enabled {
                assert_eq!(request(normal.unwrap()), Some(false));
                assert_eq!(request(checked.unwrap()), Some(true));
            } else {
                assert!(normal.is_err() && checked.is_err());
            }
        }
    }
}
