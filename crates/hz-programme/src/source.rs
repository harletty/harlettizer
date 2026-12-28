//! What a run is given, and how it reads it.
//!
//! Every writer takes a master set or a BW64 file and wants the same three things out
//! of either — an ADM description, a sample format, and interleaved frames —
//! before walking the description's tracks. That half lives here, apart from
//! what is built from each track, so the container is decided once.

use crate::cadence::{LONGEST, ramps_by_step, ramps_within, too_long};
use crate::curve::PAYLOAD_GRID;
use crate::part::Redrawn;
use hz_core::{Error, Result};
use hz_io::adm::bw64;
use hz_io::adm::chna::Chna;
use hz_io::adm::model::{AudioChannelFormat, AudioFormatExtended, JumpPosition, Position};
use hz_io::adm::time::Time;
use hz_io::container::FrameSource;
use hz_io::container::caf::CafReader;
use hz_io::container::mono::MonoSet;
use hz_io::container::pcm::PcmFormat;
use hz_io::container::wav::WavReader;
use hz_io::master::MasterSet;
use hz_io::project;
use hz_render::{Keyframe, Mode};
use std::path::{Path, PathBuf};

/// What both kinds of input boil down to: an ADM description and a reader.
pub struct Described {
    pub chna: Chna,
    pub adm: AudioFormatExtended,
    pub sample_rate: u32,
}

/// An opened input: its description, its sample layout, and its frames.
///
/// Not an enum over the two containers. Everything below the header is the
/// same for both — see [`FrameSource`] — so the container is decided once, in
/// [`Source::open`], and nothing after it asks again.
pub struct Source {
    reader: Box<dyn FrameSource>,
    described: Described,
    format: PcmFormat,
    /// Every file the input is read from.
    files: Vec<PathBuf>,
}

impl Source {
    /// Open `path`; `mono_prefix`, for a master set, reads its waveforms from
    /// their own files instead of from the interleaved audio its header
    /// names.
    pub fn open(path: &Path, mono_prefix: Option<&Path>) -> Result<Self> {
        if path.extension().and_then(|e| e.to_str()) == Some("atmos") {
            let set = MasterSet::open(path)?;
            let events = set.read_events(0)?;
            let mut files = vec![path.to_path_buf()];
            for components in &set.components {
                for component in [&components.metadata, &components.audio] {
                    files.extend(component.path().map(Path::to_path_buf));
                }
            }
            let reader: Box<dyn FrameSource> =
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
                        Box::new(MonoSet::open(prefix, waveforms)?)
                    }
                    None => {
                        let audio = set.components[0].audio.path().ok_or_else(|| {
                            Error::MissingComponent {
                                referenced_by: path.to_path_buf(),
                                reference: set.config.presentations[0].audio.clone(),
                            }
                        })?;
                        Box::new(CafReader::open(audio)?)
                    }
                };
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
                described: Described {
                    chna: projected.chna,
                    adm: projected.adm,
                    // The projection's times are at the audio's rate, whatever
                    // the metadata declares.
                    sample_rate: format.sample_rate_hz(),
                },
                format,
                files,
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
            description.adm().check_speaker_gains(path)?;
            let format = reader.format().pcm;
            Ok(Self {
                reader: Box::new(reader),
                described: Described {
                    chna: description.chna,
                    adm: description.parsed.adm,
                    sample_rate: format.sample_rate_hz(),
                },
                format,
                files: vec![path.to_path_buf()],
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

    pub fn read(&mut self, into: &mut [i32]) -> Result<usize> {
        self.reader.read_frames(into)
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

/// One track of a description, resolved to the channel format that describes
/// it.
pub struct Track<'a> {
    pub number: u16,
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
            return Err(Error::malformed(
                path,
                format!(
                    "track {number} references `{}`, which resolves to nothing",
                    entry.uid
                ),
            ));
        };
        out.push(Track {
            number,
            source_channel: usize::from(number - 1),
            format,
        });
    }
    Ok(out)
}

/// The blocks of one channel format, as the panner's keyframes.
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
    channel_format: &hz_io::adm::model::AudioChannelFormat,
    sample_rate: u32,
) -> Vec<Keyframe> {
    let mut out = Vec::with_capacity(channel_format.blocks.len());
    for block in &channel_format.blocks {
        let [x, y, z] = match block.position {
            Some(Position::Cartesian { x, y, z }) => [x, y, z],
            // Sphere onto cube, BS.2127-0 §10.
            Some(Position::Polar {
                azimuth,
                elevation,
                distance,
            }) => hz_core::coords::polar_to_cartesian(azimuth, elevation, distance),
            None => continue,
        };
        out.push(Keyframe {
            sample_pos: block.rtime.map(|t| t.to_samples(sample_rate)).unwrap_or(0),
            position: [x, y, z],
            gain: block.gain.unwrap_or(1.0),
            ramp_samples: block
                .jump_position
                .and_then(|jump| jump.interpolation_length)
                .map_or(0, |length| {
                    u32::try_from(length.to_samples(sample_rate)).unwrap_or(u32::MAX)
                }),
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
/// The blocks are put in order. An object with one that does not say where it
/// is is left alone. The programme is `frames` long.
pub fn curve_blocks(
    channel_format: &mut AudioChannelFormat,
    sample_rate: u32,
    frames: u64,
    reader: Reader,
    redrawn: &mut Redrawn,
) {
    // As every reader of them takes them: see [`crate::path::Path::new`].
    channel_format
        .blocks
        .sort_by_key(|block| block.rtime.map_or(0, |t| t.to_samples(sample_rate)));
    let blocks = &channel_format.blocks;
    let mut keyframes = keyframes_of(channel_format, sample_rate);
    let source = keyframes.clone();
    if source.len() != blocks.len() {
        redrawn.of += 1;
        return;
    }
    if !redrawn.curve(&mut keyframes, sample_rate) && !too_long(&keyframes) {
        return;
    }
    let keyframes = match reader {
        Reader::Renderer => ramps_by_step(&keyframes, &PAYLOAD_GRID, frames),
        Reader::Encoder => ramps_within(&keyframes, LONGEST, frames),
    };
    if keyframes == source {
        return;
    }
    let end = blocks.last().and_then(|last| {
        let start = last.rtime.map_or(0, |t| t.to_samples(sample_rate));
        Some(start.saturating_add(last.duration?.to_samples(sample_rate)))
    });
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
            let mut block = blocks[own.unwrap_or(after.saturating_sub(1))].clone();
            if own.is_none() {
                let [x, y, z] = keyframe.position;
                block.cartesian = Some(true);
                block.position = Some(Position::Cartesian { x, y, z });
                block.gain = Some(keyframe.gain);
                block.rtime = Some(Time::at_sample(keyframe.sample_pos, sample_rate));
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
    use hz_io::adm::model::{
        AudioBlockFormat, AudioChannelFormat, Frequency, JumpPosition, Position, TypeDefinition,
    };
    use hz_io::adm::time::Time;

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
                let moves: Vec<_> = keyframes_of(tracks[0].format, described.sample_rate)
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
        let keyframes = keyframes_of(&channel_format(vec![block(Some(3))]), 48_000);
        assert_eq!(keyframes.len(), 1);
        assert!((keyframes[0].importance - 0.3).abs() < 1e-12);
    }

    /// And an object nobody ranked is an object that matters, not one that
    /// does not: absent has to read as one, or every object seen — none of
    /// which state it — would fold as though it were silent.
    #[test]
    fn an_unranked_object_matters() {
        let keyframes = keyframes_of(&channel_format(vec![block(None)]), 48_000);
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
        let before = crate::path::Path::new(&keyframes_of(&format, 48_000));
        let mut redrawn = Redrawn::default();
        curve_blocks(&mut format, 48_000, 48_000, Reader::Encoder, &mut redrawn);
        let after = keyframes_of(&format, 48_000);
        assert_eq!((redrawn.movements, redrawn.of), (0, 1));
        assert_eq!(after.len(), 1 + 5);
        assert!(after.is_sorted_by_key(|k| k.sample_pos));
        assert!(!too_long(&after));
        // Each part is of the block it was cut from, size and all.
        assert_eq!(after[0].spread, 0.777);
        assert!(after[1..].iter().all(|k| k.spread == 0.123));
        let after = crate::path::Path::new(&after);
        for t in (0..48_000).step_by(100) {
            let [a, b] = [&before, &after].map(|p| p.segment(t, &mut 0).at(t).position[0]);
            assert!((a - b).abs() < 1e-9, "{t}: {a} against {b}");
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
        let keyframes = keyframes_of(&channel_format(vec![long]), 48_000);
        assert_eq!(keyframes[0].ramp_samples, u32::MAX);
    }
}
