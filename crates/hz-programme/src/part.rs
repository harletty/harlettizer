//! A master's tracks, sorted by what they are.
//!
//! Every writer asks the same question of a master before it decides
//! anything about its own format: which track is the low frequency channel,
//! which are bed channels and where their speakers are, which are objects and
//! where their updates put them. The answer is the same whatever is written,
//! so it is worked out once, here; what a writer then makes of a bed channel
//! — an element pinned at its speaker, a channel of a bed element, an object
//! that never moves — is the writer's.

use crate::cadence;
use crate::curve::{self, Settings};
use crate::path;
use crate::source::{Source, keyframes_of, tracks};
use hz_core::{Error, Result, speakers};
use hz_io::adm::model::TypeDefinition;
use hz_render::Keyframe;
use std::path::Path;

/// One track of the master, sorted by what it becomes.
#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    /// The low frequency channel, which has no position of its own.
    Lfe { channel: usize },
    /// A bed channel other than the LFE: a speaker feed, `name` the master's
    /// own name for its channel and `position` its speaker's place in the
    /// cube.
    Bed {
        channel: usize,
        name: &'static str,
        position: [f64; 3],
    },
    /// An object and its updates.
    Object {
        channel: usize,
        keyframes: Vec<Keyframe>,
    },
}

impl Part {
    /// Where its audio is in an interleaved frame of the master.
    pub fn channel(&self) -> usize {
        match self {
            Self::Lfe { channel } | Self::Bed { channel, .. } | Self::Object { channel, .. } => {
                *channel
            }
        }
    }

    /// The state a writer starts it in: an object where and as loud as its
    /// first update says — silent without one, see [`path::start`] — a bed
    /// channel at its speaker in the bed class — see
    /// `hz_cluster::class::BED` — and the LFE at nothing in particular.
    pub fn initial(&self) -> Keyframe {
        match self {
            Self::Object { keyframes, .. } => path::start(keyframes),
            Self::Bed { position, .. } => Keyframe {
                position: *position,
                mode: hz_cluster::class::BED,
                ..Keyframe::default()
            },
            Self::Lfe { .. } => Keyframe::default(),
        }
    }

    /// Where it starts in the cube; `None` for the LFE, which has no place.
    pub fn origin(&self) -> Option<[f64; 3]> {
        match self {
            Self::Lfe { .. } => None,
            other => Some(other.initial().position),
        }
    }
}

/// The master's name for a bed channel, from any spelling of it: an ADM label,
/// its URN form, an alias, a room-centric `RC_` label, or that name.
pub fn bed_name(label: &str) -> Option<&'static str> {
    speakers::master_name_for_label(label)
        .or_else(|| speakers::by_master_name(label).map(|speaker| speaker.master))
}

/// The master's tracks, the LFE first and the rest in track order — the
/// order every writer numbers a programme's elements in, which an overlay's
/// arithmetic depends on.
///
/// A bed channel with no place in the cube is refused rather than guessed
/// at, and so is a second LFE: no writer here carries two, and dropping one
/// is silence nobody asked for. A track of any other kind is left out, and
/// said so.
pub fn parts_of(path: &Path, source: &Source) -> Result<Vec<Part>> {
    let described = source.adm();
    let mut lfe = None;
    let mut rest = Vec::new();
    for track in tracks(path, described, source.channels())? {
        match track.format.type_definition {
            TypeDefinition::DirectSpeakers => {
                let label = track.speaker_label();
                if speakers::is_lfe_label(label) {
                    if lfe.replace(track.source_channel).is_some() {
                        return Err(Error::unsupported(
                            path,
                            format!(
                                "track {} is a second LFE channel; a programme carries one",
                                track.number
                            ),
                        ));
                    }
                    continue;
                }
                let name = bed_name(label);
                let place = name.and_then(|name| {
                    hz_render::fold::bed_position(name).map(|position| (name, position))
                });
                let Some((name, position)) = place else {
                    // Which of the two: a label nothing reads, or a channel
                    // this engine names but has no speaker in its room for.
                    let why = match name {
                        None => "a label this does not read (it reads BS.2051 labels such as \
                             `M+030`, their `urn:itu:bs:2051:…:speaker:` form, master names \
                             such as `Lss`, and room-centric ones such as `RC_Lss`)"
                            .to_string(),
                        Some(name) => {
                            format!(
                                "the channel `{name}`, which has no place in the room to put it at"
                            )
                        }
                    };
                    return Err(Error::unsupported(
                        path,
                        format!("track {} is the bed channel `{label}`: {why}", track.number),
                    ));
                };
                rest.push(Part::Bed {
                    channel: track.source_channel,
                    name,
                    position,
                });
            }
            TypeDefinition::Objects => rest.push(Part::Object {
                channel: track.source_channel,
                keyframes: keyframes_of(track.format, track.start, described.sample_rate),
            }),
            other => eprintln!("note: track {} is `{other}` audio; left out", track.number),
        }
    }
    let mut parts = Vec::with_capacity(rest.len() + 1);
    parts.extend(lfe.map(|channel| Part::Lfe { channel }));
    parts.extend(rest);
    Ok(parts)
}

/// What [`curve_parts`] did to a programme.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Redrawn {
    /// Objects with a movement redrawn, of `of` in all.
    pub objects: usize,
    pub of: usize,
    /// Movements redrawn, an axis at a time.
    pub movements: usize,
}

impl std::fmt::Display for Redrawn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} movements redrawn as curves, on {} of {} objects",
            self.movements, self.objects, self.of
        )
    }
}

/// Take the steps of the payload's grid out of every object's path — see
/// [`crate::curve`] — which leaves an object nobody rounded as it was. Says
/// what it did, and which parts move in lines that may last seconds: those it
/// did it to, and those that came with a ramp that long, as a description
/// that was redrawn once already has them.
///
/// A writer that states objects any other way than as paths wants those, and
/// only those, through [`crate::cadence`] next.
pub fn curve_parts(parts: &mut [Part], sample_rate: u32) -> (Redrawn, Vec<bool>) {
    let mut redrawn = Redrawn::default();
    let which = parts
        .iter_mut()
        .map(|part| match part {
            Part::Object { keyframes, .. } => {
                redrawn.curve(keyframes, sample_rate) || cadence::too_long(keyframes)
            }
            _ => false,
        })
        .collect();
    (redrawn, which)
}

impl Redrawn {
    /// Redraw one object's path, and count it. Whether anything was redrawn.
    pub fn curve(&mut self, keyframes: &mut Vec<Keyframe>, sample_rate: u32) -> bool {
        let curved = curve::curve(keyframes, sample_rate, &Settings::default());
        self.of += 1;
        if curved.movements > 0 {
            self.objects += 1;
            self.movements += curved.movements;
            *keyframes = curved.keyframes;
        }
        curved.movements > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hz_io::adm::bw64;
    use hz_io::adm::model::{AudioBlockFormat, Position};
    use hz_io::adm::time::Time;
    use hz_io::container::pcm::PcmFormat;
    use hz_io::container::wav::{RiffKind, Slot, WavFormat, WavWriter};
    use hz_io::master::{Config, EventStream};
    use hz_io::project;
    use std::path::PathBuf;

    /// A 7.1.2 bed, as the master format's renderer lays one out, and one
    /// object.
    const BED: [(&str, u32); 10] = [
        ("L", 0),
        ("R", 1),
        ("C", 2),
        ("LFE", 3),
        ("Lss", 4),
        ("Rss", 5),
        ("Lrs", 6),
        ("Rrs", 7),
        ("Lts", 10),
        ("Rts", 11),
    ];

    /// An ADM BW64 file of [`BED`] and one object, under `target/`, whose
    /// bed labels are what `relabel` makes of the common-definition label
    /// each would otherwise carry.
    fn bw64_relabelled(name: &str, relabel: impl Fn(&str) -> String) -> PathBuf {
        bw64_edited(name, |block| {
            if let Some(label) = &mut block.speaker_label {
                *label = relabel(label);
            }
        })
    }

    /// The same with every block of it as `edit` leaves it.
    fn bw64_edited(name: &str, edit: impl Fn(&mut AudioBlockFormat)) -> PathBuf {
        let mut config = String::from(
            "version: 0.5.1\npresentations:\n  - type: home\n    simplified: false\n    \
             metadata: t.atmos.metadata\n    audio: t.atmos.audio\n    offset: 0.0\n    \
             bedInstances:\n      - channels:\n",
        );
        for (channel, id) in BED {
            config.push_str(&format!(
                "          - channel: {channel}\n            ID: {id}\n"
            ));
        }
        config.push_str("    objects:\n      - ID: 12\n");
        let config = Config::parse(&config).unwrap();
        let events = EventStream::parse(
            "sampleRate: 48000\nevents:\n  - ID: 12\n    samplePos: 0\n    active: true\n    \
             pos: [0.5, 0.5, 0]\n    gain: 0\n",
        )
        .unwrap();

        let channels = BED.len() as u32 + 1;
        let frames = 480;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-fixtures/hz-programme/part")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bed.wav");

        let mut projected =
            project::to_adm(&path, &config, 0, &events, channels, frames, 48_000).unwrap();
        for format in &mut projected.adm.channel_formats {
            format.blocks.iter_mut().for_each(&edit);
        }

        let format = WavFormat::plain(PcmFormat::wav(48_000.0, channels, 24));
        let chunks = bw64::chunks(&projected.chna, &projected.adm);
        let layout = vec![
            Slot::Ds64,
            Slot::Fmt,
            Slot::Other(chunks[0].clone()),
            Slot::Data,
            Slot::Other(chunks[1].clone()),
        ];
        let mut writer =
            WavWriter::create_with_layout(&path, RiffKind::Bw64, format, &layout).unwrap();
        writer
            .write_frames(&vec![0i32; frames as usize * channels as usize])
            .unwrap();
        writer.finish().unwrap();
        path
    }

    fn parts(path: &Path) -> Result<Vec<Part>> {
        parts_of(path, &Source::open(path, None).unwrap())
    }

    /// The master format's own tools write a bed's labels room-centric,
    /// `RC_L` for `M+030`: such a file's parts are the parts of the same file
    /// labelled the common way, LFE and object included. This bed was
    /// refused, naming `RC_L`.
    #[test]
    fn a_room_centric_bed_is_the_bed_its_common_labels_describe() {
        let common = parts(&bw64_relabelled("common", str::to_string)).unwrap();
        let room_centric = parts(&bw64_relabelled("room-centric", |label| {
            let speaker = speakers::by_label(label).expect("a common label");
            format!("RC_{}", speaker.master)
        }))
        .unwrap();
        assert_eq!(room_centric, common);
        assert!(matches!(common[0], Part::Lfe { .. }));
        let names: Vec<&str> = common
            .iter()
            .filter_map(|part| match part {
                Part::Bed { name, .. } => Some(*name),
                _ => None,
            })
            .collect();
        assert_eq!(
            names,
            ["L", "R", "C", "Lss", "Rss", "Lrs", "Rrs", "Lts", "Rts"]
        );
        assert!(matches!(common.last(), Some(Part::Object { .. })));
    }

    /// Whichever value of a block it is that is heard, one included that its
    /// keyframe clamps; no decibels there, so no infinite gain either. Those that
    /// nothing is made of are no reason to refuse the file.
    #[test]
    fn a_block_with_a_value_that_is_no_number_is_refused() {
        type Edit = fn(&mut AudioBlockFormat);
        let edits: [(&str, Edit); 8] = [
            ("none", |_| ()),
            ("gain", |b| b.gain = Some(f64::NEG_INFINITY)),
            ("width", |b| b.width = Some(f64::INFINITY)),
            ("height", |b| b.height = Some(f64::NAN)),
            ("depth", |b| b.depth = Some(f64::NAN)),
            ("diffuse", |b| b.diffuse = Some(f64::NAN)),
            ("cartesian", |b| {
                b.position = Some(Position::Cartesian {
                    x: 0.0,
                    y: 0.0,
                    z: f64::NAN,
                })
            }),
            ("polar", |b| {
                b.position = Some(Position::Polar {
                    azimuth: f64::INFINITY,
                    elevation: 0.0,
                    distance: 1.0,
                })
            }),
        ];
        for (name, edit) in edits {
            let path = bw64_edited(&format!("no-number-{name}"), |block| {
                if block.speaker_label.is_none() {
                    block.rtime = Some(Time::at_sample(77, 48_000));
                    edit(block);
                }
            });
            let opened = Source::open(&path, None);
            let unheard = ["none", "height", "depth", "diffuse"].contains(&name);
            assert_eq!(opened.is_ok(), unheard, "{name}");
        }
    }

    /// A gain on a speaker feed is refused, but for a writer that says it puts it
    /// on the samples itself, which has what to put there.
    #[test]
    fn a_speaker_feed_with_a_gain_is_for_who_puts_it_on_the_samples() {
        let path = bw64_edited("feed-gain", |block| {
            if block.speaker_label.as_deref() == Some("M+000") {
                block.gain = Some(0.5);
            }
        });
        let said = Source::open(&path, None).err().unwrap().to_string();
        assert!(said.contains("a gain of 0.5"), "{said}");
        let source = Source::open_with_feed_gains(&path, None).unwrap();
        let tracks = tracks(&path, source.adm(), source.channels()).unwrap();
        for track in &tracks {
            let gains = crate::source::gains_of(track, 48_000);
            match track.speaker_label() {
                "M+000" => assert_eq!(gains, [(0, 0.5)]),
                label => assert!(gains.is_empty(), "{label}"),
            }
        }
    }

    /// Opened again, an input is read from its first frame, and an object sounds
    /// when it did; one that has changed its length meanwhile is refused.
    #[test]
    fn an_input_is_the_same_when_it_is_opened_again() {
        let path = bw64_edited("again", |_| ());
        let mut source = Source::open(&path, None).unwrap();
        let mut samples = vec![0; 100 * source.channels()];
        assert_eq!(source.fill(&mut samples, 100).unwrap(), 100);
        assert_eq!(source.sounds(3), 0..480);
        let mut again = source.again().unwrap();
        let mut whole = vec![0; 1000 * again.channels()];
        assert_eq!(again.fill(&mut whole, 1000).unwrap(), 480);
        assert_eq!(source.fill(&mut whole, 1000).unwrap(), 380);
        assert_eq!(again.files(), source.files());

        let format = WavFormat::plain(PcmFormat::wav(48_000.0, source.channels() as u32, 24));
        let mut writer = WavWriter::create(&path, RiffKind::Riff, format).unwrap();
        writer.write_frames(&samples).unwrap();
        writer.finish().unwrap();
        let said = source.again().err().unwrap().to_string();
        assert!(said.contains("has changed"), "{said}");
    }

    /// The URN form of each label is the same bed.
    #[test]
    fn a_bed_labelled_by_urn_is_the_bed_its_common_labels_describe() {
        let common = parts(&bw64_relabelled("urn-common", str::to_string)).unwrap();
        let urn = parts(&bw64_relabelled("urn", |label| {
            format!("urn:itu:bs:2051:0:speaker:{label}")
        }))
        .unwrap();
        assert_eq!(urn, common);
    }

    /// A label nothing reads is refused, and the refusal names it and says
    /// what is read; a channel this engine names but has no speaker for is
    /// refused as that.
    #[test]
    fn a_bed_label_that_names_no_speaker_is_refused_and_said_which() {
        let unread = parts(&bw64_relabelled("unread", |label| {
            if label == "M+030" {
                "RC_Lc".into()
            } else {
                label.into()
            }
        }))
        .expect_err("an unread label was accepted");
        let message = unread.to_string();
        assert!(message.contains("`RC_Lc`"), "{message}");
        assert!(message.contains("RC_Lss"), "{message}");

        let unplaced = parts(&bw64_relabelled("unplaced", |label| {
            if label == "M+030" {
                "RC_Lw".into()
            } else {
                label.into()
            }
        }))
        .expect_err("a channel with no place was accepted");
        let message = unplaced.to_string();
        assert!(message.contains("`RC_Lw`"), "{message}");
        assert!(message.contains("no place in the room"), "{message}");
    }

    /// A bed channel starts where its speaker is, in the bed class; an object
    /// at its first update; the LFE nowhere.
    #[test]
    fn each_part_starts_where_a_writer_states_it() {
        let bed = Part::Bed {
            channel: 1,
            name: "L",
            position: [0.0, 1.0, 0.0],
        };
        assert_eq!(bed.initial().mode, hz_cluster::class::BED);
        assert_eq!(bed.origin(), Some([0.0, 1.0, 0.0]));
        let first = Keyframe {
            position: [0.5, 0.5, 0.0],
            gain: 0.5,
            ..Keyframe::default()
        };
        let object = Part::Object {
            channel: 2,
            keyframes: vec![first],
        };
        assert_eq!(object.initial(), first);
        assert_eq!(object.channel(), 2);
        let unplaced = Part::Object {
            channel: 2,
            keyframes: Vec::new(),
        };
        assert_eq!(unplaced.initial().gain, 0.0);
        assert_eq!(Part::Lfe { channel: 0 }.origin(), None);
    }
}
