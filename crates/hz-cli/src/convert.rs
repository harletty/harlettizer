//! `harlettizer convert` — a master file set to an ADM BW64 file, or back.
//!
//! The audio is carried sample for sample. A master's component is 24-bit
//! big-endian and a BW64's is little-endian, which is a byte order and not a
//! conversion: every sample that goes in comes out, and nothing is scaled,
//! dithered or rounded on the way. Only a track of an ADM file that no element is
//! on is left out, and what a track holds while its `audioObject` does not sound,
//! as every reader of the file leaves it out: a master set has no other way to say
//! when an object starts.

use hz_core::{Error, Result};
use hz_io::adm::Time;
use hz_io::adm::bw64;
use hz_io::adm::model::{AudioFormatExtended, TypeDefinition};
use hz_io::container::caf::{CafReader, CafWriter};
use hz_io::container::pcm::PcmFormat;
use hz_io::container::wav::{RiffKind, Slot, WavFormat, WavReader, WavWriter};
use hz_io::master::MasterSet;
use hz_io::project;
use hz_programme::part::Redrawn;
use hz_programme::source::{Described, Reader, Sounds, curve_blocks, tracks};
use std::path::{Path, PathBuf};

/// Frames per block. Large enough that the per-call cost disappears, small
/// enough that the buffer stays friendly to a cache.
const BLOCK_FRAMES: usize = 8192;

/// `curves`: draw the objects' movements as the curves they were before a
/// payload's grid cut them into steps — see [`hz_programme::curve`].
pub fn run(input: &Path, output: &Path, presentation: usize, curves: bool) -> Result<()> {
    match input.extension().and_then(|e| e.to_str()) {
        Some("atmos") => master_to_adm(input, output, presentation, curves),
        _ => adm_to_master(input, output, curves),
    }
}

// ---------------------------------------------------------------------------
// Master set -> ADM BW64
// ---------------------------------------------------------------------------

fn master_to_adm(
    config_path: &Path,
    output: &Path,
    presentation: usize,
    curves: bool,
) -> Result<()> {
    let set = MasterSet::open(config_path)?;
    let components = set
        .components
        .get(presentation)
        .ok_or_else(|| Error::malformed(config_path, format!("no presentation {presentation}")))?;

    let audio = components
        .audio
        .path()
        .ok_or_else(|| Error::MissingComponent {
            referenced_by: config_path.to_path_buf(),
            reference: set.config.presentations[presentation].audio.clone(),
        })?;
    if components.metadata.is_stale() || components.audio.is_stale() {
        eprintln!(
            "note: the config names components that are not on disk; \
             resolved them by the config's own stem"
        );
    }

    // The audio is streamed into the output, so creating an output that is
    // any file of the set would truncate it before it is read.
    let inputs: Vec<PathBuf> = std::iter::once(config_path)
        .chain(components.metadata.path())
        .chain(Some(audio))
        .map(Path::to_path_buf)
        .collect();
    hz_io::paths::refuse_inputs(&inputs, output)?;

    let events = set.read_events(presentation)?;
    let mut reader = CafReader::open(audio)?;
    let source = *reader.format();

    let mut projected = project::to_adm(
        config_path,
        &set.config,
        presentation,
        &events,
        source.channels,
        reader.frames(),
        source.sample_rate_hz(),
    )?;
    report(&projected.notes);
    if curves {
        curve(
            &mut projected.adm,
            &[],
            source.sample_rate_hz(),
            reader.frames(),
            Reader::Renderer,
        );
    }

    // BW64 rather than RIFF regardless of size: an ADM master is what this
    // container exists for, and a file that outgrows RIFF halfway through
    // would otherwise have to be rewritten.
    let format = WavFormat::plain(PcmFormat::wav(
        source.sample_rate,
        source.channels,
        source.bits_per_channel,
    ));
    let chunks = bw64::chunks(&projected.chna, &projected.adm);
    let layout = vec![
        Slot::Ds64,
        Slot::Fmt,
        Slot::Other(chunks[0].clone()),
        Slot::Data,
        Slot::Other(chunks[1].clone()),
    ];

    let mut writer = WavWriter::create_with_layout(output, RiffKind::Bw64, format, &layout)?;
    let channels = source.channels as usize;
    let mut block = vec![0i32; BLOCK_FRAMES * channels];
    loop {
        let frames = reader.read_frames(&mut block)?;
        if frames == 0 {
            break;
        }
        writer.write_frames(&block[..frames * channels])?;
    }
    writer.finish()?;

    println!(
        "{} -> {} ({} channels, {} frames, {} objects)",
        config_path.display(),
        output.display(),
        source.channels,
        reader.frames(),
        projected.adm.objects.len(),
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// ADM BW64 -> master set
// ---------------------------------------------------------------------------

/// The channel formats that tracks have, and the start of the object that the
/// blocks of each count from. One that objects share at different starts is
/// copied for each of the others: a time is rounded to a sample once it is added
/// to the start, so that their moves are not cut at the same ones.
fn starts(
    path: &Path,
    described: &mut Described,
    channels: usize,
) -> Result<Vec<(String, Option<Time>)>> {
    let mut starts: Vec<(String, Option<Time>)> = Vec::new();
    let mut copies = Vec::new();
    for track in tracks(path, described, channels)? {
        let id = &track.format.id;
        match starts.iter().find(|(known, _)| known == id) {
            None => starts.push((id.clone(), track.start)),
            Some((_, start)) if *start == track.start => {}
            Some(_) => {
                let mut format = track.format.clone();
                format.id = format!("{id} of track {}", track.number);
                starts.push((format.id.clone(), track.start));
                copies.push((track.number, format));
            }
        }
    }
    for (number, format) in copies {
        let mut ids = described.chna.ids.iter();
        let entry = ids.find(|id| id.track_index == number && !id.is_silent());
        let mut uids = described.adm.track_uids.iter_mut();
        if let Some(uid) = entry.and_then(|entry| uids.find(|uid| uid.uid == entry.uid)) {
            uid.channel_format_ref = Some(format.id.clone());
        }
        described.adm.channel_formats.push(format);
    }
    Ok(starts)
}

/// Draw every object's movements as curves, and say how many. `starts` has the
/// channel formats whose blocks count from a start of their object, and that.
fn curve(
    adm: &mut AudioFormatExtended,
    starts: &[(String, Option<Time>)],
    sample_rate: u32,
    frames: u64,
    reader: Reader,
) {
    let mut redrawn = Redrawn::default();
    for format in &mut adm.channel_formats {
        if format.type_definition == TypeDefinition::Objects {
            let start = starts.iter().find(|(id, _)| *id == format.id);
            let start = start.and_then(|&(_, start)| start);
            curve_blocks(format, start, sample_rate, frames, reader, &mut redrawn);
        }
    }
    eprintln!("note: {redrawn}");
}

fn adm_to_master(input: &Path, config_path: &Path, curves: bool) -> Result<()> {
    let mut reader = WavReader::open(input)?;
    let description = bw64::read(input, &reader)?
        .ok_or_else(|| Error::malformed(input, "no ADM: this is a plain WAV"))?;
    // Before any of the three files is written.
    reader.check_whole()?;

    let ignored = &description.parsed.ignored;
    if !ignored.elements.is_empty() {
        eprintln!("note: elements this converter does not model, and did not carry:");
        for (name, count) in &ignored.elements {
            eprintln!("        {name} ×{count}");
        }
    }
    if !ignored.unreadable.is_empty() {
        eprintln!("note: values that cannot be read, and that change nothing here:");
        for (name, count) in &ignored.unreadable {
            eprintln!("        {name} ×{count}");
        }
    }

    let source = *reader.format();
    let sample_rate = source.pcm.sample_rate_hz();
    let mut described = Described {
        chna: description.chna,
        adm: description.parsed.adm,
        sample_rate,
    };
    // Before its feeds are told apart by them.
    described.adm.check_speaker_gains(input)?;
    let sounds = Sounds::of(input, &mut described, source.pcm.channels, reader.frames())?;
    if curves {
        let starts = starts(input, &mut described, source.pcm.channels as usize)?;
        curve(
            &mut described.adm,
            &starts,
            sample_rate,
            reader.frames(),
            Reader::Encoder,
        );
    }
    let recovered = project::to_master(
        input,
        &described.chna,
        &described.adm,
        sample_rate,
        source.pcm.channels,
    )?;
    report(&recovered.notes);

    // A master set is three files that name each other, so the names have to
    // be settled before the config is written.
    let stem = config_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".atmos"))
        .ok_or_else(|| Error::malformed(config_path, "a master set's config ends in `.atmos`"))?;
    let metadata_name = format!("{stem}.atmos.metadata");
    let audio_name = format!("{stem}.atmos.audio");
    let directory = config_path.parent().unwrap_or(Path::new("."));
    let audio_path: PathBuf = directory.join(&audio_name);

    // The config is written first and the audio streamed from the input
    // after it: none of the three may be the input under any name.
    let inputs = [input.to_path_buf()];
    for out in [config_path, &directory.join(&metadata_name), &audio_path] {
        hz_io::paths::refuse_inputs(&inputs, out)?;
    }

    let mut config = recovered.config;
    config.presentations[0].metadata = metadata_name.clone();
    config.presentations[0].audio = audio_name.clone();
    config.write(config_path)?;
    recovered.events.write(&directory.join(&metadata_name))?;

    let mut writer = CafWriter::create(
        &audio_path,
        PcmFormat::master(source.pcm.sample_rate, recovered.tracks.len() as u32),
    )?;
    let channels = source.pcm.channels as usize;
    let mut block = vec![0i32; BLOCK_FRAMES * channels];
    let mut written = Vec::with_capacity(block.len());
    let mut at = 0;
    loop {
        let frames = reader.read_frames(&mut block)?;
        if frames == 0 {
            break;
        }
        sounds.silence(&mut block[..frames * channels], channels, at);
        at += frames as u64;
        written.clear();
        for frame in block[..frames * channels].chunks_exact(channels) {
            let tracks = recovered.tracks.iter();
            written.extend(tracks.map(|&track| frame[usize::from(track) - 1]));
        }
        writer.write_frames(&written)?;
    }
    writer.finish()?;

    println!(
        "{} -> {} ({} channels, {} frames, {} objects, {} bed channels)",
        input.display(),
        config_path.display(),
        recovered.tracks.len(),
        reader.frames(),
        config.presentations[0].objects.len(),
        config.presentations[0]
            .bed_instances
            .iter()
            .map(|b| b.channels.len())
            .sum::<usize>(),
    );
    Ok(())
}

/// Print what the projection could not carry.
///
/// On stderr and never suppressed: a conversion that loses something and says
/// nothing is the failure mode this whole crate is arranged against.
fn report(notes: &[String]) {
    for note in notes {
        eprintln!("note: {note}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use hz_io::adm::chna::{AudioId, Chna};
    use hz_io::adm::model::{
        AudioBlockFormat, AudioChannelFormat, AudioObject, JumpPosition, Position, TypeDefinition,
    };
    use hz_io::adm::xml;
    use hz_programme::source::{Source, gains_of};
    use hz_programme::{Part, parts_of};
    use hz_render::Keyframe;

    /// The master `input` as a BW64 file: see [`fixtures::bw64_with`].
    fn bw64_with(
        input: &Path,
        name: &str,
        edit: impl Fn(&mut AudioFormatExtended),
        sound: impl Fn(u64, usize, i32) -> i32,
    ) -> PathBuf {
        let converted = input.with_file_name("converted.wav");
        run(input, &converted, 0, false).unwrap();
        fixtures::bw64_with(&converted, name, edit, sound)
    }

    /// What an encoder is given of this input: the samples, and the updates of
    /// each of its objects.
    fn heard(path: &Path) -> (Vec<i32>, Vec<Vec<Keyframe>>) {
        let mut source = Source::open(path, None).unwrap();
        let parts = parts_of(path, &source).unwrap().into_iter();
        let updates = parts.filter_map(|part| match part {
            Part::Object { keyframes, .. } => Some(keyframes),
            _ => None,
        });
        let updates = updates.collect();
        let frames = source.frames() as usize;
        let mut samples = vec![0; frames * source.channels()];
        // In reads that end before and after the ones that silence starts in.
        let (mut got, stride) = (0, source.channels());
        while got < frames {
            let end = (got + 700).min(frames);
            got += source
                .fill(&mut samples[got * stride..end * stride], end - got)
                .unwrap();
        }
        (samples, updates)
    }

    /// The parts of this input, each with the samples of its channel, in an order
    /// that is not that of the channels.
    fn sounding(path: &Path) -> Vec<(Vec<i32>, Part)> {
        let source = Source::open(path, None).unwrap();
        let stride = source.channels();
        let samples = heard(path).0;
        let parts = parts_of(path, &source).unwrap().into_iter();
        let mut parts: Vec<_> = parts
            .map(|mut part| {
                let of = samples.iter().skip(part.channel()).step_by(stride);
                let (Part::Lfe { channel }
                | Part::Bed { channel, .. }
                | Part::Object { channel, .. }) = &mut part;
                *channel = 0;
                (of.copied().collect::<Vec<_>>(), part)
            })
            .collect();
        parts.sort_by(|a, b| a.0.cmp(&b.0));
        parts
    }

    /// The master set made of a file of a 7.1 bed and two objects that `edit` has
    /// changed, which sounds as the file does.
    fn set_of(name: &str, edit: impl Fn(&mut Chna, &mut AudioFormatExtended)) -> PathBuf {
        let dir = fixtures::scratch("convert", name);
        let input = fixtures::master(&dir, FRAMES as usize);
        let converted = dir.join("converted.wav");
        run(&input, &converted, 0, false).unwrap();
        let file = fixtures::bw64_with_tracks(&converted, "file.wav", edit, |_, _, s| s);
        let set = dir.join("set.atmos");
        run(&file, &set, 0, false).unwrap();
        assert!(sounding(&set) == sounding(&file));
        set
    }

    /// The IDs of the objects of [`set_of`].
    fn numbered(name: &str, edit: impl Fn(&mut Chna, &mut AudioFormatExtended)) -> Vec<u32> {
        let config = MasterSet::open(&set_of(name, edit)).unwrap().config;
        let objects = config.presentations[0].objects.iter();
        objects.map(|object| object.id).collect()
    }

    /// A config has the bed first, and the audio goes with it.
    #[test]
    fn a_speaker_after_an_object_keeps_its_sound() {
        let ids = numbered("speaker-last", |chna, _| {
            (chna.ids[7].track_index, chna.ids[8].track_index) = (9, 8);
        });
        assert_eq!(ids, [10, 11]);
    }

    /// Neither the config nor the audio has it.
    #[test]
    fn a_track_of_no_element_is_left_out() {
        let ids = numbered("no-element", |chna, _| drop(chna.ids.remove(2)));
        assert_eq!(ids, [10, 11]);
    }

    /// Some speakers have IDs from 10 up, and what has one of them as well would
    /// start as loud as the speaker is.
    #[test]
    fn an_object_has_an_id_that_no_speaker_has() {
        for (labels, first) in [
            (["U+030", "U-030"], 10),
            (["U+090", "U-090"], 12),
            (["U+135", "U-135"], 14),
        ] {
            let ids = numbered("ids", |_, adm| {
                for (format, label) in adm.channel_formats[6..8].iter_mut().zip(labels) {
                    format.blocks[0].speaker_label = Some(label.into());
                }
                for format in &mut adm.channel_formats[8..] {
                    format.blocks.remove(0);
                    format.blocks[0].gain = Some(0.25);
                }
            });
            assert_eq!(ids, [first, first + 1], "{labels:?}");
        }
    }

    const FRAMES: u64 = 9000;

    fn at(sample: u64) -> Option<Time> {
        Some(Time::at_sample(sample, 48_000))
    }

    /// An `audioObject` that starts late and ends early is the same programme as
    /// one that lasts all through, with silence for the rest and later blocks:
    /// for a reader of the file, and of the master set it is converted to.
    #[test]
    fn an_object_sounds_from_its_start_for_its_duration() {
        let dir = fixtures::scratch("convert", "object-times");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 2);
        // The LFE's object is the first, and then those of the objects.
        let stated = bw64_with(
            &input,
            "stated.wav",
            |adm| (adm.objects[2].start, adm.objects[2].duration) = (at(3001), at(4006)),
            |_, _, sample| sample,
        );
        let spelled = bw64_with(
            &input,
            "spelled.wav",
            |adm| {
                for block in &mut adm.channel_formats[2].blocks {
                    block.rtime = at(3001 + Time::sum_to_samples(block.rtime, 48_000));
                }
            },
            |n, channel, sample| match channel == 2 && !(3001..7007).contains(&n) {
                true => 0,
                false => sample,
            },
        );
        let expected = heard(&spelled);
        assert_ne!(expected, heard(&input));
        assert_eq!(expected.1[1][0].sample_pos, 3001);
        assert!(heard(&stated) == expected);
        // And to the same sample, whatever the rounding of each time.
        let film = Some(Time::Fractional {
            whole_seconds: 0,
            numerator: 1001,
            denominator: 30_000,
        });
        let film = bw64_with(
            &input,
            "film.wav",
            |adm| {
                (adm.objects[2].start, adm.objects[2].duration) = (film, film);
                adm.channel_formats[2].blocks[0].rtime = film;
                adm.channel_formats[2].blocks.truncate(1);
            },
            |_, _, _| 1000,
        );
        let set = dir.join("film.atmos");
        run(&film, &set, 0, false).unwrap();
        for path in [&film, &set] {
            let (samples, updates) = heard(path);
            let there = (0..FRAMES).filter(|&n| samples[n as usize * 3 + 2] != 0);
            assert!(there.eq(1602..3203), "{path:?}");
            assert_eq!(updates[1][0].sample_pos, 3203, "{path:?}");
        }
        let set = dir.join("again.atmos");
        run(&stated, &set, 0, false).unwrap();
        assert!(heard(&set) == expected);
    }

    /// Put a second element on the track of the entry `index`, a copy of the one that
    /// is there which `edit` has changed, or that one: `[theirs, copy]`, as object and
    /// format.
    fn share(
        chna: &mut Chna,
        adm: &mut AudioFormatExtended,
        index: usize,
        edit: impl Fn([(&mut AudioObject, &mut AudioChannelFormat); 2]),
    ) {
        let entry = chna.ids[index].clone();
        let mut uid = adm.track_uids[index].clone();
        let mut format = adm.channel_format_for_track(&uid.uid).unwrap().clone();
        let of = |o: &AudioObject| o.track_uid_refs.contains(&uid.uid);
        let theirs = adm.objects.iter().position(of).unwrap();
        let mut object = adm.objects[theirs].clone();
        let id = format.id.clone();
        (object.id, object.name) = ("AO_1FFF".into(), "the second".into());
        adm.objects[theirs].name = "the first".into();
        format.id = format!("{}FFF", &id[..id.len() - 3]);
        uid.uid = "ATU_00000FFF".into();
        uid.channel_format_ref = Some(format.id.clone());
        object.track_uid_refs = vec![uid.uid.clone()];
        chna.ids.push(AudioId {
            uid: uid.uid.clone(),
            ..entry
        });
        let mine = adm.channel_formats.iter_mut().find(|f| f.id == id);
        edit([
            (&mut adm.objects[theirs], mine.unwrap()),
            (&mut object, &mut format),
        ]);
        adm.objects.push(object);
        adm.channel_formats.push(format);
        adm.track_uids.push(uid);
    }

    /// A file where the track of the entry `index` is shared, as [`share`] has it.
    fn shared(
        input: &Path,
        index: usize,
        edit: impl Fn([(&mut AudioObject, &mut AudioChannelFormat); 2]),
    ) -> PathBuf {
        let converted = input.with_file_name("converted.wav");
        run(input, &converted, 0, false).unwrap();
        let add = |chna: &mut Chna, adm: &mut AudioFormatExtended| share(chna, adm, index, &edit);
        fixtures::bw64_with_tracks(&converted, "shared.wav", add, |_, _, sample| sample)
    }

    /// A shared track that is left a speaker, or an object, makes the master set that
    /// one that is not shared does: here with a speaker after the objects, two with IDs
    /// from 10 up, a track of no element, and objects that are placed late.
    #[test]
    fn a_shared_track_is_converted_as_one_that_is_not() {
        let mut alone = None;
        // The entry whose track is shared, if any, and which of the two is silent.
        for (index, silent) in [
            (None, None),
            (Some(7), Some(0)),
            (Some(7), Some(1)),
            (Some(7), None),
            (Some(8), None),
        ] {
            let set = set_of("shared-order", |chna, adm| {
                (chna.ids[7].track_index, chna.ids[9].track_index) = (10, 8);
                for (format, label) in adm.channel_formats[6..8].iter_mut().zip(["U+090", "U-090"])
                {
                    format.blocks[0].speaker_label = Some(label.into());
                }
                for format in &mut adm.channel_formats[8..] {
                    format.blocks.remove(0);
                    format.blocks[0].gain = Some(0.25);
                }
                let silence = |mut both: [(&mut AudioObject, &mut AudioChannelFormat); 2]| {
                    // An object that is never told where it is.
                    if let Some(silent) = silent {
                        let format = &mut both[silent].1;
                        format.type_definition = TypeDefinition::Objects;
                        format.blocks[0].speaker_label = None;
                        format.blocks[0].position = None;
                    }
                };
                if let Some(index) = index {
                    share(chna, adm, index, silence);
                }
                chna.ids.remove(2);
            });
            let files = ["atmos", "atmos.metadata", "atmos.audio"]
                .map(|extension| std::fs::read(set.with_extension(extension)).unwrap());
            let alone = alone.get_or_insert_with(|| files.clone());
            assert!(files == *alone, "{index:?} {silent:?}");
        }
    }

    /// Refused by what every encoder opens a file with, and by `convert`, with the
    /// track and both names, and before anything is written.
    fn refused(shared: &Path) {
        let set = shared.with_file_name("shared.atmos");
        for curves in [false, true] {
            let errors = [
                Source::open(shared, None).err().unwrap(),
                run(shared, &set, 0, curves).unwrap_err(),
            ];
            for error in errors.map(|error| error.to_string()) {
                for said in [
                    "track 2 ",
                    "`the first` (AO_",
                    "`the second` (AO_1FFF, ATU_",
                ] {
                    assert!(error.contains(said), "{error}");
                }
            }
            assert!(!set.exists());
        }
    }

    /// Read, and converted, as the file `alone` is.
    fn as_alone(shared: &Path, alone: &Path) {
        assert!(heard(shared) == heard(alone));
        let set = shared.with_file_name("shared.atmos");
        run(shared, &set, 0, false).unwrap();
        assert!(heard(&set) == heard(alone));
        std::fs::remove_file(set).unwrap();
    }

    #[test]
    fn a_second_object_on_a_track_that_is_not_the_first_is_refused() {
        type Edit = fn(&mut AudioObject, &mut AudioChannelFormat);
        let dir = fixtures::scratch("convert", "shared-track");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 2);
        let edits: [(&str, Edit); 9] = [
            ("place", |_, format| {
                let position = Position::Cartesian {
                    x: 0.5,
                    y: 0.0,
                    z: 0.0,
                };
                format.blocks[4].position = Some(position);
            }),
            ("gain", |_, format| format.blocks[4].gain = Some(0.5)),
            ("move", |_, format| format.blocks[4].jump_position = None),
            ("width", |_, format| format.blocks[4].width = Some(0.5)),
            ("importance", |_, format| {
                format.blocks[4].importance = Some(5)
            }),
            // `convert` writes the one and the other.
            ("importance past the most", |_, format| {
                format.blocks[4].importance = Some(11)
            }),
            ("a block less", |_, format| drop(format.blocks.remove(4))),
            ("start", |object, _| object.start = at(4000)),
            ("duration", |object, _| object.duration = at(4000)),
        ];
        for (what, edit) in edits {
            println!("{what}");
            refused(&shared(&input, 1, |[_, (object, format)]| {
                edit(object, format)
            }));
        }
    }

    /// What an `audioObject` states for the whole of itself, which nothing is made of.
    #[test]
    fn objects_on_a_track_that_differ_as_a_whole_are_refused() {
        let dir = fixtures::scratch("convert", "shared-overall");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 2);
        let same = shared(&input, 1, |_| ());
        let with = |first: &str, second: &str| {
            let text = |_: &mut Chna, adm: &mut AudioFormatExtended| {
                let mut text = xml::to_xml(adm);
                for (name, stated) in [("the first", first), ("the second", second)] {
                    let named = text.find(&format!("audioObjectName=\"{name}\"")).unwrap();
                    let end = named + text[named..].find('>').unwrap() + 1;
                    text.insert_str(end, stated);
                }
                text
            };
            fixtures::bw64_written(&same, "overall.wav", text, |_, _, sample| sample)
        };
        let alone = input.with_file_name("converted.wav");
        let quiet = "<gain>0.25</gain>";
        as_alone(&with(quiet, quiet), &alone);
        refused(&with("", quiet));
        refused(&with(quiet, ""));
        refused(&with("", "<gain gainUnit=\"dB\">-6</gain>"));
        refused(&with("", "<mute>1</mute>"));
        let offset = |axis| format!("<positionOffset coordinate=\"{axis}\">0.5</positionOffset>");
        refused(&with(&offset("X"), &offset("Y")));
        // The same, written otherwise.
        let both = |a, b| offset(a) + &offset(b);
        as_alone(&with(&both("X", "Y"), &both("Y", "X")), &alone);
        let long = "<gain gainUnit=\"linear\">0.250</gain><mute>0</mute>";
        as_alone(&with(quiet, long), &alone);
        as_alone(&with("", "<gain>1.0</gain>"), &alone);
    }

    /// One after the other: each is heard, and there is one element for both.
    #[test]
    fn objects_in_turn_on_a_track_are_refused() {
        let dir = fixtures::scratch("convert", "shared-in-turn");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 2);
        refused(&shared(&input, 1, |[(first, _), (second, _)]| {
            first.duration = at(4000);
            second.start = at(4000);
        }));
    }

    #[test]
    fn a_second_object_that_says_what_the_first_does_is_left_out() {
        let dir = fixtures::scratch("convert", "shared-same");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 2);
        let shared = shared(&input, 1, |_| ());
        as_alone(&shared, &input.with_file_name("converted.wav"));
    }

    /// Whichever of the two it is: the other is the one that is written.
    #[test]
    fn an_object_that_is_silent_all_through_is_left_out() {
        type Edit = fn(&mut AudioObject, &mut AudioChannelFormat);
        let dir = fixtures::scratch("convert", "shared-silent");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 2);
        let edits: [Edit; 4] = [
            |_, format| {
                for block in &mut format.blocks {
                    block.gain = Some(0.0);
                }
            },
            |_, format| {
                for block in &mut format.blocks {
                    block.position = None;
                }
            },
            |object, _| object.start = at(FRAMES),
            // Loud, but after its end.
            |object, format| {
                object.duration = at(1000);
                format.blocks[0].gain = Some(0.0);
            },
        ];
        for edit in edits {
            for silent in [0, 1] {
                let shared = shared(&input, 1, |mut both| {
                    let (object, format) = &mut both[silent];
                    edit(object, format);
                });
                as_alone(&shared, &input.with_file_name("converted.wav"));
            }
        }
        // Of a type that nothing is made of.
        let none = shared(&input, 1, |[_, (object, format)]| {
            object.start = at(FRAMES);
            format.type_definition = TypeDefinition::HigherOrderAmbisonics;
        });
        as_alone(&none, &input.with_file_name("converted.wav"));
        // Both of such a type: the track is left out, as it is with one.
        let apart = shared(&input, 1, |[(_, first), (object, second)]| {
            object.start = at(4000);
            for format in [first, second] {
                format.type_definition = TypeDefinition::HigherOrderAmbisonics;
            }
        });
        assert_eq!(heard(&apart).1.len(), 1);
        // Nothing is heard: the one that can be written is there, whichever is first.
        for other in [0, 1] {
            let none = shared(&input, 1, |mut both| {
                let (object, format) = &mut both[other];
                object.start = at(FRAMES);
                format.type_definition = TypeDefinition::HigherOrderAmbisonics;
                for block in &mut both[1 - other].1.blocks {
                    block.gain = Some(0.0);
                }
            });
            assert_eq!(heard(&none).1.len(), 2);
        }
        // Placed after its end only, it is there until then.
        let of = |silent: usize| {
            let shared = shared(&input, 1, |mut both| {
                for block in &mut both[silent].1.blocks {
                    block.gain = Some(0.0);
                }
                let (object, format) = &mut both[1 - silent];
                object.duration = at(4800);
                format.blocks.truncate(1);
                (format.blocks[0].rtime, format.blocks[0].gain) = (at(8000), Some(0.5));
            });
            heard(&shared)
        };
        assert!(of(0) == of(1) && of(0).1[0][0].gain == 0.5);
        // Heard for one block only, it is heard.
        refused(&shared(&input, 1, |[_, (_, format)]| {
            for block in &mut format.blocks[1..] {
                block.gain = Some(0.0);
            }
        }));
    }

    /// Whichever of the two is the first.
    #[test]
    fn a_speaker_and_an_object_on_a_track_are_refused() {
        let dir = fixtures::scratch("convert", "shared-kinds");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 2);
        for speaker in [0, 1] {
            let shared = shared(&input, 1, |mut both| {
                let format = &mut both[speaker].1;
                format.type_definition = TypeDefinition::DirectSpeakers;
                format.blocks.truncate(1);
                let block = &mut format.blocks[0];
                (block.rtime, block.duration, block.jump_position) = (None, None, None);
                block.speaker_label = Some("M+030".into());
            });
            let kinds: Vec<_> = {
                let reader = WavReader::open(&shared).unwrap();
                let adm = bw64::read(&shared, &reader).unwrap().unwrap().parsed.adm;
                let ids = ["ATU_00000002", "ATU_00000FFF"].into_iter();
                ids.map(|id| adm.channel_format_for_track(id).unwrap().type_definition)
                    .collect()
            };
            assert_eq!(kinds[speaker], TypeDefinition::DirectSpeakers);
            assert_eq!(kinds[1 - speaker], TypeDefinition::Objects);
            refused(&shared);
        }
    }

    /// Two objects can be of one track UID, and so of the same blocks.
    #[test]
    fn objects_that_share_a_track_uid_are_refused_unless_they_are_the_same() {
        let dir = fixtures::scratch("convert", "shared-uid");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 1);
        for (start, fine) in [(0, true), (4000, false), (FRAMES, true)] {
            let shared = bw64_with(
                &input,
                "shared.wav",
                |adm| {
                    let mut other = adm.objects[1].clone();
                    (other.id, other.name) = ("AO_1FFF".into(), "the second".into());
                    adm.objects[1].name = "the first".into();
                    other.start = at(start);
                    adm.objects.push(other);
                },
                |_, _, sample| sample,
            );
            match fine {
                true => as_alone(&shared, &input.with_file_name("converted.wav")),
                false => refused(&shared),
            }
        }
    }

    /// A speaker feed is where its label says.
    #[test]
    fn two_speakers_on_a_track_are_refused_unless_they_are_the_same() {
        let dir = fixtures::scratch("convert", "shared-speakers");
        let input = fixtures::master_with(&dir, FRAMES as usize, 1);
        let same = shared(&input, 1, |_| ());
        as_alone(&same, &input.with_file_name("converted.wav"));
        refused(&shared(&input, 1, |[_, (_, format)]| {
            format.blocks[0].speaker_label = Some("M+000".into());
        }));
    }

    /// Two feeds of one speaker, for a writer that puts their gains on the samples.
    #[test]
    fn two_speakers_on_a_track_are_the_same_at_one_gain_only() {
        let dir = fixtures::scratch("convert", "shared-speaker-gains");
        let input = fixtures::master_with(&dir, FRAMES as usize, 1);
        for (gains, taken) in [([0.5, 0.5], true), ([0.5, 1.0], false), ([1.0, 0.5], false)] {
            let shared = shared(&input, 1, |both| {
                for ((_, format), gain) in both.into_iter().zip(gains) {
                    format.blocks[0].gain = Some(gain);
                }
            });
            let read = Source::open_with_feed_gains(&shared, None);
            assert_eq!(read.is_ok(), taken, "{gains:?}");
            // For what puts no gain on them, it is the gain that is refused.
            let set = shared.with_file_name("shared.atmos");
            let said = run(&shared, &set, 0, false).unwrap_err().to_string();
            assert!(said.contains("which cannot be carried"), "{said}");
        }
    }

    /// It is what is heard of the gains that counts, not how they are written.
    #[test]
    fn two_speakers_on_a_track_are_told_apart_by_what_is_heard() {
        let dir = fixtures::scratch("convert", "shared-speaker-heard");
        let input = fixtures::master_with(&dir, FRAMES as usize, 1);
        type Gains = &'static [(u64, f64)];
        // The gains of the one and of the other, which both end at 4000, and that of
        // the one that is left.
        let cases: [(Gains, Gains, Option<Gains>); 11] = [
            (&[(0, 0.5)], &[(0, 0.5), (2000, 0.5)], Some(&[(0, 0.5)])),
            (&[(0, 0.5)], &[(0, 0.5), (4800, 0.25)], Some(&[(0, 0.5)])),
            (&[(0, 1.0)], &[(0, 1.0), (4800, 0.25)], Some(&[])),
            (&[(0, 0.5)], &[(0, 0.5), (2000, 0.25)], None),
            // Before the first it is as that says, and of two at a sample the last is it.
            (&[(0, 0.5)], &[(100, 0.5)], Some(&[(0, 0.5)])),
            (&[(0, 0.5)], &[(100, 0.25), (100, 0.5)], None),
            (
                &[(0, 0.5)],
                &[(0, 0.5), (2000, 0.25), (2000, 0.5)],
                Some(&[(0, 0.5)]),
            ),
            (&[(0, 0.5)], &[(0, 1.0), (0, 0.0)], Some(&[(0, 0.5)])),
            // Silent all through, which the other is not.
            (&[(0, 1.0)], &[(0, 0.0)], Some(&[])),
            (&[(0, 0.5)], &[(0, 0.0), (4800, 1.0)], Some(&[(0, 0.5)])),
            (&[(0, 0.5)], &[(0, 0.0), (2000, 1.0)], None),
        ];
        for (one, other, left) in cases {
            for turned in [false, true] {
                let shared = shared(&input, 1, |both| {
                    let gains = if turned { [other, one] } else { [one, other] };
                    for ((object, format), gains) in both.into_iter().zip(gains) {
                        object.duration = at(4000);
                        let block = format.blocks[0].clone();
                        let blocks = gains.iter().map(|&(from, gain)| AudioBlockFormat {
                            rtime: at(from),
                            gain: Some(gain),
                            ..block.clone()
                        });
                        format.blocks = blocks.collect();
                    }
                });
                let read = Source::open_with_feed_gains(&shared, None);
                let Some(left) = left else {
                    assert!(read.is_err(), "{one:?} {other:?}");
                    continue;
                };
                let source = read.unwrap();
                let tracks = tracks(&shared, source.adm(), source.channels()).unwrap();
                // At every sample that it sounds, as who puts them on it has them.
                let at = |gains: &[(u64, f64)], sample| {
                    let until = gains.iter().take_while(|&&(from, _)| from <= sample);
                    let first = gains.first().map_or(1.0, |&(_, gain)| gain);
                    until.last().map_or(first, |&(_, gain)| gain)
                };
                let gains = gains_of(&tracks[1], 48_000);
                let same = (0..4000).all(|n| at(&gains, n) == at(left, n));
                assert!(same, "{one:?} {other:?} {turned}");
            }
        }
    }

    /// Objects that share a description of their moves, and start at other parts of
    /// a sample: `--curves` cuts the moves of each where it has them.
    #[test]
    fn objects_that_share_a_format_are_curved_each_from_its_start() {
        let dir = fixtures::scratch("convert", "shared-format");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 2);
        let film = |times: u64| {
            Some(Time::Fractional {
                whole_seconds: 0,
                numerator: 1001 * times,
                denominator: 30_000,
            })
        };
        for late in [1, 2] {
            let shared = bw64_with(
                &input,
                "shared.wav",
                |adm| {
                    adm.objects[late].start = film(1);
                    let format = &mut adm.channel_formats[1];
                    let id = Some(format.id.clone());
                    format.blocks.truncate(2);
                    for (block, (start, length, x)) in
                        format.blocks.iter_mut().zip([(0, 1, -1.0), (1, 2, 1.0)])
                    {
                        (block.rtime, block.duration) = (film(start), film(length));
                        block.position = Some(Position::Cartesian { x, y: 0.0, z: 0.0 });
                        block.jump_position = None;
                    }
                    for track in 1..=2 {
                        adm.track_uids[track].channel_format_ref = id.clone();
                    }
                },
                |_, _, sample| sample,
            );
            let set = dir.join("shared.atmos");
            run(&shared, &set, 0, true).unwrap();
            for path in [&shared, &set] {
                let (_, updates) = heard(path);
                for (object, updates) in updates.iter().enumerate() {
                    let expected = match object + 1 == late {
                        true => (3203, 6406),
                        false => (1602, 4805),
                    };
                    let last = updates.last().unwrap();
                    assert_eq!(last.ramp_samples, 0, "{path:?}");
                    let found = (updates[1].sample_pos, last.sample_pos);
                    assert_eq!(found, expected, "{path:?}: {object}, {late} late");
                }
            }
        }
    }

    /// A move longer than a payload can say, which `--curves` cuts, is one still if
    /// what follows at once has a ramp of its own, and that is still what follows:
    /// also where the times are no whole numbers of samples.
    #[test]
    fn a_move_that_is_cut_is_a_move_still() {
        let dir = fixtures::scratch("convert", "cut-move");
        let input = fixtures::master_of_objects(&dir, 16_000, 1);
        // Frames of film: the start of the object, 3203.2 samples in, and those of
        // its blocks round down each, and the sum of the last two up.
        let film = |times: u64| {
            Some(Time::Fractional {
                whole_seconds: 0,
                numerator: 1001 * times,
                denominator: 30_000,
            })
        };
        let moved = bw64_with(
            &input,
            "moved.wav",
            |adm| {
                adm.objects[1].start = film(2);
                let blocks = &mut adm.channel_formats[1].blocks;
                blocks.truncate(3);
                let spans = [(0, 1, -1.0), (1, 3, 1.0), (4, 2, 0.0)];
                for (block, (start, length, x)) in blocks.iter_mut().zip(spans) {
                    (block.rtime, block.duration) = (film(start), film(length));
                    block.position = Some(Position::Cartesian { x, y: 0.0, z: 0.0 });
                    block.jump_position = None;
                }
                blocks[2].jump_position = Some(JumpPosition {
                    flag: true,
                    interpolation_length: at(480),
                });
            },
            |_, _, sample| sample,
        );
        let set = dir.join("cut.atmos");
        run(&moved, &set, 0, true).unwrap();
        let source = Source::open(&set, None).unwrap();
        let parts = parts_of(&set, &source).unwrap();
        let mut objects = parts.iter().filter_map(|part| match part {
            Part::Object { keyframes, .. } => Some(keyframes),
            _ => None,
        });
        let keyframes = objects.next().unwrap();
        assert!(keyframes.iter().all(|k| k.ramp_samples <= 2047));
        assert!(hz_programme::cadence::glides(keyframes));
        let last = keyframes.last().unwrap();
        assert_eq!((last.sample_pos, last.ramp_samples), (9610, 480));
        assert_eq!(last.position[0], 0.0);
    }

    /// A size that changes along a move longer than a payload can say does so still
    /// once `--curves` cuts it, from a file and from a master set, whether the object
    /// goes anywhere or not.
    #[test]
    fn a_size_that_is_cut_goes_along_still() {
        let dir = fixtures::scratch("convert", "cut-size");
        let input = fixtures::master_of_objects(&dir, 16_000, 1);
        for (name, to) in [("moves", 1.0), ("stands", -1.0)] {
            let moved = bw64_with(
                &input,
                &format!("{name}.wav"),
                |adm| {
                    let blocks = &mut adm.channel_formats[1].blocks;
                    blocks.truncate(3);
                    let spans = [(0, 1000, -1.0), (1000, 9000, to), (10_000, 6000, to)];
                    for (block, (start, length, x)) in blocks.iter_mut().zip(spans) {
                        (block.rtime, block.duration) = (at(start), at(length));
                        block.position = Some(Position::Cartesian { x, y: 0.0, z: 0.0 });
                        block.width = Some(if start == 0 { 0.0 } else { 1.0 });
                        block.jump_position = None;
                    }
                },
                |_, _, sample| sample,
            );
            let [whole, set, file] = ["whole.atmos", "cut.atmos", "cut.wav"]
                .map(|end| dir.join(format!("{name}-{end}")));
            run(&moved, &whole, 0, false).unwrap();
            run(&moved, &set, 0, true).unwrap();
            run(&whole, &file, 0, true).unwrap();
            for path in [&moved, &whole, &set, &file] {
                let keyframes = heard(path).1.remove(0);
                // A file is for a renderer, for which it is the place that is cut.
                let cut = path == &set || path == &file && to == 1.0;
                let ramps: Vec<u32> = keyframes.iter().map(|k| k.ramp_samples).collect();
                assert_eq!(ramps.len() > 3, cut, "{path:?}: {ramps:?}");
                let way = hz_programme::path::Path::new(&keyframes);
                for sample in (0..16_000).step_by(50) {
                    let gone = (sample as f64 - 1000.0).clamp(0.0, 9000.0) / 9000.0;
                    let state = way.segment(sample, &mut 0).at(sample);
                    let off = (state.spread - gone).abs()
                        + (state.position[0] - (gone * (to + 1.0) - 1.0)).abs();
                    assert!(off < 1e-4, "{path:?} at {sample}: {state:?}");
                }
            }
        }
    }

    /// A block without `jumpPosition` is moved to all through its duration, in
    /// the file and in the master set it is converted to.
    #[test]
    fn a_block_that_states_no_jump_is_a_movement() {
        let dir = fixtures::scratch("convert", "no-jump");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 1);
        let moved = bw64_with(
            &input,
            "moved.wav",
            |adm| {
                let blocks = &mut adm.channel_formats[1].blocks;
                blocks.truncate(3);
                for (index, block) in blocks.iter_mut().enumerate() {
                    let x = [-1.0, 1.0, 1.0][index];
                    block.position = Some(Position::Cartesian { x, y: 0.0, z: 0.0 });
                    block.rtime = at(index as u64 * 3000);
                    block.duration = at(3000);
                    block.jump_position = None;
                }
            },
            |_, _, sample| sample,
        );
        let ramps = |path: &Path| -> Vec<u32> {
            let updates = heard(path).1;
            updates[0].iter().map(|k| k.ramp_samples).collect()
        };
        assert_eq!(ramps(&moved), [0, 3000, 0]);
        let set = dir.join("moved.atmos");
        run(&moved, &set, 0, false).unwrap();
        assert_eq!(ramps(&set), [0, 3000, 0]);
    }

    /// How loud an object is before it is told where is kept, at its first
    /// place, and a later block without one is passed over: in the file and in
    /// the master set it is converted to.
    #[test]
    fn a_level_before_the_first_place_is_kept_and_a_later_one_is_not() {
        let dir = fixtures::scratch("convert", "early-level");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 1);
        let early = bw64_with(
            &input,
            "early.wav",
            |adm| {
                let blocks = &mut adm.channel_formats[1].blocks;
                blocks.truncate(4);
                let said = [
                    (None, Some(0.0)),
                    (Some(-1.0), None),
                    (None, Some(0.0)),
                    (Some(1.0), None),
                ];
                for (index, block) in blocks.iter_mut().enumerate() {
                    let (x, gain) = said[index];
                    block.position = x.map(|x| Position::Cartesian { x, y: 0.0, z: 0.0 });
                    block.gain = gain;
                    block.rtime = at(index as u64 * 2000);
                    block.duration = at(2000);
                    block.jump_position = None;
                }
            },
            |_, _, sample| sample,
        );
        let said = |path: &Path| -> Vec<_> {
            let updates = heard(path).1;
            let updates = updates[0].iter();
            updates
                .map(|k| (k.sample_pos, k.position[0], k.gain, k.ramp_samples))
                .collect()
        };
        let expected = [
            (0, -1.0, 0.0, 0),
            (2000, -1.0, 1.0, 2000),
            (4000, -1.0, 1.0, 0),
            (6000, 1.0, 1.0, 2000),
            (8000, 1.0, 1.0, 0),
        ];
        assert_eq!(said(&early), expected);
        let set = dir.join("early.atmos");
        run(&early, &set, 0, false).unwrap();
        assert_eq!(said(&set), expected);
    }

    /// The events of a master are at samples of its audio, whatever rate its
    /// metadata declares.
    #[test]
    fn a_masters_events_are_at_samples_of_its_audio() {
        let dir = fixtures::scratch("convert", "rates");
        let input = fixtures::master_of_objects(&dir, FRAMES as usize, 1);
        let expected = heard(&input);
        let metadata = dir.join("m.atmos.metadata");
        let text = std::fs::read_to_string(&metadata).unwrap();
        let other = text.replace("sampleRate: 48000", "sampleRate: 96000");
        assert_ne!(other, text);
        std::fs::write(&metadata, other).unwrap();
        assert!(heard(&input) == expected);
    }
}
