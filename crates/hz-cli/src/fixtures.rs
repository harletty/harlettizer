//! What the tests encode: a small master written for them, and a place
//! under `target/` to write it and their outputs.

use hz_io::adm::chna::Chna;
use hz_io::adm::model::AudioFormatExtended;
use hz_io::adm::{bw64, xml};
use hz_io::container::wav::{RiffKind, Slot, WavFormat, WavReader, WavWriter};
use std::path::{Path, PathBuf};

/// A master set in `dir`, `samples` long, of a 7.1 bed and two objects
/// circling the room, a tone on each channel: its config's path.
pub(crate) fn master(dir: &Path, samples: usize) -> PathBuf {
    master_with(dir, samples, 2)
}

/// [`master`] with `objects` objects circling the room, every other one
/// climbing to the ceiling, on the channels after the bed's: with two,
/// [`master`] itself, to the byte.
pub(crate) fn master_with(dir: &Path, samples: usize, objects: usize) -> PathBuf {
    const BED: [(&str, u32); 8] = [
        ("L", 0),
        ("R", 1),
        ("C", 2),
        ("LFE", 3),
        ("Lss", 4),
        ("Rss", 5),
        ("Lrs", 6),
        ("Rrs", 7),
    ];
    master_on(dir, samples, &BED, objects)
}

/// [`master_with`] with no bed but the LFE, which is the master an encode
/// carries as it is, with no fold: its channels are the LFE's and then the
/// objects'.
pub(crate) fn master_of_objects(dir: &Path, samples: usize, objects: usize) -> PathBuf {
    master_on(dir, samples, &[("LFE", 3)], objects)
}

/// A master set in `dir`, `samples` long, of the bed `bed` and `objects`
/// objects after it, numbered from past the bed's last: its config's path.
pub(crate) fn master_on(
    dir: &Path,
    samples: usize,
    bed: &[(&str, u32)],
    objects: usize,
) -> PathBuf {
    let first = bed.iter().map(|(_, id)| id + 1).max().unwrap_or(0);
    let ids = || (first..).take(objects);
    let stated: Vec<String> = bed.iter().map(|(_, id)| id.to_string()).collect();
    let mut config = format!(
        "language: eng\nversion: 0.5.1\npresentations:\n  - type: home\n    simplified: \
         false\n    metadata: m.atmos.metadata\n    audio: m.atmos.audio\n    offset: 0.0\n    \
         fps: 24\n    scBedConfiguration: [{}]\n    creationTool: test\n    \
         creationToolVersion: 0.0.0\n    bedInstances:\n      - channels:\n",
        stated.join(", ")
    );
    for &(name, id) in bed {
        config.push_str(&format!(
            "          - channel: {name}\n            ID: {id}\n"
        ));
    }
    config.push_str("    objects:\n");
    for id in ids() {
        config.push_str(&format!("      - ID: {id}\n"));
    }
    let path = dir.join("m.atmos");
    std::fs::write(&path, config).unwrap();

    let mut events = String::from("sampleRate: 48000\nevents:\n");
    for &(_, id) in bed {
        events.push_str(&format!(
            "  - ID: {id}\n    samplePos: 0\n    active: true\n    importance: 1.0\n    \
             gain: 0\n    rampLength: 0\n"
        ));
    }
    // Each object somewhere new every 1000 samples, ramping there, each
    // going round the other way from the one before, set apart from the
    // others, and every other one climbing to the ceiling.
    for (k, id) in ids().enumerate() {
        for step in 0..=samples / 1000 {
            let turn = (step as f64 / 6.0 + k as f64 / objects as f64) * std::f64::consts::TAU;
            let way = if k % 2 == 0 { 1.0 } else { -1.0 };
            let (x, y, z) = (
                way * turn.sin(),
                turn.cos(),
                (((k % 2) * step) as f64 / 20.0).min(1.0),
            );
            events.push_str(&format!(
                "  - ID: {id}\n    samplePos: {}\n    active: true\n    pos: [{x:.4}, \
                 {y:.4}, {z:.4}]\n    snap: false\n    elevation: true\n    zones: all\n    \
                 size: 0.0\n    importance: 1.0\n    gain: 0\n    rampLength: 512\n",
                step * 1000
            ));
        }
    }
    std::fs::write(dir.join("m.atmos.metadata"), events).unwrap();

    let width = bed.len() + objects;
    let mut audio = hz_io::container::caf::CafWriter::create(
        &dir.join("m.atmos.audio"),
        hz_io::container::pcm::PcmFormat::master(48_000.0, width as u32),
    )
    .unwrap();
    let pcm: Vec<i32> = (0..samples * width)
        .map(|i| {
            let (channel, n) = (i % width, i / width);
            let hz = 110.0 * (channel + 1) as f64 * 1.37;
            let phase = std::f64::consts::TAU * hz * n as f64 / 48_000.0;
            (phase.sin() * f64::from(1 << 20)).round() as i32
        })
        .collect();
    audio.write_frames(&pcm).unwrap();
    audio.finish().unwrap();
    path
}

/// [`master`] with `objects` objects: the two it has, and after them more
/// going round at heights of their own, each its own way — unlike
/// [`master_with`]'s, set apart and climbing, which other tests pin.
pub(crate) fn master_of(dir: &Path, samples: usize, objects: u32) -> PathBuf {
    const BED: [(&str, u32); 8] = [
        ("L", 0),
        ("R", 1),
        ("C", 2),
        ("LFE", 3),
        ("Lss", 4),
        ("Rss", 5),
        ("Lrs", 6),
        ("Rrs", 7),
    ];
    let objects: Vec<u32> = (8..8 + objects).collect();
    let mut config = String::from(
        "language: eng\nversion: 0.5.1\npresentations:\n  - type: home\n    simplified: \
         false\n    metadata: m.atmos.metadata\n    audio: m.atmos.audio\n    offset: 0.0\n    \
         fps: 24\n    scBedConfiguration: [0, 1, 2, 3, 4, 5, 6, 7]\n    creationTool: test\n    \
         creationToolVersion: 0.0.0\n    bedInstances:\n      - channels:\n",
    );
    for (name, id) in BED {
        config.push_str(&format!(
            "          - channel: {name}\n            ID: {id}\n"
        ));
    }
    config.push_str("    objects:\n");
    for id in &objects {
        config.push_str(&format!("      - ID: {id}\n"));
    }
    let path = dir.join("m.atmos");
    std::fs::write(&path, config).unwrap();

    let mut events = String::from("sampleRate: 48000\nevents:\n");
    for (_, id) in BED {
        events.push_str(&format!(
            "  - ID: {id}\n    samplePos: 0\n    active: true\n    importance: 1.0\n    \
             gain: 0\n    rampLength: 0\n"
        ));
    }
    // Each object somewhere new every 1000 samples, ramping there, the
    // two going round opposite ways and one of them climbing.
    for (k, &id) in objects.iter().enumerate() {
        for step in 0..=samples / 1000 {
            let turn = (step as f64 / 6.0 + k as f64 / 2.0) * std::f64::consts::TAU;
            let way = if k % 2 == 0 { 1.0 } else { -1.0 };
            let z = if k < 2 {
                (k * step) as f64 / 20.0
            } else {
                (k % 4) as f64 / 4.0
            };
            let (x, y) = (way * turn.sin(), turn.cos());
            events.push_str(&format!(
                "  - ID: {id}\n    samplePos: {}\n    active: true\n    pos: [{x:.4}, \
                 {y:.4}, {z:.4}]\n    snap: false\n    elevation: true\n    zones: all\n    \
                 size: 0.0\n    importance: 1.0\n    gain: 0\n    rampLength: 512\n",
                step * 1000
            ));
        }
    }
    std::fs::write(dir.join("m.atmos.metadata"), events).unwrap();

    let width = BED.len() + objects.len();
    let mut audio = hz_io::container::caf::CafWriter::create(
        &dir.join("m.atmos.audio"),
        hz_io::container::pcm::PcmFormat::master(48_000.0, width as u32),
    )
    .unwrap();
    let pcm: Vec<i32> = (0..samples * width)
        .map(|i| {
            let (channel, n) = (i % width, i / width);
            let hz = 110.0 * (channel + 1) as f64 * 1.37;
            let phase = std::f64::consts::TAU * hz * n as f64 / 48_000.0;
            (phase.sin() * f64::from(1 << 20)).round() as i32
        })
        .collect();
    audio.write_frames(&pcm).unwrap();
    audio.finish().unwrap();
    path
}

/// Fixtures go under `target/`, never the system temp directory.
pub(crate) fn scratch(area: &str, name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/test-fixtures/hz-cli")
        .join(area)
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The BW64 file `converted` as another, `name`, beside it: its description as
/// `edit` leaves it, and the sample `n` of a channel as
/// `sound(n, channel, sample)` has it.
pub(crate) fn bw64_with(
    converted: &Path,
    name: &str,
    edit: impl Fn(&mut AudioFormatExtended),
    sound: impl Fn(u64, usize, i32) -> i32,
) -> PathBuf {
    bw64_with_tracks(converted, name, |_, adm| edit(adm), sound)
}

/// [`bw64_with`], where `edit` has the track table as well.
pub(crate) fn bw64_with_tracks(
    converted: &Path,
    name: &str,
    edit: impl Fn(&mut Chna, &mut AudioFormatExtended),
    sound: impl Fn(u64, usize, i32) -> i32,
) -> PathBuf {
    let written = |chna: &mut Chna, adm: &mut AudioFormatExtended| {
        edit(chna, adm);
        xml::to_xml(adm)
    };
    bw64_written(converted, name, written, sound)
}

/// [`bw64_with_tracks`], its description the text that `written` makes of it.
pub(crate) fn bw64_written(
    converted: &Path,
    name: &str,
    written: impl Fn(&mut Chna, &mut AudioFormatExtended) -> String,
    sound: impl Fn(u64, usize, i32) -> i32,
) -> PathBuf {
    let format = *WavReader::open(converted).unwrap().format();
    bw64_as(converted, name, format, written, sound)
}

/// [`bw64_written`], its samples in `format`.
pub(crate) fn bw64_as(
    converted: &Path,
    name: &str,
    format: WavFormat,
    written: impl Fn(&mut Chna, &mut AudioFormatExtended) -> String,
    sound: impl Fn(u64, usize, i32) -> i32,
) -> PathBuf {
    let mut reader = WavReader::open(converted).unwrap();
    let mut description = bw64::read(converted, &reader).unwrap().unwrap();
    let text = written(&mut description.chna, &mut description.parsed.adm);
    let mut chunks = bw64::chunks(&description.chna, description.adm());
    chunks[1].body = text.into_bytes();
    let layout = [
        Slot::Ds64,
        Slot::Fmt,
        Slot::Other(chunks[0].clone()),
        Slot::Data,
        Slot::Other(chunks[1].clone()),
    ];
    let path = converted.with_file_name(name);
    let mut writer = WavWriter::create_with_layout(&path, RiffKind::Bw64, format, &layout).unwrap();
    let channels = format.pcm.channels as usize;
    let mut samples = vec![0; reader.frames() as usize * channels];
    assert_eq!(
        reader.read_frames(&mut samples).unwrap() as u64,
        reader.frames()
    );
    for (index, sample) in samples.iter_mut().enumerate() {
        *sample = sound((index / channels) as u64, index % channels, *sample);
    }
    writer.write_frames(&samples).unwrap();
    writer.finish().unwrap();
    path
}
