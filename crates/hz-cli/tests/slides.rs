//! An object that a description moves and fades all through a block is mixed
//! along the way, by what decides a mix a block at a time.
#[allow(dead_code)]
#[path = "../src/fixtures.rs"]
mod fixtures;

use hz_io::adm::Time;
use hz_io::adm::model::{AudioBlockFormat, JumpPosition, Position};
use std::fs;
use std::path::Path;
use std::process::Command;

const SAMPLES: usize = 16_000;
/// The last of the objects, which an overlay takes as a source.
const OBJECT: usize = 8 + 5;
/// Where it starts to move, and the steps it is there in: what a mix is decided on.
const START: u64 = 2560;
const STEP: u64 = 1280;
const STEPS: u64 = 4;

/// From the left wall at a gain of 1 to the right one at 0.25.
fn block(start: u64, length: u64, way: f64, gain: f64) -> AudioBlockFormat {
    AudioBlockFormat {
        id: format!("AB_00031001_{:08X}", start + 1),
        rtime: Some(Time::at_sample(start, 48_000)),
        duration: Some(Time::at_sample(length, 48_000)),
        cartesian: Some(true),
        position: Some(Position::Cartesian {
            x: 2.0 * way - 1.0,
            y: 1.0,
            z: 0.0,
        }),
        gain: Some(gain),
        ..AudioBlockFormat::default()
    }
}

fn harlettizer(args: &[&str], input: &Path, out: &[&Path]) {
    let settings = input.with_file_name("settings.yaml");
    // Settings that set nothing, whatever this machine has.
    fs::write(&settings, "evolution_key: null\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_harlettizer"))
        .args(args)
        .arg("--config")
        .arg(&settings)
        .arg(input)
        .args(out)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{args:?}: {said}");
}

/// The same bytes as of the movement spelled out in short ramps, with the fade on
/// its samples: levels that a gain on the way makes whole numbers of.
#[test]
fn a_slide_is_mixed_as_it_goes() {
    let dir = fixtures::scratch("slides", "mixed");
    let master = fixtures::master_with(&dir, SAMPLES, 6);
    let converted = dir.join("converted.wav");
    harlettizer(&["convert"], &master, &[&converted]);
    let length = STEP * STEPS;
    let end = START + length;
    let rest = SAMPLES as u64 - end;
    let loud = |n: u64| (n as i32 * 7919 % 401 - 200) * 4 * length as i32;
    let faded = |n: u64| {
        let gone = n.clamp(START, end) - START;
        loud(n) / (4 * length as i32) * (4 * length - 3 * gone) as i32
    };
    let file = |name: &str, blocks: &[AudioBlockFormat], sound: &dyn Fn(u64) -> i32| {
        fixtures::bw64_with(
            &converted,
            name,
            |adm| adm.channel_formats[OBJECT].blocks = blocks.to_vec(),
            |n, channel, sample| match channel == OBJECT {
                true => sound(n),
                false => sample,
            },
        )
    };
    let jump = |block: AudioBlockFormat, length: u64| AudioBlockFormat {
        jump_position: Some(JumpPosition {
            flag: true,
            interpolation_length: (length > 0).then(|| Time::at_sample(length, 48_000)),
        }),
        ..block
    };
    let still = block(0, START, 0.0, 1.0);
    let slide = [
        still.clone(),
        block(START, length, 1.0, 0.25),
        block(end, rest, 1.0, 0.25),
    ];
    let mut spelled = vec![still];
    spelled.extend((0..STEPS).map(|step| {
        let way = (step + 1) as f64 / STEPS as f64;
        jump(block(START + step * STEP, STEP, way, 1.0), STEP)
    }));
    let jumped = slide.clone().map(|block| jump(block, 0));
    let slides = file("slides.wav", &slide, &loud);
    let spelled = file("spelled.wav", &spelled, &faded);
    let jumped = file("jumped.wav", &jumped, &loud);

    let overlay = [
        "--overlay",
        "2",
        "--overlay-cost",
        "0",
        "--overlay-drift",
        "0",
        "--overlay-spread",
        "0",
        "--overlay-wobble",
        "0",
        "--overlay-level",
        "0",
        "--overlay-masking",
        "0",
    ];
    for args in [
        &["encode", "--cluster", "12"][..],
        &[&["encode"][..], &overlay].concat(),
        &[&["iamf", "--objects"][..], &overlay].concat(),
    ] {
        let written = |input: &Path| {
            let out = input.with_extension("out");
            harlettizer(args, input, &[Path::new("--out"), &out]);
            fs::read(out).unwrap()
        };
        let expected = written(&spelled);
        assert!(written(&slides) == expected, "{args:?}");
        assert!(written(&jumped) != expected, "{args:?}: a jump");
    }
}
