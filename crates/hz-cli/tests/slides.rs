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
/// its samples: levels that a gain on the way makes whole numbers of. And the same
/// of the master set it is converted to, for a move as short as a step too.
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

    // A move that a payload can say in one, which nothing follows, or a block at
    // once: one that says how long it takes itself, or not, there or elsewhere. Or
    // one that lasts to the end.
    type Next = Option<(f64, Option<u64>)>;
    let short = |from: u64, to: u64, then: Next| {
        let mut blocks = vec![block(0, from, 0.0, 1.0), block(from, to - from, 1.0, 0.25)];
        blocks.extend(then.map(|(way, ramp)| {
            let gain = if way == 1.0 { 0.25 } else { 1.0 };
            let next = block(to, SAMPLES as u64 - to, way, gain);
            match ramp {
                Some(ramp) => jump(next, ramp),
                None => next,
            }
        }));
        blocks
    };
    let (step, last) = (START + STEP, SAMPLES as u64);
    for (name, blocks) in [
        ("long", slide.to_vec()),
        ("step", short(START, step, None)),
        ("off-step", short(START, START + 1920, None)),
        ("still", short(START, step, Some((1.0, None)))),
        ("jump", short(START, step, Some((0.5, Some(0))))),
        ("ramp", short(START, step, Some((0.5, Some(480))))),
        ("ramp-in-place", short(START, step, Some((1.0, Some(480))))),
        (
            "ramp-to-the-end",
            short(START, step, Some((0.5, Some(last - step)))),
        ),
        ("to-the-end", short(last - 1920, last, None)),
    ] {
        let input = file(&format!("{name}.wav"), &blocks, &loud);
        let set = dir.join(format!("{name}.atmos"));
        harlettizer(&["convert"], &input, &[&set]);
        let at_once = blocks.iter().map(|b| match b.jump_position {
            Some(_) => b.clone(),
            None => jump(b.clone(), 0),
        });
        let at_once: Vec<_> = at_once.collect();
        let at_once = file("at-once.wav", &at_once, &loud);
        for args in [
            &["encode", "--cluster", "12"][..],
            &[&["encode"][..], &overlay].concat(),
            &[&["iamf", "--objects"][..], &overlay].concat(),
        ] {
            let [direct, converted, at_once] = [&input, &set, &at_once].map(|input| {
                let out = dir.join("out");
                harlettizer(args, input, &[Path::new("--out"), &out]);
                fs::read(out).unwrap()
            });
            assert!(direct == converted, "{name}: {args:?}");
            assert!(direct != at_once, "{name}: {args:?}: a jump");
        }
        // Where the path is drawn anew the fade goes with it too.
        let [direct, converted, at_once] = [&input, &set, &at_once].map(|input| {
            let out = dir.join("out");
            let args = ["encode", "--cluster", "12", "--curves"];
            harlettizer(&args, input, &[Path::new("--out"), &out]);
            fs::read(out).unwrap()
        });
        assert!(direct != at_once, "{name}: a jump, with --curves");
        assert!(converted != at_once, "{name}: a jump, converted");
    }
}

/// A move that is over slows no later jump of another object, in a file or in the
/// master set it is converted to.
#[test]
fn a_slide_that_is_over_is_over_in_a_master_too() {
    let dir = fixtures::scratch("slides", "over");
    let master = fixtures::master_of_objects(&dir, SAMPLES, 2);
    let converted = dir.join("converted.wav");
    harlettizer(&["convert"], &master, &[&converted]);
    let jump = |start: u64, length: u64, way: f64| AudioBlockFormat {
        jump_position: Some(JumpPosition {
            flag: true,
            interpolation_length: None,
        }),
        ..block(start, length, way, 1.0)
    };
    // One object moves through its last block, or says that it is there after it;
    // the other jumps long after that.
    let file = |name: &str, slides: bool| {
        let end = START + 1920;
        let rest = SAMPLES as u64 - 10_000;
        let input = fixtures::bw64_with(
            &converted,
            name,
            |adm| {
                let blocks = [block(0, START, 0.0, 1.0), block(START, 1920, 1.0, 1.0)];
                adm.channel_formats[1].blocks = blocks.to_vec();
                if !slides {
                    // The same, and that it is over said in the file.
                    let still = jump(end, SAMPLES as u64 - end, 1.0);
                    adm.channel_formats[1].blocks.push(still);
                }
                let blocks = [jump(0, 10_000, 0.0), jump(10_000, rest, 1.0)];
                adm.channel_formats[2].blocks = blocks.to_vec();
            },
            |_, _, sample| sample,
        );
        let set = input.with_extension("atmos");
        harlettizer(&["convert"], &input, &[&set]);
        [input, set].map(|input| {
            let out = dir.join("out");
            harlettizer(&["encode"], &input, &[Path::new("--out"), &out]);
            fs::read(out).unwrap()
        })
    };
    let [direct, converted] = file("over.wav", true);
    assert!(direct == converted);
    assert!(file("said.wav", false) == [direct, converted]);
}
