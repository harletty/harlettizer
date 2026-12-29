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

/// Two sources, wherever they end up.
const OVERLAY: [&str; 14] = [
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

    for args in [
        &["encode", "--cluster", "12"][..],
        &[&["encode"][..], &OVERLAY].concat(),
        &[&["iamf", "--objects"][..], &OVERLAY].concat(),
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
            &[&["encode"][..], &OVERLAY].concat(),
            &[&["iamf", "--objects"][..], &OVERLAY].concat(),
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

/// Loud enough for a mix to weigh, and different at every sample.
fn noise(n: u64) -> i32 {
    (n.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 42) as i32 - (1 << 21)
}

fn at_once(block: AudioBlockFormat) -> AudioBlockFormat {
    AudioBlockFormat {
        jump_position: Some(JumpPosition {
            flag: true,
            interpolation_length: None,
        }),
        ..block
    }
}

/// An object that is silent up to a sample, or from it on, is so up to that sample,
/// wherever a block of the mix ends, and whether it has a place before it or not:
/// the same bytes as of an object that is always as loud and has silence in its
/// samples. It does not move, so no slide is what does it.
#[test]
fn an_object_is_loud_from_the_sample_that_says_so() {
    let dir = fixtures::scratch("slides", "silent");
    let master = fixtures::master_with(&dir, SAMPLES, 6);
    let converted = dir.join("converted.wav");
    harlettizer(&["convert"], &master, &[&converted]);
    let all = SAMPLES as u64;
    let file = |name: &str, blocks: &[AudioBlockFormat], heard: &dyn Fn(u64) -> bool| {
        fixtures::bw64_with(
            &converted,
            name,
            |adm| adm.channel_formats[OBJECT].blocks = blocks.to_vec(),
            |n, channel, sample| match channel == OBJECT {
                true if heard(n) => noise(n),
                true => 0,
                false => sample,
            },
        )
    };
    let whole = [at_once(block(0, all, 0.0, 1.0))];
    for (index, (change, before, after, placed)) in [
        (1000, 0.0, 1.0, false),
        (1000, 1.0, 0.0, false),
        (1000, 0.0, 1.0, true),
        (1000, 1.0, 0.0, true),
        (6000, 0.0, 1.0, true),
        (6000, 1.0, 0.0, true),
    ]
    .into_iter()
    .enumerate()
    {
        let mut first = at_once(block(0, change, 0.0, before));
        if !placed {
            first.position = None;
        }
        let then = at_once(block(change, all - change, 0.0, after));
        let said = file(&format!("said-{index}.wav"), &[first, then], &|_| true);
        let baked = file("baked.wav", &whole, &|n| (n >= change) == (after > 0.0));
        let set = dir.join(format!("said-{index}.atmos"));
        harlettizer(&["convert"], &said, &[&set]);
        let back = dir.join(format!("back-{index}.wav"));
        harlettizer(&["convert"], &set, &[&back]);
        for args in [
            &["encode", "--cluster", "12"][..],
            &[&["encode"][..], &OVERLAY].concat(),
            &[&["iamf", "--objects"][..], &OVERLAY].concat(),
        ] {
            let [baked, said, set, back] = [&baked, &said, &set, &back].map(|input| {
                let out = dir.join("out");
                harlettizer(args, input, &[Path::new("--out"), &out]);
                fs::read(out).unwrap()
            });
            let what = format!("{change}, {before} to {after}, {placed}: {args:?}");
            assert!(said == baked, "{what}");
            assert!(set == baked, "{what}: converted");
            assert!(back == baked, "{what}: and back");
        }
    }
}

/// A fade that a payload has no step for is on the samples of a source all the
/// same, whether the source could have had an element of its own or not.
#[test]
fn asking_for_spare_elements_that_there_are_not_changes_nothing() {
    let dir = fixtures::scratch("slides", "spare");
    // As many as a stream has, and two sources.
    let master = fixtures::master_with(&dir, SAMPLES, 10);
    let converted = dir.join("converted.wav");
    harlettizer(&["convert"], &master, &[&converted]);
    let source = 8 + 9;
    let file = |name: &str, gain: f64| {
        fixtures::bw64_with(
            &converted,
            name,
            |adm| {
                adm.channel_formats[source].blocks = vec![
                    block(0, START, 0.0, 1.0),
                    block(START, 10_240, 0.0, gain),
                    block(START + 10_240, SAMPLES as u64 - START - 10_240, 0.0, gain),
                ];
            },
            |n, channel, sample| match channel == source {
                true => noise(n),
                false => sample,
            },
        )
    };
    let written = |input: &Path, more: &[&str]| {
        let out = dir.join("out");
        let args = [&["encode"][..], &OVERLAY, more].concat();
        harlettizer(&args, input, &[Path::new("--out"), &out]);
        fs::read(out).unwrap()
    };
    let fades = file("fades.wav", 10f64.powf(-0.4 / 20.0));
    let plain = written(&fades, &[]);
    assert!(plain == written(&fades, &["--overlay-spare"]));
    assert!(plain != written(&file("stays.wav", 1.0), &[]));
}

/// An object that is put somewhere and slides on from there, all in the first access
/// unit or in a later one, is stated there before it is sent on: the same bytes as
/// when it is said where it is as that unit ends. So is one that an overlay keeps,
/// and a source that has an element of its own.
#[test]
fn a_slide_starts_where_it_is_said_to() {
    const UNIT: u64 = 40;
    // After the LFE: one that is kept, and the last, which is a source.
    const KEPT: usize = 2;
    const LAST: usize = 10;
    let dir = fixtures::scratch("slides", "start");
    let master = fixtures::master_of_objects(&dir, SAMPLES, 10);
    let converted = dir.join("converted.wav");
    harlettizer(&["convert"], &master, &[&converted]);
    let jump = |block: AudioBlockFormat, length: u64| AudioBlockFormat {
        jump_position: Some(JumpPosition {
            flag: true,
            interpolation_length: (length > 0).then(|| Time::at_sample(length, 48_000)),
        }),
        ..block
    };
    let all = SAMPLES as u64;
    let spare = [&["encode"][..], &OVERLAY, &["--overlay-spare"]].concat();
    for (object, args) in [(LAST, &["encode"][..]), (KEPT, &spare), (LAST, &spare)] {
        let written = |name: &str, blocks: Vec<AudioBlockFormat>| {
            let file = fixtures::bw64_with(
                &converted,
                name,
                |adm| {
                    // The others stay in front, and ask for no ramp: the first spare
                    // element is for the one of them that is a source.
                    for format in &mut adm.channel_formats[1..] {
                        format.blocks = vec![jump(block(0, all, 0.5, 1.0), 0)];
                    }
                    adm.channel_formats[object].blocks = blocks.clone();
                },
                |_, _, sample| sample,
            );
            let out = dir.join("out");
            harlettizer(args, &file, &[Path::new("--out"), &out]);
            fs::read(out).unwrap()
        };
        // Where it is from side to side and how high, how loud and how large. The fade
        // is from hardly heard to silence, 12 dB apart; the others start a step apart.
        let state = [0.25, 0.0, 1.0, 0.0];
        let from = |value: usize, starts: [f64; 2], there: f64| {
            let with = |to: f64| {
                let mut state = state;
                state[value] = to;
                state
            };
            (starts.map(with), with(there))
        };
        let values = [
            from(0, [0.0, 0.25], 1.0),
            from(1, [2.0 / 15.0, 3.0 / 15.0], 1.0),
            from(2, [0.004, 0.015], 0.0),
            from(3, [2.0 / 31.0, 3.0 / 31.0], 1.0),
        ];
        let moments = [(0, 0), (0, 20), (4000, 0), (4000, 20)];
        for ((at, first), (starts, there)) in moments
            .into_iter()
            .flat_map(|moment| values.map(|value| (moment, value)))
        {
            let (from, end) = (at + first, at + 1280);
            let said = |at: u64, length: u64, [x, z, gain, width]: [f64; 4]| {
                let mut block = block(at, length, x, gain);
                block.width = Some(width);
                match &mut block.position {
                    Some(Position::Cartesian { z: height, .. }) => *height = z,
                    _ => unreachable!("placed in a room"),
                }
                block
            };
            let mut streams = Vec::new();
            for start in starts {
                let slide = |start: [f64; 4]| {
                    let mut blocks = vec![
                        jump(said(at, first, start), 0),
                        said(from, end - from, there),
                        jump(said(end, all - end, there), 0),
                    ];
                    if at > 0 {
                        blocks.insert(0, jump(block(0, at, 0.5, 1.0), 0));
                    }
                    blocks
                };
                let slides = written("slides.wav", slide(start));
                let gone = (UNIT - first) as f64 / (end - from) as f64;
                let got = std::array::from_fn(|k| start[k] + (there[k] - start[k]) * gone);
                let mut spelled = slide(got);
                let step = spelled.len() - 2;
                spelled[step - 1] = jump(said(at, UNIT, got), 0);
                spelled[step] = jump(said(at + UNIT, 1280 - UNIT, there), 1280 - UNIT);
                let expected = written("spelled.wav", spelled);
                assert!(slides == expected, "{args:?}: {at}, {first}, {start:?}");
                streams.push(slides);
            }
            assert!(
                streams[0] != streams[1],
                "{args:?}: {at}, {first}, {there:?}"
            );
        }
    }
}

/// It is not lost either on the way back to where the object was, while another says
/// again where it stands and has time for it.
#[test]
fn a_start_is_not_lost_to_what_stands_still() {
    let dir = fixtures::scratch("slides", "still");
    let master = fixtures::master_of_objects(&dir, SAMPLES, 10);
    let converted = dir.join("converted.wav");
    harlettizer(&["convert"], &master, &[&converted]);
    let jump = |block: AudioBlockFormat, length: u64| AudioBlockFormat {
        jump_position: Some(JumpPosition {
            flag: true,
            interpolation_length: (length > 0).then(|| Time::at_sample(length, 48_000)),
        }),
        ..block
    };
    let all = SAMPLES as u64;
    let spare = [&["encode"][..], &OVERLAY, &["--overlay-spare"]].concat();
    // After the LFE: two that are kept, and the last two, which are sources.
    for (object, still, args) in [
        (10, 9, &["encode"][..]),
        (2, 3, &spare),
        (2, 10, &spare),
        (10, 2, &spare),
        (10, 9, &spare),
    ] {
        for again in [4040, 4096, 4319] {
            let written = |start: f64| {
                let file = fixtures::bw64_with(
                    &converted,
                    "still.wav",
                    |adm| {
                        for format in &mut adm.channel_formats[1..] {
                            format.blocks = vec![jump(block(0, all, 0.5, 1.0), 0)];
                        }
                        adm.channel_formats[still].blocks = vec![
                            jump(block(0, again, 0.5, 1.0), 0),
                            jump(block(again, all - again, 0.5, 1.0), 1536),
                        ];
                        adm.channel_formats[object].blocks = vec![
                            jump(block(0, 4000, 1.0, 1.0), 0),
                            jump(block(4000, 1, start, 1.0), 0),
                            jump(block(4001, all - 4001, 1.0, 1.0), 512),
                        ];
                    },
                    |_, _, sample| sample,
                );
                let out = dir.join("out");
                harlettizer(args, &file, &[Path::new("--out"), &out]);
                fs::read(out).unwrap()
            };
            assert!(
                written(-1.0) != written(0.0),
                "{args:?}: {object}, {still}, {again}"
            );
        }
    }
}

/// The account of an overlay says how loud a source is at each sample of a block:
/// the samples it was given, times that, are what was mixed.
#[test]
fn the_account_says_how_a_source_fades() {
    let dir = fixtures::scratch("slides", "account");
    let master = fixtures::master_with(&dir, SAMPLES, 6);
    let converted = dir.join("converted.wav");
    harlettizer(&["convert"], &master, &[&converted]);
    let end = START + 5120;
    let fades = fixtures::bw64_with(
        &converted,
        "fades.wav",
        |adm| {
            adm.channel_formats[OBJECT].blocks = vec![
                block(0, START, 0.0, 1.0),
                block(START, 5120, 0.0, 0.25),
                block(end, SAMPLES as u64 - end, 0.0, 0.25),
            ];
        },
        |_, _, sample| sample,
    );
    let [report, iamf] = [&["encode"][..], &["iamf", "--objects"]].map(|command| {
        let report = dir.join("report.txt");
        let told = format!("--overlay-report={}", report.display());
        let args = [command, &OVERLAY, &[&told[..]]].concat();
        harlettizer(&args, &fades, &[Path::new("--out"), &dir.join("out")]);
        fs::read_to_string(report).unwrap()
    });
    assert!(report == iamf);
    let (mut at, mut fading, mut seen) = (0, false, 0);
    for line in report.lines() {
        let words: Vec<&str> = line.split(' ').collect();
        let number = |index: usize| words[index].parse::<f64>().unwrap();
        match words[0] {
            "block" => at = number(2) as u64,
            // The second of the two sources: the first stays as it is.
            "g" => {
                fading = words[1] == "1";
                assert!(!fading || number(2) == 1.0, "{line}");
            }
            "f" => {
                assert!(fading, "{line}");
                let (first, frames) = (number(2) as u64, number(3) as u64);
                for (sample, gain) in [(first, number(4)), (first + frames, number(5))] {
                    let gone = (at + sample).clamp(START, end) - START;
                    let wanted = 1.0 - 0.75 * gone as f64 / 5120.0;
                    assert!((gain - wanted).abs() < 1e-9, "{at}: {line}");
                }
                seen += frames;
            }
            _ => {}
        }
    }
    assert_eq!(seen, SAMPLES as u64);
}
