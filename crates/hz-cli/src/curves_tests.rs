//! `--curves`, from a master rounded to the payload's grid to the positions a
//! decoder of what was written is given.

use crate::fixtures;
use hz_meta::oamd::{Fine, ObjectAudioMetadata, Position};
use hz_programme::path::Path as Trajectory;
use hz_programme::source::Source;
use hz_programme::{Part, cadence, curve_parts, parts_of};
use hz_render::Keyframe;
use std::path::{Path, PathBuf};

/// Four seconds: some twenty steps of the slower object's.
const SAMPLES: usize = 150 * BLOCK;

/// The samples a renderer states a position every, and ramps to it over.
const BLOCK: usize = 1280;

const OBJECTS: usize = 2;

/// Where the objects were mixed: one crossing the room and climbing at one
/// pace, the other going a quarter of the way round it.
fn mixed(object: usize, sample: f64) -> [f64; 3] {
    let along = sample / SAMPLES as f64;
    if object == 0 {
        [1.4 * along - 0.7, 0.3, 0.9 * along]
    } else {
        let turn = along * std::f64::consts::FRAC_PI_2;
        [0.9 * turn.sin(), 0.9 * turn.cos(), 0.0]
    }
}

/// A master of two objects whose positions were read back from a payload:
/// each the nearest whole step to where it was mixed, stated when it changes.
fn rounded(dir: &Path) -> PathBuf {
    stated(dir, &[on_the_grid(0), on_the_grid(1)])
}

/// One of the two objects, as a payload states it.
fn on_the_grid(object: usize) -> Vec<Keyframe> {
    let mut out: Vec<Keyframe> = Vec::new();
    for block in 0..=SAMPLES / BLOCK {
        let position = Position::from_master(mixed(object, (block * BLOCK) as f64)).to_master();
        if out.last().is_none_or(|last| last.position != position) {
            out.push(Keyframe {
                sample_pos: (block.saturating_sub(1) * BLOCK) as u64,
                position,
                ramp_samples: if block == 0 { 0 } else { BLOCK as u32 },
                ..Keyframe::default()
            });
        }
    }
    out
}

/// A master of an object for each of these lists of updates.
fn stated(dir: &Path, objects: &[Vec<Keyframe>]) -> PathBuf {
    let path = fixtures::master_of_objects(dir, SAMPLES, objects.len());
    let mut events = String::from(
        "sampleRate: 48000\nevents:\n  - ID: 3\n    samplePos: 0\n    active: true\n    \
         importance: 1.0\n    gain: 0\n    rampLength: 0\n",
    );
    for (object, keyframes) in objects.iter().enumerate() {
        for k in keyframes {
            let [x, y, z] = k.position;
            events.push_str(&format!(
                "  - ID: {}\n    samplePos: {}\n    active: true\n    pos: [{x}, {y}, {z}]\n    \
                 snap: false\n    elevation: true\n    zones: all\n    size: 0.0\n    \
                 importance: 1.0\n    gain: 0\n    rampLength: {}\n",
                4 + object,
                k.sample_pos,
                k.ramp_samples,
            ));
        }
    }
    std::fs::write(dir.join("m.atmos.metadata"), events).unwrap();
    path
}

/// How far, in steps of the payload's grid, `at` is from where the objects
/// were mixed: the mean over the programme's middle, past what its ends do.
fn off(mut at: impl FnMut(usize, u64) -> [f64; 3]) -> f64 {
    let (mut sum, mut count) = (0.0, 0);
    for sample in (SAMPLES as u64 / 8..SAMPLES as u64 * 7 / 8).step_by(240) {
        for object in 0..OBJECTS {
            let (want, at) = (mixed(object, sample as f64), at(object, sample));
            let steps = [31.0, 31.0, 15.0];
            sum += (0..3)
                .map(|axis| (want[axis] - at[axis]).abs() * steps[axis])
                .fold(0.0, f64::max);
            count += 1;
        }
    }
    sum / f64::from(count)
}

/// Where a decoder has each object of a TrueHD stream over its programme,
/// `whole` when it steps over the extended element.
fn played(stream: &[u8], whole: bool) -> Vec<Vec<[f64; 3]>> {
    let mut out = vec![Vec::with_capacity(SAMPLES); OBJECTS];
    let mut from = [[0.0; 3]; OBJECTS];
    let (mut to, mut start, mut ramp) = (from, 0u64, 0u64);
    let (mut at, mut unit, mut substreams, mut evolution) = (0, 0u64, 0, false);
    let place = |from: [f64; 3], to: [f64; 3], start: u64, ramp: u64, t: u64| {
        if t >= start + ramp {
            return to;
        }
        let along = (t - start) as f64 / ramp as f64;
        std::array::from_fn(|axis| from[axis] + (to[axis] - from[axis]) * along)
    };
    while at < stream.len() {
        let read = hz_mlp::reader::access_unit(&stream[at..], substreams, evolution).unwrap();
        if let Some(sync) = &read.major_sync {
            substreams = sync.substreams;
            evolution = sync.flags & (1 << 12) != 0;
        }
        at += read.bytes;
        let payload = read
            .evolution
            .iter()
            .flat_map(|extra| &extra.payloads)
            .find(|payload| payload.id == 11);
        let stated = payload.map(|payload| {
            (
                u64::from(payload.sample_offset.unwrap_or(0)),
                ObjectAudioMetadata::read(&payload.bytes).unwrap(),
            )
        });
        for n in 0..40 {
            let t = unit * 40 + n;
            if let Some((offset, metadata)) = &stated
                && *offset == n
            {
                let block = &metadata.blocks[0];
                for object in 0..OBJECTS {
                    let render = block.objects[1 + object].render.unwrap();
                    from[object] = place(from[object], to[object], start, ramp, t);
                    to[object] = if whole {
                        render.position.to_master()
                    } else {
                        render.to_master()
                    };
                }
                (start, ramp) = (t, u64::from(block.ramp.samples()));
            }
            for object in 0..OBJECTS {
                out[object].push(place(from[object], to[object], start, ramp, t));
            }
        }
        unit += 1;
    }
    out
}

fn run(arguments: &[&str]) {
    use clap::Parser;
    let cli = crate::Cli::try_parse_from(std::iter::once(&"harlettizer").chain(arguments)).unwrap();
    let ended = crate::execute(cli, &mut crate::encode::Session::default());
    let success = std::process::ExitCode::SUCCESS;
    assert_eq!(format!("{ended:?}"), format!("{success:?}"));
}

/// A stream of a rounded master has its objects a part of a step out. With
/// `--curves` a decoder has them on the path that was redrawn, to a tenth of
/// a step, which is closer to where they were mixed; and one that steps over
/// the extended element has them no further out than they were.
#[test]
fn a_truehd_stream_has_the_movement_back() {
    let dir = fixtures::scratch("curves", "truehd");
    let input = rounded(&dir);
    // No settings but these: not the ones of whoever runs the tests.
    let settings = dir.join("settings.yaml");
    std::fs::write(&settings, "").unwrap();
    let stream = |name: &str, options: &[&str]| {
        let out = dir.join(name);
        let mut arguments = vec!["--config", settings.to_str().unwrap()];
        arguments.extend(["encode", input.to_str().unwrap(), "--fast", "--out"]);
        arguments.push(out.to_str().unwrap());
        arguments.extend(options);
        run(&arguments);
        std::fs::read(out).unwrap()
    };
    let as_it_was = played(&stream("plain.thd", &[]), false);
    let bytes = stream("curves.thd", &["--curves"]);
    let (fine, whole) = (played(&bytes, false), played(&bytes, true));

    // What the encode set out to say, and how far what is played is from it:
    // half a fifth of a step, and the little an object moves in a unit.
    let mut parts = parts_of(&input, &Source::open(&input, None).unwrap()).unwrap();
    curve_parts(&mut parts, 48_000);
    let paths: Vec<Trajectory> = parts
        .iter()
        .filter_map(|part| match part {
            Part::Object { keyframes, .. } => Some(Trajectory::new(keyframes)),
            _ => None,
        })
        .collect();
    let furthest = |played: &[Vec<[f64; 3]>]| {
        let mut furthest = 0.0f64;
        for (path, played) in paths.iter().zip(played) {
            let mut hint = 0;
            for (t, at) in played.iter().enumerate() {
                let want = path.segment(t as u64, &mut hint).at(t as u64).position;
                for axis in 0..3 {
                    let steps = (want[axis] - at[axis]).abs() * [31.0, 31.0, 15.0][axis];
                    furthest = furthest.max(steps);
                }
            }
        }
        furthest
    };
    let (fine_out, whole_out) = (furthest(&fine), furthest(&whole));
    let [before, fine, whole] =
        [&as_it_was, &fine, &whole].map(|played| off(|object, t| played[object][t as usize]));
    println!(
        "steps out: {before:.3}, with curves {fine:.3}, in whole steps {whole:.3}; \
         from the path {fine_out:.3} and {whole_out:.3}"
    );
    assert!(fine_out < 0.12, "{fine_out}");
    assert!(whole_out < 0.52, "{whole_out}");
    assert!(
        before > 0.25 && fine < before / 1.5,
        "{fine} against {before}"
    );
    assert!(whole < before * 1.1, "{whole} against {before}");
}

/// The curve is there whichever way the master is converted, and at the same
/// places: in an ADM file in blocks that go no further than a step, in a
/// master set in ramps a payload can state. Converting what was converted
/// changes nothing, since nothing of it is on the grid any more.
#[test]
fn a_converted_master_has_the_movement_back() {
    let dir = fixtures::scratch("curves", "convert");
    let input = rounded(&dir);
    let adm = dir.join("curved.wav");
    let plain = dir.join("plain.wav");
    let back = dir.join("back.atmos");
    let from_adm = dir.join("from-adm.atmos");
    let run = |from: &Path, to: &Path, curves: bool| {
        let mut arguments = vec!["convert", from.to_str().unwrap(), to.to_str().unwrap()];
        arguments.extend(curves.then_some("--curves"));
        run(&arguments);
    };
    run(&input, &adm, true);
    run(&input, &plain, false);
    run(&adm, &back, true);
    run(&plain, &from_adm, true);

    let updates = |path: &Path| -> Vec<Vec<Keyframe>> {
        parts_of(path, &Source::open(path, None).unwrap())
            .unwrap()
            .into_iter()
            .filter_map(|part| match part {
                Part::Object { keyframes, .. } => Some(keyframes),
                _ => None,
            })
            .collect()
    };
    let distance = |updates: &[Vec<Keyframe>]| {
        let paths: Vec<Trajectory> = updates.iter().map(|k| Trajectory::new(k)).collect();
        off(|object, t| paths[object].segment(t, &mut 0).at(t).position)
    };
    let curved = updates(&adm);
    let before = distance(&updates(&input));
    let after = distance(&curved);
    println!("steps out: {before:.3}, with curves {after:.3}");
    assert!(
        before > 0.25 && after < before / 1.6,
        "{after} against {before}"
    );
    for keyframes in &curved {
        for pair in keyframes.windows(2) {
            for (axis, steps) in [31.0, 31.0, 15.0].into_iter().enumerate() {
                let far = (pair[1].position[axis] - pair[0].position[axis]).abs() * steps;
                assert!(far < 1.001, "{far} steps in one block");
            }
        }
    }
    assert_eq!(updates(&plain), updates(&input));

    let again = updates(&back);
    assert_eq!(again.len(), curved.len());
    for (a, b) in curved.iter().flatten().zip(again.iter().flatten()) {
        assert_eq!(
            (a.sample_pos, a.ramp_samples),
            (b.sample_pos, b.ramp_samples)
        );
        assert!((0..3).all(|axis| (a.position[axis] - b.position[axis]).abs() < 1e-9));
    }
    let master = updates(&from_adm);
    assert!(
        master
            .iter()
            .flatten()
            .all(|k| k.ramp_samples <= hz_programme::cadence::LONGEST)
    );
    assert!((distance(&master) - after).abs() < 1e-9);
}

/// What `harlettizer <command> <master> --out <out> <options>` writes, with
/// no settings but its own: not the ones of whoever runs the tests.
fn written(dir: &Path, input: &Path, command: &str, options: &str) -> Vec<u8> {
    let settings = dir.join("settings.yaml");
    std::fs::write(&settings, "").unwrap();
    let out = dir.join("out");
    let mut arguments = vec!["--config", settings.to_str().unwrap(), command];
    arguments.extend([input.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    arguments.extend(options.split_whitespace());
    run(&arguments);
    std::fs::read(out).unwrap()
}

/// The guards of an overlay, declined.
const UNGUARDED: &str = "--overlay-drift 0 --overlay-spread 0 --overlay-wobble 0 \
                         --overlay-level 0 --overlay-cost 0";

/// The object metadata of a TrueHD stream, payload by payload.
fn payloads(stream: &[u8]) -> Vec<ObjectAudioMetadata> {
    let (mut at, mut substreams, mut evolution) = (0, 0, false);
    let mut out = Vec::new();
    while at < stream.len() {
        let read = hz_mlp::reader::access_unit(&stream[at..], substreams, evolution).unwrap();
        if let Some(sync) = &read.major_sync {
            substreams = sync.substreams;
            evolution = sync.flags & (1 << 12) != 0;
        }
        at += read.bytes;
        let extra = read.evolution.iter().flat_map(|extra| &extra.payloads);
        out.extend(
            extra
                .filter(|payload| payload.id == 11)
                .map(|payload| ObjectAudioMetadata::read(&payload.bytes).unwrap()),
        );
    }
    out
}

/// Whatever elements a stream carries — the master's, a clustering's, the
/// ones an overlay keeps — they are placed between the steps with `--curves`,
/// and on them without.
#[test]
fn every_kind_of_element_is_placed_between_the_steps() {
    let dir = fixtures::scratch("curves", "elements");
    let mut objects = vec![on_the_grid(0), on_the_grid(1)];
    // Enough of them to fold, and a still one to pan onto the others.
    objects.extend((0..11).map(|k| {
        vec![Keyframe {
            position: [k as f64 * 5.0 / 31.0 - 1.0, 1.0, 0.0],
            ..Keyframe::default()
        }]
    }));
    let input = stated(&dir, &objects);
    for how in ["", "--cluster 12", &format!("--overlay 1 {UNGUARDED}")] {
        for (curves, expected) in [("", false), ("--curves", true)] {
            let stream = written(&dir, &input, "encode", &format!("--fast {how} {curves}"));
            let fine = payloads(&stream)
                .iter()
                .flat_map(|payload| &payload.blocks)
                .flat_map(|block| &block.objects)
                .filter_map(|object| object.render)
                .filter(|render| render.fine != Fine::NONE)
                .count();
            assert_eq!(fine > 20, expected, "{how} {curves}: {fine}");
            assert!(expected || fine == 0, "{how} {curves}: {fine}");
        }
    }

    // And a source that moves over still ones, in an element of its own.
    let mut last = objects.split_off(2);
    last.push(objects.swap_remove(0));
    let input = stated(&dir, &last);
    let how = format!("--fast --curves --overlay 1 --overlay-spare {UNGUARDED}");
    let stream = written(&dir, &input, "encode", &how);
    let fine = payloads(&stream)
        .iter()
        .filter_map(|payload| payload.blocks[0].objects.last()?.render)
        .filter(|render| render.fine != Fine::NONE)
        .count();
    assert!(fine > 20, "{fine}");
}

/// A render fades gains across a ramp, so it is given the redrawn path in
/// short ones: what it makes is what it makes of a master that says so
/// itself. And an object that was not redrawn is rendered from its own
/// updates, to the byte.
#[test]
fn a_render_has_the_path_in_short_ramps() {
    let dir = fixtures::scratch("curves", "render");
    let short = dir.join("short");
    let free = dir.join("free");
    for dir in [&short, &free] {
        std::fs::create_dir_all(dir).unwrap();
    }
    // One that stays where it is, for the element an overlay keeps and the
    // one that is not a voice: its own path is not in question.
    let still = vec![Keyframe {
        position: [0.0, 1.0, 0.0],
        ..Keyframe::default()
    }];
    let input = stated(&dir, &[still.clone(), on_the_grid(0)]);
    let mut parts = parts_of(&input, &Source::open(&input, None).unwrap()).unwrap();
    let (_, which) = curve_parts(&mut parts, 48_000);
    assert_eq!(which, [false, false, true]);
    let Part::Object { keyframes, .. } = &parts[2] else {
        panic!("an object")
    };
    assert!(keyframes.iter().any(|k| k.ramp_samples > 10_000));
    let ramps = cadence::short_ramps(keyframes, cadence::SPAN, SAMPLES as u64);
    // But for what is past the end, which nobody hears.
    let mut heard = ramps.iter().filter(|k| k.sample_pos < SAMPLES as u64);
    assert!(heard.all(|k| k.ramp_samples <= 1280));
    let as_short = stated(&short, &[still.clone(), ramps]);
    // Off the grid, in ramps long enough to be cut were it redrawn.
    let sweep = |k: u64| Keyframe {
        sample_pos: k * 20_000,
        position: [0.123 * k as f64 - 0.7, 0.3, 0.0],
        ramp_samples: 15_000,
        ..Keyframe::default()
    };
    let as_free = stated(&free, &[still, (0..9).map(sweep).collect()]);

    let overlay = format!("--codec lpcm --objects --overlay 1 {UNGUARDED}");
    for (command, options) in [
        ("ac3", ""),
        ("iamf", "--codec lpcm"),
        ("iamf", "--codec lpcm --objects --voices-to-bed 1"),
        ("iamf", &overlay),
    ] {
        let curves = format!("{options} --curves");
        assert!(
            written(&dir, &input, command, &curves) == written(&short, &as_short, command, options),
            "{command} {options}"
        );
        assert!(
            written(&free, &as_free, command, &curves)
                == written(&free, &as_free, command, options),
            "{command} {options}: not redrawn"
        );
    }
}
