//! `--curves`, from a master rounded to the payload's grid to the positions a
//! decoder of what was written is given; and the same positions without it,
//! for a source in a spare element.

use crate::fixtures;
use hz_meta::oamd::{Fine, ObjectAudioMetadata, Position, Size};
use hz_programme::path::{Path as Trajectory, State};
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
            let gain = match k.gain {
                0.0 => "-inf".to_string(),
                gain => format!("{}", 20.0 * gain.log10()),
            };
            events.push_str(&format!(
                "  - ID: {}\n    samplePos: {}\n    active: true\n    pos: [{x}, {y}, {z}]\n    \
                 snap: false\n    elevation: true\n    zones: all\n    size: {}\n    \
                 importance: 1.0\n    gain: {gain}\n    rampLength: {}\n",
                4 + object,
                k.sample_pos,
                k.spread,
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
    played_from(stream, whole, 1)
}

/// The same of the [`OBJECTS`] elements from `first` on.
fn played_from(stream: &[u8], whole: bool, first: usize) -> Vec<Vec<[f64; 3]>> {
    let states = states_from(stream, whole, first);
    let places = |states: Vec<State>| states.iter().map(|s| s.position).collect();
    states.into_iter().map(places).collect()
}

/// The same with how loud and how large each is.
fn states_from(stream: &[u8], whole: bool, first: usize) -> Vec<Vec<State>> {
    let mut out = vec![Vec::with_capacity(SAMPLES); OBJECTS];
    let mut from = [State::of(&Keyframe::default()); OBJECTS];
    let (mut to, mut start, mut ramp) = (from, 0u64, 0u64);
    let (mut at, mut unit, mut substreams, mut evolution) = (0, 0u64, 0, false);
    let place = |from: State, to: State, start: u64, ramp: u64, t: u64| {
        if t >= start + ramp {
            return to;
        }
        from.lerp(to, (t - start) as f64 / ramp as f64)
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
                    let stated = &block.objects[first + object];
                    let render = stated.render.unwrap();
                    from[object] = place(from[object], to[object], start, ramp, t);
                    to[object] = State {
                        position: if whole {
                            render.position.to_master()
                        } else {
                            render.to_master()
                        },
                        gain: stated
                            .gain
                            .decibels()
                            .map_or(0.0, |db| 10f64.powf(f64::from(db) / 20.0)),
                        spread: match render.size {
                            Size::Point => 0.0,
                            Size::Uniform(steps) => f64::from(steps) / 31.0,
                            size => panic!("{size:?}"),
                        },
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

/// The updates of every object of a master or an ADM file.
fn updates(path: &Path) -> Vec<Vec<Keyframe>> {
    objects(parts_of(path, &Source::open(path, None).unwrap()).unwrap())
}

/// The same once `--curves` has redrawn them.
fn redrawn(path: &Path) -> Vec<Vec<Keyframe>> {
    let mut parts = parts_of(path, &Source::open(path, None).unwrap()).unwrap();
    curve_parts(&mut parts, 48_000);
    objects(parts)
}

fn objects(parts: Vec<Part>) -> Vec<Vec<Keyframe>> {
    parts
        .into_iter()
        .filter_map(|part| match part {
            Part::Object { keyframes, .. } => Some(keyframes),
            _ => None,
        })
        .collect()
}

/// The furthest, in steps of the payload's grid, that what is played is from
/// these paths.
fn furthest(paths: &[Vec<Keyframe>], played: &[Vec<[f64; 3]>]) -> f64 {
    assert_eq!(paths.len(), played.len());
    let mut furthest = 0.0f64;
    for (path, played) in paths.iter().zip(played) {
        let path = Trajectory::new(path);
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
}

/// The furthest two sets of updates put an object apart, in the same steps.
fn apart(a: &[Vec<Keyframe>], b: &[Vec<Keyframe>]) -> f64 {
    let played: Vec<Vec<[f64; 3]>> = b
        .iter()
        .map(|keyframes| {
            let path = Trajectory::new(keyframes);
            let mut hint = 0;
            (0..SAMPLES as u64)
                .map(|t| path.segment(t, &mut hint).at(t).position)
                .collect()
        })
        .collect();
    furthest(a, &played)
}

fn longest(updates: &[Vec<Keyframe>]) -> u32 {
    let ramps = updates.iter().flatten().map(|k| k.ramp_samples);
    ramps.max().unwrap()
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
    let paths = redrawn(&input);
    let (fine_out, whole_out) = (furthest(&paths, &fine), furthest(&paths, &whole));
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
/// master set in ramps a payload can state, whether the curve was drawn on
/// the way or was there already.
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

    // The ADM file is on no grid, so nothing is redrawn of it: its longest
    // blocks are cut, and its path is what it was.
    assert!(longest(&curved) > cadence::LONGEST);
    let again = updates(&back);
    assert!(longest(&again) <= cadence::LONGEST, "{}", longest(&again));
    let moved = apart(&curved, &again);
    assert!(moved < 1e-6, "{moved}");
    let master = updates(&from_adm);
    assert!(longest(&master) <= cadence::LONGEST);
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

/// A description that was redrawn once already is on no grid, and nothing is
/// redrawn of it: its lines are too long to state all the same, or, as a
/// master set has them, are cut at a different moment for each object. A
/// stream encoded from either with `--curves` plays the path it has.
#[test]
fn a_stream_of_a_curved_description_has_its_path() {
    let dir = fixtures::scratch("curves", "curved-first");
    let input = rounded(&dir);
    let (adm, set) = (dir.join("curved.wav"), dir.join("curved.atmos"));
    for to in [&adm, &set] {
        let from = if to == &adm { &input } else { &adm };
        let paths = [from, to].map(|path| path.to_str().unwrap());
        run(&["convert", paths[0], paths[1], "--curves"]);
    }
    assert!(longest(&updates(&adm)) > cadence::LONGEST);
    for from in [&adm, &set] {
        let paths = updates(from);
        let stream = written(&dir, from, "encode", "--fast --curves");
        let out = furthest(&paths, &played(&stream, false));
        assert!(out < 0.12, "{}: {out}", from.display());
    }
}

/// An object that is put somewhere and slides on from there in one access unit is
/// there for a decoder, whatever the others do that share the payload's ramp: it is
/// where its path is from the end of that unit on, but for what a step rounds, and
/// what it moves in a unit. And so for one that is kept by an overlay, and for a
/// source in a spare element.
#[test]
fn an_object_goes_on_from_where_it_is_put() {
    const PUT: u64 = 4_000;
    let to = |sample_pos: u64, x: f64, ramp_samples: u32| Keyframe {
        sample_pos,
        position: [x, 1.0, 0.0],
        ramp_samples,
        ..Keyframe::default()
    };
    let slide = 1280;
    // Still, moving just as long, in one move after another, arrived long ago, and
    // first said in the same unit.
    let all_along = |k: u64| to(k * 1280, (k % 2) as f64, 1280);
    // Two that change in one unit do so together: a payload has one moment.
    let others = |goes_on: u64| {
        [
            ("still", vec![to(0, 0.0, 0)]),
            ("beside", vec![to(0, 0.0, 0), to(goes_on, 0.5, slide)]),
            ("along", (0..8).map(all_along).collect()),
            ("over", vec![to(0, 0.0, 1024), to(1_100, 0.5, 1024)]),
            (
                "later",
                vec![to(goes_on + 5, 0.5, 0), to(goes_on + 10, -0.5, 200)],
            ),
        ]
    };
    let overlay = format!("--fast --overlay 2 --overlay-spare {UNGUARDED}");
    for (which, how, first) in [
        ("plain", "--fast", 1),
        ("kept", &overlay, 1),
        ("source", &overlay, 13),
    ] {
        // At once, for a while, in a ramp that is a sample from over, or in one that
        // is over in the next unit.
        for (at, start, lasts, ramp) in [
            (PUT, -1.0, 0, 0),
            (PUT, 0.0, 20, 0),
            (PUT, -1.0, 19, 20),
            (PUT - 10, -1.0, 20, 20),
            (0, -1.0, 0, 0),
            (0, 0.0, 20, 0),
        ] {
            for (name, other) in &others(at + u64::from(lasts)) {
                // Alone in its unit, it takes as long as the ramp of any other.
                if at == PUT - 10 && ["along", "over"].contains(name) {
                    continue;
                }
                let dir = fixtures::scratch("curves", &format!("put-{which}-{name}"));
                let mut object = vec![
                    to(at, start, ramp),
                    to(at + u64::from(lasts), 1.0, slide - lasts),
                ];
                if at > 0 {
                    object.insert(0, to(0, 0.5, 0));
                }
                let mut objects = vec![vec![to(0, 0.0, 0)]; 14];
                objects[first - 1] = object.clone();
                objects[first] = other.clone();
                let input = stated(&dir, &objects);
                let stream = written(&dir, &input, "encode", how);
                // Of two sources the first element is for the one nearest the front.
                let aside = |updates: &[Keyframe]| updates[0].position[0].abs();
                let behind = which == "source" && aside(&object) > aside(other);
                let mut both = played_from(&stream, false, first);
                both.rotate_left(usize::from(behind));
                let [played, beside] = &both[..] else {
                    unreachable!("two of them")
                };
                let path = Trajectory::new(&object);
                // One that starts to move later has the ramp of all start again.
                let ends = (at + u64::from(lasts)) / 40 * 40 + 39;
                for t in ends..at + 1_100 {
                    let want = path.segment(t, &mut 0).at(t).position[0];
                    let steps = (played[t as usize][0] - want).abs() * 31.0;
                    assert!(
                        steps < 2.6,
                        "{which}, {name}, {at}, {start}: {steps} at {t}"
                    );
                }
                // One that is said later is where that is until then.
                let steps = (beside[3_000][0] - other[0].position[0]).abs() * 31.0;
                assert!(
                    *name != "later" || at == 0 || steps < 0.6,
                    "{which}: {steps}"
                );
            }
        }
    }
}

/// All that a payload gives an object time to reach, at once and at random: where it is
/// on each axis, how loud and how large. An object is put somewhere for less than an
/// access unit, in any part of one, and sent on. As that unit ends it is where the
/// description has it, in every one of them, and from there on it goes where that goes.
/// And so for one kept by an overlay and for a source in a spare element, with
/// `--curves` and without.
#[test]
fn whatever_an_object_goes_on_from_is_there() {
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut random = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    // Whole steps, so that what a payload rounds is not what is measured.
    let steps = |s: &State| {
        let [x, y, z] = s.position;
        let level = cadence::decibels(s.gain).unwrap_or(-50.0);
        [
            x * 31.0,
            y * 31.0,
            z * 15.0,
            level,
            cadence::sizes(s.spread),
        ]
    };
    let overlay = format!("--fast --overlay 2 --overlay-spare {UNGUARDED}");
    for (which, how, first) in [
        ("plain", "--fast", 1),
        ("kept", &overlay[..], 1),
        ("source", &overlay, 13),
    ] {
        for curves in ["", " --curves"] {
            let any = |random: &mut dyn FnMut(u64) -> u64| Keyframe {
                position: [
                    random(63) as f64 / 31.0 - 1.0,
                    random(63) as f64 / 31.0 - 1.0,
                    random(16) as f64 / 15.0,
                ],
                gain: match random(4) {
                    0 => 0.0,
                    _ => 10f64.powf(-(random(50) as f64) / 20.0),
                },
                spread: random(32) as f64 / 31.0,
                ..Keyframe::default()
            };
            // Two that go on at the same samples: a payload has one moment.
            let at = |x: f64| Keyframe {
                position: [x, 1.0, 0.0],
                ..Keyframe::default()
            };
            let mut pair = [vec![at(0.0)], vec![at(0.5)]];
            let mut put = Vec::new();
            for turn in 1..70u64 {
                let sample_pos = turn * 2_600 + random(40);
                let goes_on = sample_pos + random(40);
                // Some change in one thing only, there and from there on.
                let one = random(8) as usize;
                let then = [one, random(8) as usize][random(2) as usize];
                for object in &mut pair {
                    let before = *object.last().unwrap();
                    let (from, to) = (any(&mut random), any(&mut random));
                    let only = |new: Keyframe, one: usize, before: Keyframe| {
                        let mut out = before;
                        match one {
                            axis @ 0..3 => out.position[axis] = new.position[axis],
                            3 => out.gain = new.gain,
                            4 => out.spread = new.spread,
                            _ => out = new,
                        }
                        out
                    };
                    let from = only(from, one, before);
                    object.push(Keyframe {
                        sample_pos,
                        ramp_samples: 0,
                        ..from
                    });
                    object.push(Keyframe {
                        sample_pos: goes_on,
                        ramp_samples: 1_280,
                        ..only(to, then, from)
                    });
                }
                put.push(goes_on);
            }
            let dir = fixtures::scratch("curves", &format!("random-{which}{}", curves.trim()));
            let mut objects = vec![vec![at(0.0)]; 14];
            objects[first - 1..=first].clone_from_slice(&pair);
            let input = stated(&dir, &objects);
            let stream = written(&dir, &input, "encode", &format!("{how}{curves}"));
            let played = states_from(&stream, false, first);
            for (object, played) in pair.iter().zip(&played) {
                let path = Trajectory::new(object);
                let is = |t: u64| path.segment(t, &mut 0).at(t);
                for &goes_on in &put {
                    let ends = goes_on / 40 * 40 + 40;
                    let to = is(goes_on + 1_280);
                    // It is put there less than a unit before, from where it was then.
                    let [was, put] = [goes_on - 40, goes_on].map(|t| steps(&is(t)));
                    for t in (ends..goes_on + 1_280).step_by(97) {
                        let (want, got) = (is(t), played[t as usize]);
                        // What it goes in a unit, and what a step rounds. A fade is
                        // a line in what it multiplies by, not in decibels.
                        let (want, got, to) = (steps(&want), steps(&got), steps(&to));
                        for value in [0, 1, 2, 4] {
                            let off = (want[value] - got[value]).abs();
                            let step = (want[value] - to[value]).abs() * 40.0
                                / (goes_on + 1_280 - t).max(40) as f64;
                            // To lose a step or two can be nearer than to have all in step.
                            let little = (put[value] - was[value]).abs() < 2.1;
                            assert!(
                                off < 1.1 + step || little && off < 2.1,
                                "{which}{curves}, {value}: {off} at {t}, from {goes_on}"
                            );
                        }
                    }
                    // Where it is loud as the unit ends tells where it goes on from.
                    let (want, got) = (steps(&is(ends))[3], steps(&played[ends as usize])[3]);
                    let near = steps(&is(ends + 40))[3];
                    assert!(
                        (want - got).abs() < 1.1 + (want - near).abs(),
                        "{which}{curves}: {want} dB, {got}, at {ends} from {goes_on}"
                    );
                }
            }
        }
    }
}

/// A source takes a spare element by where it starts, whatever is restated of it.
#[test]
fn a_source_that_slides_at_once_starts_where_it_is_put() {
    let dir = fixtures::scratch("curves", "put-spare");
    let to = |x: f64, ramp_samples: u32| Keyframe {
        position: [x, 1.0, 0.0],
        ramp_samples,
        ..Keyframe::default()
    };
    // One spare element, and both sources in front: it is for the first.
    let mut objects: Vec<_> = (0..14).map(|k| vec![to(k as f64 / 14.0, 0)]).collect();
    objects.extend([vec![to(0.0, 0), to(1.0, 1280)], vec![to(0.0, 0)]]);
    let input = stated(&dir, &objects);
    let how = format!("--fast --overlay 2 --overlay-spare {UNGUARDED}");
    let stream = written(&dir, &input, "encode", &how);
    let played = &played_from(&stream, false, 14)[1];
    assert_eq!(played[5_000][0], 1.0);
}

/// A source in a spare element moves over the ramps the path was given, though
/// nothing among the kept ones moves, and though it is not the first of the
/// sources; and one of the kept that jumps in the middle of its movement
/// jumps, whether the source's path was redrawn or is its own.
#[test]
fn a_source_in_a_spare_element_has_its_ramps() {
    let dir = fixtures::scratch("curves", "spare");
    let still = |x: f64, y: f64| {
        vec![Keyframe {
            position: [x, y, 0.0],
            ..Keyframe::default()
        }]
    };
    // Off the grid, in ramps a payload can state.
    let own: Vec<Keyframe> = (0..40)
        .map(|k| Keyframe {
            sample_pos: k * 4_000,
            position: [0.02 * k as f64 + 0.0123, 1.0, 0.0],
            ramp_samples: if k == 0 { 0 } else { 1_500 },
            ..Keyframe::default()
        })
        .collect();
    for (name, source) in [("redrawn", on_the_grid(1)), ("own", own)] {
        for jumps in [false, true] {
            // Fourteen elements kept beside the low frequency one, which
            // leaves one spare; and the source behind is the one panned.
            let mut objects: Vec<_> = (0..14)
                .map(|k| still(k as f64 * 4.0 / 31.0 - 1.0, 1.0))
                .collect();
            if jumps {
                objects[13].push(Keyframe {
                    sample_pos: 98_580,
                    ..still(-1.0, 0.0)[0]
                });
            }
            objects.extend([still(1.0, -1.0), source.clone()]);
            let input = stated(&dir, &objects);
            let how = format!("--fast --curves --overlay 2 --overlay-spare {UNGUARDED}");
            let stream = written(&dir, &input, "encode", &how);
            let ramps = payloads(&stream);
            let ramped = ramps
                .iter()
                .filter(|payload| payload.blocks[0].ramp.samples() > 0)
                .count();
            assert!(ramped > 20, "{name}, jumps {jumps}: {ramped}");

            let mut paths = redrawn(&input);
            paths.remove(14);
            // The last kept, on the grid's own steps, and the slot's.
            let played = played_from(&stream, false, 14);
            let out = furthest(&paths[13..], &played);
            assert!(out < 0.2, "{name}, jumps {jumps}: {out}");
        }
    }
}

/// An update whose position a payload states as it is.
fn on_a_step(sample_pos: u64, x: f64, y: f64, ramp_samples: u32) -> Keyframe {
    Keyframe {
        sample_pos,
        position: Position::from_master([x, y, 0.0]).to_master(),
        ramp_samples,
        ..Keyframe::default()
    }
}

/// A master to overlay two sources of: fourteen elements beside the low
/// frequency one, which leaves one spare, all still but the `last`; then the
/// source `behind`, which is panned, and the one in `front`, which takes the
/// spare element when it may.
fn revoiced(
    last: Vec<Keyframe>,
    behind: Vec<Keyframe>,
    front: Vec<Keyframe>,
) -> Vec<Vec<Keyframe>> {
    let mut objects: Vec<_> = (0..13)
        .map(|k| vec![on_a_step(0, k as f64 * 4.0 / 31.0 - 1.0, 1.0, 0)])
        .collect();
    objects.extend([last, behind, front]);
    objects
}

/// Without `--curves` too, a source in a spare element is where the master
/// has it from the sample the master moved it at, though it is not the first
/// of the sources and nothing else moves: not from the next refresh on.
#[test]
fn a_source_in_a_spare_element_moves_when_the_master_moves_it() {
    let dir = fixtures::scratch("curves", "spare-moves");
    // Jumps, a few samples into a unit and no two of them a refresh apart.
    let moves = 40;
    let front = (0..moves)
        .map(|k| on_a_step(k * 4_013, k as f64 / 31.0 - 0.6, 1.0, 0))
        .collect();
    let still = |x: f64, y: f64| vec![on_a_step(0, x, y, 0)];
    let objects = revoiced(still(21.0 / 31.0, 1.0), still(1.0, -1.0), front);
    let input = stated(&dir, &objects);
    let how = format!("--fast --overlay 2 --overlay-spare {UNGUARDED}");
    let stream = written(&dir, &input, "encode", &how);

    // The last element kept, and the slot's.
    let played = played_from(&stream, true, 14);
    let out = furthest(&[objects[13].clone(), objects[15].clone()], &played);
    assert!(out < 1e-6, "{out} steps out");

    // Said once a move, and refreshed only after the last of them.
    let after = SAMPLES - (moves as usize - 1) * 4_013;
    let said = payloads(&stream).len();
    assert_eq!(said, moves as usize + after / 40 / 128);
}

/// What an overlay states takes effect at the sample the master moved it at,
/// whatever a source it pans, and does not state, does in the same unit.
#[test]
fn a_panned_source_does_not_move_when_a_payload_takes_effect() {
    let dir = fixtures::scratch("curves", "panned-moves");
    // One move every 4 000 samples, so many samples into its unit.
    let moving = |into: u64, y: f64| -> Vec<Keyframe> {
        let moves = (1..40).map(|k| on_a_step(k * 4_000 + into, k as f64 / 31.0 - 0.6, y, 0));
        std::iter::once(on_a_step(0, -1.0, y, 0))
            .chain(moves)
            .collect()
    };
    let still = |x: f64, y: f64| vec![on_a_step(0, x, y, 0)];
    // The source in the spare element moves; and, where there is none, the
    // last of those kept does and both of the sources are panned.
    let spare = revoiced(still(21.0 / 31.0, 1.0), moving(5, -1.0), moving(30, 1.0));
    let none = revoiced(moving(30, 1.0), moving(5, -1.0), moving(5, 0.5));
    for (name, objects, option, first, seen) in [
        ("spare", spare, "--overlay-spare", 14, [13, 15]),
        ("none", none, "", 13, [12, 13]),
    ] {
        let input = stated(&dir, &objects);
        let how = format!("--fast --overlay 2 {option} {UNGUARDED}");
        let stream = written(&dir, &input, "encode", &how);
        let played = played_from(&stream, true, first);
        let out = furthest(&seen.map(|object| objects[object].clone()), &played);
        assert!(out < 1e-6, "{name}: {out} steps out");
    }
}

/// Without `--curves` too, a source in a spare element takes the time the
/// master gives it to arrive. A payload has one ramp for all it states, so an
/// element kept that jumps meanwhile arrives when the source does; and one
/// that jumps when the source has arrived jumps. Longer than a payload can say,
/// the source goes in steps, each to where the grid has it.
#[test]
fn a_source_in_a_spare_element_ramps_without_curves() {
    let dir = fixtures::scratch("curves", "spare-ramps");
    let moving = |into: u64, y: f64, ramp: u32| -> Vec<Keyframe> {
        let moves = (1..40).map(|k| on_a_step(k * 4_000 + into, k as f64 / 31.0 - 0.6, y, ramp));
        std::iter::once(on_a_step(0, -1.0, y, 0))
            .chain(moves)
            .collect()
    };
    let still = || vec![on_a_step(0, 1.0, -1.0, 0)];
    // The ramp the source asks for, how long after the source starts the kept
    // element jumps, the ramp that gives the jump, and how many steps of the
    // grid out it all is.
    for (asked, later, slides, most) in [
        (1_500, 0, 1_500, 1e-6),
        (1_500, 700, 800, 1e-6),
        (1_500, 1_500, 0, 1e-6),
        (1_500, 2_500, 0, 1e-6),
        (3_000, 3_000, 0, 0.5 + 1e-6),
        (3_000, 3_500, 0, 0.5 + 1e-6),
    ] {
        let source = 30;
        let objects = revoiced(
            moving(source + later, 0.5, 0),
            still(),
            moving(source, 1.0, asked),
        );
        let input = stated(&dir, &objects);
        let how = format!("--fast --overlay 2 --overlay-spare {UNGUARDED}");
        let stream = written(&dir, &input, "encode", &how);
        let played = played_from(&stream, true, 14);
        let want = [
            moving(source + later, 0.5, slides),
            moving(source, 1.0, asked),
        ];
        let out = furthest(&want, &played);
        assert!(out < most, "asked {asked}, {later} later: {out} steps out");
    }
}

/// A source in a spare element that is never moved asks no time of the others,
/// though its updates ask for ramps to where it is already.
#[test]
fn a_source_that_stands_still_slows_nothing_down() {
    let dir = fixtures::scratch("curves", "spare-still");
    let [without, with] = [0, 1_500].map(|ramp| {
        let last = (0..40)
            .map(|k| on_a_step(k * 4_000, k as f64 / 31.0 - 0.6, 0.5, 0))
            .collect();
        // The kept element's jumps fall in the ramps, the first one's too.
        let front = (0..40)
            .map(|k| on_a_step((k * 4_000u64).saturating_sub(300), 0.0, 1.0, ramp))
            .collect();
        let objects = revoiced(last, vec![on_a_step(0, 1.0, -1.0, 0)], front);
        let input = stated(&dir, &objects);
        let how = format!("--fast --overlay 2 --overlay-spare {UNGUARDED}");
        written(&dir, &input, "encode", &how)
    });
    assert!(with == without, "a ramp to where a source is was stated");
}

/// A clustering reads where an object is sent as a block ends, so one that
/// came in ramps that reach past it, however long, is folded as one that came
/// in short ones.
#[test]
fn a_clustering_has_a_curved_path_in_short_ramps() {
    let dir = fixtures::scratch("curves", "cluster-long");
    let end = SAMPLES as u64;
    let long = vec![
        Keyframe {
            position: [-0.777, 0.3, 0.0],
            ..Keyframe::default()
        },
        Keyframe {
            sample_pos: 1_000,
            position: [0.777, 0.3, 0.0],
            ramp_samples: 150_000,
            ..Keyframe::default()
        },
    ];
    // As a master set that was converted with the option has it.
    let within = cadence::ramps_within(&long, cadence::LONGEST, end);
    let short = cadence::short_ramps(&long, cadence::SPAN, end);
    let cut = cadence::short_ramps(&within, cadence::SPAN, end);
    let [long, short, within, cut] = [
        ("long", long),
        ("short", short),
        ("within", within),
        ("cut", cut),
    ]
    .map(|(name, moving)| {
        let dir = dir.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut objects = vec![moving];
        objects.extend((0..12).map(|k| {
            vec![Keyframe {
                position: [k as f64 * 5.0 / 31.0 - 1.0, 1.0, 0.0],
                ..Keyframe::default()
            }]
        }));
        let input = stated(&dir, &objects);
        written(&dir, &input, "encode", "--fast --cluster 12 --curves")
    });
    assert!(long == short);
    assert!(within == cut);
}

/// Converting restates a ramp too long whoever drew it, and leaves an object
/// with none as it is.
#[test]
fn a_converted_long_ramp_is_cut_though_nothing_was_redrawn() {
    let dir = fixtures::scratch("curves", "convert-long");
    let sweep = |ramp_samples: u32| -> Vec<Keyframe> {
        (0..9)
            .map(|k| Keyframe {
                sample_pos: k * 20_000,
                position: [0.123 * k as f64 - 0.7, 0.3, 0.0],
                ramp_samples,
                ..Keyframe::default()
            })
            .collect()
    };
    let input = stated(&dir, &[sweep(15_000), sweep(cadence::LONGEST)]);
    let before = updates(&input);
    let [plain, adm, set] = ["plain.wav", "curved.wav", "curved.atmos"].map(|n| dir.join(n));
    for (from, to, curves) in [
        (&input, &plain, None),
        (&input, &adm, Some("--curves")),
        (&plain, &set, Some("--curves")),
    ] {
        let mut arguments = vec!["convert", from.to_str().unwrap(), to.to_str().unwrap()];
        arguments.extend(curves);
        run(&arguments);
    }
    assert_eq!(updates(&plain), before);
    let (adm, set) = (updates(&adm), updates(&set));
    // 0.123 of the way is four steps of the grid, and then it is there. The first
    // has no way to go, and says so too.
    assert_eq!(adm[0].len(), 1 + 8 * 4 + 9);
    assert!(longest(&set) <= cadence::LONGEST);
    for after in [&adm, &set] {
        assert!(apart(&before, after) < 1e-6);
        assert_eq!(after[1], before[1]);
    }
}

/// A render fades gains across a ramp, so it is given the redrawn path in
/// short ones: what it makes is what it makes of a master that says so
/// itself. So is a path that came with ramps as long. And an object with
/// neither is rendered from its own updates, to the byte, but by an overlay,
/// which reads where it is sent as a block ends.
#[test]
fn a_render_has_the_path_in_short_ramps() {
    let dir = fixtures::scratch("curves", "render");
    let short = dir.join("short");
    let free = dir.join("free");
    let long = dir.join("long");
    for dir in [&short, &free, &long] {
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
    // Off the grid, in ramps short enough to be left alone though they cross
    // where they would be cut, and in ramps that are not.
    let sweep = |k: u64, ramp_samples: u32| Keyframe {
        sample_pos: k * 20_000,
        position: [0.123 * k as f64 - 0.7, 0.3, 0.0],
        ramp_samples,
        ..Keyframe::default()
    };
    let sweeps = |ramp| (0..9).map(|k| sweep(k, ramp)).collect::<Vec<_>>();
    let as_free = stated(&free, &[still.clone(), sweeps(cadence::LONGEST)]);
    let free_cut = free.join("cut");
    std::fs::create_dir_all(&free_cut).unwrap();
    let cut = cadence::short_ramps(&sweeps(cadence::LONGEST), cadence::SPAN, SAMPLES as u64);
    let as_free_cut = stated(&free_cut, &[still.clone(), cut]);
    let as_long = stated(&long, &[still.clone(), sweeps(15_000)]);
    let cut = cadence::short_ramps(&sweeps(15_000), cadence::SPAN, SAMPLES as u64);
    let short_too = long.join("short");
    std::fs::create_dir_all(&short_too).unwrap();
    let as_cut = stated(&short_too, &[still, cut]);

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
        let own = if options == overlay {
            &as_free_cut
        } else {
            &as_free
        };
        assert!(
            written(&free, &as_free, command, &curves) == written(&free, own, command, options),
            "{command} {options}: not redrawn"
        );
        assert!(
            written(&long, &as_long, command, &curves)
                == written(&short_too, &as_cut, command, options),
            "{command} {options}: long as it came"
        );
    }
}
