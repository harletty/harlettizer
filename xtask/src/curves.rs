//! Measure what taking the grid back out of an object's path is worth.
//!
//! ```text
//! cargo xtask curves                       # movements whose truth is known
//! cargo xtask curves --root <masters>      # and movements somebody mixed
//! ```
//!
//! [`hz_programme::curve`] guesses at a movement from what a payload's
//! rounding left of it. A guess wants a truth to be held against, so there are
//! two kinds of scene here.
//!
//! **Drawn ones**, whose movement is a formula. Each is rounded exactly as a
//! payload would round it, redrawn, and both paths are held against the
//! formula. Half of them are there to be left alone.
//!
//! **Masters**, which have no truth: what was mixed was rounded before
//! anybody here saw it. Two things can still be said. What changed — how much
//! of the time an object stands still in the middle of a movement, how
//! unevenly it moves, how far it was moved from where it was. And a round
//! trip: take the redrawn path *as* the truth, round it again, redraw that,
//! and hold it against the truth. That is a formula nobody had to invent, with
//! the pace and the turns of real movements, but it is a kind one: it is a
//! truth this very algorithm can draw.
//!
//! Masters are numbered and never named: nothing here is to say what the
//! material was.

use crate::corpus;
use hz_core::{Error, Result};
use hz_io::master::MasterSet;
use hz_io::project;
use hz_meta::oamd::Position;
use hz_programme::curve::{Settings, curve};
use hz_programme::path::Path as Trajectory;
use hz_programme::source;
use hz_render::Keyframe;
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub struct Options {
    pub root: Option<PathBuf>,
    pub limit: Option<usize>,
    pub jobs: usize,
    pub settings: Settings,
}

const RATE: u32 = 48_000;
/// The payload's clock: a position is stated once in this many samples at the
/// most, and reached over as many. See [`clock`] for the rates above 48 kHz.
const BLOCK: u64 = 1536;
/// How often a path is looked at.
const LOOK: u64 = 256;

/// How many times faster than at 48 kHz and under the payload's clock counts
/// samples.
fn clock(rate: u32) -> u64 {
    match rate {
        0..=48_000 => 1,
        48_001..=96_000 => 2,
        _ => 4,
    }
}

type At<'a> = dyn Fn(u64) -> [f64; 3] + 'a;

/// What a payload would make of an object that moves like this between two
/// samples.
fn payload(from: u64, to: u64, every: u64, truth: &At) -> Vec<Keyframe> {
    let round = |t: u64| Position::from_master(truth(t)).to_master();
    let mut out = vec![Keyframe {
        sample_pos: from,
        position: round(from),
        ..Keyframe::default()
    }];
    let mut held = out[0].position;
    for block in 1..=(to - from) / every {
        let position = round(from + block * every);
        if position != held {
            out.push(Keyframe {
                sample_pos: from + (block - 1) * every,
                position,
                ramp_samples: every as u32,
                ..Keyframe::default()
            });
            held = position;
        }
    }
    out
}

/// Look at a path every so often between two samples.
fn looked(path: &Trajectory, from: u64, to: u64, every: u64) -> Vec<[f64; 3]> {
    let mut hint = 0;
    (from..to)
        .step_by(every as usize)
        .map(|t| path.segment(t, &mut hint).at(t).position)
        .collect()
}

/// How far apart two places are, in steps of the grid on the worst axis.
fn steps(a: [f64; 3], b: [f64; 3], grid: &[f64; 3]) -> f64 {
    (0..3)
        .map(|i| (a[i] - b[i]).abs() / grid[i])
        .fold(0.0, f64::max)
}

/// And in degrees, from the middle of the room; `None` too near it for a
/// direction to mean anything.
fn degrees(a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (la, lb) = (dot(a, a).sqrt(), dot(b, b).sqrt());
    (la > 0.2 && lb > 0.2).then(|| (dot(a, b) / la / lb).clamp(-1.0, 1.0).acos().to_degrees())
}

fn percentile(sorted: &[f64], share: f64) -> f64 {
    match sorted.len() {
        0 => 0.0,
        n => sorted[((n - 1) as f64 * share).round() as usize],
    }
}

/// How an object moves over the stretches that were redrawn, a block at a
/// time.
#[derive(Default, Clone, Copy)]
struct Gait {
    blocks: usize,
    /// Blocks it all but stood still for, in the middle of a movement: under
    /// a tenth of the pace of the half second around them.
    halted: usize,
    /// The path's length, and how much its velocity changed from one block to
    /// the next, both in steps.
    travel: f64,
    shaken: f64,
}

impl Gait {
    fn add(&mut self, places: &[[f64; 3]], grid: &[f64; 3]) {
        let moves: Vec<[f64; 3]> = places
            .windows(2)
            .map(|w| std::array::from_fn(|i| (w[1][i] - w[0][i]) / grid[i]))
            .collect();
        let length = |m: &[f64; 3]| m.iter().map(|v| v * v).sum::<f64>().sqrt();
        for (index, m) in moves.iter().enumerate() {
            let around = &moves[index.saturating_sub(8)..(index + 9).min(moves.len())];
            let pace = around.iter().map(length).sum::<f64>() / around.len() as f64;
            self.blocks += 1;
            self.halted += usize::from(length(m) < 0.1 * pace);
            self.travel += length(m);
        }
        for w in moves.windows(2) {
            self.shaken += length(&std::array::from_fn(|i| w[1][i] - w[0][i]));
        }
    }

    fn merge(&mut self, other: &Gait) {
        self.blocks += other.blocks;
        self.halted += other.halted;
        self.travel += other.travel;
        self.shaken += other.shaken;
    }

    fn halting(&self) -> f64 {
        100.0 * self.halted as f64 / self.blocks.max(1) as f64
    }

    fn shaking(&self) -> f64 {
        self.shaken / self.travel.max(1e-9)
    }
}

// ---------------------------------------------------------------------------
// Drawn scenes
// ---------------------------------------------------------------------------

struct Scene {
    name: &'static str,
    seconds: f64,
    /// Whether there is a movement in it that the grid broke up.
    moves: bool,
    truth: Box<dyn Fn(f64) -> [f64; 3]>,
}

fn scenes() -> Vec<Scene> {
    let mut out: Vec<Scene> = Vec::new();
    let mut add = |name, seconds, moves, truth: Box<dyn Fn(f64) -> [f64; 3]>| {
        out.push(Scene {
            name,
            seconds,
            moves,
            truth,
        });
    };
    let circle = |period: f64, radius: f64| -> Box<dyn Fn(f64) -> [f64; 3]> {
        Box::new(move |t| {
            let turn = TAU * t / period + 0.3;
            [radius * turn.sin(), radius * turn.cos(), 0.0]
        })
    };
    // More than a step a block all the way round: the grid never held it up.
    add("circle, 1 s", 4.0, false, circle(1.0, 0.8));
    add("circle, 3 s", 6.0, true, circle(3.0, 0.8));
    add("circle, 10 s", 20.0, true, circle(10.0, 0.8));
    add("circle, 40 s", 40.0, true, circle(40.0, 0.8));
    add("small circle, 4 s", 8.0, true, circle(4.0, 0.2));
    add(
        "spiral, rising",
        16.0,
        true,
        Box::new(|t| {
            let (turn, out) = (TAU * t / 5.0, 0.2 + 0.7 * t / 16.0);
            [out * turn.sin(), out * turn.cos(), t / 16.0]
        }),
    );
    add(
        "arc overhead",
        3.0,
        true,
        Box::new(|t| {
            let along = TAU / 2.0 * t / 3.0;
            [-0.95 * along.cos(), 0.0, 0.95 * along.sin()]
        }),
    );
    let pan = |seconds: f64| -> Box<dyn Fn(f64) -> [f64; 3]> {
        Box::new(move |t| {
            let along = ((t - 0.5) / seconds).clamp(0.0, 1.0);
            [-0.9 + 1.7 * along, 0.7 - 0.9 * along, 0.0]
        })
    };
    add("line, 0.5 s", 1.5, true, pan(0.5));
    add("line, 3 s", 4.0, true, pan(3.0));
    add("line, 25 s", 26.0, true, pan(25.0));
    add(
        "eased line, 4 s",
        5.0,
        true,
        Box::new(|t| {
            let along = ((t - 0.5) / 4.0).clamp(0.0, 1.0);
            [-0.8 + 1.6 * along * along * (3.0 - 2.0 * along), 0.0, 0.0]
        }),
    );
    add(
        "round the walls",
        12.0,
        true,
        Box::new(|t| {
            let (side, along) = ((t / 3.0) as u64 % 4, (t / 3.0).fract() * 2.0 - 1.0);
            match side {
                0 => [along, 1.0, 0.0],
                1 => [1.0, -along, 0.0],
                2 => [-along, -1.0, 0.0],
                _ => [-1.0, along, 0.0],
            }
        }),
    );
    add(
        "pan, stop, pan",
        8.0,
        true,
        Box::new(|t| {
            [
                -0.8 + 0.25 * (t.min(3.0) + (t - 5.0).max(0.0)),
                0.6 - 0.1 * t.min(3.0),
                0.0,
            ]
        }),
    );
    add(
        "by hand",
        40.0,
        true,
        Box::new(|t| {
            let wave = |period: f64, phase: f64| (TAU * t / period + phase).sin();
            [
                0.5 * wave(9.1, 0.0) + 0.25 * wave(3.7, 1.0) + 0.1 * wave(1.3, 2.0),
                0.5 * wave(11.3, 2.5) + 0.2 * wave(4.3, 0.4) + 0.1 * wave(1.7, 4.0),
                0.4 + 0.3 * wave(7.9, 1.7),
            ]
        }),
    );
    add("still", 10.0, false, Box::new(|_| [0.31, 0.47, 0.2]));
    add(
        "trembling",
        20.0,
        false,
        Box::new(|t| {
            let shake = 0.012 * (TAU * t * 2.3).sin() * (TAU * t * 0.7).cos();
            [0.5 / 31.0 + shake, 0.5 / 31.0 - shake, 0.0]
        }),
    );
    add(
        "jumping",
        20.0,
        false,
        Box::new(|t| {
            let place = (t * 1.3) as u64;
            [
                ((place * 37) % 17) as f64 / 8.5 - 1.0,
                ((place * 23) % 13) as f64 / 6.5 - 1.0,
                0.0,
            ]
        }),
    );
    add(
        "in steps",
        10.0,
        false,
        Box::new(|t| [-0.9 + (t * 2.0).floor() * 3.0 / 31.0, 0.0, 0.0]),
    );
    out
}

/// Whether every scene did what it is there to do.
fn drawn(settings: &Settings) -> bool {
    println!(
        "Movements whose truth is known, rounded as a payload rounds them.\n\
         Error against the truth in steps of the grid (root mean square, worst axis) and in\n\
         degrees (95th percentile); halting: share of the movement spent standing still;\n\
         shaking: change of velocity a block, over the distance covered.\n"
    );
    println!(
        "{:<20} {:>13} {:>13} {:>11} {:>11} {:>11}  found",
        "", "error, steps", "95 %, deg", "halting, %", "shaking", "updates"
    );
    let mut sound = true;
    for scene in scenes() {
        let end = (scene.seconds * f64::from(RATE)) as u64;
        let truth = |t: u64| (scene.truth)(t as f64 / f64::from(RATE));
        let source = payload(0, end, BLOCK, &truth);
        let curved = curve(&source, RATE, settings);
        let (before, after) = (Trajectory::new(&source), Trajectory::new(&curved.keyframes));
        let measure = |path: &Trajectory| {
            let mut squares = 0.0;
            let mut off = Vec::new();
            let places = looked(path, 0, end, LOOK);
            for (i, &place) in places.iter().enumerate() {
                let there = truth(i as u64 * LOOK);
                squares += steps(place, there, &settings.grid).powi(2);
                off.extend(degrees(place, there));
            }
            off.sort_by(f64::total_cmp);
            let mut gait = Gait::default();
            gait.add(&looked(path, 0, end, BLOCK), &settings.grid);
            (
                (squares / places.len() as f64).sqrt(),
                percentile(&off, 0.95),
                gait,
            )
        };
        let (a, b) = (measure(&before), measure(&after));
        let as_meant = if scene.moves {
            curved.movements > 0 && b.0 < a.0
        } else {
            curved.keyframes == source
        };
        sound &= as_meant;
        println!(
            "{:<20} {:>5.2} → {:>5.2} {:>5.2} → {:>5.2} {:>4.0} → {:>4.0} {:>4.2} → {:>4.2} {:>4} → {:>4}  {}, {} refused{}",
            scene.name,
            a.0,
            b.0,
            a.1,
            b.1,
            a.2.halting(),
            b.2.halting(),
            a.2.shaking(),
            b.2.shaking(),
            source.len(),
            curved.keyframes.len(),
            curved.movements,
            curved.refused,
            match (as_meant, scene.moves) {
                (true, _) => "",
                (false, true) => "  ← no nearer to the truth",
                (false, false) => "  ← nothing to find here",
            }
        );
    }
    sound
}

// ---------------------------------------------------------------------------
// Masters
// ---------------------------------------------------------------------------

/// What was measured over one master.
#[derive(Default)]
struct Master {
    objects: usize,
    /// Objects with a position off the grid: not a payload's, and left alone.
    off_grid: usize,
    movements: usize,
    refused: usize,
    before: Gait,
    after: Gait,
    updates: [usize; 2],
    /// How far the path was moved, in degrees, over what was redrawn.
    moved: Vec<f64>,
    furthest: f64,
    /// Seconds redrawn.
    redrawn: f64,
    /// The round trip: squared error against the redrawn path taken as the
    /// truth, before and after, and the looks it is over.
    again: [f64; 2],
    looks: usize,
    seconds: f64,
}

/// Every object's updates, and the rate they are counted at.
pub(crate) fn objects_of(config: &Path) -> Result<(u32, Vec<Vec<Keyframe>>)> {
    let set = MasterSet::open(config)?;
    let events = set.read_events(0)?;
    let presentation = set
        .config
        .presentations
        .first()
        .ok_or_else(|| Error::malformed(config, "no presentation"))?;
    let channels = presentation
        .bed_instances
        .iter()
        .map(|bed| bed.channels.len())
        .sum::<usize>()
        + presentation.objects.len();
    // The audio is not wanted, only where things are, so its length is taken
    // to be a second past the last update.
    let last = events.events.iter().filter_map(|e| e.sample_pos).max();
    let rate = events.sample_rate.unwrap_or(RATE);
    let projected = project::to_adm(
        config,
        &set.config,
        0,
        &events,
        channels as u32,
        last.unwrap_or(0).saturating_add(u64::from(rate)),
        rate,
    )?;
    let described = source::Described {
        chna: projected.chna,
        adm: projected.adm,
        sample_rate: rate,
    };
    let objects = source::tracks(config, &described, channels)?
        .iter()
        .filter(|track| track.format.type_definition == hz_io::adm::model::TypeDefinition::Objects)
        .map(|track| source::keyframes_of(track.format, track.start, rate))
        .collect();
    Ok((rate, objects))
}

fn measure(config: &Path, settings: &Settings) -> Result<Master> {
    let mut out = Master::default();
    let (rate, objects) = objects_of(config)?;
    let (block, look) = (BLOCK * clock(rate), LOOK * clock(rate));
    for keyframes in objects {
        out.objects += 1;
        let off = |k: &Keyframe| {
            steps(
                Position::from_master(k.position).to_master(),
                k.position,
                &settings.grid,
            ) > 0.02
        };
        out.off_grid += usize::from(keyframes.iter().any(off));
        let clock = Instant::now();
        let curved = curve(&keyframes, rate, settings);
        out.seconds += clock.elapsed().as_secs_f64();
        out.movements += curved.movements;
        out.refused += curved.refused;
        out.updates[0] += keyframes.len();
        out.updates[1] += curved.keyframes.len();
        let (before, after) = (
            Trajectory::new(&keyframes),
            Trajectory::new(&curved.keyframes),
        );
        for &(from, to) in &curved.redrawn {
            out.redrawn += (to - from) as f64 / f64::from(rate);
            let (a, b) = (
                looked(&before, from, to, look),
                looked(&after, from, to, look),
            );
            for (&a, &b) in a.iter().zip(&b) {
                out.moved.extend(degrees(a, b));
                out.furthest = out.furthest.max(steps(a, b, &settings.grid));
            }
            for (gait, path) in [(&mut out.before, &before), (&mut out.after, &after)] {
                gait.add(&looked(path, from, to, block), &settings.grid);
            }

            // Rounded again on a clock that owes nothing to the first one.
            let (from, to) = (from + block / 3, to);
            if to < from + 4 * block {
                continue;
            }
            let truth = |t: u64| after.segment(t, &mut 0).at(t).position;
            let seen = looked(&after, from, to, look);
            // One search from the start for each block would be quadratic in
            // the length of the programme: the stretch on its own is short.
            let short: Vec<Keyframe> = {
                let first = curved.keyframes.partition_point(|k| k.sample_pos < from);
                let last = curved.keyframes.partition_point(|k| k.sample_pos < to);
                std::iter::once(Keyframe {
                    sample_pos: 0,
                    position: truth(from),
                    ..Keyframe::default()
                })
                .chain(first.checked_sub(1).map(|i| {
                    let k = curved.keyframes[i];
                    let left = (k.sample_pos + u64::from(k.ramp_samples)).saturating_sub(from);
                    Keyframe {
                        sample_pos: 0,
                        position: if left == 0 { truth(from) } else { k.position },
                        ramp_samples: left as u32,
                        ..Keyframe::default()
                    }
                }))
                .chain(curved.keyframes[first..last].iter().map(|k| Keyframe {
                    sample_pos: k.sample_pos - from,
                    position: k.position,
                    ramp_samples: k.ramp_samples,
                    ..Keyframe::default()
                }))
                .collect()
            };
            let short = Trajectory::new(&short);
            let rounded = payload(0, to - from, block, &|t| {
                short.segment(t, &mut 0).at(t).position
            });
            let redrawn = curve(&rounded, rate, settings).keyframes;
            for (sum, list) in out.again.iter_mut().zip([&rounded, &redrawn]) {
                let path = Trajectory::new(list);
                for (a, b) in looked(&path, 0, to - from, look).iter().zip(&seen) {
                    *sum += steps(*a, *b, &settings.grid).powi(2);
                }
            }
            out.looks += seen.len();
        }
    }
    out.moved.sort_by(f64::total_cmp);
    Ok(out)
}

fn masters(options: &Options, root: &Path) -> Result<()> {
    let mut configs = Vec::new();
    corpus::collect_configs(root, 0, &mut configs)?;
    configs.sort();
    configs.truncate(options.limit.unwrap_or(usize::MAX));
    if configs.is_empty() {
        return Err(Error::malformed(root, "no master set under it"));
    }

    println!(
        "\nMasters, over the stretches redrawn. Moved: how far from the path played, in\n\
         degrees (median, 95th percentile) and in steps (furthest). Round trip: the redrawn path\n\
         rounded and redrawn again, error against it in steps before and after.\n"
    );
    println!(
        "{:>3} {:>7} {:>9} {:>7} {:>6} {:>11} {:>11} {:>16} {:>17} {:>12} {:>6}",
        "",
        "objects",
        "movements",
        "refused",
        "min",
        "halting, %",
        "shaking",
        "moved",
        "updates",
        "round trip",
        "ms"
    );
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Result<Master>)>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..options.jobs.max(1) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(config) = configs.get(index) else {
                        break;
                    };
                    let master = measure(config, &options.settings);
                    if let Ok(mut done) = done.lock() {
                        done.push((index, master));
                    }
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap_or_default();
    done.sort_by_key(|(index, _)| *index);

    let mut all = Master::default();
    let mut unread = 0;
    for (index, master) in done {
        let master = match master {
            Ok(master) => master,
            Err(_) => {
                // The error names the file, which this does not.
                println!("{:>3} could not be read", index + 1);
                unread += 1;
                continue;
            }
        };
        report(&format!("{}", index + 1), &master);
        all.objects += master.objects;
        all.off_grid += master.off_grid;
        all.movements += master.movements;
        all.refused += master.refused;
        all.before.merge(&master.before);
        all.after.merge(&master.after);
        all.moved.extend(master.moved);
        all.furthest = all.furthest.max(master.furthest);
        all.redrawn += master.redrawn;
        all.looks += master.looks;
        all.seconds += master.seconds;
        for i in 0..2 {
            all.updates[i] += master.updates[i];
            all.again[i] += master.again[i];
        }
    }
    all.moved.sort_by(f64::total_cmp);
    report("all", &all);
    println!(
        "\n{} objects of {} are off the grid and were left alone; {unread} masters could not be read.",
        all.off_grid, all.objects
    );
    Ok(())
}

fn report(name: &str, m: &Master) {
    let again = m.again.map(|sum| (sum / m.looks.max(1) as f64).sqrt());
    println!(
        "{:>3} {:>7} {:>9} {:>7} {:>6.1} {:>4.0} → {:>4.0} {:>4.2} → {:>4.2} {:>4.2} {:>4.2} {:>6.3} {:>7} → {:>7} {:>4.2} → {:>4.2} {:>6.0}",
        name,
        m.objects,
        m.movements,
        m.refused,
        m.redrawn / 60.0,
        m.before.halting(),
        m.after.halting(),
        m.before.shaking(),
        m.after.shaking(),
        percentile(&m.moved, 0.5),
        percentile(&m.moved, 0.95),
        m.furthest,
        m.updates[0],
        m.updates[1],
        again[0],
        again[1],
        m.seconds * 1000.0,
    );
}

pub fn run(options: Options) -> Result<()> {
    let sound = drawn(&options.settings);
    if let Some(root) = &options.root {
        masters(&options, root)?;
    }
    if !sound {
        return Err(Error::malformed(
            Path::new("curves"),
            "a drawn scene did not do what it is there to do",
        ));
    }
    Ok(())
}
