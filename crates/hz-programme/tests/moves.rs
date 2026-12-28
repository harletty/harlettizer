//! Whatever follows whatever in a description, an object is where its blocks say,
//! and a mix a block at a time goes along with a move all through a block: read
//! from the description, and from the master set it is converted to.

use hz_io::adm::Time;
use hz_io::adm::chna::{AudioId, Chna};
use hz_io::adm::model::{
    AudioBlockFormat, AudioChannelFormat, AudioFormatExtended, AudioTrackUid, Frequency,
    JumpPosition, Position, TypeDefinition,
};
use hz_io::project;
use hz_programme::cadence::{self, SPAN};
use hz_programme::part::Redrawn;
use hz_programme::path::{self, Path as Way};
use hz_programme::source::{Reader, curve_blocks, keyframes_of};
use hz_render::Keyframe;
use std::path::Path;

const RATE: u32 = 48_000;

/// What a block has an object do, and for how many samples.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Does {
    /// Move and fade all through the block.
    Slide(u64),
    /// Say again where it is, and nothing of how long that takes.
    Stay(u64),
    Jump(u64),
    /// Move and fade in the first of the two, of a block that lasts the second.
    Ramp(u64, u64),
    /// The same to where it already is.
    RampInPlace(u64, u64),
    /// Nothing: no block.
    Gap(u64),
    /// Not say where it is.
    Unplaced(u64),
}
use Does::*;

const ALL: [Does; 14] = [
    Slide(1280),
    Slide(1920),
    Slide(700),
    Slide(9000),
    Stay(3000),
    Jump(3000),
    Ramp(480, 3000),
    Ramp(1536, 1536),
    Ramp(1536, 900),
    Ramp(3000, 6000),
    Ramp(3000, 3000),
    RampInPlace(480, 3000),
    Gap(500),
    Unplaced(2000),
];

/// From one place to another, and whether a mix is to go along.
#[derive(Clone, Copy)]
struct Move {
    start: u64,
    end: u64,
    from: f64,
    to: f64,
    followed: bool,
}

impl Move {
    fn at(&self, sample: u64) -> f64 {
        if sample >= self.end {
            return self.to;
        }
        let gone = (sample - self.start) as f64 / (self.end - self.start) as f64;
        self.from + (self.to - self.from) * gone
    }
}

fn time(sample: u64) -> Option<Time> {
    Some(Time::at_sample(sample, RATE))
}

/// The gain goes with the place, so that the one tells of the other.
fn gain(x: f64) -> f64 {
    0.5 + x / 4.0
}

fn block(at: u64, length: u64, x: Option<f64>, ramp: Option<u64>) -> AudioBlockFormat {
    AudioBlockFormat {
        id: "AB_00031001_00000001".into(),
        rtime: time(at),
        duration: time(length),
        cartesian: Some(true),
        position: x.map(|x| Position::Cartesian { x, y: 0.0, z: 0.0 }),
        gain: x.map(gain),
        jump_position: ramp.map(|ramp| JumpPosition {
            flag: true,
            interpolation_length: time(ramp).filter(|_| ramp > 0),
        }),
        ..AudioBlockFormat::default()
    }
}

/// The blocks of an object that does all that after `first` samples in one place,
/// how it moves, worked out apart from what reads them, and where the last ends.
fn described(first: u64, all: &[Does]) -> (Vec<AudioBlockFormat>, Vec<Move>, u64) {
    let (mut at, mut x, mut gap) = (first, -1.0, false);
    let mut blocks = vec![block(0, first, Some(x), None)];
    let mut moves = vec![Move {
        start: 0,
        end: 0,
        from: x,
        to: x,
        followed: false,
    }];
    for (&does, new) in all.iter().zip([0.8, -0.6, 0.4]) {
        let now = moves.last().unwrap().at(at);
        // How long the block is, where it says, what of a ramp, and how long
        // the object then takes.
        let (length, to, ramp, takes) = match does {
            Gap(length) => {
                at += length;
                gap = true;
                continue;
            }
            Unplaced(length) => {
                blocks.push(block(at, length, None, None));
                at += length;
                gap = false;
                continue;
            }
            Slide(length) => (length, new, None, if gap { 0 } else { length }),
            Stay(length) => (length, x, None, if gap || now == x { 0 } else { length }),
            Jump(length) => (length, new, Some(0), 0),
            Ramp(ramp, length) => (length, new, Some(ramp), ramp),
            RampInPlace(ramp, length) => (length, x, Some(ramp), ramp),
        };
        blocks.push(block(at, length, Some(to), ramp));
        moves.push(Move {
            start: at,
            end: at + takes,
            from: if takes == 0 { to } else { now },
            to,
            followed: takes > 0 && (ramp.is_none() || takes > u64::from(cadence::LONGEST)),
        });
        (x, at, gap) = (to, at + length, false);
    }
    (blocks, moves, at)
}

fn format(blocks: Vec<AudioBlockFormat>) -> AudioChannelFormat {
    AudioChannelFormat {
        id: "AC_00031001".into(),
        name: "one object".into(),
        type_definition: TypeDefinition::Objects,
        frequency: Frequency::default(),
        blocks,
    }
}

/// By the text of the master set, as one on a disk is read.
fn converted(format: &AudioChannelFormat, frames: u64) -> Vec<Keyframe> {
    let uid = "ATU_00000001".to_string();
    let adm = AudioFormatExtended {
        channel_formats: vec![format.clone()],
        track_uids: vec![AudioTrackUid {
            uid: uid.clone(),
            channel_format_ref: Some(format.id.clone()),
            ..AudioTrackUid::default()
        }],
        ..AudioFormatExtended::default()
    };
    let chna = Chna {
        track_count: 1,
        ids: vec![AudioId {
            track_index: 1,
            uid,
            track_ref: String::new(),
            pack_ref: String::new(),
        }],
    };
    let path = Path::new("moves");
    let master = project::to_master(path, &chna, &adm, RATE, 1).unwrap();
    let events = hz_io::master::EventStream::parse(&master.events.to_yaml()).unwrap();
    let read = project::to_adm(path, &master.config, 0, &events, 1, frames, RATE).unwrap();
    keyframes_of(&read.adm.channel_formats[0], None, RATE)
}

fn followed(keyframes: &[Keyframe]) -> bool {
    cadence::too_long(keyframes) || cadence::glides(keyframes)
}

/// Where a mix has the object, and how loud, as each of its blocks ends.
fn mixed(keyframes: &[Keyframe], frames: u64) -> Vec<(u64, f64, f64)> {
    let keyframes = match followed(keyframes) {
        true => cadence::settled(&cadence::short_ramps(keyframes, SPAN, frames), frames),
        false => keyframes.to_vec(),
    };
    let (mut next, mut state) = (0, path::start(&keyframes));
    let ends = (1..=frames / SPAN).map(|block| block * SPAN);
    ends.map(|end| {
        path::advance(&keyframes, &mut next, &mut state, end - 1);
        (end, state.position[0], state.gain)
    })
    .collect()
}

fn check(first: u64, all: &[Does]) {
    let (blocks, moves, end) = described(first, all);
    let frames = end + 4000;
    let format = format(blocks);
    let direct = keyframes_of(&format, None, RATE);
    let converted = converted(&format, frames);
    let times = |keyframes: &[Keyframe]| -> Vec<_> {
        let said = |k: &Keyframe| (k.sample_pos, k.ramp_samples, k.position);
        keyframes.iter().map(said).collect()
    };
    assert_eq!(times(&direct), times(&converted), "{all:?}");

    let last = |sample: u64| moves.iter().rfind(|m| m.start <= sample).unwrap();
    let way = Way::new(&direct);
    for sample in (0..frames).step_by(97) {
        let x = way.segment(sample, &mut 0).at(sample).position[0];
        let expected = last(sample).at(sample);
        assert!((x - expected).abs() < 1e-9, "{all:?} at {sample}: {x}");
    }
    for keyframes in [&direct, &converted] {
        for (end, x, loud) in mixed(keyframes, frames) {
            // The blocks of the mix that end on the way.
            let on = last(end - 1);
            if on.followed && end < on.end {
                let there = (x - on.at(end)).abs() < 1e-6;
                let as_loud = (loud - gain(on.at(end))).abs() < 1e-6;
                assert!(there && as_loud, "{all:?} at {end}: {x}, {loud}");
            }
        }
    }
}

fn every_sequence(mut check: impl FnMut(&[Does])) {
    for one in ALL {
        check(&[one]);
        for two in ALL {
            check(&[one, two]);
            for three in ALL {
                check(&[one, two, three]);
            }
        }
    }
}

#[test]
fn whatever_follows_a_move_is_read_as_it_is_written() {
    // On the blocks of the mix, and off them.
    every_sequence(|all| check(2 * SPAN, all));
    every_sequence(|all| check(2000, all));
}

/// What `convert --curves` cuts to what a payload can say is where it was, and a
/// move through a block one still: of an object that starts at a third of a sample,
/// and whose blocks start at another. Each rounds down, and the two of them up.
#[test]
fn a_move_that_is_cut_is_where_it_was() {
    let and_a_third = |sample: u64| {
        Some(Time::Fractional {
            whole_seconds: 0,
            numerator: 3 * sample + 1,
            denominator: 3 * u64::from(RATE),
        })
    };
    let start = and_a_third(3203);
    let (mut cut, mut redrawn) = (0, 0);
    let mut check = |all: &[Does], over: u64| {
        let (mut blocks, _, end) = described(2000, all);
        for block in &mut blocks {
            block.rtime = and_a_third(block.start(RATE));
        }
        let frames = 3204 + end + over - 600;
        let mut format = format(blocks);
        let before = keyframes_of(&format, start, RATE);
        let mut curves = Redrawn::default();
        curve_blocks(
            &mut format,
            start,
            RATE,
            frames,
            Reader::Encoder,
            &mut curves,
        );
        let after = keyframes_of(&format, start, RATE);
        cut += usize::from(after != before);
        if curves.movements > 0 {
            // Not the lines they were.
            redrawn += 1;
            return;
        }
        assert_eq!(followed(&after), followed(&before), "{all:?}");
        let [old, new] = [&before, &after].map(|keyframes| Way::new(keyframes));
        for sample in (0..frames).step_by(97) {
            let [old, new] = [&old, &new].map(|way| way.segment(sample, &mut 0).at(sample));
            let there = (old.position[0] - new.position[0]).abs() < 1e-3;
            let as_loud = (old.gain - new.gain).abs() < 1e-3;
            assert!(there && as_loud, "{all:?} at {sample}: {old:?}, {new:?}");
        }
    };
    // In a programme that goes on after it, and in one that is over in the last.
    every_sequence(|all| check(all, 4600));
    every_sequence(|all| check(all, 0));
    assert!(cut > redrawn, "{cut} cut, {redrawn} redrawn");
}

/// The ramp of an update to the next, and a ramp: what master sets are full of. It
/// has the times of a move through a block, and is not one.
#[test]
fn a_ramp_that_lasts_to_the_next_is_not_a_move_through_a_block() {
    let keyframes = |ramp| {
        let blocks = vec![
            block(0, 2560, Some(0.0), Some(0)),
            block(2560, 1536, Some(1.0), ramp),
            block(4096, 3000, Some(0.0), Some(480)),
        ];
        let format = format(blocks);
        [keyframes_of(&format, None, RATE), converted(&format, 8000)]
    };
    assert!(keyframes(Some(1536)).iter().all(|k| !followed(k)));
    assert!(keyframes(None).iter().all(|k| followed(k)));
}

/// Times rounded each for itself, or blocks that overlap: a move is over as the next
/// block starts.
#[test]
fn a_move_ends_where_the_next_block_starts() {
    for (length, next) in [(1601, 3203), (1602, 3203), (1920, 2882), (1602, 3204)] {
        for jump in [Some(0), Some(480), None] {
            let blocks = vec![
                block(0, 1602, Some(0.0), None),
                block(1602, length, Some(1.0), None),
                block(next, 1602, Some(-1.0), jump),
            ];
            let format = format(blocks);
            for keyframes in [keyframes_of(&format, None, RATE), converted(&format, 9000)] {
                assert!(followed(&keyframes), "{length}, {next}, {jump:?}");
                let ramp = u64::from(keyframes[1].ramp_samples);
                assert_eq!(1602 + ramp, next, "{length}, {jump:?}");
            }
        }
    }
}
