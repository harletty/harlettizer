//! Whatever follows whatever in a description, an object is where its blocks say,
//! and a mix a block at a time goes along with a move all through a block: read
//! from the description, and from the master set it is converted to.

use hz_io::adm::Time;
use hz_io::adm::chna::{AudioId, Chna};
use hz_io::adm::model::{
    AudioBlockFormat, AudioChannelFormat, AudioFormatExtended, AudioObject, AudioTrackUid,
    Frequency, JumpPosition, Position, TypeDefinition,
};
use hz_io::project;
use hz_programme::cadence::{self, SPAN};
use hz_programme::part::Redrawn;
use hz_programme::path::{self, Path as Way};
use hz_programme::source::{Reader, curve_blocks, keyframes_of};
use hz_render::Keyframe;
use std::path::Path;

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

const ALL: [Does; 15] = [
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
    Ramp(3000, 900),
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

/// Where a description says its times: at a rate, thirds of a sample after the
/// whole ones that they are meant to be, for the start of the object and for its
/// blocks. Each is rounded down for one, and the two of them up for three.
#[derive(Clone, Copy, Debug)]
struct Clock {
    rate: u32,
    start: u64,
    blocks: u64,
}

const WHOLE: Clock = Clock {
    rate: 48_000,
    start: 0,
    blocks: 0,
};

impl Clock {
    fn time(&self, sample: u64, thirds: u64) -> Option<Time> {
        Some(Time::Fractional {
            whole_seconds: 0,
            numerator: 3 * sample + thirds,
            denominator: 3 * u64::from(self.rate),
        })
    }

    /// Where the object starts, `at` whole samples in.
    fn object(&self, at: u64) -> Option<Time> {
        self.time(at, self.start)
    }

    fn block(&self, at: u64, length: u64, x: Option<f64>, ramp: Option<u64>) -> AudioBlockFormat {
        AudioBlockFormat {
            id: "AB_00031001_00000001".into(),
            rtime: self.time(at, self.blocks),
            duration: self.time(length, 0),
            cartesian: Some(true),
            position: x.map(|x| Position::Cartesian { x, y: 0.0, z: 0.0 }),
            gain: x.map(gain),
            width: x.map(size),
            jump_position: ramp.map(|ramp| JumpPosition {
                flag: true,
                interpolation_length: self.time(ramp, 0).filter(|_| ramp > 0),
            }),
            ..AudioBlockFormat::default()
        }
    }
}

/// The gain goes with the place, so that the one tells of the other.
fn gain(x: f64) -> f64 {
    0.5 + x / 4.0
}

/// And so does the size.
fn size(x: f64) -> f64 {
    0.5 - x / 2.5
}

/// The blocks of an object that does all that after `first` samples in one place,
/// how it moves, worked out apart from what reads them, and where the last ends.
fn described(clock: Clock, first: u64, all: &[Does]) -> (Vec<AudioBlockFormat>, Vec<Move>, u64) {
    let (mut at, mut x, mut gap) = (first, -1.0, false);
    let mut blocks = vec![clock.block(0, first, Some(x), None)];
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
                blocks.push(clock.block(at, length, None, None));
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
        blocks.push(clock.block(at, length, Some(to), ramp));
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
fn converted(
    format: &AudioChannelFormat,
    start: Option<Time>,
    frames: u64,
    rate: u32,
) -> Vec<Keyframe> {
    let uid = "ATU_00000001".to_string();
    let adm = AudioFormatExtended {
        objects: vec![AudioObject {
            id: "AO_1001".into(),
            name: "one object".into(),
            start,
            track_uid_refs: vec![uid.clone()],
            ..AudioObject::default()
        }],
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
    let master = project::to_master(path, &chna, &adm, rate, 1).unwrap();
    let events = hz_io::master::EventStream::parse(&master.events.to_yaml()).unwrap();
    let read = project::to_adm(path, &master.config, 0, &events, 1, frames, rate).unwrap();
    keyframes_of(&read.adm.channel_formats[0], None, rate)
}

fn followed(keyframes: &[Keyframe]) -> bool {
    cadence::stepped(keyframes, u64::MAX)
}

/// Where a mix has the object, how loud and how large, as each of its blocks ends.
fn mixed(keyframes: &[Keyframe], frames: u64) -> Vec<(u64, [f64; 3])> {
    let keyframes = cadence::in_blocks(keyframes, SPAN, frames);
    let (mut next, mut state) = (0, path::start(&keyframes));
    let ends = (1..=frames / SPAN).map(|block| block * SPAN);
    ends.map(|end| {
        path::advance(&keyframes, &mut next, &mut state, end - 1);
        (end, [state.position[0], state.gain, state.spread])
    })
    .collect()
}

fn times(keyframes: &[Keyframe]) -> Vec<(u64, u32, [f64; 3], f64)> {
    let said = |k: &Keyframe| (k.sample_pos, k.ramp_samples, k.position, k.spread);
    keyframes.iter().map(said).collect()
}

/// Whether it is at `x`, and as loud and as large as it is there.
fn as_said(has: [f64; 3], x: f64, near: f64) -> bool {
    let said = [x, gain(x), size(x)];
    has.iter().zip(said).all(|(a, b)| (a - b).abs() < near)
}

/// Read as it is, converted, and converted with `--curves`: where the object is,
/// how loud and how large, and where a mix has it. The programme goes on for `after`
/// samples, or is over before the last block is where that is less than 0.
fn check(clock: Clock, first: u64, all: &[Does], after: i64) {
    let (blocks, moves, end) = described(clock, first, all);
    // The first is said last: a document can have them in any order.
    let mut blocks = blocks;
    blocks.rotate_left(1);
    let rate = clock.rate;
    let start = clock.object(first);
    let shift = Time::sum_to_samples(start.into_iter().chain(clock.time(0, clock.blocks)), rate);
    let frames = (shift + end).checked_add_signed(after).unwrap();
    let last = |sample: u64| {
        let since = sample.saturating_sub(shift);
        (moves.iter().rfind(|m| m.start <= since).unwrap(), since)
    };
    let mut format = format(blocks);
    let direct = keyframes_of(&format, start, rate);
    let plain = converted(&format, start, frames, rate);
    assert_eq!(times(&direct), times(&plain), "{clock:?} {all:?}");
    let mut curves = Redrawn::default();
    curve_blocks(
        &mut format,
        start,
        rate,
        frames,
        Reader::Encoder,
        &mut curves,
    );
    let drawn = keyframes_of(&format, start, rate);
    let cut = converted(&format, start, frames, rate);
    assert_eq!(times(&drawn), times(&cut), "{clock:?} {all:?}");
    let mix = |keyframes: &[Keyframe]| cadence::stepped(keyframes, frames);
    assert_eq!(mix(&cut), mix(&direct), "{clock:?} {all:?}");
    // A curve is no line, but goes to the same places.
    let near = if curves.movements > 0 { 0.02 } else { 1e-6 };

    for (keyframes, near) in [(&direct, 1e-9), (&plain, 1e-6), (&cut, near)] {
        assert!(keyframes.is_sorted_by_key(|k| k.sample_pos), "{all:?}");
        let way = Way::new(keyframes);
        for sample in (0..frames).step_by(97) {
            let state = way.segment(sample, &mut 0).at(sample);
            let (on, since) = last(sample);
            let x = on.at(since);
            let has = [state.position[0], state.gain, state.spread];
            assert!(
                as_said(has, x, near),
                "{clock:?} {all:?} at {sample}: {x}, {state:?}"
            );
        }
        for (end, has) in mixed(keyframes, frames) {
            // The blocks of the mix that end on the way.
            let (on, since) = last(end - 1);
            if on.followed && since + 1 < on.end {
                let there = as_said(has, on.at(since + 1), near);
                assert!(there, "{clock:?} {all:?} at {end}: {has:?}");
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
    // On the blocks of the mix, and off them; in a programme that goes on after it,
    // and in one that is over in the last block.
    every_sequence(|all| check(WHOLE, SPAN, all, 4000));
    every_sequence(|all| check(WHOLE, 2000, all, -600));
}

/// A programme cut short is the start of the whole one, wherever it is over: moves that
/// follow one another are gone along with as far as there is sound.
#[test]
fn whatever_is_heard_of_the_moves_is_as_in_the_whole() {
    every_sequence(|all| {
        let (_, moves, end) = described(WHOLE, SPAN, all);
        for one in &moves[1..] {
            for over in [one.start, one.start + 1, (one.start + one.end) / 2] {
                check(WHOLE, SPAN, all, over as i64 - end as i64);
            }
        }
    });
}

/// Two updates at one sample are in the order of their blocks, however the times of
/// the object and of its blocks were rounded.
#[test]
fn whatever_the_times_come_to_the_order_is_that_of_the_blocks() {
    for rate in [44_100, 48_000, 96_000] {
        for (start, blocks) in [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 2)] {
            let clock = Clock {
                rate,
                start,
                blocks,
            };
            every_sequence(|all| check(clock, 2000, all, 4000));
        }
    }
}

/// Two blocks a third of a sample apart, the later one first in the document: at one
/// sample from the start of the object, and at two of the programme; or the other way.
#[test]
fn blocks_at_one_sample_are_in_the_order_of_their_times() {
    for (thirds, start) in [([0, 1], 1), ([1, 2], 0), ([1, 2], 1), ([0, 1], 0)] {
        let clock = |blocks| Clock { blocks, ..WHOLE };
        let format = format(vec![
            clock(thirds[1]).block(6406, 3000, Some(1.0), Some(0)),
            clock(thirds[0]).block(6406, 0, Some(-1.0), Some(0)),
        ]);
        let start = Clock { start, ..WHOLE }.object(3203);
        let direct = keyframes_of(&format, start, 48_000);
        for keyframes in [&direct, &converted(&format, start, 16_000, 48_000)] {
            assert!(keyframes.is_sorted_by_key(|k| k.sample_pos), "{thirds:?}");
            let places = keyframes.iter().map(|k| k.position[0]);
            assert!(places.eq([-1.0, 1.0]), "{thirds:?}");
        }
    }
}

/// The ramp of an update to the next, and a ramp: what master sets are full of. It
/// has the times of a move through a block, and is not one.
#[test]
fn a_ramp_that_lasts_to_the_next_is_not_a_move_through_a_block() {
    let keyframes = |ramp| {
        let format = format(vec![
            WHOLE.block(0, 2560, Some(0.0), Some(0)),
            WHOLE.block(2560, 1536, Some(1.0), ramp),
            WHOLE.block(4096, 3000, Some(0.0), Some(480)),
        ]);
        let direct = keyframes_of(&format, None, 48_000);
        [direct, converted(&format, None, 8000, 48_000)]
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
            let format = format(vec![
                WHOLE.block(0, 1602, Some(0.0), None),
                WHOLE.block(1602, length, Some(1.0), None),
                WHOLE.block(next, 1602, Some(-1.0), jump),
            ]);
            let direct = keyframes_of(&format, None, 48_000);
            for keyframes in [direct, converted(&format, None, 9000, 48_000)] {
                assert!(followed(&keyframes), "{length}, {next}, {jump:?}");
                let ramp = u64::from(keyframes[1].ramp_samples);
                assert_eq!(1602 + ramp, next, "{length}, {jump:?}");
            }
        }
    }
}

/// Written again, a description places an object as it did: its times say as much of
/// what was cut from them as before. Of five digits these two blocks meet, and of
/// nine there would be a sample between them.
#[test]
fn a_description_written_again_places_an_object_as_before() {
    let time = |text: &str| Time::parse(Path::new("a.wav"), text).ok();
    let block = |rtime: &str, duration: &str, x: f64| AudioBlockFormat {
        id: "AB_00031001_00000001".into(),
        rtime: time(rtime),
        duration: time(duration),
        cartesian: Some(true),
        position: Some(Position::Cartesian { x, y: 1.0, z: 0.0 }),
        ..AudioBlockFormat::default()
    };
    let cases = [
        (["00:00:00.01004", "00:00:00.01003", "00:00:00.02008"], 4800),
        (
            [
                "00:00:00.010040000",
                "00:00:00.010030000",
                "00:00:00.020080000",
            ],
            0,
        ),
    ];
    for ([start, length, next], ramp) in cases {
        for taken in [None, Some("00:00:00.01003"), Some("00:00:00.5")] {
            let mut first = block(start, length, -1.0);
            first.jump_position = taken.map(|taken| JumpPosition {
                flag: true,
                interpolation_length: time(taken),
            });
            // Not read from a file, but as it is.
            let mut adm = AudioFormatExtended {
                channel_formats: vec![format(vec![first, block(next, "00:00:00.10000", 1.0)])],
                ..AudioFormatExtended::default()
            };
            let mut before = None;
            for _ in 0..2 {
                let placed = keyframes_of(&adm.channel_formats[0], None, 48_000);
                assert_eq!(placed[1].ramp_samples, ramp, "{next} {taken:?}");
                assert_eq!(*before.get_or_insert(times(&placed)), times(&placed));
                let text = hz_io::adm::xml::to_xml(&adm);
                let read = hz_io::adm::xml::parse(Path::new("a.wav"), &text).unwrap();
                if taken.is_none() {
                    assert_eq!(read.adm.channel_formats, adm.channel_formats);
                }
                adm = read.adm;
            }
            // What was read is what is read again.
            let text = hz_io::adm::xml::to_xml(&adm);
            let read = hz_io::adm::xml::parse(Path::new("a.wav"), &text).unwrap();
            assert_eq!(read.adm.channel_formats, adm.channel_formats);
        }
    }
}

/// How long an object takes to get somewhere is cut or rounded as the times beside it
/// are, though it is written as a number: said again where it is, it does not move.
#[test]
fn a_length_is_as_short_as_the_times_beside_it() {
    let time = |text: &str| Time::parse(Path::new("a.wav"), text).ok();
    let block = |rtime: &str, taken: Option<&str>| AudioBlockFormat {
        id: "AB_00031001_00000001".into(),
        rtime: time(rtime),
        duration: time("00:00:00.01000"),
        cartesian: Some(true),
        position: Some(Position::Cartesian {
            x: 1.0,
            y: 1.0,
            z: 0.0,
        }),
        jump_position: taken.map(|taken| JumpPosition {
            flag: true,
            interpolation_length: time(taken),
        }),
        ..AudioBlockFormat::default()
    };
    let blocks = vec![
        block("00:00:00.00000", Some("00:00:00.01001")),
        block("00:00:00.01000", None),
    ];
    let mut adm = AudioFormatExtended {
        channel_formats: vec![format(blocks)],
        ..AudioFormatExtended::default()
    };
    for _ in 0..3 {
        for rate in [48_000, 96_000, 192_000] {
            let placed = keyframes_of(&adm.channel_formats[0], None, rate);
            assert_eq!(placed[1].ramp_samples, 0, "{rate}");
        }
        let text = hz_io::adm::xml::to_xml(&adm);
        adm = hz_io::adm::xml::parse(Path::new("a.wav"), &text)
            .unwrap()
            .adm;
    }
}
