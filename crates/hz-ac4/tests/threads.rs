//! The stream is the same to the bit however many threads code it.
#![cfg(feature = "parallel")]

use hz_ac4::ajoc::Point;
use hz_ac4::encoder::{Encoder, Settings};
use hz_ac4::extension::Extension;
use hz_ac4::oamd::{Level, Object, Update};
use hz_ac4::presentation::{Dialnorm, Profile};
use hz_ac4::{FRAME_LENGTH, Parametric, Shape, Signals};

const FRAME: usize = FRAME_LENGTH as usize;
const FRAMES: usize = 12;

/// Noise and tones that come and go, a sound for each.
fn sounds(count: usize) -> Vec<Vec<f32>> {
    let mut state = 1u32;
    let mut noise = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state as i32 as f32 / 2f32.powi(34)
    };
    let sound = |which: usize| {
        let step = 0.01 * (which * which + 3) as f32;
        let sample = |n: usize| {
            let on = (n / (2 * FRAME + 700) + which) % 3 > 0;
            let tone = 0.1 * (n as f32 * step).sin();
            if on { tone + noise() } else { 1e-3 * tone }
        };
        (0..FRAMES * FRAME).map(sample).collect()
    };
    (0..count).map(sound).collect()
}

/// The frame of each.
fn frame_of(sounds: &[Vec<f32>], f: usize) -> Vec<&[f32]> {
    sounds.iter().map(|x| &x[f * FRAME..][..FRAME]).collect()
}

fn settings(shape: Shape, frame_bytes: usize, extension: Option<Extension>) -> Settings {
    Settings {
        shape,
        dialnorm: Dialnorm::from_dbfs(-31.0).unwrap(),
        profile: Some(Profile::FilmLight),
        independent_every: 5,
        routing: (0..shape.objects()).map(|o| o % shape.downmix()).collect(),
        frame_bytes,
        reserve_frames: 4,
        most_updates: 1,
        extension,
    }
}

/// Where a frame's first update puts all of them.
fn at_rest(count: usize, lfe: Option<Level>) -> Vec<Update> {
    vec![Update {
        at: 0,
        ramp: 0,
        lfe,
        objects: vec![Object::default(); count],
    }]
}

/// Five signals of noise, an LFE, and fifteen objects of two signals each that come
/// and go, some inside a frame: their gains take steps.
fn mixed() -> [Vec<Vec<f32>>; 2] {
    let mut state = 1u32;
    let mut noise = || -> Vec<f32> {
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state as i32 as f32 / 2f32.powi(33)
        };
        (0..FRAMES * FRAME).map(|_| next()).collect()
    };
    let signals: Vec<Vec<f32>> = (0..6).map(|_| noise()).collect();
    let object = |object: usize| {
        let on = |n: usize| (n / (3 * FRAME + 700) + object) % 3 > 0;
        let pair = signals[object % 5].iter().zip(&signals[object / 5]);
        pair.enumerate()
            .map(|(n, (a, b))| if on(n) { 0.7 * a + 0.3 * b } else { 0.0 })
            .collect()
    };
    let objects = (0..15).map(object).collect();
    [signals, objects]
}

/// Objects made of five signals, by gains that are fitted.
/// `ahead`: with some frames known when the one before is given.
fn fitted(
    frame_bytes: usize,
    decorrelators: usize,
    extension: Option<Extension>,
    ahead: bool,
) -> Vec<u8> {
    let [signals, objects] = mixed();
    let settings = settings(Shape::new(5, 15, true).unwrap(), frame_bytes, extension);
    let mut encoder = Parametric::with_decorrelators(settings, 6000, decorrelators).unwrap();
    let (mut raw, mut stream) = (Vec::new(), Vec::new());
    let level = Some(Level::default());
    let mut steps = 0;
    for f in 0..FRAMES {
        let input = Signals {
            full_band: &frame_of(&signals[..5], f),
            lfe: Some(&signals[5][f * FRAME..][..FRAME]),
        };
        let (of_downmix, of_objects) = (at_rest(5, level), at_rest(15, level));
        let objects = frame_of(&objects, f);
        // Every other frame is known when the one before it is given.
        let next = (f + 1 < FRAMES && f % 4 > 1).then(|| frame_of(&signals[..5], f + 1));
        let next = next.as_ref().map(|full_band| Signals {
            full_band,
            lfe: Some(&signals[5][(f + 1) * FRAME..][..FRAME]),
        });
        let next = next.as_ref().filter(|_| ahead);
        let updates = [&of_downmix[..], &of_objects];
        let written = encoder.frame_before(&input, &objects, updates, next, &mut raw);
        if written.unwrap().is_some() {
            stream.extend_from_slice(&raw);
        }
        steps += usize::from(encoder.matrices().point != Point::RAMP);
    }
    while encoder.flush(&mut raw).is_some() {
        stream.extend_from_slice(&raw);
    }
    // What tries them is shared out too, and which is taken must not depend on that.
    assert!(steps > 0, "no gain took a step");
    stream
}

/// A signal for each of nine objects.
fn plain() -> Vec<u8> {
    let sounds = sounds(9);
    let shape = Shape::new(9, 9, false).unwrap();
    let mut encoder = Encoder::new(settings(shape, 4096, None)).unwrap();
    let (mut raw, mut stream) = (Vec::new(), Vec::new());
    for f in 0..FRAMES {
        let input = Signals {
            full_band: &frame_of(&sounds, f),
            lfe: None,
        };
        let updates = at_rest(9, None);
        let written = encoder.frame_into(&input, &updates, &updates, &mut raw);
        written.unwrap();
        stream.extend_from_slice(&raw);
    }
    stream
}

/// What makes a stream, looking a frame ahead or not.
type Stream<'a> = &'a (dyn Fn(bool) -> Vec<u8> + Sync);

#[test]
fn threads_change_no_bit_of_a_stream() {
    let above = Extension::above(6_000);
    let streams: [(&str, Stream); 5] = [
        ("a signal an object", &|_| plain()),
        ("fitted", &|ahead| fitted(8000, 0, None, ahead)),
        ("decorrelated", &|ahead| fitted(8000, 3, None, ahead)),
        ("over a crossover", &|ahead| {
            fitted(8000, 0, Some(above), ahead)
        }),
        ("all of it", &|ahead| fitted(2400, 1, Some(above), ahead)),
    ];
    for (what, stream) in streams {
        let in_none = stream(false);
        assert!(in_none.len() > FRAMES * 1000, "{what}");
        assert!(stream(true) == in_none, "{what}, looking ahead");
        for threads in [2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            let pool = pool.build().unwrap();
            for ahead in [false, true] {
                let in_pool = pool.install(|| stream(ahead));
                assert!(in_pool == in_none, "{what}, on {threads} threads, {ahead}");
            }
        }
    }
}
