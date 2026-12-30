//! Writing a frame allocates nothing, given a buffer with room for it.
//!
//! The house rule for a frame path (CONTRIBUTING.md), which no test of the
//! output can see broken. So the allocator counts, from the first frame on.

use hz_ac4::ajoc::{Matrices, Point, Row};
use hz_ac4::aspx::{Framing, Interval};
use hz_ac4::encoder::{Encoder, Settings};
use hz_ac4::extension::Extension;
use hz_ac4::oamd::{Level, MAX_UPDATES, Object, Update};
use hz_ac4::presentation::{Dialnorm, Profile};
use hz_ac4::upmix::Upmix;
use hz_ac4::{FRAME_LENGTH, Fitter, Parametric, Shape, Signals};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;

thread_local! {
    /// Of this thread alone: the one that runs the tests allocates as well,
    /// whenever it likes.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    ALLOCATIONS.set(ALLOCATIONS.get() + 1);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// As many updates as a frame holds, in which everything changes.
fn updates(count: usize, lfe: bool) -> Vec<Update> {
    (0..MAX_UPDATES as u32)
        .map(|block| {
            let v = f64::from(block) / 7.0;
            let level = Level {
                gain_db: -v * 40.0 - 1.0,
                priority: v,
            };
            let object = Object {
                level,
                position: [v; 3],
                size: [v, 0.5, 0.1],
                snap: block % 2 == 0,
                ..Object::default()
            };
            Update {
                at: 5 + 32 * block,
                ramp: 3,
                lfe: lfe.then_some(level),
                objects: vec![object; count],
            }
        })
        .collect()
}

#[test]
fn an_encoder_allocates_nothing_for_a_frame() {
    // An audio substream has its size said in one more group of bits from 4096
    // bytes on, and in another from 20480: those of 1.5 and 4.5 Mbit/s.
    let shapes = [(1, 1, false), (4, 7, false), (9, 15, true)];
    let sizes = [4096, 8000, 24_000];
    // Drawn, an extension says whatever it can.
    let above = Extension::above(9_000);
    let extensions = [None, Some(above), Some(above.drawn(1))];
    for ((signals, count, lfe), frame_bytes, reserve_frames, extension) in shapes
        .into_iter()
        .flat_map(|shape| sizes.map(|size| (shape, size)))
        .flat_map(|(shape, size)| [0, 4].map(|frames| (shape, size, frames)))
        .flat_map(|(shape, size, frames)| extensions.map(|above| (shape, size, frames, above)))
    {
        let encoder = Encoder::new(Settings {
            shape: Shape::new(signals, count, lfe).unwrap(),
            dialnorm: Dialnorm::from_dbfs(-31.0).unwrap(),
            profile: Some(Profile::FilmLight),
            independent_every: 5,
            routing: (0..count).map(|o| o % signals).collect(),
            frame_bytes,
            reserve_frames,
            most_updates: MAX_UPDATES,
            extension,
        })
        .unwrap();
        let (downmix, objects) = (updates(signals, lfe), updates(count, lfe));
        // From silence to more than fits, so that the search for a step goes
        // every way it can.
        let samples: Vec<Vec<f32>> = [0.0, 1e-3, 1.0]
            .iter()
            .map(|level| {
                (0..FRAME_LENGTH)
                    .map(|n| level * ((n * n % 8191) as f32 / 4095.5 - 1.0))
                    .collect()
            })
            .collect();
        let sounds: Vec<Vec<&[f32]>> = (0..samples.len())
            .map(|first| {
                (0..signals)
                    .map(|signal| &samples[(first + signal) % samples.len()][..])
                    .collect()
            })
            .collect();
        let mut raw = Vec::with_capacity(frame_bytes * (1 + usize::from(reserve_frames)));
        let mut twenty = |encoder: &mut Encoder, which| {
            let before = ALLOCATIONS.get();
            for frame in 0..20usize {
                // All the metadata there can be, or none where none is needed.
                let full = encoder.next_is_independent() || frame % 2 == 0;
                let updates = |all| if full { all } else { &[][..] };
                encoder
                    .frame_into(
                        &Signals {
                            full_band: &sounds[frame % sounds.len()],
                            lfe: lfe.then_some(&samples[frame % samples.len()]),
                        },
                        updates(&downmix),
                        updates(&objects),
                        &mut raw,
                    )
                    .unwrap();
            }
            let allocated = ALLOCATIONS.get() - before;
            let what = format!("{signals} signals, {count} objects, {frame_bytes} bytes");
            assert_eq!(allocated, 0, "{which}: {what}");
        };
        // A clone too, whether nothing was written before, or a frame that
        // has little in it.
        let mut unused = encoder.clone();
        let mut used = encoder;
        twenty(&mut used, "new");
        twenty(&mut unused, "cloned before the first frame");
        twenty(&mut used.clone(), "cloned after a frame");
        twenty(&mut used.clone().clone(), "cloned twice");
    }
}

/// However many frames are begun before the first of them is finished, once as
/// many were.
#[test]
fn frames_begun_ahead_allocate_nothing() {
    let mut encoder = Encoder::new(Settings {
        shape: Shape::new(2, 3, false).unwrap(),
        dialnorm: Dialnorm::from_dbfs(-31.0).unwrap(),
        profile: Some(Profile::FilmLight),
        independent_every: 5,
        routing: vec![0; 3],
        frame_bytes: 4096,
        reserve_frames: 4,
        most_updates: MAX_UPDATES,
        extension: None,
    })
    .unwrap();
    let (downmix, objects) = (updates(2, false), updates(3, false));
    let samples: Vec<f32> = (0..FRAME_LENGTH).map(|n| (n % 97) as f32 / 97.0).collect();
    let signals = Signals {
        full_band: &[&samples[..]; 2],
        lfe: None,
    };
    let matrices = Matrices::silent(2, 3);
    let mut waiting = Vec::with_capacity(12);
    let mut raw = Vec::new();
    for ahead in [1, 5, 12] {
        for batch in 0..4 {
            let before = ALLOCATIONS.get();
            for _ in 0..ahead {
                let begun = encoder.begin(&signals, &downmix, &objects, 1000);
                waiting.push(begun.unwrap());
            }
            for begun in waiting.drain(..) {
                encoder.finish(begun, &matrices, None, &mut raw);
            }
            let allocated = ALLOCATIONS.get() - before;
            assert!(
                batch == 0 || allocated == 0,
                "{allocated} in batch {batch} of {ahead}"
            );
        }
    }
}

#[test]
fn an_upmix_allocates_nothing_for_a_frame() {
    let samples: Vec<f32> = (0..FRAME_LENGTH).map(|n| (n % 97) as f32 / 97.0).collect();
    let downmix = [&samples[..]; 9];
    let silent = Matrices::silent(9, 15).with_decorrelators(3);
    let mut sounding = silent.clone();
    sounding.point = Point {
        start: 20,
        length: 64,
    };
    for object in &mut sounding.objects {
        for rows in [&mut object.rows, &mut object.wet] {
            rows.fill(Some(Row {
                values: [9; 12],
                in_time: false,
            }));
        }
    }
    sounding.enabled.fill(true);
    let quiet = Matrices {
        enabled: sounding.enabled.clone(),
        ..silent.clone()
    };
    let mut upmix = Upmix::with_decorrelators(9, 15, 3);
    let before = ALLOCATIONS.get();
    for matrices in [&silent, &sounding, &sounding, &quiet, &quiet] {
        upmix.frame(&downmix, matrices);
    }
    assert_eq!(ALLOCATIONS.get() - before, 0);
}

/// Five signals of noise, and fifteen objects of two each that come and go.
fn mixed(frames: usize) -> [Vec<Vec<f32>>; 2] {
    let frame = FRAME_LENGTH as usize;
    let mut state = 1u32;
    let mut noise = || -> Vec<f32> {
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state as i32 as f32 / 2f32.powi(33)
        };
        (0..frames * frame).map(|_| next()).collect()
    };
    let signals: Vec<Vec<f32>> = (0..5).map(|_| noise()).collect();
    let objects: Vec<Vec<f32>> = (0..15)
        .map(|object| {
            let own = signals[object % 5].iter().zip(&signals[object / 5]);
            let on = |n: usize| (n / (3 * frame + 700) + object) % 3 > 0;
            own.enumerate()
                .map(|(n, (a, b))| if on(n) { 0.7 * a + 0.3 * b } else { 0.0 })
                .collect()
        })
        .collect();
    [signals, objects]
}

/// Once it has the room for the slots that wait, whether the gains fit or some
/// are left out, and where sounds start and stop and steps are tried.
#[test]
fn a_fitter_allocates_nothing_for_a_frame() {
    const FRAMES: usize = 16;
    let frame = FRAME_LENGTH as usize;
    let [signals, objects] = mixed(FRAMES);
    let groups = Extension::above(9_000).groups();
    // Louder than nothing by the lowest level there is.
    let said = vec![Interval::silent(Framing::even(2)); 5];
    let cases = [200, 400, 100_000].map(|bits| [(bits, 0, false), (bits, 3, false)]);
    let made = [(400, 3, true), (400, 0, true)];
    for (bits, decorrelators, extended) in cases.into_iter().flatten().chain(made) {
        let groups = extended.then_some(&groups);
        let mut fitter = Fitter::with_crossover(5, 15, decorrelators, groups);
        let (mut left_out, mut in_steps) = (0, 0);
        for f in 0..FRAMES {
            let [downmix, objects] = [&signals, &objects].map(|all| {
                let slices = all.iter().map(|x| &x[f * frame..][..frame]);
                slices.collect::<Vec<_>>()
            });
            let before = ALLOCATIONS.get();
            if extended {
                fitter.say(said.iter());
                fitter.push_over(&downmix, &downmix, &objects);
            } else {
                fitter.push(&downmix, &objects);
            }
            while fitter.ready() {
                let point = fitter.next(f % 4 == 0, bits).point;
                left_out += usize::from(fitter.wanted() > bits);
                in_steps += usize::from(point != Point::RAMP);
            }
            let allocated = ALLOCATIONS.get() - before;
            assert!(
                f < 4 || allocated == 0,
                "{allocated} in frame {f}, {bits} bits, {decorrelators} decorrelators"
            );
        }
        assert_eq!(left_out > 0, bits <= 400);
        assert!(in_steps > 0);
    }
}

/// Once as many frames wait as ever do, in independent frames and in others.
#[test]
fn a_parametric_encoder_allocates_nothing_for_a_frame() {
    const FRAMES: usize = 40;
    let frame = FRAME_LENGTH as usize;
    let [signals, sounding] = mixed(FRAMES);
    let silent = vec![vec![0.0; FRAMES * frame]; 15];
    for (objects, decorrelators) in [(&silent, 0), (&sounding, 0), (&sounding, 3)] {
        let settings = Settings {
            shape: Shape::new(5, 15, false).unwrap(),
            dialnorm: Dialnorm::from_dbfs(-31.0).unwrap(),
            profile: Some(Profile::FilmLight),
            independent_every: 4,
            routing: Vec::new(),
            frame_bytes: 4096,
            reserve_frames: 4,
            most_updates: MAX_UPDATES,
            extension: Some(Extension::above(12_000)),
        };
        let mut encoder = Parametric::with_decorrelators(settings, 6000, decorrelators).unwrap();
        let (downmix_updates, object_updates) = (updates(5, false), updates(15, false));
        let mut raw = Vec::new();
        for f in 0..FRAMES {
            let [downmix, objects] = [&signals, objects].map(|all| {
                let slices = all.iter().map(|x| &x[f * frame..][..frame]);
                slices.collect::<Vec<_>>()
            });
            let input = Signals {
                full_band: &downmix,
                lfe: None,
            };
            let before = ALLOCATIONS.get();
            encoder
                .frame(
                    &input,
                    &objects,
                    &downmix_updates,
                    &object_updates,
                    &mut raw,
                )
                .unwrap();
            let allocated = ALLOCATIONS.get() - before;
            assert!(f < 4 || allocated == 0, "{allocated} in frame {f}");
        }
        let before = ALLOCATIONS.get();
        while encoder.flush(&mut raw).is_some() {}
        let allocated = ALLOCATIONS.get() - before;
        assert_eq!(allocated, 0, "in the frames that waited");
    }
}
