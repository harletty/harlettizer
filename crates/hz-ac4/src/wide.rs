//! Loops built once more for wider registers.
//!
//! What a machine is known to have when this is compiled is SSE2: two numbers of 64
//! bits in a register. Most have AVX2, with four. They do the same operations, and
//! Rust never fuses a product into a sum, so the stream is the same to the byte
//! either way.

/// Do some work with what the CPU has. What is to gain by it has to be inlined into
/// the work: a function that is called stays as it is. The work is written out twice,
/// as one closure for both would be a function that is called.
macro_rules! wide {
    ($work:expr) => {
        match crate::wide::in_avx2(|| $work) {
            Some(done) => done,
            None => $work,
        }
    };
}
pub(crate) use wide;

/// What some work gives with AVX2, or nothing, and the work not done, where there is
/// none.
#[inline(always)]
pub(crate) fn in_avx2<R>(work: impl FnOnce() -> R) -> Option<R> {
    #[cfg(test)]
    if tests::PLAIN.get() {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2, the one feature `with_avx2` is built for. The
        // standard library asks the CPU once and keeps the answer.
        #[allow(unsafe_code)]
        return Some(unsafe { with_avx2(work) });
    }
    _ = work;
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn with_avx2<R>(work: impl FnOnce() -> R) -> R {
    work()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::Settings;
    use crate::extension::Extension;
    use crate::oamd::{Object, Update};
    use crate::presentation::Dialnorm;
    use crate::testing::Noise;
    use crate::{FRAME_LENGTH, Parametric, Shape, Signals};
    use std::cell::Cell;

    thread_local! {
        /// Whether this thread is to do as where there is no AVX2.
        pub(super) static PLAIN: Cell<bool> = const { Cell::new(false) };
    }

    /// Nine objects of five signals, noise that comes and goes, fitted, decorrelated
    /// and over a crossover: all that is built twice has a part in it.
    fn stream(frame_bytes: usize) -> Vec<u8> {
        const FRAME: usize = FRAME_LENGTH as usize;
        const FRAMES: usize = 8;
        let mut noise = Noise::new(7);
        let mut sound = |_| -> Vec<f32> {
            let next = |_| (0.2 * noise.next()) as f32;
            (0..FRAMES * FRAME).map(next).collect()
        };
        let signals: Vec<Vec<f32>> = (0..5).map(&mut sound).collect();
        let object = |object: usize| -> Vec<f32> {
            let on = |n: usize| !(n / (2 * FRAME + 700) + object).is_multiple_of(3);
            let pair = signals[object % 5].iter().zip(&signals[object / 5]);
            let mixed = pair.enumerate();
            mixed
                .map(|(n, (a, b))| if on(n) { 0.7 * a + 0.3 * b } else { 0.0 })
                .collect()
        };
        let objects: Vec<Vec<f32>> = (0..9).map(object).collect();
        let settings = Settings {
            shape: Shape::new(5, 9, false).unwrap(),
            dialnorm: Dialnorm::from_dbfs(-31.0).unwrap(),
            profile: None,
            independent_every: 5,
            routing: (0..9).map(|object| object % 5).collect(),
            frame_bytes,
            reserve_frames: 4,
            most_updates: 1,
            extension: Some(Extension::above(6_000)),
        };
        let mut encoder = Parametric::with_decorrelators(settings, 6000, 2).unwrap();
        let at_rest = |count| {
            vec![Update {
                at: 0,
                ramp: 0,
                lfe: None,
                objects: vec![Object::default(); count],
            }]
        };
        let (of_signals, of_objects) = (at_rest(5), at_rest(9));
        let (mut raw, mut stream) = (Vec::new(), Vec::new());
        for f in 0..FRAMES {
            let of = |sounds: &'_ [Vec<f32>]| -> Vec<Vec<f32>> {
                let frames = sounds.iter().map(|x| x[f * FRAME..][..FRAME].to_vec());
                frames.collect()
            };
            let (signals, objects) = (of(&signals), of(&objects));
            let signals: Vec<&[f32]> = signals.iter().map(Vec::as_slice).collect();
            let objects: Vec<&[f32]> = objects.iter().map(Vec::as_slice).collect();
            let input = Signals {
                full_band: &signals,
                lfe: None,
            };
            let updates = [&of_signals[..], &of_objects];
            let written = encoder.frame_before(&input, &objects, updates, None, &mut raw);
            if written.unwrap().is_some() {
                stream.extend_from_slice(&raw);
            }
        }
        while encoder.flush(&mut raw).is_some() {
            stream.extend_from_slice(&raw);
        }
        stream
    }

    /// Where the machine has no AVX2 the two are one, and there is nothing to tell.
    #[test]
    fn a_stream_is_the_same_without_avx2() {
        for frame_bytes in [1600, 6000] {
            let with = stream(frame_bytes);
            PLAIN.set(true);
            assert!(in_avx2(|| ()).is_none());
            let without = stream(frame_bytes);
            PLAIN.set(false);
            assert!(with.len() > 2 * frame_bytes);
            assert!(with == without, "{frame_bytes} bytes a frame");
        }
    }
}
