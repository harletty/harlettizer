//! An encoder whose analysis runs on a thread of its own writes the packets
//! it writes without one, however far the input is pushed ahead.

use hz_opus::{Encoder, Error, Profile};

/// Tones, noise, clicks and silences, so that frames differ in what the
/// analysis decides: pitch, transients, tonality, silence.
fn signal(samples: usize, channels: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    let mut noise = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 23) as f32 - 1.
    };
    let mut out = Vec::with_capacity(samples * channels);
    for i in 0..samples {
        let t = i as f32 / 48_000.;
        let part = i / 7_000 % 5;
        for c in 0..channels {
            let shift = c as f32 * 0.4;
            let v = match part {
                0 => 0.4 * (t * 220. * std::f32::consts::TAU + shift).sin(),
                1 => 0.25 * noise(),
                2 => 0.,
                3 if i % 1_900 < 12 => 0.9 - 0.1 * c as f32,
                3 => 0.02 * noise(),
                _ => {
                    0.3 * (t * (300. + 4_000. * t) * std::f32::consts::TAU).sin()
                        + 0.1 * noise() * shift
                }
            };
            out.push(v);
        }
    }
    out
}

fn packets(
    mut encoder: Encoder,
    profile: Profile,
    frame: usize,
    pcm: &[f32],
    lag: Option<usize>,
) -> (bool, Vec<(Vec<u8>, u32)>) {
    let helped = lag.is_some() && encoder.with_helper();
    let mut out = Vec::new();
    let mut waiting = 0;
    for unit in pcm.chunks_exact(frame * profile.channels()) {
        match lag {
            None => out.push((
                encoder.encode(unit).unwrap().to_vec(),
                encoder.final_range(),
            )),
            Some(lag) => {
                encoder.push(unit).unwrap();
                waiting += 1;
                if waiting > lag {
                    out.push((encoder.take().unwrap().to_vec(), encoder.final_range()));
                    waiting -= 1;
                }
            }
        }
    }
    for _ in 0..waiting {
        out.push((encoder.take().unwrap().to_vec(), encoder.final_range()));
    }
    (helped, out)
}

#[test]
fn a_helper_writes_the_same_packets() {
    let units = if cfg!(debug_assertions) { 24 } else { 120 };
    let mut seed = 1;
    for profile in [Profile::Mono, Profile::Stereo, Profile::Lfe] {
        let channels = profile.channels();
        // Frames shorter than IAMF's, at the profile's own rate.
        for frame in [120, 240, 960] {
            seed += 1;
            let pcm = signal(units * 960, channels, seed);
            let (_, alone) = packets(Encoder::new(profile), profile, frame, &pcm, None);
            let (helped, ahead) = packets(Encoder::new(profile), profile, frame, &pcm, Some(2));
            assert!(helped);
            assert_eq!(alone, ahead, "{profile:?}, {frame} samples");
        }
        for frame in [480, 960, 1920, 2880] {
            for rate in [12_999, 24_000, 64_000, 160_000] {
                seed += 1;
                let new = || Encoder::for_iamf(profile, rate, frame).unwrap();
                let pcm = signal(units * frame.max(960), channels, seed);
                let (_, alone) = packets(new(), profile, frame, &pcm, None);
                for lag in [0, 1, 3] {
                    let (helped, ahead) = packets(new(), profile, frame, &pcm, Some(lag));
                    // Only a 10 ms stream below 13 kbit/s is not CELT.
                    assert_eq!(helped, !(frame == 480 && rate < 13_000));
                    assert_eq!(
                        alone, ahead,
                        "{profile:?} at {rate} bit/s, {frame} samples, {lag} ahead"
                    );
                }
            }
        }
    }
}

#[test]
fn a_refused_push_leaves_a_helped_stream_as_it_was() {
    let pcm = signal(960 * 8, 2, 7);
    let (_, alone) = packets(
        Encoder::for_iamf(Profile::Stereo, 128_000, 960).unwrap(),
        Profile::Stereo,
        960,
        &pcm,
        None,
    );
    let mut encoder = Encoder::for_iamf(Profile::Stereo, 128_000, 960).unwrap();
    assert!(encoder.with_helper());
    assert_eq!(encoder.take().err(), Some(Error::InvalidFrame));
    let mut out = Vec::new();
    for unit in pcm.chunks_exact(1920) {
        let mut bad = unit.to_vec();
        bad[5] = f32::NAN;
        assert_eq!(encoder.push(&bad), Err(Error::InvalidSample));
        assert_eq!(encoder.push(&unit[..960]), Err(Error::InvalidFrame));
        // `encode` on a helped stream is a push and a take.
        out.push((
            encoder.encode(unit).unwrap().to_vec(),
            encoder.final_range(),
        ));
        assert_eq!(encoder.take().err(), Some(Error::InvalidFrame));
    }
    assert_eq!(alone, out);
}

#[test]
fn encoding_with_input_waiting_keeps_the_order() {
    let pcm = signal(960 * 6, 1, 13);
    let new = || Encoder::for_iamf(Profile::Mono, 64_000, 960).unwrap();
    let (_, alone) = packets(new(), Profile::Mono, 960, &pcm, None);
    for helped in [false, true] {
        let mut encoder = new();
        assert_eq!(helped && encoder.with_helper(), helped);
        let mut out = Vec::new();
        let mut units = pcm.chunks_exact(960);
        encoder.push(units.next().unwrap()).unwrap();
        for unit in units {
            out.push(encoder.encode(unit).unwrap().to_vec());
        }
        out.push(encoder.take().unwrap().to_vec());
        let alone: Vec<_> = alone.iter().map(|(packet, _)| packet.clone()).collect();
        assert_eq!(alone, out);
    }
}

#[test]
fn a_helper_starts_only_with_no_input_waiting() {
    let pcm = signal(960 * 3, 1, 9);
    let mut encoder = Encoder::for_iamf(Profile::Mono, 64_000, 960).unwrap();
    encoder.push(&pcm[..960]).unwrap();
    assert!(!encoder.with_helper());
    encoder.take().unwrap();
    assert!(encoder.with_helper());
    assert!(encoder.with_helper());
}

#[test]
fn a_stream_dropped_with_input_waiting_ends_its_helper() {
    let pcm = signal(960 * 6, 2, 11);
    let mut encoder = Encoder::for_iamf(Profile::Stereo, 128_000, 960).unwrap();
    assert!(encoder.with_helper());
    for unit in pcm.chunks_exact(1920) {
        encoder.push(unit).unwrap();
    }
    encoder.take().unwrap();
    drop(encoder);
}
