use hz_opus::{Encoder, Error, Profile, bands, input::Preemphasis, mdct, range::RangeEncoder};

#[test]
fn invalid_input_does_not_change_encoder_state() {
    let mut enc = Encoder::new(Profile::Stereo);
    for n in [0, 120, 241, 1921, 5762] {
        assert_eq!(enc.encode(&vec![0.; n]), Err(Error::InvalidFrame));
    }
    let mut pcm = [0.; 1920];
    for x in [2.1, -3., f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
        pcm[1919] = x;
        assert_eq!(enc.encode(&pcm), Err(Error::InvalidSample));
        assert_eq!(enc.final_range(), 0);
    }
    pcm[1919] = -0.;
    assert_eq!(enc.encode(&pcm).unwrap(), [0xfc, 0xff, 0xfe]);
    assert_eq!(enc.final_range(), 1 << 24);
    let mut other = Encoder::new(Profile::Stereo);
    other.encode(&pcm).unwrap();
    pcm[0] = 0.5;
    pcm[1] = -0.5;
    let packet = enc.encode(&pcm).unwrap();
    assert!(packet.len() > 3);
    assert_eq!(packet, other.encode(&pcm).unwrap());
    assert_eq!(enc.final_range(), other.final_range());
}

#[test]
fn invalid_symbols_and_buffers() {
    let mut buf = [0xff; 1];
    let mut enc = RangeEncoder::new(&mut buf);
    for result in [
        enc.interval(0, 0, 0),
        enc.interval(2, 1, 3),
        enc.interval(0, 3, 2),
        enc.bit(true, 0),
        enc.bit(true, 32),
        enc.icdf(2, &[1u8, 0], 8),
        enc.icdf(1, &[3u8, 4], 8),
        enc.icdf(0, &[0u8], 32),
        enc.uint(1, 1),
        enc.uint(3, 3),
        enc.bits(0, 0),
        enc.bits(8, 3),
        enc.bits(0, 26),
        enc.patch(1, 1),
    ] {
        assert_eq!(result, Err(Error::InvalidSymbol));
    }
    assert_eq!(enc.tell(), 1);
    enc.bit(true, 15).unwrap();
    assert_eq!(enc.finish(), Err(Error::NoSpace));
    let mut enc = RangeEncoder::new(&mut buf);
    enc.bits(255, 8).unwrap();
    assert_eq!(enc.shrink(0), Err(Error::NoSpace));
    assert_eq!(enc.bits(0, 8), Err(Error::NoSpace));
}

#[test]
fn range_and_raw_tail_share_last_byte() {
    let mut buf = [0xa5; 8];
    let mut enc = RangeEncoder::new(&mut buf);
    enc.uint(5, 8).unwrap();
    enc.bits(19, 5).unwrap();
    enc.shrink(1).unwrap();
    assert_eq!(enc.finish().unwrap(), [0xb3]);
    let mut enc = RangeEncoder::new(&mut buf[..1]);
    enc.uint(5, 8).unwrap();
    enc.bits(19, 6).unwrap();
    assert_eq!(enc.finish(), Err(Error::NoSpace));
}

#[test]
fn invalid_transform_layouts_leave_output_alone() {
    let mut x = [1.; 120];
    let mut pre = Preemphasis::default();
    assert_eq!(
        pre.process(&[0.; 240], 2, 2, &mut x),
        Err(Error::InvalidFrame)
    );
    assert_eq!(
        mdct::forward(&[0.; 239], &mut x, true),
        Err(Error::InvalidFrame)
    );
    assert_eq!(
        mdct::forward(&[0.; 239], &mut x[..119], false),
        Err(Error::InvalidFrame)
    );
    assert_eq!(
        bands::normalise(&[0.; 119], &mut x),
        Err(Error::InvalidFrame)
    );
    assert_eq!(x, [1.; 120]);
}

#[test]
fn reject_oversized_codebooks() {
    let mut buf = [0; 8];
    let mut enc = RangeEncoder::new(&mut buf);
    for y in [&[0, 0][..], &[i32::MIN, 0], &[1], &[1; 64], &[1; 177]] {
        assert_eq!(enc.pulses(y), Err(Error::InvalidSymbol));
    }
    assert_eq!(enc.tell(), 1);
    assert_eq!(
        hz_opus::pvq::search(&[1., 2.], 129, &mut [0; 2]),
        Err(Error::InvalidSymbol)
    );
}

#[test]
fn iamf_mode_boundaries_and_fixed_frame_size() {
    use Profile::{Lfe, Mono, Stereo};

    for (profile, short_min, long_min, max) in [
        (Mono, 47_001, 44_001, 192_000),
        (Stereo, 93_001, 88_001, 384_000),
        (Lfe, 13_000, 12_000, 48_000),
    ] {
        for (frame, min) in [(480, short_min), (960, long_min)] {
            assert!(Encoder::for_iamf(profile, min - 1, frame).is_none());
            assert!(Encoder::for_iamf(profile, max + 1, frame).is_none());
            assert!(Encoder::for_iamf(profile, max, frame).is_some());
            let mut enc = Encoder::for_iamf(profile, min, frame).unwrap();
            assert_eq!(
                enc.encode(&vec![0.; 1920 * profile.channels()]),
                Err(Error::InvalidFrame)
            );
            assert_eq!(enc.final_range(), 0);
            enc.encode(&vec![0.; frame * profile.channels()]).unwrap();
        }
        assert!(Encoder::for_iamf(profile, max, 240).is_none());
    }
}

#[test]
fn patch_deferred_leading_ones_matches_direct_encoding() {
    fn encode(count: usize, n: u32, value: u8, patch: bool, suffix: bool) -> [u8; 16] {
        let mut buf = [0; 16];
        let mut enc = RangeEncoder::new(&mut buf);
        for i in 0..count {
            let bit = patch || i >= n as usize || value & (1 << (n as usize - 1 - i)) != 0;
            enc.bit(bit, 1).unwrap();
        }
        if patch {
            enc.patch(value, n).unwrap();
        }
        if suffix {
            enc.uint(7, 17).unwrap();
            enc.bit(true, 3).unwrap();
            enc.bits(5, 3).unwrap();
        }
        enc.finish().unwrap();
        buf
    }

    assert_eq!(&encode(9, 1, 0, true, false)[..2], &[0x7f, 0x80]);
    for count in [8, 9, 15, 16, 17, 24, 63, 64] {
        for n in 1..=8 {
            for value in 0..=u8::MAX >> (8 - n) {
                for suffix in [false, true] {
                    assert_eq!(
                        encode(count, n, value, true, suffix),
                        encode(count, n, value, false, suffix),
                        "{count} flags, patch {n} bits with {value}, suffix={suffix}"
                    );
                }
            }
        }
    }
}
