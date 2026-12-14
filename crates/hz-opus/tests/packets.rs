//! Packet fingerprints from the floating-point libopus 1.6.1 reference.
//! Scalar packet bytes are pinned. The x86 backend uses hardware reciprocal
//! estimates, so check its bytes against libopus on the same host instead
//! (scripts/opus-packets.sh, native_audio_matches_libopus, kind 1).
//! Both backends must match the lengths and final ranges of these packets.
use hz_opus::{Encoder, Profile};

#[test]
fn continuous_noise_with_changing_frame_duration() {
    let expected: [[(usize, u32, u64); 4]; 3] = [
        [
            (3, 0x01000000, 0x4189d61b7b9ecc5a),
            (92, 0x037efc00, 0x8c7327c317708461),
            (115, 0x180a3d00, 0x1622135fcdb6c1a0),
            (225, 0x017c9200, 0x0d0ad7ad0f632a33),
        ],
        [
            (3, 0x01000000, 0x1d83321b66d3c1ae),
            (185, 0x6aa07000, 0x6de615478f5bf664),
            (226, 0x10eea000, 0x7253a3b5dfd6fbd1),
            (451, 0x73dd9000, 0xf96ed258407148a7),
        ],
        [
            (3, 0x01000000, 0x2ee6b61ae0c8e8fa),
            (18, 0x0ac3bb00, 0x2e898107b483e9cf),
            (32, 0x11972500, 0x6c9d5e0f8f5ef29e),
            (68, 0x00923259, 0x04bfad841450e1fe),
        ],
    ];
    for (profile, packets) in [Profile::Mono, Profile::Stereo, Profile::Lfe]
        .into_iter()
        .zip(expected)
    {
        let mut encoder = Encoder::new(profile);
        let mut seed = 17u32;
        for (frame, expected) in [120, 240, 480, 960].into_iter().zip(packets) {
            let pcm: Vec<_> = (0..frame * profile.channels())
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 as f32) * 2.3283064e-10
                })
                .collect();
            let packet = encoder.encode(&pcm).unwrap();
            let (len, range, fingerprint) = expected;
            assert_eq!(packet.len(), len, "{profile:?} frame {frame}");
            if cfg!(feature = "scalar") || !cfg!(target_arch = "x86_64") {
                let hash = packet.iter().fold(0xcbf29ce484222325u64, |h, &b| {
                    (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
                });
                assert_eq!(hash, fingerprint, "{profile:?} frame {frame}");
            }
            assert_eq!(encoder.final_range(), range, "{profile:?} frame {frame}");
        }
    }
}

/// FNV-1a over 32 successive 10 ms packets, each followed by its
/// OPUS_GET_FINAL_RANGE as four little-endian bytes. Seed as above.
#[test]
fn low_rate_iamf_packets() {
    use Profile::{Lfe, Mono, Stereo};
    for (profile, rate, expected) in [
        (Lfe, 12_000, 0xe28198ba5d85db48),
        (Mono, 12_500, 0xf618ba0b8cce8cd0),
        (Stereo, 12_000, 0x028e33e201efbe35),
        (Stereo, 19_999, 0x843272d812671a61),
        (Stereo, 21_000, 0xc4070d238a92ab3c),
    ] {
        let mut encoder = Encoder::for_iamf(profile, rate, 480).unwrap();
        let mut seed = 17u32;
        let mut hash = 0xcbf29ce484222325u64;
        let mut pcm = vec![0.0; 480 * profile.channels()];
        for _ in 0..32 {
            for sample in &mut pcm {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *sample = (seed as i32 as f32) * 2.3283064e-10;
            }
            let packet = encoder.encode(&pcm).unwrap();
            assert_eq!(packet[0] & 0x80 == 0, rate < 13_000);
            for &byte in packet {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
            for byte in encoder.final_range().to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        // Only CELT uses host-dependent reciprocal estimates here.
        if rate < 13_000 || cfg!(feature = "scalar") || !cfg!(target_arch = "x86_64") {
            assert_eq!(hash, expected, "{profile:?} at {rate} bit/s");
        }
    }
}
