//! Packet fingerprints from the floating-point libopus 1.6.1 reference.
//! Keep the CPU-sensitive mono seed 17 in the same-host libopus comparison
//! (native_audio_matches_libopus, changing durations, kind 1). The fixed
//! mono vector here uses seed 13 and checks every packet byte by hash.
//! scripts/opus-packets.sh compares all bytes on longer streams.
use hz_opus::{Encoder, Profile};

#[test]
fn continuous_noise_with_changing_frame_duration() {
    let expected: [[(usize, u32, u64); 4]; 3] = [
        [
            (3, 0x01000000, 0x4189d61b7b9ecc5a),
            (92, 0x05173400, 0xded90e243f6ce907),
            (116, 0x129b1c00, 0x8c38cd1e7242b029),
            (225, 0x1a915800, 0xc1a4b518d99f3d8d),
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
        let mut seed: u32 = if matches!(profile, Profile::Mono) {
            13
        } else {
            17
        };
        for (frame, expected) in [120, 240, 480, 960].into_iter().zip(packets) {
            let pcm: Vec<_> = (0..frame * profile.channels())
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 as f32) * 2.3283064e-10
                })
                .collect();
            let packet = encoder.encode(&pcm).unwrap();
            let hash = packet.iter().fold(0xcbf29ce484222325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
            assert_eq!(
                (packet.len(), encoder.final_range(), hash),
                expected,
                "{profile:?} frame {frame}"
            );
        }
    }
}
