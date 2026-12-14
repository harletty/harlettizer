//! Optional libopus reference for differential tests.
use super::{SAMPLE_RATE, Settings, is_frame_size};
use std::ffi::{CStr, c_char, c_int};
use std::fmt;

/// An Opus packet's most samples a channel: 60 ms.
const MAX_FRAME: usize = 2880;

/// The largest packet libopus will write, per its own documentation's
/// recommendation for a buffer.
const MAX_PACKET: usize = 4000;

// The subset of `opus_defines.h` this uses.
const OPUS_OK: c_int = 0;
const OPUS_APPLICATION_AUDIO: c_int = 2049;
const OPUS_SET_BITRATE_REQUEST: c_int = 4002;
const OPUS_SET_MAX_BANDWIDTH_REQUEST: c_int = 4004;
const OPUS_SET_VBR_REQUEST: c_int = 4006;
const OPUS_SET_COMPLEXITY_REQUEST: c_int = 4010;
const OPUS_SET_SIGNAL_REQUEST: c_int = 4024;
const OPUS_GET_LOOKAHEAD_REQUEST: c_int = 4027;
const OPUS_SET_LSB_DEPTH_REQUEST: c_int = 4036;
const OPUS_SIGNAL_MUSIC: c_int = 3002;
const OPUS_BANDWIDTH_NARROWBAND: c_int = 1101;

#[repr(C)]
struct OpusEncoder {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn opus_encoder_create(
        fs: i32,
        channels: c_int,
        application: c_int,
        error: *mut c_int,
    ) -> *mut OpusEncoder;
    fn opus_encode_float(
        st: *mut OpusEncoder,
        pcm: *const f32,
        frame_size: c_int,
        data: *mut u8,
        max_data_bytes: i32,
    ) -> i32;
    fn opus_encoder_ctl(st: *mut OpusEncoder, request: c_int, ...) -> c_int;
    fn opus_encoder_destroy(st: *mut OpusEncoder);
    fn opus_strerror(error: c_int) -> *const c_char;
}

/// What libopus refused, in its own words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusError {
    pub what: &'static str,
    pub message: String,
}

impl fmt::Display for OpusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "libopus: {}: {}", self.what, self.message)
    }
}

impl std::error::Error for OpusError {}

fn check(what: &'static str, code: c_int) -> Result<c_int, OpusError> {
    if code >= OPUS_OK {
        return Ok(code);
    }
    // SAFETY: `opus_strerror` returns a pointer to a static, nul-terminated
    // string for any code, known or not.
    let message = unsafe { CStr::from_ptr(opus_strerror(code)) }
        .to_string_lossy()
        .into_owned();
    Err(OpusError { what, message })
}

/// One substream encoded by libopus.
///
/// Stateful, unlike the lossless ones: a packet depends on the samples
/// before it, so each substream has an encoder of its own for the length of
/// the sequence.
pub struct Encoder {
    raw: *mut OpusEncoder,
    channels: usize,
    lookahead: usize,
    packet: Vec<u8>,
}

// SAFETY: an `OpusEncoder` is a plain heap block owned by this value alone;
// libopus keeps no global or thread-local state tied to it.
unsafe impl Send for Encoder {}

impl Encoder {
    pub fn new(settings: Settings) -> Result<Self, OpusError> {
        assert!(
            matches!(settings.channels, 1 | 2),
            "an IAMF Opus substream is mono or stereo"
        );
        let mut error = 0;
        // SAFETY: the arguments are plain integers and a valid out-pointer.
        let raw = unsafe {
            opus_encoder_create(
                SAMPLE_RATE as i32,
                settings.channels as c_int,
                OPUS_APPLICATION_AUDIO,
                &mut error,
            )
        };
        check("creating an encoder", error)?;
        if raw.is_null() {
            return Err(OpusError {
                what: "creating an encoder",
                message: "no encoder returned".into(),
            });
        }
        let mut encoder = Self {
            raw,
            channels: settings.channels,
            lookahead: 0,
            packet: vec![0; MAX_PACKET],
        };
        let bitrate = settings.bitrate.min(i32::MAX as u32) as c_int;
        encoder.set("setting the bitrate", OPUS_SET_BITRATE_REQUEST, bitrate)?;
        // VBR with libopus’s default constraint.
        encoder.set("setting VBR", OPUS_SET_VBR_REQUEST, 1)?;
        encoder.set("setting the complexity", OPUS_SET_COMPLEXITY_REQUEST, 10)?;
        encoder.set(
            "setting the signal",
            OPUS_SET_SIGNAL_REQUEST,
            OPUS_SIGNAL_MUSIC,
        )?;
        // The samples arrive from a 24-bit bed.
        encoder.set("setting the depth", OPUS_SET_LSB_DEPTH_REQUEST, 24)?;
        if settings.lfe {
            encoder.set(
                "limiting the band",
                OPUS_SET_MAX_BANDWIDTH_REQUEST,
                OPUS_BANDWIDTH_NARROWBAND,
            )?;
        }
        let mut lookahead: c_int = 0;
        // SAFETY: GET_LOOKAHEAD takes one `opus_int32 *`, which this is.
        let code = unsafe {
            opus_encoder_ctl(
                encoder.raw,
                OPUS_GET_LOOKAHEAD_REQUEST,
                &mut lookahead as *mut c_int,
            )
        };
        check("reading the lookahead", code)?;
        encoder.lookahead = lookahead as usize;
        Ok(encoder)
    }

    fn set(&mut self, what: &'static str, request: c_int, value: c_int) -> Result<(), OpusError> {
        // SAFETY: every SET request used here takes one `opus_int32` by value.
        let code = unsafe { opus_encoder_ctl(self.raw, request, value) };
        check(what, code).map(|_| ())
    }

    /// Samples a channel the decoder's output lags the input by: the
    /// pre-skip.
    pub fn lookahead(&self) -> usize {
        self.lookahead
    }

    /// Code one frame of interleaved samples, full scale ±1. The packet is
    /// the encoder's until the next call.
    pub fn encode(&mut self, interleaved: &[f32]) -> Result<&[u8], OpusError> {
        let frame = interleaved.len() / self.channels;
        assert_eq!(
            frame * self.channels,
            interleaved.len(),
            "whole frames only"
        );
        assert!(
            is_frame_size(frame) && frame <= MAX_FRAME,
            "{frame} samples is not an Opus frame"
        );
        // SAFETY: `interleaved` holds `frame` frames of `channels` samples,
        // and `packet` is `MAX_PACKET` writable bytes, as the call is told.
        let written = unsafe {
            opus_encode_float(
                self.raw,
                interleaved.as_ptr(),
                frame as c_int,
                self.packet.as_mut_ptr(),
                MAX_PACKET as i32,
            )
        };
        let written = check("encoding a frame", written)? as usize;
        Ok(&self.packet[..written])
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: `raw` came from `opus_encoder_create` and is freed once.
        unsafe { opus_encoder_destroy(self.raw) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opus::StreamEncoder;
    #[test]
    #[ignore = "requires the matching libopus 1.6.1 build (scripts/opus-packets.sh)"]
    fn native_audio_matches_libopus() {
        use hz_opus::Profile::{Lfe, Mono, Stereo};
        let mut bad = 0;
        let mut packets = 0;
        for rate in [
            12_000u32, 13_000, 16_000, 24_000, 32_000, 44_000, 48_000, 64_000, 80_000, 96_000,
            112_000, 128_000, 160_000, 192_000, 255_000, 512_000, 750_000,
        ] {
            for (profile, bitrate, lfe) in [
                (Mono, rate, false),
                (Stereo, 2 * rate, false),
                (Lfe, (rate / 4).max(12_000), true),
            ] {
                let channels = profile.channels();
                let durations = [120, 240, 480, 960, 1920, 2880];
                for duration in durations.into_iter().chain([0]) {
                    if rate != 96_000 && duration < 480 {
                        continue;
                    }
                    for kind in 0..12 {
                        let mut reference = Encoder::new(Settings {
                            channels,
                            bitrate,
                            lfe,
                        })
                        .unwrap();
                        let mut native = if duration < 480 {
                            hz_opus::Encoder::new(profile)
                        } else {
                            hz_opus::Encoder::for_iamf(profile, bitrate, duration).unwrap()
                        };
                        let mut seed = 17u32;
                        assert_eq!(native.lookahead(), reference.lookahead());
                        let mut errors = 0;
                        let mut time = 0;
                        for index in 0..80 {
                            let frame = if duration == 0 {
                                durations[index % 6]
                            } else {
                                duration
                            };
                            let pcm: Vec<f32> = (0..frame * channels)
                                .map(|p| {
                                    let t = time + p / channels;
                                    let c = p % channels;
                                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                                    let noise = (seed as i32 as f32) * 2.3283064e-10;
                                    let wave = (t as f64
                                        * (if lfe {
                                            0.008
                                        } else {
                                            0.0576 + c as f64 * 0.014
                                        }))
                                    .sin() as f32;
                                    match kind {
                                        0 => wave * 0.6,
                                        1 => noise,
                                        2 => {
                                            if t % 997 == c {
                                                0.8
                                            } else {
                                                0.
                                            }
                                        }
                                        3 => {
                                            if (5..15).contains(&index) {
                                                wave * 0.4 + noise * 0.3
                                            } else {
                                                0.
                                            }
                                        }
                                        4 => ((t % 113) as f32 / 113. - 0.5) * 0.63,
                                        5 => wave * 0.000001,
                                        6 => {
                                            if c == 0 {
                                                wave
                                            } else {
                                                0.
                                            }
                                        }
                                        7 => {
                                            if c == 0 {
                                                ((t % 123) as f32 - 61.) * 0.01
                                            } else {
                                                (61. - (t % 123) as f32) * 0.01
                                            }
                                        }
                                        8 => match index % 16 {
                                            0..=3 => 0.,
                                            4..=6 => noise * 0.5,
                                            7..=10 => wave * 0.7,
                                            _ => wave * 0.2 + noise * 0.03,
                                        },
                                        // A shared sweep with a decorrelated attack and decay.
                                        9 => {
                                            let u = (t % 8192) as f64;
                                            let sweep = (0.017 * u + 0.00012 * u * u).sin() as f32;
                                            let attack = (1. - (t % 4096) as f32 / 4096.).powi(8);
                                            0.35 * sweep + attack * (0.1 * wave + noise)
                                        }
                                        // Exercise the 24-bit silence threshold.
                                        10 => wave * if index % 8 < 4 { 4e-8 } else { 1.2e-7 },
                                        _ => {
                                            if (t / 511) % 2 == 0 {
                                                0.45
                                            } else {
                                                -0.45
                                            }
                                        }
                                    }
                                })
                                .collect();
                            time += frame;
                            packets += 1;
                            let actual = native.encode(&pcm).unwrap();
                            let expected = reference.encode(&pcm).unwrap();
                            assert_eq!(expected[0] & 0x80 == 0, frame == 480 && bitrate < 13_000);
                            let diff = actual != expected;
                            let offset = actual
                                .iter()
                                .zip(expected)
                                .position(|(a, b)| a != b)
                                .unwrap_or(actual.len().min(expected.len()));
                            let range = reference_range(&reference);
                            if diff || native.final_range() != range {
                                if errors == 0 {
                                    eprintln!(
                                        "{profile:?} rate={rate} frame={frame} kind={kind} index={index} offset={offset} range={range} rust={} bytes={diff}",
                                        native.final_range()
                                    );
                                }
                                errors += 1;
                            }
                        }
                        bad += errors;
                    }
                }
            }
        }
        assert_eq!(packets, 204_480);
        assert_eq!(bad, 0);
    }
    #[test]
    #[ignore = "requires the matching libopus 1.6.1 build (scripts/opus-packets.sh)"]
    fn native_silk_matches_libopus() {
        for rate in [12_000u32, 12_250, 12_500, 12_750, 12_999] {
            for profile in [
                hz_opus::Profile::Mono,
                hz_opus::Profile::Lfe,
                hz_opus::Profile::Stereo,
            ] {
                let channels = profile.channels();
                for kind in 0..6 {
                    let mut reference = Encoder::new(Settings {
                        channels,
                        bitrate: rate,
                        lfe: matches!(profile, hz_opus::Profile::Lfe),
                    })
                    .unwrap();
                    let mut enc = hz_opus::Encoder::for_iamf(profile, rate, 480).unwrap();
                    let mut seed = rate + 3;
                    let mut pcm = vec![0.; 480 * channels];
                    let mut phase = 0f64;
                    for k in 0..1000 {
                        for (p, sample) in pcm.iter_mut().enumerate() {
                            let t = (k * 480 + p / channels) as f64;
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            let noise = seed as i32 as f32 * 4.656613e-10;
                            phase += (0.026 + 0.023 * (t * 0.00007).sin()) / channels as f64;
                            *sample = match kind {
                                0 => noise * 0.9,
                                1 => {
                                    (phase.sin() * 0.43
                                        + (phase * 2.).sin() * 0.1
                                        + (phase * 3.1).cos() * 0.1)
                                        as f32
                                }
                                2 => {
                                    (noise * 0.2 + phase.sin() as f32 * 0.7)
                                        * (t * 0.0005).sin() as f32
                                }
                                3 => {
                                    if k % 43 < 20 {
                                        0.
                                    } else {
                                        noise * 0.00001
                                    }
                                }
                                4 => {
                                    if p % 71 == 0 {
                                        0.8 * noise
                                    } else {
                                        0.
                                    }
                                }
                                _ => {
                                    ((phase.sin() * 1.5).clamp(-1., 1.) as f32) * (k % 31) as f32
                                        / 31.
                                }
                            };
                        }
                        let x = enc.encode(&pcm).unwrap();
                        let y = reference.encode(&pcm).unwrap();
                        assert_eq!(x, y, "{profile:?} {rate} kind={kind} k={k}");
                        assert_eq!(enc.final_range(), reference_range(&reference));
                    }
                }
            }
        }
    }

    /// Sweep every whole CLI bitrate in the native range, including
    /// allocations that are not whole bytes per CELT frame.
    #[test]
    #[ignore = "requires the matching libopus 1.6.1 build (scripts/opus-packets.sh)"]
    fn native_bitrate_sweep() {
        use hz_opus::Profile::{Lfe, Mono, Stereo};
        let mut packets = 0;
        for kbps in 0u32..=750 {
            let rate = kbps * 1000;
            for (profile, bitrate, lfe) in [
                (Mono, rate.max(12_000), false),
                (Stereo, (rate * 2).max(12_000), false),
                (Lfe, (rate / 4).max(12_000), true),
            ] {
                let channels = profile.channels();
                for frame in [480, 960, 1920, 2880] {
                    let native = hz_opus::Encoder::for_iamf(profile, bitrate, frame);
                    let mut native = native.unwrap();
                    let mut reference = Encoder::new(Settings {
                        channels,
                        bitrate,
                        lfe,
                    })
                    .unwrap();
                    let mut seed = 17u32;
                    let mut pcm = vec![0.0; channels * frame];
                    for index in 0..8 {
                        for sample in &mut pcm {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            *sample = if index == 0 {
                                0.
                            } else {
                                (seed as i32 as f32) * 2.3283064e-10
                            };
                        }
                        let actual = native.encode(&pcm).unwrap();
                        let expected = reference.encode(&pcm).unwrap();
                        assert!(
                            actual == expected
                                && native.final_range() == reference_range(&reference),
                            "{kbps} kbit/s, {profile:?}, frame {frame}, packet {index}"
                        );
                        packets += 1;
                    }
                }
            }
        }
        assert_eq!(packets, 751 * 3 * 4 * 8);
    }

    fn reference_range(reference: &Encoder) -> u32 {
        const OPUS_GET_FINAL_RANGE_REQUEST: c_int = 4031;
        let mut range = 0u32;
        // SAFETY: GET_FINAL_RANGE expects a writable opus_uint32 pointer.
        let code = unsafe {
            opus_encoder_ctl(
                reference.raw,
                OPUS_GET_FINAL_RANGE_REQUEST,
                &mut range as *mut u32,
            )
        };
        check("reading the final range", code).unwrap();
        range
    }

    #[test]
    fn native_zero_streams_match_libopus() {
        use hz_opus::Profile::{Lfe, Mono, Stereo};

        for (profile, bitrate, lfe) in [
            (Mono, 96_000, false),
            (Stereo, 192_000, false),
            (Lfe, 24_000, true),
        ] {
            let channels = profile.channels();
            for frame in [120, 240, 480, 960, 1920, 2880] {
                let mut reference = Encoder::new(Settings {
                    channels,
                    bitrate,
                    lfe,
                })
                .unwrap();
                let mut native = hz_opus::Encoder::new(profile);
                assert_eq!(native.lookahead(), reference.lookahead());
                let pcm = vec![0.0; frame * channels];
                for index in 0..8 {
                    let actual = native.encode(&pcm).unwrap();
                    let expected = reference.encode(&pcm).unwrap();
                    assert_eq!(
                        actual, expected,
                        "{profile:?}, frame {frame}, packet {index}"
                    );
                    let range = reference_range(&reference);
                    assert_eq!(
                        native.final_range(),
                        range,
                        "{profile:?}, frame {frame}, packet {index}"
                    );
                }
            }
        }
    }

    /// Decode native packets with libopus to check framing, pre-skip and
    /// alignment independently of the Rust encoder.
    struct Decoder {
        raw: *mut std::ffi::c_void,
        channels: usize,
    }

    unsafe extern "C" {
        fn opus_decoder_create(
            fs: i32,
            channels: c_int,
            error: *mut c_int,
        ) -> *mut std::ffi::c_void;
        fn opus_decode_float(
            st: *mut std::ffi::c_void,
            data: *const u8,
            len: i32,
            pcm: *mut f32,
            frame_size: c_int,
            decode_fec: c_int,
        ) -> c_int;
        fn opus_decoder_destroy(st: *mut std::ffi::c_void);
    }

    impl Decoder {
        fn new(channels: usize) -> Self {
            let mut error = 0;
            // SAFETY: plain integers and a valid out-pointer.
            let raw = unsafe { opus_decoder_create(48_000, channels as c_int, &mut error) };
            assert!(error == OPUS_OK && !raw.is_null());
            Self { raw, channels }
        }

        fn decode(&mut self, packet: &[u8], out: &mut [f32]) -> usize {
            // SAFETY: `out` holds `MAX_FRAME` frames of `channels` samples.
            let n = unsafe {
                opus_decode_float(
                    self.raw,
                    packet.as_ptr(),
                    packet.len() as i32,
                    out.as_mut_ptr(),
                    (out.len() / self.channels) as c_int,
                    0,
                )
            };
            assert!(n > 0, "decode failed: {n}");
            n as usize
        }
    }

    impl Drop for Decoder {
        fn drop(&mut self) {
            // SAFETY: created once, destroyed once.
            unsafe { opus_decoder_destroy(self.raw) };
        }
    }

    fn tone(frames: usize, channels: usize, period: f64) -> Vec<f32> {
        (0..frames * channels)
            .map(|i| {
                let t = (i / channels) as f64;
                let p = period * (1.0 + 0.5 * (i % channels) as f64);
                (0.5 * (std::f64::consts::TAU * t / p).sin()) as f32
            })
            .collect()
    }

    /// What an independent decoder hands back, the pre-skip removed, lines
    /// up with what went in — sample for sample, not just in level.
    #[test]
    fn a_tone_comes_back_aligned_after_the_pre_skip() {
        for channels in [1, 2] {
            let mut encoder = StreamEncoder::new(
                Settings {
                    channels,
                    bitrate: 96_000 * channels as u32,
                    lfe: false,
                },
                960,
            )
            .unwrap();
            let pre_skip = encoder.lookahead();
            assert!(pre_skip > 0 && pre_skip < 960, "{pre_skip}");
            let frames = 960 * 50;
            let input = tone(frames, channels, 97.0);
            let mut decoder = Decoder::new(channels);
            let mut decoded = Vec::new();
            let mut pcm = vec![0f32; MAX_FRAME * 2];
            for chunk in input.chunks(960 * channels) {
                let packet = encoder.encode(chunk).unwrap().to_vec();
                let n = decoder.decode(&packet, &mut pcm);
                decoded.extend_from_slice(&pcm[..n * channels]);
            }
            let aligned = &decoded[pre_skip * channels..];
            // Skip the first frames, where the codec is still converging.
            let start = 960 * 5 * channels;
            let end = aligned.len().min(input.len());
            let (mut signal, mut error) = (0.0f64, 0.0f64);
            for (a, b) in aligned[start..end].iter().zip(&input[start..end]) {
                signal += f64::from(*b).powi(2);
                error += f64::from(a - b).powi(2);
            }
            let snr = 10.0 * (signal / error).log10();
            assert!(snr > 20.0, "{channels} channels: {snr:.1} dB");
        }
    }
}
