//! Opus packets for IAMF substreams (IAMF §3.11.1).
//!
//! The writer selects the encoder once per substream. The libopus wrapper
//! also provides an independent reference for packet comparisons.
//!
//! IAMF's constraints are few. Each audio frame is one Opus packet of one or
//! two channels at 48 kHz; the codec config is the Ogg Opus identification
//! header without its magic, big-endian, with two channels, no output gain
//! and mapping family 0; and the pre-skip — the encoder's lookahead — is the
//! number of samples every substream trims off its start.

#[cfg(feature = "libopus")]
mod libopus;
#[cfg(feature = "libopus")]
pub use libopus::{Encoder, OpusError};

/// The rate Opus runs at, and the rate IAMF counts its samples in.
pub const SAMPLE_RATE: u32 = 48_000;

/// How a substream is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    pub channels: usize,
    /// Bits a second for the whole substream.
    pub bitrate: u32,
    /// An LFE: band-limited to the narrowest band, which is all it carries.
    pub lfe: bool,
}

/// Keep the same backend throughout the stream, including its delay flush.
/// Each encoder owns prediction state and a packet buffer.
pub(crate) enum StreamEncoder {
    Native(Box<hz_opus::Encoder>),
    #[cfg(feature = "libopus")]
    Libopus(Encoder),
}

impl StreamEncoder {
    pub(crate) fn new(settings: Settings, frame: usize) -> Result<Self, crate::Error> {
        use hz_opus::Profile;
        let profile = match (settings.channels, settings.lfe) {
            (1, false) => Some(Profile::Mono),
            (2, false) => Some(Profile::Stereo),
            (1, true) => Some(Profile::Lfe),
            _ => None,
        };
        if let Some(encoder) =
            profile.and_then(|p| hz_opus::Encoder::for_iamf(p, settings.bitrate, frame))
        {
            return Ok(Self::Native(Box::new(encoder)));
        }
        #[cfg(feature = "libopus")]
        {
            Ok(Self::Libopus(Encoder::new(settings)?))
        }
        #[cfg(not(feature = "libopus"))]
        {
            let stream = if settings.lfe {
                "LFE"
            } else if settings.channels == 2 {
                "stereo"
            } else {
                "mono"
            };
            Err(crate::Error::Unsupported(format!(
                "native Opus cannot encode the {stream} substream at {} bit/s with {frame}-sample frames. Use 96 kbit/s per channel or build with `--features libopus`",
                settings.bitrate
            )))
        }
    }

    pub(crate) fn lookahead(&self) -> usize {
        match self {
            Self::Native(e) => e.lookahead(),
            #[cfg(feature = "libopus")]
            Self::Libopus(e) => e.lookahead(),
        }
    }

    pub(crate) fn encode(&mut self, pcm: &[f32]) -> std::io::Result<&[u8]> {
        match self {
            Self::Native(e) => e.encode(pcm).map_err(std::io::Error::other),
            #[cfg(feature = "libopus")]
            Self::Libopus(e) => e.encode(pcm).map_err(std::io::Error::other),
        }
    }
}

/// Whether `samples` at 48 kHz is a duration an Opus packet can have: 2.5,
/// 5, 10, 20, 40 or 60 ms.
pub fn is_frame_size(samples: usize) -> bool {
    matches!(samples, 120 | 240 | 480 | 960 | 1920 | 2880)
}

/// The codec config's `decoder_config`: the identification header of RFC
/// 7845 without its magic, every field big-endian (IAMF §3.11.1).
pub fn decoder_config(pre_skip: u16, input_sample_rate: u32) -> [u8; 11] {
    let mut out = [0u8; 11];
    out[0] = 1; // version
    out[1] = 2; // output channel count, which IAMF fixes at two
    out[2..4].copy_from_slice(&pre_skip.to_be_bytes());
    out[4..8].copy_from_slice(&input_sample_rate.to_be_bytes());
    // Output gain nought, mapping family nought.
    out
}

/// `audio_roll_distance` for Opus frames of `frame` samples: enough frames
/// back to cover the 80 ms a decoder needs to converge, negated (IAMF
/// §3.5).
pub fn roll_distance(frame: usize) -> i16 {
    -(3840usize.div_ceil(frame) as i16)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_header_is_the_id_header_big_endian() {
        assert_eq!(
            decoder_config(312, 48_000),
            [1, 2, 0x01, 0x38, 0, 0, 0xbb, 0x80, 0, 0, 0]
        );
        assert_eq!(roll_distance(960), -4);
        assert_eq!(roll_distance(2880), -2);
    }
}
