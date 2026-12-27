//! Overwrite a TrueHD stream's protection fields and change nothing else.
//!
//! ```text
//! cargo xtask thd-protection reference.thd --out changed.thd
//! ```
//!
//! A receiver that shows an immersive stream and plays silence may be checking
//! the field that closes each Evolution frame, or may be stopped by anything
//! else a software decoder lets through. This tells the two apart: take a
//! stream the receiver plays, put in its fields the constant this project's
//! encoder writes when it has no key, and play it again. The audio, the object
//! metadata and the timing are the same bytes, so a difference is the field's.
//!
//! No key is read or needed: the fields are overwritten, never computed.

use hz_core::{Error, Result};
use hz_meta::emdf::PROTECTION_BYTE;
use hz_mlp::reader;
use std::path::PathBuf;

pub struct Options {
    pub input: PathBuf,
    pub out: PathBuf,
}

/// What [`overwrite`] went through.
#[derive(Debug, Default, PartialEq, Eq)]
struct Summary {
    units: usize,
    /// Access units whose Evolution frame has a protection field.
    fields: usize,
    /// How many of those did not already hold the constant.
    changed: usize,
}

pub fn run(options: Options) -> Result<()> {
    let Options { input, out } = options;
    let mut stream = std::fs::read(&input).map_err(|e| Error::io(&input, e))?;
    // The input is what the result is compared with on the receiver.
    if let (Ok(from), Ok(to)) = (input.canonicalize(), out.canonicalize())
        && from == to
    {
        return Err(Error::unsupported(
            &out,
            "the output is the input: writing it would replace what it is compared with",
        ));
    }

    let summary = overwrite(&mut stream).map_err(|why| Error::malformed(&input, why))?;
    if summary.changed == 0 {
        return Err(Error::unsupported(
            &input,
            if summary.fields == 0 {
                "no access unit carries a protection field, so there is nothing to change"
            } else {
                "every protection field already holds the constant, so there is nothing to change"
            },
        ));
    }
    std::fs::write(&out, &stream).map_err(|e| Error::io(&out, e))?;

    println!("{}", input.display());
    println!("  units        {}", summary.units);
    println!(
        "  protection   {} of {} fields changed, all now {PROTECTION_BYTE:#04x}",
        summary.changed, summary.fields
    );
    println!("  wrote        {}", out.display());
    Ok(())
}

/// Put [`PROTECTION_BYTE`] in every protection field of `stream`, and restate
/// the parity byte of each block that holds one.
///
/// Anything that does not read cleanly is refused, damage already there
/// included: a receiver might mute for that, and the comparison would then say
/// nothing about the field.
fn overwrite(stream: &mut [u8]) -> std::result::Result<Summary, String> {
    let mut summary = Summary::default();
    let (mut at, mut substreams, mut evolution) = (0, 0, false);
    while at < stream.len() {
        let index = summary.units;
        let unit = reader::access_unit(&stream[at..], substreams, evolution)
            .map_err(|why| format!("access unit {index} at byte {at}: {why}"))?;
        substreams = unit.directory.len();
        if let Some(sync) = &unit.major_sync {
            evolution = sync.flags & (1 << 12) != 0;
        }
        if let Some(extra) = &unit.evolution {
            if !(extra.frame_ok && extra.parity_ok && extra.check_nibble_ok) {
                return Err(format!(
                    "access unit {index} at byte {at}: its extra data is already damaged"
                ));
            }
            let start = at + unit.bytes - unit.extra_data;
            let block = &mut stream[start..start + extra.bytes];
            // The secondary field follows the primary with nothing between.
            let bits = (extra.protection.0 + extra.protection.1) as usize;
            let parity_at = extra.bytes - 1;
            if extra.protection_at + bits > parity_at * 8 {
                return Err(format!(
                    "access unit {index} at byte {at}: its Evolution frame overruns its block"
                ));
            }
            if bits > 0 {
                let mut folded = 0u8;
                for bit in (extra.protection_at..extra.protection_at + bits).step_by(8) {
                    folded |= put_byte(block, bit, PROTECTION_BYTE);
                }
                // The writer's fold, over all but the length word and itself.
                block[parity_at] = block[2..parity_at]
                    .iter()
                    .fold(0xa9, |parity, byte| parity ^ byte);
                summary.fields += 1;
                summary.changed += usize::from(folded != 0);
            }
        }
        at += unit.bytes;
        summary.units += 1;
    }
    Ok(summary)
}

/// Write eight bits from bit `at` of `bytes`, aligned or not, leaving the bits
/// around them alone. Returns which of the eight it changed.
fn put_byte(bytes: &mut [u8], at: usize, value: u8) -> u8 {
    let (byte, shift) = (at / 8, at % 8);
    if shift == 0 {
        return std::mem::replace(&mut bytes[byte], value) ^ value;
    }
    let pair = u16::from_be_bytes([bytes[byte], bytes[byte + 1]]);
    let held = (pair >> (8 - shift)) as u8;
    let mask = 0xffu16 << (8 - shift);
    let pair = pair & !mask | u16::from(value) << (8 - shift);
    bytes[byte..byte + 2].copy_from_slice(&pair.to_be_bytes());
    held ^ value
}

#[cfg(test)]
mod tests {
    use super::*;
    use hz_mlp::{Config, Encoder, SampleBits};

    const CHANNELS: usize = 16;
    const UNITS: usize = 140;

    /// An immersive stream over more than one restart interval, with payloads
    /// of several lengths so that the field lands on different bits, and with
    /// units between them that carry none.
    fn encode(key: Option<&[u8]>) -> Vec<u8> {
        let mut encoder = Encoder::new(Config {
            sample_rate: 48_000,
            channels: CHANNELS,
            bits: SampleBits::TwentyFour,
        })
        .unwrap();
        if let Some(key) = key {
            encoder.set_evolution_key(key);
        }
        let samples = encoder.frame_size() * CHANNELS;
        let mut seed = 7u32;
        let mut stream = Vec::new();
        for unit in 0..UNITS {
            if unit % 3 != 1 {
                let payload: Vec<u8> = (0..20 + unit % 7).map(|n| (n * 37 + unit) as u8).collect();
                encoder.set_evolution_at(11, &payload, (unit % 5) as u32);
            }
            let pcm: Vec<i32> = (0..samples)
                .map(|_| {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    (seed >> 16) as i32 - 32_768
                })
                .collect();
            stream.extend_from_slice(&encoder.push(&pcm));
        }
        stream.extend_from_slice(&encoder.finish(&[]));
        stream
    }

    /// A signed stream comes out as the very bytes the encoder writes without
    /// a key: the field and its parity are changed, and nothing else is.
    #[test]
    fn a_signed_stream_becomes_the_unsigned_one() {
        let unsigned = encode(None);
        let mut stream = encode(Some(b"a throwaway key"));
        assert_ne!(stream, unsigned);

        let summary = overwrite(&mut stream).unwrap();
        assert!(stream == unsigned, "the streams differ");
        assert_eq!(summary.fields, (0..UNITS).filter(|n| n % 3 != 1).count());
        // One digest in 256 is the constant already.
        assert!(summary.changed > summary.fields * 9 / 10, "{summary:?}");

        // And there is then nothing left to change.
        let again = overwrite(&mut stream).unwrap();
        assert_eq!((again.fields, again.changed), (summary.fields, 0));
        assert!(stream == unsigned);
    }

    /// Damage that was there before is refused rather than carried into the
    /// comparison, and so is a stream that stops inside an access unit.
    #[test]
    fn a_stream_that_does_not_read_cleanly_is_refused() {
        let stream = encode(None);
        let first = reader::access_unit(&stream, 0, false).unwrap();
        assert!(first.evolution.is_some());

        let mut damaged = stream.clone();
        damaged[first.bytes - 1] ^= 1;
        assert!(overwrite(&mut damaged).unwrap_err().contains("damaged"));

        let mut cut = stream[..stream.len() - 2].to_vec();
        assert!(overwrite(&mut cut).is_err());
    }

    #[test]
    fn a_byte_goes_in_at_any_bit_and_leaves_its_neighbours() {
        for before in [0x00u8, 0xff, 0x96] {
            for at in 0..16 {
                let mut bytes = [before; 4];
                let changed = put_byte(&mut bytes, at, PROTECTION_BYTE);
                let was = u32::from_be_bytes([before; 4]);
                let is = u32::from_be_bytes(bytes);
                let shift = 24 - at;
                assert_eq!((is >> shift) as u8, PROTECTION_BYTE);
                assert_eq!((was ^ is) & !(0xff << shift), 0);
                assert_eq!(changed, ((was ^ is) >> shift) as u8);
            }
        }
    }
}
