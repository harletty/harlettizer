//! `harlettizer ac4`: a master's objects as an AC-4 stream, by A-JOC.
//!
//! There is no command yet: here is what it reads of a master, how loud that is
//! ([`level`]), where its elements are ([`updates`]), and how its frames get to a
//! file ([`output`]).
#![allow(dead_code)]

mod level;
mod output;
mod updates;

use crate::stop;
use hz_ac4::FRAME_LENGTH;
use hz_core::{Error, Result};
use hz_io::adm::model::TypeDefinition;
use hz_programme::path::Path as Trajectory;
use hz_programme::source::{Source, gains_of, tracks};
use hz_render::Keyframe;
use std::path::Path;

const FRAME: usize = FRAME_LENGTH as usize;

/// Whether nobody has asked for the encode of `out` to stop.
fn go_on(out: &Path) -> Result<()> {
    match stop::asked() {
        true => Err(Error::refused(out, "stopped before it was whole")),
        false => Ok(()),
    }
}

/// The master's samples, up to `total` of them.
struct Master {
    source: Source,
    raw: Vec<i32>,
    stride: usize,
    /// What brings a sample to a fraction of full scale.
    scale: f64,
    feeds: Vec<Feeding>,
    total: u64,
    read: u64,
}

/// A speaker feed, the LFE's among them, whose blocks do not all have a gain of 1:
/// its channel, its gain, and where the walk along that is.
type Feeding = (usize, Trajectory, usize);

/// Those of a master.
fn feeds_of(path: &Path, source: &Source) -> Result<Vec<Feeding>> {
    let mut feeds = Vec::new();
    for track in tracks(path, source.adm(), source.channels())? {
        if track.format.type_definition != TypeDefinition::DirectSpeakers {
            continue;
        }
        let gains = gains_of(&track, source.sample_rate());
        if !gains.is_empty() {
            let still = |(sample_pos, gain)| Keyframe {
                sample_pos,
                gain,
                ..Keyframe::default()
            };
            let gains: Vec<Keyframe> = gains.into_iter().map(still).collect();
            feeds.push((track.source_channel, Trajectory::new(&gains), 0));
        }
    }
    Ok(feeds)
}

impl Master {
    fn new(source: Source, feeds: Vec<Feeding>, total: u64) -> Self {
        let stride = source.channels();
        Self {
            raw: vec![0; FRAME * stride],
            stride,
            scale: 1.0 / f64::from(1u32 << (source.pcm_format().bits_per_channel - 1)),
            source,
            feeds,
            total,
            read: 0,
        }
    }

    /// The same master from its first sample.
    fn again(&self) -> Result<Self> {
        Ok(Self::new(
            self.source.again()?,
            self.feeds.clone(),
            self.total,
        ))
    }

    /// The next frame's samples, interleaved.
    fn frame(&mut self, into: &mut Vec<f32>) -> Result<()> {
        let want = (self.total - self.read).min(FRAME as u64) as usize;
        let got = match want {
            0 => 0,
            _ => self.source.fill(&mut self.raw, want)?,
        };
        let first = self.read;
        self.read += got as u64;
        if got < want {
            return Err(Error::malformed(
                &self.source.files()[0],
                format!("its audio ends at sample {} of {}", self.read, self.total),
            ));
        }
        into.clear();
        let samples = &self.raw[..got * self.stride];
        into.extend(samples.iter().map(|&s| (f64::from(s) * self.scale) as f32));
        for (channel, gains, hint) in &mut self.feeds {
            let mut n = 0;
            while n < got {
                // A feed's gain steps from block to block, and stands in between.
                let segment = gains.segment(first + n as u64, hint);
                let until = (segment.end - first).min(got as u64) as usize;
                let frames = into.chunks_exact_mut(self.stride);
                for frame in frames.take(until).skip(n) {
                    frame[*channel] = (f64::from(frame[*channel]) * segment.from.gain) as f32;
                }
                n = until;
            }
        }
        into.resize(FRAME * self.stride, 0.0);
        Ok(())
    }
}
