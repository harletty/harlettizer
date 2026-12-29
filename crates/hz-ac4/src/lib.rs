//! AC-4 encoding with advanced joint object coding (A-JOC).
//!
//! **Under construction**, piece by piece: PLAN.md phase 6. What there is writes
//! whole streams, at a constant or a mean rate: a coded downmix, and objects that are
//! each one of its signals ([`encoder::Encoder`]) or are rebuilt from fewer by fitted
//! gains ([`Parametric`]).
//!
//! # Scope
//!
//! One shape of stream: 2048-sample frames at 48 kHz (`frame_rate_index` 13),
//! up to fifteen dynamic objects and an LFE, carried by A-JOC over a downmix of
//! one to nine dynamic signals and an LFE. Channel-only streams, advanced
//! coupling, joint channel coding, the speech front end and bed objects are out
//! of it.
//!
//! # Rules
//!
//! LEGAL.md §2 is normative; what it means in this crate:
//!
//! - The source is ETSI TS 103 190-1 and TS 103 190-2 with their attachments.
//!   Code cites the clause, table or pseudocode it implements.
//! - No AC-4 decoder is a dependency, not even of the tests, and none is copied
//!   from. A clause misread the same way on both sides would
//!   pass every round trip.
//! - Where the text is ambiguous, the reading chosen is stated beside the code,
//!   with where it came from. A reading that no independent decoder has
//!   confirmed is said to be one, and the syntax is avoided if it can be.
//! - Tests build their own signals and bitstreams. No expected value comes from
//!   a stream whose terms do not allow it.

#![deny(unsafe_code)]

mod above;
pub mod ajoc;
mod asf;
mod asf_tables;
pub mod aspx;
mod aspx_tables;
mod channels;
mod decorrelate;
mod downmix;
pub mod dsi;
pub mod encoder;
mod estimate;
pub mod extender;
pub mod extension;
mod fitter;
pub mod frame;
mod framing;
mod huffman;
mod kernels;
mod masking;
mod mdct;
mod near;
pub mod oamd;
mod parametric;
pub mod presentation;
pub mod qmf;
mod qmf_tables;
mod reserve;
mod row;
mod scratch;
mod shape;
mod subbands;
mod switching;
mod tables;
mod temporal;
#[cfg(test)]
mod testing;
mod threads;
pub mod toc;
mod trellis;
pub mod upmix;
mod wet;
mod wide;

pub use downmix::Signals;
pub use fitter::Fitter;
pub use mdct::DELAY;
pub use parametric::Parametric;
pub use shape::{FRAME_LENGTH, MAX_DOWNMIX, MAX_OBJECTS, SAMPLE_RATE, Shape};

/// 18 dB over full scale: what a sample is held to.
pub const INPUT_LIMIT: f32 = 8.0;

/// What a decoder plays at sample `n` went in [`OUTPUT_DELAY`] samples before:
/// [`DELAY`], then the decoder's own, docs/ac4-notes.md.
pub const OUTPUT_DELAY: usize = DELAY + 352 + 384 + 577;

/// An update at sample `at` of the metadata given with frame `f` takes hold of
/// the sound that went in as sample `f`·[`FRAME_LENGTH`] + `at` − this: the
/// metadata of a frame is about sound from 1025 samples before the start of the
/// frame before it. A reading, docs/ac4-notes.md.
pub const METADATA_LEAD: u32 = 1025 + FRAME_LENGTH;

/// The matrices given with frame `f` are those a decoder reaches in the frame of
/// its downmix that starts this many samples after `f`: it mixes a frame later,
/// and has its downmix 352 samples and six time slots late by then,
/// docs/ac4-notes.md.
pub const MATRIX_LEAD: usize = FRAME_LENGTH as usize - 352 - extender::DELAY * qmf::SUBBANDS;

/// Something the shape of stream written here cannot carry, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused(pub String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// What the 24 bits of a sync frame's size field cannot say, nor anything above.
const SIZE_LIMIT: usize = 1 << 24;

/// The size of something a sync frame holds.
fn bytes_of(content: &[u8]) -> Result<u32, Refused> {
    match content.len() {
        size @ 0..SIZE_LIMIT => Ok(size as u32),
        size => Err(Refused(format!("{size} bytes in a frame"))),
    }
}
