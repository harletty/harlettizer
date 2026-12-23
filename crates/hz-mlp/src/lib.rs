//! MLP and TrueHD lossless encoding.
//!
//! The point of a lossless codec is that it admits a decisive test: either
//! `decode(encode(x)) == x` bit for bit, or the encoder is wrong. Nothing here
//! is judged by listening or by inspection.
//!
//! ```no_run
//! use hz_mlp::{Config, Encoder, SampleBits};
//!
//! let mut encoder = Encoder::new(Config {
//!     sample_rate: 48_000,
//!     channels: 2,
//!     bits: SampleBits::TwentyFour,
//! })?;
//!
//! let unit = vec![0i32; encoder.frame_size() * 2];
//! let bytes = encoder.push(&unit);
//! # Ok::<(), hz_mlp::Unsupported>(())
//! ```

pub mod arrange;
pub mod crc;
pub mod encoder;
pub mod filter;
pub mod format;
mod frame;
pub mod hierarchy;
pub mod hires;
pub mod huffman;
mod lanes;
pub mod lpc;
pub mod matrix;
mod model;
mod paths;
mod products;
pub mod protection;
mod rate;
pub mod reader;

pub use encoder::Encoder;
#[cfg(hz_gpu)]
pub use encoder::Workspace;
pub use filter::Effort;
pub use format::{Config, MAX_CHANNELS, SampleBits, Unsupported};
pub use hz_core::bits::BitWriter;

/// Whether to run the kernels built for AVX-512: see
/// [`hz_core::cpu::wide_vectors`].
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn wide_vectors() -> bool {
    #[cfg(test)]
    if builds::WITHOUT_AVX512.get() {
        return false;
    }
    hz_core::cpu::wide_vectors()
}

/// Lets a test meet the AVX2 kernels on a processor that would pass them over.
#[cfg(test)]
pub(crate) mod builds {
    use std::cell::Cell;

    thread_local! {
        pub(crate) static WITHOUT_AVX512: Cell<bool> = const { Cell::new(false) };
    }

    /// Run `test` on what this CPU would choose, then on what one without
    /// AVX-512 would. It holds for the calling thread alone.
    pub(crate) fn each(test: impl Fn()) {
        for without in [false, true] {
            WITHOUT_AVX512.set(without);
            test();
        }
        WITHOUT_AVX512.set(false);
    }
}
