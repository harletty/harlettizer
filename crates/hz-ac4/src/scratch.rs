//! Writers that are kept from one frame to the next.

use hz_core::bits::BitWriter;
use std::ops::{Deref, DerefMut};

/// A writer kept for its room. A clone has as much, where that of a
/// [`BitWriter`] has only what is written, and would allocate when it is used.
#[derive(Debug)]
pub(crate) struct Scratch {
    out: BitWriter,
    room: usize,
}

impl Scratch {
    pub fn new(room: usize) -> Self {
        Self {
            out: BitWriter::with_capacity(room),
            room,
        }
    }
}

impl Clone for Scratch {
    fn clone(&self) -> Self {
        let mut clone = Self::new(self.room);
        let bits = self.out.bit_position();
        clone.out.put_bits(&self.out.padded(), bits);
        clone
    }
}

impl Deref for Scratch {
    type Target = BitWriter;

    fn deref(&self) -> &BitWriter {
        &self.out
    }
}

impl DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut BitWriter {
        &mut self.out
    }
}
