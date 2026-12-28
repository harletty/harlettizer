//! What frames that need little leave for those that need more.
//!
//! A stream of an average rate comes over a channel of that rate: a frame may be
//! larger than its share by what those before it were smaller. TS 103 190-1
//! §4.3.3.2.4 has each frame say how long a decoder is to wait from there, so
//! that no later one is late. With [`Reserve::saved`] in reserve after a frame,
//! the next `k` have `k` shares and that between them at most; a wait of as many
//! shares as it takes to receive it is enough, whatever they turn out to be.
//!
//! What a decoder then holds when it takes a frame out is that frame, a share
//! more than it had left over at most, and what came during the wait: the reserve
//! and two shares. §6.2.4 gives it room for six shares, so the reserve can be
//! four: [`MOST_RESERVE`].

use crate::toc::Wait;

/// The largest reserve, in frames of the mean size.
pub const MOST_RESERVE: u8 = 4;

/// The reserve of a stream, in bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reserve {
    share: usize,
    most: usize,
    saved: usize,
}

impl Reserve {
    /// An empty one, that holds so many shares of `share` bytes. With none every
    /// frame has the same size.
    pub fn new(share: usize, shares: u8) -> Self {
        Self {
            share,
            most: share.saturating_mul(usize::from(shares)),
            saved: 0,
        }
    }

    /// Whether every frame has the same size.
    pub fn constant(&self) -> bool {
        self.most == 0
    }

    /// The largest that the next frame can be.
    pub fn largest(&self) -> usize {
        self.share + self.saved
    }

    /// The smallest, or it would save more than there is room for.
    pub fn smallest(&self) -> usize {
        self.largest().saturating_sub(self.most)
    }

    /// Take a frame of so many bytes.
    pub fn take(&mut self, bytes: usize) {
        debug_assert!((self.smallest()..=self.largest()).contains(&bytes));
        self.saved = self.largest() - bytes;
    }

    /// What the frame last taken says of it.
    pub fn wait(&self) -> Wait {
        if self.constant() {
            return Wait::CONSTANT_RATE;
        }
        Wait {
            frames: 1 + self.saved.div_ceil(self.share) as u8,
            rate_code: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Noise;

    /// A channel of the mean rate and a decoder that does as it is told from
    /// whichever frame it starts at: every frame is there in time, and no more
    /// than six shares are waiting.
    #[test]
    fn a_decoder_has_every_frame_in_time_and_room_for_all() {
        let mut source = Noise::new(6);
        let share = 1000;
        let mut reserve = Reserve::new(share, MOST_RESERVE);
        let frames: Vec<(usize, usize)> = (0..2000)
            .map(|n| {
                let span = (reserve.largest() - reserve.smallest()) as f64;
                let at = match n / 100 % 4 {
                    0 => 0.0,
                    1 => 1.0,
                    _ => source.next().abs(),
                };
                let bytes = reserve.smallest() + (at * span) as usize;
                reserve.take(bytes);
                (bytes, usize::from(reserve.wait().frames) - 1)
            })
            .collect();
        assert!(frames.iter().any(|frame| frame.1 == 4));
        assert!(frames.iter().any(|frame| frame.1 == 0));
        for first in 0..frames.len() - 100 {
            // Bytes since the first, all there when the first has come.
            let (mut sent, received) = (0, frames[first].0 + frames[first].1 * share);
            for (n, frame) in frames[first..first + 100].iter().enumerate() {
                let waiting = received + n * share - sent;
                sent += frame.0;
                assert!(waiting >= frame.0, "{first} + {n}");
                assert!(waiting <= 6 * share, "{first} + {n}: {waiting}");
            }
        }
    }

    #[test]
    fn frames_of_one_size_have_nothing_to_wait_for() {
        let mut reserve = Reserve::new(700, 0);
        assert_eq!((reserve.smallest(), reserve.largest()), (700, 700));
        reserve.take(700);
        assert_eq!(reserve.wait(), Wait::CONSTANT_RATE);
    }
}
