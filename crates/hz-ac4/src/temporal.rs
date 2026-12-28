//! What a signal does in time around the blocks of a frame, and what of the
//! noise that a block spreads over all its samples it hides.
//!
//! The noise of a block is as loud from its first sample to its last, under the
//! window. The sound may not be: before an attack there may be nothing to hide
//! it, a pre-echo. So the power that masking allows a block is lowered to what
//! its quietest moment hides.
//!
//! A sound hides noise for a while after it, less and less, and for a few
//! milliseconds before (E. Zwicker, H. Fastl, "Psychoacoustics: facts and
//! models", §4.4). Moments are slots of 128 samples, 2.7 ms.

use crate::framing::Size;
use crate::masking::{Masking, pseudo_power};
use crate::mdct::{Block, FIRST, LINES, Mdct, SPAN};

pub(crate) const SLOT: usize = 128;
const SLOTS_A_FRAME: usize = LINES / SLOT;
/// Bands that moments are told apart in: those of a block of 128 lines.
pub(crate) const BANDS: usize = 14;

/// Slots known at a frame: from a frame before the first block of this one, to
/// the end of what the next one reaches. The last eighth of that needs samples
/// not given yet.
const SLOTS: usize = 3 * SLOTS_A_FRAME + 7;
/// Those that a frame adds.
const NEW: usize = SLOTS - SLOTS_A_FRAME;

/// What is left of masking a slot later, 1.5 dB less.
const AFTER: f64 = 0.708;
/// What a slot hides of the one before.
const BEFORE: f64 = 0.01;

/// The most that a moment louder than the mean is taken to add to what is
/// hidden: all of a long block in one of the shortest.
const MOST: f64 = 16.0;

/// The start of a slot, in samples from that of the frame's span.
fn start(slot: usize) -> isize {
    ((slot * SLOT) as isize) - (LINES - FIRST) as isize
}

/// A signal around the frame at hand, slot by slot.
#[derive(Debug, Clone)]
pub(crate) struct Envelope {
    /// The mean power of a line, and what of it and of earlier ones hides noise.
    power: [[f64; BANDS]; SLOTS],
    hiding: [[f64; BANDS]; SLOTS],
    /// The spectra of the slots from the first block of the next frame on.
    spectra: Box<[[f64; SLOT]; SLOTS - NEXT]>,
}

/// The slot of the first of the shortest blocks of the next frame.
const NEXT: usize = 2 * SLOTS_A_FRAME;

impl Envelope {
    pub fn new() -> Self {
        Self {
            power: [[0.0; BANDS]; SLOTS],
            hiding: [[0.0; BANDS]; SLOTS],
            spectra: Box::new([[0.0; SLOT]; SLOTS - NEXT]),
        }
    }

    /// Go on by a frame. `samples` are those of the frame's span and of the next
    /// frame.
    pub fn advance(&mut self, samples: &[f64], mdct: &mut Mdct) {
        debug_assert_eq!(samples.len(), SPAN + LINES);
        self.power.copy_within(SLOTS_A_FRAME.., 0);
        self.hiding.copy_within(SLOTS_A_FRAME.., 0);
        self.spectra.copy_within(SLOTS_A_FRAME.., 0);
        for slot in NEW..SLOTS {
            let block = Block {
                size: Size::SHORTEST,
                start: start(slot) as usize,
                before: Size::SHORTEST,
                after: Size::SHORTEST,
            };
            let spectrum = &mut self.spectra[slot - NEXT];
            mdct.forward(samples, block, spectrum);
            for band in 0..BANDS {
                let lines = Size::SHORTEST.band(band);
                let count = lines.len() as f64;
                let sum: f64 = lines.map(|line| pseudo_power(spectrum, line)).sum();
                self.power[slot][band] = sum / count;
                self.hiding[slot][band] = (sum / count).max(AFTER * self.hiding[slot - 1][band]);
            }
        }
    }

    /// The spectrum of one of the shortest blocks of the next frame, if `block` is
    /// one: it is that of a slot.
    pub fn spectrum(&self, block: Block) -> Option<&[f64; SLOT]> {
        let at = block.start.checked_sub(start(NEXT) as usize)?;
        let whole = block.size == Size::SHORTEST && at.is_multiple_of(SLOT);
        self.spectra.get(at / SLOT).filter(|_| whole)
    }

    /// The slots a block reaches, and the gain of its window on the power of
    /// each. `block` is of the frame at hand, or of the next one, a frame
    /// further.
    fn slots(block: Block, mdct: &Mdct) -> impl Iterator<Item = (usize, f64)> + '_ {
        let from = block.start as isize;
        let end = from + block.size.lines() as isize;
        let reach = |size: Size| (size.lines() / 2) as isize;
        let first = from - reach(block.before) - start(0);
        let last = end + reach(block.after) - start(0);
        let slots = (first as usize / SLOT)..(last as usize).div_ceil(SLOT).min(SLOTS);
        slots.map(move |slot| {
            // By the middle of each quarter.
            let gain: f64 = (0..4)
                .map(|quarter| {
                    let at = start(slot) + (SLOT / 8 + quarter * SLOT / 4) as isize;
                    let rising = mdct.rise(block.before, at - from);
                    let falling = mdct.rise(block.after, end - 1 - at);
                    (rising * falling).powi(2) / 4.0
                })
                .sum();
            (slot, gain)
        })
    }

    /// The mean power that a block has of the signal in each band: that of the
    /// long block whose thresholds [`Self::factors`] are for.
    pub fn mean(&self, block: Block, mdct: &Mdct) -> [f64; BANDS] {
        let mut mean = [0.0; BANDS];
        for (slot, gain) in Self::slots(block, mdct) {
            for (mean, power) in mean.iter_mut().zip(self.power[slot]) {
                *mean += gain * power;
            }
        }
        mean.map(|sum| sum * SLOT as f64 / block.size.lines() as f64)
    }

    /// By how much the noise allowed for a [`Self::mean`] is to be changed in
    /// each band, for the moment of a block that hides the least of it.
    pub fn factors(
        &self,
        block: Block,
        mean: &[f64; BANDS],
        mdct: &Mdct,
        masking: &Masking,
    ) -> [f64; BANDS] {
        let quiet = masking.quiet_sounds();
        let mut least = [f64::INFINITY; BANDS];
        for (slot, gain) in Self::slots(block, mdct).filter(|slot| slot.1 >= 1e-3) {
            for band in 0..BANDS {
                let ahead = self.power.get(slot + 1).map_or(0.0, |next| next[band]);
                let hiding = self.hiding[slot][band].max(BEFORE * ahead).max(quiet[band]);
                least[band] = least[band].min(hiding / gain);
            }
        }
        std::array::from_fn(|band| (least[band] / mean[band].max(1e-30)).min(MOST))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::Framing;
    use crate::testing::Noise;

    /// The factors of each block of the frame at hand cut into the shortest,
    /// and that of it whole, for noise as loud as `level` says of each sample
    /// of the frame's span.
    fn factors(level: impl Fn(usize) -> f64) -> Vec<[f64; BANDS]> {
        let (mut mdct, masking) = (Mdct::new(), Masking::new());
        let mut source = Noise::new(4);
        // The frame at hand comes after others: all it looks at is worked out as
        // these go by.
        let before = 4 * LINES;
        let samples: Vec<f64> = (0..before + SPAN + LINES)
            .map(|n| level(n.saturating_sub(before)) * source.next())
            .collect();
        let mut envelope = Envelope::new();
        for samples in samples.windows(SPAN + LINES).step_by(LINES) {
            envelope.advance(samples, &mut mdct);
        }
        let short = Framing::halves(Size::SHORTEST, Size::SHORTEST);
        let whole = crate::mdct::blocks(Size::LONG, Framing::LONG, Size::LONG);
        let whole = whole.last().expect("one");
        let mean = envelope.mean(whole, &mdct);
        crate::mdct::blocks(Size::SHORTEST, short, Size::SHORTEST)
            .chain([whole])
            .map(|block| envelope.factors(block, &mean, &mdct, &masking))
            .collect()
    }

    /// Those of the shortest blocks of the next frame, and of no other block.
    #[test]
    fn the_spectra_kept_are_those_of_the_blocks_they_are_given_for() {
        let mut mdct = Mdct::new();
        let mut source = Noise::new(8);
        // From silence on, as a stream starts.
        let mut samples = vec![0.0; SPAN];
        samples.extend((0..6 * LINES).map(|_| source.next()));
        let mut envelope = Envelope::new();
        let short = Framing::halves(Size::SHORTEST, Size::SHORTEST);
        for samples in samples.windows(SPAN + LINES).step_by(LINES) {
            envelope.advance(samples, &mut mdct);
            for block in crate::mdct::blocks(Size::SHORTEST, short, Size::SHORTEST) {
                let start = block.start + LINES;
                let mut own = [0.0; SLOT];
                mdct.forward(samples, Block { start, ..block }, &mut own);
                assert_eq!(envelope.spectrum(Block { start, ..block }), Some(&own));
                assert_eq!(envelope.spectrum(block), None, "of the frame at hand");
                let between = start + SLOT / 2;
                let between = Block {
                    start: between,
                    ..block
                };
                assert_eq!(envelope.spectrum(between), None);
                let size = Size::LONG;
                assert_eq!(
                    envelope.spectrum(Block {
                        start,
                        size,
                        ..block
                    }),
                    None
                );
            }
        }
    }

    #[test]
    fn a_moment_before_an_attack_is_allowed_next_to_nothing() {
        // In the middle of the ninth block.
        let attack = FIRST + 8 * SLOT + SLOT / 2;
        let found = factors(|n| if n < attack { 30.0 } else { 9000.0 });
        for band in 0..BANDS {
            assert!(found[16][band] < 1e-3, "the whole block");
            assert!(found[..6].iter().all(|block| block[band] < 1e-3));
            // From there on as much as the mean of it all, or more.
            assert!(found[10..16].iter().all(|block| block[band] > 0.3));
        }
    }

    #[test]
    fn a_sound_hides_noise_for_a_while_after_it() {
        let end = FIRST + 4 * SLOT;
        let found = factors(|n| if n < end { 9000.0 } else { 30.0 });
        for band in 0..BANDS {
            let after: Vec<f64> = found[4..16].iter().map(|block| block[band]).collect();
            assert!(after[0] > 10.0 * after[11]);
            // 1.5 dB less in each of the blocks.
            let steps = after[1..8].windows(2).map(|two| two[1] / two[0]);
            assert!(steps.into_iter().all(|step| (0.6..1.0).contains(&step)));
        }
    }
}
