//! How a frame is to be cut into blocks: the way that takes the fewest bits for
//! the noise that is hidden in each.
//!
//! A long block has the finest lines, and codes what lasts in the fewest bits. A
//! sound that starts in the middle of one leaves its noise nothing to hide behind
//! before that, and [`Envelope`] has less allowed: the block then costs more
//! than shorter ones, of which only that with the attack has to be loud. What
//! weighs the two is an estimate of the bits, at the distance from the
//! thresholds that the last frame was coded at, two before the one that is cut.
//! It is the perceptual entropy of J. D. Johnston, "Estimation of perceptual
//! entropy using noise masking criteria", ICASSP 1988.
//!
//! The estimate has to know of all that makes blocks take bits. What it leaves out
//! of short ones is made up for by coarser steps, at which it leaves out as much
//! again: the frames after are cut short too, and stay so. Hence short blocks have
//! less noise than they may only beside an attack, where that is no reason for a
//! long one; and steps that were too coarse to tell bits by are taken for less:
//! [`Heard::over`].

use crate::framing::{Framing, MOST_BLOCKS, Size};
use crate::masking::{BANDS, Masking};
use crate::mdct::{self, Block, FIRST, LINES, Mdct, boxed};
use crate::near;
use crate::temporal::{self, Envelope};

/// What a scale factor takes, and the sections of a group.
const SCALE_FACTOR_BITS: f64 = 3.5;
const GROUP_BITS: f64 = 10.0;
/// Bits of `sf_info()` that short blocks have over a long one, at most.
const SHORT_BITS: f64 = 17.0;

/// Shorter blocks have to take this much less: the estimate is rough.
const WORTH: f64 = 0.9;

/// Other ways to cut are weighed if a moment hides less than this of what the
/// whole does.
const UNEVEN: f64 = 0.5;

/// A way to cut a frame, and which blocks go with the one before:
/// [`crate::framing::Layout::set`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cutting {
    pub framing: Framing,
    pub joined: u16,
}

impl Cutting {
    pub const LONG: Self = Self {
        framing: Framing::LONG,
        joined: 0,
    };
}

/// How far off [`Need::near`] has the bits of all blocks of a frame at most, those
/// for a scale factor that two share too. A line is off by less than 1e-6 of a bit,
/// and is counted again for every fourth doubling of the noise.
const NEAR: f64 = 0.05;
/// The same of the largest line, in proportion.
const NEAR_LINE: f32 = 1e-5;

/// What a band of a block is taken to need.
#[derive(Clone, Copy, Debug, Default)]
struct Need {
    /// The noise allowed.
    noise: f64,
    /// Bits of its lines, were they coded; and whether they are.
    bits: f64,
    coded: bool,
}

impl Need {
    /// About the bits of a band's lines with so much noise in each: those of a
    /// quantised line `q` go as log2(1 + 3q), and `q` is what
    /// [`crate::downmix`] has it.
    fn of(lines: &[f64], noise: f64) -> Self {
        let roots: f64 = lines.iter().map(|x| x.abs().sqrt()).sum();
        if roots == 0.0 {
            return Need {
                noise,
                ..Need::default()
            };
        }
        // g^(−3/4), from the noise of a step.
        let gain = (6.75 * noise * lines.len() as f64 / roots).sqrt().recip();
        let (mut bits, mut largest) = (0.0, 0.0f64);
        for four in lines.chunks_exact(4) {
            let mut product = 1.0;
            for x in four {
                let root = x.abs().sqrt();
                let q = root * root.sqrt() * gain;
                largest = largest.max(q);
                product *= 1.0 + 3.0 * q;
            }
            bits += product.log2();
        }
        Need {
            noise,
            bits,
            coded: largest > CODED,
        }
    }

    /// [`Self::of`], but for [`NEAR`]; or none, if that leaves open whether the
    /// lines are coded.
    fn near(lines: &[f64], noise: f64) -> Option<Self> {
        let mut all = [0.0f32; MOST_LINES];
        let roots = &mut all[..lines.len()];
        let mut sums = [0.0f64; 4];
        for (roots, four) in roots.chunks_exact_mut(4).zip(lines.chunks_exact(4)) {
            for n in 0..4 {
                roots[n] = (four[n] as f32).abs().sqrt();
                sums[n] += f64::from(roots[n]);
            }
        }
        let sum: f64 = sums.iter().sum();
        if sum == 0.0 {
            return Some(Need {
                noise,
                ..Need::default()
            });
        }
        let gain = (6.75 * noise * lines.len() as f64 / sum).sqrt().recip() as f32;
        let (mut whole, mut rest, mut largest) = ([0; 4], [0.0f32; 4], [0.0f32; 4]);
        for sixteen in roots.chunks(16) {
            let mut products = [1.0f32; 4];
            for four in sixteen.chunks_exact(4) {
                for n in 0..4 {
                    let q = four[n] * four[n].sqrt() * gain;
                    largest[n] = if q > largest[n] { q } else { largest[n] };
                    products[n] *= 1.0 + 3.0 * q;
                }
            }
            for n in 0..4 {
                let (power, more) = near::log2(products[n]);
                whole[n] += power;
                rest[n] += more;
            }
        }
        let largest = largest.into_iter().fold(0.0, f32::max);
        // Four of them have to have a product.
        let sure = largest < 1e9 && (largest / CODED as f32 - 1.0).abs() > NEAR_LINE;
        sure.then(|| Need {
            noise,
            bits: f64::from(whole.iter().sum::<i32>()) + f64::from(rest.iter().sum::<f32>()),
            coded: largest > CODED as f32,
        })
    }
}

/// The most lines of a band of a block.
const MOST_LINES: usize = 128;

/// The least that the largest line of a band is over if any of it is coded.
const CODED: f64 = 0.6;

/// What blocks of one length take, each going with the one before where that is
/// less.
#[derive(Clone, Copy, Debug, Default)]
struct Cost {
    bits: f64,
    /// The bits of [`Cutting::joined`] for it, from the first of these blocks.
    joined: u16,
}

/// What a frame hides, as one long block among others.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Whole {
    /// [`Masking::thresholds`] and [`Envelope::mean`].
    pub thresholds: [f64; BANDS],
    pub mean: [f64; temporal::BANDS],
}

/// The signal that is cut, and what is known of it.
pub(crate) struct Heard<'a> {
    pub samples: &'a [f64],
    pub envelope: &'a Envelope,
    /// Of the frame to cut.
    pub whole: &'a Whole,
    /// How far over the thresholds noise is expected to be, in power, or less if
    /// that is too far to tell bits by.
    pub over: f64,
    /// The spectrum of that long block, up to the last line that is coded.
    pub spectrum: &'a [f64; LINES],
    /// The first line of a long block that is not coded, and so takes no bits,
    /// and of shorter ones in their measure.
    pub cut: usize,
}

/// Works out the bits of blocks. It keeps its room.
#[derive(Debug, Clone)]
pub(crate) struct Switch {
    spectrum: Box<[f64; LINES]>,
    /// Of each block of half a frame.
    needs: Box<[[Need; BANDS]; MOST_BLOCKS / 2]>,
}

impl Switch {
    pub fn new() -> Self {
        Self {
            spectrum: boxed(),
            needs: Box::new([[Need::default(); BANDS]; MOST_BLOCKS / 2]),
        }
    }

    /// Find what blocks of one length need, `near` it or not, and give their number;
    /// or none, if near is not enough.
    fn weigh(
        &mut self,
        heard: &Heard,
        blocks: impl Iterator<Item = Block>,
        mdct: &mut Mdct,
        masking: &Masking,
        near: bool,
    ) -> Option<usize> {
        let mut count = 0;
        for (block, needs) in blocks.zip(self.needs.iter_mut()) {
            let size = block.size;
            // Those of the longest and of the shortest are known.
            let long = [block.before, block.after] == [Size::LONG; 2];
            if let Some(known) = heard.envelope.spectrum(block) {
                self.spectrum[..size.lines()].copy_from_slice(known);
            } else if long {
                self.spectrum.copy_from_slice(heard.spectrum);
            } else {
                mdct.forward(heard.samples, block, &mut self.spectrum[..]);
            }
            let cut = size.within(heard.cut);
            self.spectrum[cut..size.lines()].fill(0.0);
            let Whole { thresholds, mean } = heard.whole;
            let factors = heard.envelope.factors(block, mean, mdct, masking);
            let mut allowed = [0.0; BANDS];
            masking.allowed(size, thresholds, &factors, &mut allowed);
            for (band, need) in needs[..size.bands()].iter_mut().enumerate() {
                let (lines, noise) = (size.band(band), allowed[band] * heard.over);
                // Nothing is there from the cut on.
                let lines = &self.spectrum[if lines.start < cut { lines } else { 0..0 }];
                *need = match near {
                    true => Need::near(lines, noise)?,
                    false => Need::of(lines, noise),
                };
            }
            count += 1;
        }
        Some(count)
    }

    /// The bits of the blocks last weighed. `alone` has the second not go with
    /// the first. `closest` is lowered to how far a choice was from the other.
    fn cost(&self, size: Size, count: usize, alone: bool, closest: &mut f64) -> Cost {
        let mut cost = Cost::default();
        let mut group = [Need::default(); BANDS];
        for (index, needs) in self.needs[..count].iter().enumerate() {
            let (mut apart, mut together) = (GROUP_BITS, 0.0);
            for (band, (need, group)) in needs[..size.bands()].iter().zip(&group).enumerate() {
                if need.coded {
                    cost.bits += need.bits;
                    apart += SCALE_FACTOR_BITS;
                }
                // With one scale factor for both, the finer: half a bit for each
                // doubling of the noise, of the lines that are not nought.
                if index > 0 && (need.coded || group.coded) {
                    let finer = if need.noise > group.noise {
                        need
                    } else {
                        group
                    };
                    let ratio = (need.noise / group.noise).log2().abs();
                    let lines = (finer.bits / 2.0).min(size.band(band).len() as f64);
                    together += 0.5 * ratio * lines;
                }
            }
            if index > usize::from(alone) {
                *closest = closest.min((together - apart).abs());
            }
            if index > usize::from(alone) && together < apart {
                cost.joined |= 1 << (index - 1);
                cost.bits += together;
                for (group, need) in group.iter_mut().zip(needs) {
                    group.noise = group.noise.min(need.noise);
                    group.bits += need.bits;
                    group.coded |= need.coded;
                }
            } else {
                cost.bits += apart;
                group = *needs;
            }
        }
        cost
    }

    /// How to cut the frame that the last [`mdct::SPAN`] of the samples are of,
    /// after one that ends in a block of a length. How the one after it starts
    /// is not known. An attack there will be in a short block, and is no reason
    /// to cut this one; what this takes is worked out as if it went on alike.
    pub fn choose(
        &mut self,
        heard: &Heard,
        before: Size,
        mdct: &mut Mdct,
        masking: &Masking,
    ) -> Cutting {
        // Where every moment hides about as much there is nothing to gain.
        let long = blocks_of_next(before, Framing::LONG, Size::SHORTEST)
            .next()
            .expect("one block");
        let factors = heard
            .envelope
            .factors(long, &heard.whole.mean, mdct, masking);
        if factors.iter().all(|&factor| factor >= UNEVEN) {
            return Cutting::LONG;
        }
        // What is near enough nearly always tells.
        let mut cut = |near| self.cut(heard, before, mdct, masking, near);
        cut(true)
            .or_else(|| cut(false))
            .expect("nothing is left open by what is not near but true")
    }

    /// [`Self::choose`] by bits that are [`NEAR`] or true, the first if they tell.
    fn cut(
        &mut self,
        heard: &Heard,
        before: Size,
        mdct: &mut Mdct,
        masking: &Masking,
        near: bool,
    ) -> Option<Cutting> {
        let next = |framing, after| blocks_of_next(before, framing, after);
        let mut closest = f64::INFINITY;
        let blocks = next(Framing::LONG, Size::LONG);
        let blocks = self.weigh(heard, blocks, mdct, masking, near)?;
        let whole = self.cost(Size::LONG, blocks, false, &mut closest).bits;
        let middle = LINES + FIRST + LINES / 2;
        // Not every decoder reads a group right that starts behind a shorter
        // block: its first block is then one of its own. docs/ac4-notes.md
        let mut costs = [[[Cost::default(); 2]; 2]; Size::HALF.len()];
        for size in Size::HALF {
            for second in [false, true] {
                let blocks = next(Framing::halves(size, size), size);
                let blocks = blocks.filter(|block| (block.start >= middle) == second);
                let blocks = self.weigh(heard, blocks, mdct, masking, near)?;
                let cost = self.cost(size, blocks, false, &mut closest);
                // Where the second goes alone as it is, telling it to changes nothing.
                let alone = match cost.joined & 1 == 1 {
                    true => self.cost(size, blocks, true, &mut closest),
                    false => cost,
                };
                costs[size.index()][usize::from(second)] = [cost, alone];
            }
        }
        let mut best = (WORTH * whole - SHORT_BITS, Cutting::LONG);
        for first in Size::HALF {
            for second in Size::HALF {
                let one = costs[first.index()][0][usize::from(before < first)];
                let other = costs[second.index()][1][usize::from(first < second)];
                let bits = one.bits + other.bits;
                closest = closest.min((bits - best.0).abs());
                if bits < best.0 {
                    let framing = Framing::halves(first, second);
                    let joined = one.joined | other.joined << (LINES / 2 / first.lines());
                    best = (bits, Cutting { framing, joined });
                }
            }
        }
        (!near || closest > 2.0 * NEAR).then_some(best.1)
    }
}

/// The blocks of the frame after the one at hand, which ends in one of a length.
fn blocks_of_next(before: Size, framing: Framing, after: Size) -> impl Iterator<Item = Block> {
    mdct::blocks(before, framing, after).map(|block| Block {
        start: block.start + LINES,
        ..block
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Noise;

    /// The cutting that is chosen, which has to be that by the true bits.
    fn choose(
        switch: &mut Switch,
        heard: &Heard,
        before: Size,
        mdct: &mut Mdct,
        masking: &Masking,
    ) -> Cutting {
        let chosen = switch.choose(heard, before, mdct, masking);
        if let Some(near) = switch.cut(heard, before, mdct, masking, true) {
            assert_eq!(switch.cut(heard, before, mdct, masking, false), Some(near));
        }
        chosen
    }

    /// Go through the frames of a signal.
    fn hear(signal: &[f64], mut each: impl FnMut(&Heard, &mut Mdct, &Masking)) {
        let (mut mdct, masking) = (Mdct::new(), Masking::new());
        let mut envelope = Envelope::new();
        let mut spectrum = boxed();
        for samples in signal.windows(mdct::SPAN + LINES).step_by(LINES) {
            envelope.advance(samples, &mut mdct);
            let block = Block {
                size: Size::LONG,
                start: LINES + FIRST,
                before: Size::LONG,
                after: Size::LONG,
            };
            mdct.forward(samples, block, &mut spectrum[..]);
            let whole = Whole {
                thresholds: masking.thresholds(&spectrum),
                mean: envelope.mean(block, &mdct),
            };
            let heard = Heard {
                samples,
                envelope: &envelope,
                whole: &whole,
                over: 1.0,
                spectrum: &spectrum,
                cut: LINES,
            };
            each(&heard, &mut mdct, &masking);
        }
    }

    /// The cuttings of a signal, each with the length of the block before it.
    fn cuttings(signal: &[f64]) -> Vec<(Size, Cutting)> {
        let mut switch = Switch::new();
        let mut before = Size::LONG;
        let mut found = Vec::new();
        hear(signal, |heard, mdct, masking| {
            let cutting = choose(&mut switch, heard, before, mdct, masking);
            found.push((before, cutting));
            before = cutting.framing.last();
        });
        found
    }

    /// Where two ways to cut a frame are next to as good, what is near leaves it open.
    #[test]
    fn what_is_near_does_not_tell_between_two_alike() {
        for seed in 1..=8 {
            // Noise that gets louder in the middle of the last frame, by so much.
            let cut = |louder: f64, near: bool| {
                let mut source = Noise::new(seed);
                let attack = 4 * LINES + FIRST + 200 * seed as usize;
                let signal: Vec<f64> = (0..mdct::SPAN + 4 * LINES)
                    .map(|n| if n < attack { 30.0 } else { 30.0 * louder } * source.next())
                    .collect();
                let mut last = None;
                hear(&signal, |heard, mdct, masking| {
                    last = Switch::new().cut(heard, Size::LONG, mdct, masking, near);
                });
                last
            };
            let (mut one, mut other) = (1.0, 300.0);
            let first = cut(one, false);
            assert!(first != cut(other, false), "{seed}");
            for _ in 0..45 {
                let middle = 0.5 * (one + other);
                match cut(middle, false) == first {
                    true => one = middle,
                    false => other = middle,
                }
            }
            for louder in [one, other] {
                assert_eq!(cut(louder, true), None, "{seed}: {louder}");
            }
        }
    }

    /// Whatever the level of the noise is, and how much of it is allowed.
    #[test]
    fn near_needs_are_near_the_true_ones() {
        let mut source = Noise::new(3);
        for round in 0..20_000 {
            let level = (30.0 * source.next()).exp2();
            let noise = level * (20.0 * source.next()).exp2();
            let count = 4 * (1 + round % (MOST_LINES / 4));
            let lines: Vec<f64> = (0..count).map(|_| level * source.next()).collect();
            let of = Need::of(&lines, noise);
            if let Some(near) = Need::near(&lines, noise) {
                assert_eq!((near.noise, near.coded), (of.noise, of.coded));
                let off = (near.bits - of.bits).abs() / count as f64;
                assert!(off < 1e-6, "{off} of {}", of.bits);
            }
        }
        assert_eq!(Need::near(&[0.0; 8], 1.0).map(|need| need.bits), Some(0.0));
    }

    #[test]
    fn what_is_steady_is_not_cut() {
        let steady = |wave: &mut dyn FnMut(usize) -> f64| {
            let signal: Vec<f64> = (0..40 * LINES).map(wave).collect();
            // From where the start is out of reach.
            let short = cuttings(&signal).into_iter().skip(3);
            short.filter(|(_, c)| !c.framing.is_long()).count()
        };
        assert_eq!(steady(&mut |n| 9000.0 * (0.1 * n as f64).sin()), 0);
        assert_eq!(steady(&mut |_| 0.0), 0);
    }

    /// The two rules of docs/ac4-notes.md on groups: one length each, and none
    /// of more than one block behind a shorter one.
    #[test]
    fn groups_are_what_every_decoder_reads() {
        let mut source = Noise::new(9);
        let (mut level, mut left) = (0.0, 0.0);
        let signal: Vec<f64> = (0..400 * LINES)
            .map(|n| {
                if source.next() > 0.998 {
                    level = 2e4 * source.next();
                    left = 1.0 - 0.05 * source.next().abs().powi(4);
                }
                level *= left;
                level * source.next() + 1000.0 * (0.05 * n as f64).sin()
            })
            .collect();
        let mut grouped = 0;
        for (mut before, Cutting { framing, joined }) in cuttings(&signal) {
            let sizes: Vec<Size> = framing.blocks().map(|(size, _)| size).collect();
            assert_eq!(u32::from(joined) >> (sizes.len() - 1), 0);
            for (index, &size) in sizes.iter().enumerate() {
                if joined >> index & 1 == 1 {
                    assert!(before >= size && sizes[index + 1] == size, "{framing:?}");
                    grouped += 1;
                }
                before = size;
            }
        }
        assert!(grouped > 1000, "{grouped}");
    }
}
