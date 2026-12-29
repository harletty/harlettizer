//! The audio of the downmix: from samples to quantised blocks that fit a number
//! of bits, and back to the samples a decoder makes of them.
//!
//! # The step of each band
//!
//! A line `x` is sent as `q = |x / g|^(3/4)`, and comes back as `g·q^(4/3)`
//! (TS 103 190-1 §5.1.3). One step of `q` is then `4/3·g·q^(1/3)` of `x`, and
//! the error, spread evenly over a step, has a power of a twelfth of its
//! square: `4/27·g^(3/2)·|x|^(1/2)`. [`Track::analyse`] solves that for the `g`
//! that puts the noise of a band at its masking threshold.
//!
//! # The rate
//!
//! One offset moves every step of every signal from there, so that all signals
//! share the bits by how far their noise is over the threshold.
//! [`Downmix::code`] looks for the finest offset that fits by halving. At the far
//! end nothing is left to code, which always fits. On the way there the number of
//! bits mostly falls, but not always: a band also gets finer where one 90 dB
//! louder, whose scale factor held its own up, falls silent. So what is found is
//! an offset that fits beside one that does not.
//!
//! Where bits can be saved ([`crate::reserve`]), a frame takes no more than
//! puts its noise [`ENOUGH`] under the thresholds, unless there is no room to
//! save the rest; and a frame that needs more than its share for that has all
//! there is. An attack in many signals at once takes several shares, and what
//! was before it seldom its own.

use crate::asf::{self, Block, MAX_LINE, MAX_STEP, Weights};
use crate::channels;
use crate::extension::{Above, Extension};
use crate::framing::{MOST_BLOCKS, MOST_CELLS, MOST_INFO_BITS, Size};
use crate::masking::{BANDS, FULL_SCALE, Masking};
use crate::mdct::{self, LINES, Mdct, SPAN, boxed};
use crate::switching::{Cutting, Heard, Switch, Whole};
use crate::temporal::{self, Envelope};
use crate::threads::{both, each_two};
use crate::{FRAME_LENGTH, INPUT_LIMIT, MAX_DOWNMIX, Refused, Shape};
use hz_core::bits::BitWriter;
use std::sync::Arc;

/// The samples of a frame, [`FRAME_LENGTH`] a signal, full scale at 1.
///
/// Any value is taken. One past [`INPUT_LIMIT`] either way, infinite or not, is
/// coded as the limit, and one that is not a number as 0. Between full scale
/// and the limit a sample is coded as it is: whether it clips is for what plays
/// it, after its own gains.
#[derive(Clone, Copy, Debug)]
pub struct Signals<'a> {
    /// In the order of the inputs of A-JOC: that of the routing and of the
    /// metadata, not that of the stream.
    pub full_band: &'a [&'a [f32]],
    /// Coded up to 328 Hz only: `max_sfb` of an LFE has 3 bits.
    pub lfe: Option<&'a [f32]>,
}

/// Bands of an LFE, all that `n_msfbl_bits` can say (TS 103 190-1 table 106).
const LFE_BANDS: usize = 7;

/// How much less noise the LFE is allowed than its thresholds: 20 dB. When there
/// are too few bits all signals give way alike, and its few lines save next to
/// none; but nothing else sounds that low, to hide what is left out.
const LFE_ALLOWED: f64 = 0.01;

/// How much less noise a short block has than it may, 10 dB, if it is beside an
/// attack: no band of it is [`LOUDER`] than the frame, and a moment of it hides
/// less than [`QUIETER`] of what the frame does, or than [`HUSHED`] where a band has
/// little but what quiet hides. When there are too few bits the noise of all goes up
/// alike; that of the block with the attack is hidden, and that before it is what is
/// heard.
///
/// Without such a moment there is no quiet to keep. Where sounds set in all the
/// time, as in applause, those blocks are near half of all, and what they would take
/// is missing in the louder ones, which are heard.
const BESIDE_ATTACK: f64 = 0.1;
const LOUDER: f64 = 2.0;
const QUIETER: f64 = 0.1;
/// What a band may have of the frame's noise, 20 dB less, that says there is an
/// attack elsewhere in the frame, whatever quiet hides in others.
const HUSHED: f64 = 0.01;

/// The scale factor of gain 1, pseudocode 21; four of them double the gain.
const UNIT: f64 = 100.0;

/// What rounds a magnitude to 0 and what to 1 meet halfway between them, at
/// (1/2)^(3/4); the same is then added to all. Of larger magnitudes it rounds a
/// little under halfway, for shorter words.
const ROUND: f32 = 0.405_396_44;

/// Offsets are in this many parts of a scale factor. Bands do not all move at
/// the same one, which makes the steps between offsets small.
const PARTS: f64 = 64.0;

/// The samples kept of a signal: those the blocks of a frame reach, and the frame
/// after them.
const KEPT: usize = SPAN + LINES;

/// One signal, from frame to frame.
///
/// The blocks of a frame overlap with the next frame's, so how that is cut is
/// settled a frame ahead: [`Track::take`].
#[derive(Debug, Clone)]
struct Track {
    /// How many bands may be coded. A signal with fewer than all, the LFE, is in
    /// long blocks only: `mono_data(1)` has no others.
    limit: usize,
    /// The first line of a long block that is not coded, and of shorter ones in
    /// their measure: what is from there on is extended.
    cut: usize,
    samples: Box<[f64; KEPT]>,
    envelope: Envelope,
    /// The last block of the frame before, this frame and the next.
    before: Size,
    now: Cutting,
    next: Cutting,
    /// The spectra of this frame and of the next as one block among long ones,
    /// and what they hide.
    whole: [Box<[f64; LINES]>; 2],
    hides: [Whole; 2],
    /// Of each block, the lines and the noise they may have.
    spectrum: Box<[f64; LINES]>,
    allowed: Box<[[f64; BANDS]; MOST_BLOCKS]>,
    /// In the order of the stream: `|x|^(3/4)` of each line, and −1 for those
    /// under nought, 0 for the others.
    powers: Box<[f32; LINES]>,
    signs: Box<[i16; LINES]>,
    /// The largest of the powers of each cell.
    largest: [f32; MOST_CELLS],
    /// The scale factor of each cell that puts the noise at the threshold.
    wanted: [f64; MOST_CELLS],
    /// The finest one whose largest line has a code, and the one from which
    /// every line is nought; both 0 for a cell without anything to code.
    finest: [i32; MOST_CELLS],
    silent: [i32; MOST_CELLS],
    /// What each cell takes at scale factors that were tried. Those at the end of
    /// a search are beside each other, and have a place each.
    tried: Box<[[Tried; 2]; MOST_CELLS]>,
    block: Block,
    /// What a decoder has put together of the samples this frame reaches.
    timeline: Box<[f64; SPAN]>,
    decoded: Vec<f32>,
    /// What was in the lines from the cut on, if there are any.
    over: Option<Over>,
}

/// A cell quantised with one scale factor.
#[derive(Clone, Copy, Debug)]
struct Tried {
    /// Or one there is not.
    scale_factor: i32,
    peak: u16,
    weights: Weights,
}

impl Tried {
    const NONE: Self = Self {
        scale_factor: -1,
        peak: 0,
        weights: [0; 16],
    };
}

/// The most lines of a cell: a band of 16 in as many blocks.
const MOST_LINES: usize = 256;

/// What a line of a power is coded as, but for its sign: `power * gain + ROUND`
/// without its fraction, and [`MAX_LINE`] at most.
#[inline(always)]
fn magnitude(power: f32, gain: f32) -> i32 {
    const MOST: f32 = MAX_LINE as f32;
    // From here on a number has no fraction, and its last bits are those of the
    // whole number over it.
    const WHOLE: f32 = (1 << 23) as f32;
    let value = power * gain + ROUND;
    let value = if value < MOST { value } else { MOST };
    let nearest = value + WHOLE;
    let over = nearest - WHOLE > value;
    nearest.to_bits() as i32 - WHOLE.to_bits() as i32 - i32::from(over)
}

/// Quantise lines, four by four as every band has them.
#[inline(always)]
fn quantise(powers: &[f32], signs: &[i16], gain: f32, lines: &mut [i16]) {
    let from = powers.chunks_exact(4).zip(signs.chunks_exact(4));
    for (lines, (powers, signs)) in lines.chunks_exact_mut(4).zip(from) {
        for n in 0..4 {
            lines[n] = (magnitude(powers[n], gain) as i16 ^ signs[n]) - signs[n];
        }
    }
}

/// The largest whole number that is not over one, which an `i32` has room for.
#[inline(always)]
fn floor(value: f64) -> i32 {
    // As in [`magnitude`], for either sign.
    const WHOLE: f64 = (3u64 << 51) as f64;
    let nearest = value + WHOLE;
    let over = nearest - WHOLE > value;
    nearest.to_bits() as i32 - i32::from(over)
}

/// What of a signal is not coded, as it would be if nothing was lost.
#[derive(Debug, Clone)]
struct Over {
    /// The lines from the cut on, of each block where it is in the spectrum.
    lines: Box<[f64; LINES]>,
    timeline: Box<[f64; SPAN]>,
    signal: Vec<f32>,
}

impl Over {
    fn new() -> Self {
        Self {
            lines: boxed(),
            timeline: boxed(),
            signal: vec![0.0; LINES],
        }
    }

    /// Take the blocks of a frame.
    fn put(&mut self, blocks: impl Iterator<Item = mdct::Block>, mdct: &mut Mdct) {
        played(&self.lines[..], blocks, &mut self.timeline, mdct);
        for (signal, sample) in self.signal.iter_mut().zip(self.timeline.iter()) {
            *signal = (sample / FULL_SCALE) as f32;
        }
    }
}

/// Put the blocks of a frame into the samples it reaches, after those before:
/// the first [`LINES`] of them are then whole.
fn played(
    spectrum: &[f64],
    blocks: impl Iterator<Item = mdct::Block>,
    timeline: &mut [f64; SPAN],
    mdct: &mut Mdct,
) {
    timeline.copy_within(LINES.., 0);
    timeline[LINES..].fill(0.0);
    for block in blocks {
        mdct.inverse(
            &spectrum[block.start - mdct::FIRST..],
            block,
            &mut timeline[..],
        );
    }
}

/// `g^(−3/4)` for a scale factor.
fn inverse_gain(scale_factor: usize) -> f32 {
    (-0.1875 * (scale_factor as f64 - UNIT)).exp2() as f32
}

/// The noise at an offset over that at none, in power. A step has the power 3/2
/// of the gain, whose scale factors are 1.5 dB apart.
fn noise_over(offset: i32) -> f64 {
    (0.375 * f64::from(offset) / PARTS).exp2()
}

/// Whether a short block has [`BESIDE_ATTACK`], by its [`Envelope::factors`] for
/// a mean. In a band that has next to nothing they may be high for what quiet
/// hides alone. That makes no block loud, but only counts where another band
/// tells of an attack: steady sounds are cut too, and need no less noise.
fn is_beside_attack(
    factors: &[f64; temporal::BANDS],
    mean: &[f64; temporal::BANDS],
    masking: &Masking,
) -> bool {
    if factors.iter().all(|&factor| factor < LOUDER) {
        return has_a_moment_under(QUIETER, factors, mean, masking);
    }
    let mut bands = factors.iter().zip(mean).zip(masking.quiet_sounds());
    let loud = bands.any(|((factor, mean), quiet)| factor * mean >= LOUDER * mean.max(*quiet));
    !loud && has_a_moment_under(HUSHED, factors, mean, masking)
}

/// Whether a block has a moment that hides less than this share of what the whole
/// frame does, in a band where the mean is more than quiet.
fn has_a_moment_under(
    share: f64,
    factors: &[f64; temporal::BANDS],
    mean: &[f64; temporal::BANDS],
    masking: &Masking,
) -> bool {
    let mut bands = factors.iter().zip(mean).zip(masking.quiet_sounds());
    bands.any(|((factor, mean), quiet)| mean > quiet && *factor < share)
}

impl Track {
    fn new(limit: usize, cut: usize) -> Self {
        Self {
            limit,
            cut,
            samples: boxed(),
            envelope: Envelope::new(),
            before: Size::LONG,
            now: Cutting::LONG,
            next: Cutting::LONG,
            whole: [boxed(), boxed()],
            hides: [Whole {
                thresholds: [0.0; BANDS],
                mean: [0.0; temporal::BANDS],
            }; 2],
            spectrum: boxed(),
            allowed: vec![[0.0; BANDS]; MOST_BLOCKS]
                .try_into()
                .expect("as many as asked for"),
            powers: boxed(),
            signs: boxed(),
            largest: [0.0; MOST_CELLS],
            wanted: [0.0; MOST_CELLS],
            finest: [0; MOST_CELLS],
            silent: [0; MOST_CELLS],
            tried: vec![[Tried::NONE; 2]; MOST_CELLS]
                .try_into()
                .expect("as many as asked for"),
            block: Block::new(),
            timeline: boxed(),
            decoded: vec![0.0; LINES],
            over: (cut < LINES).then(Over::new),
        }
    }

    /// Whether it may have short blocks.
    fn switches(&self) -> bool {
        self.limit == BANDS
    }

    /// Take the next frame, and settle how it is cut. `over` is [`Heard::over`].
    fn take(&mut self, samples: &[f32], over: f64, tools: &mut Tools) {
        self.samples.copy_within(LINES.., 0);
        for (kept, &sample) in self.samples[SPAN..].iter_mut().zip(samples) {
            let sample = if sample.is_nan() { 0.0 } else { sample };
            *kept = f64::from(sample.clamp(-INPUT_LIMIT, INPUT_LIMIT)) * FULL_SCALE;
        }
        self.before = self.now.framing.last();
        self.now = self.next;
        self.whole.swap(0, 1);
        self.hides[0] = self.hides[1];
        let Tools {
            mdct,
            masking,
            switch,
            ..
        } = tools;
        let whole = mdct::Block {
            size: Size::LONG,
            start: LINES + mdct::FIRST,
            before: Size::LONG,
            after: Size::LONG,
        };
        mdct.forward(&self.samples[..], whole, &mut self.whole[1][..]);
        // What is not sent hides nothing.
        self.whole[1][Size::LONG.band(self.limit - 1).end..].fill(0.0);
        self.hides[1].thresholds = masking.thresholds(&self.whole[1]);
        self.next = Cutting::LONG;
        if self.switches() {
            self.envelope.advance(&self.samples[..], mdct);
            self.hides[1].mean = self.envelope.mean(whole, mdct);
            let heard = Heard {
                samples: &self.samples[..],
                envelope: &self.envelope,
                whole: &self.hides[1],
                over,
                spectrum: &self.whole[1],
                cut: self.cut,
            };
            self.next = switch.choose(&heard, self.now.framing.last(), mdct, masking);
        }
    }

    /// The blocks of this frame among those around it.
    fn blocks(&self) -> impl Iterator<Item = mdct::Block> + use<> {
        mdct::blocks(self.before, self.now.framing, self.next.framing.first())
    }

    /// Find what each cell of this frame needs.
    fn analyse(&mut self, tools: &mut Tools) {
        let Tools { mdct, masking, .. } = tools;
        for (block, allowed) in self.blocks().zip(self.allowed.iter_mut()) {
            let start = block.start - mdct::FIRST;
            let spectrum = &mut self.spectrum[start..start + block.size.lines()];
            if [block.before, block.after] == [Size::LONG; 2] {
                spectrum.copy_from_slice(&self.whole[0][..]);
            } else {
                mdct.forward(&self.samples[..], block, spectrum);
            }
            spectrum[block.size.band(self.limit.min(block.size.bands()) - 1).end..].fill(0.0);
            let cut = block.size.within(self.cut);
            if let Some(over) = &mut self.over {
                let kept = &mut over.lines[start..start + block.size.lines()];
                kept[..cut].fill(0.0);
                kept[cut..].copy_from_slice(&spectrum[cut..]);
            }
            spectrum[cut..].fill(0.0);
            let Whole { thresholds, mean } = &self.hides[0];
            let mut factors = match self.limit {
                BANDS => self.envelope.factors(block, mean, mdct, masking),
                _ => [1.0; temporal::BANDS],
            };
            if block.size != Size::LONG && is_beside_attack(&factors, mean, masking) {
                factors
                    .iter_mut()
                    .for_each(|factor| *factor *= BESIDE_ATTACK);
            }
            masking.allowed(block.size, thresholds, &factors, allowed);
            if self.limit < BANDS {
                allowed.iter_mut().for_each(|power| *power *= LFE_ALLOWED);
            }
        }
        self.block
            .layout
            .set(self.before, self.now.framing, self.now.joined);
        let layout = &self.block.layout;
        for (index, cell) in layout.cells().iter().enumerate() {
            let band = usize::from(cell.band);
            let mut largest = 0.0f64;
            // One scale factor has to do for the block that needs the finest, by what
            // it hides and what is in it.
            let mut gain = f64::INFINITY;
            for (block, start, lines, at) in layout.places(index) {
                let (allowed, count) = (self.allowed[block][band], lines.len());
                let mut roots = 0.0;
                let to = at..at + lines.len();
                let signs = self.signs[to.clone()].chunks_exact_mut(4);
                let to = self.powers[to].chunks_exact_mut(4).zip(signs);
                // Four by four, as every band has them, but the sum one by one.
                for (four, (powers, signs)) in self.spectrum[start..][lines].chunks_exact(4).zip(to)
                {
                    let mut root = [0.0; 4];
                    let mut power = [0.0; 4];
                    for n in 0..4 {
                        root[n] = four[n].abs().sqrt();
                        power[n] = root[n] * root[n].sqrt();
                        powers[n] = power[n] as f32;
                        signs[n] = -i16::from(four[n] < 0.0);
                    }
                    for n in 0..4 {
                        roots += root[n];
                        largest = if power[n] > largest {
                            power[n]
                        } else {
                            largest
                        };
                    }
                }
                if roots > 0.0 {
                    gain = gain.min(6.75 * allowed * count as f64 / roots);
                }
            }
            self.largest[index] = largest as f32;
            self.tried[index] = [Tried::NONE; 2];
            if largest == 0.0 {
                (self.finest[index], self.silent[index]) = (0, 0);
                continue;
            }
            self.wanted[index] = UNIT + 8.0 / 3.0 * gain.log2();
            // The scale factor that makes a line of a power come to a value.
            let making = |value: f64| UNIT + (largest / value).log2() / 0.1875;
            let last = f64::from(MAX_LINE) + 1.0 - f64::from(ROUND);
            let nought = 1.0 - f64::from(ROUND);
            self.finest[index] = (making(last).ceil() as i32).clamp(0, 255);
            self.silent[index] = (making(nought).floor() as i32 + 1).clamp(0, 255);
        }
    }

    /// The offsets between which something changes.
    fn offsets(&self) -> impl Iterator<Item = (i32, i32)> {
        (0..self.block.layout.cells().len())
            .filter(|&cell| self.silent[cell] > 0)
            .map(|cell| {
                let to = |scale_factor: i32| (f64::from(scale_factor) - self.wanted[cell]) * PARTS;
                (
                    to(self.finest[cell]).floor() as i32,
                    to(self.silent[cell]).ceil() as i32,
                )
            })
    }

    /// Find how the frame is coded with every step this far from the one wanted,
    /// and give the bits of its `sf_data()`. The lines are only made by
    /// [`Self::settle`].
    fn attempt(&mut self, offset: i32, inverse_gains: &[f32; 256]) -> usize {
        let mut chosen = [0; MOST_CELLS];
        let mut coarsest = 0;
        let moved = f64::from(offset) / PARTS;
        let cells = self.block.layout.cells();
        // Both limits are 0 where there is nothing to code.
        let limits = self.finest.iter().zip(&self.silent);
        let wanted = self.wanted.iter().zip(limits);
        for (chosen, (wanted, (&finest, &silent))) in chosen[..cells.len()].iter_mut().zip(wanted) {
            *chosen = floor(wanted + moved).max(finest).min(silent);
            coarsest = coarsest.max(if *chosen < silent { *chosen } else { 0 });
        }
        let mut lines = [0; MOST_LINES];
        for (cell, place) in cells.iter().enumerate() {
            // No two scale factors may be further apart than their difference
            // has a code: 90 dB. The finer one gives way.
            let scale_factor = chosen[cell].max(coarsest - MAX_STEP);
            let silent = scale_factor >= self.silent[cell];
            // All that are silent are one.
            let scale_factor = if silent { 256 } else { scale_factor };
            let tried = &mut self.tried[cell][scale_factor as usize % 2];
            if tried.scale_factor != scale_factor {
                let lines = &mut lines[..usize::from(place.lines)];
                let mut peak = 0;
                if !silent {
                    let gain = inverse_gains[scale_factor as usize];
                    let range = place.range();
                    quantise(&self.powers[range.clone()], &self.signs[range], gain, lines);
                    peak = magnitude(self.largest[cell], gain) as u16;
                }
                *tried = Tried {
                    scale_factor,
                    peak,
                    weights: asf::weights(lines, peak),
                };
            }
            if !silent {
                self.block.scale_factors[cell] = scale_factor as u8;
            }
            self.block.peaks[cell] = tried.peak;
            self.block.weights[cell] = tried.weights;
        }
        self.block.arrange()
    }

    /// Make the lines as they were last tried.
    fn settle(&mut self, inverse_gains: &[f32; 256]) {
        for (cell, place) in self.block.layout.cells().iter().enumerate() {
            let range = place.range();
            let lines = &mut self.block.lines[range.clone()];
            if self.block.peaks[cell] == 0 {
                lines.fill(0);
                continue;
            }
            let gain = inverse_gains[usize::from(self.block.scale_factors[cell])];
            quantise(&self.powers[range.clone()], &self.signs[range], gain, lines);
        }
    }

    /// Whether the frame is anything but coded silence.
    fn active(&self) -> bool {
        self.block.active()
    }

    /// What a decoder makes of the frame: pseudocode 21, then the transforms.
    fn decode(&mut self, tools: &mut Tools) {
        let Tools { tables, mdct, .. } = tools;
        // The spectrum of the input is not needed any more.
        self.spectrum.fill(0.0);
        let layout = &self.block.layout;
        for cell in 0..layout.cells().len() {
            if self.block.peaks[cell] == 0 {
                continue;
            }
            let gain = tables.gains[usize::from(self.block.scale_factors[cell])];
            for (_, start, lines, at) in layout.places(cell) {
                let coded = &self.block.lines[at..at + lines.len()];
                for (x, line) in self.spectrum[start..][lines].iter_mut().zip(coded) {
                    let magnitude = tables.magnitudes[usize::from(line.unsigned_abs())];
                    *x = f64::from(line.signum()) * magnitude * gain;
                }
            }
        }
        let blocks = self.blocks();
        played(&self.spectrum[..], blocks, &mut self.timeline, mdct);
        for (decoded, sample) in self.decoded.iter_mut().zip(self.timeline.iter()) {
            *decoded = (sample / FULL_SCALE) as f32;
        }
        let blocks = self.blocks();
        if let Some(over) = &mut self.over {
            over.put(blocks, mdct);
        }
    }
}

#[derive(Debug, Clone)]
struct Tables {
    /// `q^(4/3)` of each magnitude.
    magnitudes: Vec<f64>,
    /// `sf_gain` of each scale factor, and its power of −3/4.
    gains: Vec<f64>,
    inverse_gains: [f32; 256],
}

/// What a signal is worked on with. What does not change is the same for all.
#[derive(Debug, Clone)]
struct Tools {
    masking: Arc<Masking>,
    mdct: Mdct,
    switch: Switch,
    tables: Arc<Tables>,
}

impl Tools {
    fn new() -> Self {
        Self {
            masking: Arc::new(Masking::new()),
            mdct: Mdct::new(),
            switch: Switch::new(),
            tables: Arc::new(Tables {
                magnitudes: (0..=MAX_LINE)
                    .map(|q| f64::from(q).powf(4.0 / 3.0))
                    .collect(),
                gains: (0..256)
                    .map(|sf| (0.25 * (f64::from(sf) - UNIT)).exp2())
                    .collect(),
                inverse_gains: std::array::from_fn(inverse_gain),
            }),
        }
    }
}

/// The bits a frame may take: `most`, and `least` that would be lost if it took
/// fewer. The two are the same when all frames take the same.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    pub least: usize,
    pub most: usize,
}

impl Budget {
    #[cfg(test)]
    pub fn constant(bits: usize) -> Self {
        Self {
            least: bits,
            most: bits,
        }
    }
}

/// The part of the bits that what is above a crossover takes at the most, one in
/// so many: over that it is told more coarsely.
const MOST_ABOVE: usize = 3;

/// Where a frame is among those that can be decoded on their own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    /// Whether it is one of them.
    pub independent: bool,
    /// Whether the next is.
    pub closes: bool,
}

/// The offset at which noise is so far under the thresholds that less of it is
/// worth less than bits for a frame to come: 24 scale factors, 27 dB of it. That
/// leaves what repeats, like chords, to code finely what it can.
const ENOUGH: i32 = -24 * PARTS as i32;

/// The coarsest offset that ways to cut a frame are weighed at: a scale factor
/// finer than the thresholds ask for. Past it more and more lines come to nought,
/// and what is said of the bits of the others makes short blocks of steady noise
/// that takes as many in long ones.
const COARSEST_WEIGHED: i32 = -(PARTS as i32);

/// Codes the downmix of one stream, frame after frame.
#[derive(Debug, Clone)]
pub(crate) struct Downmix {
    /// One for each track.
    tools: Vec<Tools>,
    /// By input of A-JOC, and the LFE after them.
    tracks: Vec<Track>,
    full_band: usize,
    /// What there is over the crossover, if the stream has one.
    above: Option<Above>,
    /// The fewest bits of what is below: [`Self::least_bits_below`].
    least_below: usize,
    /// The offset the last frame was coded at.
    offset: i32,
    /// The offset every signal of this frame was last tried at, and the bits that
    /// takes. None before the first trial, and after one given up half way.
    applied: Option<(i32, usize)>,
}

impl Downmix {
    pub fn new(shape: Shape, extension: Option<Extension>) -> Self {
        let above = extension.map(|extension| Above::new(extension, shape.downmix()));
        let cut = above.as_ref().map_or(LINES, Above::first_line);
        let lfe = shape.lfe().then(|| Track::new(LFE_BANDS, LINES));
        Self {
            tools: vec![Tools::new(); shape.downmix() + usize::from(shape.lfe())],
            tracks: (0..shape.downmix())
                .map(|_| Track::new(BANDS, cut))
                .chain(lfe)
                .collect(),
            full_band: shape.downmix(),
            above,
            least_below: Self::least_bits_below(shape.downmix(), shape.lfe()),
            offset: 0,
            applied: None,
        }
    }

    /// The bits [`Self::write`] takes for silence, however it is cut: the fewest
    /// that are always enough.
    pub fn least_bits(shape: Shape, extension: Option<Extension>) -> usize {
        let above = extension.map_or(0, |extension| extension.least_bits(shape.downmix()));
        above + Self::least_bits_below(shape.downmix(), shape.lfe())
    }

    fn least_bits_below(signals: usize, lfe: bool) -> usize {
        let tracks = signals + usize::from(lfe);
        channels::activity_bits(std::iter::repeat_n(false, signals))
            + channels::overhead(signals, lfe)
            + signals * MOST_INFO_BITS
            + tracks * Block::new().plan()
    }

    /// Whether these are the signals of a frame. Nothing else is asked of them.
    pub fn check(&self, signals: &Signals) -> Result<(), Refused> {
        let lfe = self.tracks.len() > self.full_band;
        if signals.full_band.len() != self.full_band || signals.lfe.is_some() != lfe {
            return Err(Refused(format!(
                "{} signals{}, for a downmix of {}{}",
                signals.full_band.len(),
                if signals.lfe.is_some() { " + LFE" } else { "" },
                self.full_band,
                if lfe { " + LFE" } else { "" },
            )));
        }
        let mut all = signals.full_band.iter().chain(&signals.lfe);
        match all.find(|signal| signal.len() != LINES) {
            Some(signal) => Err(Refused(format!(
                "{} samples of a signal, in frames of {FRAME_LENGTH}",
                signal.len()
            ))),
            None => Ok(()),
        }
    }

    /// [`Self::analyse`] and [`Self::code`] a frame.
    #[cfg(test)]
    fn code_whole(&mut self, signals: &Signals, budget: Budget, place: Place) -> usize {
        self.analyse(signals, place);
        self.code(budget, place)
    }

    /// Take the next frame, which [`Self::check`] accepts, and find what each part
    /// of it needs, whatever bits there will be. `place` is where it is among those
    /// that can be decoded on their own.
    ///
    /// What [`Self::write`] and [`Self::above`] say of the frame before is gone
    /// after this; [`Self::decoded`] and [`Self::over`] stay.
    pub fn analyse(&mut self, signals: &Signals, place: Place) {
        let Self {
            above,
            tracks,
            tools,
            ..
        } = self;
        let over = noise_over(self.offset.min(COARSEST_WEIGHED));
        both(
            || {
                if let Some(above) = above {
                    above.describe(signals.full_band, place.independent, place.closes);
                }
            },
            || {
                each_two(tracks, tools, |index, track, tools| {
                    // Checked: past those there is the LFE.
                    let samples = signals.full_band.get(index).copied().or(signals.lfe);
                    track.take(samples.expect("a signal a track"), over, tools);
                    track.analyse(tools);
                });
            },
        );
    }

    /// Code the frame last given to [`Self::analyse`], in the same place, so that
    /// [`Self::write`] takes as many bits as this gives. That is at most
    /// `budget.most`, which has to be [`Self::least_bits`] or more.
    pub fn code(&mut self, budget: Budget, place: Place) -> usize {
        let left = budget.most - self.least_below;
        if let Some(above) = &mut self.above {
            let share = (left / MOST_ABOVE).max(above.least_bits());
            above.keep_within(place.independent, place.closes, share);
        }
        self.applied = None;
        // At `silent` no line is left, and any budget is enough for that.
        let (finest, silent) = self
            .tracks
            .iter()
            .flat_map(Track::offsets)
            .reduce(|(from, to), (f, t)| (from.min(f), to.max(t)))
            .unwrap_or_default();
        let enough = ENOUGH.clamp(finest, silent);
        let offset = match self.bits(enough, budget.most) {
            Some(bits) if bits >= budget.least => enough,
            Some(_) => self.finest_within(budget.least, finest, enough),
            // `enough` is known not to fit: there is no need to try it again.
            None => self.between(budget.most, enough, silent),
        };
        let bits = self.bits(offset, budget.most);
        debug_assert!(bits.is_some(), "silence has to fit");
        each_two(&mut self.tracks, &mut self.tools, |_, track, tools| {
            track.settle(&tools.tables.inverse_gains);
            track.decode(tools);
        });
        self.offset = offset;
        bits.unwrap_or(budget.most)
    }

    /// The finest offset found at which the frame fits: `finest`, or one beside
    /// another that does not. At `fitting` it has to.
    fn finest_within(&mut self, budget: usize, finest: i32, fitting: i32) -> i32 {
        if self.bits(finest, budget).is_some() {
            return finest;
        }
        self.between(budget, finest, fitting)
    }

    /// As [`Self::finest_within`], between an offset known not to fit and one
    /// that does.
    fn between(&mut self, budget: usize, mut too_fine: i32, mut fitting: i32) -> i32 {
        while fitting - too_fine > 1 {
            let tried = too_fine + (fitting - too_fine) / 2;
            match self.bits(tried, budget) {
                Some(_) => fitting = tried,
                None => too_fine = tried,
            }
        }
        fitting
    }

    /// Try all signals at an offset, and give the bits that takes if they
    /// are within a budget.
    fn bits(&mut self, offset: i32, budget: usize) -> Option<usize> {
        match self.applied {
            Some((at, bits)) if at == offset => return (bits <= budget).then_some(bits),
            _ => self.applied = None,
        }
        let infos = self.tracks[..self.full_band].iter();
        let lfe = self.tracks.len() > self.full_band;
        let mut bits = channels::overhead(self.full_band, lfe)
            + self.above.as_ref().map_or(0, Above::bits)
            + infos
                .map(|track| track.block.layout.info_bits())
                .sum::<usize>();
        for track in &mut self.tracks {
            bits += track.attempt(offset, &self.tools[0].tables.inverse_gains);
            if bits > budget {
                return None;
            }
        }
        // A signal that falls silent takes bits to say so.
        bits += channels::activity_bits((0..self.full_band).map(|input| self.active(input)));
        self.applied = Some((offset, bits));
        (bits <= budget).then_some(bits)
    }

    /// `b_some_signals_inactive`, `dmx_active_signals_mask[]` and
    /// `var_channel_element()` of the frame last coded, all in the order of the
    /// element.
    pub fn write(&self, out: &mut BitWriter) {
        let (full_band, lfe) = self.tracks.split_at(self.full_band);
        let as_written = channels::inputs_as_written(full_band.len());
        channels::write_activity(as_written.map(|input| self.active(input)), out);
        let mut blocks = [&full_band[0].block; MAX_DOWNMIX];
        for (block, input) in blocks
            .iter_mut()
            .zip(channels::inputs_as_written(full_band.len()))
        {
            *block = &full_band[input].block;
        }
        let lfe = lfe.first().map(|track| &track.block);
        channels::write(&blocks[..full_band.len()], lfe, self.above.as_ref(), out);
    }

    /// Whether a full-band signal is anything but coded silence, under the
    /// crossover or over it.
    fn active(&self, input: usize) -> bool {
        let above = self.above.as_ref();
        self.tracks[input].active() || above.is_some_and(|above| above.active(input))
    }

    /// How many signals there are beside the LFE.
    pub fn full_band(&self) -> usize {
        self.full_band
    }

    /// What there is over the crossover of the frame last coded.
    pub fn above(&self) -> Option<&Above> {
        self.above.as_ref()
    }

    /// What a decoder makes of the frame last coded: each full-band signal by
    /// its input of A-JOC, then the LFE.
    pub fn decoded(&self) -> impl Iterator<Item = &[f32]> {
        self.tracks.iter().map(|track| &track.decoded[..])
    }

    /// What was over the crossover of the full-band signals, at the time of
    /// [`Self::decoded`], where there is one.
    pub fn over(&self) -> impl Iterator<Item = &[f32]> {
        let signals = self.tracks[..self.full_band].iter();
        signals.filter_map(|track| track.over.as_ref().map(|over| &over.signal[..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::Framing;
    use crate::testing::Noise;

    const RATES: [usize; 6] = [1_000, 3_000, 9_000, 18_000, 36_000, 60_000];

    /// Where a frame is says nothing without a crossover.
    const ANYWHERE: Place = Place {
        independent: false,
        closes: false,
    };

    fn mono() -> Downmix {
        Downmix::new(Shape::new(1, 1, false).unwrap(), None)
    }

    /// Code a signal, a budget of bits a frame, and give what comes back in the
    /// time of the input.
    fn round_trip(signal: &[f32], budget: usize) -> Vec<f32> {
        let mut downmix = mono();
        let mut out = Vec::new();
        for frame in signal.chunks_exact(LINES) {
            let signals = Signals {
                full_band: &[frame],
                lfe: None,
            };
            downmix.check(&signals).unwrap();
            downmix.code_whole(&signals, Budget::constant(budget), ANYWHERE);
            let mut written = BitWriter::new();
            downmix.write(&mut written);
            assert!(written.bit_position() <= budget);
            out.extend(downmix.decoded().next().unwrap());
        }
        out.drain(..crate::DELAY);
        out
    }

    /// The lines of the input in the order of the stream.
    fn ordered(track: &Track) -> Vec<f64> {
        let layout = &track.block.layout;
        let mut ordered = vec![0.0; LINES];
        for (_, start, lines, at) in (0..layout.cells().len()).flat_map(|cell| layout.places(cell))
        {
            ordered[at..at + lines.len()].copy_from_slice(&track.spectrum[start..][lines]);
        }
        ordered
    }

    /// A trial that finds a cell as it was tried before says what one says that
    /// has to quantise it, and that is what is written.
    #[test]
    fn what_was_tried_before_is_as_new() {
        let mut tools = Tools::new();
        let mut track = Track::new(BANDS, LINES);
        for (n, frame) in noise(0.5).chunks_exact(LINES).enumerate() {
            let quiet: Vec<f32> = frame.iter().map(|x| x * [1.0, 1e-3][n % 2]).collect();
            track.take(&quiet, 1.0, &mut tools);
            track.analyse(&mut tools);
            for offset in [0, 1500, 700, 300, 500, 400, 450, 425, 412, 418, -900, 415] {
                let bits = track.attempt(offset, &tools.tables.inverse_gains);
                let mut fresh = track.clone();
                fresh.tried.fill([Tried::NONE; 2]);
                assert_eq!(fresh.attempt(offset, &tools.tables.inverse_gains), bits);
                track.settle(&tools.tables.inverse_gains);
                let block = &mut track.block;
                for (cell, peak) in block.layout.cells().iter().zip(block.peaks) {
                    let lines = block.lines[cell.range()].iter();
                    assert_eq!(lines.map(|line| line.unsigned_abs()).max(), Some(peak));
                }
                assert_eq!(block.plan(), bits);
            }
        }
    }

    #[test]
    fn a_floor_is_that_of_the_standard_library() {
        for value in [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            254.999_999,
            -3.000_001,
            -1e6,
        ] {
            assert_eq!(floor(value), f64::floor(value) as i32, "{value}");
        }
    }

    #[test]
    fn a_magnitude_is_what_a_cast_makes() {
        let mut source = Noise::new(8);
        for n in 0..200_000 {
            // Over the largest too, and at whole numbers and beside them.
            let power = (16.0 * source.next()).exp2() as f32;
            let whole = ((n % 9000) as f32 - ROUND).max(0.0);
            for (power, gain) in [
                (power, 0.7),
                (whole, 1.0),
                (whole.next_down().max(0.0), 1.0),
            ] {
                let cast = ((power * gain + ROUND) as i32).min(i32::from(MAX_LINE));
                assert_eq!(magnitude(power, gain), cast, "{power}");
            }
        }
    }

    fn snr(signal: &[f32], decoded: &[f32]) -> f64 {
        let (mut power, mut noise) = (0.0, 0.0);
        for (x, y) in signal.iter().zip(decoded) {
            power += f64::from(*x).powi(2);
            noise += (f64::from(*x) - f64::from(*y)).powi(2);
        }
        10.0 * (power / noise).log10()
    }

    fn noise(level: f64) -> Vec<f32> {
        let mut source = Noise::new(7);
        (0..8 * LINES)
            .map(|_| (level * source.next()) as f32)
            .collect()
    }

    fn tone(level: f64) -> Vec<f32> {
        (0..8 * LINES)
            .map(|n| (level * (0.13 * n as f64).sin()) as f32)
            .collect()
    }

    #[test]
    fn more_bits_come_back_closer() {
        for signal in [
            noise(0.5),
            tone(0.5),
            noise(1.0),
            tone(1.0),
            noise(1e-4),
            tone(1e-4),
        ] {
            let ratios = RATES.map(|bits| snr(&signal, &round_trip(&signal, bits)));
            // Whether the few lines of a tone are close to a step is chance;
            // and over 80 dB the largest line has no finer step.
            let closer = |two: &[f64]| two[1] > two[0] - 2.0 || two[0] > 80.0;
            assert!(ratios.windows(2).all(closer), "{ratios:?}");
            assert!(ratios[3] > ratios[1] + 20.0, "{ratios:?}");
            assert!(ratios[5] > 60.0, "{ratios:?}");
        }
    }

    #[test]
    fn silence_comes_back_as_silence_in_the_fewest_bits() {
        let least = Downmix::least_bits(Shape::new(1, 1, false).unwrap(), None);
        assert!(
            round_trip(&vec![0.0; 3 * LINES], least)
                .iter()
                .all(|&x| x == 0.0)
        );
        // Anything goes in as few, next to nothing of it left.
        assert!(snr(&noise(1.0), &round_trip(&noise(1.0), least)) < 1.0);
    }

    #[test]
    fn what_is_no_sample_is_coded_as_one() {
        let clean = noise(0.5);
        let with = |value: f32| {
            let mut signal = clean.clone();
            signal[LINES + 5] = value;
            round_trip(&signal, 9_000)
        };
        assert_eq!(with(f32::NAN), with(0.0));
        assert_eq!(with(f32::INFINITY), with(INPUT_LIMIT));
        assert_eq!(with(f32::MIN), with(-INPUT_LIMIT));
        for value in [f32::NAN, f32::NEG_INFINITY, 1e-40] {
            assert!(
                round_trip(&vec![value; 3 * LINES], 9_000)
                    .iter()
                    .all(|x| x.is_finite())
            );
        }
    }

    #[test]
    fn a_signal_over_full_scale_is_not_clipped() {
        let signal = tone(4.0);
        let decoded = round_trip(&signal, 36_000);
        assert!(snr(&signal, &decoded) > 60.0);
    }

    /// With a crossover no line over it is coded, however the frame is cut, and
    /// matrices are fitted to what was there.
    #[test]
    fn what_is_over_a_crossover_is_kept_beside_what_is_coded() {
        let shape = Shape::new(1, 1, false).unwrap();
        let extension = Extension::above(12_000);
        // Loud and next to silent in turn, for frames of short blocks.
        let mut signal = noise(0.5);
        for (n, sample) in signal.iter_mut().enumerate() {
            *sample *= [1.0, 1e-3][n / 1700 % 2];
        }
        let play = |bits: usize| {
            let mut downmix = Downmix::new(shape, Some(extension));
            let (mut decoded, mut both) = (Vec::new(), Vec::new());
            let mut short = 0;
            for frame in signal.chunks_exact(LINES) {
                let signals = Signals {
                    full_band: &[frame],
                    lfe: None,
                };
                downmix.code_whole(&signals, Budget::constant(bits), ANYWHERE);
                let track = &downmix.tracks[0];
                for block in track.blocks() {
                    let start = block.start - mdct::FIRST;
                    let above = start + block.size.within(track.cut)..start + block.size.lines();
                    assert!(track.spectrum[above].iter().all(|&line| line == 0.0));
                    short += usize::from(block.size != Size::LONG);
                }
                decoded.extend_from_slice(downmix.decoded().next().unwrap());
                let over = downmix.over().next().unwrap();
                let coded = downmix.decoded().next().unwrap().iter();
                both.extend(coded.zip(over).map(|(coded, over)| coded + over));
            }
            assert!(short > 10);
            let late = crate::DELAY;
            (snr(&signal, &decoded[late..]), snr(&signal, &both[late..]))
        };
        // Half of the noise is above.
        let (decoded, both) = play(60_000);
        assert!(
            (2.0..4.0).contains(&decoded) && both > 40.0,
            "{decoded}, {both}"
        );
        let (decoded, both) = play(3_000);
        assert!(both > decoded + 1.0, "{decoded}, {both}");
    }

    /// No two scale factors are further apart than their difference has a code,
    /// on a spectrum that wants them to be; and a decoder reads the lines back.
    #[test]
    fn a_loud_line_beside_near_silence_can_be_written() {
        use crate::asf::tests::read;
        use crate::framing::tests::read_info;
        use hz_core::bits_read::BitReader;
        let signal: Vec<f32> = (0..3 * LINES)
            .map(|n| 8.0 + 3e-4 * (2.5 * n as f32).sin())
            .collect();
        let mut widest = 0;
        for budget in RATES {
            let mut downmix = Downmix::new(Shape::new(1, 1, false).unwrap(), None);
            for frame in signal.chunks_exact(LINES) {
                let signals = Signals {
                    full_band: &[frame],
                    lfe: None,
                };
                downmix.code_whole(&signals, Budget::constant(budget), ANYWHERE);
                let block = &downmix.tracks[0].block;
                let coded = || {
                    (0..block.layout.cells().len())
                        .filter(|&band| block.peaks[band] > 0)
                        .map(|band| i32::from(block.scale_factors[band]))
                };
                if let (Some(most), Some(least)) = (coded().max(), coded().min()) {
                    widest = widest.max(most - least);
                }
                let mut out = BitWriter::new();
                block.write_info(&mut out);
                block.write(&mut out);
                let bytes = out.padded();
                let mut reader = BitReader::at_bit(&bytes, 0);
                let groups = read_info(&mut reader);
                assert_eq!(read(&groups, &mut reader).0[..], block.lines[..]);
            }
        }
        assert_eq!(widest, MAX_STEP);
    }

    /// With no offset, the noise of each band is about what masking allows it.
    #[test]
    fn the_noise_of_a_band_is_at_its_threshold() {
        let mut tools = Tools::new();
        let mut track = Track::new(BANDS, LINES);
        for frame in noise(0.5).chunks_exact(LINES).take(5) {
            track.take(frame, 1.0, &mut tools);
            track.analyse(&mut tools);
        }
        track.attempt(0, &tools.tables.inverse_gains);
        track.settle(&tools.tables.inverse_gains);
        let ordered = ordered(&track);
        let layout = &track.block.layout;
        for (index, cell) in layout.cells().iter().enumerate() {
            // Enough lines for a mean to say something.
            if cell.lines < 32 {
                continue;
            }
            let gain = (0.25 * (f64::from(track.block.scale_factors[index]) - UNIT)).exp2();
            let error = |n: usize| {
                let quantised = f64::from(track.block.lines[n]);
                ordered[n] - quantised.signum() * quantised.abs().powf(4.0 / 3.0) * gain
            };
            let noise = cell.range().map(|n| error(n).powi(2)).sum::<f64>();
            let blocks = layout.places(index).map(|place| place.0);
            let allowed = blocks.map(|block| track.allowed[block][usize::from(cell.band)]);
            let allowed = allowed.fold(f64::INFINITY, f64::min);
            let ratio = noise / f64::from(cell.lines) / allowed;
            assert!((0.3..3.0).contains(&ratio), "{cell:?}: {ratio}");
        }
    }

    /// Blocks that share a scale factor differ in what they hide and in what is in them,
    /// as where a sound dies away and the next one starts. None has much more noise than
    /// it hides, and the one that needs the finest step has about that.
    #[test]
    fn no_block_of_a_group_is_over_its_threshold() {
        let mut tools = Tools::new();
        let mut track = Track::new(BANDS, LINES);
        let mut source = Noise::new(11);
        let bursts: Vec<f32> = (0..600 * LINES)
            .map(|n| (0.5 * source.next() * (-((n % 3_001) as f64) / 300.0).exp()) as f32)
            .collect();
        let mut ratios = Vec::new();
        for frame in bursts.chunks_exact(LINES) {
            track.take(frame, 1.0, &mut tools);
            track.analyse(&mut tools);
            track.attempt(0, &tools.tables.inverse_gains);
            track.settle(&tools.tables.inverse_gains);
            let ordered = ordered(&track);
            let layout = &track.block.layout;
            for (index, cell) in layout.cells().iter().enumerate() {
                let gain = tools.tables.gains[usize::from(track.block.scale_factors[index])];
                let over = layout.places(index).map(|(block, _, lines, at)| {
                    let error = |n: usize| {
                        let q = f64::from(track.block.lines[n]);
                        (ordered[n] - q.signum() * q.abs().powf(4.0 / 3.0) * gain).powi(2)
                    };
                    let noise: f64 = (at..at + lines.len()).map(error).sum();
                    noise / lines.len() as f64 / track.allowed[block][usize::from(cell.band)]
                });
                // Enough lines for a mean to say something, and any of them coded.
                let over: Vec<f64> = over.collect();
                let lines = usize::from(cell.lines) / over.len();
                if over.len() > 1 && lines >= 16 && track.block.peaks[index] > 1 {
                    ratios.push(over.into_iter().fold(0.0, f64::max));
                }
            }
        }
        assert!(ratios.len() > 100, "{}", ratios.len());
        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        let most = ratios.iter().copied().fold(0.0, f64::max);
        assert!((0.65..1.0).contains(&mean) && most < 1.6, "{mean}, {most}");
    }

    /// A sound over the bands of an LFE is not sent, and has its noise hidden by
    /// nothing.
    #[test]
    fn what_an_lfe_leaves_out_hides_nothing() {
        let allowed = |over: f32| {
            let (mut tools, mut track) = (Tools::new(), Track::new(LFE_BANDS, LINES));
            let sine = |n: usize, hz: f32| (n as f32 * hz * std::f32::consts::TAU / 48_000.0).sin();
            let signal: Vec<f32> = (0..5 * LINES)
                .map(|n| 0.05 * sine(n, 60.0) + over * sine(n, 500.0))
                .collect();
            for frame in signal.chunks_exact(LINES) {
                track.take(frame, 1.0, &mut tools);
                track.analyse(&mut tools);
            }
            let hidden = &track.hides[0].thresholds;
            for (allowed, hidden) in track.allowed[0].iter().zip(hidden).take(LFE_BANDS) {
                assert!(*allowed < 0.011 * hidden, "{allowed} of {hidden}");
            }
            track.allowed[0]
        };
        let (alone, beside) = (allowed(0.0), allowed(0.5));
        for band in 0..LFE_BANDS {
            assert!(beside[band] < 1.5 * alone[band], "{band}");
        }
    }

    /// An attack is in short blocks and what is steady in long ones, wherever in
    /// a frame it sets in; and either way what goes in comes out.
    #[test]
    fn an_attack_is_cut_out_of_its_frame() {
        for attack in (3 * LINES..4 * LINES).step_by(97) {
            let mut signal: Vec<f32> = noise(0.5);
            signal[..attack].fill(0.0);
            let mut downmix = mono();
            let mut framings = Vec::new();
            for frame in signal.chunks_exact(LINES) {
                let signals = Signals {
                    full_band: &[frame],
                    lfe: None,
                };
                downmix.code_whole(&signals, Budget::constant(9_000), ANYWHERE);
                framings.push(downmix.tracks[0].now.framing);
            }
            let short = framings.iter().filter(|framing| !framing.is_long());
            assert!((1..=2).contains(&short.count()), "{attack}: {framings:?}");
            let decoded = round_trip(&signal, 60_000);
            assert!(snr(&signal, &decoded) > 50.0, "{attack}");
        }
    }

    /// Coarse steps have frames cut short, which takes more bits, and so coarser
    /// steps yet: a stretch of them must not keep steady noise in short blocks.
    #[test]
    fn steady_noise_goes_back_to_long_blocks() {
        for bits in [1_000, 2_000, 3_000, 4_000, 9_000] {
            let mut downmix = mono();
            let mut source = Noise::new(5);
            let mut short = 0;
            for n in 0..60 {
                let frame: Vec<f32> = (0..LINES).map(|_| 0.2 * source.next() as f32).collect();
                let signals = Signals {
                    full_band: &[&frame],
                    lfe: None,
                };
                // Next to nothing for a while.
                let bits = if (5..10).contains(&n) { 500 } else { bits };
                downmix.code_whole(&signals, Budget::constant(bits), ANYWHERE);
                let long = downmix.tracks[0].now.framing.is_long();
                short += usize::from(n >= 20 && !long);
            }
            assert!(short <= 4, "{short} of 40 at {bits} bits");
        }
    }

    /// The noise that short blocks beside an attack do without is no reason for a long
    /// one, in which it would be heard before the attack: not of small ones either.
    #[test]
    fn a_small_attack_is_cut_out_of_its_frame_too() {
        let quieter = 10f64.powf(-14.0 / 20.0);
        let (mut noise, mut signal) = (0.0, 0.0);
        for attack in (4 * LINES..5 * LINES).step_by(128) {
            let mut source = Noise::new(attack as u64);
            let level = |n| if n < attack { 0.3 * quieter } else { 0.3 };
            let samples: Vec<f32> = (0..8 * LINES)
                .map(|n| (level(n) * source.next()) as f32)
                .collect();
            let decoded = round_trip(&samples, 12_000);
            // From 20 to 3 ms before it.
            for n in attack - 960..attack - 144 {
                noise += f64::from(samples[n] - decoded[n]).powi(2);
                signal += f64::from(samples[n]).powi(2);
            }
        }
        let ratio = 10.0 * (signal / noise).log10();
        assert!(ratio > 27.0, "{ratio}");
    }

    /// Where sounds set in all the time there is no quiet between them to keep, and
    /// they are not coded worse for it.
    #[test]
    fn what_is_between_claps_takes_nothing_from_them() {
        let mut source = Noise::new(3);
        let mut samples = vec![0.0f32; 40 * LINES];
        // Eighty a second, that die away in 4 ms.
        for clap in 0..samples.len() / 600 {
            let from = clap * 600 + (150.0 * (1.0 + source.next())) as usize;
            let level = 0.3 + 0.2 * source.next();
            for (n, sample) in samples[from..].iter_mut().take(960).enumerate() {
                *sample += (level * (-(n as f64) / 200.0).exp() * source.next()) as f32;
            }
        }
        let ratio = snr(&samples, &round_trip(&samples, 1_200));
        assert!(ratio > 1.3, "{ratio}");
    }

    /// What a frame hides is what it has itself, not the one before or after,
    /// however it is cut.
    #[test]
    fn the_thresholds_of_a_frame_are_its_own() {
        let (mut tools, mut track) = (Tools::new(), Track::new(BANDS, LINES));
        let frames = noise(0.5);
        let frames = frames.chunks_exact(LINES).enumerate();
        let signal: Vec<f32> = frames
            .flat_map(|(n, frame)| frame.iter().map(move |x| x * [1.0, 0.7, 0.4][n % 3]))
            .collect();
        let samples: Vec<f64> = signal.iter().map(|&x| f64::from(x) * FULL_SCALE).collect();
        let whole = mdct::Block {
            size: Size::LONG,
            start: mdct::FIRST,
            before: Size::LONG,
            after: Size::LONG,
        };
        let mut spectrum = boxed();
        for (n, frame) in signal.chunks_exact(LINES).enumerate() {
            track.take(frame, 1.0, &mut tools);
            // The frame is one behind what was given, and its block reaches one
            // further back.
            if n >= 2 {
                let own = &samples[(n - 2) * LINES..n * LINES];
                tools.mdct.forward(own, whole, &mut spectrum[..]);
                let own = tools.masking.thresholds(&spectrum);
                assert_eq!(own, track.hides[0].thresholds, "{n}");
            }
        }
    }

    /// Blocks before an attack in a few bands have less noise than they may,
    /// though the others have nothing but quiet in all of the frame.
    #[test]
    fn what_quiet_hides_is_no_attack() {
        let (mut tools, mut track) = (Tools::new(), Track::new(BANDS, LINES));
        // Just behind the middle of the last frame that is analysed.
        let attack = 4 * LINES + 128;
        let turn = std::f64::consts::TAU * 440.0 / f64::from(crate::SAMPLE_RATE);
        let signal: Vec<f32> = (0..6 * LINES)
            .map(|n| {
                let risen = (n.saturating_sub(attack) as f64 / 129.0).min(1.0);
                ((0.01 + 0.8 * risen) * (turn * n as f64).sin()) as f32
            })
            .collect();
        let quarter = Size::HALF[1];
        for frame in signal.chunks_exact(LINES) {
            track.next = Cutting {
                framing: Framing::halves(quarter, quarter),
                joined: 0,
            };
            track.take(frame, 1.0, &mut tools);
        }
        track.analyse(&mut tools);
        let Whole { thresholds, mean } = &track.hides[0];
        // Those of the first half.
        for (index, block) in track.blocks().take(4).enumerate() {
            let envelope = &track.envelope;
            let factors = envelope.factors(block, mean, &tools.mdct, &tools.masking);
            assert!(factors.iter().any(|&factor| factor >= LOUDER), "{index}");
            let mut less = [0.0; BANDS];
            let beside = factors.map(|factor| factor * BESIDE_ATTACK);
            let masking = &tools.masking;
            masking.allowed(block.size, thresholds, &beside, &mut less);
            assert_eq!(track.allowed[index], less, "{index}");
        }
    }

    #[test]
    fn noise_goes_as_the_offset_says() {
        // 12 dB of gain, and one and a half times that of noise.
        let more = noise_over(8 * PARTS as i32);
        assert_eq!((noise_over(0), more), (1.0, 8.0));
        let mut tools = Tools::new();
        let mut track = Track::new(BANDS, LINES);
        for frame in noise(0.5).chunks_exact(LINES).take(4) {
            track.take(frame, 1.0, &mut tools);
            track.analyse(&mut tools);
        }
        let ordered = ordered(&track);
        let mut error = |offset: i32| -> f64 {
            track.attempt(offset, &tools.tables.inverse_gains);
            track.settle(&tools.tables.inverse_gains);
            let cells = track.block.layout.cells().iter().enumerate();
            let of = |(index, cell): (usize, &crate::framing::Cell)| {
                let gain = tools.tables.gains[usize::from(track.block.scale_factors[index])];
                cell.range()
                    .map(|n| {
                        let q = f64::from(track.block.lines[n]);
                        let x = q.signum() * q.abs().powf(4.0 / 3.0) * gain;
                        (ordered[n] - x).powi(2)
                    })
                    .sum::<f64>()
            };
            cells.map(of).sum()
        };
        let ratio = error(-8 * PARTS as i32) / error(-16 * PARTS as i32);
        assert!((6.0..11.0).contains(&ratio), "{ratio}");
    }

    /// With too few bits for an attack, what goes wrong is behind it.
    #[test]
    fn the_noise_of_an_attack_is_not_before_it() {
        for attack in (4 * LINES..5 * LINES).step_by(311) {
            let mut signal = noise(0.5);
            signal[..attack].iter_mut().for_each(|x| *x *= 1e-3);
            let decoded = round_trip(&signal, 3_000);
            let error = |from: usize, to: usize| {
                let of = |n: usize| f64::from(signal[n] - decoded[n]).powi(2);
                (from..to).map(of).sum::<f64>() / (to - from) as f64
            };
            // The last 3 ms are hidden by the attack itself.
            let (before, after) = (
                error(attack - 960, attack - 144),
                error(attack, attack + 960),
            );
            assert!(before < 1e-5 * after, "{attack}: {}", before / after);
        }
    }

    /// §§6.2.3.4 and 6.2.4.4 of TS 103 190-2 with the reader of the block
    /// tests: each signal is where the order of the element says, and so is the
    /// flag of one that is silent.
    #[test]
    fn the_element_is_read_back_signal_by_signal() {
        use crate::asf::tests::read;
        use crate::framing::tests::read_info;
        use hz_core::bits_read::BitReader;
        let shapes = [(1, true), (2, false), (3, true), (4, false), (7, true)];
        let with_silence = shapes.into_iter().flat_map(|(count, lfe)| {
            let each = (0..count).map(Some).chain([None]);
            each.map(move |silent| (count, lfe, silent))
        });
        for (full_band, lfe, silent) in with_silence {
            let mut downmix = Downmix::new(Shape::new(full_band, 1, lfe).unwrap(), None);
            let samples: Vec<Vec<f32>> = (0..=full_band)
                .map(|n| tone(0.5).iter().map(|x| x / (n + 1) as f32).collect())
                .collect();
            let mut frames: Vec<&[f32]> = samples.iter().map(|s| &s[..LINES]).collect();
            let silence = [0.0; LINES];
            if let Some(silent) = silent {
                frames[silent] = &silence;
            }
            // What goes in is coded with the frame after it.
            for _ in 0..2 {
                downmix.code_whole(
                    &Signals {
                        full_band: &frames[..full_band],
                        lfe: lfe.then_some(frames[full_band]),
                    },
                    Budget::constant(40_000),
                    ANYWHERE,
                );
            }
            let mut out = BitWriter::new();
            downmix.write(&mut out);
            let length = out.bit_position();
            let bytes = out.padded();
            let mut reader = BitReader::at_bit(&bytes, 0);
            let mut get = |bits| reader.get(bits).unwrap() as usize;
            let some_inactive = get(1) == 1;
            assert_eq!(some_inactive, silent.is_some());
            let mask: Vec<bool> = (0..full_band)
                .map(|_| !some_inactive || get(1) == 1)
                .collect();
            assert_eq!(get(1), 0); // var_codec_mode
            let mut found = Vec::new();
            if lfe {
                let bands = get(3);
                found.push((full_band, read(&[(LINES, 1, bands)], &mut reader).0));
            }
            let order: Vec<usize> = channels::inputs_as_written(full_band).collect();
            for (index, inputs) in order.chunks(2).enumerate() {
                let mut get = |bits| reader.get(bits).unwrap() as usize;
                let last_pair = full_band % 2 == 1 && index + 1 == full_band / 2;
                assert!(!last_pair || get(1) == 0); // var_coding_config
                // b_enable_mdct_stereo_proc, or spec_frontend of the one alone.
                assert_eq!(get(1), 0);
                let infos: Vec<_> = inputs.iter().map(|_| read_info(&mut reader)).collect();
                for (&input, groups) in inputs.iter().zip(infos) {
                    found.push((input, read(&groups, &mut reader).0));
                }
            }
            assert_eq!(found.len(), downmix.tracks.len());
            // The mask goes by the signals as they were just read, less the LFE.
            for ((input, _), active) in found.iter().skip(lfe.into()).zip(mask) {
                assert_eq!(
                    active,
                    Some(*input) != silent,
                    "{full_band} signals, {input}"
                );
            }
            for (input, lines) in found {
                assert_eq!(lines.iter().any(|&line| line != 0), Some(input) != silent);
                assert_eq!(lines[..], downmix.tracks[input].block.lines[..]);
            }
            assert!(reader.get(1).is_err() || length % 8 != 0);
        }
    }

    /// However many signals fall silent for want of bits, the flags that say so
    /// are among the bits counted.
    #[test]
    fn a_downmix_keeps_to_its_budget_with_its_mask() {
        let shape = Shape::new(9, 1, true).unwrap();
        let least = Downmix::least_bits(shape, None);
        let samples: Vec<Vec<f32>> = (0..10)
            .map(|n| noise(10f64.powi(-n / 2))[..LINES].to_vec())
            .collect();
        let frames: Vec<&[f32]> = samples.iter().map(|s| &s[..]).collect();
        let mut masks = 0;
        for budget in (least..least + 400).step_by(7) {
            let mut downmix = Downmix::new(shape, None);
            for _ in 0..2 {
                downmix.code_whole(
                    &Signals {
                        full_band: &frames[..9],
                        lfe: Some(frames[9]),
                    },
                    Budget::constant(budget),
                    ANYWHERE,
                );
            }
            let mut out = BitWriter::new();
            downmix.write(&mut out);
            assert!(out.bit_position() <= budget, "{budget}");
            let active = downmix.tracks[..9].iter().filter(|t| t.active()).count();
            masks += usize::from((1..9).contains(&active));
        }
        assert!(masks > 0, "some signals silent and some not");
    }

    #[test]
    fn an_lfe_has_its_own_band_limit() {
        let mut downmix = Downmix::new(Shape::new(1, 1, true).unwrap(), None);
        let (silence, loud) = (vec![0.0; LINES], noise(1.0));
        for (index, frame) in loud.chunks_exact(LINES).enumerate() {
            downmix.code_whole(
                &Signals {
                    full_band: &[&silence],
                    lfe: Some(frame),
                },
                Budget::constant(20_000),
                ANYWHERE,
            );
            assert_eq!(
                downmix.tracks[1].block.limit(),
                if index > 0 { 7 } else { 0 }
            );
        }
        assert!(downmix.decoded().next().unwrap().iter().all(|&x| x == 0.0));
        assert!(downmix.decoded().nth(1).unwrap().iter().any(|&x| x != 0.0));
    }

    #[test]
    fn signals_of_another_shape_are_refused() {
        let downmix = mono();
        let (whole, short) = (vec![0.0; LINES], vec![0.0; LINES - 1]);
        let check = |full_band: &[&[f32]], lfe| downmix.check(&Signals { full_band, lfe }).is_ok();
        assert!(check(&[&whole], None));
        assert!(!check(&[&short], None));
        assert!(!check(&[], None));
        assert!(!check(&[&whole, &whole], None));
        assert!(!check(&[&whole], Some(&whole)));
    }
}
