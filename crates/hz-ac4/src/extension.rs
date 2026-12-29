//! What a stream says of the spectrum above its crossover, found in the signal.
//!
//! Each signal goes through the filter bank a decoder has, in its time, and what
//! is over the crossover there is described as [`crate::aspx`] can:
//!
//! - **Where the envelopes end**, by the shortest description: samples of a
//!   subband taken as Gaussian about a level cost the logarithm of that level
//!   each, and a level costs [`LEVEL_COST`]. Splitting at an attack saves far
//!   more than it costs, splitting noise never does. What follows the interval
//!   is known, so that an attack just after the frame is found as well.
//! - **How noisy it is**, by what a prediction from the slots before leaves, the
//!   one a decoder has to take tones off with. The same is known of the
//!   subbands that will be copied: tones are taken off them, and noise is added,
//!   for as much to be left as in the original.
//! - **Tones** that stand where a copy has none.

use crate::aspx::{
    self, Config, Envelope, Floor, Framing, Groups, Interval, MOST_ENVELOPES, MOST_FLOOR,
    MOST_FLOORS, MOST_GROUPS, MOST_LEVEL, MOST_NOISE_GROUPS, MOST_PAST, QMF_SLOTS, SLOTS, Told,
};
use crate::extender::{self, BACK, Complex, Covariance, FRAME as FRAME_SLOTS, KNOWN, MOST_BOOST};
use crate::masking::FULL_SCALE;
use crate::near;
use crate::qmf::{Analysis, SUBBANDS, Slot};
use crate::scratch::Scratch;
use crate::threads::each;
use crate::{FRAME_LENGTH, INPUT_LIMIT, MAX_DOWNMIX, SAMPLE_RATE, channels};
use hz_core::bits::BitWriter;

/// Up to where the spectrum is coded; what is above is extended from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extension {
    config: Config,
    drawn: Option<u64>,
}

/// The width of a subband, in hertz.
const WIDTH: u32 = SAMPLE_RATE / 2 / SUBBANDS as u32;

impl Extension {
    /// The lowest and the highest crossover there can be, in hertz.
    pub const CROSSOVERS: std::ops::RangeInclusive<u32> = 6_750..=21_000;

    /// With the crossover nearest a frequency, of those there can be.
    pub fn above(hertz: u32) -> Self {
        let apart = |subband: &u8| (u32::from(*subband) * WIDTH).abs_diff(hertz);
        let crossover = Config::crossovers().min_by_key(apart);
        let config = crossover.and_then(Config::from);
        Self {
            config: config.expect("each of them starts a group"),
            drawn: None,
        }
    }

    /// For checks of the syntax: levels are measured on the signal, and all else
    /// is drawn, so that everything a frame can say is said.
    pub fn drawn(self, seed: u64) -> Self {
        Self {
            drawn: Some(seed),
            ..self
        }
    }

    /// The first frequency that is not coded, in hertz.
    pub fn crossover(&self) -> u32 {
        self.groups().crossover() as u32 * WIDTH
    }

    pub fn groups(&self) -> Groups {
        Groups::new(self.config)
    }

    /// The most bits that [`Above`] takes when it has nothing to say.
    pub(crate) fn least_bits(self, signals: usize) -> usize {
        // An independent frame says where it starts; one that has to say so for
        // the frame before is never independent. This does both.
        let framing = one_envelope(0, true);
        let mut signal = Interval::silent(framing);
        let groups = self.groups();
        signal.settle(None, &groups);
        let told: [Told; MAX_DOWNMIX] = [(&signal, None); MAX_DOWNMIX];
        let mut out = BitWriter::new();
        write_config(self.config, signals, true, &mut out);
        for pair in told[..signals].chunks(2) {
            aspx::write(self.config, &groups, pair, &mut out);
        }
        out.bit_position()
    }
}

/// One envelope from where the interval before ended to the end of the frame.
fn one_envelope(start: usize, open: bool) -> Framing {
    match open {
        true => Framing::uneven(&[start, SLOTS], 0, true, false).expect("any start can be told"),
        false => Framing::even(1),
    }
}

/// `aspx_config()` in an independent frame, and `companding_control()`, which
/// leaves everything as it is.
fn write_config(config: Config, signals: usize, independent: bool, out: &mut BitWriter) {
    if independent {
        config.write(out);
    }
    if signals <= 5 {
        if signals > 1 {
            out.put(1, 1); // sync_flag: one for all
        }
        out.put(1, 0); // b_compand_on
        out.put(1, 0); // b_compand_avg
    }
}

const FRAME: usize = FRAME_LENGTH as usize;
/// Samples that the slots of a decoder are off those of the frames given:
/// 352, and what the transform is late, on the grid of slots.
const OFFSET: usize = 32;
/// An interval starts this many slots before the frame given with it.
const LEAD: usize = 43;
/// The slots that are kept: those a prediction looks back at, and from the start
/// of the interval to the end of what was given.
const KEPT: usize = BACK + LEAD + FRAME_SLOTS;

/// How far the framing looks, in A-SPX slots: what is after the interval is
/// weighed as one envelope up to there.
const HORIZON: usize = SLOTS + 8;

/// What a level of an envelope costs, in the nats that a complex sample costs
/// by its energy. A level takes two or three bits.
const LEVEL_COST: f64 = 3.0;

/// The energy under which nothing is told apart: 90 dB under full scale.
const QUIET: f64 = FULL_SCALE * FULL_SCALE * 64.0 * 32.0 * 1e-9;

/// What a prediction leaves of noise: two coefficients fitted to 19 samples.
const LEFT_OF_NOISE: f64 = 0.9;
/// How much less may be left of a copy than of the original.
const AS_NOISY: f64 = 0.08;
/// The most noise over the copy.
const MOST_NOISE: f64 = 4.0;
/// What is left at most of a group that is a tone, and at least of a copy that
/// does not do for it. The first is more lenient with a tone that goes on.
const LEFT_OF_TONE: f64 = 0.1;
const LEFT_OF_ONGOING: f64 = 0.2;
const LEFT_OF_POOR_COPY: f64 = 0.5;
/// What a group has of a tone of the one beside it, at most: the filters of the
/// bank are not that sharp.
const LEAKED: f64 = 0.1;

/// Draws for [`Extension::drawn`].
#[derive(Clone, Debug)]
struct Draw(u64);

impl Draw {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % end
    }

    /// Any framing that can come after one, and be followed.
    fn framing(&mut self, start: usize, open: bool, closes: bool) -> Framing {
        loop {
            let envelopes = 1 + self.below(MOST_ENVELOPES);
            if !open && (closes || envelopes == 1) {
                return Framing::even(1 << self.below(3));
            }
            let opens = !closes && self.below(2) == 0;
            let mut borders = [0; MOST_ENVELOPES + 1];
            let borders = &mut borders[..=envelopes];
            borders[0] = start;
            for border in &mut borders[1..envelopes] {
                *border = start + 1 + self.below(SLOTS + 2);
            }
            borders[envelopes] = SLOTS + usize::from(opens) * self.below(MOST_PAST + 1);
            borders[1..].sort_unstable();
            let left = self.below(envelopes.min(4));
            if let Some(framing) = Framing::uneven(borders, left, open, opens) {
                return framing;
            }
        }
    }

    fn change(&mut self, interval: &mut Interval, groups: &Groups) {
        interval.whitening = std::array::from_fn(|_| self.below(4) as u8);
        interval.tones = match self.below(3) {
            0 => self.below(1 << Groups::count(groups.signal(true))) as u32,
            _ => 0,
        };
    }
}

/// One signal, from frame to frame.
#[derive(Clone, Debug)]
struct Signal {
    bank: Analysis,
    /// Samples that make no slot yet.
    rest: [f32; OFFSET],
    /// The first is [`BACK`] slots before the interval.
    slots: Vec<Slot>,
    now: Interval,
    before: Interval,
    chirps: [f64; MOST_NOISE_GROUPS],
    costs: Box<Costs>,
}

/// The part of a stream above the crossover, frame after frame.
#[derive(Clone, Debug)]
pub(crate) struct Above {
    extension: Extension,
    groups: Groups,
    least: usize,
    signals: Vec<Signal>,
    draw: Option<Draw>,
    /// The parts of the last frame, which are apart in the element, each with
    /// its bits; what comes after them is whatever fills a byte.
    config: Part,
    data: Part,
}

#[derive(Clone, Debug)]
struct Part {
    out: Scratch,
    bits: usize,
}

impl Part {
    fn new() -> Self {
        Self {
            out: Scratch::new(PART_ROOM),
            bits: 0,
        }
    }

    fn set(&mut self, write: impl FnOnce(&mut BitWriter)) {
        self.out.clear();
        write(&mut self.out);
        self.bits = self.out.bit_position();
        self.out.align_to(8);
    }

    fn write(&self, out: &mut BitWriter) {
        out.put_bits(self.out.bytes(), self.bits);
    }
}

/// Bytes that no frame's part takes.
const PART_ROOM: usize = 4096;

/// How a frame is described, from the best to what always fits.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Effort {
    Whole,
    /// One envelope of the coarser groups, and nothing beside.
    Coarse,
    Nothing,
}

impl Above {
    pub fn new(extension: Extension, signals: usize) -> Self {
        let signal = Signal {
            bank: Analysis::default(),
            rest: [0.0; OFFSET],
            slots: vec![[(0.0, 0.0); SUBBANDS]; KEPT],
            now: Interval::silent(Framing::even(1)),
            before: Interval::silent(Framing::even(1)),
            chirps: [0.0; MOST_NOISE_GROUPS],
            costs: Box::new(Costs::new()),
        };
        Self {
            groups: extension.groups(),
            least: extension.least_bits(signals),
            extension,
            signals: vec![signal; signals],
            draw: extension.drawn.map(|seed| Draw(seed | 1)),
            config: Part::new(),
            data: Part::new(),
        }
    }

    /// The bits that are always enough: [`Extension::least_bits`].
    pub fn least_bits(&self) -> usize {
        self.least
    }

    /// The first line of a long block that is not coded.
    pub fn first_line(&self) -> usize {
        self.groups.crossover() * FRAME / SUBBANDS
    }

    pub fn groups(&self) -> &Groups {
        &self.groups
    }

    /// What the last frame says of each signal, in the order of the inputs.
    pub fn intervals(&self) -> impl Iterator<Item = &Interval> {
        self.signals.iter().map(|signal| &signal.now)
    }

    /// Whether anything is there of a signal in the last frame.
    pub fn active(&self, signal: usize) -> bool {
        let envelopes = self.signals[signal].now.envelopes();
        envelopes
            .iter()
            .any(|envelope| envelope.levels.iter().any(|&level| level > 0))
    }

    /// Describe the next frame, in `most` bits at the most if that is
    /// [`Extension::least_bits`] or more. `closes` is whether the interval has to
    /// end with its frame, for the next to be independent.
    #[cfg(test)]
    pub fn code(&mut self, signals: &[&[f32]], independent: bool, closes: bool, most: usize) {
        self.describe(signals, independent, closes);
        self.keep_within(independent, closes, most);
    }

    /// Describe the next frame as well as can be, in whatever bits that takes.
    pub fn describe(&mut self, signals: &[&[f32]], independent: bool, closes: bool) {
        each(&mut self.signals, |index, signal| {
            signal.take(signals[index]);
            std::mem::swap(&mut signal.before, &mut signal.now);
        });
        let config = self.extension.config;
        let signals = self.signals.len();
        self.config
            .set(|out| write_config(config, signals, independent, out));
        self.tell(Effort::Whole, independent, closes);
    }

    /// Have the frame last described take `most` bits at the most, if that is
    /// [`Extension::least_bits`] or more. Its place is that it was described for.
    pub fn keep_within(&mut self, independent: bool, closes: bool, most: usize) {
        for effort in [Effort::Coarse, Effort::Nothing] {
            if self.bits() <= most {
                break;
            }
            self.tell(effort, independent, closes);
        }
        for signal in &mut self.signals {
            let (mode, before) = (signal.now.whitening, signal.before.whitening);
            for (group, chirp) in signal.chirps.iter_mut().enumerate() {
                *chirp = extender::chirp(mode[group], before[group], *chirp);
            }
        }
    }

    /// Describe the slots last taken with some effort.
    fn tell(&mut self, effort: Effort, independent: bool, closes: bool) {
        let config = self.extension.config;
        let groups = &self.groups;
        let say = |signal: &mut Signal, draw: Option<&mut Draw>| {
            signal.now = signal.interval(groups, effort, closes, draw);
            let before = (!independent).then_some(&signal.before);
            signal.now.settle(before, groups);
        };
        match &mut self.draw {
            // Numbers are drawn in the order of the signals.
            Some(draw) => {
                let signals = self.signals.iter_mut();
                signals.for_each(|signal| say(signal, Some(draw)));
            }
            None => each(&mut self.signals, |_, signal| say(signal, None)),
        }
        let signals = &self.signals;
        self.data.set(|out| {
            let mut told = [None; MAX_DOWNMIX];
            let order = channels::inputs_as_written(signals.len());
            for (told, input) in told.iter_mut().zip(order) {
                let signal = &signals[input];
                let before = (!independent).then_some(&signal.before);
                *told = Some((&signal.now, before));
            }
            for pair in told[..signals.len()].chunks(2) {
                let first = pair[0].expect("as many as there are signals");
                let second = pair.last().copied().flatten().unwrap_or(first);
                let pair = &[first, second][..pair.len()];
                aspx::write(config, groups, pair, out);
            }
        });
    }

    /// The bits of [`Self::write_config`] and [`Self::write`].
    pub fn bits(&self) -> usize {
        self.config.bits + self.data.bits
    }

    /// What comes after `var_codec_mode`.
    pub fn write_config(&self, out: &mut BitWriter) {
        self.config.write(out);
    }

    /// `aspx_data_2ch()` of each pair of the element, and `aspx_data_1ch()` of
    /// the odd one.
    pub fn write(&self, out: &mut BitWriter) {
        self.data.write(out);
    }
}

fn energy(slots: &[Slot], subbands: std::ops::Range<usize>) -> f64 {
    let mut sum = 0.0;
    for slot in slots {
        for &x in &slot[subbands.clone()] {
            sum += extender::power(x);
        }
    }
    sum
}

/// The slots of [`Signal::slots`] that A-SPX slots of the interval are.
fn kept(slots: std::ops::Range<usize>) -> std::ops::Range<usize> {
    BACK + QMF_SLOTS * slots.start..BACK + QMF_SLOTS * slots.end
}

/// `2·log2(energy / 64)`, pseudocode 82 the other way.
fn level_of(energy: f64) -> i8 {
    let level = 2.0 * (energy / 64.0).max(1.0).log2();
    level.round().min(MOST_LEVEL.into()) as i8
}

/// The levels of an envelope over some slots, for a decoder to play the energy
/// there is in each group.
///
/// A level is of a subband. Where a tone is added it has that of one, and the
/// others of its group next to nothing, so that the group is too quiet by its
/// width. The limiter then makes all of its own group, which is several of
/// these, louder by one factor, up to what is wanted in all: the levels are
/// what comes out right after it. One group is to be in one of the limiter's if
/// there is a tone, see [`parted`]; otherwise that makes nothing louder.
fn levels(
    slots: &[Slot],
    groups: &Groups,
    high: bool,
    tones: u32,
    floors: &[i8; MOST_NOISE_GROUPS],
) -> [i8; MOST_GROUPS] {
    let borders = groups.signal(high);
    let mut there = [0.0; MOST_GROUPS];
    // How many subbands as loud as the level a decoder makes of each group.
    let mut made = [0.0; MOST_GROUPS];
    for (group, borders) in borders.windows(2).enumerate() {
        there[group] = energy(slots, borders[0]..borders[1]) / slots.len() as f64;
        let wide = (borders[1] - borders[0]) as f64;
        let within = |tone: &usize| (borders[0]..borders[1]).contains(&groups.tone(*tone));
        let fine = 0..Groups::count(groups.signal(true));
        let tones = fine.filter(|tone| tones >> tone & 1 == 1).filter(within);
        made[group] = match tones.count() as f64 {
            0.0 => wide,
            // The tones, noise beside them, and the copy that is as loud as it.
            count => {
                let ratio = extender::noise_ratio(floors[groups.noise_group(borders[0])]);
                (count + ratio * (2.0 * wide - count)) / (1.0 + ratio)
            }
        };
    }
    let mut levels = [0; MOST_GROUPS];
    for limited in groups.limiter().windows(2) {
        let within = |group: &usize| (limited[0]..limited[1]).contains(&borders[*group]);
        let (mut wanted, mut all) = (0.0, 0.0);
        for group in (0..Groups::count(borders)).filter(within) {
            let wide = (borders[group + 1] - borders[group]) as f64;
            wanted += there[group] * wide / made[group];
            all += there[group];
        }
        let louder = match all > 0.0 {
            true => (wanted / all).clamp(1.0, MOST_BOOST),
            false => 1.0,
        };
        for group in (0..Groups::count(borders)).filter(within) {
            levels[group] = level_of(there[group] / (made[group] * louder));
        }
    }
    levels
}

/// Whether each group is in one of the limiter's. The finer ones are. With a
/// crossover at 7500 or 7875 Hz one of the coarser is in two, and one level
/// cannot make up for what the limiter does in the one and not in the other.
fn parted(groups: &Groups, high: bool) -> bool {
    let borders = groups.signal(high);
    let limiter = groups.limiter();
    limiter.iter().all(|border| borders.contains(border))
}

/// Pseudocode 83 the other way.
fn floor_of(ratio: f64) -> i8 {
    let floor = 6.0 - ratio.max(1e-12).log2();
    floor.round().clamp(0.0, MOST_FLOOR.into()) as i8
}

/// What a prediction takes and leaves, of subbands together.
#[derive(Clone, Copy, Default)]
struct Predicted {
    energy: f64,
    left: f64,
}

impl Predicted {
    fn add(&mut self, energy: f64, left: f64) {
        self.energy += energy;
        self.left += left;
    }

    /// What is left, of 1: all if there is nothing.
    fn share(&self) -> f64 {
        match self.energy > 0.0 {
            true => (self.left / self.energy).min(1.0),
            false => 1.0,
        }
    }
}

/// A subband above the crossover: the original, and the copy made of another
/// by each mode of the inverse filtering.
#[derive(Clone, Copy)]
struct Subband {
    original: Predicted,
    copies: [Predicted; 4],
}

impl Signal {
    fn take(&mut self, samples: &[f32]) {
        let clean = |&x: &f32| {
            let x = if x.is_nan() { 0.0 } else { x };
            x.clamp(-INPUT_LIMIT, INPUT_LIMIT) * FULL_SCALE as f32
        };
        self.slots.copy_within(FRAME_SLOTS.., 0);
        let (whole, rest) = samples.split_at(FRAME - OFFSET);
        let mut samples = self.rest.iter().copied().chain(whole.iter().map(clean));
        for slot in &mut self.slots[KEPT - FRAME_SLOTS..] {
            let pcm = std::array::from_fn(|_| samples.next().unwrap_or(0.0));
            *slot = self.bank.slot(&pcm);
        }
        for (kept, sample) in self.rest.iter_mut().zip(rest) {
            *kept = clean(sample);
        }
    }

    /// What there is to say of the frame, after [`Self::before`].
    fn interval(
        &mut self,
        groups: &Groups,
        effort: Effort,
        closes: bool,
        mut draw: Option<&mut Draw>,
    ) -> Interval {
        let open = self.before.framing().opens();
        let start = self.before.framing().span().end - SLOTS;
        let one = (one_envelope(start, open), [false; MOST_ENVELOPES]);
        if effort == Effort::Nothing {
            return Interval::silent(one.0);
        }
        let (framing, mut high) = match (effort, &mut draw) {
            (Effort::Whole, Some(draw)) => {
                let framing = draw.framing(start, open, closes);
                let first = draw.below(2) == 0;
                let even = framing.is_even();
                let high = |_| if even { first } else { draw.below(2) == 0 };
                (framing, std::array::from_fn(high))
            }
            (Effort::Whole, None) => {
                self.costs.weigh(&self.slots, groups, start, open);
                self.costs.best(start, open, closes)
            }
            _ => one,
        };
        let none = [MOST_FLOOR; MOST_NOISE_GROUPS];
        let mut floors = [none; MOST_FLOORS];
        let mut whitening = [0; MOST_NOISE_GROUPS];
        let mut tones = 0;
        if effort == Effort::Whole {
            (whitening, floors[0], tones) = self.texture(groups, framing.span());
            floors[1] = floors[0];
            if tones != 0 && draw.is_none() && !parted(groups, false) {
                high = [true; MOST_ENVELOPES];
            }
        }
        let envelopes: [Envelope; MOST_ENVELOPES] = std::array::from_fn(|index| {
            let levels = match index < framing.envelopes() {
                true => {
                    let slots = &self.slots[kept(framing.envelope(index))];
                    levels(slots, groups, high[index], tones, &floors[0])
                }
                false => [0; MOST_GROUPS],
            };
            Envelope::new(high[index], levels)
        });
        if let Some(draw) = &mut draw {
            floors = std::array::from_fn(|_| {
                std::array::from_fn(|_| draw.below(1 + MOST_FLOOR as usize) as i8)
            });
        }
        let mut interval = Interval::new(
            framing,
            &envelopes[..framing.envelopes()],
            &floors.map(Floor::new)[..framing.floors()],
        );
        (interval.whitening, interval.tones) = (whitening, tones);
        if let (Effort::Whole, Some(draw)) = (effort, draw) {
            draw.change(&mut interval, groups);
        }
        interval
    }

    /// Each of the finer groups, as one subband, over the A-SPX slots `span`.
    fn fine(
        &self,
        groups: &Groups,
        span: std::ops::Range<usize>,
    ) -> [Option<Subband>; MOST_GROUPS] {
        let mut fine = [const { None }; MOST_GROUPS];
        let borders = groups.signal(true).windows(2);
        for (fine, borders) in fine.iter_mut().zip(borders) {
            let within = groups.noise_group(borders[0]);
            let before = self.before.whitening[within];
            let chirps =
                [0, 1, 2, 3].map(|mode| extender::chirp(mode, before, self.chirps[within]));
            let sources = groups.sources().skip(borders[0] - groups.crossover());
            let subbands = sources
                .take(borders[1] - borders[0])
                .map(|(to, from)| self.subband(to, from, &chirps, kept(span.clone())));
            *fine = subbands.reduce(Subband::with);
        }
        fine
    }

    /// The modes of the inverse filtering, the noise floor and the tones of an
    /// interval of the A-SPX slots `span`: what comes after it is of the next.
    fn texture(
        &self,
        groups: &Groups,
        span: std::ops::Range<usize>,
    ) -> ([u8; MOST_NOISE_GROUPS], [i8; MOST_NOISE_GROUPS], u32) {
        let mut whitening = [0; MOST_NOISE_GROUPS];
        let mut floors = [MOST_FLOOR; MOST_NOISE_GROUPS];
        let mut tones = 0;
        let fine = self.fine(groups, span.clone());
        let energy_of = |index: usize| -> f64 {
            let fine = fine.get(index).and_then(Option::as_ref);
            fine.map_or(0.0, |fine| fine.original.energy)
        };
        for group in 0..Groups::count(groups.noise()) {
            let within = groups.noise()[group]..groups.noise()[group + 1];
            let mut all: Option<Subband> = None;
            let mut with_tone = Predicted::default();
            for (index, borders) in groups.signal(true).windows(2).enumerate() {
                let Some(fine) = fine[index].filter(|_| within.contains(&borders[0])) else {
                    continue;
                };
                let ongoing = self.before.tones >> index & 1 == 1;
                let most = if ongoing {
                    LEFT_OF_ONGOING
                } else {
                    LEFT_OF_TONE
                };
                let count = span.len() * (borders[1] - borders[0]);
                let energy = fine.original.energy;
                let beside = energy_of(index.wrapping_sub(1)).max(energy_of(index + 1));
                if energy > (QUIET * count as f64).max(LEAKED * beside)
                    && fine.original.share() < most
                    && fine.copies[0].share() > LEFT_OF_POOR_COPY
                {
                    tones |= 1 << index;
                    with_tone.add(energy, fine.original.left);
                    continue;
                }
                all = Some(match all {
                    Some(all) => all.with(fine),
                    None => fine,
                });
            }
            let mut ratio = 0.0;
            if let Some(all) = all {
                let wanted = all.original.share();
                let copies = all.copies.map(|copy| copy.share());
                let enough = |&mode: &usize| copies[mode] >= wanted - AS_NOISY;
                let noisiest = || (0..4).max_by(|&a, &b| copies[a].total_cmp(&copies[b]));
                let mode = (0..4).find(enough).or_else(noisiest).unwrap_or(0);
                whitening[group] = mode as u8;
                let lacking = wanted - copies[mode];
                if lacking > AS_NOISY {
                    // Of what mix of the copy and noise as much is left; where
                    // it nears noise, that is told apart by next to nothing.
                    let over = (LEFT_OF_NOISE - wanted).max(0.0) + 2.0 * AS_NOISY;
                    ratio = (lacking / over).min(MOST_NOISE);
                }
            }
            if with_tone.energy > 0.0 {
                // Beside a tone there would be as much of it under the tone.
                ratio = with_tone.share();
            }
            floors[group] = floor_of(ratio);
        }
        (whitening, floors, tones)
    }

    fn column(&self, subband: usize) -> [Complex; KNOWN] {
        std::array::from_fn(|slot| self.slots[slot][subband])
    }

    /// What is left of each in the slots `span`. A decoder takes off the copy
    /// what goes on in all it knows, whatever of that the interval has.
    fn subband(
        &self,
        to: usize,
        from: usize,
        chirps: &[f64; 4],
        span: std::ops::Range<usize>,
    ) -> Subband {
        let original = Covariance::over(&self.column(to), span.clone());
        let source = self.column(from);
        let copied = Covariance::over(&source, span);
        let prediction = Covariance::new(&source).prediction();
        let left = |covariance: &Covariance| covariance.left(covariance.prediction());
        // As loud as the original, as a decoder makes it.
        let left_of_copy = left(&copied);
        let copies = chirps.map(|chirp| {
            let filter = extender::whitened(prediction, chirp);
            let energy = copied.left(filter);
            // What cannot be predicted stays that.
            Predicted {
                energy,
                left: left_of_copy.min(energy),
            }
        });
        Subband {
            original: Predicted {
                energy: original.energy(),
                left: left(&original),
            },
            copies,
        }
    }
}

impl Subband {
    fn with(mut self, other: Self) -> Self {
        self.original
            .add(other.original.energy, other.original.left);
        for (copy, other) in self.copies.iter_mut().zip(other.copies) {
            copy.add(other.energy, other.left);
        }
        self
    }
}

/// What an envelope from a slot to another costs, with the coarser and with the
/// finer groups.
///
/// Of the thousands of ways to cut an interval all but a few cost far more than
/// the best. So all are weighed by costs that are [`NEAR`] the true ones, and the
/// true ones are only worked out for those that may be the best.
#[derive(Clone, Debug)]
struct Costs {
    groups: [usize; 2],
    /// By group: the samples it has in a slot, and its energy up to each slot.
    wide: [[f64; MOST_GROUPS]; 2],
    sums: [[[f64; HORIZON + 1]; MOST_GROUPS]; 2],
    /// Near the cost, of the better of the two; without end for an envelope that
    /// no way to cut the interval has.
    near: [[f64; HORIZON + 1]; HORIZON],
}

/// How far off the near cost of a way to cut an interval is at most: the
/// logarithm is by [`near::OFF`], for each of some thousand samples.
const NEAR: f64 = 1e6 * near::OFF;

/// Borders told from one side: the last is where they end.
type Steps = ([usize; 4], usize);

/// How many borders can be told from one side.
const MOST_TOLD: usize = 3;
/// How far from the next one each can be.
const TOLD: [usize; 4] = [2, 4, 6, 8];

/// The way to cut an interval that costs least of those seen. Of two at one cost
/// it is the first.
struct Best {
    cost: f64,
    framing: Framing,
    /// The resolution of all envelopes, if they are even.
    even: Option<bool>,
}

/// Where the borders told from the end may be, and what is the least they and
/// what comes after them are near: by how many there are at most, and the first.
type Closing = [[f64; SLOTS + MOST_PAST + 1]; MOST_TOLD + 1];

impl Costs {
    fn new() -> Self {
        Self {
            groups: [0; 2],
            wide: [[0.0; MOST_GROUPS]; 2],
            sums: [[[0.0; HORIZON + 1]; MOST_GROUPS]; 2],
            near: [[0.0; HORIZON + 1]; HORIZON],
        }
    }

    /// For the ways to cut an interval from slot `first` on, that is `open` or not.
    fn weigh(&mut self, slots: &[Slot], groups: &Groups, first: usize, open: bool) {
        let mut near = [[[f64::INFINITY; HORIZON + 1]; HORIZON]; 2];
        for (index, high) in [false, true].into_iter().enumerate() {
            let borders = groups.signal(high);
            self.groups[index] = Groups::count(borders);
            let near = &mut near[index];
            let level = self.levels(index);
            for (from, row) in near[..=SLOTS + MOST_PAST]
                .iter_mut()
                .enumerate()
                .skip(first)
            {
                match reached(first, open, from) {
                    true => row[from + 1..SLOTS + MOST_PAST + 1].fill(level),
                    false => TOLD.iter().for_each(|long| {
                        if let Some(near) = row[..=SLOTS + MOST_PAST].get_mut(from + long) {
                            *near = level;
                        }
                    }),
                }
                if from >= SLOTS {
                    row[HORIZON] = level;
                }
            }
            for (group, borders) in borders.windows(2).enumerate() {
                let wide = (QMF_SLOTS * (borders[1] - borders[0])) as f64;
                self.wide[index][group] = wide;
                let sums = &mut self.sums[index][group];
                sums[first] = 0.0;
                for slot in first..HORIZON {
                    let slots = &slots[kept(slot..slot + 1)];
                    sums[slot + 1] = sums[slot] + energy(slots, borders[0]..borders[1]);
                }
                let counts: [f64; HORIZON] = std::array::from_fn(|n| wide * (n + 1) as f64);
                let shares = counts.map(f64::recip);
                let of = |from: usize, to: usize| {
                    let long = to - from - 1;
                    counts[long] * near::ln((sums[to] - sums[from]) * shares[long] + QUIET)
                };
                const END: usize = SLOTS + MOST_PAST;
                for from in first..END {
                    let row = &mut near[from];
                    if reached(first, open, from) {
                        let ends = row[from + 1..=END].iter_mut().zip(&sums[from + 1..=END]);
                        for ((near, sum), (count, share)) in ends.zip(counts.iter().zip(&shares)) {
                            *near += count * near::ln((sum - sums[from]) * share + QUIET);
                        }
                    } else if from + TOLD[3] <= END {
                        let more = TOLD.map(|long| of(from, from + long));
                        for (long, more) in TOLD.iter().zip(more) {
                            row[from + long] += more;
                        }
                    } else {
                        let ends = TOLD.map(|long| from + long).into_iter();
                        ends.filter(|&to| to <= END)
                            .for_each(|to| row[to] += of(from, to));
                    }
                }
                for (from, row) in near.iter_mut().enumerate().take(END + 1).skip(SLOTS) {
                    row[HORIZON] += of(from, HORIZON);
                }
            }
        }
        let [low, high] = near;
        for (near, (low, high)) in self.near.iter_mut().zip(low.iter().zip(&high)).skip(first) {
            for (near, (low, high)) in near.iter_mut().zip(low.iter().zip(high)) {
                *near = if high < low { *high } else { *low };
            }
        }
    }

    /// What the levels of an envelope cost.
    fn levels(&self, of: usize) -> f64 {
        LEVEL_COST * self.groups[of] as f64
    }

    /// The cost with one of the resolutions.
    fn of(&self, of: usize, from: usize, to: usize) -> f64 {
        let groups = self.sums[of].iter().zip(&self.wide[of]);
        let groups = groups.take(self.groups[of]);
        groups.fold(self.levels(of), |cost, (sums, wide)| {
            let count = wide * (to - from) as f64;
            let mean = (sums[to] - sums[from]) / count;
            cost + count * (mean + QUIET).ln()
        })
    }

    /// The better of the two resolutions.
    fn either(&self, from: usize, to: usize) -> (f64, bool) {
        let [low, high] = [0, 1].map(|of| self.of(of, from, to));
        (low.min(high), high < low)
    }

    /// The framing that costs least, and the resolution of its envelopes.
    fn best(&self, start: usize, open: bool, closes: bool) -> (Framing, [bool; MOST_ENVELOPES]) {
        let mut best = Best {
            cost: f64::INFINITY,
            framing: one_envelope(start, open),
            even: None,
        };
        // Nothing but even envelopes goes from one end of a frame to the other.
        let uneven = open || !closes;
        let most_left = if open { MOST_TOLD } else { 0 };
        let closing = self.closing(closes);
        let going = self.going(most_left, &closing);
        let mut least = if uneven {
            going[0][start]
        } else {
            f64::INFINITY
        };
        let evens = [1, 2, 4].map(|envelopes| {
            let long = SLOTS / envelopes;
            let of = |n: usize| self.near[n * long][(n + 1) * long];
            // With the better resolution of each, which is no more than with one.
            (0..envelopes).map(of).sum::<f64>() + self.near[SLOTS][HORIZON]
        });
        if !open {
            for (envelopes, near) in [1, 2, 4].into_iter().zip(evens) {
                if near <= least + 2.0 * NEAR {
                    self.even(envelopes, &mut best);
                }
            }
            least = least.min(best.cost);
        }
        if uneven && going[0][start] <= least + 2.0 * NEAR {
            let search = Search {
                costs: self,
                start,
                open,
                closes,
                most_left,
                going: &going,
                most: least + 2.0 * NEAR,
            };
            search.left(start, ([0; 4], 0), 0.0, &mut best);
        }
        let high = |index: usize| match best.even {
            Some(high) => high,
            None if index < best.framing.envelopes() => {
                let slots = best.framing.envelope(index);
                self.either(slots.start, slots.end).1
            }
            None => false,
        };
        (best.framing, std::array::from_fn(high))
    }

    /// Even envelopes, with either resolution for all.
    fn even(&self, envelopes: usize, best: &mut Best) {
        let long = SLOTS / envelopes;
        let after = self.either(SLOTS, HORIZON).0;
        for high in [false, true] {
            let of = |n: usize| self.of(usize::from(high), n * long, (n + 1) * long);
            let cost = (0..envelopes).map(of).sum::<f64>() + after;
            if cost < best.cost {
                *best = Best {
                    cost,
                    framing: Framing::even(envelopes),
                    even: Some(high),
                };
            }
        }
    }

    /// See [`Closing`].
    fn closing(&self, closes: bool) -> Closing {
        let mut least = [[f64::INFINITY; SLOTS + MOST_PAST + 1]; MOST_TOLD + 1];
        let (most_past, most_right) = if closes {
            (0, 0)
        } else {
            (MOST_PAST, MOST_TOLD)
        };
        for end in SLOTS..=SLOTS + most_past {
            // What comes after is one envelope, whatever the interval ends at.
            least[0][end] = self.near[end][HORIZON];
        }
        for right in 1..=MOST_TOLD {
            least[right] = least[right - 1];
            if right > most_right {
                continue;
            }
            for from in 1..SLOTS + MOST_PAST {
                for to in TOLD.map(|long| from + long) {
                    if let Some(rest) = least[right - 1].get(to) {
                        least[right][from] = least[right][from].min(self.near[from][to] + rest);
                    }
                }
            }
        }
        least
    }

    /// The least that all from a border on is near, by how many borders were told
    /// from the start up to there.
    fn going(&self, most: usize, closing: &Closing) -> Closing {
        let mut least = [[f64::INFINITY; SLOTS + MOST_PAST + 1]; MOST_TOLD + 1];
        for left in (0..=most).rev() {
            let right = MOST_TOLD.min(MOST_ENVELOPES - 1 - left);
            for from in 0..SLOTS + MOST_PAST {
                let ends = self.near[from].iter().zip(&closing[right]);
                let ends = ends.skip(from + 1).map(|(near, rest)| near + rest);
                let mut all = ends.fold(f64::INFINITY, f64::min);
                if left < most {
                    for to in TOLD.map(|long| from + long) {
                        if to < SLOTS + MOST_PAST {
                            all = all.min(self.near[from][to] + least[left + 1][to]);
                        }
                    }
                }
                least[left][from] = all;
            }
        }
        least
    }
}

/// Whether an envelope that starts at a slot may be of any length: the interval
/// starts there, or a border told from its start is there. All others have a
/// length that can be told.
fn reached(start: usize, open: bool, slot: usize) -> bool {
    slot == start || open && (slot - start).is_multiple_of(2)
}

/// Goes through the ways to cut an interval that are near the best, in one order.
struct Search<'a> {
    costs: &'a Costs,
    start: usize,
    open: bool,
    closes: bool,
    /// How many borders may be told from the start.
    most_left: usize,
    going: &'a Closing,
    /// What the near cost of one that may be the best is at most.
    most: f64,
}

impl Search<'_> {
    /// Every way to go on from a border, told from the start, by envelopes of a
    /// length that can be told. `near` is the near cost of what is before it.
    fn left(&self, from: usize, taken: Steps, near: f64, best: &mut Best) {
        if near + self.going[taken.1][from] > self.most {
            return;
        }
        let most_past = if self.closes { 0 } else { MOST_PAST };
        for end in SLOTS..=SLOTS + most_past {
            let near = near + self.costs.near[end][HORIZON];
            self.right((from, taken), end, (end, ([0; 4], 0)), near, best);
        }
        if taken.1 == self.most_left {
            return;
        }
        for to in TOLD.map(|long| from + long) {
            if to < SLOTS + MOST_PAST {
                let near = near + self.costs.near[from][to];
                self.left(to, told(taken, to), near, best);
            }
        }
    }

    /// Every way to go back from the end, the same way.
    fn right(
        &self,
        left: (usize, Steps),
        end: usize,
        (from, taken): (usize, Steps),
        near: f64,
        best: &mut Best,
    ) {
        let (middle, lefts) = left;
        // An envelope costs something, however short.
        if near > self.most || from <= middle || lefts.1 + taken.1 >= MOST_ENVELOPES {
            return;
        }
        if near + self.costs.near[middle][from] <= self.most {
            self.take(lefts, end, taken, best);
        }
        if self.closes || taken.1 == MOST_TOLD {
            return;
        }
        for to in TOLD.map(|long| from.saturating_sub(long)) {
            if to > 0 {
                let near = near + self.costs.near[to][from];
                self.right(left, end, (to, told(taken, to)), near, best);
            }
        }
    }

    /// Work out what a way costs.
    fn take(&self, left: Steps, end: usize, right: Steps, best: &mut Best) {
        let either = |from: usize, to: usize| self.costs.either(from, to).0;
        // In this order, on which the last bits of the sum hang.
        let (mut cost, mut middle) = (0.0, self.start);
        for &to in &left.0[..left.1] {
            cost += either(middle, to);
            middle = to;
        }
        let (mut more, mut to) = (either(end, HORIZON), end);
        for &from in &right.0[..right.1] {
            more += either(from, to);
            to = from;
        }
        let cost = cost + more + either(middle, to);
        if cost >= best.cost {
            return;
        }
        let mut borders = [self.start; MOST_ENVELOPES + 1];
        let count = left.1 + right.1 + 1;
        borders[1..=left.1].copy_from_slice(&left.0[..left.1]);
        borders[count] = end;
        for (n, &border) in right.0[..right.1].iter().enumerate() {
            borders[count - 1 - n] = border;
        }
        // An interval that ends with its frame, with no border told from there,
        // need not leave the next one open.
        let opens = !self.closes && !(self.open && end == SLOTS && right.1 == 0);
        let framing = Framing::uneven(&borders[..=count], left.1, self.open, opens);
        debug_assert!(framing.is_some(), "{borders:?}");
        if let Some(framing) = framing {
            *best = Best {
                cost,
                framing,
                even: None,
            };
        }
    }
}

/// Borders with one more.
fn told(mut taken: Steps, border: usize) -> Steps {
    taken.0[taken.1] = border;
    taken.1 += 1;
    taken
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const FRAMES: usize = 24;
    /// Where the interval of frame `n` starts, in samples: that many before
    /// the frame, but for what the bank is late.
    const BEFORE: isize = (LEAD * SUBBANDS) as isize;

    fn noise(level: f32) -> impl FnMut() -> f32 {
        let mut state = 0x2545_f491u32;
        move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            level * (state as f32 / u32::MAX as f32 * 2.0 - 1.0)
        }
    }

    fn tone(hz: f64, level: f64) -> impl Fn(usize) -> f32 {
        move |n| (level * (TAU * hz * n as f64 / f64::from(SAMPLE_RATE)).sin()) as f32
    }

    /// What is said of one signal, frame after frame, the first of which and
    /// every eighth is independent.
    fn said(crossover: u32, most: usize, mut signal: impl FnMut(usize) -> f32) -> Vec<Interval> {
        let mut above = Above::new(Extension::above(crossover), 1);
        let frames = (0..FRAMES).map(|frame| {
            let samples: Vec<f32> = (0..FRAME).map(|n| signal(frame * FRAME + n)).collect();
            let samples = [&samples[..]];
            let (independent, closes) = (frame % 8 == 0, frame % 8 == 7);
            above.code(&samples, independent, closes, most);
            assert!(above.bits() <= most.max(above.least_bits()));
            let interval = above.intervals().next().expect("one signal").clone();
            assert!(!(closes && interval.framing().opens()));
            interval
        });
        frames.collect()
    }

    impl Costs {
        /// [`Self::best`], by the true costs of all there are.
        fn exhaustive(
            &self,
            start: usize,
            open: bool,
            closes: bool,
        ) -> (Framing, [bool; MOST_ENVELOPES]) {
            // What comes after is one envelope, whatever the interval ends at.
            let after = |end: usize| self.either(end, HORIZON).0;
            let mut best = (f64::INFINITY, one_envelope(start, open), None);
            if !open {
                for envelopes in [1, 2, 4] {
                    let long = SLOTS / envelopes;
                    for high in [false, true] {
                        let of = |n: usize| self.of(usize::from(high), n * long, (n + 1) * long);
                        let cost = (0..envelopes).map(of).sum::<f64>() + after(SLOTS);
                        if cost < best.0 {
                            best = (cost, Framing::even(envelopes), Some(high));
                        }
                    }
                }
            }
            // Nothing but even envelopes goes from one end of a frame to the other.
            if open || !closes {
                let most_past = if closes { 0 } else { MOST_PAST };
                let mut from_start = |left: Steps, cost: f64| {
                    let (before, lefts) = left;
                    let middle = if lefts == 0 { start } else { before[lefts - 1] };
                    for end in SLOTS..=SLOTS + most_past {
                        let mut from_end = |right: Steps, more: f64| {
                            let (after_middle, rights) = right;
                            let to = if rights == 0 {
                                end
                            } else {
                                after_middle[rights - 1]
                            };
                            if to <= middle || lefts + rights >= MOST_ENVELOPES {
                                return;
                            }
                            let cost = cost + more + self.either(middle, to).0;
                            if cost >= best.0 {
                                return;
                            }
                            let mut borders = [start; MOST_ENVELOPES + 1];
                            let count = lefts + rights + 1;
                            borders[1..=lefts].copy_from_slice(&before[..lefts]);
                            borders[count] = end;
                            for (n, &border) in after_middle[..rights].iter().enumerate() {
                                borders[count - 1 - n] = border;
                            }
                            let borders = &borders[..=count];
                            // An interval that ends with its frame, with no border
                            // told from there, need not leave the next one open.
                            let opens = !closes && !(open && end == SLOTS && rights == 0);
                            if let Some(framing) = Framing::uneven(borders, lefts, open, opens) {
                                best = (cost, framing, None);
                            }
                        };
                        let most = if closes { 0 } else { 3 };
                        self.steps(end, false, most, ([0; 4], 0), after(end), &mut from_end);
                    }
                };
                let most = if open { 3 } else { 0 };
                self.steps(start, true, most, ([0; 4], 0), 0.0, &mut from_start);
            }
            let (_, framing, even) = best;
            let high = |index: usize| match even {
                Some(high) => high,
                None if index < framing.envelopes() => {
                    let slots = framing.envelope(index);
                    self.either(slots.start, slots.end).1
                }
                None => false,
            };
            (framing, std::array::from_fn(high))
        }

        /// Every way to go on from a border by envelopes of a length that can be
        /// told, forwards or back, with what it costs.
        fn steps(
            &self,
            from: usize,
            forwards: bool,
            most: usize,
            taken: Steps,
            cost: f64,
            visit: &mut impl FnMut(Steps, f64),
        ) {
            visit(taken, cost);
            if taken.1 == most {
                return;
            }
            for long in [2, 4, 6, 8] {
                let to = match forwards {
                    true => Some(from + long).filter(|&to| to < SLOTS + MOST_PAST),
                    false => from.checked_sub(long).filter(|&to| to > 0),
                };
                let Some(to) = to else { continue };
                let more = self.either(from.min(to), from.max(to)).0;
                let mut taken = taken;
                taken.0[taken.1] = to;
                taken.1 += 1;
                self.steps(to, forwards, most, taken, cost + more, visit);
            }
        }
    }

    /// For all that can be before and after, on silence, noise and steps, where
    /// many ways cost the same or nearly.
    #[test]
    fn no_way_to_cut_an_interval_costs_less() {
        let mut source = crate::testing::Noise::new(9);
        let mut slots = vec![[(0.0, 0.0); SUBBANDS]; KEPT];
        let mut costs = Costs::new();
        let mut envelopes = [0; MOST_ENVELOPES + 1];
        for round in 0..60 {
            let mut level = 0.0;
            for slot in &mut slots {
                if source.next().abs() < [0.0, 0.0, 0.1, 0.2, 0.5][round % 5] {
                    level = (6.0 * source.next().abs()).exp2() * [0.0, 1e2, 1e5][round % 3];
                }
                let steady = round % 5 == 1;
                for (n, x) in slot.iter_mut().enumerate() {
                    *x = match steady {
                        true => ((n * round) as f64, 1.0),
                        false => (level * source.next(), level * source.next()),
                    };
                }
            }
            let groups = Extension::above([6_750, 12_000, 18_000][round % 3]).groups();
            for (start, open) in [(0, false), (0, true), (1, true), (2, true), (3, true)] {
                costs.weigh(&slots, &groups, start, open);
                for closes in [false, true] {
                    let found = costs.best(start, open, closes);
                    assert_eq!(found, costs.exhaustive(start, open, closes), "{round}");
                    envelopes[found.0.envelopes()] += 1;
                }
            }
        }
        assert!(
            envelopes[1..].iter().all(|&count| count > 0),
            "{envelopes:?}"
        );
    }

    #[test]
    fn an_open_interval_can_close_with_its_frame() {
        // With all framings at one cost, the first: one envelope to the end of
        // the frame.
        let (framing, _) = Costs::new().best(2, true, false);
        assert_eq!(framing.envelopes(), 1);
        assert_eq!(framing.envelope(0), 2..SLOTS);
        assert!(!framing.opens());
    }

    #[test]
    fn a_crossover_is_the_nearest_there_is() {
        let of = |hertz| Extension::above(hertz).crossover();
        let (least, most) = Extension::CROSSOVERS.into_inner();
        assert_eq!((of(0), of(least)), (least, least));
        assert_eq!((of(u32::MAX), of(most)), (most, most));
        assert_eq!(
            (of(12_000), of(12_100), of(10_400)),
            (12_000, 12_000, 10_500)
        );
    }

    #[test]
    fn silence_is_said_in_the_least_bits() {
        for signals in 1..=9 {
            let mut above = Above::new(Extension::above(12_000), signals);
            let nothing = [0.0; FRAME];
            for frame in 0..8 {
                let samples = vec![&nothing[..]; signals];
                above.code(&samples, frame == 0, false, usize::MAX);
                assert!(above.bits() <= above.least_bits());
                assert!((0..signals).all(|signal| !above.active(signal)));
            }
        }
    }

    #[test]
    fn steady_noise_is_one_envelope_at_its_level_and_no_tone() {
        let mut source = noise(0.1);
        let intervals = said(12_000, usize::MAX, |_| source());
        // White noise has 64 times its mean square in each subband sample.
        let power = 0.1 * 0.1 / 3.0 * FULL_SCALE * FULL_SCALE * SUBBANDS as f64;
        for interval in &intervals[3..] {
            assert_eq!(interval.envelopes().len(), 1, "{:?}", interval.framing());
            assert_eq!((interval.tones, interval.whitening[0]), (0, 0));
            let levels = interval.envelopes()[0].levels;
            let groups = Extension::above(12_000).groups();
            let count = Groups::count(groups.signal(interval.envelopes()[0].high));
            assert!((levels[0] - level_of(power)).abs() <= 1, "{levels:?}");
            for level in &levels[..count] {
                assert!((level - levels[0]).abs() <= 2, "{levels:?}");
            }
        }
    }

    #[test]
    fn an_attack_starts_an_envelope() {
        for attack in (20_000..24_000).step_by(311) {
            let mut source = noise(0.3);
            let intervals = said(12_000, usize::MAX, |n| {
                let now = source();
                if n < attack { 0.0 } else { now }
            });
            let mut before = 0;
            let mut found = None;
            for (frame, interval) in intervals.iter().enumerate() {
                for (index, envelope) in interval.envelopes().iter().enumerate() {
                    let level = envelope.levels[0];
                    if level > before + 12 {
                        let slot = interval.framing().envelope(index).start;
                        let slot = (slot * QMF_SLOTS * SUBBANDS) as isize;
                        let start = (frame * FRAME) as isize - BEFORE + slot;
                        found = found.or(Some(start - attack as isize));
                    }
                    before = level;
                }
            }
            // Little further off than an A-SPX slot is long.
            assert!(found.is_some_and(|off| off.abs() <= 160), "{found:?}");
        }
    }

    #[test]
    fn a_tone_is_added_where_the_copy_has_none() {
        // Over noise that is 40 dB lower, and with it alone. One at a border of
        // two groups would be in both.
        let groups = Extension::above(12_000).groups();
        let place = |hz: f64| {
            let subband = (hz / f64::from(WIDTH)) as usize;
            let borders = groups.signal(true).windows(2);
            borders
                .into_iter()
                .position(|b| (b[0]..b[1]).contains(&subband))
        };
        for hz in [13_300.0, 15_600.0, 17_800.0] {
            let mut source = noise(0.001);
            let tone = tone(hz, 0.1);
            let with = said(12_000, usize::MAX, |n| tone(n) + source());
            for interval in &with[4..] {
                assert_eq!(interval.tones, 1 << place(hz).unwrap(), "{hz}");
            }
        }
        let mut source = noise(0.001);
        for interval in said(12_000, usize::MAX, |_| source()) {
            assert_eq!(interval.tones, 0);
        }
    }

    /// The frame whose interval ends right before what [`after`] says.
    const CLOSES: usize = 15;

    /// Whether sample `n` is of no slot of that interval, nor of one before.
    fn after(n: usize) -> bool {
        n as isize >= ((CLOSES + 1) * FRAME) as isize - BEFORE
    }

    /// A tone that lasts to the end of an interval is one, however loud what comes
    /// right after it is.
    #[test]
    fn an_attack_after_an_interval_is_not_in_its_texture() {
        let tone = tone(13_300.0, 0.03);
        let [quiet, attacked] = [0.0, 1.0].map(|level| {
            let (mut under, mut attack) = (noise(0.001), noise(0.4));
            let intervals = said(12_000, usize::MAX, |n| {
                let on = if after(n) { level } else { 0.0 };
                tone(n) + under() + on * attack()
            });
            intervals[CLOSES].clone()
        });
        assert_eq!(quiet.tones, 2);
        assert_eq!(attacked.framing().span(), quiet.framing().span());
        assert_eq!(attacked.tones, quiet.tones);
        assert_eq!(attacked.whitening, quiet.whitening);
    }

    /// Nor is one in that of what is copied, which is as tonal as it was.
    #[test]
    fn an_attack_after_an_interval_is_not_in_its_copy() {
        let tones: Vec<_> = (3..32)
            .map(|n| tone(375.0 * n as f64 + 170.0, 0.02))
            .collect();
        let (mut source, mut attack) = (noise(0.02), noise(0.4));
        let (mut before, mut low) = ([0.0f32; 2], [0.0f32; 4]);
        let intervals = said(12_000, usize::MAX, |n| {
            // The noise is above, and the attack below.
            let now = source();
            let high = now - 2.0 * before[0] + before[1];
            before = [now, before[0]];
            low.rotate_right(1);
            low[0] = if after(n) { attack() } else { 0.0 };
            tones.iter().map(|tone| tone(n)).sum::<f32>() + high + low.iter().sum::<f32>()
        });
        let interval = &intervals[CLOSES];
        assert_eq!(interval.framing().span().end, SLOTS);
        // No filter does for it here, after what a decoder has to take it from.
        let floor = interval.floors()[0].levels[1];
        assert!(floor < 7, "{interval:?}");
    }

    /// With each crossover there is, a level is of what one group of the limiter
    /// has wherever there is a tone, and what is beside it as loud as it was.
    #[test]
    fn a_tone_makes_nothing_quiet_that_the_limiter_leaves() {
        let mut coarse = Vec::new();
        let mut crossovers: Vec<_> = (0..=24_000).step_by(100).map(Extension::above).collect();
        crossovers.dedup_by_key(|extension| extension.crossover());
        for extension in crossovers {
            let groups = extension.groups();
            assert!(parted(&groups, true), "{}", extension.crossover());
            if !parted(&groups, false) {
                coarse.push(extension);
            }
        }
        let hertz: Vec<u32> = coarse.iter().map(Extension::crossover).collect();
        assert_eq!(hertz, [7500, 7875]);
        for extension in coarse {
            let groups = extension.groups();
            let tones = [17_062.5, 18_187.5].map(|hz| tone(hz, 0.1));
            let mut source = noise(0.01);
            let mut above = Above::new(extension, 1);
            let mut extender = extender::Extender::new(&groups);
            let (mut was, mut is) = (0.0, 0.0);
            let mut played = Vec::new();
            for frame in 0..FRAMES {
                let sample = |n| source() + tones.iter().map(|tone| tone(n)).sum::<f32>();
                let samples: Vec<f32> = (frame * FRAME..).take(FRAME).map(sample).collect();
                above.code(&[&samples], true, true, usize::MAX);
                let signal = &above.signals[0];
                // What a decoder has, up to what it knows of the next frame.
                let coded = &signal.slots[KNOWN - FRAME_SLOTS..KNOWN];
                extender.frame(coded, Some(&signal.now), &mut played);
                if frame >= 8 {
                    assert_ne!(signal.now.tones, 0);
                    let beside = 59..*groups.signal(true).last().unwrap();
                    was += energy(&signal.slots[kept(0..SLOTS)], beside.clone());
                    is += energy(&played, beside);
                }
            }
            let off = 10.0 * (is / was).log10();
            assert!(off.abs() < 1.5, "{}: {off}", extension.crossover());
        }
    }

    /// Each group comes back as loud as it was, one with a tone and those that
    /// the limiter has beside it too.
    #[test]
    fn a_tone_over_noise_is_as_loud_as_it_was() {
        let extension = Extension::above(12_000);
        let groups = extension.groups();
        let mut source = crate::testing::Noise::new(7);
        for (group, tone) in [(0, 3e4), (4, 1e4), (6, 4e3), (7, 1e5)] {
            let borders = groups.signal(true);
            let subband = (borders[group] + borders[group + 1]) / 2;
            let slots: Vec<Slot> = (0..FRAME_SLOTS)
                .map(|_| {
                    let mut slot = std::array::from_fn(|_| (1e3 * source.next(), 0.0));
                    slot[subband] = (tone, 0.0);
                    slot
                })
                .collect();
            for (floor, high) in [(6, true), (9, true), (9, false), (20, false)] {
                let floors = [floor; MOST_NOISE_GROUPS];
                let levels = levels(&slots, &groups, high, 1 << group, &floors);
                let mut interval = Interval::new(
                    Framing::WHOLE,
                    &[Envelope::new(high, levels)],
                    &[Floor::new(floors)],
                );
                interval.tones = 1 << group;
                let mut extender = extender::Extender::new(&groups);
                let mut played = Vec::new();
                for _ in 0..3 {
                    extender.frame(&slots, Some(&interval), &mut played);
                }
                let off = |subbands: std::ops::Range<usize>| {
                    let [was, is] = [&slots, &played].map(|all| energy(all, subbands.clone()));
                    10.0 * (is / was).log10()
                };
                // The tone, where noise does not take much of its level.
                let tone = off(subband..subband + 1);
                assert!(
                    floor < 20 || tone.abs() < 1.2,
                    "{group} {floor} {high}: {tone}"
                );
                for limited in groups.limiter().windows(2) {
                    let off = off(limited[0]..limited[1]);
                    assert!(off.abs() < 1.2, "{group} {floor} {high} {limited:?}: {off}");
                }
            }
        }
    }

    #[test]
    fn a_tonal_copy_is_whitened_for_noise() {
        // All below is tones, and all above is noise.
        let tones: Vec<_> = (3..32)
            .map(|n| tone(375.0 * n as f64 + 170.0, 0.02))
            .collect();
        let mut source = noise(0.02);
        let mut before = [0.0f32; 2];
        let intervals = said(12_000, usize::MAX, |n| {
            // Two zeros at 0 Hz have little of the noise below.
            let now = source();
            let high = now - 2.0 * before[0] + before[1];
            before = [now, before[0]];
            tones.iter().map(|tone| tone(n)).sum::<f32>() + high
        });
        for interval in &intervals[6..] {
            let floor = interval.floors()[0].levels[0];
            assert!(interval.whitening[0] > 1 || floor < 7, "{interval:?}");
        }
    }

    #[test]
    fn few_bits_have_the_levels_or_nothing() {
        let mut source = noise(0.1);
        let mut any = |most| {
            said(
                12_000,
                most,
                |n| if n / 700 % 2 == 0 { source() } else { 0.0 },
            )
        };
        let whole = any(usize::MAX);
        assert!(whole.iter().any(|interval| interval.envelopes().len() > 2));
        let least = Extension::above(12_000).least_bits(1);
        // `said` holds each to what it may take.
        assert!(
            any(least)
                .iter()
                .all(|interval| interval.envelopes().len() == 1)
        );
        let some = any(least + 40);
        assert!(
            some.iter()
                .any(|interval| interval.envelopes()[0].levels[0] > 0)
        );
    }
}
