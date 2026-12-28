//! What a decoder makes above the crossover: the HF generator, the envelope
//! adjuster, and the noise and tone generators of TS 103 190-1 §5.7.6.4.
//!
//! The encoder has its parts to know what will be played, and the checks hold it
//! against decoders. No interpolation and no pre-flattening are here, as no
//! stream written asks for them, and no marked envelope: docs/ac4-notes.md,
//! which also has the readings.

use crate::aspx::{Groups, Interval, MOST_NOISE_GROUPS, QMF_SLOTS, SLOTS};
use crate::aspx_tables::ASPX_NOISE;
use crate::qmf::{SUBBANDS, Slot};
use std::ops::Range;

/// QMF slots of a frame.
pub(crate) const FRAME: usize = SLOTS * QMF_SLOTS;
/// `ts_offset_hfgen`, table 192: how late the signal is played, in QMF slots.
pub const DELAY: usize = 6;
/// `ts_offset_hfadj`, pseudocode 86: what a prediction looks back at.
pub(crate) const BACK: usize = 4;
/// Slots known in a frame: [`BACK`] of those before it, it, and as many after it
/// as the signal is late.
pub(crate) const KNOWN: usize = BACK + FRAME + DELAY;

pub(crate) type Complex = (f64, f64);

fn times(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn conjugate(a: Complex) -> Complex {
    (a.0, -a.1)
}

fn scaled(a: Complex, by: f64) -> Complex {
    (a.0 * by, a.1 * by)
}

fn sum(a: Complex, b: Complex) -> Complex {
    (a.0 + b.0, a.1 + b.1)
}

pub(crate) fn power(a: Complex) -> f64 {
    a.0 * a.0 + a.1 * a.1
}

/// How a subband goes on from slot to slot over a frame, pseudocode 86: `cov`,
/// each of a slot, the one two before and the one four before with each.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Covariance {
    powers: [f64; 3],
    /// Of 0 and 1, 0 and 2, 1 and 2.
    across: [Complex; 3],
}

impl Covariance {
    /// Of a subband in the slots [`KNOWN`] in a frame.
    pub fn new(subband: &[Complex; KNOWN]) -> Self {
        Self::over(subband, BACK..KNOWN)
    }

    /// Of a subband in some of these slots, the first of which is of a pair and
    /// has [`BACK`] before it.
    pub fn over(subband: &[Complex; KNOWN], slots: std::ops::Range<usize>) -> Self {
        let mut all = Self {
            powers: [0.0; 3],
            across: [(0.0, 0.0); 3],
        };
        for slot in slots.step_by(2) {
            let last = [subband[slot], subband[slot - 2], subband[slot - 4]];
            for (all, x) in all.powers.iter_mut().zip(last) {
                *all += power(x);
            }
            for (all, (i, j)) in all.across.iter_mut().zip([(0, 1), (0, 2), (1, 2)]) {
                *all = sum(*all, times(last[i], conjugate(last[j])));
            }
        }
        all
    }

    /// `alpha0` and `alpha1`, pseudocode 87: what to add of the slots two and
    /// four before to leave the least.
    pub fn prediction(&self) -> [Complex; 2] {
        let [_, c11, c22] = self.powers;
        let [c01, c02, c12] = self.across;
        let bound = c22 * c11 - power(c12) / (1.0 + (-20f64).exp2());
        let second = match bound == 0.0 {
            true => (0.0, 0.0),
            false => scaled(sum(times(c01, c12), scaled(c02, -c11)), 1.0 / bound),
        };
        let first = match c11 == 0.0 {
            true => (0.0, 0.0),
            // Printed with the second term added: the minimum, and both
            // decoders, have it taken off.
            false => scaled(sum(c01, times(second, conjugate(c12))), -1.0 / c11),
        };
        match power(first) >= 16.0 || power(second) >= 16.0 {
            true => [(0.0, 0.0); 2],
            false => [first, second],
        }
    }

    /// The energy before anything is taken off.
    pub fn energy(&self) -> f64 {
        self.powers[0]
    }

    /// The energy with so much of the slots before added.
    pub fn left(&self, [first, second]: [Complex; 2]) -> f64 {
        let [c00, c11, c22] = self.powers;
        let [c01, c02, c12] = self.across;
        let real = |a: Complex, b: Complex| a.0 * b.0 - a.1 * b.1;
        let crossed = real(first, conjugate(c01))
            + real(second, conjugate(c02))
            + real(times(second, conjugate(first)), conjugate(c12));
        (c00 + power(first) * c11 + power(second) * c22 + 2.0 * crossed).max(0.0)
    }
}

/// The filter of a chirp factor, pseudocode 89.
pub(crate) fn whitened([first, second]: [Complex; 2], chirp: f64) -> [Complex; 2] {
    [scaled(first, chirp), scaled(second, chirp * chirp)]
}

/// Table 195: by the mode of the frame before and that of this one.
const CHIRPS: [[f64; 4]; 4] = [
    [0.0, 0.6, 0.9, 0.98],
    [0.6, 0.75, 0.9, 0.98],
    [0.0, 0.75, 0.9, 0.98],
    [0.0, 0.75, 0.9, 0.98],
];

/// Pseudocode 88: how much is taken off a tone, from one frame to the next.
pub(crate) fn chirp(mode: u8, mode_before: u8, before: f64) -> f64 {
    let new = CHIRPS[usize::from(mode_before)][usize::from(mode)];
    let new = match new < before {
        true => 0.75 * new + 0.25 * before,
        false => 0.90625 * new + 0.09375 * before,
    };
    if new < 0.015625 { 0.0 } else { new }
}

/// The energy of a subband sample that a level of a signal envelope says:
/// pseudocode 82. Full scale is 32768.
pub fn energy(level: i8) -> f64 {
    64.0 * (f64::from(level) / 2.0).exp2()
}

/// The noise over the rest that a level of a noise floor says: pseudocode 83.
pub fn noise_ratio(level: i8) -> f64 {
    (6.0 - f64::from(level)).exp2()
}

/// What the envelope adjuster does to a subband in an envelope, all in power.
#[derive(Clone, Copy, Default)]
struct Adjustment {
    /// `scf_sig_sb` and `est_sig_sb`.
    wanted: f64,
    there: f64,
    /// `sig_gain_sb`, `noise_lev_sb` and `sine_lev_sb`.
    gain: f64,
    noise: f64,
    tone: f64,
}

/// `LIM_GAIN`, `MAX_SIG_GAIN` and `MAX_BOOST_FACT`, squared, and `EPSILON0`.
const LIMIT: f64 = 1.41254 * 1.41254;
const MOST_GAIN: f64 = 1e10;
pub(crate) const MOST_BOOST: f64 = 1.584893192 * 1.584893192;
const NEXT_TO_NOTHING: f64 = 1e-12;

/// The limiter in one of its groups, pseudocodes 96 to 101.
fn limit(group: &mut [Adjustment]) {
    let wanted: f64 = group.iter().map(|subband| subband.wanted).sum();
    let there: f64 = group.iter().map(|subband| subband.there).sum();
    let most = (wanted / (there + NEXT_TO_NOTHING) * LIMIT).min(MOST_GAIN);
    let mut made = NEXT_TO_NOTHING;
    for subband in group.iter_mut() {
        if subband.gain > most {
            subband.noise *= most / subband.gain;
            subband.gain = most;
        }
        made += subband.there * subband.gain + subband.tone;
        if subband.tone == 0.0 {
            made += subband.noise;
        }
    }
    let boost = ((wanted + NEXT_TO_NOTHING) / made).min(MOST_BOOST);
    for subband in group {
        subband.gain *= boost;
        subband.noise *= boost;
        subband.tone *= boost;
    }
}

/// Makes the subbands above the crossover of one signal, frame after frame, as
/// a decoder does. Full scale of the samples of subbands is 32768.
#[derive(Clone, Debug)]
pub struct Extender {
    groups: Groups,
    /// The coded signal: what is [`KNOWN`] in the frame last taken.
    low: Vec<Slot>,
    /// What the interval before made past its frame.
    past: Vec<Slot>,
    whitening: [u8; MOST_NOISE_GROUPS],
    chirps: [f64; MOST_NOISE_GROUPS],
    /// QMF slots since the start that noise and tones have been made for:
    /// `noise_idx` and `sine_idx` run on with them.
    made: usize,
}

impl Extender {
    pub fn new(groups: &Groups) -> Self {
        Self {
            groups: groups.clone(),
            low: vec![[(0.0, 0.0); SUBBANDS]; KNOWN],
            past: vec![[(0.0, 0.0); SUBBANDS]; DELAY],
            whitening: [0; MOST_NOISE_GROUPS],
            chirps: [0.0; MOST_NOISE_GROUPS],
            made: 0,
        }
    }

    /// Take a frame of the coded signal, and put it, [`DELAY`] slots late, with
    /// what `interval` makes above the crossover in `out`. The interval is of
    /// the time of `out`; without one there is nothing above.
    pub fn frame(&mut self, coded: &[Slot], interval: Option<&Interval>, out: &mut Vec<Slot>) {
        let crossover = self.groups.crossover();
        self.low.drain(..FRAME);
        self.low.extend_from_slice(coded);
        out.clear();
        out.extend_from_slice(&self.low[BACK..][..FRAME]);
        out.resize(FRAME + DELAY, [(0.0, 0.0); SUBBANDS]);
        for slot in out.iter_mut() {
            slot[crossover..].fill((0.0, 0.0));
        }
        if let Some(interval) = interval {
            let span = interval.framing().span();
            let span = QMF_SLOTS * span.start..QMF_SLOTS * span.end;
            for (out, past) in out[..span.start].iter_mut().zip(&self.past) {
                out[crossover..].copy_from_slice(&past[crossover..]);
            }
            self.generate(interval, span.clone(), out);
            self.adjust(interval, span, out);
        }
        self.past.copy_from_slice(&out[FRAME..]);
        out.truncate(FRAME);
    }

    /// The HF generator, pseudocode 89.
    fn generate(&mut self, interval: &Interval, span: Range<usize>, out: &mut [Slot]) {
        for (group, before) in self.chirps.iter_mut().enumerate() {
            let mode = interval.whitening[group];
            *before = chirp(mode, self.whitening[group], *before);
        }
        self.whitening = interval.whitening;
        // Several patches copy the same subbands.
        let mut predictions = [None; SUBBANDS];
        for (to, from) in self.groups.sources() {
            let low: [Complex; KNOWN] = std::array::from_fn(|slot| self.low[slot][from]);
            let prediction =
                *predictions[from].get_or_insert_with(|| Covariance::new(&low).prediction());
            let chirp = self.chirps[self.groups.noise_group(to)];
            let [first, second] = whitened(prediction, chirp);
            for slot in span.clone() {
                let n = slot + BACK;
                let before = sum(times(first, low[n - 2]), times(second, low[n - 4]));
                out[slot][to] = sum(low[n], before);
            }
        }
    }

    /// The envelope adjuster and what it adds, pseudocodes 90 to 108.
    fn adjust(&mut self, interval: &Interval, span: Range<usize>, out: &mut [Slot]) {
        let framing = interval.framing();
        for index in 0..framing.envelopes() {
            let slots = framing.envelope(index);
            let slots = QMF_SLOTS * slots.start..QMF_SLOTS * slots.end;
            let all = self.adjustments(interval, index, &out[slots.clone()]);
            for slot in slots {
                self.assemble(&all, self.made + slot - span.start, &mut out[slot]);
            }
        }
        self.made += span.len();
    }

    /// What is done to each subband in an envelope, whose slots these are.
    fn adjustments(
        &self,
        interval: &Interval,
        index: usize,
        slots: &[Slot],
    ) -> [Adjustment; SUBBANDS] {
        let groups = &self.groups;
        let fine = Groups::count(groups.signal(true));
        let tones = (0..fine).filter(|group| interval.tones >> group & 1 == 1);
        let tones = tones.fold(0u64, |all, group| all | 1 << groups.tone(group));
        let floor = &interval.floors()[interval.framing().floor_of(index)];
        let envelope = &interval.envelopes()[index];
        let mut all = [Adjustment::default(); SUBBANDS];
        for (group, borders) in groups.signal(envelope.high).windows(2).enumerate() {
            let subbands = borders[0]..borders[1];
            let within = slots.iter().flat_map(|slot| &slot[subbands.clone()]);
            let there = within.map(|&x| power(x)).sum::<f64>();
            let there = there / (slots.len() * subbands.len()) as f64;
            let wanted = energy(envelope.levels[group]);
            let with_tone = subbands.clone().any(|subband| tones >> subband & 1 == 1);
            for subband in subbands {
                let ratio = noise_ratio(floor.levels[groups.noise_group(subband)]);
                let share = wanted / (1.0 + ratio);
                let is_tone = tones >> subband & 1 == 1;
                all[subband] = Adjustment {
                    wanted,
                    there,
                    gain: if with_tone { share * ratio } else { share } / (1.0 + there),
                    noise: share * ratio,
                    tone: if is_tone { share } else { 0.0 },
                };
            }
        }
        for borders in groups.limiter().windows(2) {
            limit(&mut all[borders[0]..borders[1]]);
        }
        // Powers up to here; what a sample is multiplied by from here on.
        for subband in &mut all[groups.crossover()..groups.end()] {
            subband.gain = subband.gain.sqrt();
            subband.noise = subband.noise.sqrt();
            subband.tone = subband.tone.sqrt();
        }
        all
    }

    /// Pseudocodes 102 to 108 in a slot, so many slots after the first, by the
    /// roots of what is adjusted.
    fn assemble(&self, all: &[Adjustment; SUBBANDS], since: usize, out: &mut Slot) {
        /// Table 196, `SineTable`.
        const TURNS: [Complex; 4] = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
        let (crossover, end) = (self.groups.crossover(), self.groups.end());
        let (real, imaginary) = TURNS[(since + 1) % 4];
        let mut drawn = ((end - crossover) * since + 1) % ASPX_NOISE.len();
        for subband in crossover..end {
            let Adjustment {
                gain, noise, tone, ..
            } = all[subband];
            let made = scaled(out[subband], gain);
            out[subband] = if tone > 0.0 {
                let odd = if subband % 2 == 1 { -1.0 } else { 1.0 };
                sum(made, scaled((real, odd * imaginary), tone))
            } else {
                let (real, imaginary) = ASPX_NOISE[drawn];
                sum(made, scaled((real.into(), imaginary.into()), noise))
            };
            drawn += 1;
            if drawn == ASPX_NOISE.len() {
                drawn = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aspx::{Config, Envelope, Floor, Framing, MOST_FLOOR, MOST_GROUPS};
    use crate::testing::Noise;

    const CROSSOVER: u8 = 32;

    fn groups() -> Groups {
        Groups::new(Config::from(CROSSOVER).unwrap())
    }

    fn interval(level: i8, floor: i8) -> Interval {
        Interval::new(
            Framing::WHOLE,
            &[Envelope::new(true, [level; MOST_GROUPS])],
            &[Floor::new([floor; MOST_NOISE_GROUPS])],
        )
    }

    /// Frames of a coded signal, extended.
    fn played(
        mut coded: impl FnMut(usize, usize) -> Complex,
        interval: &Interval,
        frames: usize,
    ) -> Vec<Slot> {
        let mut extender = Extender::new(&groups());
        let mut all = Vec::new();
        for frame in 0..frames {
            let slots: Vec<Slot> = (0..FRAME)
                .map(|slot| {
                    std::array::from_fn(|subband| match subband < usize::from(CROSSOVER) {
                        true => coded(frame * FRAME + slot, subband),
                        false => (0.0, 0.0),
                    })
                })
                .collect();
            let mut out = Vec::new();
            extender.frame(&slots, Some(interval), &mut out);
            all.extend(out);
        }
        all
    }

    fn mean(slots: &[Slot], subbands: Range<usize>) -> f64 {
        let count = (slots.len() * subbands.len()) as f64;
        let all = slots.iter().flat_map(|slot| &slot[subbands.clone()]);
        all.map(|&x| power(x)).sum::<f64>() / count
    }

    fn turning(slot: usize, subband: usize) -> Complex {
        let angle = (0.3 + 0.1 * subband as f64) * slot as f64;
        (1e4 * angle.cos(), 1e4 * angle.sin())
    }

    #[test]
    fn the_energies_are_those_that_were_sent() {
        let mut noise = Noise::new(3);
        let mut drawn = move |_, _| (1e4 * noise.next(), 1e4 * noise.next());
        for floor in [MOST_FLOOR, 6, 0] {
            let out = played(&mut drawn, &interval(30, floor), 12);
            for borders in groups().signal(true).windows(2) {
                let level = mean(&out[FRAME..], borders[0]..borders[1]) / energy(30);
                assert!((0.8..1.25).contains(&level), "{borders:?} {floor}: {level}");
            }
        }
    }

    #[test]
    fn a_tone_is_taken_off_as_far_as_it_is_asked() {
        // Two samples tell a turning number whole.
        let column: [Complex; KNOWN] = std::array::from_fn(|slot| turning(slot, 5));
        let covariance = Covariance::new(&column);
        let prediction = covariance.prediction();
        assert!(covariance.left(prediction) < 1e-3 * covariance.energy());
        let left: Vec<f64> = [0.0, 0.6, 0.98]
            .map(|chirp| covariance.left(whitened(prediction, chirp)) / covariance.energy())
            .into();
        assert!((left[0] - 1.0).abs() < 1e-12, "{left:?}");
        assert!(left[1] < 0.4 && left[2] < 0.01, "{left:?}");
        // What it says is left is what is.
        let [first, second] = whitened(prediction, 0.6);
        let there: f64 = (BACK..KNOWN)
            .step_by(2)
            .map(|n| {
                let before = sum(times(first, column[n - 2]), times(second, column[n - 4]));
                power(sum(column[n], before))
            })
            .sum();
        assert!((there / covariance.left([first, second]) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn chirps_go_up_and_down_as_the_text_says() {
        assert_eq!(chirp(0, 0, 0.0), 0.0);
        assert_eq!(chirp(1, 0, 0.0), 0.90625 * 0.6);
        assert_eq!(chirp(0, 3, 0.98), 0.25 * 0.98);
        // Under a sixty-fourth it is none.
        assert_eq!(chirp(0, 0, 0.0624), 0.0);
        assert_eq!(chirp(0, 1, 0.0), 0.90625 * 0.6);
    }

    #[test]
    fn a_tone_is_made_in_the_middle_of_its_group_and_turns_a_quarter_a_slot() {
        let mut interval = interval(30, MOST_FLOOR);
        interval.tones = 1 << 3;
        let out = played(|_, _| (0.0, 0.0), &interval, 3);
        let subband = groups().tone(3);
        for (slot, two) in out.windows(2).enumerate() {
            let (now, then) = (two[1][subband], two[0][subband]);
            let turned = times(now, conjugate(then));
            assert!(turned.0.abs() < 1e-6 * power(now), "{slot}");
            let up = if subband % 2 == 1 { -1.0 } else { 1.0 };
            assert!(turned.1 * up > 0.99 * power(now), "{slot}");
            // The limiter makes up for the subbands beside it, up to 4 dB.
            let raised = power(now) / energy(30);
            assert!((1.0..2.52).contains(&raised), "{raised}");
        }
        // Next to nothing elsewhere.
        assert!(mean(&out, subband + 1..subband + 2) < 1e-3 * energy(30));
    }

    /// An interval that goes on into the next frame is played there, and what is
    /// said of the next starts behind it: levels, whitening and noise.
    #[test]
    fn an_interval_is_played_past_its_frame() {
        let of = |borders: &[usize], open: bool, level: i8, floor: i8| {
            Interval::new(
                Framing::uneven(borders, 0, open, !open).unwrap(),
                &[Envelope::new(open, [level; MOST_GROUPS])],
                &[Floor::new([floor; MOST_NOISE_GROUPS])],
            )
        };
        let long = of(&[0, SLOTS + 3], false, 20, MOST_FLOOR);
        let mut short = of(&[3, SLOTS], true, 40, 0);
        short.whitening = [3; MOST_NOISE_GROUPS];
        let mut noise = Noise::new(5);
        let mut extender = Extender::new(&groups());
        let mut all = Vec::new();
        for frame in 0..40 {
            let slots: Vec<Slot> = (0..FRAME)
                .map(|_| std::array::from_fn(|_| (1e4 * noise.next(), 1e4 * noise.next())))
                .collect();
            let mut out = Vec::new();
            let interval = if frame % 2 == 0 { &long } else { &short };
            extender.frame(&slots, Some(interval), &mut out);
            all.push(out);
        }
        let above = usize::from(CROSSOVER)..groups().end();
        let border = 3 * QMF_SLOTS;
        let mean = |odd: usize, slots: Range<usize>| {
            let frames = all[2..].iter().skip(odd).step_by(2);
            let slots: Vec<Slot> = frames.flat_map(|out| out[slots.clone()].to_vec()).collect();
            super::tests::mean(&slots, above.clone())
        };
        for (odd, slots, level) in [
            (0, 0..FRAME, 20),
            (1, 0..border, 20),
            (1, border..FRAME, 40),
        ] {
            let found = mean(odd, slots.clone()) / energy(level);
            assert!((0.8..1.25).contains(&found), "{odd} {slots:?}: {found}");
        }
        assert_eq!(extender.whitening, [3; MOST_NOISE_GROUPS]);
    }

    /// Pseudocode 103: the noise goes on through its table from slot to slot, and from
    /// its end to its start.
    #[test]
    fn the_noise_of_a_slot_goes_on_from_the_one_before() {
        let extender = Extender::new(&groups());
        let mut all = [Adjustment::default(); SUBBANDS];
        all.iter_mut().for_each(|subband| subband.noise = 1.0);
        let above = usize::from(CROSSOVER)..groups().end();
        let mut drawn = 0;
        for since in 0..2 * ASPX_NOISE.len() / above.len() {
            let mut out = [(0.0, 0.0); SUBBANDS];
            extender.assemble(&all, since, &mut out);
            for &made in &out[above.clone()] {
                drawn += 1;
                let (real, imaginary) = ASPX_NOISE[drawn % ASPX_NOISE.len()];
                assert_eq!(made, (real.into(), imaginary.into()), "{since}: {drawn}");
            }
        }
        assert!(drawn > ASPX_NOISE.len());
    }

    #[test]
    fn nothing_above_without_an_interval() {
        let mut extender = Extender::new(&groups());
        let mut out = Vec::new();
        extender.frame(&vec![[(1.0, 0.0); SUBBANDS]; FRAME], None, &mut out);
        assert_eq!(out.len(), FRAME);
        let above = usize::from(CROSSOVER)..SUBBANDS;
        assert_eq!(mean(&out, above), 0.0);
        assert!(out[..DELAY].iter().all(|slot| slot[0] == (0.0, 0.0)));
        assert!(out[DELAY..].iter().all(|slot| slot[0] == (1.0, 0.0)));
    }
}
