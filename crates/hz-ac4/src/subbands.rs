//! What the decorrelators are chosen by: the covariances of the subbands of signals
//! and objects, summed over the time that gains are heard in, and how much of a
//! noise is heard in each object.

use crate::ajoc::{BAND_STARTS, BANDS, Point, SLOTS};
use crate::qmf::{Past, SUBBANDS, Slot, Waves};
use crate::qmf_tables::QWIN;
use crate::threads::{both, each};
use crate::wet::{Covariances, Heard, PARTS};
use crate::wide::wide;
use crate::{INPUT_LIMIT, MAX_OBJECTS};
use std::collections::VecDeque;
use std::sync::LazyLock;

/// What is left of what a sound hides after it, a slot later: 6 dB less in 16 ms.
const LASTING: f64 = 0.89;

/// Slots from one to another that has nothing in common with it but tones: the
/// filters of the subbands are ten long.
const LATER: usize = 12;

/// How much of a sum of slots is kept after another: a time of 44 ms.
const KEPT: f64 = 0.97;

/// How much more noise is heard in a tone than in a noise, by the square of the
/// share that goes on.
const TONAL: f64 = 10.0;

/// The first band that is filled in, from 2.25 kHz on. Below it the ear follows the
/// waveform, and is told where a sound is by it: what is missing there is missed
/// less than noise is heard.
const FILLED_FROM: usize = 5;

/// How much more noise is minded below that than it is heard.
const BELOW: f64 = 1e3;

/// And how much less over a crossover, where nothing is the waveform it was.
const MADE_UP: f64 = 0.25;

/// Energy that is none.
const NOTHING: f64 = 1e-18;

/// The share of an energy that is left a slot later: none once it is next to nothing. It
/// would go on for ever, in numbers so small that some machines are slow to reckon with
/// them.
#[inline(always)]
fn left(share: f64, energy: f64) -> f64 {
    if energy > 1e-60 { share } else { 0.0 }
}

/// The covariances of the subbands of signals and objects.
#[derive(Clone, Debug)]
pub(crate) struct Subbands {
    covariances: VecDeque<Covariances>,
    spare: Vec<Covariances>,
    /// Those the gains of the oldest frame are heard in.
    heard: Heard,
    /// What is left of each object in each band of what was heard of it before the
    /// oldest frame.
    lasting: Vec<[f64; BANDS]>,
    /// How much of each object in each band goes on, slot by slot.
    steady: VecDeque<[[f64; BANDS]; MAX_OBJECTS]>,
    tones: Vec<Tones>,
    /// By how much more or less noise is minded in each band than it is heard.
    minded: [f64; BANDS],
}

/// Finds what goes on in the subbands of an object.
#[derive(Clone, Debug)]
struct Tones {
    /// The slots before, a ring, and where the next goes.
    late: [Slot; LATER],
    next: usize,
    /// What each subband has in common with itself that much later, and its energy.
    common: Slot,
    energy: [f64; SUBBANDS],
    /// What [`Self::slot`] gave of the slots last taken.
    found: Vec<[f64; BANDS]>,
}

impl Tones {
    fn new() -> Self {
        let none = [(0.0, 0.0); SUBBANDS];
        Self {
            late: [none; LATER],
            next: 0,
            common: none,
            energy: [0.0; SUBBANDS],
            found: Vec::new(),
        }
    }

    /// The share of each band that is the same but for its phase, up to a slot.
    fn slot(&mut self, slot: &Slot) -> [f64; BANDS] {
        wide!(self.slot_in_lanes(slot))
    }

    #[inline(always)]
    fn slot_in_lanes(&mut self, slot: &Slot) -> [f64; BANDS] {
        let late = std::mem::replace(&mut self.late[self.next], *slot);
        self.next = (self.next + 1) % LATER;
        let sums = self.common.iter_mut().zip(&mut self.energy);
        for ((common, energy), (a, b)) in sums.zip(slot.iter().zip(&late)) {
            // What is in common is no more than the energy, and can be over before it.
            let kept = left(KEPT, *energy);
            let least = 1e-30 * *energy;
            let some = |x: f64| if x.abs() > least { x } else { 0.0 };
            common.0 = some(kept * common.0 + a.0 * b.0 + a.1 * b.1);
            common.1 = some(kept * common.1 + a.1 * b.0 - a.0 * b.1);
            *energy = kept * *energy + 0.5 * (a.0 * a.0 + a.1 * a.1 + b.0 * b.0 + b.1 * b.1);
        }
        // All at once, for the roots to be taken some at a time.
        let mut common = [0.0; SUBBANDS];
        for (common, x) in common.iter_mut().zip(&self.common) {
            *common = (x.0 * x.0 + x.1 * x.1).sqrt();
        }
        std::array::from_fn(|band| {
            let range = BAND_STARTS[band]..BAND_STARTS[band + 1];
            let common: f64 = common[range.clone()].iter().sum();
            common / (self.energy[range].iter().sum::<f64>() + NOTHING)
        })
    }
}

/// The analysis of [`crate::qmf`] for what is only summed up: a third of the work,
/// and within 1e-4 of it for a sound at full scale.
#[derive(Clone, Debug)]
pub(crate) struct Bank {
    past: Past<f32, { 640 + 4 * SUBBANDS }>,
}

/// Its waves, and the window.
static WAVES: LazyLock<Waves<f32, 16>> = LazyLock::new(|| Waves::of_analysis(|x| x as f32));
static WINDOW: [f32; QWIN.len()] = {
    let (mut window, mut n) = ([0.0; QWIN.len()], 0);
    while n < window.len() {
        window[n] = QWIN[n] as f32;
        n += 1;
    }
    window
};

impl Bank {
    pub fn new() -> Self {
        // Made here, for a frame to allocate nothing.
        LazyLock::force(&WAVES);
        Self {
            past: Past::new(640),
        }
    }

    /// Those of an object are first [`taken_as`] numbers. What a decoder makes is as it
    /// is: it can go past the limit of what was coded.
    pub fn slot(&mut self, pcm: &[f32; SUBBANDS]) -> Slot {
        let past = self.past.go_on::<640>(SUBBANDS);
        for (past, &sample) in past.iter_mut().zip(pcm.iter().rev()) {
            *past = sample;
        }
        wide!({
            let (re, im) = WAVES.analyse(past, &WINDOW);
            std::array::from_fn(|k| (re[k].into(), im[k].into()))
        })
    }
}

/// A sample past [`INPUT_LIMIT`] is taken as the limit, and one that is not a number as
/// 0, as the encoder takes them: what goes on in a subband is summed from slot to slot,
/// and would never be a number again.
pub(crate) fn taken_as(sample: f32) -> f32 {
    let sample = if sample.is_nan() { 0.0 } else { sample };
    sample.clamp(-INPUT_LIMIT, INPUT_LIMIT)
}

impl Subbands {
    /// With the first subband that a decoder makes up, if there is one.
    pub fn new(signals: usize, objects: usize, crossover: Option<usize>) -> Self {
        let crossover = crossover.unwrap_or(SUBBANDS);
        let minded = |band: usize| {
            let borders = [BAND_STARTS[band], BAND_STARTS[band + 1]];
            let [coded, made] = [
                borders.map(|k| k.min(crossover)),
                borders.map(|k| k.max(crossover)),
            ];
            let [coded, made] = [coded, made].map(|[from, to]| (to - from) as f64);
            let below = if band < FILLED_FROM { BELOW } else { 1.0 };
            below * (coded + MADE_UP * made) / (coded + made)
        };
        Self {
            minded: std::array::from_fn(minded),
            covariances: VecDeque::new(),
            spare: Vec::new(),
            heard: Heard {
                parts: [(); PARTS].map(|()| Covariances::new(signals, objects)),
                reached: [0.0; PARTS],
                bare: [(); PARTS].map(|()| vec![[1.0; BANDS]; objects]),
            },
            lasting: vec![[0.0; BANDS]; objects],
            steady: VecDeque::new(),
            tones: vec![Tones::new(); objects],
        }
    }

    /// Drop the oldest frame.
    pub fn advance(&mut self) {
        for (object, lasting) in self.lasting.iter_mut().enumerate() {
            for (band, lasting) in lasting.iter_mut().enumerate() {
                for covariances in self.covariances.iter().take(SLOTS) {
                    *lasting = covariances
                        .energy(object, band)
                        .max(*lasting * left(LASTING, *lasting));
                }
            }
        }
        self.spare.extend(self.covariances.drain(..SLOTS));
        self.steady.drain(..SLOTS);
    }

    /// Sum what the gains of the oldest frame are heard in: from its point on, in
    /// two halves, and in the next, where they give way.
    ///
    /// # Panics
    /// If they are not all there by the end of the frame: this encoder writes no such
    /// point, and those of the next frame would start from others.
    pub fn hear(&mut self, point: Point) -> &Heard {
        let Heard {
            parts,
            reached,
            bare,
        } = &mut self.heard;
        assert!(point.start + point.length <= SLOTS, "{point:?}");
        parts.iter_mut().for_each(Covariances::clear);
        let from = point.start + 1;
        let half = from + (SLOTS - from) / 2;
        let part_of = |slot: usize| match slot {
            slot if slot < from => None,
            slot if slot < half => Some((0, 1.0)),
            slot if slot < SLOTS => Some((1, 1.0)),
            slot => Some((2, 1.0 - Point::RAMP.reached(slot - SLOTS))),
        };
        let slots = || self.covariances.iter().take(2 * SLOTS).enumerate();
        let mut weights = [0.0; PARTS];
        for (slot, covariances) in slots() {
            if let Some((part, weight)) = part_of(slot).filter(|(_, weight)| *weight > 0.0) {
                parts[part].add(covariances, weight);
                weights[part] += weight;
            }
        }
        let mean = |slots: std::ops::Range<usize>| {
            let count = slots.len().max(1) as f64;
            slots.map(|slot| point.reached(slot)).sum::<f64>() / count
        };
        *reached = [mean(from..half), mean(half..SLOTS), 1.0];
        for (object, lasting) in self.lasting.iter().enumerate() {
            for (band, lasting) in lasting.iter().enumerate() {
                let mut now = *lasting;
                let mut sums = [(0.0, 0.0); PARTS];
                let mut steady = [0.0; PARTS];
                for (slot, covariances) in slots() {
                    now = covariances
                        .energy(object, band)
                        .max(now * left(LASTING, now));
                    if let Some((part, weight)) = part_of(slot) {
                        sums[part].0 += weight * now;
                        sums[part].1 += weight / (now + NOTHING);
                        steady[part] += weight * self.steady[slot][object][band];
                    }
                }
                for (((bare, (sum, inverse)), all), steady) in
                    bare.iter_mut().zip(sums).zip(weights).zip(steady)
                {
                    bare[object][band] = match all > 0.0 {
                        true => {
                            ((sum / all + NOTHING) * inverse / all).max(1.0)
                                * (1.0 + TONAL * (steady / all).powi(2))
                        }
                        false => 1.0,
                    };
                    bare[object][band] *= self.minded[band];
                }
            }
        }
        &self.heard
    }

    /// Take slots, each that of each of so many signals and then of each object.
    pub fn push(&mut self, signals: usize, slots: &[Slot]) {
        let Self {
            covariances,
            spare,
            tones,
            steady,
            ..
        } = self;
        let objects = tones.len();
        let slots = slots.chunks_exact(signals + objects);
        let had = covariances.len();
        for _ in slots.clone() {
            let spare = spare.pop();
            covariances.push_back(spare.unwrap_or_else(|| Covariances::new(signals, objects)));
        }
        both(
            || {
                let new = &mut covariances.make_contiguous()[had..];
                each(new, |index, sums| {
                    sums.clear();
                    sums.add_slot(slots.clone().nth(index).expect("a slot for each"));
                });
            },
            || {
                each(tones, |object, tones| {
                    tones.found.clear();
                    for slots in slots.clone() {
                        let found = tones.slot(&slots[signals + object]);
                        tones.found.push(found);
                    }
                });
            },
        );
        for slot in 0..slots.len() {
            let mut found = [[0.0; BANDS]; MAX_OBJECTS];
            for (found, tones) in found.iter_mut().zip(&*tones) {
                *found = tones.found[slot];
            }
            steady.push_back(found);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qmf::Analysis;
    use crate::testing::Noise;

    #[test]
    fn the_quick_bank_is_the_one_of_a_decoder() {
        let mut noise = Noise::new(6);
        let (mut quick, mut exact) = (Bank::new(), Analysis::default());
        for _ in 0..30 {
            let pcm = std::array::from_fn(|_| noise.next() as f32);
            for (a, b) in quick.slot(&pcm).iter().zip(exact.slot(&pcm)) {
                assert!(
                    (a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4,
                    "{a:?} {b:?}"
                );
            }
        }
    }

    /// Which slots there are in each part, and how far on the way they are: of one
    /// signal whose energy says which slot it is in.
    #[test]
    fn parts_are_of_the_slots_that_gains_are_heard_in() {
        let mut subbands = Subbands::new(1, 1, None);
        for slot in 0..2 * SLOTS {
            let mut covariances = Covariances::new(1, 1);
            let one = [[(8.0, 0.0); SUBBANDS]; 2];
            covariances.add_slot(&one);
            let mut sums = Covariances::new(1, 1);
            sums.add(&covariances, slot as f64);
            subbands.covariances.push_back(sums);
            subbands.steady.push_back([[0.0; BANDS]; MAX_OBJECTS]);
        }
        for (start, length) in [(0, 32), (10, 8), (20, 12), (31, 1)] {
            let point = Point { start, length };
            let from = start + 1;
            let half = from + (SLOTS - from) / 2;
            let Heard { parts, reached, .. } = subbands.hear(point);
            let ranges = [from..half, half..SLOTS, SLOTS..2 * SLOTS];
            for (n, range) in ranges.into_iter().enumerate() {
                // The next frame's gains take over in a line.
                let left = |slot: usize| match slot.checked_sub(SLOTS) {
                    None => 1.0,
                    Some(slot) => 1.0 - slot as f64 / SLOTS as f64,
                };
                let wanted: f64 = range.clone().map(|slot| left(slot) * slot as f64).sum();
                // Band 0 is a subband of 64 parts of an energy of 64.
                let found = parts[n].energy(0, 0);
                assert!((found - wanted).abs() < 1e-9, "{n}: {found}, {wanted}");
                let count = range.len().max(1) as f64;
                let way = |slot: usize| ((slot - start) as f64 / length as f64).min(1.0);
                let wanted = match n {
                    2 => 1.0,
                    _ => range.map(way).sum::<f64>() / count,
                };
                assert!((reached[n] - wanted).abs() < 1e-9, "{n}: {}", reached[n]);
            }
        }
    }

    /// The same sound has noise minded a thousand times as much below 2.25 kHz as
    /// from there on, a quarter as much where a decoder makes it up, and by their
    /// parts in the band that has both.
    #[test]
    fn noise_is_minded_by_what_there_is_to_spoil() {
        let bare = |crossover| {
            let mut subbands = Subbands::new(1, 1, crossover);
            let slots = [[(8.0, 0.0); SUBBANDS]; 2];
            (0..2 * SLOTS).for_each(|_| subbands.push(1, &slots));
            subbands.hear(Point::RAMP).bare[0][0]
        };
        let [none, made] = [None, Some(32)].map(bare);
        for band in 0..BANDS {
            let most = if BAND_STARTS[band] < 6 { 1e3 } else { 1.0 };
            assert!((none[band] / none[11] / most - 1.0).abs() < 1e-9, "{band}");
            // Of band 10, 23 to 35, a quarter is above subband 32.
            let less = [1.0, 13.0 / 16.0, 0.25][band.max(9) - 9];
            assert!(
                (made[band] / none[band] / less - 1.0).abs() < 1e-9,
                "{band}"
            );
        }
    }

    /// What a sound hides after it goes on in the next frame.
    #[test]
    fn a_frame_that_is_over_is_still_heard() {
        let mut subbands = Subbands::new(1, 1, None);
        for slot in 0..2 * SLOTS {
            let mut covariances = Covariances::new(1, 1);
            if slot == 0 {
                covariances.add_slot(&[[(8.0, 0.0); SUBBANDS]; 2]);
            }
            subbands.covariances.push_back(covariances);
            subbands.steady.push_back([[0.0; BANDS]; MAX_OBJECTS]);
        }
        let energy = subbands.covariances[0].energy(0, 0);
        assert!(energy > 0.0);
        for frame in 1..3 {
            subbands.advance();
            let left = energy * LASTING.powi((frame * SLOTS) as i32 - 1);
            assert!(
                (subbands.lasting[0][0] / left - 1.0).abs() < 1e-9,
                "{frame}"
            );
        }
    }

    /// Of steady noise little goes on, and of a tone all; and noise is heard more
    /// before an attack than after it, or in what does not change.
    #[test]
    fn noise_is_heard_in_tones_and_before_attacks() {
        let mut source = Noise::new(3);
        let attack = 80 * SUBBANDS;
        let mut sound = |n: usize| -> [f32; 3] {
            let noise = source.next() as f32;
            let tone = (0.7 * n as f32).sin();
            [noise, tone, if n < attack { 1e-3 * noise } else { noise }]
        };
        let samples: Vec<[f32; 3]> = (0..4 * SLOTS * SUBBANDS).map(&mut sound).collect();
        let objects = [0, 1, 2].map(|o| samples.iter().map(|x| x[o]).collect::<Vec<_>>());
        let mut subbands = Subbands::new(1, 3, None);
        let mut banks = [(); 3].map(|()| Bank::new());
        for at in (0..samples.len()).step_by(SUBBANDS) {
            let mut slots = [[(0.0, 0.0); SUBBANDS]; 4];
            for ((slot, bank), object) in slots[1..].iter_mut().zip(&mut banks).zip(&objects) {
                *slot = bank.slot(object[at..].first_chunk().unwrap());
            }
            subbands.push(1, &slots);
        }
        // The band of the tone, 5.3 kHz.
        let band = 8;
        let heard: Vec<_> = (0..3)
            .map(|_| {
                let bare = &subbands.hear(Point::RAMP).bare;
                let bare = [0, 1, 2].map(|o| bare[0][o][band].max(bare[1][o][band]));
                subbands.advance();
                bare
            })
            .collect();
        assert!(heard[1][0] < 3.0 && heard[2][0] < 3.0, "{heard:?}");
        assert!(heard[2][1] > 8.0, "{heard:?}");
        assert!(heard[2][2] > 100.0, "{heard:?}");
    }

    /// What is no sample is taken as another that is one, and once it is over all is
    /// as if it had not been there.
    #[test]
    fn a_sample_that_is_no_number_is_soon_over() {
        const FRAMES: usize = 16;
        let sound = |bad: Option<(usize, f32)>| {
            let mut source = Noise::new(11);
            let mut banks = [(); 2].map(|()| Bank::new());
            let mut slots = Vec::new();
            for slot in 0..FRAMES * SLOTS {
                for (index, bank) in banks.iter_mut().enumerate() {
                    let mut pcm = std::array::from_fn(|_| source.next() as f32);
                    if let Some((of, bad)) = bad.filter(|bad| slot == 40 && bad.0 == index) {
                        pcm[of + 7] = bad;
                    }
                    slots.push(bank.slot(&pcm.map(taken_as)));
                }
            }
            let mut subbands = Subbands::new(1, 1, None);
            subbands.push(1, &slots);
            for _ in 0..FRAMES - 2 {
                subbands.hear(Point::RAMP);
                subbands.advance();
            }
            let heard = subbands.hear(Point::RAMP);
            let bare = heard.bare.each_ref().map(|bare| bare[0]);
            (slots, bare)
        };
        let (clean, bare) = sound(None);
        // What is over full scale is a sample as any other.
        assert!(sound(Some((0, 7.9))).0 != sound(Some((0, 8.0))).0);
        for of in [0, 1] {
            for (bad, taken) in [
                (f32::NAN, 0.0),
                (f32::INFINITY, 8.0),
                (f32::NEG_INFINITY, -8.0),
                (1e30, 8.0),
            ] {
                let (slots, found) = sound(Some((of, bad)));
                assert!(slots == sound(Some((of, taken))).0, "{bad}");
                // A bank looks at ten slots.
                assert!(slots[..80] == clean[..80] && slots[100..] == clean[100..]);
                assert!(slots[80..100] != clean[80..100]);
                for (found, bare) in found.iter().flatten().zip(bare.iter().flatten()) {
                    assert!((found / bare - 1.0).abs() < 1e-5, "{bad}: {found}, {bare}");
                }
            }
        }
    }

    /// The mean of what is heard by that of its inverse, and what goes on, by the
    /// slots of each part: whatever was before, in frames that come one by one, and
    /// however loud all of it is.
    #[test]
    fn noise_is_heard_by_what_is_loud_around_it() {
        const FRAMES: usize = 6;
        const BAND: usize = 6;
        // The first slot of each part. The last slot is heard whatever the point is.
        let points = [(4, 8, [5, 18]), (31, 1, [32, 32]), (0, 32, [1, 16])];
        for scale in [1.0, 1e-4] {
            let mut source = Noise::new(4);
            // Loud at the end of each frame, and quiet from there on.
            let level = |slot| if slot % SLOTS > 28 { 40.0 } else { 0.1 };
            let sound: Vec<[f64; 2]> = (0..FRAMES * SLOTS)
                .map(|slot| {
                    let level = scale * level(slot) * (1.5 + source.next());
                    [level, (source.next() + 1.0) / 2.0]
                })
                .collect();
            let mut subbands = Subbands::new(1, 2, None);
            let give = |subbands: &mut Subbands, frame: usize| {
                for [level, share] in &sound[frame * SLOTS..][..SLOTS] {
                    let slots = [1.0, 1.0, *level].map(|x| [(x, 0.0); SUBBANDS]);
                    subbands.push(1, &slots);
                    subbands.steady.back_mut().unwrap()[1][BAND] = *share;
                }
            };
            give(&mut subbands, 0);
            for frame in 0..FRAMES - 1 {
                give(&mut subbands, frame + 1);
                let (start, length, [first, second]) = points[frame % 3];
                // The sum of the weights, and by them of the energy, of what is
                // heard, of its inverse and of what goes on.
                let mut sums = [[0.0; 5]; PARTS];
                let mut now: f64 = 0.0;
                for (slot, [level, share]) in sound[..(frame + 2) * SLOTS].iter().enumerate() {
                    // Three subbands.
                    let energy = 3.0 * level * level / 64.0;
                    now = energy.max(0.89 * now);
                    let (part, weight) = match slot.checked_sub(frame * SLOTS) {
                        Some(slot) if slot >= 32 => (2, 1.0 - (slot - 32) as f64 / 32.0),
                        Some(slot) if slot >= second => (1, 1.0),
                        Some(slot) if slot >= first => (0, 1.0),
                        _ => continue,
                    };
                    let all = [1.0, energy, now, 1.0 / now, *share];
                    let sums = sums[part].iter_mut().zip(all);
                    sums.for_each(|(sum, x)| *sum += weight * x);
                }
                let heard = subbands.hear(Point { start, length });
                for (part, [all, energy, now, inverse, share]) in sums.into_iter().enumerate() {
                    let wanted = match all > 0.0 {
                        true => now * inverse / (all * all) * (1.0 + 10.0 * (share / all).powi(2)),
                        false => 1.0,
                    };
                    let found = heard.bare[part][1][BAND];
                    assert!(
                        (found / wanted - 1.0).abs() < 1e-3,
                        "{frame} {part}: {found}, {wanted}"
                    );
                    let found = heard.parts[part].energy(1, BAND);
                    assert!(
                        (found - energy).abs() <= 1e-9 * energy,
                        "{frame} {part}: {found}"
                    );
                }
                subbands.advance();
            }
        }
    }

    /// Of a sound that is over nothing is left in the end, and never a number so small
    /// that it is slow to reckon with.
    #[test]
    fn nothing_is_left_of_a_sound_in_the_end() {
        let mut subbands = Subbands::new(1, 1, None);
        let mut source = Noise::new(5);
        let sound: Slot = std::array::from_fn(|_| (source.next(), source.next()));
        subbands.push(1, &[sound; 2 * SLOTS]);
        // Half a minute, as numbers go.
        for frame in 0..800 {
            subbands.push(1, &vec![[(0.0, 0.0); SUBBANDS]; 2 * SLOTS]);
            subbands.advance();
            let tones = &subbands.tones[0];
            let common = tones.common.iter().flat_map(|x| [x.0, x.1]);
            let all = common.chain(tones.energy).chain(subbands.lasting[0]);
            let all: Vec<f64> = all.collect();
            assert!(!all.iter().any(|x| x.is_subnormal()), "frame {frame}");
            assert!(frame != 0 || tones.common.iter().all(|x| x.0 != 0.0));
            assert!(frame != 0 || subbands.lasting[0].iter().all(|&x| x != 0.0));
            assert!(frame != 799 || all.iter().all(|&x| x == 0.0));
        }
    }

    /// Nor of what was in common, while sounds go on that have nothing in common.
    #[test]
    fn nothing_in_common_is_left_in_the_end() {
        let mut tones = Tones::new();
        for slot in 0..40_000 {
            // All of them alike, and then one now and then.
            let level = f64::from(u8::from(slot < 100 || slot % 17 == 0));
            tones.slot(&[(0.6 * level, 0.8 * level); SUBBANDS]);
            let mut common = tones.common.iter().flat_map(|x| [x.0, x.1]);
            assert!(!common.any(|x| x.is_subnormal()), "slot {slot}");
        }
        assert!(tones.common.iter().all(|x| *x == (0.0, 0.0)));
        assert!(tones.energy.iter().all(|&energy| energy > 0.1));
    }

    /// However fast it turns, all of a tone goes on, and once it is over that fades
    /// by 0.97 a slot, against an energy that still has it for twelve.
    #[test]
    fn a_tone_goes_on_whatever_its_phase() {
        for turn in [0.0, 0.1, 0.7, 1.3, 2.9] {
            let mut tones = Tones::new();
            let mut share = 0.0;
            for slot in 0..400 {
                let phase = turn * f64::from(slot);
                share = tones.slot(&[(phase.cos(), phase.sin()); SUBBANDS])[3];
            }
            assert!((share - 1.0).abs() < 1e-4, "{turn}: {share}");
            let steady = 1.0 / (1.0 - 0.97);
            let (mut common, mut energy) = (steady, steady);
            for slot in 0..30 {
                let share = tones.slot(&[(0.0, 0.0); SUBBANDS])[3];
                common *= 0.97;
                energy = 0.97 * energy + if slot < 12 { 0.5 } else { 0.0 };
                assert!((share - common / energy).abs() < 1e-4, "{slot}: {share}");
            }
        }
    }
}
