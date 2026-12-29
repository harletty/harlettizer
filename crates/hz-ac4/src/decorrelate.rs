//! What a decoder decorrelates from the downmix: TS 103 190-2 §5.7.3.5, with the
//! filters and the ducker of TS 103 190-1 §5.7.7.4.
//!
//! Each is an all-pass filter in every subband, behind a delay of 7 to 12 time
//! slots. It has the energy of what goes in and next to nothing else in common
//! with it. After a sound that is much louder than what follows, the ducker
//! lowers what the filter still gives of it.

use crate::qmf::{SUBBANDS, Slot};

/// The first subband of each region of table 198, its delay in slots, and how
/// many coefficients its filters have beside the first.
const REGIONS: [(usize, usize, usize); 3] = [(0, 7, 7), (7, 10, 4), (23, 12, 2)];

const LONGEST: usize = 7;
/// Slots kept: that of the longest delay, and the one that goes in.
const KEPT: usize = 12 + 1;

/// The energy under which there is none, in what goes in and in what a filter or a
/// ducker has left of it. It would go on for ever, in numbers so small that some
/// machines are slow to reckon with them.
const NOTHING: f64 = 1e-60;

/// Tables 199 to 201: `a[1]` on, of D0, D1 and D2 in each region.
const FILTERS: [[&[f64]; 3]; 3] = [
    [
        &[0.5306, -0.4533, -0.6248, 0.0424, 0.4237, 0.4311, 0.1688],
        &[-0.4178, 0.1082, -0.2368, -0.1014, -0.1052, -0.3528, 0.4665],
        &[0.4007, 0.4747, 0.2611, -0.1211, -0.4248, -0.2989, -0.1932],
    ],
    [
        &[0.5561, -0.3039, -0.5024, -0.1850],
        &[0.0425, 0.3235, -0.1556, 0.4958],
        &[-0.4361, 0.0345, 0.5215, -0.4178],
    ],
    [&[0.5773, 0.3321], &[0.2327, -0.3901], &[-0.6057, 0.3804]],
];

/// Which of them each decorrelator of A-JOC is, in turn.
const ORDER: [usize; 3] = [0, 2, 1];

/// The parameter bands of the ducker: table 197, for fifteen.
const DUCKED: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14, 18, 23, 35, 64];

/// Pseudocode 112.
const ALPHA: f64 = 0.765_928_338_364_65;
const ALPHA_SMOOTH: f64 = 0.25;
const GAMMA: f64 = 1.5;
/// By samples that are 32768 at full scale, as the output of a decoder's
/// transform is; here they are 1.
const EPSILON: f64 = 1e-9 / (32_768.0 * 32_768.0);

/// Pseudocode 112, for one band. "The previous frame" of the text is the time
/// slot before: its energy is that of one slot (pseudocode 113).
#[derive(Clone, Copy, Debug, Default)]
struct Ducker {
    peak: f64,
    smooth: f64,
    difference: f64,
}

impl Ducker {
    /// The gain of what is given for a slot in which this goes in.
    fn gain(&mut self, energy: f64) -> f64 {
        self.peak = (ALPHA * self.peak).max(energy);
        self.smooth += ALPHA_SMOOTH * (energy - self.smooth);
        self.difference += ALPHA_SMOOTH * (self.peak - energy - self.difference);
        // As long as it is no louder and no quieter, there is less and less of it.
        if self.difference.abs() < 1e-30 * self.smooth {
            self.difference = 0.0;
        }
        match GAMMA * self.difference > self.smooth {
            true => self.smooth / (GAMMA * (self.difference + EPSILON)),
            false => 1.0,
        }
    }

    /// The most there is of what went in before.
    fn left(&self) -> f64 {
        self.peak.max(self.smooth).max(self.difference)
    }
}

const NONE: Slot = [(0.0, 0.0); SUBBANDS];

/// One of the decorrelators of A-JOC, with all that it still has to give.
#[derive(Clone, Debug)]
pub(crate) struct Decorrelator {
    which: usize,
    /// The slots that went in, a ring, and where the next goes.
    late: [Slot; KEPT],
    next: usize,
    /// What each filter has yet to add to its output, the next slot's first.
    kept: [Slot; LONGEST],
    duckers: [Ducker; DUCKED.len() - 1],
}

impl Decorrelator {
    /// The one with this index in the stream.
    pub fn new(index: usize) -> Self {
        Self {
            which: ORDER[index % ORDER.len()],
            late: [NONE; KEPT],
            next: 0,
            kept: [NONE; LONGEST],
            duckers: Default::default(),
        }
    }

    /// Pseudocodes 111 to 114, for a time slot.
    pub fn slot(&mut self, input: &Slot) -> Slot {
        let mut out = NONE;
        let input = &input.map(|x| {
            if energy(&[x]) < NOTHING {
                (0.0, 0.0)
            } else {
                x
            }
        });
        self.late[self.next] = *input;
        for (region, &(start, delay, length)) in REGIONS.iter().enumerate() {
            let end = REGIONS.get(region + 1).map_or(SUBBANDS, |next| next.0);
            let late = &self.late[(self.next + KEPT - delay) % KEPT][start..end];
            let a = FILTERS[region][self.which];
            let out = &mut out[start..end];
            // b[i] is a[length − i], and a[0] is 1.
            let first = a[length - 1];
            for ((y, x), kept) in out.iter_mut().zip(late).zip(&self.kept[0][start..end]) {
                *y = (first * x.0 + kept.0, first * x.1 + kept.1);
            }
            for i in 1..=length {
                let (b, a) = (if i == length { 1.0 } else { a[length - i - 1] }, a[i - 1]);
                let (to, from) = self.kept.split_at_mut(i);
                let more = from.first().filter(|_| i < length);
                let more = more.unwrap_or(&NONE)[start..end].iter();
                let to = to[i - 1][start..end].iter_mut();
                for (((to, more), x), y) in to.zip(more).zip(late).zip(&*out) {
                    *to = (b * x.0 - a * y.0 + more.0, b * x.1 - a * y.1 + more.1);
                }
            }
        }
        self.next = (self.next + 1) % KEPT;
        for (ducker, range) in self.duckers.iter_mut().zip(DUCKED.windows(2)) {
            let range = range[0]..range[1];
            let given = energy(&input[range.clone()]);
            let gain = ducker.gain(given);
            for y in &mut out[range.clone()] {
                *y = (gain * y.0, gain * y.1);
            }
            // A ducker is not done before the filters it lowers are.
            let mut left = 0.0;
            for subband in range.filter(|&subband| input[subband] == (0.0, 0.0)) {
                left += forget(&mut self.kept, subband);
            }
            if given == 0.0 && left == 0.0 && ducker.left() < NOTHING {
                *ducker = Ducker::default();
            }
        }
        out
    }
}

/// The energy of what a filter has yet to add in a subband: none if it is next to it,
/// and then it adds nothing.
fn forget(kept: &mut [Slot; LONGEST], subband: usize) -> f64 {
    let left = kept.iter().map(|kept| energy(&kept[subband..][..1])).sum();
    if left < NOTHING {
        kept.iter_mut().for_each(|kept| kept[subband] = (0.0, 0.0));
        return 0.0;
    }
    left
}

fn energy(subbands: &[(f64, f64)]) -> f64 {
    subbands.iter().map(|x| x.0 * x.0 + x.1 * x.1).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Noise;

    fn noise(source: &mut Noise, level: f64) -> Slot {
        std::array::from_fn(|_| (level * source.next(), level * source.next()))
    }

    /// Subbands at both ends of each region of table 198, and how late they are.
    const DELAYS: [(usize, usize); 6] = [(0, 7), (6, 7), (7, 10), (22, 10), (23, 12), (63, 12)];

    /// The difference equation of pseudocode 111 as it is written, with every
    /// sample there ever was at hand: what a subband is before it is ducked.
    fn filtered(input: &[Slot], index: usize, subband: usize) -> Vec<(f64, f64)> {
        let region = [7, 23, 64].iter().position(|&end| subband < end).unwrap();
        let (delay, length) = [(7, 7), (10, 4), (12, 2)][region];
        let mut a = vec![1.0];
        a.extend(FILTERS[region][[0, 2, 1][index]]);
        assert_eq!(a.len(), length + 1);
        let of = |part: fn(&(f64, f64)) -> f64| {
            let mut out = vec![0.0; input.len()];
            for n in 0..input.len() {
                let x =
                    |i: usize| (n.checked_sub(delay + i)).map_or(0.0, |n| part(&input[n][subband]));
                let y = |i: usize| n.checked_sub(i).map_or(0.0, |n| out[n]);
                let ahead: f64 = (0..=length).map(|i| a[length - i] * x(i)).sum();
                let back: f64 = (1..=length).map(|i| a[i] * y(i)).sum();
                out[n] = ahead - back;
            }
            out
        };
        of(|x| x.0).into_iter().zip(of(|x| x.1)).collect()
    }

    /// The coefficients are the ones above: that they
    /// are those of the text is told by what a decoder plays (docs/ac4-notes.md).
    #[test]
    fn the_filters_are_those_of_the_equation() {
        let mut source = Noise::new(5);
        // As loud all the time, which is not ducked.
        let mut turned = |_| {
            let turn = 3.0 * source.next();
            (0.1 * turn.cos(), 0.1 * turn.sin())
        };
        let input: Vec<Slot> = (0..200).map(|_| std::array::from_fn(&mut turned)).collect();
        for index in 0..3 {
            let mut decorrelator = Decorrelator::new(index);
            let made: Vec<Slot> = input.iter().map(|slot| decorrelator.slot(slot)).collect();
            for (subband, _) in DELAYS {
                let wanted = filtered(&input, index, subband);
                for (n, (made, wanted)) in made.iter().zip(wanted).enumerate() {
                    let off =
                        (made[subband].0 - wanted.0).abs() + (made[subband].1 - wanted.1).abs();
                    assert!(off < 1e-12, "{index} {subband} {n}");
                }
            }
        }
    }

    #[test]
    fn what_comes_out_is_as_loud_and_has_nothing_in_common() {
        let mut source = Noise::new(9);
        let mut all: Vec<_> = (0..3).map(Decorrelator::new).collect();
        let mut products = [[0.0; 4]; 4];
        for _ in 0..4000 {
            let input = noise(&mut source, 0.1);
            let mut slots = vec![input];
            slots.extend(all.iter_mut().map(|one| one.slot(&input)));
            for (row, a) in products.iter_mut().zip(&slots) {
                for (sum, b) in row.iter_mut().zip(&slots) {
                    *sum += a
                        .iter()
                        .zip(b)
                        .map(|(a, b)| a.0 * b.0 + a.1 * b.1)
                        .sum::<f64>();
                }
            }
        }
        for (a, row) in products.iter().enumerate() {
            for (b, product) in row.iter().enumerate() {
                let ratio = product / products[0][0];
                // What two of them make of the same sound has something in
                // common: 0.54 above subband 23 for D0 and D1.
                let (wanted, off) = match (a == b, a == 0 || b == 0) {
                    (true, _) => (1.0, 0.05),
                    (_, true) => (0.0, 0.02),
                    _ => (0.0, 0.5),
                };
                assert!((ratio - wanted).abs() < off, "{a} {b}: {ratio}");
            }
        }
    }

    /// What the filters still give of a burst is lowered, and not what is as loud
    /// all the time.
    #[test]
    fn a_burst_is_ducked() {
        let given = |level: f64| {
            let mut source = Noise::new(2);
            let mut decorrelator = Decorrelator::new(0);
            let mut after = 0.0;
            for slot in 0..60 {
                let loud = if slot == 20 { level } else { 0.01 };
                let out = decorrelator.slot(&noise(&mut source, loud));
                if slot > 20 {
                    after += energy(&out);
                }
            }
            after
        };
        let burst = energy(&noise(&mut Noise::new(2), 1.0));
        assert!((0.8..1.2).contains(&(given(0.01) / (39.0 * burst * 1e-4))));
        assert!(given(1.0) < 0.05 * burst, "{}", given(1.0) / burst);
    }

    /// Each band by what goes into it, as it does, whatever is in the others.
    #[test]
    fn a_band_is_ducked_by_its_own_energy() {
        const BANDS: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14, 18, 23, 35, 64];
        // The last so quiet that EPSILON counts.
        let cases = [
            (0, 1, 1.0),
            (9, 11, 1.0),
            (23, 35, 1.0),
            (35, 64, 1.0),
            (35, 64, 1e-7),
        ];
        for (first, end, scale) in cases {
            let mut source = Noise::new(3);
            let input = (0..60).map(|slot| {
                let mut input = noise(&mut source, 0.01 * scale);
                if slot == 20 {
                    input[first..end].copy_from_slice(&noise(&mut source, scale)[first..end]);
                }
                input
            });
            let input: Vec<Slot> = input.collect();
            let mut decorrelator = Decorrelator::new(1);
            let made: Vec<Slot> = input.iter().map(|slot| decorrelator.slot(slot)).collect();
            let mut least = [1.0f64; SUBBANDS];
            for subband in 0..SUBBANDS {
                let band = BANDS.iter().rposition(|&start| start <= subband).unwrap();
                let mut ducker = Ducker::default();
                for (n, all) in filtered(&input, 1, subband).into_iter().enumerate() {
                    let gain = ducker.gain(energy(&input[n][BANDS[band]..BANDS[band + 1]]));
                    least[subband] = least[subband].min(gain);
                    let made = made[n][subband];
                    let off = (made.0 - gain * all.0).abs() + (made.1 - gain * all.1).abs();
                    assert!(off < 1e-12 * scale, "{first}: subband {subband}, slot {n}");
                }
            }
            let (loud, others) = (least[first], least[(first + 32) % SUBBANDS]);
            assert!(
                loud < 0.05 && (others > 0.1 || scale < 1.0),
                "{first}: {loud} {others}"
            );
        }
    }

    /// Pseudocode 112 with the numbers it has, over a burst and what follows.
    #[test]
    fn the_ducker_is_that_of_the_text() {
        let (mut ducker, mut state) = (Ducker::default(), [0.0f64; 3]);
        let mut ducked = 0;
        for slot in 0..40 {
            let energy = [1e-3, 2.0][usize::from(slot == 10)] / 2f64.powi(slot / 4);
            let [peak, smooth, difference] = &mut state;
            *peak = (0.76592833836465 * *peak).max(energy);
            *smooth = 0.75 * *smooth + 0.25 * energy;
            *difference = 0.75 * *difference + 0.25 * (*peak - energy);
            let wanted = match 1.5 * *difference > *smooth {
                true => *smooth / (1.5 * *difference),
                false => 1.0,
            };
            ducked += usize::from(wanted < 0.5);
            assert!((ducker.gain(energy) - wanted).abs() < 1e-9, "slot {slot}");
        }
        assert!(ducked > 5, "{ducked}");
        // EPSILON counts where samples of 16 bits would be all noughts.
        let mut quiet = Ducker::default();
        let least = 1e-9 / 32_768f64.powi(2);
        quiet.gain(4.0 * least);
        let (peak, smooth) = (4.0 * 0.76592833836465 * least, 0.75 * least);
        let wanted = smooth / (1.5 * (0.25 * peak + least));
        assert!((quiet.gain(0.0) - wanted).abs() < 1e-9);
        // Table 197.
        let bands = [1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 12, 29];
        assert!(DUCKED.windows(2).map(|band| band[1] - band[0]).eq(bands));
    }

    /// Nor is one left by a sound that goes on, more quietly or as good as not at all.
    #[test]
    fn a_ducker_has_no_number_too_small() {
        for (level, over) in [(0.1, false), (1e-25, false), (1e-31, true), (1e-160, true)] {
            let mut decorrelator = Decorrelator::new(0);
            decorrelator.slot(&[(0.8, 0.0); SUBBANDS]);
            for slot in 0..6000 {
                decorrelator.slot(&[(level, 0.0); SUBBANDS]);
                for one in &decorrelator.duckers {
                    let all = [one.peak, one.smooth, one.difference];
                    assert!(!all.iter().any(|x| x.is_subnormal()), "{level}: {slot}");
                }
                let kept = decorrelator.kept.iter().flatten();
                assert!(
                    !kept.copied().any(|x| x.0.is_subnormal()),
                    "{level}: {slot}"
                );
            }
            let done = decorrelator.duckers.iter().all(|one| one.left() == 0.0);
            assert_eq!(done, over, "{level}");
            assert!(decorrelator.duckers.iter().all(|one| one.difference == 0.0));
        }
    }

    /// Whatever goes on in other subbands, of the same band of a ducker too. No number
    /// is ever so small that it is slow to reckon with.
    #[test]
    fn silence_is_silence_in_the_end() {
        for index in 0..3 {
            for loud in [None, Some(0), Some(40)] {
                let mut source = Noise::new(1);
                let mut decorrelator = Decorrelator::new(index);
                decorrelator.slot(&noise(&mut source, 1.0));
                let left = |one: &Decorrelator, subband: usize| {
                    let kept = one.kept.iter().map(|kept| energy(&kept[subband..][..1]));
                    kept.sum::<f64>()
                };
                let mut last = NONE;
                for slot in 0..4000 {
                    let mut input = noise(&mut source, 1.0);
                    for (subband, x) in input.iter_mut().enumerate() {
                        if loud != Some(subband) {
                            *x = (0.0, 0.0);
                        }
                    }
                    let before = [5, 60].map(|subband| left(&decorrelator, subband));
                    last = decorrelator.slot(&input);
                    // Not while there is anything to speak of.
                    for (subband, before) in [5, 60].into_iter().zip(before) {
                        let left = left(&decorrelator, subband);
                        assert!(left > 0.0 || before < 1e-58, "{before}");
                    }
                    if slot % 20 == 0 {
                        let kept = decorrelator.kept.iter().flatten().flat_map(|x| [x.0, x.1]);
                        let duckers = decorrelator.duckers.iter();
                        let duckers =
                            duckers.flat_map(|one| [one.peak, one.smooth, one.difference]);
                        assert!(!kept.chain(duckers).any(f64::is_subnormal), "slot {slot}");
                    }
                }
                for subband in (0..SUBBANDS).filter(|&subband| loud != Some(subband)) {
                    assert!(last[subband] == (0.0, 0.0) && left(&decorrelator, subband) == 0.0);
                }
                for (ducker, band) in decorrelator.duckers.iter().zip(DUCKED.windows(2)) {
                    let silent = !loud.is_some_and(|loud| (band[0]..band[1]).contains(&loud));
                    assert_eq!(ducker.left() == 0.0, silent, "{index} {loud:?} {band:?}");
                }
            }
        }
    }
}
