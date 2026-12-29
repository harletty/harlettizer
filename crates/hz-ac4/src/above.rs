//! What the fit goes by over a crossover, where a decoder makes the downmix up.
//!
//! What it makes there has the energies of what was, and nothing of its waveform:
//! copies of what is under the crossover, that go together as those do and not as
//! the signals did. There is no error of samples to make small. But it is known
//! here, all of it, since the encoder has a decoder's extension
//! ([`crate::extender`]). So an object is given the mix of those signals that is
//! as loud as what of it was in them:
//!
//! - which signals, and how much of each to the others, is what least squares say
//!   of the signals as they were: an object is looked for where it is;
//! - how loud is by the energies: of the object, of what that mix was made of then,
//!   and of what it is made of now.
//!
//! What is missing after that of the energy of an object is for the decorrelators,
//! as anywhere. They do not make up for all of it, by what noise costs, so that a mix
//! is made louder to begin with by half of what is missing, in decibels. Without
//! any it is as loud as the object: there is nothing else to tell what is made up
//! by, and what two objects share is then in both.
//!
//! The error of other gains is the energy of what they make
//! differently. That is what the fit takes from this: products like those of a
//! waveform, of an object that the mix would be all of. They are added to those of
//! what is coded in the band the crossover is in, which has one gain for both.

use crate::aspx::{Groups, Interval};
use crate::estimate::Square;
use crate::extender::{self, Extender};
use crate::qmf::{SUBBANDS, Slot};
use crate::subbands::Bank;
use crate::threads::{each, each_two};
use std::collections::VecDeque;

/// Full scale of [`Extender`].
const FULL_SCALE: f64 = 32768.0;

/// The energy of the samples of a slot, against that of its subbands.
const ENERGY: f64 = 1.0 / 64.0;

/// Slots that one mix is of.
const BLOCK: usize = 16;
const BLOCKS: usize = extender::FRAME / BLOCK;

/// The share of the mean energy of the signals that each is taken to have beside
/// its own, as in the fit of the rest.
const RIDGE: f64 = 1e-4;

/// Energy that is none.
const NOTHING: f64 = 1e-18;

/// How much louder a mix is made at most. Signals that did not cancel and now do are
/// not made up for past this: 6 dB. A mix that is too loud is made as quiet as it
/// takes.
const MOST: f64 = 2.0;

pub(crate) const NONE: Slot = [(0.0, 0.0); SUBBANDS];

/// Takes the slots of a downmix and its objects, and gives a frame of them as a
/// decoder has it once it is there, with what the fit goes by.
#[derive(Clone, Debug)]
pub(crate) struct Above {
    crossover: usize,
    end: usize,
    signals: Vec<Signal>,
    /// Of each signal, slots as they were over the crossover, and of each object,
    /// from the first that is not made yet on.
    were: Vec<Vec<Slot>>,
    objects: Vec<Vec<Slot>>,
    /// What the frames say, from that before the first not made yet on: it is
    /// said a frame before. None before the first.
    said: VecDeque<Option<Vec<Interval>>>,
    /// Whether a frame has been made that nothing was said of.
    over: bool,
    spare: Vec<Vec<Interval>>,
    /// The frame last made of each signal.
    made: Vec<Vec<Slot>>,
    /// One for each block of a frame.
    mixes: [Mix; BLOCKS],
}

/// What a signal is made with.
#[derive(Clone, Debug)]
struct Signal {
    extender: Extender,
    bank: Bank,
    /// Its slots as they are coded, from the first that is not made yet on.
    coded: Vec<Slot>,
    /// Room for a frame at the full scale of the extender.
    scaled: Vec<Slot>,
}

/// Finds the mixes of a block of slots in some subbands.
#[derive(Clone, Debug)]
struct Mix {
    /// The products of the signals as they were with one another, and as they
    /// are made.
    were: Square,
    now: Square,
    /// For each object, a gain for each signal.
    gains: Vec<Vec<f64>>,
    /// Whether decorrelators make up for what the signals had not of an object.
    filled: bool,
}

/// The real part of what two slots have in common in some subbands.
fn common(a: &Slot, b: &Slot, subbands: std::ops::Range<usize>) -> f64 {
    let both = a[subbands.clone()].iter().zip(&b[subbands]);
    ENERGY * both.map(|(a, b)| a.0 * b.0 + a.1 * b.1).sum::<f64>()
}

impl Above {
    pub fn new(signals: usize, objects: usize, filled: bool, groups: &Groups) -> Self {
        let none = |count: usize| vec![Vec::new(); count];
        Self {
            crossover: groups.crossover(),
            end: groups.end(),
            signals: vec![
                Signal {
                    extender: Extender::new(groups),
                    bank: Bank::new(),
                    coded: Vec::new(),
                    scaled: Vec::new(),
                };
                signals
            ],
            were: none(signals),
            objects: none(objects),
            said: VecDeque::from([None]),
            over: false,
            spare: Vec::new(),
            made: none(signals),
            mixes: [(); BLOCKS].map(|()| Mix {
                were: Square::new(signals),
                now: Square::new(signals),
                gains: vec![vec![0.0; signals]; objects],
                filled,
            }),
        }
    }

    /// The first subband that is not coded.
    pub fn crossover(&self) -> usize {
        self.crossover
    }

    /// Take what the next frame says of each signal, which is too late once a frame has
    /// been made without it: it would be taken for a later one.
    pub fn say<'a>(&mut self, intervals: impl Iterator<Item = &'a Interval>) {
        assert!(!self.over, "a frame says it before its samples");
        let mut said = self.spare.pop().unwrap_or_default();
        said.clear();
        said.extend(intervals.cloned());
        assert_eq!(said.len(), self.signals.len(), "an interval a signal");
        self.said.push_back(Some(said));
    }

    /// Take the next slots: of each signal as it is coded, with the samples of what
    /// was over the crossover of it, and of each object.
    pub fn take<'a>(
        &mut self,
        coded: impl Fn(usize) -> &'a [Slot] + Sync,
        were: &[&[f32]],
        objects: impl Fn(usize) -> &'a [Slot],
    ) {
        each_two(&mut self.signals, &mut self.were, |index, signal, slots| {
            signal.coded.extend_from_slice(coded(index));
            let were = were[index].as_chunks::<SUBBANDS>().0.iter();
            slots.extend(were.map(|pcm| signal.bank.slot(pcm)));
        });
        for (index, slots) in self.objects.iter_mut().enumerate() {
            slots.extend_from_slice(objects(index));
        }
    }

    /// Make the next frame if all of it is there, and so many slots after it as a
    /// decoder is late.
    pub fn make(&mut self) -> bool {
        if self.signals[0].coded.len() < extender::FRAME + extender::DELAY {
            return false;
        }
        self.over |= self.said.is_empty();
        let said = self.said.pop_front().flatten();
        each_two(&mut self.signals, &mut self.made, |index, signal, made| {
            let slots = signal.coded[extender::DELAY..][..extender::FRAME].iter();
            let scaled = |by: f64| move |slot: &Slot| slot.map(|(re, im)| (by * re, by * im));
            signal.scaled.clear();
            signal.scaled.extend(slots.map(scaled(FULL_SCALE)));
            let interval = said.as_ref().map(|said| &said[index]);
            signal.extender.frame(&signal.scaled, interval, made);
            for slot in made.iter_mut() {
                *slot = scaled(1.0 / FULL_SCALE)(slot);
            }
        });
        self.spare.extend(said);
        true
    }

    /// The slots of the frame last made: of each signal, and then of each object.
    pub fn made(&self) -> impl Iterator<Item = &[Slot]> {
        let made = self.made.iter().map(|slots| &slots[..]);
        made.chain(self.objects.iter().map(|slots| &slots[..extender::FRAME]))
    }

    /// Give the products of each slot of the frame last made in the subbands over
    /// the crossover of each band, to what there is for that slot: `give` has that,
    /// the band, those of the signals, row by row, and the gains of the mix of each
    /// object.
    ///
    /// # Panics
    /// If there is not something for each slot of a frame.
    pub fn products<T: Send>(
        &mut self,
        bands: &[usize],
        slots: &mut [T],
        give: impl Fn(&mut T, usize, &Square, &[Vec<f64>]) + Sync,
    ) {
        assert_eq!(slots.len(), extender::FRAME, "one for each slot");
        let first = bands.partition_point(|&start| start <= self.crossover) - 1;
        let all = [&self.were[..], &self.made, &self.objects];
        let mut slots = slots.chunks_exact_mut(BLOCK);
        let mut blocks = self.mixes.each_mut().map(|mix| (mix, slots.next()));
        each(&mut blocks, |block, (mix, given)| {
            let given = given.as_deref_mut().expect("as many blocks");
            for (band, borders) in bands.windows(2).enumerate().skip(first) {
                let subbands = borders[0].max(self.crossover)..borders[1].min(self.end);
                if subbands.is_empty() {
                    continue;
                }
                let slots = block * BLOCK..(block + 1) * BLOCK;
                mix.find(all, slots.clone(), subbands.clone());
                for (slot, given) in slots.zip(given.iter_mut()) {
                    let Mix { now, gains, .. } = &mut **mix;
                    now.fill(|a, b| {
                        let [a, b] = [a, b].map(|signal| &self.made[signal][slot]);
                        common(a, b, subbands.clone())
                    });
                    give(given, band, now, gains);
                }
            }
        });
    }

    /// Drop the frame last made.
    pub fn advance(&mut self) {
        let coded = self.signals.iter_mut().map(|signal| &mut signal.coded);
        for slots in coded.chain(&mut self.were).chain(&mut self.objects) {
            slots.drain(..extender::FRAME);
        }
    }
}

/// What two have in common over a block.
fn over_block(a: &[Slot], b: &[Slot], subbands: &std::ops::Range<usize>) -> f64 {
    let both = a.iter().zip(b);
    both.map(|(a, b)| common(a, b, subbands.clone())).sum()
}

impl Mix {
    /// The mix of each object in some slots and subbands: `were` and `now` are the
    /// signals.
    fn find(
        &mut self,
        [were, now, objects]: [&[Vec<Slot>]; 3],
        slots: std::ops::Range<usize>,
        subbands: std::ops::Range<usize>,
    ) {
        let between = |all: &[Vec<Slot>], a: usize, b: usize| {
            over_block(&all[a][slots.clone()], &all[b][slots.clone()], &subbands)
        };
        self.now.fill(|a, b| between(now, a, b));
        self.were.fill(|a, b| between(were, a, b));
        let mean = (0..were.len()).map(|signal| self.were.row(signal)[signal]);
        let mean = mean.sum::<f64>() / were.len() as f64;
        self.were.add_to_each(RIDGE * mean + NOTHING);
        let factor = self.were.factor();
        for (gains, object) in self.gains.iter_mut().zip(objects) {
            let object = &object[slots.clone()];
            for (gain, were) in gains.iter_mut().zip(were) {
                *gain = over_block(&were[slots.clone()], object, &subbands);
            }
            // The energy of the best mix is the sum of the squares halfway to it.
            factor.half(gains);
            let found: f64 = gains.iter().map(|x| x * x).sum();
            factor.other_half(gains);
            let whole = over_block(object, object, &subbands);
            let wanted = match self.filled {
                true => (found * whole).sqrt(),
                false => whole,
            };
            let made: f64 = self.now.times(gains).zip(&*gains).map(|(a, b)| a * b).sum();
            let louder = (wanted / (made + NOTHING)).max(0.0).sqrt().min(MOST);
            gains.iter_mut().for_each(|gain| *gain *= louder);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ajoc::BAND_STARTS;
    use crate::aspx::{Envelope, Floor, Framing};
    use crate::extension::Extension;
    use crate::qmf::Analysis;
    use crate::testing::Noise;

    const FRAME: usize = extender::FRAME * SUBBANDS;

    /// What frames say, louder and quieter in turn.
    fn said(frames: usize) -> Vec<Interval> {
        let one = |frame: usize| {
            let level = |by: i8| Envelope::new(true, [12 + by + (frame % 3) as i8; _]);
            Interval::new(
                Framing::even(2),
                &[level(0), level(4)],
                &[Floor::new([6; _]); 2],
            )
        };
        (0..frames).map(one).collect()
    }

    /// The slots that are made are those a decoder makes, 352 samples late, frame
    /// by frame, of the frame that came last and what the one before it said.
    #[test]
    fn a_frame_is_made_as_a_decoder_does() {
        let frames = 6;
        let mut noise = Noise::new(4);
        let coded: Vec<f32> = (0..frames * FRAME)
            .map(|_| noise.next() as f32 / 4.0)
            .collect();
        let groups = Extension::above(9_000).groups();
        let said = said(frames);
        // The slots of all of it, so many samples late.
        let slots = |late: usize| -> Vec<Slot> {
            let mut bank = Analysis::default();
            let samples: Vec<f32> = std::iter::repeat_n(0.0, late)
                .chain(coded.clone())
                .collect();
            samples
                .as_chunks()
                .0
                .iter()
                .map(|pcm| bank.slot(pcm))
                .collect()
        };
        let mut extender = Extender::new(&groups);
        let played = slots(352);
        let mut above = Above::new(1, 1, false, &groups);
        let given = slots(352 + extender::DELAY * SUBBANDS);
        let given = given.chunks_exact(extender::FRAME);
        for (frame, given) in given.take(frames - 1).enumerate() {
            above.say(said[frame..][..1].iter());
            above.take(|_| given, &[&[0.0; FRAME]], |_| given);
            // A decoder has those after it before it plays any.
            assert_eq!(above.make(), frame > 0);
            let Some(frame) = frame.checked_sub(1) else {
                continue;
            };
            let coded: Vec<Slot> = played[frame * extender::FRAME..][..extender::FRAME]
                .iter()
                .map(|slot| slot.map(|(re, im)| (FULL_SCALE * re, FULL_SCALE * im)))
                .collect();
            let mut wanted = Vec::new();
            let said = frame.checked_sub(1).map(|before| &said[before]);
            extender.frame(&coded, said, &mut wanted);
            let made = above.made().next().unwrap();
            assert_eq!(made.len(), wanted.len());
            let mut loud = 0.0;
            for (made, wanted) in made.iter().zip(&wanted) {
                for (k, (a, b)) in made.iter().zip(wanted).enumerate() {
                    let off = (FULL_SCALE * a.0 - b.0).hypot(FULL_SCALE * a.1 - b.1);
                    assert!(off < 1e-6, "subband {k} of frame {frame}: {a:?}, {b:?}");
                    loud += if k >= groups.crossover() {
                        b.0 * b.0 + b.1 * b.1
                    } else {
                        0.0
                    };
                }
            }
            assert_eq!(loud > 0.0, frame > 0, "frame {frame}: {loud}");
            above.advance();
        }
    }

    /// A mix is of the signals an object was in, and as loud as the object, or halfway
    /// to that where decorrelators do the rest, however loud the signals are now.
    #[test]
    fn a_mix_has_the_energy_of_what_it_was() {
        let mut source = Noise::new(8);
        let mut slots = |level: f64| -> Vec<Slot> {
            let slot = |_| std::array::from_fn(|_| (level * source.next(), level * source.next()));
            (0..BLOCK).map(slot).collect()
        };
        let (a, b, other) = (slots(1.0), slots(0.5), slots(1.0));
        let sum = |x: &[Slot], y: &[Slot], by: f64| -> Vec<Slot> {
            let both = |(x, y): (&Slot, &Slot)| {
                std::array::from_fn(|k| (x[k].0 + by * y[k].0, x[k].1 + by * y[k].1))
            };
            x.iter().zip(y).map(both).collect()
        };
        // Half of the first object is in no signal.
        let objects = vec![sum(&a, &other, 1.0), b.clone(), sum(&a, &b, 1.0)];
        let were = vec![a.clone(), b.clone()];
        let now = vec![slots(2.0), slots(0.5)];
        let energy = |slots: &[Slot]| over_block(slots, slots, &(40..60));
        for filled in [false, true] {
            let above = Above::new(2, 3, filled, &Extension::above(12_000).groups());
            let [mut mix, ..] = above.mixes;
            mix.find([&were, &now, &objects], 0..BLOCK, 40..60);
            let half = if filled { 2f64.sqrt() } else { 2.0 };
            let wanted = [half * energy(&a), energy(&b), energy(&objects[2])];
            for (index, (gains, wanted)) in mix.gains.iter().zip(wanted).enumerate() {
                let made = sum(&[NONE; BLOCK], &now[0], gains[0]);
                let made = energy(&sum(&made, &now[1], gains[1]));
                let off = 10.0 * (made / wanted).log10();
                assert!(off.abs() < 0.4, "{filled}: object {index}, {off} dB");
            }
            // The first is not looked for in the second signal, nor the other way.
            assert!(
                mix.gains[0][1].abs() < 0.2 * mix.gains[0][0],
                "{:?}",
                mix.gains
            );
            assert!(
                mix.gains[1][0].abs() < 0.2 * mix.gains[1][1],
                "{:?}",
                mix.gains
            );
        }
    }

    /// Signs are those the signals were mixed with. What a decoder makes too loud is
    /// turned down whatever it takes, and what it makes too quiet up by 6 dB.
    #[test]
    fn a_mix_has_its_signs_and_is_not_made_louder_without_end() {
        let mut source = Noise::new(9);
        let mut slots = || -> Vec<Slot> {
            let slot = |_| std::array::from_fn(|_| (source.next(), source.next()));
            (0..BLOCK).map(slot).collect()
        };
        let by = |slots: &[Slot], by: f64| -> Vec<Slot> {
            let slots = slots.iter();
            slots
                .map(|x| x.map(|(re, im)| (by * re, by * im)))
                .collect()
        };
        let were = vec![slots(), slots()];
        let of = |a: &Slot, b: &Slot| std::array::from_fn(|k| (a[k].0 - b[k].0, a[k].1 - b[k].1));
        let less = were[0].iter().zip(&were[1]).map(|(a, b)| of(a, b));
        let objects = vec![were[0].clone(), by(&were[1], -1.0), less.collect()];
        let above = Above::new(2, 3, false, &Extension::above(12_000).groups());
        let [mut mix, ..] = above.mixes;
        for (loud, wanted) in [(0.1, 2.0), (1.0, 1.0), (4.0, 0.25), (100.0, 0.01)] {
            let now = [by(&were[0], loud), by(&were[1], loud)];
            mix.find([&were, &now, &objects], 0..BLOCK, 40..60);
            for (gains, signs) in mix.gains.iter().zip([[1.0, 0.0], [0.0, -1.0], [1.0, -1.0]]) {
                for (gain, sign) in gains.iter().zip(signs) {
                    let off = (gain - wanted * sign).abs() / wanted;
                    assert!(off < 1e-2, "{loud} times as loud: {:?}", mix.gains);
                }
            }
        }
    }

    /// Only what is over the crossover is given, in the bands it is in.
    #[test]
    fn products_are_of_what_is_over_the_crossover() {
        let groups = Extension::above(12_000).groups();
        assert_eq!(groups.crossover(), 32);
        let mut above = Above::new(1, 1, true, &groups);
        let slot = [(1.0, 0.0); SUBBANDS];
        let slots = [slot; extender::FRAME + extender::DELAY];
        let were = [0.0; (extender::FRAME + extender::DELAY) * SUBBANDS];
        above.take(|_| &slots, &[&were], |_| &slots);
        assert!(above.make());
        above.made[0].fill(slot);
        let mut given = [[0; 12]; extender::FRAME];
        above.products(&BAND_STARTS, &mut given, |given, band, signals, _| {
            let subbands = [3.0, (groups.end() - 35) as f64][band - 10];
            assert!((signals.row(0)[0] - ENERGY * subbands).abs() < 1e-12);
            given[band] += 1;
        });
        // Once for each slot, in the two bands that are over it.
        let mut once = [0; 12];
        once[10..].fill(1);
        assert_eq!(given, [once; extender::FRAME]);
    }
}
