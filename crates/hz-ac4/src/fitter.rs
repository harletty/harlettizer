//! Matrices for a downmix and the objects it was made of, frame after frame.

use crate::ajoc::{BANDS, MAX_DECORRELATORS, Matrices, ObjectRows};
use crate::aspx::{Groups, Interval};
use crate::estimate::Estimator;
use crate::trellis::Trellis;
use crate::{MAX_DOWNMIX, MAX_OBJECTS};

/// Gives the matrices of each frame, in turn, once the sound of the frame after
/// it is there too.
///
/// The frames are those a decoder mixes with one frame of matrices: from
/// [`crate::MATRIX_LEAD`] samples into a frame of its downmix on. What comes before
/// that in the first is given as the end of a frame that is then passed over
/// ([`Self::skip`]), with silence before it.
#[derive(Clone, Debug)]
pub struct Fitter {
    estimator: Estimator,
    trellis: Trellis,
    /// What a decoder has once it has the frame last given, and what it had
    /// before that.
    held: Matrices,
    before: Matrices,
    gains: Vec<Vec<f64>>,
    wanted: usize,
}

impl Fitter {
    /// From a decoder's start: it holds nothing. Without decorrelators.
    pub fn new(signals: usize, objects: usize) -> Self {
        Self::with_decorrelators(signals, objects, 0)
    }

    /// With as many decorrelators to give objects the energy that no gains of
    /// the signals do.
    ///
    /// # Panics
    /// If there are no signals, more than [`MAX_DECORRELATORS`], or any at all with more than
    /// [`MAX_DOWNMIX`] signals, more than [`MAX_OBJECTS`] objects or none.
    pub fn with_decorrelators(signals: usize, objects: usize, decorrelators: usize) -> Self {
        Self::with_crossover(signals, objects, decorrelators, None)
    }

    /// As [`Self::with_decorrelators`], for a downmix that a decoder makes up from
    /// a crossover on, in these groups. What frames say of it is given by
    /// [`Self::say`].
    ///
    /// # Panics
    /// As that.
    pub fn with_crossover(
        signals: usize,
        objects: usize,
        decorrelators: usize,
        groups: Option<&Groups>,
    ) -> Self {
        assert!(signals > 0, "no signals");
        assert!(decorrelators <= MAX_DECORRELATORS, "{decorrelators}");
        assert!(
            decorrelators == 0 || signals <= MAX_DOWNMIX && (1..=MAX_OBJECTS).contains(&objects),
            "{objects} objects from {signals} signals"
        );
        let silent = Matrices::silent(signals, objects).with_decorrelators(decorrelators);
        Self {
            estimator: Estimator::new(signals, objects, decorrelators > 0, groups),
            trellis: Trellis::new(signals, objects, decorrelators),
            held: silent.clone(),
            before: silent,
            gains: vec![vec![0.0; signals * BANDS]; objects],
            wanted: Matrices::header_bits(signals, objects, decorrelators),
        }
    }

    /// Take the next samples of the downmix as a decoder has it, in the order of
    /// the inputs of A-JOC, and of the objects at the same time. As many of
    /// each, in whole time slots of 64. They are kept as products, some 140 KB a
    /// slot at the most signals and objects, until their frame is given.
    ///
    /// # Panics
    /// If there are not as many signals and objects as there were to be, or not
    /// as many samples of each, in whole slots. Nothing is taken then. And with a
    /// crossover, which needs [`Self::push_over`].
    pub fn push(&mut self, downmix: &[&[f32]], objects: &[&[f32]]) {
        self.estimator.push(downmix, &[], objects);
    }

    /// As [`Self::push`] with a crossover. `downmix` is what is coded, with
    /// nothing over it, and `over` what there was of each signal, which was not.
    ///
    /// # Panics
    /// As that, and without a crossover.
    pub fn push_over(&mut self, downmix: &[&[f32]], over: &[&[f32]], objects: &[&[f32]]) {
        assert!(!over.is_empty(), "what is over a crossover");
        self.estimator.push(downmix, over, objects);
    }

    /// The objects alone of the samples that [`Self::push_signals`] is given next.
    pub(crate) fn push_objects(&mut self, objects: &[&[f32]]) {
        self.estimator.push_objects(objects);
    }

    /// The rest of [`Self::push_over`], or of [`Self::push`].
    pub(crate) fn push_signals(&mut self, downmix: &[&[f32]], over: &[&[f32]]) {
        self.estimator.push_signals(downmix, over);
    }

    /// What the next frame of the downmix says of each of its signals over the
    /// crossover, before its samples are given. The first time is for the second frame
    /// given here: the first is the one before the stream, with nothing over the
    /// crossover, as there is after the last that is said.
    ///
    /// # Panics
    /// If there is no crossover, or not one for each signal, or if a frame has been
    /// made without it.
    pub fn say<'a>(&mut self, intervals: impl Iterator<Item = &'a Interval>) {
        self.estimator.say(intervals);
    }

    /// Whether [`Self::next`] has enough to give a frame: two frames and a few
    /// slots more than were given.
    pub fn ready(&self) -> bool {
        self.estimator.ready()
    }

    /// The matrices of the next frame, in at most `bits` of `ajoc()`, or in
    /// [`Matrices::header_bits`] if those are more. An independent frame has
    /// nothing coded against the one before.
    ///
    /// # Panics
    /// If it is not [`Self::ready`].
    pub fn next(&mut self, independent: bool, bits: usize) -> &Matrices {
        let (problem, heard) = self.estimator.problem(&self.gains);
        std::mem::swap(&mut self.held, &mut self.before);
        let before = (!independent).then_some(&self.before);
        let heard = heard.map(|heard| (heard, &self.before));
        self.wanted = self.trellis.choose(problem, heard, before, bits);
        self.estimator.advance();
        std::mem::swap(&mut self.held, self.trellis.chosen());
        self.take_gains();
        &self.held
    }

    /// Pass over a frame whose matrices are those last given.
    ///
    /// # Panics
    /// If it is not [`Self::ready`].
    pub fn skip(&mut self) {
        self.estimator.advance();
    }

    /// Go on from other matrices than those last given.
    ///
    /// They are taken to be reached by the end of their frame, as all that this
    /// gives are: a ramp that goes on in the next is not known of. Their gains are ones
    /// that can be written.
    ///
    /// # Panics
    /// If they are of another number of signals, objects or decorrelators.
    pub fn hold(&mut self, matrices: Matrices) {
        let rows = |object: &ObjectRows| (object.rows.len(), object.wet.len());
        let [given, held] =
            [&matrices, &self.held].map(|matrices| matrices.objects.iter().map(rows));
        let same = given.eq(held) && matrices.enabled.len() == self.held.enabled.len();
        assert!(same, "another shape");
        self.held = matrices;
        self.take_gains();
    }

    fn take_gains(&mut self) {
        for (gains, object) in self.gains.iter_mut().zip(&self.held.objects) {
            let signals = object.rows.len();
            for (at, gain) in gains.iter_mut().enumerate() {
                *gain = object.gain(at % signals, at / signals);
            }
        }
    }

    /// The bits the matrices last given would have taken, had there been room for
    /// any, or a little more: where there is not, it is not looked for whether those
    /// held would do as well in fewer. No more than [`Matrices::header_bits`] is
    /// wanted where nothing sounds.
    pub fn wanted(&self) -> usize {
        self.wanted
    }

    /// The matrices last given, or held.
    pub fn held(&self) -> &Matrices {
        &self.held
    }

    /// Those that were held when [`Self::next`] last gave some: what its rows in
    /// time are coded against.
    pub fn before(&self) -> &Matrices {
        &self.before
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ajoc::{Point, Quantiser, Row, SLOTS, tests::hold};
    use crate::aspx::{Envelope, Floor, Framing};
    use crate::extension::Extension;
    use crate::qmf::{Analysis, DELAY};
    use crate::testing::Noise;
    use crate::upmix::Upmix;

    const FRAME: usize = SLOTS * 64;

    fn noise(seed: u64, samples: usize) -> Vec<f32> {
        let mut source = Noise::new(seed);
        (0..samples).map(|_| source.next() as f32 / 4.0).collect()
    }

    /// Signals that are all noise, and objects made of them with these gains,
    /// from a sample on.
    fn scene(gains: &[&[f32]], frames: usize, from: usize) -> [Vec<Vec<f32>>; 2] {
        let signals: Vec<_> = (0..gains[0].len() as u64)
            .map(|n| noise(n + 1, frames * FRAME))
            .collect();
        let objects = gains.iter().map(|gains| {
            let sample = |n: usize| -> f32 {
                let parts = signals.iter().zip(*gains);
                parts.map(|(signal, gain)| signal[n] * gain).sum()
            };
            let silent = |n: &usize| *n >= from;
            (0..frames * FRAME)
                .map(|n| Some(n).filter(silent).map_or(0.0, sample))
                .collect()
        });
        let objects = objects.collect();
        [signals, objects]
    }

    /// A frame of each.
    fn of(all: &[Vec<f32>], frame: usize) -> Vec<&[f32]> {
        all.iter().map(|x| &x[frame * FRAME..][..FRAME]).collect()
    }

    /// Every frame's matrices and the ratio of each object to its error in what
    /// a decoder makes of them, frame by frame.
    fn fit(
        scene: &[Vec<Vec<f32>>; 2],
        bits: usize,
        independent: impl Fn(usize) -> bool,
    ) -> Vec<(Matrices, Vec<f64>)> {
        fill(scene, bits, independent, 0).0
    }

    /// The same with so many decorrelators, and all of what a decoder makes.
    fn fill(
        [signals, objects]: &[Vec<Vec<f32>>; 2],
        bits: usize,
        independent: impl Fn(usize) -> bool,
        decorrelators: usize,
    ) -> (Vec<(Matrices, Vec<f64>)>, Vec<Vec<f32>>) {
        let frames = signals[0].len() / FRAME;
        let (inputs, outputs) = (signals.len(), objects.len());
        let mut fitter = Fitter::with_decorrelators(inputs, outputs, decorrelators);
        let mut upmix = Upmix::with_decorrelators(inputs, outputs, decorrelators);
        let mut fitted = Vec::new();
        let mut all = vec![Vec::new(); outputs];
        for given in 0..frames {
            fitter.push(&of(signals, given), &of(objects, given));
            while fitter.ready() {
                let frame = fitted.len();
                let before = fitter.held().clone();
                let independent = independent(frame);
                let matrices = fitter.next(independent, bits).clone();
                let before = (!independent).then_some(&before);
                hold(&matrices, before);
                let limit = bits.max(Matrices::header_bits(inputs, outputs, decorrelators));
                let taken = matrices.bits(before);
                assert!(taken <= limit && taken <= fitter.wanted());
                assert!(taken == fitter.wanted() || fitter.wanted() > limit);
                let made = upmix.frame(&of(signals, frame), &matrices);
                all.iter_mut().zip(made).for_each(|(all, x)| all.extend(x));
                let ratios = made.iter().zip(objects).map(|(made, object)| {
                    let (mut energy, mut error) = (1e-12, 1e-12);
                    for (n, &x) in made.iter().enumerate() {
                        let at = (frame * FRAME + n).checked_sub(DELAY);
                        let wanted = at.map_or(0.0, |at| f64::from(object[at]));
                        energy += wanted * wanted;
                        error += (f64::from(x) - wanted).powi(2);
                    }
                    10.0 * (energy / error).log10()
                });
                let ratios = ratios.collect();
                fitted.push((matrices, ratios));
            }
        }
        assert!(fitted.len() >= frames - 2, "two frames late at most");
        (fitted, all)
    }

    /// The energy of what is made of each object against its own, in decibels,
    /// over some samples of it.
    fn levels(made: &[Vec<f32>], objects: &[Vec<f32>], of: std::ops::Range<usize>) -> Vec<f64> {
        let energy = |x: &[f32]| x.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() + 1e-12;
        let late = of.start + DELAY..of.end + DELAY;
        let all = made.iter().zip(objects);
        all.map(|(made, object)| {
            10.0 * (energy(&made[late.clone()]) / energy(&object[of.clone()])).log10()
        })
        .collect()
    }

    /// Two sounds in one signal, which gains alone make half as loud as they are;
    /// and their sum, which is all there, stays what it was.
    #[test]
    fn decorrelators_give_objects_their_energy_back() {
        let signals = vec![noise(1, 24 * FRAME), noise(2, 24 * FRAME)];
        let mix = |a: f32, b: f32| -> Vec<f32> {
            let both = signals[0].iter().zip(&signals[1]);
            both.map(|(x, y)| a * x + b * y).collect()
        };
        let scene = [
            vec![mix(1.0, 1.0)],
            vec![mix(1.0, 0.0), mix(0.0, 1.0), mix(0.5, 0.5)],
        ];
        let independent = |frame: usize| frame % 7 == 0;
        let of = 4 * FRAME..20 * FRAME;
        for decorrelators in 0..=MAX_DECORRELATORS {
            let (fitted, made) = fill(&scene, 3000, independent, decorrelators);
            let levels = levels(&made, &scene[1], of.clone());
            let wanted = if decorrelators == 0 { -3.0 } else { -0.4 };
            for level in &levels[..2] {
                assert!((level - wanted).abs() < 0.6, "{decorrelators}: {levels:?}");
            }
            assert!(levels[2].abs() < 0.3, "{decorrelators}: {levels:?}");
            // What fills in the two cancels where both are heard together.
            let both = made[0].iter().zip(&made[1]).map(|(a, b)| a + b);
            let both = [both.collect::<Vec<f32>>()];
            let sum = super::tests::levels(&both, &scene[0], of.clone());
            assert!(sum[0].abs() < 0.3, "{decorrelators}: {sum:?}");
            for (matrices, ratios) in &fitted[4..] {
                let wet = |object: usize| matrices.objects[object].wet.iter().flatten().count();
                assert_eq!(wet(0) > 0, decorrelators > 0);
                assert_eq!(wet(2), 0);
                assert!(ratios[2] > 25.0, "{decorrelators}: {ratios:?}");
            }
        }
    }

    /// The energy that is made of an object in some subbands, against that of
    /// another sound, in decibels.
    fn above(made: &[f32], other: &[f32], subbands: std::ops::Range<usize>) -> f64 {
        let energy = |x: &[f32]| -> f64 {
            let mut bank = Analysis::default();
            let slots = x.as_chunks::<64>().0.iter().map(|pcm| bank.slot(pcm));
            let of = |slot: [(f64, f64); 64]| -> f64 {
                let band = slot[subbands.clone()].iter();
                band.map(|x| x.0 * x.0 + x.1 * x.1).sum()
            };
            slots.skip(5 * SLOTS).map(of).sum()
        };
        10.0 * ((energy(made) + 1e-12) / energy(&other[..made.len()])).log10()
    }

    /// A row has every band, and what it says in one where nobody asked for
    /// anything is heard too: an object that has nothing there stays without, and
    /// one that is all there is not made noisier.
    #[test]
    fn a_band_where_nothing_is_missing_stays_as_it_is() {
        let frames = 20;
        let sounds: Vec<Vec<f32>> = (1..5).map(|n| noise(n, frames * FRAME)).collect();
        // Nothing from subband 6 on.
        let (mut bank, mut back) = (Analysis::default(), crate::qmf::Synthesis::default());
        let low = sounds[3].as_chunks::<64>().0.iter().flat_map(|pcm| {
            let mut slot = bank.slot(pcm);
            slot[6..].fill((0.0, 0.0));
            back.slot(&slot)
        });
        let low: Vec<f32> = low.collect();
        let sum = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a + b).collect();
        let scene = [
            vec![sum(&sounds[0], &sounds[1]), sum(&sounds[2], &low)],
            vec![sounds[0].clone(), sounds[1].clone(), sounds[2].clone(), low],
        ];
        for (bits, decorrelators) in [(300, 1), (300, 3), (3000, 3)] {
            let (fitted, made) = fill(&scene, bits, |frame| frame % 9 == 0, decorrelators);
            let there = above(&made[3], &sounds[2], 11..64);
            assert!(
                there < -55.0,
                "{there} dB in {bits} bits of {decorrelators}"
            );
            let wet = |(matrices, _): &(Matrices, Vec<f64>)| {
                matrices.objects[0].wet.iter().any(Option::is_some)
            };
            assert!(fitted[4..].iter().any(wet));
        }
    }

    /// What a decorrelator makes is of what the gains of the signals let into it.
    /// Where there is no room for both, those are not what is left out.
    #[test]
    fn few_bits_do_not_go_to_decorrelators_of_nothing() {
        let frames = 24;
        for (signals, count) in [(1, 3), (3, 11), (5, 15)] {
            let objects: Vec<_> = (0..count).map(|n| noise(n + 1, frames * FRAME)).collect();
            let signal = |signal: usize| -> Vec<f32> {
                let mut sum = vec![0.0; frames * FRAME];
                for object in objects.iter().skip(signal).step_by(signals) {
                    sum.iter_mut().zip(object).for_each(|(sum, x)| *sum += x);
                }
                sum
            };
            let scene = [(0..signals).map(signal).collect(), objects.clone()];
            for (each, worse) in [(10, 2.0), (15, 0.3), (30, 0.3), (45, 0.3)] {
                let bits = Matrices::header_bits(signals, objects.len(), 3) + each * objects.len();
                let [dry, one, three] = [0, 1, 3].map(|decorrelators| {
                    let (_, made) = fill(&scene, bits, |frame| frame % 8 == 0, decorrelators);
                    let levels = levels(&made, &objects, 6 * FRAME..20 * FRAME);
                    levels.iter().sum::<f64>() / levels.len() as f64
                });
                let least = dry - worse;
                let at = format!("{signals}/{count}, {bits} bits: {dry}, {one}, {three} dB");
                assert!(one > least && three > least, "{at}");
            }
        }
    }

    /// Gains step where the sound does, however few bits there are, and whichever
    /// of the matrices tried for them are kept.
    #[test]
    fn few_bits_do_not_move_the_step_of_a_frame() {
        let frames = 24;
        let burst = |seed: u64| -> Vec<f32> {
            let samples = noise(seed, frames * FRAME).into_iter().enumerate();
            let every = 5 * FRAME + 300;
            let decay = |n: usize| (-(((n + seed as usize * 3001) % every) as f32) / 600.0).exp();
            samples.map(|(n, x)| x * decay(n)).collect()
        };
        for (signals, count) in [(1, 3), (3, 11)] {
            let objects: Vec<_> = (0..count).map(|n| burst(n + 1)).collect();
            let signal = |signal: usize| -> Vec<f32> {
                let mut sum = vec![0.0; frames * FRAME];
                for object in objects.iter().skip(signal).step_by(signals) {
                    sum.iter_mut().zip(object).for_each(|(sum, x)| *sum += x);
                }
                sum
            };
            let scene = [(0..signals).map(signal).collect(), objects.clone()];
            let points = |bits: usize, decorrelators: usize| -> Vec<Point> {
                let (fitted, _) = fill(&scene, bits, |frame| frame % 8 == 0, decorrelators);
                fitted.iter().map(|(matrices, _)| matrices.point).collect()
            };
            let right = points(6000, 0);
            assert!(right.iter().filter(|&&point| point != Point::RAMP).count() > 3);
            for each in [10, 25, 50, 90] {
                let bits = Matrices::header_bits(signals, objects.len(), 3) + each * objects.len();
                for decorrelators in [1, 3] {
                    assert_eq!(
                        points(bits, decorrelators),
                        right,
                        "{bits}, {decorrelators}"
                    );
                }
            }
        }
    }

    /// An object that stops has no rows from then on, whatever a decoder holds and
    /// is kept of it for want of bits.
    #[test]
    fn an_object_that_stops_is_not_filled_in() {
        let frames = 24;
        let objects: Vec<Vec<f32>> = (0..11)
            .map(|n| {
                let last = if n < 4 { 12 * FRAME } else { usize::MAX };
                let samples = noise(n + 1, frames * FRAME).into_iter().enumerate();
                let sound = |(at, x)| if at < last { x } else { 0.0 };
                samples.map(sound).collect()
            })
            .collect();
        let signal = |signal: usize| -> Vec<f32> {
            let mut sum = vec![0.0; frames * FRAME];
            for object in objects.iter().skip(signal).step_by(3) {
                sum.iter_mut().zip(object).for_each(|(sum, x)| *sum += x);
            }
            sum
        };
        let scene = [(0..3).map(signal).collect(), objects.clone()];
        for each in [20, 30, 35, 40, 50, 60, 90] {
            let bits = Matrices::header_bits(3, 11, 3) + each * 11;
            let (fitted, _) = fill(&scene, bits, |frame| frame % 8 == 0, 3);
            for (frame, (matrices, _)) in fitted.iter().enumerate().skip(13) {
                for object in &matrices.objects[..4] {
                    let rows = object.rows.iter().chain(&object.wet);
                    assert_eq!(rows.flatten().count(), 0, "{bits} bits, frame {frame}");
                }
            }
        }
    }

    /// Where a decorrelator is worth about what it takes, what a decoder has of it
    /// is kept: it does not come and go in a sound that stays the same. At some
    /// budgets it still does, by some 0.7 dB where 0.8 is what nothing kept gives,
    /// and which those are changes with the last bit of a sum. So four beside one
    /// another are taken, of which one may move by more than 0.4 dB, as one does.
    #[test]
    fn few_bits_give_steady_sounds_steady_levels() {
        let (frames, signals, count) = (40, 3, 11);
        let objects: Vec<_> = (0..count).map(|n| noise(n + 1, frames * FRAME)).collect();
        let signal = |signal: usize| -> Vec<f32> {
            let mut sum = vec![0.0; frames * FRAME];
            for object in objects.iter().skip(signal).step_by(signals) {
                sum.iter_mut().zip(object).for_each(|(sum, x)| *sum += x);
            }
            sum
        };
        let scene = [(0..signals).map(signal).collect(), objects.clone()];
        let moved = [20, 25, 30, 35].map(|each| {
            let bits = Matrices::header_bits(signals, objects.len(), 3) + each * objects.len();
            let (_, made) = fill(&scene, bits, |frame| frame % 8 == 0, 3);
            let of = |frame: usize| levels(&made, &objects, frame * FRAME..(frame + 1) * FRAME);
            let all: Vec<_> = (6..frames - 3).map(of).collect();
            let moved = |object: usize| {
                let steps = all
                    .windows(2)
                    .map(|w| (w[1][object] - w[0][object]).powi(2));
                (steps.sum::<f64>() / (all.len() - 1) as f64).sqrt()
            };
            (0..objects.len()).map(moved).sum::<f64>() / objects.len() as f64
        });
        let over = moved.iter().filter(|&&moved| moved > 0.4).count();
        let mean = moved.iter().sum::<f64>() / 4.0;
        assert!(over <= 1 && mean < 0.5, "{moved:?} dB");
    }

    /// Which gains quiet objects have in few bits changes by chance. That does not
    /// have the decorrelators of the others come and go.
    #[test]
    fn quiet_objects_do_not_unsettle_steady_sounds() {
        let frames = 34;
        for (signals, count, each, between, most) in [
            (3, 11, 22, 0.0, 100),
            (5, 15, 22, 0.0, 380),
            (5, 15, 30, 0.0, 540),
            (9, 15, 60, 0.1, 245),
        ] {
            let mut switched = 0;
            for seed in 0..4 {
                // Each 3 dB under another, in an order that is not that of the signals.
                let objects: Vec<Vec<f32>> = (0..count)
                    .map(|n| {
                        let gain = 10f32.powf(-0.15 * (7 * n % count) as f32);
                        let samples = noise((100 * seed + n + 1) as u64, frames * FRAME);
                        samples.into_iter().map(|x| gain * x).collect()
                    })
                    .collect();
                // Between a signal and the next, or in one of them.
                let mut downmix = vec![vec![0.0; frames * FRAME]; signals];
                for (n, object) in objects.iter().enumerate() {
                    let (sin, cos) = (between * (4 * n % count) as f32).sin_cos();
                    for (signal, gain) in [(n, cos), (n + 1, sin)] {
                        let sum = downmix[signal % signals].iter_mut().zip(object);
                        sum.for_each(|(sum, x)| *sum += gain * x);
                    }
                }
                let scene = [downmix, objects];
                let bits = Matrices::header_bits(signals, count, 3) + each * count;
                let (fitted, _) = fill(&scene, bits, |frame| frame % 8 == 0, 3);
                let wet = |matrices: &Matrices| -> Vec<bool> {
                    let rows = matrices.objects.iter().flat_map(|object| &object.wet);
                    rows.map(Option::is_some).collect()
                };
                for pair in fitted[4..].windows(2) {
                    let [a, b] = [&pair[0].0, &pair[1].0].map(wet);
                    switched += a.iter().zip(&b).filter(|(a, b)| a != b).count();
                }
            }
            let at = format!("{signals}/{count}, {each} bits an object");
            assert!(switched < most, "{at}: rows switch {switched} times");
        }
    }

    /// The gains of an object that moves to another signal follow it. Decorrelators
    /// make its level right with those it had, and among many objects that are all far
    /// off in few bits its error hardly counts: they were kept to the end.
    #[test]
    fn few_bits_do_not_hold_an_object_to_a_signal_it_has_left() {
        let (frames, moves) = (36, 14);
        // In the last, the one that moves is 8 dB under the others, and still loud enough
        // to be looked at.
        let shapes = [
            (3, 11, 18, 1.0),
            (3, 11, 22, 1.0),
            (5, 15, 40, 1.0),
            (3, 11, 28, 0.4),
        ];
        for (signals, count, each, level) in shapes {
            let objects: Vec<_> = (0..count).map(|n| noise(n + 1, frames * FRAME)).collect();
            let objects: Vec<&[f32]> = objects.iter().map(|x| &x[..]).collect();
            let bits = Matrices::header_bits(signals, objects.len(), 3) + each * objects.len();
            for mover in 0..objects.len() {
                let quieter: Vec<_> = objects[mover].iter().map(|x| level * x).collect();
                let mut objects = objects.clone();
                objects[mover] = &quieter;
                let mut downmix = vec![vec![0.0; frames * FRAME]; signals];
                for (o, object) in objects.iter().enumerate() {
                    for (n, x) in object.iter().enumerate() {
                        let moved = o == mover && n >= moves * FRAME;
                        downmix[(o + usize::from(moved)) % signals][n] += x;
                    }
                }
                let mut fitter = Fitter::with_decorrelators(signals, objects.len(), 3);
                let (mut frame, mut late) = (0, 0);
                for given in 0..frames {
                    let of = given * FRAME..(given + 1) * FRAME;
                    let now: Vec<_> = downmix.iter().map(|x| &x[of.clone()]).collect();
                    let then: Vec<_> = objects.iter().map(|x| &x[of.clone()]).collect();
                    fitter.push(&now, &then);
                    while fitter.ready() {
                        let rows = &fitter.next(frame % 8 == 0, bits).objects[mover];
                        let [old, new] = [mover, mover + 1].map(|signal| {
                            let gains = (0..BANDS).map(|band| rows.gain(signal % signals, band));
                            gains.map(|gain| gain * gain).sum::<f64>()
                        });
                        late += usize::from(frame >= moves && old > new);
                        frame += 1;
                    }
                }
                let at = format!("{signals}/{count}, {bits} bits, object {mover} at {level}");
                assert!(late <= 2, "{at}: {late} frames late");
            }
        }
    }

    /// Two decoders do not do the same with a decorrelator that is off and on
    /// again (docs/ac4-notes.md). One that was on stays so, in independent frames
    /// too, and costs no more than was said.
    #[test]
    fn a_decorrelator_is_never_turned_off() {
        let on = |frame: usize| frame / 5 % 2 == 0;
        let signals = vec![noise(1, 24 * FRAME), noise(2, 24 * FRAME)];
        let shared = |n: usize| on(n / FRAME);
        let part = |of: usize| -> Vec<f32> {
            let all = signals[of].iter().enumerate();
            all.map(|(n, x)| if of == 0 || shared(n) { *x } else { 0.0 })
                .collect()
        };
        let objects = vec![part(0), part(1)];
        let sum = objects[0].iter().zip(&objects[1]).map(|(a, b)| a + b);
        let scene = [vec![sum.collect()], objects.clone()];
        for bits in [Matrices::header_bits(1, 2, 3), 120, 3000] {
            let (fitted, _) = fill(&scene, bits, |frame| frame % 3 == 0, 3);
            let mut enabled = vec![false; 3];
            for (matrices, _) in &fitted {
                for (on, was) in matrices.enabled.iter().zip(&mut enabled) {
                    assert!(*on || !*was, "in {bits} bits");
                    *was = *on;
                }
            }
            assert_eq!(enabled.contains(&true), bits > 40, "in {bits} bits");
        }
    }

    /// What a decorrelator makes of a tone is that tone, of another phase: two of
    /// them in one signal are left as gains alone make them.
    #[test]
    fn tones_are_not_filled_in() {
        let tone = |hertz: f64| -> Vec<f32> {
            let step = std::f64::consts::TAU * hertz / 48_000.0;
            let samples = 0..16 * FRAME;
            samples
                .map(|n| (0.3 * (step * n as f64).sin()) as f32)
                .collect()
        };
        let objects = vec![tone(5000.0), tone(5700.0)];
        let sum = objects[0].iter().zip(&objects[1]).map(|(a, b)| a + b);
        let scene = [vec![sum.collect()], objects.clone()];
        let ratios = [0, 3].map(|decorrelators| {
            let (fitted, _) = fill(&scene, 3000, |frame| frame == 0, decorrelators);
            let steady = fitted.into_iter().skip(6);
            steady
                .map(|(_, ratios)| ratios[0].min(ratios[1]))
                .fold(f64::INFINITY, f64::min)
        });
        assert!(ratios[1] > ratios[0] - 0.5, "{ratios:?}");
    }

    /// What was heard in a frame that is passed over is known of in the next.
    #[test]
    fn a_frame_passed_over_is_heard() {
        let frames = 9;
        let loud = |n: usize| if n / FRAME < 3 { 1.0 } else { 0.01 };
        let [a, b] = [1, 2].map(|seed| -> Vec<f32> {
            let samples = noise(seed, frames * FRAME).into_iter().enumerate();
            samples.map(|(n, x)| x * loud(n)).collect()
        });
        let sum: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
        let mut fitters = [0; 2].map(|_| Fitter::with_decorrelators(1, 2, 3));
        for fitter in &mut fitters {
            fitter.push(&[&sum], &[&a, &b]);
        }
        let [all, some] = &mut fitters;
        for frame in 0..7 {
            let matrices = all.next(true, 3000).clone();
            if (2..6).contains(&frame) {
                some.skip();
                some.hold(matrices);
            } else {
                assert_eq!(&matrices, some.next(true, 3000), "frame {frame}");
            }
        }
    }

    /// Nothing hides noise before an attack: an object that is silent there stays
    /// as quiet as gains alone make it.
    #[test]
    fn nothing_is_filled_in_before_an_attack() {
        let frames = 14;
        let steady = noise(1, frames * FRAME);
        let attack = 8 * FRAME + 1500;
        let burst: Vec<f32> = noise(2, frames * FRAME)
            .into_iter()
            .enumerate()
            .map(|(n, x)| match n.checked_sub(attack) {
                Some(n) => 3.0 * x * (-(n as f32) / 200.0).exp(),
                None => 0.0,
            })
            .collect();
        let sum = steady.iter().zip(&burst).map(|(a, b)| a + b).collect();
        let scene = [vec![sum], vec![steady, burst]];
        let before = attack - 1000..attack - 200;
        let [dry, wet] = [0, 3].map(|decorrelators| {
            let (_, made) = fill(&scene, 3000, |frame| frame == 0, decorrelators);
            let late = before.start + DELAY..before.end + DELAY;
            made[1][late]
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
        });
        assert!(wet < 1.3 * dry + 1e-9, "{wet} over {dry}");
    }

    const GAINS: [&[f32]; 4] = [
        &[1.0, 0.0, 0.5],
        &[0.0, -0.7, 0.0],
        &[0.3, 0.3, 0.3],
        &[0.0, 0.0, 0.0],
    ];

    /// The gains objects were made with, in every band, to a step.
    #[test]
    fn a_known_mix_is_found() {
        let fitted = fit(&scene(&GAINS, 8, 0), 100_000, |frame| frame == 0);
        for (matrices, ratios) in &fitted[1..] {
            for (object, gains) in matrices.objects.iter().zip(GAINS) {
                for (signal, &gain) in gains.iter().enumerate() {
                    for band in 0..BANDS {
                        let found = object.gain(signal, band);
                        let off = (found - f64::from(gain)).abs();
                        assert!(off <= 0.11, "{found} for {gain}");
                    }
                }
            }
            assert!(ratios[..3].iter().all(|&ratio| ratio > 20.0), "{ratios:?}");
            assert!(matrices.objects[3].rows.iter().all(Option::is_none));
        }
        // They stay the same, which costs next to nothing.
        let [first, later] = [0, 5].map(|n| fitted[n].0.bits(Some(&fitted[4].0)));
        let header = Matrices::header_bits(3, 4, 0);
        assert!(4 * (later - header) < 5 * 72, "{later} bits, a bit a band");
        assert!(later < first, "{later} bits after {first}");
    }

    #[test]
    fn few_bits_make_worse_matrices_and_no_larger_ones() {
        let scene = scene(&GAINS, 6, 0);
        let independent = |frame: usize| frame % 2 == 0;
        let mean = |bits| {
            let fitted = fit(&scene, bits, independent);
            let all = fitted.iter().skip(1).flat_map(|(_, ratios)| &ratios[..3]);
            all.sum::<f64>()
        };
        let means = [0, 90, 130, 2000].map(mean);
        assert!(means.is_sorted_by(|a, b| a < b), "{means:?}");
    }

    /// Rows that are worth the same do not all go when there is room for some.
    #[test]
    fn rows_that_are_worth_the_same_share_the_bits_there_are() {
        let gains: Vec<[f32; 5]> = (0..15)
            .map(|object| std::array::from_fn(|signal| f32::from(u8::from(object % 5 == signal))))
            .collect();
        let gains: Vec<&[f32]> = gains.iter().map(|gains| &gains[..]).collect();
        // Objects of all signals or of one, and one object: how many rows have room.
        let scenes: [(&[&[f32]], usize, usize); 3] = [
            (&gains, 400, 14),
            (&[&[0.5], &[0.5]], 58, 1),
            (&[&[0.5; 3]], 70, 2),
        ];
        for (gains, bits, room) in scenes {
            let fitted = fit(&scene(gains, 5, 0), bits, |_| true);
            for (matrices, _) in &fitted[1..] {
                assert!(matrices.rows().count() >= room, "in {bits} bits");
            }
        }
    }

    /// A row that has no room as it is best is written by gains that have, before
    /// it is left out: twice a signal, as a gain of 1.6.
    #[test]
    fn a_row_that_is_too_long_is_made_shorter_before_it_is_left_out() {
        let one = |gain: f32| [gain, 0.0, 0.0, 0.0, 0.0];
        let mut many = [[0.0; 5]; 15];
        many[6] = one(2.0);
        let many = many.each_ref().map(|gains| &gains[..]);
        let scenes: [(&[&[f32]], usize, usize); 2] = [(&[&[2.0]], 45, 0), (&many, 200, 6)];
        for (gains, bits, object) in scenes {
            let fitted = fit(&scene(gains, 10, 0), bits, |frame| frame % 4 == 0);
            for (_, ratios) in &fitted[1..] {
                assert!(ratios[object] > 12.0, "in {bits} bits: {ratios:?}");
            }
        }
    }

    /// A gain that has moved, with room for no more than the row of the frame
    /// before once more: that is written, as long as it is better than none.
    #[test]
    fn a_row_there_is_no_room_to_change_stays_as_it_was() {
        let samples = noise(1, 10 * FRAME);
        let gain = |n: usize| if n < 2 * FRAME { -2.0 } else { -1.2 };
        let object = samples.iter().enumerate().map(|(n, x)| gain(n) * x);
        let scene = [vec![samples.clone()], vec![object.collect()]];
        for quantiser in [Quantiser::Fine, Quantiser::Coarse] {
            let mut fitter = Fitter::new(1, 1);
            let [signals, objects] = scene.each_ref().map(|all| [&all[0][..]]);
            fitter.push(&signals, &objects);
            for _ in 0..3 {
                fitter.skip();
            }
            let mut held = Matrices::silent(1, 1);
            held.objects[0].quantiser = quantiser;
            held.objects[0].rows[0] = Some(Row {
                values: [(-2.0 / quantiser.step()).round() as i8; BANDS],
                in_time: false,
            });
            fitter.hold(held.clone());
            let matrices = fitter.next(false, 37);
            assert!(matrices.bits(Some(&held)) <= 37);
            assert_eq!(matrices.rows().count(), 1, "{quantiser:?}");
        }
        let mut fitter = Fitter::new(1, 1);
        let [signals, objects] = scene.each_ref().map(|all| [&all[0][..]]);
        fitter.push(&signals, &objects);
        for frame in 0..8 {
            let matrices = fitter.next(frame == 0, if frame == 0 { 60 } else { 37 });
            assert_eq!(matrices.rows().count(), 1, "frame {frame}");
        }
    }

    /// One row in time costs every other a bit to say that it is not. Where that
    /// is more than it saves there is none, and all the gains have room.
    #[test]
    fn a_frame_is_coded_in_frequency_alone_where_that_takes_less() {
        let gains: [[f32; 4]; 4] =
            std::array::from_fn(|o| std::array::from_fn(|signal| f32::from(u8::from(o == signal))));
        let [signals, objects] = scene(&gains.each_ref().map(|gains| &gains[..]), 4, 0);
        let mut fitter = Fitter::new(4, 4);
        let [signals, objects] =
            [&signals, &objects].map(|all| all.iter().map(|x| &x[..]).collect::<Vec<_>>());
        fitter.push(&signals, &objects);
        fitter.skip();
        let mut held = Matrices::silent(4, 4);
        held.objects[0].rows[0] = Some(Row {
            values: [10; BANDS],
            in_time: false,
        });
        fitter.hold(held.clone());
        let matrices = fitter.next(false, 117).clone();
        assert_eq!(matrices.bits(Some(&held)), 117);
        assert_eq!(fitter.wanted(), 117);
        assert_eq!(matrices.rows().filter(|row| !row.in_time).count(), 4);
    }

    /// An independent frame can be the first a decoder has.
    #[test]
    fn nothing_is_coded_in_time_in_an_independent_frame() {
        let fitted = fit(&scene(&GAINS, 9, 0), 2000, |frame| frame % 3 == 0);
        for (frame, (matrices, _)) in fitted.iter().enumerate() {
            let mut rows = matrices.objects.iter().flat_map(|o| &o.rows).flatten();
            let in_time = rows.any(|row| row.in_time);
            assert_eq!(in_time, frame % 3 != 0, "frame {frame}");
        }
    }

    /// What starts in the middle of a frame is not faded in over all of it.
    #[test]
    fn a_start_is_a_step_where_it_is() {
        let from = 3 * FRAME + 1300;
        let fitted = fit(&scene(&GAINS, 9, from), 5000, |frame| frame == 0);
        let Point { start, length } = fitted[3].0.point;
        // A slot adds most to the samples 288 before its own.
        let middle = (64 * start + 32 * length) as f64 - 288.0;
        assert!(
            length < SLOTS && (middle - 1300.0).abs() < 200.0,
            "{start}, {length}"
        );
        assert_eq!(fitted[5].0.point, Point::RAMP);
    }

    /// Louder than any gain can make it: no gain is past the largest, and the
    /// error is no worse than with none.
    #[test]
    fn gains_are_bounded() {
        let fitted = fit(&scene(&[&[30.0, 0.0], &[0.0, 1.0]], 5, 0), 5000, |_| false);
        for (matrices, ratios) in &fitted[1..] {
            let object = &matrices.objects[0];
            assert_eq!(object.values(0), [object.quantiser.largest(); BANDS]);
            assert!(ratios[0] > 1.0 && ratios[1] > 15.0, "{ratios:?}");
        }
    }

    /// The energy of all the objects from a frame on, and that of the error.
    fn heard(scene: &[Vec<Vec<f32>>; 2]) -> [f64; 2] {
        let fitted = fit(scene, 3000, |frame| frame == 0);
        let (mut all, mut errors) = (0.0, 0.0);
        for (frame, (_, ratios)) in fitted.iter().enumerate() {
            for (object, ratio) in scene[1].iter().zip(ratios) {
                let at = |n: usize| (frame * FRAME + n).checked_sub(DELAY);
                let wanted = (0..FRAME).map(|n| at(n).map_or(0.0, |at| f64::from(object[at])));
                let energy = 1e-12 + wanted.map(|x| x * x).sum::<f64>();
                all += energy;
                errors += energy / 10f64.powf(ratio / 10.0);
            }
        }
        [all, errors]
    }

    /// A short sound, half of it in no signal, over silence or next to it. It
    /// is not made worse than by no gains at all, wherever in a frame it is.
    #[test]
    fn a_hit_is_not_made_louder_than_it_is() {
        for (at, floor) in [(100, 0.0), (600, 0.0), (100, 1e-3), (1500, 0.0)] {
            let hit = |seed: u64| -> Vec<f32> {
                let shape = |n: usize| match n.checked_sub(4 * FRAME + at) {
                    Some(n) if n < 1200 => (-(n as f32) / 60.0).exp(),
                    _ => 0.0,
                };
                let samples = noise(seed, 9 * FRAME).into_iter().enumerate();
                samples.map(|(n, x)| x * shape(n).max(floor)).collect()
            };
            let signals: Vec<_> = (1..=5).map(hit).collect();
            let mut source = Noise::new(90);
            let objects = (0..11u64).map(|o| {
                let mut object = hit(50 + o);
                for signal in &signals {
                    let gain = (source.next() as f32).max(0.0);
                    let mixed = object.iter_mut().zip(signal);
                    mixed.for_each(|(object, x)| *object += gain * x);
                }
                object
            });
            let objects = objects.collect();
            let [all, errors] = heard(&[signals, objects]);
            assert!(errors < all, "{errors} of {all}, at {at} over {floor}");
        }
    }

    /// One tone in every signal, by weights that stay, and louder there than in
    /// the objects. What synthesis carries of it to other bands gets no gains
    /// that cancel one another, and is not taken to make up for it: gains under
    /// half a step are written as a few that are more.
    #[test]
    fn a_tone_all_signals_share_comes_back_at_its_level() {
        for hertz in [200.0, 500.0, 1000.0] {
            let step = std::f64::consts::TAU * hertz / 48_000.0;
            let tone = |gain: f64| -> Vec<f32> {
                (0..9 * FRAME)
                    .map(|n| (gain * (step * n as f64).sin()) as f32)
                    .collect()
            };
            let signals = (1..=9).map(|s| tone(0.6 + 0.07 * f64::from(s)));
            let signals = signals.collect();
            let objects = vec![tone(0.5); 15];
            let fitted = fit(&[signals, objects], 3000, |frame| frame == 0);
            for (frame, (_, ratios)) in fitted.iter().enumerate().skip(2) {
                let least = ratios.iter().fold(f64::INFINITY, |a, &b| a.min(b));
                assert!(least > 25.0, "{hertz} Hz, frame {frame}: {least}");
            }
        }
    }

    /// Two objects of one signal, one below 3 kHz and one above, are told apart
    /// with the other signals 30 dB louder in the same bands.
    #[test]
    fn a_quiet_signal_has_its_own_gains_in_each_band() {
        let sines = |seed: u64, from: f64, to: f64, level: f64| -> Vec<f32> {
            let mut source = Noise::new(seed);
            let sines: Vec<(f64, f64)> = (0..60)
                .map(|n| {
                    let hertz = from + (to - from) * (f64::from(n) + 0.5) / 60.0;
                    let step = std::f64::consts::TAU * hertz / 48_000.0;
                    (step, 3.0 * source.next())
                })
                .collect();
            (0..7 * FRAME)
                .map(|n| {
                    let all = sines.iter().map(|(step, at)| (step * n as f64 + at).sin());
                    (level / 60.0 * all.sum::<f64>()) as f32
                })
                .collect()
        };
        let low = sines(1, 40.0, 2900.0, 0.03);
        let high = sines(2, 3100.0, 8600.0, 0.03);
        let both = low.iter().zip(&high).map(|(a, b)| a + b).collect();
        let [c, d] = [3, 4].map(|seed| sines(seed, 40.0, 8600.0, 1.0));
        let signals = vec![both, c.clone(), d.clone()];
        let fitted = fit(&[signals, vec![low, high, c, d]], 100_000, |f| f == 0);
        for (_, ratios) in &fitted[3..] {
            assert!(ratios[..2].iter().all(|&ratio| ratio > 25.0), "{ratios:?}");
        }
    }

    /// A step is where the objects that sound need it, not where one that has
    /// stopped before has the least left.
    #[test]
    fn an_object_that_has_stopped_does_not_place_the_step() {
        let between = |seed: u64, from: usize, to: usize| -> Vec<f32> {
            let samples = noise(seed, 9 * FRAME).into_iter().enumerate();
            let on = from..to;
            samples
                .map(|(n, x)| if on.contains(&n) { x } else { 0.0 })
                .collect()
        };
        let all = 9 * FRAME;
        let turn = 5 * FRAME + 700;
        let a = between(1, 0, 4 * FRAME + 1000);
        let [b, c, d] = [
            between(2, turn, all),
            between(3, 0, all),
            between(4, 0, turn),
        ];
        let mix = |x: &[f32], y: &[f32], gain: f32| -> Vec<f32> {
            x.iter().zip(y).map(|(x, y)| x + gain * y).collect()
        };
        let signals = vec![mix(&a, &c, 0.3), mix(&b, &d, 1.0)];
        let fitted = fit(&[signals, vec![a, b, c, d]], 5000, |frame| frame == 0);
        let Point { start, length } = fitted[5].0.point;
        let middle = (64 * start + 32 * length) as f64 - 288.0;
        assert!((middle - 700.0).abs() < 200.0, "{start}, {length}");
    }

    #[test]
    #[should_panic(expected = "two whole frames")]
    fn a_frame_that_is_not_all_there_is_not_passed_over() {
        let mut fitter = Fitter::new(1, 1);
        let samples = noise(1, FRAME);
        fitter.push(&[&samples], &[&samples]);
        fitter.skip();
    }

    /// What is said first is of the second frame, and so on. Matrices are fitted to
    /// the frame they are reached in and to the one after: the first that another
    /// level over the crossover changes are those just before.
    #[test]
    fn what_is_said_is_of_the_frame_after() {
        const LOUD: usize = 3;
        let groups = Extension::above(9_000).groups();
        let one = |level: i8| {
            let level = Envelope::new(true, [level; _]);
            Interval::new(Framing::even(2), &[level; 2], &[Floor::new([6; _]); 2])
        };
        let samples = noise(1, 9 * FRAME);
        // An object that is louder and quieter in turn.
        let object = samples.iter().enumerate();
        let object = object.map(|(n, x)| if n / 1500 % 2 == 0 { *x } else { 0.4 * x });
        let object: Vec<f32> = object.collect();
        let given = |loud: i8| -> Vec<Matrices> {
            let mut fitter = Fitter::with_crossover(1, 1, 0, Some(&groups));
            let mut given = Vec::new();
            let frames = samples.chunks_exact(FRAME).zip(object.chunks_exact(FRAME));
            for (frame, (samples, object)) in frames.enumerate() {
                fitter.say(std::iter::once(&one(if frame == LOUD { loud } else { 14 })));
                fitter.push_over(&[samples], &[samples], &[object]);
                while fitter.ready() {
                    given.push(fitter.next(true, 3000).clone());
                }
            }
            given
        };
        let (quiet, loud) = (given(14), given(24));
        let same = quiet.iter().zip(&loud).take_while(|(a, b)| a == b).count();
        assert_eq!(same, LOUD);
    }

    /// Nothing over a crossover is refused with one and without, and is not taken.
    #[test]
    fn samples_over_a_crossover_need_both() {
        let samples = noise(1, 3 * FRAME);
        let groups = Extension::above(9_000).groups();
        for groups in [None, Some(&groups)] {
            let mut fitter = Fitter::with_crossover(1, 1, 0, groups);
            let push = || fitter.push_over(&[&samples], &[], &[&samples]);
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(push)).is_err());
            assert!(!fitter.ready());
        }
    }

    /// Those that were held when the last were given, whatever was held in between; and
    /// matrices of another shape are refused, and nothing changes.
    #[test]
    fn what_was_held_before_is_told() {
        let samples = noise(1, 7 * FRAME);
        let mut fitter = Fitter::new(1, 1);
        fitter.push(&[&samples], &[&samples]);
        assert_eq!(fitter.before(), &Matrices::silent(1, 1));
        let first = fitter.next(true, 1000).clone();
        assert_eq!(fitter.before(), &Matrices::silent(1, 1));
        assert_ne!(first, Matrices::silent(1, 1));
        let second = fitter.next(false, 1000).clone();
        assert_eq!(fitter.before(), &first);
        for (signals, objects, decorrelators) in [(2, 1, 0), (1, 2, 0), (1, 1, 1)] {
            let other = Matrices::silent(signals, objects).with_decorrelators(decorrelators);
            let hold = std::panic::AssertUnwindSafe(|| fitter.hold(other));
            assert!(std::panic::catch_unwind(hold).is_err());
        }
        assert_eq!((fitter.before(), fitter.held()), (&first, &second));
        fitter.hold(Matrices::silent(1, 1));
        assert_eq!(fitter.before(), &first);
        fitter.next(false, 1000);
        assert_eq!(fitter.before(), &Matrices::silent(1, 1));
    }

    /// Samples that make no whole slot would leave the downmix behind the
    /// objects from then on.
    #[test]
    fn samples_that_do_not_go_together_are_refused_and_not_taken() {
        let samples = noise(1, 3 * FRAME);
        let mut fitter = Fitter::new(1, 2);
        let whole = &samples[..FRAME];
        let part = &samples[..FRAME - crate::MATRIX_LEAD];
        let refused: [(&[&[f32]], &[&[f32]]); 5] = [
            (&[part], &[part, part]),
            (&[whole], &[whole, part]),
            (&[&whole[64..]], &[whole, whole]),
            (&[whole, whole], &[whole, whole]),
            (&[whole], &[whole]),
        ];
        for (downmix, objects) in refused {
            let push = std::panic::AssertUnwindSafe(|| fitter.push(downmix, objects));
            assert!(std::panic::catch_unwind(push).is_err());
        }
        fitter.push(&[&samples], &[&samples, &samples]);
        let mut fresh = Fitter::new(1, 2);
        fresh.push(&[&samples], &[&samples, &samples]);
        assert_eq!(fitter.next(true, 1000), fresh.next(true, 1000));
    }

    /// Low bands 100 dB over the high ones: gains are found that are numbers.
    #[test]
    fn a_rumble_over_next_to_nothing_is_fitted() {
        let hum = |seed: u64| -> Vec<f32> {
            let step = std::f64::consts::TAU * (40.0 + 9.0 * seed as f64) / 48_000.0;
            let mut source = Noise::new(seed);
            (0..7 * FRAME)
                .map(|n| (0.9 * (step * n as f64).sin() + 1e-6 * source.next()) as f32)
                .collect()
        };
        let signals = vec![hum(1), hum(2), hum(3)];
        let sum = |a: usize, b: usize| {
            let both = signals[a].iter().zip(&signals[b]);
            both.map(|(a, b)| 0.5 * (a + b)).collect::<Vec<f32>>()
        };
        let objects = vec![signals[0].clone(), sum(0, 1), sum(1, 2), hum(4)];
        let fitted = fit(&[signals, objects], 5000, |frame| frame == 0);
        for (_, ratios) in &fitted[2..] {
            assert!(ratios[..3].iter().all(|&ratio| ratio > 20.0), "{ratios:?}");
        }
    }
}
