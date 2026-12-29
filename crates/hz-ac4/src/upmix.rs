//! What a decoder makes of a downmix and its matrices: TS 103 190-2 §5.7.3.

use crate::ajoc::{BAND_STARTS, BANDS, MAX_DECORRELATORS, Matrices, ObjectRows, Point, SLOTS};
use crate::decorrelate::Decorrelator;
use crate::qmf::{Analysis, SUBBANDS, Slot, Synthesis};

/// Rebuilds objects from the frames a decoder mixes with one frame of matrices
/// each, [`crate::qmf::DELAY`] samples late.
///
/// It is given samples ([`Self::frame`]) or subbands ([`Self::subbands`]), whichever its
/// first frame is, and not one after the other: the filter bank of the samples knows
/// nothing of subbands, and would go on from the samples before them.
#[derive(Clone, Debug)]
pub struct Upmix {
    given: Option<Given>,
    analysis: Vec<Analysis>,
    synthesis: Vec<Synthesis>,
    wet: Wet,
    /// Of each object, its gains for each signal and then for each decorrelator.
    gains: Vec<Vec<Gains>>,
    /// The point of the frame before. Its ramp may go on in this one.
    held: Point,
    /// The subbands of each signal, slot by slot, and the frame of each object.
    slots: Vec<Vec<Slot>>,
    out: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Given {
    Samples,
    Subbands,
}

/// The gains of a signal in an object, on the way from some to others.
#[derive(Clone, Copy, Debug, Default)]
struct Gains {
    from: [f64; BANDS],
    to: [f64; BANDS],
}

impl Gains {
    fn at(&self, band: usize, reached: f64) -> f64 {
        let (from, to) = (self.from[band], self.to[band]);
        match reached == 1.0 {
            true => to,
            false => from + reached * (to - from),
        }
    }

    fn silent(&self) -> bool {
        self.from.iter().chain(&self.to).all(|&gain| gain == 0.0)
    }

    /// Go to others from where these are. That is nowhere once it is next to it: ramps
    /// to nothing that are cut short, one after the other, would never get there.
    fn turn(&mut self, reached: f64, to: [f64; BANDS]) {
        self.from = std::array::from_fn(|band| {
            let gain = self.at(band, reached);
            if gain.abs() < 1e-30 { 0.0 } else { gain }
        });
        self.to = to;
    }

    /// Add as much of a signal as these say to what is mixed.
    fn mix(&self, signal: &Slot, reached: f64, mixed: &mut Slot) {
        if self.silent() {
            return;
        }
        for (band, range) in BAND_STARTS.windows(2).enumerate() {
            let gain = self.at(band, reached);
            let range = range[0]..range[1];
            for (sum, part) in mixed[range.clone()].iter_mut().zip(&signal[range]) {
                sum.0 += gain * part.0;
                sum.1 += gain * part.1;
            }
        }
    }
}

/// How far a slot is on the way to the gains it goes to, after those of a point
/// and in the frame of the next. The slot of a point still has the gains of
/// before.
fn reached(held: Point, point: Point, slot: usize) -> f64 {
    match slot <= point.start {
        true => held.reached(SLOTS + slot),
        false => point.reached(slot),
    }
}

/// Makes the decorrelated signals of a downmix.
#[derive(Clone, Debug)]
pub(crate) struct Wet {
    decorrelators: Vec<Decorrelator>,
    /// Of each decorrelator, the gains of the signals in what goes into it.
    inputs: Vec<Vec<Gains>>,
    held: Point,
    /// What comes out of each, slot by slot.
    slots: Vec<Vec<Slot>>,
}

impl Wet {
    pub fn new(signals: usize, decorrelators: usize) -> Self {
        Self {
            decorrelators: (0..decorrelators).map(Decorrelator::new).collect(),
            inputs: vec![vec![Gains::default(); signals]; decorrelators],
            held: Point::RAMP,
            slots: vec![vec![[(0.0, 0.0); SUBBANDS]; SLOTS]; decorrelators],
        }
    }

    /// What comes out of each decorrelator in a frame, from the subbands of each
    /// signal.
    pub fn frame(&mut self, signals: &[Vec<Slot>], matrices: &Matrices) -> &[Vec<Slot>] {
        let point = matrices.point;
        let banks = self.decorrelators.iter_mut().zip(&mut self.inputs);
        for (index, ((decorrelator, gains), out)) in banks.zip(&mut self.slots).enumerate() {
            for (slot, out) in out.iter_mut().enumerate() {
                let reached = reached(self.held, point, slot);
                let mut mixed = [(0.0, 0.0); SUBBANDS];
                for (gains, signal) in gains.iter().zip(signals) {
                    gains.mix(&signal[slot], reached, &mut mixed);
                }
                *out = decorrelator.slot(&mixed);
                if slot == point.start {
                    for (signal, gains) in gains.iter_mut().enumerate() {
                        gains.turn(reached, input(matrices, index, signal));
                    }
                }
            }
        }
        self.held = point;
        &self.slots
    }
}

/// The gains of a signal in what goes into a decorrelator: of all objects, its
/// gain in each by how much of the decorrelator is in it, whichever its sign.
///
/// Pseudocode 18 takes that of the gains of a point, and goes in a line from
/// those to the next as with all others. The formula of §5.7.3.6.2 would take it
/// of the gains of each slot: docs/ac4-notes.md.
fn input(matrices: &Matrices, decorrelator: usize, signal: usize) -> [f64; BANDS] {
    let mut sums = [0.0; BANDS];
    for object in &matrices.objects {
        let wet = object.rows.len() + decorrelator;
        for (band, sum) in sums.iter_mut().enumerate() {
            *sum += object.gain(wet, band).abs() * object.gain(signal, band);
        }
    }
    sums
}

impl Upmix {
    /// Without decorrelators.
    pub fn new(signals: usize, objects: usize) -> Self {
        Self::with_decorrelators(signals, objects, 0)
    }

    /// With as many decorrelators. One that is not enabled in a frame is given nothing,
    /// and goes on with what it still has to give: not all decoders do, once it is
    /// enabled again.
    ///
    /// # Panics
    /// If there are more than [`MAX_DECORRELATORS`].
    pub fn with_decorrelators(signals: usize, objects: usize, decorrelators: usize) -> Self {
        assert!(decorrelators <= MAX_DECORRELATORS, "{decorrelators}");
        Self {
            given: None,
            analysis: vec![Analysis::default(); signals],
            synthesis: vec![Synthesis::default(); objects],
            wet: Wet::new(signals, decorrelators),
            gains: vec![vec![Gains::default(); signals + decorrelators]; objects],
            held: Point::RAMP,
            slots: vec![vec![[(0.0, 0.0); SUBBANDS]; SLOTS]; signals],
            out: vec![vec![0.0; SLOTS * SUBBANDS]; objects],
        }
    }

    /// The objects of a frame: from a frame of each signal, in the order of the
    /// inputs of A-JOC, and the matrices whose point is in it. A ramp that is not
    /// done at the end of a frame goes on in the next, up to the point of that
    /// one, which starts from the gains there are by then (pseudocode 17). A sample
    /// that is no number stays in the filters for good.
    ///
    /// # Panics
    /// If there are not as many signals, decorrelators and objects as this was
    /// made for, if there is a row of a decorrelator that is not enabled, if a
    /// signal has not a frame of samples, if the point is not one that can be
    /// written, or if there were subbands before. Nothing has changed then.
    pub fn frame(&mut self, downmix: &[&[f32]], matrices: &Matrices) -> &[Vec<f32>] {
        let whole = |pcm: &&[f32]| pcm.len() == SLOTS * SUBBANDS;
        assert!(downmix.iter().all(whole), "a frame of each signal");
        self.check(Given::Samples, downmix.len(), matrices);
        self.given = Some(Given::Samples);
        let banks = self.analysis.iter_mut().zip(&mut self.slots);
        for ((analysis, slots), pcm) in banks.zip(downmix) {
            for (slot, pcm) in slots.iter_mut().zip(pcm.as_chunks::<SUBBANDS>().0) {
                *slot = analysis.slot(pcm);
            }
        }
        self.mix(matrices)
    }

    /// As [`Self::frame`], from the subbands of each signal: those of a frame,
    /// slot by slot. That is where a decoder extends what is coded up to a
    /// crossover ([`crate::extender`]), behind one filter bank and before the
    /// other.
    ///
    /// They are as [`Analysis`] gives them for samples that are 1 at full scale. What
    /// the extender gives is 32768 there, and is to be divided by that first: the
    /// ducker goes by it.
    ///
    /// # Panics
    /// As [`Self::frame`], for slots instead of samples.
    pub fn subbands(&mut self, downmix: &[&[Slot]], matrices: &Matrices) -> &[Vec<f32>] {
        let whole = |slots: &&[Slot]| slots.len() == SLOTS;
        assert!(downmix.iter().all(whole), "a frame of each signal");
        self.check(Given::Subbands, downmix.len(), matrices);
        self.given = Some(Given::Subbands);
        for (slots, given) in self.slots.iter_mut().zip(downmix) {
            slots.copy_from_slice(given);
        }
        self.mix(matrices)
    }

    /// Panic if this was not made for as many signals and such matrices, or was given
    /// something else before.
    fn check(&self, given: Given, signals: usize, matrices: &Matrices) {
        let before = self.given.unwrap_or(given);
        assert_eq!(before, given, "samples and subbands in turn");
        let wet = self.wet.decorrelators.len();
        assert_eq!(signals, self.analysis.len(), "signals");
        assert_eq!(matrices.objects.len(), self.gains.len(), "objects");
        let mut objects = matrices.objects.iter();
        assert!(objects.all(|o| o.rows.len() == signals), "a row a signal");
        let mut objects = matrices.objects.iter();
        assert!(objects.all(|o| o.wet.len() == wet), "a row a decorrelator");
        assert_eq!(matrices.enabled.len(), wet, "decorrelators");
        let mut objects = matrices.objects.iter();
        let on = |o: &ObjectRows| {
            let mut rows = o.wet.iter().zip(&matrices.enabled);
            rows.all(|(row, on)| *on || row.is_none())
        };
        assert!(objects.all(on), "a row of one that is not enabled");
        assert!(matrices.point.can_be_written(), "{:?}", matrices.point);
    }

    /// The objects of the slots there are.
    fn mix(&mut self, matrices: &Matrices) -> &[Vec<f32>] {
        let wet = self.wet.frame(&self.slots, matrices);
        let objects = matrices.objects.iter().zip(&mut self.gains);
        let banks = self.synthesis.iter_mut().zip(&mut self.out);
        for ((object, gains), (synthesis, out)) in objects.zip(banks) {
            for (slot, out) in out.as_chunks_mut::<SUBBANDS>().0.iter_mut().enumerate() {
                let reached = reached(self.held, matrices.point, slot);
                let mut mixed = [(0.0, 0.0); SUBBANDS];
                for (gains, signal) in gains.iter().zip(self.slots.iter().chain(wet)) {
                    gains.mix(&signal[slot], reached, &mut mixed);
                }
                *out = synthesis.slot(&mixed);
                if slot == matrices.point.start {
                    for (row, gains) in gains.iter_mut().enumerate() {
                        gains.turn(reached, std::array::from_fn(|band| object.gain(row, band)));
                    }
                }
            }
        }
        self.held = matrices.point;
        &self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ajoc::Row;
    use crate::aspx::{Config, Groups};
    use crate::extender::{self, Extender};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    const FRAME: usize = SLOTS * SUBBANDS;

    fn matrices(start: usize, length: usize, value: Option<i8>) -> Matrices {
        let mut matrices = Matrices::silent(1, 1);
        matrices.point = Point { start, length };
        matrices.objects[0].rows[0] = value.map(|value| Row {
            values: [value; BANDS],
            in_time: false,
        });
        matrices
    }

    fn sound(frames: usize) -> Vec<f32> {
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(48_271) % 0x7FFF_FFFF;
            state as f32 / 0x7FFF_FFFF as f32 - 0.5
        };
        (0..frames * FRAME).map(|_| next()).collect()
    }

    #[test]
    fn gains_that_go_to_nothing_get_there() {
        let (mut upmix, pcm) = (Upmix::with_decorrelators(1, 1, 1), sound(1));
        let mut matrices = matrices(0, 1, Some(20));
        matrices.enabled = vec![true];
        matrices.objects[0].wet = matrices.objects[0].rows.clone();
        upmix.frame(&[&pcm], &matrices);
        matrices.point.length = 64;
        matrices.objects[0].rows[0] = None;
        matrices.objects[0].wet[0] = None;
        for frame in 0..200 {
            upmix.frame(&[&pcm], &matrices);
            for gains in upmix.gains[0].iter().chain(&upmix.wet.inputs[0]) {
                // Half as much, frame by frame.
                let silent = gains.silent();
                assert!(
                    if frame < 90 {
                        !silent
                    } else {
                        silent || frame < 110
                    },
                    "{frame}"
                );
            }
        }
    }

    /// Against pseudocode 17 step by step, which ends a ramp on its target as
    /// docs/ac4-notes.md says, whatever frames it is in.
    #[test]
    fn a_ramp_goes_on_until_the_next_point() {
        let cases: [&[Matrices]; 5] = [
            // Half way at the end of the frame, where the next point is.
            &[matrices(0, 64, Some(20)), matrices(0, 1, Some(-10))],
            // A late start, and a point late in the next frame.
            &[matrices(20, 30, Some(20)), matrices(25, 40, Some(5))],
            // To silence, over the end of two frames.
            &[
                matrices(0, 1, Some(20)),
                matrices(10, 64, None),
                matrices(31, 64, None),
                matrices(31, 1, Some(20)),
            ],
            // A ramp that is cut short by a slot, and one that is not.
            &[matrices(5, 33, Some(30)), matrices(5, 2, Some(1))],
            &[matrices(0, 32, Some(30)), matrices(0, 32, Some(1))],
        ];
        for case in cases {
            let pcm = sound(case.len() + 2);
            let last = case.last().unwrap();
            let all = case.iter().chain([last, last]);
            let mut upmix = Upmix::new(1, 1);
            let (mut analysis, mut synthesis) = (Analysis::default(), Synthesis::default());
            let (mut gain, mut step, mut left) = (0.0, 0.0, 0);
            for (frame, matrices) in pcm.as_chunks::<FRAME>().0.iter().zip(all) {
                let made = &upmix.frame(&[frame], matrices)[0];
                let slots = frame.as_chunks::<SUBBANDS>().0.iter();
                for (slot, (pcm, made)) in slots.zip(made.as_chunks::<SUBBANDS>().0).enumerate() {
                    if left > 0 {
                        gain += step;
                        left -= 1;
                    }
                    let mixed = analysis.slot(pcm).map(|(re, im)| (gain * re, gain * im));
                    if slot == matrices.point.start {
                        left = matrices.point.length;
                        step = (matrices.objects[0].gain(0, 0) - gain) / left as f64;
                    }
                    for (made, wanted) in made.iter().zip(synthesis.slot(&mixed)) {
                        assert!((made - wanted).abs() < 1e-5, "{case:?}, slot {slot}");
                    }
                }
            }
        }
    }

    /// A gain on its way: pseudocode 17, slot by slot.
    #[derive(Clone, Copy, Default)]
    struct Going {
        gain: f64,
        step: f64,
        left: usize,
    }

    impl Going {
        /// The gain in a slot, and at a point where to go from there.
        fn slot(&mut self, to: Option<(f64, usize)>) -> f64 {
            if self.left > 0 {
                self.gain += self.step;
                self.left -= 1;
            }
            let now = self.gain;
            if let Some((to, length)) = to {
                self.step = (to - self.gain) / length as f64;
                self.left = length;
            }
            now
        }
    }

    /// Pseudocode 18: what goes into a decorrelator is of the matrices of the
    /// points, and it goes in a line from one to the next like the gains. Of two
    /// signals and other gains in each band, with points anywhere.
    #[test]
    fn decorrelated_signals_are_those_of_the_objects() {
        const SIGNALS: usize = 2;
        const OBJECTS: usize = 3;
        let mut source = crate::testing::Noise::new(12);
        let step = crate::ajoc::Quantiser::Fine.step();
        let points = [(0, 32), (12, 30), (31, 64), (3, 1), (20, 9), (0, 32)];
        let pcm = [
            sound(points.len()),
            sound(points.len() + 1)[FRAME..].to_vec(),
        ];
        let mut upmix = Upmix::with_decorrelators(SIGNALS, OBJECTS, 3);
        let mut decorrelators = [0, 1, 2].map(Decorrelator::new);
        let mut analysis = [0; SIGNALS].map(|_| Analysis::default());
        let mut synthesis = [0; OBJECTS].map(|_| Synthesis::default());
        // By object, by signal and then decorrelator, by band; and by decorrelator
        // and signal, what goes into it.
        let mut gains = [[[Going::default(); BANDS]; SIGNALS + 3]; OBJECTS];
        let mut inputs = [[[Going::default(); BANDS]; SIGNALS]; 3];
        let band_of = |k: usize| BAND_STARTS.iter().filter(|&&start| start <= k).count() - 1;
        for (frame, (start, length)) in points.into_iter().enumerate() {
            let mut matrices = Matrices::silent(SIGNALS, OBJECTS).with_decorrelators(3);
            matrices.point = Point { start, length };
            matrices.enabled.fill(true);
            for row in matrices.objects.iter_mut().flat_map(ObjectRows::all_mut) {
                *row = (source.next() > -0.6).then(|| Row {
                    values: std::array::from_fn(|_| (15.0 * source.next()) as i8),
                    in_time: false,
                });
            }
            let to = |object: usize, row: usize, band: usize| -> f64 {
                let object = &matrices.objects[object];
                let row = if row < SIGNALS {
                    object.rows[row].as_ref()
                } else {
                    object.wet[row - SIGNALS].as_ref()
                };
                row.map_or(0.0, |row| step * f64::from(row.values[band]))
            };
            let of = pcm.each_ref().map(|pcm| &pcm[frame * FRAME..][..FRAME]);
            let made = upmix.frame(&of, &matrices);
            for slot in 0..SLOTS {
                let point = |to: f64| (slot == start).then_some((to, length));
                let signals: Vec<Slot> = analysis
                    .iter_mut()
                    .zip(of)
                    .map(|(bank, pcm)| bank.slot(&pcm.as_chunks::<SUBBANDS>().0[slot]))
                    .collect();
                let mix = |parts: &[(&Slot, [f64; BANDS])]| -> Slot {
                    std::array::from_fn(|k| {
                        let of = |x: &Slot, gains: &[f64; BANDS]| {
                            let gain = gains[band_of(k)];
                            (gain * x[k].0, gain * x[k].1)
                        };
                        let parts = parts.iter().map(|(x, gains)| of(x, gains));
                        parts.fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
                    })
                };
                let mut all = signals.clone();
                for (d, one) in decorrelators.iter_mut().enumerate() {
                    let parts: Vec<_> = (0..SIGNALS)
                        .map(|signal| {
                            let gains = std::array::from_fn(|band| {
                                let objects = 0..OBJECTS;
                                let sum = objects
                                    .map(|o| to(o, SIGNALS + d, band).abs() * to(o, signal, band));
                                inputs[d][signal][band].slot(point(sum.sum()))
                            });
                            (&signals[signal], gains)
                        })
                        .collect();
                    all.push(one.slot(&mix(&parts)));
                }
                for (o, synthesis) in synthesis.iter_mut().enumerate() {
                    let parts: Vec<_> = all
                        .iter()
                        .enumerate()
                        .map(|(row, x)| {
                            let gains = &mut gains[o][row];
                            let gains = std::array::from_fn(|band| {
                                gains[band].slot(point(to(o, row, band)))
                            });
                            (x, gains)
                        })
                        .collect();
                    let made = &made[o][slot * SUBBANDS..][..SUBBANDS];
                    for (made, wanted) in made.iter().zip(synthesis.slot(&mix(&parts))) {
                        let off = (made - wanted).abs();
                        assert!(off < 1e-5, "frame {frame}, object {o}, slot {slot}: {off}");
                    }
                }
            }
        }
    }

    /// The subbands of a signal make what its samples do.
    #[test]
    fn subbands_do_for_samples() {
        let mut banks = [0; 2].map(|_| Analysis::default());
        let mut upmixes = [0; 2].map(|_| Upmix::with_decorrelators(2, 1, 1));
        let pcm = [sound(4), sound(5)[FRAME..].to_vec()];
        for frame in 0..4 {
            let mut matrices = Matrices::silent(2, 1).with_decorrelators(1);
            matrices.point = Point {
                start: 7,
                length: 20,
            };
            matrices.enabled[0] = true;
            for (row, value) in matrices.objects[0].all_mut().zip([9, -4, 6]) {
                *row = Some(Row {
                    values: [value + frame as i8; BANDS],
                    in_time: false,
                });
            }
            let of = pcm.each_ref().map(|pcm| &pcm[frame * FRAME..][..FRAME]);
            let slots: Vec<Vec<Slot>> = (banks.iter_mut().zip(of))
                .map(|(bank, pcm)| {
                    let pcm = pcm.as_chunks::<SUBBANDS>().0.iter();
                    pcm.map(|pcm| bank.slot(pcm)).collect()
                })
                .collect();
            let slots: Vec<&[Slot]> = slots.iter().map(Vec::as_slice).collect();
            let [one, other] = &mut upmixes;
            assert_eq!(one.frame(&of, &matrices), other.subbands(&slots, &matrices));
        }
    }

    /// What the extender gives, back at full scale 1, is what the samples were that went
    /// into it, as many slots later as it is late.
    #[test]
    fn extended_subbands_are_brought_back_to_scale() {
        const LATE: usize = extender::DELAY * SUBBANDS;
        let groups = Groups::new(Config::from(32).unwrap());
        let mut extender = Extender::new(&groups);
        let mut bank = Analysis::default();
        // Far under the crossover, and nowhere so sudden that it is over it too: a tone
        // that comes and goes, whose end is ducked.
        let tone = |n: usize| {
            let from_top = (n as f32 / FRAME as f32 - 2.0) / 0.3;
            0.25 * (-from_top * from_top).exp() * (n as f32 * 0.05).sin()
        };
        let pcm: Vec<f32> = (0..6 * FRAME).map(tone).collect();
        let mut late = vec![0.0; LATE];
        late.extend_from_slice(&pcm);
        let mut matrices = Matrices::silent(1, 1).with_decorrelators(1);
        matrices.enabled[0] = true;
        for row in matrices.objects[0].all_mut() {
            *row = Some(Row {
                values: [8; BANDS],
                in_time: false,
            });
        }
        let mut upmixes = [0; 2].map(|_| Upmix::with_decorrelators(1, 1, 1));
        let (mut extended, mut peak) = (Vec::new(), 0.0f32);
        for frame in 0..6 {
            let pcm = pcm[frame * FRAME..][..FRAME].as_chunks::<SUBBANDS>().0;
            let scaled = |slot: Slot, by: f64| slot.map(|x| (by * x.0, by * x.1));
            let coded = pcm.iter().map(|pcm| scaled(bank.slot(pcm), 32_768.0));
            extender.frame(&coded.collect::<Vec<_>>(), None, &mut extended);
            for slot in &mut extended {
                *slot = scaled(*slot, 1.0 / 32_768.0);
            }
            let [one, other] = &mut upmixes;
            let made = one.subbands(&[&extended], &matrices);
            let wanted = other.frame(&[&late[frame * FRAME..][..FRAME]], &matrices);
            for (made, wanted) in made[0].iter().zip(&wanted[0]) {
                assert!((made - wanted).abs() < 1e-5, "{frame}: {made} {wanted}");
                peak = peak.max(made.abs());
            }
        }
        assert!((0.1..1.0).contains(&peak), "{peak}");
    }

    /// Neither after the other, and one that is refused leaves the rest as it was.
    #[test]
    fn samples_and_subbands_are_not_given_in_turn() {
        let mut pcm = vec![0.0; 2 * FRAME];
        pcm[FRAME - 1] = 0.5;
        let part = |frame: usize| &pcm[frame * FRAME..][..FRAME];
        let good = matrices(0, 1, Some(20));
        let slots = [[[(0.0, 0.0); SUBBANDS]; SLOTS]; 2];
        for samples_first in [true, false] {
            let mut tried = Upmix::new(1, 1);
            let step = |upmix: &mut Upmix, samples: bool, frame: usize| {
                let made = match samples {
                    true => upmix.frame(&[part(frame)], &good),
                    false => upmix.subbands(&[&slots[frame]], &good),
                };
                made.to_vec()
            };
            step(&mut tried, samples_first, 0);
            let mut kept = tried.clone();
            let refused = catch_unwind(AssertUnwindSafe(|| {
                step(&mut tried, !samples_first, 1);
            }));
            assert!(refused.is_err(), "{samples_first}");
            let wanted = step(&mut kept, samples_first, 1);
            assert_eq!(step(&mut tried, samples_first, 1), wanted);
            assert_eq!(wanted[0].iter().any(|&x| x != 0.0), samples_first);
        }
    }

    #[test]
    fn what_does_not_fit_is_refused_before_anything_changes() {
        let pcm = sound(3);
        let part = |frame: usize| &pcm[frame * FRAME..][..FRAME];
        let good = Matrices {
            point: Point::RAMP,
            ..matrices(0, 1, Some(20))
        };
        let mut kept = Upmix::new(1, 1);
        kept.frame(&[part(0)], &good);
        let mut tried = kept.clone();
        let quiet = vec![[(0.5, 0.0); SUBBANDS]; SLOTS];
        let mut kept_slots = Upmix::new(1, 1);
        kept_slots.subbands(&[&quiet], &good);
        let mut tried_slots = kept_slots.clone();
        let mut more_rows = good.clone();
        more_rows.objects[0].rows.push(None);
        let decorrelated = good.clone().with_decorrelators(1);
        let (mut wet_alone, mut enabled_alone) = (good.clone(), good.clone());
        wet_alone.objects[0].wet = decorrelated.objects[0].wet.clone();
        enabled_alone.enabled = decorrelated.enabled.clone();
        let mut one = Upmix::with_decorrelators(1, 1, 1);
        one.frame(&[part(0)], &decorrelated);
        let mut same = one.clone();
        let mut off = decorrelated.clone();
        off.objects[0].wet[0] = off.objects[0].rows[0];
        let refused = catch_unwind(AssertUnwindSafe(|| {
            one.frame(&[part(0)], &off);
        }));
        assert!(refused.is_err());
        for frame in 1..3 {
            let expected = same.frame(&[part(frame)], &decorrelated);
            assert_eq!(one.frame(&[part(frame)], &decorrelated), expected);
        }
        // Of no objects no row tells how many signals there are.
        let none = Matrices::silent(1, 0);
        for signals in [0, 2] {
            let refused = catch_unwind(|| {
                let parts = vec![part(0); signals];
                Upmix::new(1, 0).frame(&parts, &none);
            });
            assert!(refused.is_err(), "{signals}");
        }
        let refused = catch_unwind(|| Upmix::with_decorrelators(1, 1, MAX_DECORRELATORS + 1));
        assert!(refused.is_err());
        let wrong: [(&[&[f32]], Matrices); 11] = [
            (&[], good.clone()),
            (&[part(1), part(1)], good.clone()),
            (&[&part(1)[1..]], good.clone()),
            (&[&pcm[..FRAME + 1]], good.clone()),
            (&[part(1)], Matrices::silent(1, 0)),
            (&[part(1)], Matrices::silent(1, 2)),
            (&[part(1)], more_rows),
            (&[part(1)], decorrelated),
            (&[part(1)], wet_alone),
            (&[part(1)], enabled_alone),
            (&[part(1)], matrices(SLOTS, 1, None)),
        ];
        for (downmix, matrices) in &wrong {
            let refused = catch_unwind(AssertUnwindSafe(|| {
                tried.frame(downmix, matrices);
            }));
            assert!(refused.is_err());
            // As slots: as many of them as there are whole ones in the samples.
            let slots = |pcm: &&[f32]| vec![[(0.5, 0.0); SUBBANDS]; pcm.len() / SUBBANDS];
            let mut slots: Vec<Vec<Slot>> = downmix.iter().map(slots).collect();
            if let Some(first) = slots.first_mut().filter(|_| downmix[0].len() > FRAME) {
                first.push([(0.5, 0.0); SUBBANDS]);
            }
            let slots: Vec<&[Slot]> = slots.iter().map(Vec::as_slice).collect();
            let refused = catch_unwind(AssertUnwindSafe(|| {
                tried_slots.subbands(&slots, matrices);
            }));
            assert!(refused.is_err());
        }
        for frame in 1..3 {
            let expected = kept.frame(&[part(frame)], &good);
            assert_eq!(tried.frame(&[part(frame)], &good), expected);
            let expected = kept_slots.subbands(&[&quiet], &good);
            assert_eq!(tried_slots.subbands(&[&quiet], &good), expected);
        }
    }
}
