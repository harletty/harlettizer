//! How much of each decorrelated signal an object wants.
//!
//! What a sum of signals cannot tell apart is missing from an object: least
//! squares leave it out, and the object is too quiet. A decoder can fill in as
//! much energy that has nothing in common with the signals, from three
//! decorrelators at most. That makes the object no closer to what it was, and
//! farther from it sample by sample; so it is only done where enough is missing.
//!
//! All of it goes by covariances, in each parameter band: of the signals a
//! decoder has, what it makes up over a crossover included, of the objects, and of
//! the one with the other ([`Covariances`]).
//!
//! What is missing of two objects is not independent. Of two in one signal it is
//! the same with opposite signs: it cancels where both are heard together, and
//! what fills it in should do that too. So the products of what two objects are
//! given are held to those of what they miss, if not as closely as energies.
//!
//! What goes into a decorrelator is the sum of the objects by their own gains of
//! it, so that no gain can be told from the others; and on the way from the gains
//! of a frame to those of the next, the old gains of an object meet what new gains
//! of others let in. A small part of a loud object that comes in while a quiet one
//! still has a large gain is 20 dB too much of the quiet one. So gains are looked
//! for one at a time, by what is heard of all of them on the way too.
//!
//! Two decorrelators are taken to have nothing in common. Of the same sound they
//! have: about 0.2 of their energy or less, but 0.54 for the first and the third
//! from subband 23 on. What an object gets of both is off by as much of their
//! product.

use crate::ajoc::{BAND_STARTS, BANDS, MAX_DECORRELATORS, Matrices, ObjectRows, Quantiser};
use crate::kernels::TOGETHER;
use crate::qmf::{SUBBANDS, Slot};
use crate::wide::wide;
use crate::{MAX_DOWNMIX, MAX_OBJECTS};

/// What a missing part of the energy of an object is worth, against as much
/// noise. Energy is filled in where a share of 1 / (2·this) is missing or more,
/// and up to that.
const MISSING: f64 = 6.0;

/// The share of that that what two objects miss in common is worth. Three
/// decorrelators cannot have all of it right, and energies come first.
const ALIKE: f64 = 0.03;

/// The share of the energy of an object that has to be missing.
const LEAST: f64 = 0.5 / MISSING;

/// The share of the energy of all objects under which one is not heard.
const QUIET: f64 = 1e-3;

/// Rounds of the search.
const ROUNDS: usize = 8;

/// Parts of the time that gains are heard in: two of their frame, and the next.
pub(crate) const PARTS: usize = 3;

/// How far from a gain others are tried, in steps.
const MOVES: [f64; 4] = [1.0, -1.0, 3.0, -3.0];

/// The gains by which it is told what any costs an object that wants none, the one
/// that costs more. What is given grows with its square and its square again, and it
/// is told as if it did not: by a small one, large ones would seem to be next to
/// free. Both signs, as a decoder gives the output its sign and the input none.
const UNWANTED: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];

/// The energy of the samples of a slot, against that of its subbands.
const ENERGY: f64 = 1.0 / 64.0;

/// Energy that is none.
const NOTHING: f64 = 1e-18;

/// The gains of an object, of each signal and of each decorrelator.
type Dry = [f64; MAX_DOWNMIX];
type Wet = [f64; MAX_DECORRELATORS];

/// The products of the subbands of signals and objects with one another, over
/// some time slots.
#[derive(Clone, Debug)]
pub(crate) struct Covariances {
    signals: usize,
    /// Signals and objects.
    all: usize,
    /// For each band, a row for each signal and then each object: with itself
    /// and those after it.
    values: Vec<f64>,
}

/// The most signals and objects there are, and as many more as go beside one another.
const MOST: usize = MAX_DOWNMIX + MAX_OBJECTS + TOGETHER;

/// What one has in common with some beside one another, from one on: each a sum over
/// subbands, one after the other.
#[inline(always)]
fn common(subbands: &[[[f64; MOST]; 2]], one: usize, first: usize) -> [f64; TOGETHER] {
    let mut sums = [-0.0; TOGETHER];
    for [re, im] in subbands {
        let (a, b) = (re[one], im[one]);
        let of = |x: &[f64; MOST]| -> [f64; TOGETHER] {
            *x[first..].first_chunk().expect("room for them")
        };
        for ((sum, re), im) in sums.iter_mut().zip(of(re)).zip(of(im)) {
            *sum += a * re + b * im;
        }
    }
    sums
}

/// How many there are of so many signals and objects in a band.
fn pairs(count: usize) -> usize {
    count * (count + 1) / 2
}

impl Covariances {
    pub fn new(signals: usize, objects: usize) -> Self {
        Self {
            signals,
            all: signals + objects,
            values: vec![0.0; BANDS * pairs(signals + objects)],
        }
    }

    pub fn clear(&mut self) {
        self.values.fill(0.0);
    }

    /// Add a time slot of all the signals and then the objects, in the units of
    /// the sum of the squares of its samples.
    pub fn add_slot(&mut self, slots: &[Slot]) {
        wide!(self.add_slot_here(slots));
    }

    #[inline(always)]
    fn add_slot_here(&mut self, slots: &[Slot]) {
        // Those of each subband beside one another, and nothing where there is none.
        let mut beside = [[[0.0; MOST]; 2]; SUBBANDS];
        for (n, slot) in slots.iter().enumerate() {
            for ([re, im], x) in beside.iter_mut().zip(slot) {
                (re[n], im[n]) = *x;
            }
        }
        let count = pairs(slots.len());
        let bands = self.values.chunks_exact_mut(count);
        for (mut sums, range) in bands.zip(BAND_STARTS.windows(2)) {
            let beside = &beside[range[0]..range[1]];
            for a in 0..slots.len() {
                let (row, left) = sums.split_at_mut(slots.len() - a);
                sums = left;
                for (sums, first) in row.chunks_mut(TOGETHER).zip((a..).step_by(TOGETHER)) {
                    let all = common(beside, a, first);
                    for (sum, x) in sums.iter_mut().zip(all) {
                        *sum += ENERGY * x;
                    }
                }
            }
        }
    }

    pub fn add(&mut self, other: &Self, weight: f64) {
        for (sum, value) in self.values.iter_mut().zip(&other.values) {
            *sum += weight * value;
        }
    }

    /// Of two signals, or objects counted after them, in a band.
    fn of(&self, band: usize, a: usize, b: usize) -> f64 {
        let (a, b) = (a.min(b), a.max(b));
        self.values[band * pairs(self.all) + a * self.all - a * (a + 1) / 2 + b]
    }

    fn of_objects(&self, band: usize, a: usize, b: usize) -> f64 {
        self.of(band, self.signals + a, self.signals + b)
    }

    /// The energy of an object in a band.
    pub fn energy(&self, object: usize, band: usize) -> f64 {
        self.of_objects(band, object, object)
    }

    /// Those of the signals in a band.
    fn signals(&self, band: usize) -> Signals {
        let mut all = [[0.0; MAX_DOWNMIX]; MAX_DOWNMIX];
        for (a, row) in all[..self.signals].iter_mut().enumerate() {
            for (b, value) in row[..self.signals].iter_mut().enumerate() {
                *value = self.of(band, a, b);
            }
        }
        all
    }
}

/// What each two signals have in common: symmetric.
type Signals = [Dry; MAX_DOWNMIX];

/// The products of gains with each of others that are beside one another, or by their
/// symmetry with each row of a matrix. Each is a sum over the signals in turn.
fn dots<const N: usize>(gains: &Dry, others: &[[f64; N]; MAX_DOWNMIX]) -> [f64; N] {
    let mut sums = [-0.0; N];
    for (gain, others) in gains.iter().zip(others) {
        for (sum, other) in sums.iter_mut().zip(others) {
            *sum += gain * other;
        }
    }
    sums
}

/// What a mix of the signals has in common with each of them.
fn times(signals: &Signals, gains: &Dry) -> Dry {
    dots(gains, signals)
}

fn dot(a: &Dry, b: &Dry) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// What the signals and objects have in common in parts of the two frames that the
/// gains of one are heard in.
#[derive(Clone, Debug)]
pub(crate) struct Heard {
    pub parts: [Covariances; PARTS],
    /// How far each part is on the way to the gains of the frame.
    pub reached: [f64; PARTS],
    /// Of each object, by how much more noise there is heard than in a sound that
    /// is as loud all the time: in what comes before an attack there is nothing
    /// that hides it, and a tone hides little. Nor is what a decorrelator makes of
    /// a tone another sound: it is the tone, of another phase, which takes from
    /// what the gains make as often as it adds to it.
    pub bare: [Vec<[f64; BANDS]>; PARTS],
}

/// The gains wanted of the decorrelators, and what it costs to miss them.
#[derive(Clone, Debug)]
pub(crate) struct Wanted {
    /// Of each object, for each decorrelator, band by band.
    pub best: Vec<Vec<f64>>,
    /// The error of a gain `g` instead of the best `b` is about this times
    /// `(g − b)²`.
    pub worth: Vec<Vec<f64>>,
}

/// Finds them, frame after frame.
#[derive(Clone, Debug)]
pub(crate) struct Filling {
    wanted: Wanted,
    band: Band,
}

impl Filling {
    pub fn new(objects: usize, decorrelators: usize) -> Self {
        let none = vec![vec![0.0; decorrelators * BANDS]; objects];
        Self {
            wanted: Wanted {
                best: none.clone(),
                worth: none,
            },
            band: Band {
                decorrelators,
                objects: Vec::with_capacity(objects),
                parts: [(); PARTS].map(|()| Part::for_objects(objects)),
            },
        }
    }

    /// What the dry gains of these matrices leave to fill in, after those that a
    /// decoder holds. `weights` say how much of an error of each object is heard
    /// in each band.
    pub fn wanted(
        &mut self,
        heard: &Heard,
        held: &Matrices,
        matrices: &Matrices,
        weights: &[[f64; BANDS]],
    ) -> &Wanted {
        for all in [&mut self.wanted.best, &mut self.wanted.worth] {
            all.iter_mut().for_each(|row| row.fill(0.0));
        }
        for band in 0..BANDS {
            self.band.set(band, heard, held, matrices, weights);
            self.band.search();
            self.band.take_back();
            let Wanted { best, worth } = &mut self.wanted;
            for d in 0..self.band.decorrelators {
                let index = d * BANDS + band;
                self.band.worth(d, |object, each| {
                    best[object.index][index] = object.gains[d];
                    worth[object.index][index] = each;
                });
            }
        }
        &self.wanted
    }

    /// What is heard of what matrices leave out or have too much of, as
    /// [`Self::wanted`] weighs it, and of the noise that decorrelators make of
    /// them. What their dry gains miss sample by sample comes on top of it.
    pub fn error(
        &mut self,
        heard: &Heard,
        held: &Matrices,
        matrices: &Matrices,
        weights: &[[f64; BANDS]],
    ) -> f64 {
        let mut error = 0.0;
        for band in 0..BANDS {
            self.band.set(band, heard, held, matrices, weights);
            for object in &mut self.band.objects {
                let rows = &matrices.objects[object.index];
                let wet = object.gains[..self.band.decorrelators].iter_mut();
                wet.enumerate()
                    .for_each(|(d, gain)| *gain = wet_gain(rows, d, band));
            }
            error += self.band.error();
        }
        error
    }
}

/// A band of all the objects.
#[derive(Clone, Debug)]
struct Band {
    decorrelators: usize,
    objects: Vec<Object>,
    parts: [Part; PARTS],
}

#[derive(Clone, Debug)]
struct Object {
    index: usize,
    /// Whether it can have more than nothing: something is missing of it.
    open: bool,
    quantiser: Quantiser,
    /// The gains held, and those tried.
    held: Wet,
    gains: Wet,
}

impl Object {
    /// The gain so far on the way to its new one.
    fn share(&self, d: usize, reached: f64) -> f64 {
        self.held[d] + reached * (self.gains[d] - self.held[d])
    }
}

/// What is heard in a part of the time.
#[derive(Clone, Debug, Default)]
struct Part {
    reached: f64,
    /// Of each decorrelator, the energy of what goes into it by the gains held;
    /// twice what that has in common with each object as its new gains make it;
    /// and what each two of those have in common.
    old: Wet,
    across: Vec<Wet>,
    new: Vec<f64>,
    /// What is missing of each two objects, and what an error of that is worth.
    missing: Vec<f64>,
    worth: Vec<f64>,
    /// What the energy that an object is given costs.
    noise: Vec<f64>,
    /// Of the decorrelator whose gains are tried ([`Band::take`]): the energy that
    /// goes into it; the share of its level that each object has; what the others
    /// leave of what is missing, by its worth; and the sums of that and of the worth
    /// alone by the shares of both objects, and of the noise.
    level: f64,
    shares: Vec<f64>,
    left: Vec<f64>,
    by: f64,
    square: f64,
    heard: f64,
    /// [`Band::around`].
    around: [f64; 3],
}

impl Part {
    /// With room for as many as that.
    fn for_objects(count: usize) -> Self {
        let pairs = || Vec::with_capacity(count * count);
        Self {
            across: Vec::with_capacity(count),
            new: pairs(),
            missing: pairs(),
            worth: pairs(),
            noise: Vec::with_capacity(count),
            shares: Vec::with_capacity(count),
            left: pairs(),
            ..Self::default()
        }
    }

    /// The energy of what goes into a decorrelator.
    fn energy(&self, objects: &[Object], d: usize) -> f64 {
        let rows = self.new.chunks_exact(objects.len()).zip(&self.across);
        let of = objects.iter().zip(rows).map(|(object, (row, across))| {
            let others = row.iter().zip(objects);
            let sum: f64 = others.map(|(x, other)| x * other.gains[d].abs()).sum();
            object.gains[d].abs() * (across[d] + sum)
        });
        self.old[d] + of.sum::<f64>()
    }

    /// What each object is given by each decorrelator.
    fn given(&self, objects: &[Object], count: usize) -> [[f64; MAX_OBJECTS]; MAX_DECORRELATORS] {
        let mut all = [[0.0; MAX_OBJECTS]; MAX_DECORRELATORS];
        for (d, given) in all[..count].iter_mut().enumerate() {
            let level = self.energy(objects, d).max(0.0).sqrt();
            for (given, object) in given.iter_mut().zip(objects) {
                *given = level * object.share(d, self.reached);
            }
        }
        all
    }

    /// The level and the three sums with another gain of an object.
    fn changed(&self, objects: &[Object], at: usize, d: usize, gain: f64) -> [f64; 4] {
        let own = at * objects.len() + at;
        let object = &objects[at];
        let (from, to) = (object.gains[d].abs(), gain.abs());
        let x = self.shares[at];
        let y = object.held[d] + self.reached * (gain - object.held[d]);
        let [new, left, worth] = self.around;
        let squares = y * y - x * x;
        [
            self.level + (to - from) * new + self.new[own] * (to * to - from * from),
            self.by + (y - x) * left + self.left[own] * squares,
            self.square + squares * worth + self.worth[own] * (y.powi(4) - x.powi(4)),
            self.heard + self.noise[at] * squares,
        ]
    }
}

impl Band {
    /// Take the objects of a band, as [`Filling::wanted`] has them.
    fn set(
        &mut self,
        band: usize,
        heard: &Heard,
        held: &Matrices,
        matrices: &Matrices,
        weights: &[[f64; BANDS]],
    ) {
        wide!(self.set_here(band, heard, held, matrices, weights));
    }

    #[inline(always)]
    fn set_here(
        &mut self,
        band: usize,
        heard: &Heard,
        held: &Matrices,
        matrices: &Matrices,
        weights: &[[f64; BANDS]],
    ) {
        let (signals, count) = (heard.parts[0].signals, matrices.objects.len());
        let decorrelators = self.decorrelators;
        let gains = |matrices: &Matrices, object: usize| -> Dry {
            let mut gains = [0.0; MAX_DOWNMIX];
            let all = gains[..signals].iter_mut().enumerate();
            all.for_each(|(signal, gain)| *gain = matrices.objects[object].gain(signal, band));
            gains
        };
        // What goes into each decorrelator by the gains held; and of each object
        // the new gains, and in each part those on the way there and what it
        // makes with them of the signals.
        let mut into = [[0.0; MAX_DOWNMIX]; MAX_DECORRELATORS];
        let mut new = [[0.0; MAX_DOWNMIX]; MAX_OBJECTS];
        let mut dry = [[([0.0; MAX_DOWNMIX], [0.0; MAX_DOWNMIX]); MAX_OBJECTS]; PARTS];
        let own = heard.parts.each_ref().map(|part| part.signals(band));
        let mut loud = [0.0; PARTS];
        self.objects.clear();
        for object in 0..count {
            let old = gains(held, object);
            new[object] = gains(matrices, object);
            let mut had = [0.0; MAX_DECORRELATORS];
            for (d, had) in had[..decorrelators].iter_mut().enumerate() {
                *had = wet_gain(&held.objects[object], d, band);
                let sums = into[d].iter_mut().zip(old);
                sums.for_each(|(sum, gain)| *sum += had.abs() * gain);
            }
            for (part, dry) in dry.iter_mut().enumerate() {
                let (reached, products) = (heard.reached[part], &heard.parts[part]);
                let now = std::array::from_fn(|s| old[s] + reached * (new[object][s] - old[s]));
                dry[object] = (now, times(&own[part], &now));
                loud[part] += products.energy(object, band);
            }
            self.objects.push(Object {
                index: object,
                open: false,
                quantiser: matrices.objects[object].quantiser,
                held: had,
                gains: [0.0; MAX_DECORRELATORS],
            });
        }
        for object in &mut self.objects {
            object.open = (0..PARTS).any(|part| {
                let energy = heard.parts[part].energy(object.index, band);
                let (gains, with) = &dry[part][object.index];
                energy > QUIET * loud[part] + NOTHING && energy - dot(gains, with) > LEAST * energy
            });
        }
        for (at, part) in self.parts.iter_mut().enumerate() {
            let products = &heard.parts[at];
            let reached = heard.reached[at];
            part.reached = reached;
            let into = into.map(|into| into.map(|gain| (1.0 - reached) * gain));
            let of_into = into.map(|into| times(&own[at], &into));
            part.old = std::array::from_fn(|d| dot(&into[d], &of_into[d]));
            part.across.clear();
            for list in [
                &mut part.new,
                &mut part.missing,
                &mut part.worth,
                &mut part.noise,
            ] {
                list.clear();
            }
            let floor = QUIET * loud[at] + NOTHING;
            // Of all the objects beside one another, signal by signal.
            let mut all_new = [[0.0; MAX_OBJECTS]; MAX_DOWNMIX];
            let mut all_with = all_new;
            let (mut energies, mut weight_of) = ([0.0; MAX_OBJECTS], [0.0; MAX_OBJECTS]);
            for b in 0..count {
                for signal in 0..MAX_DOWNMIX {
                    all_new[signal][b] = new[b][signal];
                    all_with[signal][b] = dry[at][b].1[signal];
                }
                energies[b] = products.energy(b, band) + floor;
                weight_of[b] = weights[b][band];
            }
            for a in 0..count {
                let across = of_into.map(|of_into| 2.0 * reached * dot(&new[a], &of_into));
                part.across.push(across);
                part.noise.push(heard.bare[at][a][band] * weights[a][band]);
                let mut made = dots(&times(&own[at], &new[a]), &all_new);
                made.iter_mut().for_each(|made| *made *= reached * reached);
                part.new.extend_from_slice(&made[..count]);
                let mut missing = dots(&dry[at][a].0, &all_with);
                for (b, missing) in missing[..count].iter_mut().enumerate() {
                    *missing = products.of_objects(band, a, b) - *missing;
                }
                part.missing.extend_from_slice(&missing[..count]);
                let worth = |share: f64, b: usize| {
                    let weight = (weight_of[a] * weight_of[b]).sqrt();
                    share * weight / (energies[a] * energies[b]).sqrt()
                };
                let mut worths: [f64; MAX_OBJECTS] =
                    std::array::from_fn(|b| worth(ALIKE * MISSING, b));
                worths[a] = worth(MISSING, a);
                part.worth.extend_from_slice(&worths[..count]);
            }
        }
    }

    /// Look for the gains of the least error, one after the other, from those that
    /// were held on.
    fn search(&mut self) {
        for object in self.objects.iter_mut().filter(|object| object.open) {
            let (step, largest) = steps(object.quantiser);
            let nearest = |gain: f64| (gain / step).round().clamp(-largest, largest) * step;
            object.gains = object.held.map(nearest);
        }
        for _ in 0..ROUNDS {
            let mut same = true;
            for d in 0..self.decorrelators {
                self.take(d);
                for at in 0..self.objects.len() {
                    let object = &self.objects[at];
                    if !object.open {
                        continue;
                    }
                    let (step, largest) = steps(object.quantiser);
                    let had = object.gains[d];
                    self.around(at, d);
                    let (mut least, mut best) = (self.with(at, d, had), had);
                    for gain in MOVES.map(|by| had + by * step).into_iter().chain([0.0]) {
                        // Half a step is for the rounding.
                        if gain.abs() > (largest + 0.5) * step {
                            continue;
                        }
                        let error = self.with(at, d, gain);
                        if error < least {
                            (least, best) = (error, gain);
                        }
                    }
                    if best != had {
                        self.put(at, d, best);
                        same = false;
                    }
                }
            }
            if same {
                break;
            }
        }
    }

    /// Take back the gains that others have made worse than none since they were found,
    /// until there is none: without one, the others are worth something else.
    fn take_back(&mut self) {
        let mut same = false;
        while !same {
            same = true;
            for d in 0..self.decorrelators {
                self.take(d);
                for at in 0..self.objects.len() {
                    let gain = self.objects[at].gains[d];
                    if gain == 0.0 {
                        continue;
                    }
                    self.around(at, d);
                    if self.with(at, d, 0.0) <= self.with(at, d, gain) {
                        self.put(at, d, 0.0);
                        same = false;
                    }
                }
            }
        }
    }

    /// What each gain of a decorrelator is worth: by what the error is without it,
    /// or with [`UNWANTED`] where there is none.
    fn worth(&mut self, d: usize, mut give: impl FnMut(&Object, f64)) {
        self.take(d);
        for at in 0..self.objects.len() {
            self.around(at, d);
            let gain = self.objects[at].gains[d];
            let none = self.with(at, d, 0.0);
            let worth = if gain == 0.0 {
                let costs = UNWANTED.map(|by| (self.with(at, d, by) - none) / (by * by));
                costs.into_iter().fold(0.0, f64::max)
            } else {
                (none - self.with(at, d, gain)) / (gain * gain)
            };
            give(&self.objects[at], worth);
        }
    }

    /// All of what is heard of the gains.
    fn error(&self) -> f64 {
        let count = self.objects.len();
        let mut error = 0.0;
        for part in &self.parts {
            let given = part.given(&self.objects, self.decorrelators);
            let given = &given[..self.decorrelators];
            for a in 0..count {
                for b in 0..count {
                    let filled: f64 = given.iter().map(|given| given[a] * given[b]).sum();
                    let off = part.missing[a * count + b] - filled;
                    error += part.worth[a * count + b] * off * off;
                }
                error += part.noise[a] * given.iter().map(|given| given[a].powi(2)).sum::<f64>();
            }
        }
        error
    }

    /// Get ready to try gains of one decorrelator: the error is then of what the
    /// others leave of what is missing, and of one level and one share an object.
    fn take(&mut self, d: usize) {
        let count = self.objects.len();
        for part in &mut self.parts {
            let given = part.given(&self.objects, self.decorrelators);
            part.level = part.energy(&self.objects, d);
            part.left.clear();
            part.left.resize(count * count, 0.0);
            for a in 0..count {
                for b in a..count {
                    let others = (0..self.decorrelators).filter(|&other| other != d);
                    let filled: f64 = others.map(|other| given[other][a] * given[other][b]).sum();
                    let at = a * count + b;
                    let left = part.worth[at] * (part.missing[at] - filled);
                    part.left[at] = left;
                    part.left[b * count + a] = left;
                }
            }
            part.shares.clear();
            let reached = part.reached;
            let shares = self.objects.iter().map(|object| object.share(d, reached));
            part.shares.extend(shares);
            (part.by, part.square, part.heard) = (0.0, 0.0, 0.0);
            for (a, x) in part.shares.iter().enumerate() {
                let row = a * count..(a + 1) * count;
                let rows = part.left[row.clone()].iter().zip(&part.worth[row]);
                for ((left, worth), y) in rows.zip(&part.shares) {
                    part.by += left * x * y;
                    part.square += worth * (x * y).powi(2);
                }
                part.heard += part.noise[a] * x * x;
            }
        }
    }

    /// Sum what the gain of an object meets of the others.
    fn around(&mut self, at: usize, d: usize) {
        let count = self.objects.len();
        let row = at * count..(at + 1) * count;
        for part in &mut self.parts {
            let mut sums = [part.across[at][d], 0.0, 0.0];
            let rows = part.new[row.clone()].iter().zip(&part.left[row.clone()]);
            let rows = rows.zip(&part.worth[row.clone()]).zip(&part.shares);
            for (b, (((new, left), worth), y)) in rows.enumerate() {
                if b != at {
                    sums[0] += 2.0 * new * self.objects[b].gains[d].abs();
                    sums[1] += 2.0 * left * y;
                    sums[2] += 2.0 * worth * y * y;
                }
            }
            part.around = sums;
        }
    }

    /// The error with another gain of an object, but for what no gain of this
    /// decorrelator changes, after [`Self::around`].
    fn with(&self, at: usize, d: usize, gain: f64) -> f64 {
        let parts = self.parts.iter();
        parts
            .map(|part| {
                let [level, by, square, heard] = part.changed(&self.objects, at, d, gain);
                let level = level.max(0.0);
                level * (heard - 2.0 * by + level * square)
            })
            .sum()
    }

    /// Have this gain of an object, after [`Self::around`].
    fn put(&mut self, at: usize, d: usize, gain: f64) {
        for part in &mut self.parts {
            [part.level, part.by, part.square, part.heard] =
                part.changed(&self.objects, at, d, gain);
        }
        self.objects[at].gains[d] = gain;
        for part in &mut self.parts {
            part.shares[at] = self.objects[at].share(d, part.reached);
        }
    }
}

/// The gain of a decorrelator by these rows: none where they have no row for it,
/// as in matrices made before there was any decorrelator.
fn wet_gain(rows: &ObjectRows, d: usize, band: usize) -> f64 {
    match d < rows.wet.len() {
        true => rows.gain(rows.rows.len() + d, band),
        false => 0.0,
    }
}

/// A step of a gain, and how many the largest is.
fn steps(quantiser: Quantiser) -> (f64, f64) {
    let steps = quantiser.wet();
    (steps.step(), f64::from(steps.largest()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ajoc::Row;
    use crate::qmf::{Analysis, SUBBANDS};
    use crate::testing::Noise;

    #[test]
    fn the_energy_of_subbands_is_that_of_samples() {
        let (mut analysis, mut noise) = (Analysis::default(), Noise::new(3));
        let (mut samples, mut subbands) = (0.0, 0.0);
        for _ in 0..2000 {
            let pcm = std::array::from_fn(|_| noise.next() as f32);
            samples += pcm.iter().map(|&x| f64::from(x * x)).sum::<f64>();
            let slot: Slot = analysis.slot(&pcm);
            assert_eq!(slot.len(), SUBBANDS);
            subbands += slot.iter().map(|x| x.0 * x.0 + x.1 * x.1).sum::<f64>();
        }
        let ratio = ENERGY * subbands / samples;
        assert!((ratio - 1.0).abs() < 0.02, "{ratio}");
    }

    /// What a band is by its covariances, against the sounds they are of: what goes
    /// into each decorrelator on the way from some gains to others, and what the
    /// gains of the signals leave out of the objects there.
    #[test]
    fn a_band_is_that_of_its_sounds() {
        const SIGNALS: usize = 2;
        const OBJECTS: usize = 4;
        const BAND: usize = 5;
        type Sound = [f64; 6];
        let mut source = Noise::new(21);
        let dot = |a: &Sound, b: &Sound| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        for _ in 0..20 {
            let mut parts = [(); PARTS].map(|()| Covariances::new(SIGNALS, OBJECTS));
            let sounds: [[Sound; SIGNALS + OBJECTS]; PARTS] = std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| source.next()))
            });
            for (part, sounds) in parts.iter_mut().zip(&sounds) {
                let row = BAND * pairs(sounds.len());
                let all = (0..sounds.len()).flat_map(|a| (a..sounds.len()).map(move |b| (a, b)));
                for (value, (a, b)) in part.values[row..].iter_mut().zip(all) {
                    *value = dot(&sounds[a], &sounds[b]);
                }
            }
            let reached = [0.25, 0.75, 1.0];
            let heard = Heard {
                parts,
                reached,
                bare: [(); PARTS].map(|()| vec![[1.0; BANDS]; OBJECTS]),
            };
            let mut some = || {
                let mut matrices = Matrices::silent(SIGNALS, OBJECTS).with_decorrelators(3);
                for row in matrices.objects.iter_mut().flat_map(|o| o.all_mut()) {
                    *row = Some(Row {
                        values: std::array::from_fn(|_| (12.0 * source.next()) as i8),
                        in_time: false,
                    });
                }
                matrices
            };
            let (held, new) = (some(), some());
            let mut filling = Filling::new(OBJECTS, 3);
            let weights = [[1.0; BANDS]; OBJECTS];
            let error = filling.error(&heard, &held, &new, &weights);
            assert!(error > 0.0);
            // Matrices without rows of decorrelators have no gain of any.
            let bare = Matrices::silent(SIGNALS, OBJECTS);
            let none = bare.clone().with_decorrelators(3);
            for (bare_held, bare_new, held, new) in
                [(&bare, &new, &none, &new), (&held, &bare, &held, &none)]
            {
                let found = filling.error(&heard, bare_held, bare_new, &weights);
                assert_eq!(found, filling.error(&heard, held, new, &weights));
                let found = filling.wanted(&heard, bare_held, bare_new, &weights);
                let found = (found.best.clone(), found.worth.clone());
                let wanted = filling.wanted(&heard, held, new, &weights);
                assert_eq!(found, (wanted.best.clone(), wanted.worth.clone()));
            }
            let band = &mut filling.band;
            band.set(BAND, &heard, &held, &new, &weights);
            let gain = |matrices: &Matrices, o: usize, row| matrices.objects[o].gain(row, BAND);
            for object in &mut band.objects {
                object.gains = std::array::from_fn(|d| gain(&new, object.index, SIGNALS + d));
            }
            for ((part, sounds), reached) in band.parts.iter().zip(&sounds).zip(reached) {
                let between = |from: f64, to: f64| from + reached * (to - from);
                let (signals, objects) = sounds.split_at(SIGNALS);
                let mix = |gains: &dyn Fn(usize) -> f64| -> Sound {
                    std::array::from_fn(|n| {
                        let parts = signals.iter().enumerate();
                        parts.map(|(signal, x)| gains(signal) * x[n]).sum()
                    })
                };
                let given = part.given(&band.objects, 3);
                for (d, given) in given.iter().enumerate() {
                    let into = |matrices: &Matrices, signal: usize| -> f64 {
                        let of =
                            |o| gain(matrices, o, SIGNALS + d).abs() * gain(matrices, o, signal);
                        (0..OBJECTS).map(of).sum()
                    };
                    let into = mix(&|signal| between(into(&held, signal), into(&new, signal)));
                    let level = part.energy(&band.objects, d);
                    assert!((level - dot(&into, &into)).abs() < 1e-9, "{level}");
                    for (o, given) in given[..OBJECTS].iter().enumerate() {
                        let [from, to] = [&held, &new].map(|all| gain(all, o, SIGNALS + d));
                        let wanted = level.sqrt() * between(from, to);
                        assert!((given - wanted).abs() < 1e-9);
                    }
                }
                let made: Vec<Sound> = (0..OBJECTS)
                    .map(|o| mix(&|signal| between(gain(&held, o, signal), gain(&new, o, signal))))
                    .collect();
                for a in 0..OBJECTS {
                    for b in 0..OBJECTS {
                        let missing = dot(&objects[a], &objects[b]) - dot(&made[a], &made[b]);
                        let told = part.missing[a * OBJECTS + b];
                        assert!((told - missing).abs() < 1e-9, "{told}, {missing}");
                    }
                }
            }
        }
    }

    /// A band of five objects that miss something in common, at some gains.
    fn band(source: &mut Noise) -> Band {
        const COUNT: usize = 5;
        let mut band = Band {
            decorrelators: 3,
            objects: Vec::new(),
            parts: [(); PARTS].map(|()| Part::for_objects(COUNT)),
        };
        let gain = |source: &mut Noise| (8.0 * source.next()).round() * 0.1;
        for index in 0..COUNT {
            band.objects.push(Object {
                index,
                open: index != 3,
                quantiser: Quantiser::Fine,
                held: std::array::from_fn(|_| gain(source)),
                gains: std::array::from_fn(|_| gain(source)),
            });
        }
        // Products of sounds, as those of signals are.
        let products = |source: &mut Noise| {
            let sounds: [[f64; 4]; 2 * COUNT] =
                std::array::from_fn(|_| std::array::from_fn(|_| source.next()));
            move |a: usize, b: usize| sounds[a].iter().zip(&sounds[b]).map(|(a, b)| a * b).sum()
        };
        for (at, part) in band.parts.iter_mut().enumerate() {
            part.reached = [0.3, 0.8, 1.0][at];
            let (into, missing) = (products(source), products(source));
            for a in 0..COUNT {
                let sum: f64 = (0..COUNT).map(|b| into(a, COUNT + b)).sum();
                part.across.push([2.0 * sum; 3]);
                part.noise.push(1.0 + source.next());
                for b in 0..COUNT {
                    part.new.push(into(a, b));
                    part.missing.push(missing(a, b));
                    part.worth.push(if a == b { 4.0 } else { 0.4 });
                }
            }
            let old = (0..COUNT * COUNT).map(|n| into(COUNT + n / COUNT, COUNT + n % COUNT));
            part.old = [old.sum::<f64>(); 3];
        }
        band
    }

    #[test]
    fn a_change_of_one_gain_is_told_as_all_of_them_are() {
        let mut source = Noise::new(8);
        for _ in 0..50 {
            let mut band = band(&mut source);
            for d in 0..3 {
                band.take(d);
                for at in 0..band.objects.len() {
                    let (had, gain) = (band.objects[at].gains[d], 0.7 * source.next());
                    band.around(at, d);
                    let told = band.with(at, d, gain) - band.with(at, d, had);
                    let before = band.error();
                    band.put(at, d, gain);
                    let found = band.error() - before;
                    assert!(
                        (told - found).abs() < 1e-9 * (1.0 + before),
                        "{told}, {found}"
                    );
                }
            }
        }
    }

    /// A gain that is not wanted is priced by what it costs with either sign.
    #[test]
    fn an_unwanted_gain_costs_no_more_than_its_price() {
        let mut source = Noise::new(12);
        let (mut held_to, mut taken_back) = (0, 0);
        for _ in 0..50 {
            let mut band = band(&mut source);
            band.search();
            // The object that nothing is found for.
            band.objects[3].gains = [0.0; MAX_DECORRELATORS];
            let found: Vec<Wet> = band.objects.iter().map(|object| object.gains).collect();
            band.take_back();
            let gains: Vec<Wet> = band.objects.iter().map(|object| object.gains).collect();
            taken_back += usize::from(gains != found);
            for d in 0..3 {
                let mut prices = Vec::new();
                band.worth(d, |object, price| prices.push((object.gains[d], price)));
                for (at, &(gain, price)) in prices.iter().enumerate() {
                    let error = band.error();
                    if gain != 0.0 {
                        assert!(price > 0.0, "{gain} is worse than none");
                        band.objects[at].gains[d] = 0.0;
                        let lost = (band.error() - error) / (gain * gain);
                        band.objects[at].gains[d] = gain;
                        let near = 1e-9 * (1.0 + error) / (gain * gain).min(1.0);
                        assert!((lost - price).abs() < near, "{lost}, {price}");
                        continue;
                    }
                    let none = error;
                    for by in [-1.5, -0.5, 0.5, 1.5] {
                        band.objects[at].gains[d] = by;
                        let cost = (band.error() - none) / (by * by);
                        band.objects[at].gains[d] = 0.0;
                        assert!(cost <= price + 1e-9 * (1.0 + none), "{cost}, {price}");
                        held_to += 1;
                    }
                }
            }
        }
        assert!(held_to > 100 && taken_back > 0, "{held_to}, {taken_back}");
    }

    /// No step of one gain makes it any better, as far as the rounds go.
    #[test]
    fn what_is_found_is_better_than_what_is_near() {
        let mut source = Noise::new(4);
        let mut found = 0;
        for _ in 0..50 {
            let mut band = band(&mut source);
            let (step, largest) = steps(Quantiser::Fine);
            for object in &mut band.objects {
                let held = object.held.map(|gain| (gain / step).round() * step);
                object.gains = if object.open { held } else { object.gains };
            }
            let kept = band.error();
            band.search();
            let least = band.error();
            assert!(
                least <= kept + 1e-9 * (1.0 + kept),
                "{least}, {kept} as it was"
            );
            let near =
                (0..15).flat_map(|n| [1.0, -1.0, 3.0, -3.0, 0.0].map(|by| (n / 3, n % 3, by)));
            let better = near.into_iter().any(|(at, d, by)| {
                let had = band.objects[at].gains[d];
                let gain = if by == 0.0 { 0.0 } else { had + by * step };
                if !band.objects[at].open || gain.abs() > (largest + 0.5) * step {
                    return false;
                }
                band.objects[at].gains[d] = gain;
                let other = band.error();
                band.objects[at].gains[d] = had;
                other < least - 1e-9 * (1.0 + least)
            });
            found += usize::from(!better);
        }
        assert!(found >= 47, "{found} of 50");
    }

    #[test]
    fn covariances_are_sums_over_the_subbands_of_a_band() {
        let mut source = Noise::new(1);
        let mut slot = || -> Slot { std::array::from_fn(|_| (source.next(), source.next())) };
        let slots: [Slot; 7] = std::array::from_fn(|_| slot());
        let mut covariances = Covariances::new(3, 4);
        covariances.add_slot(&slots);
        for n in 0..BANDS * 49 {
            let (band, a, b) = (n / 49, n / 7 % 7, n % 7);
            let both = slots[a].iter().zip(&slots[b]);
            let both = both.map(|(a, b)| (a.0 * b.0 + a.1 * b.1) / 64.0);
            let range = BAND_STARTS[band]..BAND_STARTS[band + 1];
            let wanted: f64 = both.skip(range.start).take(range.len()).sum();
            let found = covariances.of(band, a, b);
            assert!((found - wanted).abs() < 1e-12, "{band}: {a}, {b}");
        }
    }

    const SIGNALS: usize = 2;
    const OBJECTS: usize = 4;
    const WET: usize = 2;
    /// Four subbands: eight numbers.
    const BAND: usize = 8;
    type Sound = [f64; 8];
    type Gains = [[f64; WET]; OBJECTS];

    fn dot_of(a: &Sound, b: &Sound) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    /// Sounds of one band, and the gains on whose way they are heard.
    struct Scene {
        signals: [[Sound; SIGNALS]; PARTS],
        objects: [[Sound; OBJECTS]; PARTS],
        reached: [f64; PARTS],
        bare: [[f64; OBJECTS]; PARTS],
        weights: [f64; OBJECTS],
        held: Matrices,
        new: Matrices,
    }

    impl Scene {
        /// The gains of all objects of the signals and the decorrelators, in steps.
        fn matrices(quantiser: Quantiser, steps: [[i8; SIGNALS + WET]; OBJECTS]) -> Matrices {
            let mut matrices = Matrices::silent(SIGNALS, OBJECTS).with_decorrelators(WET);
            for (object, steps) in matrices.objects.iter_mut().zip(steps) {
                object.quantiser = quantiser;
                for (row, steps) in object.all_mut().zip(steps) {
                    let mut values = [0; BANDS];
                    values[BAND] = steps;
                    let in_time = false;
                    *row = Some(Row { values, in_time });
                }
            }
            matrices
        }

        /// Of any sounds and gains.
        fn any(source: &mut Noise) -> Self {
            let mut some = |most: f64| (most * source.next()) as i8;
            let mut gains = |most| std::array::from_fn(|_| std::array::from_fn(|_| some(most)));
            let held = Self::matrices(Quantiser::Fine, gains(20.0));
            let new = Self::matrices(Quantiser::Coarse, gains(10.0));
            let mut sound =
                |level: f64| -> Sound { std::array::from_fn(|_| level * source.next()) };
            Self {
                signals: std::array::from_fn(|_| std::array::from_fn(|_| sound(1.0))),
                objects: std::array::from_fn(|_| [2.0, 1.0, 0.5, 0.03].map(&mut sound)),
                reached: [0.25, 0.75, 1.0],
                bare: std::array::from_fn(|_| std::array::from_fn(|_| 1.5 + source.next())),
                weights: [1.0, 0.2, 3.0, 0.7],
                held,
                new,
            }
        }

        /// Objects that are what their gains make and as much more: a lot of the first,
        /// `more` times what is made, and of the second, but for the first part of the
        /// time; of the third the share `third`; and the last is
        /// only that, and a little too quiet to be heard. The gains of the signals
        /// were the same before.
        fn missing(source: &mut Noise, most: f64, more: f64, third: f64) -> Self {
            let mut scene = Self::any(source);
            let mut some = |most: f64| (most * source.next()).round() as i8;
            let mut old = [[0; SIGNALS + WET]; OBJECTS];
            let mut new = old;
            for (old, new) in old.iter_mut().zip(&mut new).take(3) {
                *new = [1 + some(most).abs(), some(most), 0, 0];
                *old = [2 * new[0], 2 * new[1], some(20.0), some(20.0)];
            }
            // As far as gains go.
            old[0][2] = -20;
            scene.held = Self::matrices(Quantiser::Fine, old);
            scene.new = Self::matrices(Quantiser::Coarse, new);
            for part in 0..PARTS {
                for signal in &mut scene.signals[part] {
                    signal[4..].fill(0.0);
                }
                let second = if part == 0 { 0.0 } else { 1.5 };
                let mut all = 0.0;
                for (o, more) in [more, second, third / (1.0 - third)]
                    .into_iter()
                    .enumerate()
                {
                    let mut sound = scene.mix(part, |s| scene.new.objects[o].gain(s, BAND));
                    let level = (more * dot_of(&sound, &sound)).sqrt();
                    // The first two miss some of the same.
                    let parts = [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]][o];
                    sound[4..7].copy_from_slice(&parts.map(|x| level * x));
                    all += dot_of(&sound, &sound);
                    scene.objects[part][o] = sound;
                }
                scene.objects[part][3] = [0.0; 8];
                scene.objects[part][3][7] = (0.9e-3 * all).sqrt();
                scene.bare[part][2..].fill(0.1);
            }
            scene
        }

        fn mix(&self, part: usize, gain: impl Fn(usize) -> f64) -> Sound {
            let [a, b] = &self.signals[part];
            std::array::from_fn(|n| gain(0) * a[n] + gain(1) * b[n])
        }

        fn heard(&self) -> Heard {
            let slot = |sound: &Sound| {
                let mut slot = [(0.0, 0.0); SUBBANDS];
                let pairs = sound.as_chunks::<2>().0.iter();
                for (to, [re, im]) in slot[BAND_STARTS[BAND]..].iter_mut().zip(pairs) {
                    *to = (8.0 * re, 8.0 * im);
                }
                slot
            };
            let parts = std::array::from_fn(|part| {
                let sounds = self.signals[part].iter().chain(&self.objects[part]);
                let mut covariances = Covariances::new(SIGNALS, OBJECTS);
                covariances.add_slot(&sounds.map(slot).collect::<Vec<_>>());
                covariances
            });
            Heard {
                parts,
                reached: self.reached,
                bare: self
                    .bare
                    .map(|bare| bare.map(|bare| [bare; BANDS]).to_vec()),
            }
        }

        fn weights(&self) -> [[f64; BANDS]; OBJECTS] {
            self.weights.map(|weight| [weight; BANDS])
        }

        /// What is heard of these gains of the decorrelators, by the sounds alone.
        fn error(&self, gains: &Gains) -> f64 {
            let mut error = 0.0;
            for part in 0..PARTS {
                let way = |from: f64, to: f64| from + self.reached[part] * (to - from);
                let dry = |all: &Matrices, o: usize, s| all.objects[o].gain(s, BAND);
                let had = |o: usize, d| self.held.objects[o].gain(SIGNALS + d, BAND);
                let given: [[f64; WET]; OBJECTS] = std::array::from_fn(|o| {
                    std::array::from_fn(|d| {
                        let into = self.mix(part, |s| {
                            let old = (0..OBJECTS).map(|o| had(o, d).abs() * dry(&self.held, o, s));
                            let new =
                                (0..OBJECTS).map(|o| gains[o][d].abs() * dry(&self.new, o, s));
                            way(old.sum(), new.sum())
                        });
                        dot_of(&into, &into).sqrt() * way(had(o, d), gains[o][d])
                    })
                });
                let made: [Sound; OBJECTS] = std::array::from_fn(|o| {
                    self.mix(part, |s| way(dry(&self.held, o, s), dry(&self.new, o, s)))
                });
                let objects = &self.objects[part];
                let all: f64 = objects.iter().map(|x| dot_of(x, x)).sum();
                // An error is by the energy of an object, a thousandth of all at least.
                let scale = |o: usize| {
                    (self.weights[o] / (dot_of(&objects[o], &objects[o]) + 1e-3 * all)).sqrt()
                };
                for a in 0..OBJECTS {
                    for b in 0..OBJECTS {
                        let filled: f64 = (0..WET).map(|d| given[a][d] * given[b][d]).sum();
                        let off =
                            dot_of(&objects[a], &objects[b]) - dot_of(&made[a], &made[b]) - filled;
                        let share = if a == b { 6.0 } else { 0.03 * 6.0 };
                        error += share * scale(a) * scale(b) * off * off;
                        if a == b {
                            error += self.weights[a] * self.bare[part][a] * filled;
                        }
                    }
                }
            }
            error
        }
    }

    #[test]
    fn an_error_is_that_of_the_sounds() {
        let mut source = Noise::new(31);
        for _ in 0..20 {
            let scene = Scene::any(&mut source);
            let gain = |o: usize, d| scene.new.objects[o].gain(SIGNALS + d, BAND);
            let wanted = scene.error(&std::array::from_fn(|o| {
                std::array::from_fn(|d| gain(o, d))
            }));
            let mut filling = Filling::new(OBJECTS, WET);
            let found = filling.error(&scene.heard(), &scene.held, &scene.new, &scene.weights());
            assert!((found / wanted - 1.0).abs() < 1e-9, "{found}, {wanted}");
        }
    }

    /// Where enough is missing the gains are such that no other near them is heard
    /// less, and each is worth what is heard without it.
    #[test]
    fn what_is_wanted_is_what_is_heard_least() {
        let mut source = Noise::new(17);
        let step = Quantiser::Coarse.step();
        let (mut filled, mut largest) = ([0; OBJECTS], 0);
        for n in 0..24 {
            // Every third has so little to make it of that no gain is enough.
            let (most, more) = if n % 3 == 0 { (0.0, 60.0) } else { (4.0, 1.0) };
            // A twelfth has to be missing, however little noise is minded.
            let third = [0.07, 0.1][n % 2];
            let scene = Scene::missing(&mut source, most, more, third);
            let mut filling = Filling::new(OBJECTS, WET);
            let wanted = filling.wanted(&scene.heard(), &scene.held, &scene.new, &scene.weights());
            let of = |all: &[Vec<f64>]| -> Gains {
                std::array::from_fn(|o| std::array::from_fn(|d| all[o][d * BANDS + BAND]))
            };
            let (best, worth) = (of(&wanted.best), of(&wanted.worth));
            let others = wanted.best.iter().flatten().filter(|&&gain| gain != 0.0);
            assert_eq!(
                others.count(),
                best.iter().flatten().filter(|&&x| x != 0.0).count()
            );
            let least = scene.error(&best);
            for (o, d) in (0..OBJECTS * WET).map(|n| (n / WET, n % WET)) {
                let with = |gain: f64| {
                    let mut gains = best;
                    gains[o][d] = gain;
                    scene.error(&gains)
                };
                let gain = best[o][d];
                let steps = gain / step;
                assert!(
                    steps == steps.round() && steps.abs() <= 10.0,
                    "{steps} steps"
                );
                filled[o] += usize::from(gain != 0.0);
                assert!(o != 2 || third == 0.1 || gain == 0.0, "{n} {d}: {gain}");
                largest += usize::from(steps.abs() == 10.0);
                let price = if gain != 0.0 {
                    (with(0.0) - least) / (gain * gain)
                } else {
                    let costs = [-1.5, -0.5, 0.5, 1.5].map(|by| (with(by) - least) / (by * by));
                    costs.into_iter().fold(0.0, f64::max)
                };
                let off = (worth[o][d] - price).abs();
                assert!(
                    off < 1e-9 * (1.0 + least + price),
                    "{n} {o} {d}: {}, {price}",
                    worth[o][d]
                );
                for by in [-3.0, -1.0, 1.0, 3.0, -steps] {
                    if o < 2 && (steps + by).abs() <= 10.0 {
                        let other = with(gain + by * step);
                        assert!(
                            other >= least - 1e-9 * least,
                            "{n} {o} {d}: {gain}, {by} steps"
                        );
                    }
                }
            }
        }
        assert!(
            filled[0] > 10 && filled[1] > 10 && largest > 3,
            "{filled:?} {largest}"
        );
        assert!(filled[2] > 5 && filled[3] == 0, "{filled:?}");
    }

    /// Also where the search leaves a gain that is worse than none, as it does in the
    /// scenes of the last four seeds.
    #[test]
    fn what_is_wanted_is_all_worth_its_price() {
        for n in (0..20).chain([1053, 1754, 1941, 2368]) {
            let scene = Scene::any(&mut Noise::new(n));
            let mut filling = Filling::new(OBJECTS, WET);
            let wanted = filling.wanted(&scene.heard(), &scene.held, &scene.new, &scene.weights());
            let of = |all: &[Vec<f64>]| -> Gains {
                std::array::from_fn(|o| std::array::from_fn(|d| all[o][d * BANDS + BAND]))
            };
            let (best, worth) = (of(&wanted.best), of(&wanted.worth));
            let least = scene.error(&best);
            for (o, d) in (0..OBJECTS * WET).map(|n| (n / WET, n % WET)) {
                let gain = best[o][d];
                if gain != 0.0 {
                    let mut gains = best;
                    gains[o][d] = 0.0;
                    let price = (scene.error(&gains) - least) / (gain * gain);
                    let near = 1e-9 * (1.0 + least / (gain * gain) + price.abs());
                    let found = worth[o][d];
                    assert!(found > 0.0, "{n} {o} {d}: {gain} is worse than none");
                    assert!(
                        (found - price).abs() < near,
                        "{n} {o} {d}: {found}, {price}"
                    );
                }
            }
        }
    }

    /// Where both signs are heard alike, a gain has the one it had.
    #[test]
    fn a_gain_does_not_change_its_sign_for_nothing() {
        let mut source = Noise::new(23);
        for n in 0..10 {
            let mut scene = Scene::missing(&mut source, 4.0, 1.0, 0.07);
            // Nothing of the way there is heard, nor what others have in common with it.
            scene.reached = [1.0; PARTS];
            scene.weights = [1.0, 0.0, 0.0, 0.0];
            for row in scene.held.objects[0].wet.iter_mut().flatten() {
                row.values[BAND] = -10;
            }
            let mut filling = Filling::new(OBJECTS, 1);
            let wanted = filling.wanted(&scene.heard(), &scene.held, &scene.new, &scene.weights());
            let gain = wanted.best[0][BAND];
            assert!(gain < 0.0, "{n}: {gain}");
        }
    }
}
