//! What gains rebuild the objects from the downmix a decoder has.
//!
//! In each time slot a decoder mixes the subbands of the downmix with gains
//! that go in a line, over a frame, from those it holds to those the frame
//! carries (TS 103 190-2 §5.7.3, pseudocode 17). So the gains of a frame are
//! heard in it and in the next, where they give way to that frame's.
//!
//! An object is then close to a sum of the parameter bands of the signals, each
//! synthesised alone, with gains that move as slowly. That sum is what is
//! fitted by least squares, all bands together: fitted a band at a time in the
//! subbands, gains do not see what synthesis carries from a band to those
//! beside it, a large share of the narrow ones (docs/joc.md).
//!
//! The gains of before are given, as a decoder has them. Those of the frame
//! after are not chosen yet, and are left free: a frame is fitted for what the
//! next can still make of it.

use crate::above::{Above, NONE};
use crate::ajoc::{BAND_STARTS, BANDS, Point, SLOTS};
use crate::aspx::{Groups, Interval};
use crate::kernels::{self, COLUMNS, TOGETHER, add_rows, dots, product, times};
use crate::qmf::{self, Analysis, SUBBANDS, Slot, Synthesis};
use crate::subbands::{Bank, Subbands, taken_as};
use crate::threads::{each, each_part};
use crate::wet::Heard;
use crate::wide::in_avx2;
use std::collections::VecDeque;

/// Samples between the first that a time slot adds to in synthesis and those
/// it adds most to.
const SPREAD: usize = 288;

/// The least share of the mean energy of a band's signals that each is taken to
/// have beside its own. It decides between gains that make the same sound:
/// signals that are nearly the same share the work.
const RIDGE: f64 = 1e-4;

/// The share of the energy between two bands that gains are taken to miss by
/// where a signal has not the same in both. It decides where a band has only
/// what synthesis carries there from the next: any gains do for a tone that is
/// in both, of which the largest cancel, and the same in both is what was mixed.
const EVEN: f64 = 1e-2;

/// Energy that is none, for a band without any.
const NOTHING: f64 = 1e-18;

/// The largest gain that can be written, either way.
const LARGEST: f64 = 50.0 * 205.0 / 2048.0;

/// Rounds of [`bound`], which takes about as many as there are gains at worst, and how
/// little a gain moves when it is done.
const BOUND_ROUNDS: usize = 400;
const SETTLED: f64 = 1e-6;

/// The share of the error of a ramp under which a step is taken instead, and
/// how much less it has to be: the error of an object that is not made at all
/// is 1, if it is as loud as all of them.
const STEP_MARGIN: f64 = 0.7;
const STEP_GAIN: f64 = 0.01;

/// The share of the energy of all the objects that the least of them is taken to
/// have when its error is weighed.
const QUIET: f64 = 1e-2;

/// Slots a step takes, and slots from one that is tried to the next.
const STEP_LENGTH: usize = 2;
const STEP_EVERY: usize = 2;

/// Products of the bands of the signals with one another and with the objects,
/// over some samples.
#[derive(Clone, Debug)]
struct Products {
    /// Of the square: the bands of all the signals.
    order: usize,
    /// A square with a row for each band of each signal: its products with
    /// itself and with those after it, and nothing to go by before. None is left out,
    /// small as they are of bands far apart: where the low bands are 90 dB over
    /// the high ones, what they leak is all there is in those, and without its
    /// product with them there would be gains that make the error less than
    /// nothing.
    own: Vec<f64>,
    /// A row for each object: with each band of each signal.
    objects: Vec<f64>,
    /// Of each object. Sums of products with weights leave it out.
    energy: Vec<f64>,
}

impl Products {
    fn new(signals: usize, objects: usize) -> Self {
        let order = signals * BANDS;
        Self {
            order,
            own: vec![0.0; order * order],
            objects: vec![0.0; order * objects],
            energy: vec![0.0; objects],
        }
    }

    /// Be those of the slot of samples that starts there. Bands from this on are
    /// silent.
    fn sum(&mut self, inputs: &[Input], outputs: &[Output], at: usize, silent: usize) {
        // There is room for twice the columns in AVX2.
        let wide = in_avx2(|| self.sum_by::<{ 2 * TOGETHER }>(inputs, outputs, at, silent));
        if wide.is_none() {
            self.sum_by::<TOGETHER>(inputs, outputs, at, silent);
        }
    }

    /// [`Self::sum`], so many columns at once.
    #[inline(always)]
    fn sum_by<const N: usize>(
        &mut self,
        inputs: &[Input],
        outputs: &[Output],
        at: usize,
        silent: usize,
    ) {
        fn slot(samples: &[f32], at: usize) -> &[f32; SUBBANDS] {
            samples[at..].first_chunk().expect("a slot")
        }
        let signals = inputs.len();
        let order = signals * BANDS;
        let sound = signals * silent;
        // By band and then by signal, where they are kept by signal.
        let of = |index: usize| slot(&inputs[index % signals].bands[index / signals], at);
        for rows in [&mut self.own, &mut self.objects] {
            let rows = rows.chunks_exact_mut(order);
            rows.for_each(|row| row[sound..].fill(0.0));
        }
        for first in (0..sound).step_by(N) {
            let count = N.min(sound - first);
            // What is left is the first again, which nothing is made of.
            let mut columns = [of(first); N];
            for (n, column) in columns[..count].iter_mut().enumerate() {
                *column = of(first + n);
            }
            // Of the square a few under the diagonal too.
            for index in 0..first + count {
                let row = &mut self.own[index * order + first..][..count];
                row.copy_from_slice(&dots(of(index), columns)[..count]);
            }
            for (index, output) in outputs.iter().enumerate() {
                let row = &mut self.objects[index * order + first..][..count];
                row.copy_from_slice(&dots(slot(&output.samples, at), columns)[..count]);
            }
        }
        for (output, energy) in outputs.iter().zip(&mut self.energy) {
            let samples = slot(&output.samples, at);
            [*energy] = dots(samples, [samples]);
        }
    }

    /// Add those of signals that have these in common in a band, and nothing with
    /// another band, and of objects that are these mixes of them.
    fn add_mixes(&mut self, band: usize, signals: &Square, gains: &[Vec<f64>]) {
        let order = signals.order * BANDS;
        let first = band * signals.order;
        for row in 0..signals.order {
            let own = &mut self.own[(first + row) * order + first..][row..signals.order];
            let common = &signals.row(row)[row..];
            own.iter_mut().zip(common).for_each(|(sum, x)| *sum += x);
        }
        let rows = self.objects.chunks_exact_mut(order).zip(&mut self.energy);
        for ((row, energy), gains) in rows.zip(gains) {
            let row = &mut row[first..][..signals.order];
            for ((sum, common), gain) in row.iter_mut().zip(signals.times(gains)).zip(gains) {
                *sum += common;
                *energy += common * gain;
            }
        }
    }

    fn clear(&mut self) {
        for sums in [&mut self.own, &mut self.objects, &mut self.energy] {
            sums.fill(0.0);
        }
    }

    /// Add slots, each by a weight: the products of the signals by its square, or by
    /// what it leaves of one, and those of the objects by itself.
    fn add<'a>(&mut self, slots: impl Iterator<Item = (&'a Self, f64)> + Clone) {
        for row in 0..self.order {
            let at = row * self.order + row..(row + 1) * self.order;
            let terms = slots.clone();
            let terms = terms.map(|(slot, weight)| (weight * weight, &slot.own[at.clone()]));
            add_slots(&mut self.own[at.clone()], terms);
        }
        let rows = self.objects.chunks_exact_mut(self.order);
        for (object, row) in rows.enumerate() {
            let at = object * self.order..(object + 1) * self.order;
            let terms = slots.clone();
            add_slots(row, terms.map(|(slot, by)| (by, &slot.objects[at.clone()])));
        }
        for (slot, _) in slots {
            let energies = self.energy.iter_mut().zip(&slot.energy);
            energies.for_each(|(sum, energy)| *sum += energy);
        }
    }

    /// Add what the signals have in common in slots, each by how much of both the old
    /// gains and the new it has.
    fn add_across<'a>(&mut self, slots: impl Iterator<Item = (&'a Self, f64)> + Clone) {
        for row in 0..self.order {
            let at = row * self.order + row..(row + 1) * self.order;
            let terms = slots.clone();
            let terms = terms.map(|(slot, new)| (new * (1.0 - new), &slot.own[at.clone()]));
            add_slots(&mut self.own[at.clone()], terms);
        }
    }

    /// Be the sums there are and one slot more, by a weight as in [`Self::add`]. But
    /// for the energies.
    fn join(&mut self, sums: &Self, slot: &Self, weight: f64) {
        let join = |out: &mut [f64], sums: &[f64], slot: &[f64], weight: f64| {
            for ((out, sum), x) in out.iter_mut().zip(sums).zip(slot) {
                *out = sum + weight * x;
            }
        };
        for row in 0..self.order {
            let at = row * self.order + row..(row + 1) * self.order;
            let (sums, slot) = (&sums.own[at.clone()], &slot.own[at.clone()]);
            join(&mut self.own[at], sums, slot, weight * weight);
        }
        join(&mut self.objects, &sums.objects, &slot.objects, weight);
    }

    /// All of the square that `own` is half of.
    fn whole(&self, square: &mut Square) {
        square.values.copy_from_slice(&self.own);
        square.mirror();
    }
}

/// Add rows of slots, each by its weight, but for those of none.
fn add_slots<'a>(sums: &mut [f64], slots: impl Iterator<Item = (f64, &'a [f64])>) {
    let mut terms = [(0.0, &[][..]); SLOTS];
    let mut count = 0;
    for slot in slots.filter(|(weight, _)| *weight != 0.0) {
        terms[count] = slot;
        count += 1;
    }
    add_rows(sums, &terms[..count]);
}

/// A symmetric matrix.
#[derive(Clone, Debug)]
pub(crate) struct Square {
    order: usize,
    values: Vec<f64>,
}

impl Square {
    /// Of these values, row by row.
    #[cfg(test)]
    pub fn of(order: usize, values: Vec<f64>) -> Self {
        Self { order, values }
    }

    pub fn new(order: usize) -> Self {
        Self {
            order,
            values: vec![0.0; order * order],
        }
    }

    /// Have under the diagonal what is over it.
    fn mirror(&mut self) {
        for row in 0..self.order {
            for column in 0..row {
                self.values[row * self.order + column] = self.values[column * self.order + row];
            }
        }
    }

    /// Have what `of` says of each two.
    pub fn fill(&mut self, of: impl Fn(usize, usize) -> f64) {
        for row in 0..self.order {
            for column in row..self.order {
                let value = of(row, column);
                self.values[row * self.order + column] = value;
                self.values[column * self.order + row] = value;
            }
        }
    }

    /// Add something to the product of each with itself.
    pub fn add_to_each(&mut self, value: f64) {
        let own = self.values.iter_mut().step_by(self.order + 1);
        own.for_each(|own| *own += value);
    }

    fn copy(&mut self, other: &Self) {
        self.values.copy_from_slice(&other.values);
    }

    pub fn row(&self, row: usize) -> &[f64] {
        &self.values[row * self.order..][..self.order]
    }

    pub fn times<'a>(&'a self, vector: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
        let rows = self.values.chunks_exact(self.order);
        rows.map(|row| product(row, vector))
    }

    /// Add [`RIDGE`] to each band, and [`EVEN`] between each two, over the diagonal.
    /// `own` is room for a row.
    fn ridge(&mut self, signals: usize, own: &mut [f64]) {
        let order = self.order;
        let means: [f64; BANDS] = std::array::from_fn(|band| {
            let rows = band * signals..(band + 1) * signals;
            let sum: f64 = rows.map(|row| self.values[row * (order + 1)]).sum();
            sum.max(0.0) / signals as f64
        });
        for row in 0..order {
            self.values[row * (order + 1)] += RIDGE * means[row / signals] + NOTHING;
        }
        // By the signal's own energy: next to louder ones, a quiet signal can
        // have one object in a band and another in the next.
        for (row, own) in own.iter_mut().enumerate() {
            *own = self.values[row * (order + 1)].max(0.0);
        }
        for row in 0..order - signals {
            let next = row + signals;
            let even = EVEN * (own[row] * own[next]).sqrt();
            self.values[row * (order + 1)] += even;
            self.values[next * (order + 1)] += even;
            self.values[row * order + next] -= even;
        }
    }

    /// Make it its [`Factor`]. What is under the diagonal is not looked at.
    /// Something in proportion has to be on the diagonal first, by [`Self::ridge`] or
    /// [`Self::add_to_each`]: the products of signals that are the same have no inverse.
    pub fn factor(&mut self) -> Factor<'_> {
        kernels::factor(&mut self.values, self.order, NOTHING);
        Factor {
            order: self.order,
            values: &self.values,
        }
    }
}

/// The upper triangle whose mirror times it is a matrix (Cholesky). What is under the
/// diagonal is no part of it.
pub(crate) struct Factor<'a> {
    order: usize,
    values: &'a [f64],
}

impl Factor<'_> {
    /// Half of the way to a solution: the products of two such halves are those of
    /// one side with the solution of the other.
    pub fn half(&self, vector: &mut [f64]) {
        self.halves(vector.as_chunks_mut::<1>().0);
    }

    /// The rest of the way.
    pub fn other_half(&self, vector: &mut [f64]) {
        self.other_halves(vector.as_chunks_mut::<1>().0);
    }

    fn halves<const N: usize>(&self, columns: &mut [[f64; N]]) {
        kernels::half(self.values, self.order, columns);
    }

    fn other_halves<const N: usize>(&self, columns: &mut [[f64; N]]) {
        kernels::other_half(self.values, self.order, columns);
    }
}

/// Rows as columns side by side, so many in a panel and nothing in those that are left.
#[derive(Clone, Debug)]
struct Panels {
    order: usize,
    columns: Vec<[f64; COLUMNS]>,
}

impl Panels {
    fn new(order: usize, rows: usize) -> Self {
        Self {
            order,
            columns: vec![[0.0; COLUMNS]; order * rows.div_ceil(COLUMNS)],
        }
    }

    fn take<'a>(&mut self, rows: impl Iterator<Item = &'a [f64]>) {
        for (index, row) in rows.enumerate() {
            let panel = &mut self.columns[index / COLUMNS * self.order..][..self.order];
            let to = panel.iter_mut().map(|to| &mut to[index % COLUMNS]);
            to.zip(row).for_each(|(to, x)| *to = *x);
        }
    }

    /// The row that was taken there, as it is now.
    fn row(&self, index: usize) -> impl Iterator<Item = &f64> {
        let panel = &self.columns[index / COLUMNS * self.order..][..self.order];
        panel.iter().map(move |x| &x[index % COLUMNS])
    }

    /// Do with each panel.
    fn each(&mut self, work: impl Fn(&mut [[f64; COLUMNS]]) + Sync) {
        each_part(&mut self.columns, self.order, |_, panel| work(panel));
    }
}

/// The gains wanted of a frame, and what it costs to miss them. Gains are by
/// band, and in a band by signal.
#[derive(Clone, Debug)]
pub(crate) struct Problem {
    pub signals: usize,
    pub point: Point,
    /// The error of gains `g` from the best ones `b` is `(g − b)ᵀ·own·(g − b)`,
    /// for every object.
    pub own: Square,
    pub best: Vec<Vec<f64>>,
}

/// Sums a downmix and its objects slot by slot, and gives the best gains of a
/// frame once the frame after it is there.
#[derive(Clone, Debug)]
pub(crate) struct Estimator {
    signals: usize,
    objects: usize,
    inputs: Vec<Input>,
    outputs: Vec<Output>,
    /// Samples to leave out at the start.
    late: usize,
    /// If they are wanted, what the subbands of all have in common in each slot,
    /// from the start of the oldest frame on.
    subbands: Option<Subbands>,
    /// With a crossover: what the fit goes by over it.
    above: Option<Above>,
    /// How many of the products have what is over the crossover too.
    whole: usize,
    /// The slots last taken: by slot, those of each signal and then each object.
    taken: Vec<Slot>,
    /// The products of each slot, from the start of the oldest frame on.
    slots: VecDeque<Products>,
    /// Those of frames done with, to use again.
    spare: Vec<Products>,
    room: Room,
}

/// A signal on its way through the filter banks.
#[derive(Clone, Debug)]
struct Input {
    analysis: Analysis,
    /// Of each band, and what comes out: from the first sample that is not in a
    /// product.
    synthesis: Vec<Synthesis>,
    bands: Vec<Vec<f32>>,
    /// The slots last taken.
    slots: Vec<Slot>,
}

impl Input {
    /// Take the next samples. Nothing is synthesised from the crossover on.
    fn take(&mut self, pcm: &[f32], crossover: usize) {
        self.slots.clear();
        for pcm in pcm.as_chunks::<SUBBANDS>().0 {
            let slot = self.analysis.slot(pcm);
            let parts = self.synthesis.iter_mut().zip(&mut self.bands);
            for ((synthesis, out), range) in parts.zip(BAND_STARTS.windows(2)) {
                let range = range[0].min(crossover)..range[1].min(crossover);
                match range.is_empty() {
                    true => out.extend([0.0; SUBBANDS]),
                    false => out.extend(synthesis.part(&slot, range)),
                }
            }
            self.slots.push(slot);
        }
    }
}

/// An object, as late as the signals are when they come out.
#[derive(Clone, Debug)]
struct Output {
    /// If its subbands are wanted.
    bank: Option<Bank>,
    /// For what of it is under a crossover, if there is one.
    synthesis: Option<Synthesis>,
    /// From the first sample that is not in a product.
    samples: Vec<f32>,
    slots: Vec<Slot>,
}

impl Output {
    fn take(&mut self, pcm: &[f32], crossover: usize) {
        self.slots.clear();
        if let Some(bank) = &mut self.bank {
            let slots = pcm.as_chunks::<SUBBANDS>().0.iter();
            let slots = slots.map(|pcm| bank.slot(&pcm.map(taken_as)));
            self.slots.extend(slots);
        }
        match &mut self.synthesis {
            Some(synthesis) => {
                for slot in &self.slots {
                    self.samples.extend(synthesis.part(slot, 0..crossover));
                }
            }
            None => self.samples.extend(pcm.iter().copied().map(taken_as)),
        }
    }
}

/// What a frame is fitted in, kept from one to the next.
#[derive(Clone, Debug)]
struct Room {
    after: After,
    /// The best fit yet.
    best: Fit,
    /// The ramp, and what a frame is told of the next with.
    ramp: Trial,
    /// The products of the frame after by its ramp, which are those of the ramp once
    /// it is the oldest one: whether they are there for that, or will be.
    next: Mixed,
    known: bool,
    told: bool,
    /// Of the slots before a step and of those after it, and a step from each of
    /// [`starts`].
    sides: Mixed,
    steps: Vec<Trial>,
}

/// A point that is tried, beside others.
#[derive(Clone, Debug)]
struct Trial {
    fit: Fit,
    /// The products of the point.
    mixed: Mixed,
    across: Square,
    old: Square,
    ridged: Square,
    row: Vec<f64>,
    /// What is solved for of each object.
    solved: Panels,
}

impl Estimator {
    /// `wet`: whether [`Self::problem`] gives covariances. `groups`: those of what
    /// is over a crossover, if there is one.
    pub fn new(signals: usize, objects: usize, wet: bool, groups: Option<&Groups>) -> Self {
        // Objects that go through filter banks are late by those.
        let late = if groups.is_some() { 0 } else { qmf::DELAY };
        let input = Input {
            analysis: Analysis::default(),
            synthesis: vec![Synthesis::default(); BANDS],
            bands: vec![Vec::new(); BANDS],
            slots: Vec::new(),
        };
        let output = Output {
            bank: (wet || groups.is_some()).then(Bank::new),
            synthesis: groups.map(|_| Synthesis::default()),
            samples: vec![0.0; late],
            slots: Vec::new(),
        };
        Self {
            subbands: wet.then(|| Subbands::new(signals, objects, groups.map(Groups::crossover))),
            above: groups.map(|groups| Above::new(signals, objects, wet, groups)),
            whole: 0,
            taken: Vec::new(),
            signals,
            objects,
            inputs: vec![input; signals],
            outputs: vec![output; objects],
            late: SPREAD,
            slots: VecDeque::new(),
            spare: Vec::new(),
            room: Room::new(signals, objects),
        }
    }

    /// Take what the next frame says of each signal over the crossover, before its
    /// samples. After the last that is said there is nothing over it.
    ///
    /// # Panics
    /// If there is none, or if a frame has been made without it.
    pub fn say<'a>(&mut self, intervals: impl Iterator<Item = &'a Interval>) {
        let above = self.above.as_mut().expect("a crossover");
        above.say(intervals);
    }

    /// Take the next samples of every signal and of every object, whole slots,
    /// from the start of a frame of matrices on. With a crossover `over` is what
    /// was over it of each signal, and nothing without.
    ///
    /// # Panics
    /// Before anything is taken, if there are others or if they are not: what is
    /// over in one would put all that follows out of step.
    pub fn push(&mut self, signals: &[&[f32]], over: &[&[f32]], objects: &[&[f32]]) {
        let counts = (signals.len(), objects.len());
        assert_eq!(counts, (self.signals, self.objects), "signals and objects");
        let wanted = if self.above.is_some() {
            signals.len()
        } else {
            0
        };
        assert_eq!(over.len(), wanted, "what is over a crossover");
        let length = signals[0].len();
        assert!(length.is_multiple_of(SUBBANDS), "{length} samples");
        let mut all = signals.iter().chain(over).chain(objects);
        assert!(all.all(|pcm| pcm.len() == length), "as many of each");
        self.push_objects(objects);
        self.push_signals(signals, over);
    }

    /// The first subband that is not coded.
    fn crossover(&self) -> usize {
        self.above.as_ref().map_or(SUBBANDS, Above::crossover)
    }

    /// The part of [`Self::push`] that is of the objects, which does not wait for
    /// the signals as a decoder has them. It has to come first, and to be of as many
    /// samples.
    pub fn push_objects(&mut self, objects: &[&[f32]]) {
        let crossover = self.crossover();
        each(&mut self.outputs, |index, output| {
            output.take(objects[index], crossover)
        });
    }

    /// The rest of [`Self::push`].
    pub fn push_signals(&mut self, signals: &[&[f32]], over: &[&[f32]]) {
        let length = signals[0].len();
        if length == 0 {
            return;
        }
        let crossover = self.crossover();
        each(&mut self.inputs, |index, input| {
            input.take(signals[index], crossover)
        });
        if let Some(above) = &mut self.above {
            above.take(
                |signal| &self.inputs[signal].slots,
                over,
                |object| &self.outputs[object].slots,
            );
        } else if let Some(subbands) = &mut self.subbands {
            let all = self.signals + self.objects;
            self.taken.resize(length / SUBBANDS * all, NONE);
            let signals = self.inputs.iter().map(|input| &input.slots);
            let objects = self.outputs.iter().map(|output| &output.slots);
            for (index, slots) in signals.chain(objects).enumerate() {
                let taken = self.taken[index..].iter_mut().step_by(all);
                taken.zip(slots).for_each(|(taken, slot)| *taken = *slot);
            }
            subbands.push(self.signals, &self.taken);
        }
        self.sum_all();
        self.make_above();
    }

    /// The products of all the slots of samples that are there.
    fn sum_all(&mut self) {
        let there = self.inputs[0].bands[0].len();
        if there < self.late + SUBBANDS {
            return;
        }
        let first = std::mem::take(&mut self.late);
        let slots = (there - first) / SUBBANDS;
        let had = self.slots.len();
        for _ in 0..slots {
            let spare = self.spare.pop();
            self.slots
                .push_back(spare.unwrap_or_else(|| Products::new(self.signals, self.objects)));
        }
        let (inputs, outputs) = (&self.inputs, &self.outputs);
        let crossover = self.above.as_ref().map_or(SUBBANDS, Above::crossover);
        let silent = BAND_STARTS.partition_point(|&start| start < crossover);
        let silent = silent.min(BANDS);
        each(
            &mut self.slots.make_contiguous()[had..],
            |slot, products| products.sum(inputs, outputs, first + slot * SUBBANDS, silent),
        );
        let bands = self.inputs.iter_mut().flat_map(|input| &mut input.bands);
        let targets = self.outputs.iter_mut().map(|output| &mut output.samples);
        for samples in bands.chain(targets) {
            samples.drain(..first + slots * SUBBANDS);
        }
    }

    /// Add what is over a crossover to the products of the frames it is there of.
    /// Those are summed by then: a decoder is later than the filter banks.
    fn make_above(&mut self) {
        let Some(above) = &mut self.above else {
            return;
        };
        while above.make() {
            let slots = &mut self.slots.make_contiguous()[self.whole..][..SLOTS];
            above.products(&BAND_STARTS, slots, |slot, band, signals, gains| {
                slot.add_mixes(band, signals, gains);
            });
            self.whole += SLOTS;
            if let Some(subbands) = &mut self.subbands {
                let all = self.signals + self.objects;
                self.taken.resize(SLOTS * all, NONE);
                for (index, slots) in above.made().enumerate() {
                    let taken = self.taken[index..].iter_mut().step_by(all);
                    taken.zip(slots).for_each(|(taken, slot)| *taken = *slot);
                }
                subbands.push(self.signals, &self.taken);
            }
            above.advance();
        }
    }

    /// Whether [`Self::problem`] has what it needs.
    pub fn ready(&self) -> bool {
        let whole = self.above.is_none() || self.whole >= 2 * SLOTS;
        whole && self.slots.len() >= 2 * SLOTS
    }

    /// What the oldest frame wants, from the gains a decoder has before it, and if
    /// they are kept, what the signals and objects have in common where its gains
    /// are heard: each slot by how much of them it has.
    pub fn problem(&mut self, held: &[Vec<f64>]) -> (&Problem, Option<&Heard>) {
        assert!(self.ready(), "two whole frames");
        let problem = self.room.problem(&self.slots, held);
        let covariances = self
            .subbands
            .as_mut()
            .map(|subbands| subbands.hear(problem.point));
        (problem, covariances)
    }

    /// Drop the oldest frame.
    ///
    /// # Panics
    /// If it is not [`Self::ready`]: the rest of a frame that is not all there
    /// would be taken for another.
    pub fn advance(&mut self) {
        assert!(self.ready(), "two whole frames");
        self.spare.extend(self.slots.drain(..SLOTS));
        self.whole = self.whole.saturating_sub(SLOTS);
        self.room.advance();
        if let Some(subbands) = &mut self.subbands {
            subbands.advance();
        }
    }
}

/// The slots that a step is tried at.
fn starts() -> impl DoubleEndedIterator<Item = usize> + ExactSizeIterator {
    (STEP_EVERY..SLOTS - STEP_LENGTH).step_by(STEP_EVERY)
}

impl Room {
    fn new(signals: usize, objects: usize) -> Self {
        let square = Square::new(signals * BANDS);
        let mixed = Mixed::new(signals, objects);
        let gains = vec![vec![0.0; signals * BANDS]; objects];
        let fit = Fit {
            problem: Problem {
                signals,
                point: Point::RAMP,
                own: square.clone(),
                best: gains.clone(),
            },
            objects: vec![
                ObjectFit {
                    wanted: vec![0.0; signals * BANDS],
                    error: ErrorOf {
                        silent: 0.0,
                        scale: 1.0,
                    },
                };
                objects
            ],
            error: 0.0,
        };
        let trial = Trial {
            fit: fit.clone(),
            mixed,
            across: square.clone(),
            old: square.clone(),
            ridged: square.clone(),
            row: vec![0.0; signals * BANDS],
            solved: Panels::new(signals * BANDS, objects),
        };
        Self {
            after: After {
                own: square,
                wanted: gains,
                left: vec![0.0; objects],
                energy: vec![0.0; objects],
                across: Panels::new(signals * BANDS, signals * BANDS),
            },
            best: fit,
            next: trial.mixed.clone(),
            known: false,
            told: false,
            sides: trial.mixed.clone(),
            steps: vec![trial.clone(); starts().len()],
            ramp: trial,
        }
    }

    /// [`Estimator::problem`], of the slots of two frames.
    fn problem(&mut self, slots: &VecDeque<Products>, held: &[Vec<f64>]) -> &Problem {
        match std::mem::take(&mut self.known) {
            true => std::mem::swap(&mut self.ramp.mixed, &mut self.next),
            false => self.ramp.mixed.take(slots.range(..SLOTS)),
        }
        self.fit_after(slots.range(SLOTS..2 * SLOTS));
        let Self {
            after, best, ramp, ..
        } = self;
        ramp.fit(after, held, Point::RAMP, f64::INFINITY);
        ramp.bound();
        std::mem::swap(best, &mut ramp.fit);
        // Where an object starts or stops, the gains may be right from some
        // slot on that are wrong on the way there.
        if self.best.error > STEP_GAIN {
            self.steps(slots, held);
        }
        &self.best.problem
    }

    /// Go on to the next frame.
    fn advance(&mut self) {
        self.known = std::mem::take(&mut self.told);
    }

    /// Try the points that are steps. Slots are only ever added: a loud one
    /// taken out again would leave its rounding, and that is no product of
    /// anything where the rest is silent.
    fn steps(&mut self, slots: &VecDeque<Products>, held: &[Vec<f64>]) {
        let before = self.best.error;
        let least = (STEP_MARGIN * before).min(before - STEP_GAIN);
        let point = |start: usize| Point {
            start,
            length: STEP_LENGTH,
        };
        // The one slot that is on the way, and how far.
        const { assert!(STEP_LENGTH == 2) };
        let between = |start: usize| (&slots[start + 1], point(start).reached(start + 1));
        // Those from the end of each step on, from the last to the first.
        let Mixed { old, new, .. } = &mut self.sides;
        new.clear();
        let mut from = SLOTS;
        for (start, trial) in starts().zip(&mut self.steps).rev() {
            let behind = slots.range(start + STEP_LENGTH..from).rev();
            new.add(behind.map(|slot| (slot, 1.0)));
            from = start + STEP_LENGTH;
            let (slot, reached) = between(start);
            trial.mixed.new.join(new, slot, reached);
            trial.mixed.energy.copy_from_slice(&new.energy);
        }
        old.clear();
        let mut to = 0;
        for (start, trial) in starts().zip(&mut self.steps) {
            old.add(slots.range(to..=start).map(|slot| (slot, 1.0)));
            to = start + 1;
            let (slot, reached) = between(start);
            trial.mixed.old.join(old, slot, 1.0 - reached);
            let energies = old.energy.iter().zip(&slot.energy);
            for (sum, (ahead, energy)) in trial.mixed.energy.iter_mut().zip(energies) {
                *sum = *sum + ahead + energy;
            }
        }
        let after = &self.after;
        each(&mut self.steps, |step, trial| {
            let start = starts().nth(step).expect("a trial for each");
            let (slot, reached) = between(start);
            trial.mixed.across.clear();
            trial
                .mixed
                .across
                .add_across(std::iter::once((slot, reached)));
            trial.fit(after, held, point(start), least.min(before));
            // With bounds the error is no less.
            if trial.fit.error < least.min(before) {
                trial.bound();
            }
        });
        for trial in &mut self.steps {
            let least = least.min(self.best.error);
            if trial.fit.error < least {
                std::mem::swap(&mut self.best, &mut trial.fit);
            }
        }
    }

    /// What the frame after the oldest one says of its gains, whatever the
    /// gains of its own: those that go best with them.
    fn fit_after<'a>(&mut self, slots: impl Iterator<Item = &'a Products> + Clone) {
        let After {
            own,
            wanted,
            left,
            energy,
            across: panels,
        } = &mut self.after;
        let mixed = &mut self.next;
        mixed.take(slots);
        self.told = true;
        let Trial {
            across,
            ridged,
            row: half,
            solved,
            ..
        } = &mut self.ramp;
        ridged.values.copy_from_slice(&mixed.new.own);
        ridged.ridge(self.best.problem.signals, half);
        let next = ridged.factor();
        let order = across.order;
        // It is symmetric: its rows are its columns.
        mixed.across.whole(across);
        panels.take(across.values.chunks_exact(order));
        panels.each(|panel| next.halves(panel));
        each_part(&mut across.values, order, |index, row| {
            row.iter_mut()
                .zip(panels.row(index))
                .for_each(|(to, x)| *to = *x);
        });
        own.values.copy_from_slice(&mixed.old.own);
        each_part(&mut own.values, order, |row, own| {
            let rows = &across.values[row * order..];
            times(rows, across.row(row), |n, sum| own[row + n] -= sum);
        });
        solved.take(mixed.new.objects.chunks_exact(order));
        solved.each(|panel| next.halves(panel));
        let olds = mixed.old.objects.chunks_exact(order);
        let out = wanted.iter_mut().zip(left).zip(olds.zip(&mixed.energy));
        for (object, ((wanted, left), (old, energy))) in out.enumerate() {
            half.iter_mut()
                .zip(solved.row(object))
                .for_each(|(to, x)| *to = *x);
            times(&across.values, half, |at, sum| wanted[at] = old[at] - sum);
            *left = energy - product(half, half);
        }
        energy.copy_from_slice(&mixed.energy);
    }
}

/// The share of what an error is made of by which it is taken to be off where it is
/// told of half the way to the gains: more than any rounding there is, by the ridge.
const HALFWAY: f64 = 1e-6;

impl Trial {
    /// Keep the gains found to those that can be written, and have all of what they are
    /// told by.
    fn bound(&mut self) {
        self.fit.problem.own.mirror();
        let room = (&mut self.across, &mut self.row[..]);
        self.fit.bound(&mut self.ridged, room);
    }

    /// The best gains with a data point, and its products in `mixed`: of `own` what is
    /// over the diagonal. Where the error is more than `most` for sure it is given as no
    /// end of it, and the gains are not to be used.
    fn fit(&mut self, after: &After, held: &[Vec<f64>], point: Point, most: f64) {
        let mixed = &self.mixed;
        let Fit {
            problem,
            objects,
            error,
        } = &mut self.fit;
        problem.point = point;
        let own = &mut problem.own;
        for row in 0..own.order {
            let at = row * own.order + row..(row + 1) * own.order;
            let sums = mixed.new.own[at.clone()]
                .iter()
                .zip(&after.own.values[at.clone()]);
            let out = own.values[at.clone()]
                .iter_mut()
                .zip(&mut self.ridged.values[at]);
            for ((own, ridged), (now, after)) in out.zip(sums) {
                *own = now + after;
                *ridged = *own;
            }
        }
        self.ridged.ridge(problem.signals, &mut self.row);
        let factor = self.ridged.factor();
        mixed.across.whole(&mut self.across);
        mixed.old.whole(&mut self.old);
        let all: f64 = mixed
            .energy
            .iter()
            .zip(&after.energy)
            .map(|(a, b)| a + b)
            .sum();
        let order = own.order;
        let (across, old) = (&self.across, &self.old);
        each(objects, |object, fit| {
            let range = object * order..(object + 1) * order;
            let new = &mixed.new.objects[range.clone()];
            let with_old = &mixed.old.objects[range];
            let held = &held[object];
            let sides = new.iter().zip(&after.wanted[object]);
            let (wanted, mut kept) = (&mut fit.wanted, 0.0);
            wanted
                .iter_mut()
                .zip(sides)
                .for_each(|(side, (now, after))| *side = now + after);
            times(&across.values, held, |at, sum| wanted[at] -= sum);
            times(&old.values, held, |at, sum| kept += sum * held[at]);
            let energy = mixed.energy[object] + after.energy[object];
            fit.error = ErrorOf {
                silent: mixed.energy[object] - 2.0 * product(with_old, held)
                    + kept
                    + after.left[object],
                // Between its own energy, which would make an object nobody
                // hears count as much as any, and that of all. What is left of
                // one that has stopped is heard beside the others.
                scale: ((energy + QUIET * all) * all).sqrt() + NOTHING,
            };
        });
        self.solved.take(objects.iter().map(|fit| &fit.wanted[..]));
        self.solved.each(|panel| factor.halves(panel));
        if most < f64::INFINITY {
            let (mut sum, mut off) = (0.0, 0.0);
            for (object, fit) in objects.iter().enumerate() {
                let less: f64 = self.solved.row(object).map(|x| x * x).sum();
                sum += fit.error.share(less);
                off += (fit.error.silent.abs() + less) / fit.error.scale;
            }
            if sum - HALFWAY * off > most {
                *error = f64::INFINITY;
                return;
            }
        }
        self.solved.each(|panel| factor.other_halves(panel));
        *error = 0.0;
        for (object, (fit, gains)) in objects.iter_mut().zip(&mut problem.best).enumerate() {
            let solved = gains.iter_mut().zip(self.solved.row(object));
            solved.for_each(|(gain, x)| *gain = *x);
            *error += fit.error.share(product(&fit.wanted, gains));
        }
    }
}

/// The products of a frame by what the gains do in it: with those before it,
/// with its own, and with one and the other.
#[derive(Clone, Debug)]
struct Mixed {
    old: Products,
    new: Products,
    across: Products,
    /// The energy of each object, however it is mixed.
    energy: Vec<f64>,
}

impl Mixed {
    fn new(signals: usize, objects: usize) -> Self {
        let none = Products::new(signals, objects);
        Self {
            old: none.clone(),
            new: none.clone(),
            across: none,
            energy: vec![0.0; objects],
        }
    }

    /// Be those of the slots of a frame whose gains go from the old to the new in all
    /// of it.
    fn take<'a>(&mut self, slots: impl Iterator<Item = &'a Products> + Clone) {
        let slots = slots.enumerate();
        let new = slots.map(|(slot, products)| (products, Point::RAMP.reached(slot)));
        let old = new.clone().map(|(slot, reached)| (slot, 1.0 - reached));
        for products in [&mut self.old, &mut self.new, &mut self.across] {
            products.clear();
        }
        self.old.add(old);
        self.new.add(new.clone());
        self.across.add_across(new);
        self.energy.copy_from_slice(&self.new.energy);
    }
}

/// What the frame after says of the gains of the one that is fitted: as
/// [`Fit`].
#[derive(Clone, Debug)]
struct After {
    own: Square,
    wanted: Vec<Vec<f64>>,
    /// The error of each object if its gains are nothing.
    left: Vec<f64>,
    energy: Vec<f64>,
    /// Room for what the gains of both have in common.
    across: Panels,
}

#[derive(Clone, Debug)]
struct Fit {
    problem: Problem,
    objects: Vec<ObjectFit>,
    /// Of all the objects, each against how loud it is.
    error: f64,
}

#[derive(Clone, Debug)]
struct ObjectFit {
    /// `own` times the best gains but for the ridge.
    wanted: Vec<f64>,
    error: ErrorOf,
}

/// What the error of an object is made of, beside its gains.
#[derive(Clone, Debug)]
struct ErrorOf {
    /// It, with gains of nothing.
    silent: f64,
    scale: f64,
}

impl ErrorOf {
    /// With gains that make it that much less. What is not a number is no fit.
    fn share(&self, less: f64) -> f64 {
        let error = (self.silent - less) / self.scale;
        if error.is_finite() {
            error.max(0.0)
        } else {
            f64::INFINITY
        }
    }
}

impl Fit {
    /// Keep the gains to those that can be written, and give the error these
    /// have: a point can be the best for gains no stream has. The ridge is in it, as
    /// in the error of gains that are not kept to anything: these are then of the least
    /// there is. `ridged` and the rest are room.
    fn bound(&mut self, ridged: &mut Square, (room, row): (&mut Square, &mut [f64])) {
        let Problem {
            signals, own, best, ..
        } = &mut self.problem;
        let fits = |gains: &Vec<f64>| gains.iter().all(|gain| gain.abs() <= LARGEST);
        if best.iter().all(fits) {
            return;
        }
        ridged.copy(own);
        ridged.ridge(*signals, row);
        ridged.mirror();
        self.error = 0.0;
        for (gains, object) in best.iter_mut().zip(&self.objects) {
            if !fits(gains) {
                bound(ridged, &object.wanted, gains, room, row);
            }
            let own: f64 = ridged.times(gains).zip(&*gains).map(|(a, b)| a * b).sum();
            let less = 2.0 * product(&object.wanted, gains) - own;
            self.error += object.error.share(less);
        }
    }
}

/// The best gains that can be written: the least of the error with each gain
/// kept within [`LARGEST`], and all of them numbers. `own` has something on its diagonal
/// ([`Square::ridge`]), and `room` and `way` are room.
///
/// It goes down with all that are at no limit together, until none gets to one, and then
/// with one gain at a time, which takes those off a limit that are better so. One at a
/// time alone hardly gets on between signals that are nearly the same.
fn bound(own: &Square, wanted: &[f64], gains: &mut [f64], room: &mut Square, way: &mut [f64]) {
    // Rounding can leave next to silence what has no solution.
    let within = |gain: f64| match gain.is_nan() {
        true => 0.0,
        false => gain.clamp(-LARGEST, LARGEST),
    };
    let slope = |at: usize, gains: &[f64]| product(own.row(at), gains) - wanted[at];
    let kept = |gain: f64| gain.abs() > LARGEST - SETTLED;
    gains.iter_mut().for_each(|gain| *gain = within(*gain));
    for _ in 0..BOUND_ROUNDS {
        room.copy(own);
        for (at, way) in way.iter_mut().enumerate() {
            *way = -slope(at, gains);
            if kept(gains[at]) {
                *way = 0.0;
                for other in (0..gains.len()).filter(|&other| other != at) {
                    room.values[at * own.order + other] = 0.0;
                    room.values[other * own.order + at] = 0.0;
                }
            }
        }
        let factor = room.factor();
        factor.half(way);
        factor.other_half(way);
        // Each up to its limit, if the error is less for it. If not, all as far as the
        // first gets to one, where it is for sure.
        let step = &mut room.values[..gains.len()];
        let mut first = 1f64;
        for (step, (gain, way)) in step.iter_mut().zip(gains.iter().zip(&*way)) {
            *step = within(gain + way) - gain;
            if (gain + way).abs() > LARGEST {
                first = first.min(*step / way);
            }
        }
        let change = step.iter().enumerate();
        let change =
            change.map(|(at, x)| x * (product(own.row(at), step) + 2.0 * slope(at, gains)));
        if first == 1.0 || change.sum::<f64>() >= 0.0 {
            step.iter_mut()
                .zip(&*way)
                .for_each(|(step, way)| *step = first * way);
        }
        let steps = gains.iter_mut().zip(&*step);
        steps.for_each(|(gain, step)| *gain = within(*gain + step));
        if first < 1.0 {
            continue;
        }
        let mut moved = 0f64;
        for at in 0..gains.len() {
            let gain = within(gains[at] - slope(at, gains) / own.row(at)[at]);
            moved = moved.max((gain - gains[at]).abs());
            gains[at] = gain;
        }
        if moved < SETTLED {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::INPUT_LIMIT;
    use crate::ajoc::Quantiser;
    use crate::aspx::{Envelope, Floor, Framing};
    use crate::extender::{self, Extender};
    use crate::extension::Extension;
    use crate::testing::Noise;

    /// Of an object that is a mix, that mix leaves nothing out, silence all of it,
    /// and other gains the energy of what they make differently.
    #[test]
    fn the_error_of_a_mix_is_what_it_makes_differently() {
        let (signals, band) = (2, 11);
        let mut common = Square::new(signals);
        common.fill(|a, b| [[2.0, 0.5], [0.5, 1.0]][a][b]);
        let mix = vec![0.8, -0.6];
        let mut products = Products::new(signals, 1);
        products.add_mixes(band, &common, std::slice::from_ref(&mix));
        let mut own = Square::new(signals * BANDS);
        products.whole(&mut own);
        let error = |gains: [f64; 2]| {
            let mut all = vec![0.0; signals * BANDS];
            all[band * signals..][..signals].copy_from_slice(&gains);
            let made = own.times(&all).zip(&all).map(|(a, b)| a * b).sum::<f64>();
            let both = products.objects.iter().zip(&all).map(|(a, b)| a * b);
            products.energy[0] - 2.0 * both.sum::<f64>() + made
        };
        let energy = |[a, b]: [f64; 2]| 2.0 * a * a + a * b + b * b;
        for gains in [[0.8, -0.6], [0.0, 0.0], [0.8, 0.6], [0.3, 0.0]] {
            let wanted = energy([gains[0] - 0.8, gains[1] + 0.6]);
            assert!((error(gains) - wanted).abs() < 1e-12, "{gains:?}");
        }
    }

    /// A sound of one band of which the next has a hundredth, by synthesis: any
    /// gains with the right sum make it, and the same in both are taken.
    #[test]
    fn a_sound_that_leaks_into_the_next_band_has_one_gain() {
        let mut sound = [0.0; BANDS];
        (sound[4], sound[5]) = (1.0, 0.01);
        let values = sound.iter().flat_map(|a| sound.map(|b| a * b)).collect();
        let mut own = Square {
            order: BANDS,
            values,
        };
        let mut gains: Vec<f64> = own.times(&[0.7; BANDS]).collect();
        own.ridge(1, &mut [0.0; BANDS]);
        let factor = own.factor();
        factor.half(&mut gains);
        factor.other_half(&mut gains);
        for band in [4, 5] {
            assert!((gains[band] - 0.7).abs() < 0.02, "{gains:?}");
        }
    }

    /// Bounded gains are the best there are: of each the error goes down only past a
    /// limit, where it is, and there is one such place. Also between signals that are
    /// nearly the same, where one gain at a time hardly gets on.
    #[test]
    fn no_gains_within_bounds_are_better() {
        let mut noise = Noise::new(31);
        let (mut free, mut kept) = (0, 0);
        for n in 0..200 {
            let order = [3, 9, 24, 60][n % 4];
            // What each has in common with the others, and of its own.
            let shared: Vec<f64> = (0..order + 4).map(|_| noise.next()).collect();
            let apart = [1.0, 0.1, 0.01][n % 3];
            let sounds: Vec<Vec<f64>> = (0..order)
                .map(|_| shared.iter().map(|x| x + apart * noise.next()).collect())
                .collect();
            let object: Vec<f64> = shared.iter().map(|_| 3.0 * noise.next()).collect();
            let mut own = Square::new(order);
            own.fill(|a, b| product(&sounds[a], &sounds[b]));
            own.add_to_each(1e-4 * own.row(0)[0]);
            let wanted: Vec<f64> = sounds.iter().map(|x| product(x, &object)).collect();
            let mut gains = vec![0.0; order];
            let (mut room, mut way) = (Square::new(order), vec![0.0; order]);
            bound(&own, &wanted, &mut gains, &mut room, &mut way);
            for (at, &gain) in gains.iter().enumerate() {
                let slope = product(own.row(at), &gains) - wanted[at];
                let near = 1e-5 * own.row(at)[at];
                if gain.abs() < LARGEST - SETTLED {
                    assert!(slope.abs() < near, "{n} {at}: {slope} at {gain}");
                    free += 1;
                } else {
                    assert!(slope * gain.signum() < near, "{n} {at}: {slope} at {gain}");
                    kept += 1;
                }
            }
        }
        assert!(free > 1000 && kept > 1000, "{free}, {kept}");
    }

    /// A quiet sound in three signals, of which two share a louder one.
    #[test]
    fn a_quiet_sound_is_made_of_all_the_signals_it_is_in() {
        // Of two sounds that have nothing in common and are as loud.
        let signals = [[1.0, 0.0], [1.0, 0.08], [0.0, 0.12]];
        let mut own = Square::new(3);
        own.fill(|a, b| product(&signals[a], &signals[b]));
        own.add_to_each(1e-4);
        let (mut gains, wanted) = (vec![0.0; 3], signals.map(|[_, x]| x));
        bound(
            &own,
            &wanted,
            &mut gains,
            &mut Square::new(3),
            &mut [0.0; 3],
        );
        let made = [0, 1].map(|sound| product(&gains, &signals.map(|signal| signal[sound])));
        assert!(made[0].abs() < 0.01 && made[1] > 0.98, "{gains:?}");
    }

    const FRAME: usize = SLOTS * SUBBANDS;
    const SIGNALS: usize = 2;
    const ALL: usize = SIGNALS * BANDS;

    fn noise(seed: u64, frames: usize, level: f64) -> Vec<f32> {
        let mut noise = Noise::new(seed);
        let samples = (0..frames * FRAME).map(|_| (level * noise.next()) as f32);
        samples.collect()
    }

    /// Two sounds, each by a gain that changes at a sample.
    fn mix([a, b]: [&[f32]; 2], gains: [[f32; 2]; 2], at: usize) -> Vec<f32> {
        let both = a.iter().zip(b).enumerate();
        let mixed = both.map(|(n, (a, b))| {
            let [x, y] = gains[usize::from(n >= at)];
            x * a + y * b
        });
        mixed.collect()
    }

    fn some<'a>(all: &'a [Vec<f32>], range: &std::ops::Range<usize>) -> Vec<&'a [f32]> {
        all.iter().map(|pcm| &pcm[range.clone()]).collect()
    }

    /// The slots of a sound, and the samples of some subbands of slots.
    fn slots_of(pcm: &[f32], mut slot: impl FnMut(&[f32; SUBBANDS]) -> Slot) -> Vec<Slot> {
        pcm.as_chunks().0.iter().map(|pcm| slot(pcm)).collect()
    }

    fn samples_of(slots: &[Slot], subbands: std::ops::Range<usize>) -> Vec<f32> {
        let mut synthesis = Synthesis::default();
        let samples = slots.iter().flat_map(|slot| {
            let part = |k: usize| {
                if subbands.contains(&k) {
                    slot[k]
                } else {
                    (0.0, 0.0)
                }
            };
            synthesis.slot(&std::array::from_fn(part))
        });
        samples.collect()
    }

    /// The products of each slot, from the start of a sound on, one by one: of the
    /// waveforms under a crossover, and over it by the energies of what an extender
    /// makes there. And that, frame by frame, as [`Subbands`] take it.
    fn products_of(
        [signals, over, objects]: [&[Vec<f32>]; 3],
        said: Option<(&Groups, &[Vec<Interval>])>,
        filled: bool,
    ) -> (Vec<Products>, Vec<Vec<Slot>>) {
        let crossover = said.map_or(SUBBANDS, |(groups, _)| groups.crossover());
        let bank = |pcm: &Vec<f32>| {
            let mut bank = Bank::new();
            slots_of(pcm, |pcm| bank.slot(pcm))
        };
        let coded = signals.iter().map(|pcm| {
            let mut bank = Analysis::default();
            slots_of(pcm, |pcm| bank.slot(pcm))
        });
        let coded: Vec<Vec<Slot>> = coded.collect();
        let sounds: Vec<Vec<Slot>> = objects.iter().map(bank).collect();
        let waves = (0..ALL).map(|n| {
            let borders = [0, 1].map(|end| BAND_STARTS[n / SIGNALS + end].min(crossover));
            samples_of(&coded[n % SIGNALS], borders[0]..borders[1])
        });
        let waves: Vec<Vec<f32>> = waves.collect();
        let wanted = objects.iter().zip(&sounds).map(|(pcm, slots)| match said {
            Some(_) => samples_of(slots, 0..crossover),
            None => [&vec![0.0; qmf::DELAY], &pcm[..]].concat(),
        });
        let wanted: Vec<Vec<f32>> = wanted.collect();
        let slots = signals[0].len() / SUBBANDS - SPREAD.div_ceil(SUBBANDS);
        let all = (0..slots).map(|slot| {
            let common = |a: &[f32], b: &[f32]| -> f64 {
                let range = SPREAD + slot * SUBBANDS..SPREAD + (slot + 1) * SUBBANDS;
                let both = a[range.clone()].iter().zip(&b[range]);
                both.map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
            };
            let mut products = Products::new(SIGNALS, objects.len());
            for (n, wave) in waves.iter().enumerate() {
                for (m, other) in waves.iter().enumerate() {
                    products.own[n * ALL + m] = common(wave, other);
                }
                for (o, wanted) in wanted.iter().enumerate() {
                    products.objects[o * ALL + n] = common(wanted, wave);
                    products.energy[o] = common(wanted, wanted);
                }
            }
            products
        });
        let mut all: Vec<Products> = all.collect();
        let Some((groups, said)) = said else {
            return (all, Vec::new());
        };
        let were: Vec<Vec<Slot>> = over.iter().map(bank).collect();
        let frames = (coded[0].len() - extender::DELAY) / SLOTS;
        let made = coded.iter().enumerate().map(|(signal, coded)| {
            let mut extender = Extender::new(groups);
            let mut all = Vec::new();
            for frame in 0..frames {
                let scaled = |by: f64| move |slot: &Slot| slot.map(|(re, im)| (by * re, by * im));
                let slots = coded[extender::DELAY + frame * SLOTS..][..SLOTS].iter();
                let slots: Vec<Slot> = slots.map(scaled(32768.0)).collect();
                let said = frame.checked_sub(1).map(|before| &said[before][signal]);
                let mut out = Vec::new();
                extender.frame(&slots, said, &mut out);
                all.extend(out.iter().map(scaled(1.0 / 32768.0)));
            }
            all
        });
        let made: Vec<Vec<Slot>> = made.collect();
        for (block, band) in (0..frames * 2).flat_map(|n| (0..BANDS).map(move |band| (n, band))) {
            let subbands =
                BAND_STARTS[band].max(crossover)..BAND_STARTS[band + 1].min(groups.end());
            let common = |a: &[Slot], b: &[Slot], slots: std::ops::Range<usize>| -> f64 {
                let all = slots.flat_map(|slot| subbands.clone().map(move |k| (slot, k)));
                let both = all.map(|(slot, k)| (a[slot][k], b[slot][k]));
                both.map(|(a, b)| a.0 * b.0 + a.1 * b.1).sum::<f64>() / 64.0
            };
            let slots = block * 16..(block + 1) * 16;
            let [[a, b], [_, c]] =
                [0, 1].map(|x| [0, 1].map(|y| common(&were[x], &were[y], slots.clone())));
            let ridge = 1e-4 * (a + c) / 2.0 + 1e-18;
            let (a, c) = (a + ridge, c + ridge);
            for (o, sound) in sounds.iter().enumerate() {
                let [x, y] = [0, 1].map(|signal| common(&were[signal], sound, slots.clone()));
                let gains = [c * x - b * y, a * y - b * x].map(|gain| gain / (a * c - b * b));
                let whole = common(sound, sound, slots.clone());
                let wanted = match filled {
                    true => ((gains[0] * x + gains[1] * y) * whole).max(0.0).sqrt(),
                    false => whole,
                };
                let with = |signal: usize, slots: std::ops::Range<usize>| -> f64 {
                    let each =
                        [0, 1].map(|s| gains[s] * common(&made[signal], &made[s], slots.clone()));
                    each[0] + each[1]
                };
                let energy = |slots: std::ops::Range<usize>| {
                    gains[0] * with(0, slots.clone()) + gains[1] * with(1, slots)
                };
                let louder = (wanted / (energy(slots.clone()) + 1e-18))
                    .max(0.0)
                    .sqrt()
                    .min(2.0);
                for slot in slots.clone() {
                    for signal in 0..SIGNALS {
                        all[slot].objects[o * ALL + band * SIGNALS + signal] +=
                            louder * with(signal, slot..slot + 1);
                    }
                    all[slot].energy[o] += louder * louder * energy(slot..slot + 1);
                }
            }
            for (slot, n) in slots.flat_map(|slot| (0..4).map(move |n| (slot, n))) {
                let at = (band * SIGNALS + n / 2) * ALL + band * SIGNALS + n % 2;
                all[slot].own[at] += common(&made[n / 2], &made[n % 2], slot..slot + 1);
            }
        }
        let taken = (0..frames).map(|frame| {
            let slots = (frame * SLOTS..(frame + 1) * SLOTS).flat_map(|slot| {
                let all = made.iter().chain(&sounds);
                all.map(move |slots| slots[slot])
            });
            slots.collect()
        });
        (all, taken.collect())
    }

    /// The products of the slots of a frame and of the next are those of what a decoder
    /// has in them, however the samples come: with a crossover too, where what is over
    /// it is later than the rest and is said a frame before.
    #[test]
    fn products_are_those_of_what_a_decoder_has() {
        let frames = 6;
        let said = |frame: usize, signal: usize| {
            let level = |by: i8| Envelope::new(true, [18 + by + ((frame + signal) % 3) as i8; _]);
            Interval::new(
                Framing::even(2),
                &[level(0), level(4)],
                &[Floor::new([6; _]); 2],
            )
        };
        let said = (0..frames).map(|frame| [0, 1].map(|signal| said(frame, signal)).to_vec());
        let said: Vec<Vec<Interval>> = said.collect();
        let groups = Extension::above(9_000).groups();
        for (over, wet) in [(false, false), (true, false), (true, true)] {
            let groups = over.then_some(&groups);
            let crossover = groups.map_or(SUBBANDS, Groups::crossover);
            let [a, b, c] = [(1, 0.25), (2, 0.1), (3, 0.05)].map(|(n, by)| noise(n, frames, by));
            // Signals that have a lot in common.
            let b = mix([&a, &b], [[1.0, 0.2]; 2], 0);
            let objects = [
                mix([&a, &b], [[1.0, 0.3], [0.2, 1.0]], 2 * FRAME + 900),
                mix([&b, &c], [[0.5, 1.0]; 2], 0),
            ];
            let part = |pcm: &Vec<f32>, subbands: std::ops::Range<usize>| {
                let mut bank = Analysis::default();
                samples_of(&slots_of(pcm, |pcm| bank.slot(pcm)), subbands)
            };
            // Past the limit of what is coded, as what a decoder makes can be.
            let [a, b] = [a, b].map(|pcm| pcm.iter().map(|x| 60.0 * x).collect());
            let signals = [&a, &b].map(|pcm| part(pcm, 0..crossover));
            let above = [&a, &b].map(|pcm| part(pcm, crossover..SUBBANDS));
            let peak = |pcm: &Vec<f32>| pcm.iter().any(|x| x.abs() > INPUT_LIMIT);
            assert!(
                signals
                    .iter()
                    .chain(above.iter().filter(|_| over))
                    .all(peak)
            );
            let above = if over { &above[..] } else { &[] };
            let (wanted, taken) = products_of(
                [&signals, above, &objects],
                groups.map(|groups| (groups, &said[..])),
                wet,
            );
            let mut subbands = Subbands::new(SIGNALS, objects.len(), Some(crossover));
            taken.iter().for_each(|taken| subbands.push(SIGNALS, taken));
            let mut estimator = Estimator::new(SIGNALS, objects.len(), wet, groups);
            let held = vec![vec![0.3; ALL]; objects.len()];
            let (mut at, mut spoken, mut frame) = (0, 0, 0);
            for slots in [33, 36, 1, 5, 64, 47].into_iter().cycle() {
                let range = at..(at + slots * SUBBANDS).min(frames * FRAME);
                while over && spoken * FRAME < range.end {
                    estimator.say(said[spoken].iter());
                    spoken += 1;
                }
                estimator.push(
                    &some(&signals, &range),
                    &some(above, &range),
                    &some(&objects, &range),
                );
                while estimator.ready() {
                    let both = estimator.slots.iter().zip(&wanted[frame * SLOTS..]);
                    for (slot, (found, wanted)) in both.take(2 * SLOTS).enumerate() {
                        let loud = |n: usize| wanted.own[n * (ALL + 1)];
                        let near = |found: f64, wanted: f64, of: f64| {
                            let near = (found - wanted).abs() <= 1e-5 * of.sqrt() + 1e-12;
                            assert!(near, "{over} {wet} {frame} {slot}: {found}, {wanted}");
                        };
                        for (n, m) in (0..ALL).flat_map(|n| (n..ALL).map(move |m| (n, m))) {
                            let at = n * ALL + m;
                            near(found.own[at], wanted.own[at], loud(n) * loud(m));
                        }
                        for (o, &energy) in wanted.energy.iter().enumerate() {
                            near(found.energy[o], energy, energy * energy);
                            for n in 0..ALL {
                                let at = o * ALL + n;
                                near(found.objects[at], wanted.objects[at], energy * loud(n));
                            }
                        }
                    }
                    let (problem, heard) = estimator.problem(&held);
                    let point = problem.point;
                    assert_eq!(heard.is_some(), wet);
                    if let Some(heard) = heard {
                        let wanted = subbands.hear(point);
                        assert_eq!(format!("{heard:?}"), format!("{wanted:?}"), "{frame}");
                        subbands.advance();
                    }
                    estimator.advance();
                    frame += 1;
                }
                at = range.end;
                if at == frames * FRAME {
                    break;
                }
            }
            assert_eq!(frame, frames - 2);
        }
    }

    /// A sample that is no number, or one without end, is taken as the encoder takes it, and
    /// no samples at all are none.
    #[test]
    fn any_samples_are_taken() {
        let frames = 4;
        let groups = Extension::above(9_000).groups();
        let level = Envelope::new(true, [6; _]);
        let one = Interval::new(Framing::even(2), &[level; 2], &[Floor::new([6; _]); 2]);
        for (over, wet) in [(false, false), (false, true), (true, false), (true, true)] {
            let gains = |[x, y]: [f32; 2]| {
                let [signal, mut object] = [noise(1, frames, 0.3), noise(1, frames, 0.3)];
                (object[1000], object[FRAME + 7]) = (x, y);
                let mut estimator = Estimator::new(1, 1, wet, over.then_some(&groups));
                if over {
                    (0..frames).for_each(|_| estimator.say(std::iter::once(&one)));
                }
                for range in [0..0, 0..FRAME, FRAME..FRAME, FRAME..frames * FRAME] {
                    let above = [&signal[range.clone()]];
                    let above = if over { &above[..] } else { &[] };
                    estimator.push(&[&signal[range.clone()]], above, &[&object[range]]);
                }
                let (problem, _) = estimator.problem(&[vec![0.0; BANDS]]);
                let best = problem.best.clone();
                assert!(estimator.room.best.error.is_finite());
                best
            };
            let with = gains([f32::NAN, f32::NEG_INFINITY]);
            assert_eq!(with, gains([0.0, -8.0]), "{over} {wet}");
            assert!(with[0].iter().all(|gain| gain.is_finite()), "{with:?}");
        }
    }

    #[test]
    #[should_panic(expected = "before its samples")]
    fn what_a_frame_says_does_not_come_after_it() {
        let groups = Extension::above(9_000).groups();
        let level = Envelope::new(true, [6; _]);
        let one = Interval::new(Framing::even(2), &[level; 2], &[Floor::new([6; _]); 2]);
        let sound = noise(1, 3, 0.3);
        let mut estimator = Estimator::new(1, 1, false, Some(&groups));
        estimator.push(&[&sound], &[&sound], &[&sound]);
        estimator.say(std::iter::once(&one));
    }

    /// Signals that are the same have no best gains of their own: however loud they are,
    /// they share the work, over a crossover too.
    #[test]
    fn signals_that_are_the_same_share_the_work() {
        const COUNT: usize = 9;
        let frames = 4;
        let groups = Extension::above(9_000).groups();
        let level = Envelope::new(true, [6; _]);
        let one = Interval::new(Framing::even(2), &[level; 2], &[Floor::new([6; _]); 2]);
        for (level, over) in [1.0, 1e-2, 1e-4, 1e-6]
            .map(|x| [(x, false), (x, true)])
            .concat()
        {
            let sound = noise(7, frames, level);
            let groups = over.then_some(&groups);
            let mut estimator = Estimator::new(COUNT, 1, false, groups);
            if over {
                (0..frames).for_each(|_| estimator.say(vec![one.clone(); COUNT].iter()));
            }
            let signals = [&sound[..]; COUNT];
            let above = if over { &signals[..] } else { &[] };
            estimator.push(&signals, above, &[&sound]);
            let mut held = vec![vec![0.0; COUNT * BANDS]];
            while estimator.ready() {
                held.clone_from(&estimator.problem(&held).0.best);
                let error = estimator.room.best.error;
                assert!(error.is_finite(), "{level} {over}: {error}");
                for gains in held[0].chunks_exact(COUNT) {
                    let near = |gain: &f64| (gain - gains[0]).abs() < 1e-3;
                    assert!(gains.iter().all(near), "{level} {over}: {gains:?}");
                }
                estimator.advance();
            }
            let sum: f64 = held[0][..COUNT].iter().sum();
            assert!((sum - 1.0).abs() < 0.01, "{level} {over}: {sum}");
        }
    }

    /// What the fit with a point comes to, from sums over the slots of both frames: of
    /// each object its error, and the gains, whether these had to be bounded, and what
    /// it costs to miss them.
    fn fit_of(
        slots: &[Products],
        held: &[Vec<f64>],
        point: Point,
    ) -> (f64, Vec<Vec<f64>>, bool, Square) {
        // How much of the gains held, of those looked for and of the next a slot has.
        let shares = |slot: usize| match slot.checked_sub(SLOTS) {
            None => [1.0 - point.reached(slot), point.reached(slot), 0.0],
            Some(slot) => [0.0, 1.0 - slot as f64 / 32.0, slot as f64 / 32.0],
        };
        let sum = |a: usize, b: usize| {
            let mut sum = Square::new(ALL);
            for (slot, products) in slots.iter().enumerate() {
                let by = shares(slot)[a] * shares(slot)[b];
                let values = sum.values.iter_mut().zip(&products.own);
                values.for_each(|(sum, x)| *sum += by * x);
            }
            sum.mirror();
            sum
        };
        let with = |a: usize, object: usize| -> Vec<f64> {
            let of = |n: usize| {
                let each = slots.iter().enumerate();
                let each = each.map(|(slot, x)| shares(slot)[a] * x.objects[object * ALL + n]);
                each.sum()
            };
            (0..ALL).map(of).collect()
        };
        let row = &mut [0.0; ALL];
        let (across, mut next) = (sum(1, 2), sum(2, 2));
        next.ridge(SIGNALS, row);
        let next = next.factor();
        let solve = |factor: &Factor<'_>, side: &[f64]| {
            let mut side = side.to_vec();
            factor.half(&mut side);
            factor.other_half(&mut side);
            side
        };
        let mut own = sum(1, 1);
        for n in 0..ALL {
            let by: Vec<f64> = across.times(&solve(&next, across.row(n))).collect();
            let row = own.values[n * ALL..][..ALL].iter_mut().zip(by);
            row.for_each(|(own, by)| *own -= by);
        }
        let mut ridged = own.clone();
        ridged.ridge(SIGNALS, row);
        ridged.mirror();
        let mut factored = ridged.clone();
        let factor = factored.factor();
        let (old, new_old) = (sum(0, 0), sum(0, 1));
        let energy = |object: usize| slots.iter().map(|x| x.energy[object]).sum::<f64>();
        let all: f64 = (0..held.len()).map(energy).sum();
        let fits = held.iter().enumerate().map(|(object, held)| {
            let last = with(2, object);
            let after = solve(&next, &last);
            let less = new_old.times(held).zip(across.times(&after));
            let side = with(1, object).into_iter().zip(less);
            let side: Vec<f64> = side.map(|(x, (a, b))| x - a - b).collect();
            let kept: Vec<f64> = old.times(held).collect();
            let silent = energy(object) - 2.0 * product(&with(0, object), held)
                + product(&kept, held)
                - product(&last, &after);
            let scale = ((energy(object) + 0.01 * all) * all).sqrt();
            (solve(&factor, &side), side, silent, scale)
        });
        let mut fits: Vec<_> = fits.collect();
        let past = |gains: &[f64]| gains.iter().any(|gain| gain.abs() > LARGEST);
        let bounded = fits.iter().any(|(gains, ..)| past(gains));
        let errors = fits.iter_mut().map(|(gains, side, silent, scale)| {
            if !bounded {
                return (*silent - product(side, gains)).max(0.0) / *scale;
            }
            if past(gains) {
                bound(&ridged, side, gains, &mut factored, row);
            }
            let made: Vec<f64> = ridged.times(gains).collect();
            let error = *silent - 2.0 * product(side, gains) + product(&made, gains);
            error.max(0.0) / *scale
        });
        let error = errors.sum();
        let gains = fits.into_iter().map(|(gains, ..)| gains).collect();
        (error, gains, bounded, own)
    }

    /// The gains and their point are those of the least error, a step only where it is a
    /// lot less than with a ramp, and none is larger than can be written.
    #[test]
    fn a_fit_is_that_of_the_sums_over_the_slots() {
        let frames = 6;
        let (mut steps, mut bounds) = (0, 0);
        let [a, b, c] = [1, 2, 3].map(|n| noise(n, frames, 0.3));
        let (at, later) = (2 * FRAME + 1300, 3 * FRAME + 500);
        // Sounds that start and stop.
        let objects = [
            mix([&a, &b], [[1.0, 0.0], [0.0, 0.0]], at),
            mix([&b, &c], [[0.0, 0.0], [1.0, 0.1]], at),
        ];
        let both = mix([&objects[0], &objects[1]], [[1.0; 2]; 2], 0);
        let first = ([both, c], objects);
        // Objects a lot louder than the signals.
        let objects = [
            mix([&a, &b], [[-8.0, 2.0], [0.0, 7.0]], at),
            mix([&a, &b], [[1.0, 0.0], [0.0, 1.0]], later),
        ];
        let second = ([a, b], objects);
        // Tones, one of which starts and is louder than it can be made: with a step, that
        // is, the bounds are what decides.
        let tone = |hertz: f64, from: usize| -> Vec<f32> {
            let sample =
                |n: usize| 0.1 * (n as f64 * hertz / 48000.0 * std::f64::consts::TAU).sin();
            let sample = |n| if n < from { 0.0 } else { sample(n) as f32 };
            (0..frames * FRAME).map(sample).collect()
        };
        let [a, b] = [tone(1300.0, 0), tone(950.0, 1024)];
        let objects = [a.clone(), mix([&a, &b], [[0.0, 5.0]; 2], 0)];
        let both = mix([&a, &b], [[1.0; 2]; 2], 0);
        let third = ([both, vec![0.0; frames * FRAME]], objects);
        for (signals, objects) in [first, second, third] {
            let mut estimator = Estimator::new(SIGNALS, 2, false, None);
            let all = 0..frames * FRAME;
            estimator.push(&some(&signals, &all), &[], &some(&objects, &all));
            let mut held = vec![vec![0.0; ALL]; 2];
            while estimator.ready() {
                let slots: Vec<Products> = estimator.slots.range(..2 * SLOTS).cloned().collect();
                let ramp = fit_of(&slots, &held, Point::RAMP);
                let least = (0.7 * ramp.0).min(ramp.0 - 0.01);
                let (mut point, mut wanted) = (Point::RAMP, ramp);
                for start in (2..30).step_by(2) {
                    let step = Point { start, length: 2 };
                    let fit = fit_of(&slots, &held, step);
                    if fit.0 < least.min(wanted.0) {
                        (point, wanted) = (step, fit);
                    }
                }
                let (error, gains, bounded, own) = wanted;
                estimator.problem(&held);
                let Fit {
                    problem,
                    error: found,
                    ..
                } = &estimator.room.best;
                assert_eq!(problem.point, point);
                assert!(
                    (found - error).abs() < 1e-6 * (1.0 + error),
                    "{found}, {error}"
                );
                for n in 0..ALL {
                    for (m, (found, wanted)) in
                        problem.own.row(n).iter().zip(own.row(n)).enumerate()
                    {
                        let of = (own.row(n)[n] * own.row(m)[m]).abs().sqrt();
                        assert!((found - wanted).abs() <= 1e-6 * of + 1e-12, "{n} {m}");
                    }
                }
                for (found, wanted) in problem.best.iter().flatten().zip(gains.iter().flatten()) {
                    assert!((found - wanted).abs() < 1e-4, "{found}, {wanted}");
                    assert!(found.abs() <= LARGEST);
                }
                steps += usize::from(point != Point::RAMP);
                bounds += usize::from(bounded);
                let step = Quantiser::Fine.step();
                let written = |gain: &f64| (gain / step).round() * step;
                held = problem
                    .best
                    .iter()
                    .map(|row| row.iter().map(written).collect())
                    .collect();
                estimator.advance();
            }
        }
        assert!(steps > 1 && bounds > 1, "{steps}, {bounds}");
    }
}
