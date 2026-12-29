//! Which gains to write for those that are wanted: the least of what they are
//! heard to miss and of the bits they take.

use crate::MAX_OBJECTS;
use crate::ajoc::{
    BANDS, MAX_DECORRELATORS, Matrices, ObjectRows, Priced, Quantiser, Row, Steps, Taken, Values,
};
use crate::estimate::Problem;
use crate::kernels::{add_rows, product, times};
use crate::row::{Depth, Own, Paths, RowProblem, nearest, with};
use crate::threads::each_two;
use crate::wet::{Filling, Heard, Wanted};
use std::mem::swap;

/// Rounds over the rows of an object, each chosen for what the others are.
const ROUNDS: usize = 2;

/// Rounds of the first rounding, one gain at a time.
const FIRST_ROUNDS: usize = 4;

/// What a bit is worth at least, in the error of a band against how loud it is.
/// Below it, gains only follow the noise of the downmix.
const LEAST_PRICE: f64 = 3e-5;

/// How far louder sound hides an error: a quarter would weigh it against the
/// loudness, nothing would leave it as it is. From 0.12 to 0.24, scenes come
/// within half a decibel of one another.
const HIDING: f64 = 0.2;

/// Times the price is halved between the one that is too low and the one that
/// is not, by its logarithm.
const HALVINGS: usize = 5;

/// How much of the loudest band the others are heard against, beside what is in
/// them.
const FLOOR: f64 = 1e-4;

/// Energy that is none: that of one sample 160 dB under full scale.
const SILENCE: f64 = 1e-16;

/// Chooses the matrices of frames, in room it keeps from one to the next.
#[derive(Clone, Debug)]
pub(crate) struct Trellis {
    objects: Vec<Object>,
    /// Those last tried, and in the end those that are chosen.
    chosen: Matrices,
    /// The best that fit, and those of the highest price that do not.
    fitting: Matrices,
    over: Matrices,
    /// The best of some that are told apart by all that is heard: [`Self::share`].
    best: Matrices,
    /// With no row in time.
    alone: Matrices,
    /// What each object takes of those chosen, and [`Self::list`].
    taken: Vec<Taken>,
    moves: Vec<Vec<(f64, Taken)>>,
    room: Room,
    paths: Paths,
    works: Vec<Work>,
    /// The decorrelators that a decoder has on.
    on: [bool; MAX_DECORRELATORS],
    /// What the decorrelators are to fill in, if there are any.
    filling: Option<Filling>,
}

/// What is worked on an object with, beside others.
#[derive(Clone, Debug)]
struct Work {
    room: Room,
    /// The rows of signals at [`LEAST_PRICE`], without those held and with them:
    /// they are asked for again with other wants of decorrelators.
    dearest: [[Kept; 2]; 2],
}

/// What the rows of an object are chosen in.
#[derive(Clone, Debug)]
struct Room {
    values: Vec<i8>,
    slopes: Vec<f64>,
    off: Vec<f64>,
    /// By each quantiser.
    rows: [ObjectRows; 2],
}

/// Held gains of the signals are stale where they have more than this many times
/// the error of the best that fit with no thought of decorrelators. With less,
/// decorrelators come and go in steady noise; and with any at all, chords have
/// 0.5 dB more noise over what is masked.
const STALE: f64 = 6.0;

/// Those of an object are stale where they reach less than this share of what those
/// same new ones do of it ([`Object::reached`]). The error of all objects does not
/// tell: in few bits it is large, and hardly more with one of them made of the wrong
/// signal. Nor does the error of the one: gains that are only too large, which
/// steady noise is given for the decorrelators to have enough, are as far off. At
/// 0.5 objects that move follow hardly sooner, and less is kept of steady noise.
const ASTRAY: f64 = 0.25;

/// The energy of such an object against that of the loudest, 15 dB less, or it is
/// not looked at. In few bits it changes by chance which gains quiet objects have,
/// and each of them would have the decorrelators of all the others come and go.
const AUDIBLE: f64 = 0.03;

/// The rows of the signals in an object by a quantiser, once they are found.
#[derive(Clone, Debug)]
struct Kept {
    found: bool,
    rows: Vec<Option<Row>>,
    cost: f64,
}

/// The bits of matrices where `on` are the decorrelators that a decoder has on. What was
/// wanted of another can have come to no row: then it is not turned on, and takes none.
fn bits(
    matrices: &mut Matrices,
    on: &[bool; MAX_DECORRELATORS],
    before: Option<&Matrices>,
) -> Taken {
    let objects = &matrices.objects;
    let unused = |d: usize| !on[d] && objects.iter().all(|rows| rows.wet[d].is_none());
    let enabled = matrices.enabled.iter().enumerate();
    let less = enabled.filter(|&(d, &on)| on && unused(d)).count() * objects.len();
    let bits = matrices.code(before);
    Taken {
        alone: bits.alone - less,
        mixed: bits.mixed - less,
    }
}

impl Trellis {
    pub fn new(signals: usize, objects: usize, decorrelators: usize) -> Self {
        let order = signals * BANDS;
        let object = Object {
            signals,
            wet: Wet {
                count: decorrelators,
                worth: vec![0.0; decorrelators * BANDS],
                best: vec![0.0; decorrelators * BANDS],
            },
            weight: [0.0; BANDS],
            loudness: [0.0; BANDS],
            sounds: false,
            own: vec![0.0; order * order],
            best: vec![0.0; order],
            rounded: [vec![0; order], vec![0; order]],
            slopes: [vec![0.0; order], vec![0.0; order]],
            rows: [(); 2].map(|()| vec![[[0.0; BANDS]; BANDS]; signals + decorrelators]),
            depths: vec![Depth::default(); signals],
        };
        let silent = Matrices::silent(signals, objects).with_decorrelators(decorrelators);
        let one = Matrices::silent(signals, 1).with_decorrelators(decorrelators);
        let kept = || Kept {
            found: false,
            rows: vec![None; signals],
            cost: 0.0,
        };
        let kept = || [(); 2].map(|()| [(); 2].map(|()| kept()));
        let rows = |quantiser| ObjectRows {
            quantiser,
            ..one.objects[0].clone()
        };
        let room = Room {
            values: vec![0; order],
            slopes: vec![0.0; order],
            off: vec![0.0; order],
            rows: [Quantiser::Fine, Quantiser::Coarse].map(rows),
        };
        let work = Work {
            room: room.clone(),
            dearest: kept(),
        };
        Self {
            objects: vec![object; objects],
            taken: vec![Taken::default(); objects],
            moves: vec![vec![(0.0, Taken::default()); signals + decorrelators + 1]; objects],
            room,
            paths: Paths::new(),
            works: vec![work; objects],
            on: [false; MAX_DECORRELATORS],
            filling: (decorrelators > 0).then(|| Filling::new(objects, decorrelators)),
            chosen: silent.clone(),
            fitting: silent.clone(),
            over: silent.clone(),
            best: silent.clone(),
            alone: silent,
        }
    }

    /// The matrices last chosen.
    pub fn chosen(&mut self) -> &mut Matrices {
        &mut self.chosen
    }

    /// Choose the matrices of a frame, in `most` bits of `ajoc()` if there are
    /// matrices that small: [`Matrices::header_bits`] is always enough.
    ///
    /// `before` is what a decoder has of the frame before. Without it, no row is
    /// coded in time.
    ///
    /// What is heard of the error is never more than with silence, than with the
    /// held matrices whole, or than with the greedy choice among held rows: that of
    /// the gains of the signals, and of those of decorrelators from what is looked
    /// for.
    ///
    /// What is looked for is what the decorrelators do not fill in, by what is `heard` and
    /// after the matrices a decoder holds, of what the dry gains leave out. Where
    /// there are bits for all of it, those are the gains of bits that cost next to
    /// nothing. Where there are not, a decorrelator has nothing to make a sound of
    /// once the gains are left out that let one into it: then there are matrices of
    /// what the dry gains in the bits there are leave out, and the error, that of
    /// the decorrelators as it is and not as it was looked for by, is never more than
    /// with those alone, or than with the held matrices whole if they have any and
    /// their gains of the signals have not gone stale, for all objects or for one that
    /// is loud enough ([`AUDIBLE`]).
    ///
    /// Those that a decoder has on stay so, and the others are when they have a
    /// row: two decoders do not do the same with one that is off and on again.
    ///
    /// Gives the bits of those there would be if there were room for any.
    pub fn choose(
        &mut self,
        problem: &Problem,
        heard: Option<(&Heard, &Matrices)>,
        before: Option<&Matrices>,
        most: usize,
    ) -> usize {
        self.set(problem);
        self.on.fill(false);
        if let Some(held) = heard.map(|(_, held)| held).or(before) {
            self.on[..held.enabled.len()].copy_from_slice(&held.enabled);
        }
        for matrices in [
            &mut self.chosen,
            &mut self.fitting,
            &mut self.over,
            &mut self.alone,
            &mut self.best,
        ] {
            let count = matrices.enabled.len();
            matrices.enabled.copy_from_slice(&self.on[..count]);
        }
        let filling = heard.and_then(|heard| Some((self.filling.take()?, heard)));
        let wanted = match filling {
            Some((mut filling, heard)) => {
                let wanted = self.share(&mut filling, heard, before, most);
                self.filling = Some(filling);
                wanted
            }
            None => {
                let wanted = self.with_room(before);
                if wanted > most {
                    let bits = self.at(before, LEAST_PRICE);
                    self.settle(before, most, bits);
                }
                wanted
            }
        };
        for (d, on) in self.chosen.enabled.iter_mut().enumerate() {
            *on = self.on[d] || self.chosen.objects.iter().any(|o| o.wet[d].is_some());
        }
        self.chosen.code(before);
        wanted
    }

    /// Take the objects of a problem, of which nothing is wanted of the decorrelators.
    fn set(&mut self, problem: &Problem) {
        for object in &mut self.objects {
            object.wet.best.fill(0.0);
            object.wet.worth.fill(0.0);
        }
        Object::set_all(&mut self.objects, problem, &mut self.works);
        let kept = self.works.iter_mut().flat_map(|work| &mut work.dearest);
        let kept = kept.flatten();
        kept.for_each(|kept| kept.found = false);
        for matrices in [
            &mut self.chosen,
            &mut self.fitting,
            &mut self.over,
            &mut self.alone,
            &mut self.best,
        ] {
            matrices.point = problem.point;
        }
    }

    /// Choose with what the decorrelators are to fill in: [`Self::choose`].
    fn share(
        &mut self,
        filling: &mut Filling,
        (heard, held): (&Heard, &Matrices),
        before: Option<&Matrices>,
        most: usize,
    ) -> usize {
        let mut weights = [[0.0; BANDS]; MAX_OBJECTS];
        for (weight, object) in weights.iter_mut().zip(&self.objects) {
            if object.sounds {
                *weight = object.weight;
            }
        }
        self.fill_in(None);
        let dry = self.at(before, LEAST_PRICE);
        self.fill_in(Some(filling.wanted(heard, held, &self.chosen, &weights)));
        let wanted = self.with_room(before);
        if wanted <= most {
            return wanted;
        }
        // By now no want is counted in the error of an object: it is that of the
        // signals alone, and what is made of the decorrelators comes to it.
        self.fill_in(None);
        self.at(before, LEAST_PRICE);
        self.settle(before, most, dry);
        let first = self.error();
        let mut reached = [0.0; MAX_OBJECTS];
        self.reached(&mut reached);
        let mut least = first + filling.error(heard, held, &self.chosen, &weights);
        let missing = filling.wanted(heard, held, &self.chosen, &weights);
        swap(&mut self.best, &mut self.chosen);
        self.fill_in(Some(missing));
        let both = self.at(before, LEAST_PRICE);
        self.settle(before, most, both);
        self.fill_in(None);
        let mut keep = |all: &mut Self| {
            let error = all.error() + filling.error(heard, held, &all.chosen, &weights);
            if error <= least {
                least = error;
                swap(&mut all.best, &mut all.chosen);
            }
        };
        keep(self);
        // Without these a decorrelator would come and go where it is worth about
        // what it takes. Held gains of signals alone are left to the guard of the
        // first, which has them where rows can be coded in time: in an independent
        // frame they are not tried. Gains that no longer fit are not kept for what
        // decorrelators make up for: these make the level of an object right
        // whatever signal it is made of.
        let filled = |rows: &ObjectRows| rows.wet.iter().any(Option::is_some);
        let filled = held.objects.iter().any(filled);
        let rows = self.chosen.objects.iter_mut().zip(&held.objects);
        for ((rows, held), object) in rows.zip(&self.objects) {
            rows.quantiser = held.quantiser;
            match object.sounds {
                true => rows.copy(held),
                false => rows.silence(),
            }
        }
        let stale = self.error() > STALE * first || self.astray(&reached, heard);
        if filled && !stale && self.chosen.code(before).least() <= most {
            keep(self);
        }
        swap(&mut self.best, &mut self.chosen);
        wanted
    }

    /// Choose as if there were room for any, and give the bits.
    fn with_room(&mut self, before: Option<&Matrices>) -> usize {
        self.at(before, LEAST_PRICE);
        self.guard(before, usize::MAX);
        bits(&mut self.chosen, &self.on, before).least()
    }

    /// Go from what is chosen where a bit costs next to nothing, and takes so
    /// many, to what there is room for.
    fn settle(&mut self, before: Option<&Matrices>, most: usize, wanted: usize) {
        if wanted > most {
            self.search(before, most);
        }
        self.guard(before, most);
    }

    /// Choose by a price of a bit, and by what room that leaves.
    fn search(&mut self, before: Option<&Matrices>, most: usize) {
        let mut low = LEAST_PRICE;
        let mut high = low;
        loop {
            swap(&mut self.over, &mut self.chosen);
            high *= 8.0;
            if self.at(before, high) <= most {
                break;
            }
            low = high;
            if high > 1e6 {
                self.chosen.objects.iter_mut().for_each(ObjectRows::silence);
                return;
            }
        }
        swap(&mut self.fitting, &mut self.chosen);
        for _ in 0..HALVINGS {
            let price = (low * high).sqrt();
            let (kept, end) = match self.at(before, price) <= most {
                true => (&mut self.fitting, &mut high),
                false => (&mut self.over, &mut low),
            };
            swap(kept, &mut self.chosen);
            *end = price;
        }
        swap(&mut self.fitting, &mut self.chosen);
        loop {
            self.fill(before, most);
            while self.squeeze(before, most) {}
            // What is not paid for one after all can be spent on the others.
            if !self.turn_off() {
                break;
            }
        }
    }

    /// Turn off the decorrelators that have no row in what is chosen, but those that a
    /// decoder has on, and want none of them any more. Whether there was one.
    fn turn_off(&mut self) -> bool {
        let mut any = false;
        for (d, on) in self.chosen.enabled.iter_mut().enumerate() {
            let mut rows = self.chosen.objects.iter();
            if *on && !self.on[d] && rows.all(|rows| rows.wet[d].is_none()) {
                *on = false;
                any = true;
                let over = self.over.objects.iter_mut();
                over.for_each(|rows| rows.wet[d] = None);
            }
        }
        any
    }

    /// Have the objects want this of the decorrelators, or nothing. Those of which
    /// something is wanted are on, with those that a decoder has on.
    fn fill_in(&mut self, wanted: Option<&Wanted>) {
        let mut enabled = self.on;
        for (o, object) in self.objects.iter_mut().enumerate() {
            let wet = &mut object.wet;
            let Some(wanted) = wanted else {
                wet.best.fill(0.0);
                wet.worth.fill(0.0);
                object.take_wet_rows();
                continue;
            };
            wet.best.copy_from_slice(&wanted.best[o]);
            wet.worth.copy_from_slice(&wanted.worth[o]);
            let rows = wet.best.chunks_exact(BANDS);
            for (on, best) in enabled.iter_mut().zip(rows) {
                *on |= best.iter().any(|&best| best != 0.0);
            }
            object.take_wet_rows();
        }
        for matrices in [
            &mut self.chosen,
            &mut self.fitting,
            &mut self.over,
            &mut self.alone,
            &mut self.best,
        ] {
            let on = matrices.enabled.iter_mut().zip(enabled);
            on.for_each(|(on, enabled)| *on = enabled);
        }
    }

    /// Choose what was held instead, or as much of it as there is room for, or
    /// nothing, if that is heard to miss less.
    fn guard(&mut self, before: Option<&Matrices>, most: usize) {
        let mut least = self.error();
        swap(&mut self.fitting, &mut self.chosen);
        // An object that does not sound has no rows, whatever it had.
        self.over.objects.iter_mut().for_each(ObjectRows::silence);
        if let Some(held) = before {
            let objects = self.over.objects.iter_mut().zip(&held.objects);
            for ((over, held), object) in objects.zip(&self.objects) {
                over.quantiser = held.quantiser;
                if object.sounds {
                    over.copy(held);
                }
                // Of a decorrelator that nothing is wanted of, no row makes up for anything.
                let worth = object.wet.worth.chunks_exact(BANDS);
                for (row, worth) in over.wet.iter_mut().zip(worth) {
                    if worth.iter().all(|&worth| worth == 0.0) {
                        *row = None;
                    }
                }
            }
        }
        for whole in [true, false] {
            // These turn no decorrelator on, and need no bits for another.
            let count = self.chosen.enabled.len();
            self.chosen.enabled.copy_from_slice(&self.on[..count]);
            for (rows, held) in self.chosen.objects.iter_mut().zip(&self.over.objects) {
                rows.copy(held);
                if !whole {
                    rows.clear();
                }
            }
            if whole && self.chosen.code(before).least() > most {
                continue;
            }
            if !whole {
                self.fill(before, most);
            }
            let error = self.error();
            if error < least {
                least = error;
                swap(&mut self.fitting, &mut self.chosen);
            }
        }
        swap(&mut self.fitting, &mut self.chosen);
    }

    /// What is heard of the error of the matrices chosen.
    fn error(&mut self) -> f64 {
        let objects = self.objects.iter().zip(&self.chosen.objects);
        objects
            .filter(|(object, _)| object.sounds)
            .map(|(object, rows)| object.error(rows, &mut self.room.off))
            .sum()
    }

    /// [`Object::reached`] by the matrices chosen, of each object that sounds.
    fn reached(&mut self, all: &mut [f64; MAX_OBJECTS]) {
        let objects = self.objects.iter().zip(&self.chosen.objects);
        for (reached, (object, rows)) in all.iter_mut().zip(objects) {
            if object.sounds {
                *reached = object.reached(rows, &mut self.room.off);
            }
        }
    }

    /// Whether the gains of the signals chosen are of the wrong ones for an object
    /// that is loud enough, by what others `reached`. One without any is of no wrong
    /// signal: in few bits quiet ones often have none, and it is by chance when new
    /// ones have some.
    fn astray(&mut self, reached: &[f64; MAX_OBJECTS], heard: &Heard) -> bool {
        let energy = |o: usize| -> f64 {
            let bands = (0..BANDS).flat_map(|band| heard.parts.iter().map(move |x| (x, band)));
            bands.map(|(part, band)| part.energy(o, band)).sum()
        };
        let loudest = (0..self.objects.len()).map(energy).fold(0.0, f64::max);
        let mut held = [0.0; MAX_OBJECTS];
        self.reached(&mut held);
        self.chosen.objects.iter().enumerate().any(|(o, rows)| {
            held[o] < ASTRAY * reached[o]
                && rows.rows.iter().any(Option::is_some)
                && energy(o) >= AUDIBLE * loudest
        })
    }

    /// Choose for a price of a bit, and give the bits.
    fn at(&mut self, before: Option<&Matrices>, price: f64) -> usize {
        let (objects, works) = (&self.objects, &mut self.works);
        let prices = Prices::new(price);
        let prices = &prices;
        let mut choose = |known: Option<&Matrices>, matrices: &mut Matrices| {
            each_two(&mut matrices.objects, works, |o, rows, work| {
                let known = known.map(|known| &known.objects[o]);
                if objects[o].sounds {
                    let kept = &mut work.dearest[usize::from(known.is_some())];
                    let kept = Some(kept).filter(|_| price == LEAST_PRICE);
                    objects[o].choose(known, prices, &mut work.room, kept, rows);
                } else {
                    rows.quantiser = known.map_or(Quantiser::Fine, |known| known.quantiser);
                    rows.clear();
                }
            });
        };
        choose(before, &mut self.chosen);
        let taken = bits(&mut self.chosen, &self.on, before);
        // One row in time has every other say that it is not, a bit each. Where
        // these gains take about as few bits with none, others are chosen for
        // that.
        if before.is_some() && taken.alone <= taken.least() + self.chosen.rows().count() {
            choose(None, &mut self.alone);
            // Each by the bits it is written in, which can be fewer than it was chosen for.
            let cost = self.error() + price * taken.least() as f64;
            swap(&mut self.alone, &mut self.chosen);
            let there = bits(&mut self.chosen, &self.on, before).least();
            if self.error() + price * there as f64 <= cost {
                return there;
            }
            swap(&mut self.alone, &mut self.chosen);
        }
        taken.least()
    }

    /// Take what there is room for of matrices that take too many bits: a row or
    /// an object at a time, the one that makes up for the most error a bit. Rows
    /// that are worth the same are all in one and none in the other.
    fn fill(&mut self, before: Option<&Matrices>, most: usize) {
        for o in 0..self.objects.len() {
            self.list(o, before);
        }
        loop {
            let bits = self.chosen.code(before);
            let (mut value, mut best) = (LEAST_PRICE, None);
            for (o, moves) in self.moves.iter().enumerate() {
                for (signal, &(less, taken)) in moves.iter().enumerate() {
                    let taken = bits.with(self.taken[o], taken).least();
                    let each = less / taken.saturating_sub(bits.least()).max(1) as f64;
                    if taken <= most && each > value {
                        (value, best) = (each, Some((o, signal)));
                    }
                }
            }
            let Some((o, signal)) = best else { break };
            self.chosen.objects[o].take(&self.over.objects[o], signal);
            self.list(o, before);
        }
    }

    /// For each row of `over` in an object, and for all of them, how much less
    /// the error is with it and what the object takes then.
    fn list(&mut self, o: usize, before: Option<&Matrices>) {
        let (object, other) = (&self.objects[o], &self.over.objects[o]);
        let known = before.map(|before| &before.objects[o]);
        let now = &mut self.chosen.objects[o];
        self.taken[o] = now.code(known);
        self.moves[o].fill((0.0, Taken::default()));
        let same = now.quantiser == other.quantiser;
        let differs = |signal| !same || now.values(signal) != other.values(signal);
        let rows = object.signals + object.wet.count;
        let count = (0..rows).filter(|&row| differs(row)).count();
        if !object.sounds || count == 0 {
            return;
        }
        // A row alone is of the quantiser of the others.
        let alike = same || now.is_silent();
        if alike {
            let quantiser = other.quantiser;
            let step = quantiser.step();
            for (at, value) in self.room.values.iter_mut().enumerate() {
                *value = now.values(at % object.signals)[at / object.signals];
            }
            object.slopes(&mut self.room, step);
            let known = known.filter(|known| known.quantiser == other.quantiser);
            for index in (0..rows).filter(|&row| differs(row)) {
                let had = now.values(index);
                let row = object.row_problem(index, &had, quantiser, &self.room.slopes);
                let less = row.error(&had) - row.error(&other.values(index));
                let taken = |row: &ObjectRows| {
                    let values = row.row(index).map(|row| row.values);
                    let known = known.map(|known| known.values(index));
                    values.map_or(Taken::default(), |values| {
                        object
                            .steps(index, quantiser)
                            .taken(known.as_ref(), &values)
                    })
                };
                self.moves[o][index] = (less, self.taken[o].with(taken(now), taken(other)));
            }
        }
        if !alike || count > 1 {
            let Room {
                off, rows: room, ..
            } = &mut self.room;
            let error = object.error(now, off);
            room[0].copy(other);
            let less = error - object.error(&room[0], off);
            self.moves[o][object.signals + object.wet.count] = (less, room[0].code(known));
        }
    }

    /// Put in the row that makes up for the most error a bit of those left out
    /// that wanted more bits than there are, by the best gains of those it has
    /// room for. A price goes from many bits to none where what is between is
    /// worth less a bit. Whether there was one.
    fn squeeze(&mut self, before: Option<&Matrices>, most: usize) -> bool {
        let (chosen, over, room) = (&mut self.chosen, &self.over, &mut self.room);
        let bits = chosen.code(before);
        // One more in frequency, and in time.
        let left = [
            most.saturating_sub(bits.alone.min(bits.mixed + 1)),
            most.saturating_sub(bits.mixed + 1),
        ];
        if left[0].max(left[1]) < BANDS {
            return false;
        }
        let (mut value, mut best) = (LEAST_PRICE, None);
        for (o, object) in self.objects.iter().enumerate() {
            let rows = &chosen.objects[o];
            let held = before.map(|before| &before.objects[o]);
            let all = 0..object.signals + object.wet.count;
            let out = |&row: &usize| {
                let held = held.is_some_and(|held| held.row(row).is_some());
                rows.row(row).is_none() && (over.objects[o].row(row).is_some() || held)
            };
            if !object.sounds || !all.clone().any(|row| out(&row)) {
                continue;
            }
            // A row alone is of the quantiser of the others.
            let empty = rows.is_silent();
            for quantiser in [Quantiser::Fine, Quantiser::Coarse] {
                if !empty && quantiser != rows.quantiser {
                    continue;
                }
                for (at, value) in room.values.iter_mut().enumerate() {
                    *value = rows.values(at % object.signals)[at / object.signals];
                }
                let step = quantiser.step();
                object.slopes(room, step);
                let before = before.map(|before| &before.objects[o]);
                let before = before.filter(|before| before.quantiser == quantiser);
                for index in all.clone().filter(out) {
                    let steps = object.steps(index, quantiser);
                    let row = object.row_problem(index, &[0; BANDS], quantiser, &room.slopes);
                    // No codeword has less than a bit.
                    if !row.can_save(value * BANDS as f64) {
                        continue;
                    }
                    let now = object.rounded(index, quantiser);
                    let known = before.map(|before| before.values(index));
                    for (known, left) in [None, known]
                        .into_iter()
                        .zip(left)
                        .take(1 + usize::from(known.is_some()))
                    {
                        let found = row.within(&now, steps, known, left, &mut self.paths);
                        let Some(values) = found else { continue };
                        let taken = steps.row_bits(known.as_ref(), &values);
                        let each = -row.error(&values) / taken as f64;
                        if each > value {
                            (value, best) = (each, Some((o, index, quantiser, values)));
                        }
                    }
                }
            }
        }
        let Some((o, index, quantiser, values)) = best else {
            return false;
        };
        chosen.objects[o].quantiser = quantiser;
        *chosen.objects[o].row_mut(index) = Some(Row {
            values,
            in_time: false,
        });
        true
    }
}

/// What the gains of an object are chosen by.
#[derive(Clone, Debug)]
struct Object {
    signals: usize,
    wet: Wet,
    /// How much of an error in each band is heard.
    weight: [f64; BANDS],
    /// How loud it is in each band. Nothing is chosen for one that is silent.
    loudness: [f64; BANDS],
    sounds: bool,
    /// The error of a gain, with each other: in each band against how loud it
    /// is. By band, and in a band by signal.
    own: Vec<f64>,
    best: Vec<f64>,
    /// `best` rounded, for each quantiser, and the slopes of the error there.
    rounded: [Vec<i8>; 2],
    slopes: [Vec<f64>; 2],
    /// For each quantiser, of each row what its gains have in common.
    rows: [Vec<Own>; 2],
    /// Of the same for the fine one, for each signal: [`Depth`].
    depths: Vec<Depth>,
}

/// What an object wants of the decorrelators: rows after those of the signals. An
/// error in one adds to that of no other, nor of another band.
#[derive(Clone, Debug)]
struct Wet {
    count: usize,
    /// For each decorrelator, band by band: [`Wanted`], as it is heard.
    worth: Vec<f64>,
    best: Vec<f64>,
}

/// A price of a bit, and what all there is to write costs by it: by quantiser, a
/// row of a signal and one of a decorrelator.
struct Prices {
    bit: f64,
    dry: [Priced; 2],
    wet: [Priced; 2],
}

impl Prices {
    fn new(bit: f64) -> Self {
        let both = [Quantiser::Fine, Quantiser::Coarse];
        Self {
            bit,
            dry: both.map(|quantiser| Priced::new(quantiser.dry(), bit)),
            wet: both.map(|quantiser| Priced::new(quantiser.wet(), bit)),
        }
    }
}

impl Object {
    /// Take the objects of a problem.
    fn set_all(objects: &mut [Self], problem: &Problem, works: &mut [Work]) {
        let signals = problem.signals;
        for (object, best) in objects.iter_mut().zip(&problem.best) {
            object.best.copy_from_slice(best);
            object.loudness = std::array::from_fn(|band| {
                let range = band * signals..(band + 1) * signals;
                let gains = &best[range.clone()];
                let rows = range.clone().zip(gains).map(|(row, gain)| {
                    let own = &problem.own.row(row)[range.clone()];
                    gain * own.iter().zip(gains).map(|(a, b)| a * b).sum::<f64>()
                });
                rows.sum::<f64>().max(0.0)
            });
            object.sounds = object.loudness.iter().sum::<f64>() > SILENCE;
        }
        let all: [f64; BANDS] =
            std::array::from_fn(|band| objects.iter().map(|object| object.loudness[band]).sum());
        let floor = FLOOR * all.iter().fold(0f64, |a, &b| a.max(b));
        each_two(objects, works, |_, object, Work { room, .. }| {
            if !object.sounds {
                return;
            }
            // What is heard of an error is between what its own band of the
            // object hides and what that band of all the objects does.
            let weight: [f64; BANDS] = std::array::from_fn(|band| {
                let all = all[band] + floor;
                ((object.loudness[band] + FLOOR * all) * all).powf(-2.0 * HIDING)
            });
            object.weight = weight;
            for (row, own) in object.own.chunks_exact_mut(object.best.len()).enumerate() {
                // The lesser of the two between bands: the error is then that
                // of their sum, and what the quieter one hides less besides.
                // A sound that is in both by synthesis is one sound, and what
                // little the quieter has of it makes up for none of the other.
                let this = weight[row / signals];
                let products = problem.own.row(row).iter().enumerate();
                for (own, (column, product)) in own.iter_mut().zip(products) {
                    *own = product * this.min(weight[column / signals]);
                }
            }
            for quantiser in [Quantiser::Fine, Quantiser::Coarse] {
                object.round(quantiser, room);
                object.rounded[quantiser as usize].copy_from_slice(&room.values);
                object.slopes(room, quantiser.step());
                object.slopes[quantiser as usize].copy_from_slice(&room.slopes);
                object.take_rows(quantiser);
            }
            object.take_wet_rows();
            let rows = &object.rows[Quantiser::Fine as usize];
            for (depth, own) in object.depths.iter_mut().zip(rows) {
                *depth = Depth::of(own);
            }
        });
    }

    /// Have what the gains of each signal have in common.
    fn take_rows(&mut self, quantiser: Quantiser) {
        let step = quantiser.step();
        let (signals, order) = (self.signals, self.best.len());
        for (at, row) in self.own.chunks_exact(order).enumerate() {
            let (band, signal) = (at / signals, at % signals);
            let to = &mut self.rows[quantiser as usize][signal][band];
            for (to, own) in to.iter_mut().zip(row[signal..].iter().step_by(signals)) {
                *to = step * step * own;
            }
        }
    }

    /// And those of each decorrelator, once what they are worth is known.
    fn take_wet_rows(&mut self) {
        for quantiser in [Quantiser::Fine, Quantiser::Coarse] {
            let step = quantiser.step();
            let rows = &mut self.rows[quantiser as usize][self.signals..];
            for (row, worth) in rows.iter_mut().zip(self.wet.worth.chunks_exact(BANDS)) {
                for (band, worth) in worth.iter().enumerate() {
                    row[band][band] = step * step * worth;
                }
            }
        }
    }

    fn steps(&self, row: usize, quantiser: Quantiser) -> Steps {
        match row < self.signals {
            true => quantiser.dry(),
            false => quantiser.wet(),
        }
    }

    /// The best gains of a row, rounded.
    fn rounded(&self, row: usize, quantiser: Quantiser) -> Values {
        match row.checked_sub(self.signals) {
            None => std::array::from_fn(|band| {
                self.rounded[quantiser as usize][band * self.signals + row]
            }),
            Some(wet) => std::array::from_fn(|band| {
                let steps = self.steps(row, quantiser);
                let largest = f64::from(steps.largest());
                let value = self.wet.best[wet * BANDS + band] / steps.step();
                nearest(value, largest)
            }),
        }
    }

    /// What is heard of what the decorrelators miss.
    fn wet_error(&self, rows: &ObjectRows) -> f64 {
        let wanted = self.wet.worth.iter().zip(&self.wet.best).enumerate();
        wanted
            .map(|(at, (worth, best))| {
                let gain = rows.gain(self.signals + at / BANDS, at % BANDS);
                worth * (gain - best).powi(2)
            })
            .sum()
    }

    fn row(&self, row: usize) -> &[f64] {
        &self.own[row * self.best.len()..][..self.best.len()]
    }

    /// Half the slope of the error with each gain, a step long.
    fn slopes(&self, room: &mut Room, step: f64) {
        let Room {
            values,
            slopes,
            off,
            ..
        } = room;
        for ((off, &value), best) in off.iter_mut().zip(&*values).zip(&self.best) {
            *off = f64::from(value) * step - best;
        }
        times(&self.own, off, |at, sum| slopes[at] = step * sum);
    }

    /// Have a gain be another, and the slopes what they are then.
    fn change(&self, at: usize, by: f64, step: f64, slopes: &mut [f64]) {
        for (slope, own) in slopes.iter_mut().zip(self.row(at)) {
            *slope += by * step * step * own;
        }
    }

    /// The best gains to the nearest step, then each to the best step for what
    /// the others are.
    fn round(&self, quantiser: Quantiser, room: &mut Room) {
        let step = quantiser.step();
        let largest = f64::from(quantiser.largest());
        let nearest = |gain: f64| nearest(gain, largest);
        for (value, gain) in room.values.iter_mut().zip(&self.best) {
            *value = nearest(gain / step);
        }
        self.slopes(room, step);
        let Room { values, slopes, .. } = room;
        for _ in 0..FIRST_ROUNDS {
            let mut same = true;
            for at in 0..values.len() {
                let own = step * step * self.row(at)[at];
                if own <= 0.0 {
                    continue;
                }
                let value = nearest(f64::from(values[at]) - slopes[at] / own);
                if value != values[at] {
                    self.change(at, f64::from(value - values[at]), step, slopes);
                    values[at] = value;
                    same = false;
                }
            }
            if same {
                break;
            }
        }
    }

    /// What is heard of the error of rows. `off` is room for their gains.
    fn error(&self, rows: &ObjectRows, off: &mut [f64]) -> f64 {
        for (at, (off, best)) in off.iter_mut().zip(&self.best).enumerate() {
            *off = rows.gain(at % self.signals, at / self.signals) - best;
        }
        let mut dry = 0.0;
        times(&self.own, off, |at, sum| dry += off[at] * sum);
        dry + self.wet_error(rows)
    }

    /// The share of what the best gains make of the object that the gains of the
    /// signals in some rows would, were they all as much larger or smaller as is
    /// best: whether they are of the right signals, however loud. `gains` is room
    /// for them.
    fn reached(&self, rows: &ObjectRows, gains: &mut [f64]) -> f64 {
        for (at, gain) in gains.iter_mut().enumerate() {
            *gain = rows.gain(at % self.signals, at / self.signals);
        }
        let (mut made, mut common, mut whole) = (0.0, 0.0, 0.0);
        let products = self.own.chunks_exact(gains.len());
        for ((row, gain), best) in products.zip(&*gains).zip(&self.best) {
            let with = product(row, gains);
            made += gain * with;
            common += best * with;
            whole += best * product(row, &self.best);
        }
        match made > 0.0 && common > 0.0 && whole > 0.0 {
            true => common * common / (made * whole),
            false => 0.0,
        }
    }

    /// The rows for a price of a bit, by whichever quantiser is better.
    fn choose(
        &self,
        before: Option<&ObjectRows>,
        prices: &Prices,
        room: &mut Room,
        mut kept: Option<&mut [Kept; 2]>,
        chosen: &mut ObjectRows,
    ) {
        let [fine, coarse] = [Quantiser::Fine, Quantiser::Coarse].map(|quantiser| {
            let kept = kept.as_mut().map(|kept| &mut kept[quantiser as usize]);
            self.choose_by(quantiser, before, prices, room, kept)
        });
        chosen.copy(&room.rows[usize::from(coarse < fine)]);
    }

    /// Choose the rows by one quantiser, and give their cost. Those of the signals
    /// are what was kept, if they were found before.
    fn choose_by(
        &self,
        quantiser: Quantiser,
        before: Option<&ObjectRows>,
        prices: &Prices,
        room: &mut Room,
        kept: Option<&mut Kept>,
    ) -> f64 {
        let in_time = before.is_some();
        let before = before.filter(|before| before.quantiser == quantiser);
        let dry = match kept {
            Some(kept) if kept.found => {
                let rows = &mut room.rows[quantiser as usize];
                rows.quantiser = quantiser;
                rows.rows.copy_from_slice(&kept.rows);
                kept.cost
            }
            kept => {
                let cost = self.choose_dry(quantiser, before, prices, in_time, room);
                if let Some(kept) = kept {
                    kept.rows
                        .copy_from_slice(&room.rows[quantiser as usize].rows);
                    (kept.cost, kept.found) = (cost, true);
                }
                cost
            }
        };
        dry + self.choose_wet(quantiser, before, prices, in_time, room)
    }

    /// Those of the signals. `before` is by the same quantiser.
    fn choose_dry(
        &self,
        quantiser: Quantiser,
        before: Option<&ObjectRows>,
        prices: &Prices,
        in_time: bool,
        room: &mut Room,
    ) -> f64 {
        let step = quantiser.step();
        room.values
            .copy_from_slice(&self.rounded[quantiser as usize]);
        room.slopes
            .copy_from_slice(&self.slopes[quantiser as usize]);
        let Room {
            values,
            slopes,
            rows,
            ..
        } = room;
        let chosen = &mut rows[quantiser as usize];
        chosen.quantiser = quantiser;
        let mut bits = 0.0;
        for round in 0..ROUNDS {
            let mut same = round > 0;
            bits = 0.0;
            for signal in 0..self.signals {
                let old: Values = std::array::from_fn(|b| values[b * self.signals + signal]);
                let problem = self.row_problem(signal, &old, quantiser, slopes);
                let tried = problem.solve(
                    &old,
                    &prices.dry[quantiser as usize],
                    before.map(|before| before.values(signal)),
                    prices.bit,
                    in_time,
                );
                let new = tried.row.map_or([0; BANDS], |row| row.values);
                bits += tried.cost - tried.error;
                chosen.rows[signal] = tried.row;
                let mut changes = [(0.0, &[][..]); BANDS];
                let mut count = 0;
                for band in 0..BANDS {
                    if new[band] != old[band] {
                        let at = band * self.signals + signal;
                        let by = f64::from(new[band]) - f64::from(old[band]);
                        changes[count] = (by * step * step, self.row(at));
                        count += 1;
                        values[at] = new[band];
                        same = false;
                    }
                }
                add_rows(slopes, &changes[..count]);
            }
            if same {
                break;
            }
        }
        let off = values.iter().zip(&self.best).zip(&*slopes);
        let error: f64 = off
            .map(|((&value, best), slope)| (f64::from(value) - best / step) * slope)
            .sum();
        error + bits
    }

    /// Those of the decorrelators.
    fn choose_wet(
        &self,
        quantiser: Quantiser,
        before: Option<&ObjectRows>,
        prices: &Prices,
        in_time: bool,
        room: &mut Room,
    ) -> f64 {
        let Room { slopes, rows, .. } = room;
        let chosen = &mut rows[quantiser as usize];
        let mut bits = 0.0;
        for wet in self.signals..self.signals + self.wet.count {
            let problem = self.row_problem(wet, &[0; BANDS], quantiser, slopes);
            let now = self.rounded(wet, quantiser);
            // None is of the least error and of the fewest bits.
            if now == [0; BANDS] {
                chosen.wet[wet - self.signals] = None;
                continue;
            }
            let before = before.map(|before| before.values(wet));
            let priced = &prices.wet[quantiser as usize];
            let tried = problem.solve(&now, priced, before, prices.bit, in_time);
            bits += tried.cost - tried.error;
            chosen.wet[wet - self.signals] = tried.row;
        }
        self.wet_error(chosen) + bits
    }

    /// Of the row of a signal that has these values, or of a decorrelator, for
    /// which neither they nor the slopes matter. Of which quantiser the slopes are.
    fn row_problem(
        &self,
        row: usize,
        values: &Values,
        quantiser: Quantiser,
        slopes: &[f64],
    ) -> RowProblem<'_> {
        let own = &self.rows[quantiser as usize][row];
        if let Some(wet) = row.checked_sub(self.signals) {
            let step = quantiser.step();
            let worth = &self.wet.worth[wet * BANDS..][..BANDS];
            let best = &self.wet.best[wet * BANDS..][..BANDS];
            let slope = std::array::from_fn(|band| -step * worth[band] * best[band]);
            return RowProblem {
                own,
                slope,
                depth: None,
                scale: 1.0,
            };
        }
        let mut slope = with(own, values);
        for (slope, of_all) in slope
            .iter_mut()
            .zip(slopes[row..].iter().step_by(self.signals))
        {
            *slope = of_all - *slope;
        }
        RowProblem {
            own,
            slope,
            depth: Some(&self.depths[row]),
            scale: (quantiser.step() / Quantiser::Fine.step()).powi(2),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ajoc::Point;
    use crate::estimate::{Estimator, Square};
    use crate::testing::Noise;
    use std::ops::Range;

    /// The bands that sound where all there is to write is gone through. The
    /// others cost bits alone.
    const SOUNDING: [usize; 2] = [3, 7];

    /// The most bits over the header.
    const MOST: usize = 110;

    /// The fewest bits to each value of a row: from its first band to the first
    /// that sounds, and from there to the other.
    struct Cheapest {
        quantiser: Quantiser,
        to: Vec<usize>,
        across: Vec<Vec<usize>>,
    }

    impl Cheapest {
        fn new(quantiser: Quantiser) -> Self {
            let steps = quantiser.dry();
            let all = || -quantiser.largest()..=quantiser.largest();
            let above = |from: Vec<usize>| -> Vec<usize> {
                let least = |to: i8| {
                    let ways = all().zip(&from);
                    let ways =
                        ways.map(|(below, bits)| bits + usize::from(steps.above_bits(below, to)));
                    ways.min()
                };
                all().filter_map(least).collect()
            };
            let first = all().map(|to| usize::from(steps.first_bits(to)));
            let to = (0..SOUNDING[0]).fold(first.collect(), |bits, _| above(bits));
            let across = all().map(|from| {
                let here = all()
                    .map(|to| if to == from { 0 } else { 10_000 })
                    .collect();
                (SOUNDING[0]..SOUNDING[1]).fold(here, |bits, _| above(bits))
            });
            let across = across.collect();
            Self {
                quantiser,
                to,
                across,
            }
        }

        /// What a row of these gains takes at least.
        fn taken(&self, [low, high]: [i8; 2], before: Option<&Values>) -> Taken {
            let at = |value: i8| (value + self.quantiser.largest()) as usize;
            // The same again is one bit.
            let rest = BANDS - 1 - SOUNDING[1];
            let alone = self.to[at(low)] + self.across[at(low)][at(high)] + rest;
            let later = before.map_or(alone, |before| {
                let bits = |(&band, value)| self.quantiser.dry().later_bits(before[band], value);
                let sounding = SOUNDING.iter().zip([low, high]).map(bits);
                sounding.map(usize::from).sum::<usize>() + BANDS - SOUNDING.len()
            });
            Taken {
                alone,
                mixed: 1 + later.min(alone),
            }
        }
    }

    /// The least error by the bits it takes, with no row in time and with some.
    type Least = [[f64; MOST + 1]; 2];

    /// Of all the rows an object can have.
    fn least_of(object: &Object, before: Option<&ObjectRows>, cheapest: &[Cheapest; 2]) -> Least {
        let signals = object.signals;
        let at = |i: usize| SOUNDING[i / signals] * signals + i % signals;
        let mut least = [[f64::INFINITY; MOST + 1]; 2];
        for of in cheapest {
            let (quantiser, step) = (of.quantiser, of.quantiser.step());
            // Far over the gains that are wanted of two signals.
            let far = match (signals, quantiser) {
                (1, _) => quantiser.largest(),
                (_, Quantiser::Fine) => 32,
                (_, Quantiser::Coarse) => 18,
            };
            let none = ([0.0; 2], Taken::default());
            let rows = |signal: usize| -> Vec<([f64; 2], Taken)> {
                let before = before.filter(|before| before.quantiser == quantiser);
                let before = before.map(|before| before.values(signal));
                let pairs = (-far..=far).flat_map(|low| (-far..=far).map(move |high| [low, high]));
                let rows = pairs.map(|pair| {
                    let gains = pair.map(|value| f64::from(value) * step);
                    (gains, of.taken(pair, before.as_ref()))
                });
                let rows = rows.filter(|(_, taken)| taken.least() <= MOST);
                std::iter::once(none).chain(rows).collect()
            };
            let second = if signals == 2 { rows(1) } else { vec![none] };
            for (a, a_taken) in rows(0) {
                for (b, b_taken) in &second {
                    let gains = match signals {
                        1 => [a[0], a[1], 0.0, 0.0],
                        _ => [a[0], b[0], a[1], b[1]],
                    };
                    let mut error = 0.0;
                    for i in 0..2 * signals {
                        let off = |i: usize| gains[i] - object.best[at(i)];
                        let own = object.row(at(i));
                        let below: f64 = (0..i).map(|j| 2.0 * own[at(j)] * off(j)).sum();
                        error += off(i) * (own[at(i)] * off(i) + below);
                    }
                    let taken = b_taken.with(Taken::default(), a_taken);
                    for (least, bits) in least.iter_mut().zip([taken.alone, taken.mixed]) {
                        if let Some(least) = least.get_mut(bits) {
                            *least = least.min(error);
                        }
                    }
                }
            }
        }
        least
    }

    /// Of all the matrices there are in so many bits over the header.
    fn least(
        objects: &[Object],
        before: Option<&Matrices>,
        cheapest: &[Cheapest; 2],
        most: usize,
    ) -> f64 {
        let mut all = [[f64::INFINITY; MOST + 1]; 2];
        all.iter_mut().for_each(|all| all[0] = 0.0);
        for (o, object) in objects.iter().enumerate() {
            let of = least_of(object, before.map(|before| &before.objects[o]), cheapest);
            for (all, of) in all.iter_mut().zip(of) {
                let mut sum = [f64::INFINITY; MOST + 1];
                for (a, x) in all.iter().enumerate() {
                    for (sum, y) in sum[a..].iter_mut().zip(of) {
                        *sum = sum.min(x + y);
                    }
                }
                *all = sum;
            }
        }
        let ways = &all[..1 + usize::from(before.is_some())];
        let errors = ways.iter().flat_map(|way| &way[..=most]);
        errors.fold(f64::INFINITY, |a, &b| a.min(b))
    }

    /// Products of signals in the bands that sound, more or less alike.
    fn products(signals: usize, sounds: &dyn Fn(usize) -> bool, source: &mut Noise) -> Square {
        let alike = (source.next() + 1.0) / 2.0;
        let common: [f64; 6] = std::array::from_fn(|_| source.next());
        let mut sound = |at: usize| -> [f64; 6] {
            let level = 1.3 + source.next();
            let level = if sounds(at / signals) { level } else { 0.0 };
            common.map(|x| level * (alike * x + (1.0 - alike) * source.next()))
        };
        let sounds: Vec<_> = (0..signals * BANDS).map(&mut sound).collect();
        let product = |a: &[f64; 6], b: &[f64; 6]| a.iter().zip(b).map(|(a, b)| a * b).sum();
        let rows = sounds.iter();
        let values = rows.flat_map(|a| sounds.iter().map(move |b| product(a, b)));
        Square::of(sounds.len(), values.collect())
    }

    /// Sets of the held rows, as they are, that would have been better, in so many
    /// frames, and by how much of the error of silence at most.
    #[derive(Debug, Default)]
    struct Subsets {
        frames: usize,
        better: usize,
        most: f64,
        /// Frames where rows were tried with some in time and with none.
        both: usize,
    }

    /// Go through frames whose gains stay, shrink, change sign, fall to nothing,
    /// come back and jump, in few bits or enough, the same for each or not, with
    /// and without a frame before. Checks what [`Trellis::choose`] says of the
    /// error. Gives how far each is over the least there is, if that is looked
    /// for, by the error of silence.
    fn go_through(
        seeds: Range<u64>,
        exhaustive: bool,
        decorrelators: usize,
        subsets: &mut Subsets,
    ) -> Vec<f64> {
        let cheapest = [Quantiser::Fine, Quantiser::Coarse].map(Cheapest::new);
        let mut gaps = Vec::new();
        for seed in seeds {
            let mut source = Noise::new(1000 + seed);
            let below = |n: usize, source: &mut Noise| {
                ((source.next() + 1.0) / 2.0 * n as f64) as usize % n
            };
            let signals = 1 + below(2, &mut source);
            let count = 1 + below(3, &mut source);
            let all_sound = !exhaustive && below(2, &mut source) == 0;
            let sounds = |band: usize| all_sound || SOUNDING.contains(&band);
            let steady = 8 + below(MOST - 8, &mut source);
            let same = below(3, &mut source) > 0;
            let header = Matrices::header_bits(signals, count, decorrelators);
            let silent = Matrices::silent(signals, count).with_decorrelators(decorrelators);
            let mut trellis = Trellis::new(signals, count, decorrelators);
            let mut held = silent.clone();
            let mut problem = Problem {
                signals,
                point: Point::RAMP,
                own: products(signals, &sounds, &mut source),
                best: vec![vec![0.0; signals * BANDS]; count],
            };
            for frame in 0..8 {
                if below(4, &mut source) == 0 {
                    problem.own = products(signals, &sounds, &mut source);
                }
                for gains in &mut problem.best {
                    let kind = below(7, &mut source);
                    let flat = (1.0 + 1.5 * source.next()) / signals as f64;
                    for gain in gains {
                        let other = 1.4 / signals as f64 * source.next();
                        *gain = match kind {
                            0 => *gain,
                            1 => 0.6 * *gain,
                            2 => -*gain,
                            3 => 0.0,
                            4 => *gain + 0.1 * other,
                            5 => flat,
                            _ => other,
                        };
                    }
                }
                let other = 8 + below(MOST - 8, &mut source);
                let most = if same { steady } else { other };
                let before = (below(4, &mut source) > 0).then_some(&held);
                if decorrelators == 0 {
                    // What there would be with room for any is the same in just enough,
                    // and is what is wanted in fewer.
                    let all = trellis.choose(&problem, None, before, 10_000);
                    let ample = trellis.chosen.clone();
                    assert_eq!(ample.bits(before), all, "seed {seed}, frame {frame}");
                    assert_eq!(trellis.choose(&problem, None, before, all), all);
                    assert_eq!(trellis.chosen, ample, "seed {seed}, frame {frame}");
                    let wanted = trellis.choose(&problem, None, before, header + most);
                    assert_eq!(wanted, all, "seed {seed}, frame {frame}");
                } else {
                    // What is wanted of them, whatever anybody has missed.
                    trellis.set(&problem);
                    trellis.on.fill(true);
                    for object in &mut trellis.objects {
                        let Wet { worth, best, .. } = &mut object.wet;
                        for gain in best {
                            *gain = 0.5 * source.next();
                        }
                        let sounds = below(3, &mut source) > 0;
                        for worth in worth {
                            *worth = f64::from(u8::from(sounds)) * (1.0 + source.next());
                        }
                        object.take_wet_rows();
                    }
                    for matrices in [
                        &mut trellis.chosen,
                        &mut trellis.fitting,
                        &mut trellis.over,
                        &mut trellis.alone,
                    ] {
                        matrices.enabled.fill(true);
                    }
                    let wanted = trellis.at(before, LEAST_PRICE);
                    trellis.settle(before, header + most, wanted);
                }
                let chosen = trellis.chosen.clone();
                assert!(chosen.bits(before) <= header + most);
                for (rows, object) in chosen.objects.iter().zip(&trellis.objects) {
                    assert!(object.sounds || rows.is_silent(), "rows of silence");
                }
                // By a price alone, of rows with some in time and rows without, if both were
                // tried, the better are taken.
                let price = LEAST_PRICE * 10f64.powf(2.0 + 2.0 * source.next());
                let untried = Some(Row {
                    values: [1; BANDS],
                    in_time: true,
                });
                for rows in &mut trellis.alone.objects {
                    rows.rows.fill(untried);
                }
                trellis.alone.enabled.fill(true);
                trellis.chosen.enabled.fill(true);
                trellis.at(before, price);
                let cost = |trellis: &mut Trellis| {
                    trellis.error() + price * trellis.chosen.code(before).least() as f64
                };
                let found = cost(&mut trellis);
                if trellis.alone.objects[0].rows[0] != untried {
                    trellis.chosen.clone_from(&trellis.alone);
                    let other = cost(&mut trellis);
                    assert!(found <= other + 1e-9 * other, "{found} for {other}");
                    subsets.both += 1;
                }

                let mut error = |matrices: &Matrices| {
                    trellis.chosen.clone_from(matrices);
                    trellis.error()
                };
                let (found, none) = (error(&chosen), error(&silent));
                let at = format!("seed {seed}, frame {frame}: {found}");
                assert!(found <= none, "{at} for {none} of silence");
                if let Some(before) = before {
                    let mut whole = before.clone();
                    for (rows, object) in whole.objects.iter_mut().zip(&trellis.objects) {
                        if !object.sounds {
                            rows.clear();
                        }
                    }
                    let each = signals + decorrelators;
                    let rows = each * count;
                    for set in 1..1u32 << rows {
                        let mut some = whole.clone();
                        for row in (0..rows).filter(|row| set >> row & 1 == 0) {
                            *some.objects[row / each].row_mut(row % each) = None;
                        }
                        if some.code(Some(before)).least() > header + most {
                            continue;
                        }
                        trellis.chosen.clone_from(&some);
                        let of = trellis.error();
                        if set + 1 == 1 << rows {
                            assert!(found <= of, "{at} for {of} of what was held");
                        }
                        subsets.better += usize::from(found > of);
                        subsets.most = subsets.most.max((found - of) / none);
                    }
                    subsets.frames += 1;
                    for (rows, held) in trellis.chosen.objects.iter_mut().zip(&whole.objects) {
                        rows.copy(held);
                        rows.clear();
                    }
                    trellis.over.clone_from(&whole);
                    trellis.chosen.enabled.clone_from(&whole.enabled);
                    trellis.fill(Some(before), header + most);
                    let of = trellis.error();
                    assert!(found <= of, "{at} for {of} of some of what was held");
                }
                if exhaustive && trellis.objects.iter().all(|object| object.sounds) {
                    let least = least(&trellis.objects, before, &cheapest, most);
                    assert!(
                        found >= least - 1e-6 * none,
                        "{at} under the least, {least}"
                    );
                    gaps.push((found - least) / none);
                }
                held = chosen;
            }
        }
        gaps.sort_by(f64::total_cmp);
        gaps
    }

    fn quantile(gaps: &[f64], share: f64) -> f64 {
        gaps[((gaps.len() - 1) as f64 * share) as usize]
    }

    /// Objects of one signal that want these gains, the first of them `held` in
    /// every band until now.
    fn choose_after(held: f64, best: Vec<Vec<f64>>, most: usize) -> (Trellis, Matrices) {
        let quantiser = Quantiser::Coarse;
        let mut before = Matrices::silent(1, best.len());
        before.objects[0].quantiser = quantiser;
        before.objects[0].rows[0] = Some(Row {
            values: [(held / quantiser.step()).round() as i8; BANDS],
            in_time: false,
        });
        let mut own = vec![0.0; BANDS * BANDS];
        own.iter_mut().step_by(BANDS + 1).for_each(|own| *own = 1.0);
        let mut trellis = Trellis::new(1, best.len(), 0);
        let most = Matrices::header_bits(1, best.len(), 0) + most;
        let problem = Problem {
            signals: 1,
            point: Point::RAMP,
            own: Square::of(BANDS, own),
            best,
        };
        trellis.choose(&problem, None, Some(&before), most);
        (trellis, before)
    }

    /// One that is not worth its bits at the price of the frame is worth those
    /// that are left.
    #[test]
    fn a_row_that_was_held_is_put_in_where_there_is_room() {
        let up_and_down = (0..BANDS).map(|band| [1.5, -0.8][band % 2]).collect();
        let (trellis, _) = choose_after(0.5, vec![vec![0.15; BANDS], up_and_down], 90);
        assert!(trellis.chosen.objects[0].rows[0].is_some());
    }

    /// Few bits go from what was held a part of the way to what is wanted, where
    /// that is nearer to nothing.
    #[test]
    fn a_row_with_little_room_can_have_what_was_held() {
        let (mut trellis, before) = choose_after(-2.0, vec![vec![-1.2; BANDS]], 15);
        let found = trellis.error();
        trellis.chosen.clone_from(&before);
        assert!(found < 0.99 * trellis.error());
    }

    /// In frames whose bits are few and in those that have enough.
    #[test]
    fn nothing_held_and_no_silence_is_better_than_what_is_chosen() {
        let mut subsets = Subsets::default();
        go_through(0..4000, false, 0, &mut subsets);
        assert!(subsets.both > 1000, "{subsets:?}");
    }

    /// Nor with rows of decorrelators beside those of signals.
    #[test]
    fn nor_where_decorrelators_share_the_bits() {
        for decorrelators in [1, 2] {
            go_through(0..500, false, decorrelators, &mut Subsets::default());
        }
    }

    /// Held gains of the signals can be the best without those of a decorrelator, that
    /// nothing is wanted of any more.
    #[test]
    fn what_was_held_of_decorrelators_is_not_kept_with_the_rest() {
        let step = Quantiser::Fine.step();
        let of = |value| {
            Some(Row {
                values: [value; BANDS],
                in_time: false,
            })
        };
        let mut before = Matrices::silent(1, 2).with_decorrelators(1);
        before.enabled[0] = true;
        before.objects[0].rows[0] = of(1);
        before.objects[1].rows[0] = of(10);
        let mut without = before.clone();
        before.objects[0].wet[0] = of(5);
        let mut own = vec![0.0; BANDS * BANDS];
        own.iter_mut().step_by(BANDS + 1).for_each(|own| *own = 1.0);
        let problem = Problem {
            signals: 1,
            point: Point::RAMP,
            own: Square::of(BANDS, own),
            best: vec![vec![0.5001 * step; BANDS], vec![10.0 * step; BANDS]],
        };
        let mut trellis = Trellis::new(1, 2, 1);
        let bits = trellis.choose(&problem, None, Some(&before), 1000);
        assert_eq!(bits, without.code(Some(&before)).least());
        assert_eq!(trellis.chosen, without);
    }

    /// One that a decoder has on stays on, and is paid for, where nothing is chosen.
    #[test]
    fn silence_pays_for_the_decorrelators_that_stay_on() {
        let mut own = vec![0.0; BANDS * BANDS];
        own.iter_mut().step_by(BANDS + 1).for_each(|own| *own = 1.0);
        let problem = Problem {
            signals: 1,
            point: Point::RAMP,
            own: Square::of(BANDS, own),
            best: vec![vec![0.01; BANDS]],
        };
        let mut trellis = Trellis::new(1, 1, 2);
        trellis.set(&problem);
        trellis.on[1] = true;
        trellis.chosen.objects[0].rows[0] = Some(Row {
            values: [9; BANDS],
            in_time: false,
        });
        trellis.guard(None, usize::MAX);
        let mut silent = Matrices::silent(1, 1).with_decorrelators(2);
        silent.enabled[1] = true;
        assert_eq!(trellis.chosen, silent);
        let taken = bits(&mut trellis.chosen, &trellis.on, None);
        assert_eq!(taken.least(), silent.bits(None));
    }

    /// No bits are left with those that came to no row in the bits there are.
    #[test]
    fn what_a_decorrelator_does_not_take_is_spent() {
        let silent = Matrices::silent(1, 4).with_decorrelators(3);
        let mut fewer = 0;
        for seed in 0..60 {
            let mut source = Noise::new(seed);
            let mut noise = || -> Vec<f32> {
                let samples = (0..4 * 2048).map(|_| (0.3 * source.next()) as f32);
                samples.collect()
            };
            let objects = [noise(), noise(), noise(), noise()];
            let of = |n: usize| objects.iter().map(|object| object[n]).sum();
            let sum: Vec<f32> = (0..4 * 2048).map(of).collect();
            let mut estimator = Estimator::new(1, 4, true, None);
            estimator.push(&[&sum], &[], &objects.each_ref().map(|pcm| &pcm[..]));
            let (problem, heard) = estimator.problem(&vec![vec![0.0; BANDS]; 4]);
            let heard = heard.expect("they are kept");
            let mut trellis = Trellis::new(1, 4, 3);
            trellis.set(problem);
            trellis.at(None, LEAST_PRICE);
            let weights: Vec<_> = trellis.objects.iter().map(|x| x.weight).collect();
            let mut filling = Filling::new(4, 3);
            let wanted = filling.wanted(heard, &silent, &trellis.chosen, &weights);
            trellis.fill_in(Some(wanted));
            for most in [120, 150, 200] {
                trellis.chosen.enabled.fill(true);
                trellis.over.enabled.fill(true);
                trellis.fitting.enabled.fill(true);
                trellis.search(None, most);
                let chosen = &trellis.chosen;
                assert!(chosen.bits(None) <= most);
                for d in 0..3 {
                    let row = chosen.objects.iter().any(|rows| rows.wet[d].is_some());
                    assert_eq!(chosen.enabled[d], row, "{seed}, {most} bits");
                    fewer += usize::from(!row);
                }
                let now = chosen.clone();
                trellis.fill(None, most);
                assert!(!trellis.squeeze(None, most));
                assert_eq!(trellis.chosen, now, "{seed}, {most} bits");
            }
        }
        assert!(fewer > 20, "{fewer}");
    }

    /// What is wanted of a decorrelator can come to no row. It is then not paid for, and
    /// what there would be with room for any is the same in just enough.
    #[test]
    fn a_decorrelator_without_a_row_takes_no_bits() {
        let silent = Matrices::silent(1, 2).with_decorrelators(2);
        for seed in 0..60 {
            let mut source = Noise::new(seed);
            let mut noise = || -> Vec<f32> {
                let samples = (0..4 * 2048).map(|_| (0.3 * source.next()) as f32);
                samples.collect()
            };
            let objects = [noise(), noise()];
            let both = objects[0].iter().zip(&objects[1]);
            let sum: Vec<f32> = both.map(|(a, b)| a + b).collect();
            let mut estimator = Estimator::new(1, 2, true, None);
            estimator.push(&[&sum], &[], &objects.each_ref().map(|pcm| &pcm[..]));
            let (problem, heard) = estimator.problem(&vec![vec![0.0; BANDS]; 2]);
            let heard = heard.map(|heard| (heard, &silent));
            let mut trellis = Trellis::new(1, 2, 2);
            let wanted = trellis.choose(problem, heard, None, 10_000);
            let ample = trellis.chosen.clone();
            let again = trellis.choose(problem, heard, None, wanted);
            assert_eq!((again, &trellis.chosen), (wanted, &ample), "{seed}");
        }
    }

    /// With what the decorrelators are to fill in, by the sums of sounds that start, stop
    /// and move: in the bits there are, and with no more error than without any.
    #[test]
    fn decorrelators_are_given_what_is_heard_least() {
        const FRAME: usize = 2048;
        let (signals, count, frames) = (2, 3, 10);
        let (mut few, mut filled, mut better, mut same) = (0, 0, 0, 0);
        for seed in 0..60 {
            let mut source = Noise::new(400 + seed);
            let mut noise = |level: f64| -> Vec<f32> {
                let samples = (0..frames * FRAME).map(|_| (level * source.next()) as f32);
                samples.collect()
            };
            // The third is silent up to a frame, and the second from another on.
            let mut objects = [noise(0.3), noise(0.2), noise(0.05)];
            objects[1][6 * FRAME + 700..].fill(0.0);
            objects[2][..3 * FRAME].fill(0.0);
            // The first goes from one signal to the other, and the second moves a little.
            let mixed = |signal: usize| -> Vec<f32> {
                let of = |n: usize| {
                    let there = usize::from(n > 4 * FRAME + 300) == signal;
                    let first = if there { objects[0][n] } else { 0.0 };
                    let moved = 0.2 * n as f32 / (frames * FRAME) as f32;
                    let second = [0.7 + moved, 0.7 - moved][signal];
                    first + second * objects[1][n] + objects[2][n]
                };
                (0..frames * FRAME).map(of).collect()
            };
            let downmix = [mixed(0), mixed(1)];
            let decorrelators = 1 + seed as usize % 2;
            let mut estimator = Estimator::new(signals, count, true, None);
            estimator.push(
                &downmix.each_ref().map(|pcm| &pcm[..]),
                &[],
                &objects.each_ref().map(|pcm| &pcm[..]),
            );
            let mut filling = Filling::new(count, decorrelators);
            let (mut trellis, mut dry) = [(); 2]
                .map(|()| Trellis::new(signals, count, decorrelators))
                .into();
            let mut held = Matrices::silent(signals, count).with_decorrelators(decorrelators);
            let header = Matrices::header_bits(signals, count, decorrelators);
            for frame in 0.. {
                if !estimator.ready() {
                    break;
                }
                let gains = |object: &ObjectRows| -> Vec<f64> {
                    let all = 0..signals * BANDS;
                    all.map(|at| object.gain(at % signals, at / signals))
                        .collect()
                };
                let gains: Vec<_> = held.objects.iter().map(gains).collect();
                let (problem, heard) = estimator.problem(&gains);
                let heard = heard.expect("they are kept");
                let before = (frame % 4 > 0).then_some(&held);
                let most = match (seed % 3, before) {
                    // All there is to have, then what the same again takes.
                    (0, None) => header + 4000,
                    (0, Some(before)) => before.bits(Some(before)).max(header + 20),
                    _ => header + [40, 150, 400, 4000][(frame + seed as usize) % 4],
                };
                let wet = |object: &ObjectRows| object.wet.iter().any(Option::is_some);
                let mut without = Vec::new();
                let wanted = trellis.choose(problem, Some((heard, &held)), before, most);
                let chosen = trellis.chosen.clone();
                assert!(chosen.bits(before) <= most);
                // Those there would be with room for any are the same in just enough.
                let all = trellis.choose(problem, Some((heard, &held)), before, 10_000);
                let ample = trellis.chosen.clone();
                assert_eq!(ample.bits(before), all, "{seed} {frame}");
                assert_eq!(wanted, all, "{seed} {frame}");
                trellis.choose(problem, Some((heard, &held)), before, all);
                assert_eq!(trellis.chosen, ample, "{seed} {frame}");
                trellis.choose(problem, Some((heard, &held)), before, most);
                assert_eq!(trellis.chosen, chosen);
                assert_eq!(chosen.point, problem.point);
                // Without what is heard nothing is left of what was, and what a decoder has
                // on is paid for.
                let mut fresh = Trellis::new(signals, count, decorrelators);
                for trellis in [&mut trellis.clone(), &mut fresh] {
                    let wanted = trellis.choose(problem, None, before, most);
                    let bits = trellis.chosen.bits(before);
                    assert!(bits <= most && bits <= wanted, "{seed} {frame}: {bits}");
                    assert!(trellis.chosen.objects.iter().all(|rows| !wet(rows)));
                    without.push(trellis.chosen.clone());
                }
                let fresh = without.pop();
                assert_eq!(without.pop(), fresh, "{seed} {frame}");
                if wanted <= most {
                    assert_eq!(chosen.bits(before), wanted);
                }
                for d in 0..decorrelators {
                    let row = chosen.objects.iter().any(|object| object.wet[d].is_some());
                    assert_eq!(chosen.enabled[d], held.enabled[d] || row, "{seed} {frame}");
                }
                for (rows, object) in chosen.objects.iter().zip(&trellis.objects) {
                    assert!(object.sounds || rows.is_silent(), "rows of silence");
                }
                if wanted > most {
                    dry.choose(problem, None, before, most);
                    let weights: Vec<_> = trellis.objects.iter().map(|x| x.weight).collect();
                    let mut error = |trellis: &mut Trellis, matrices: &Matrices| {
                        trellis.chosen.clone_from(matrices);
                        trellis.fill_in(None);
                        trellis.error() + filling.error(heard, &held, matrices, &weights)
                    };
                    let without = dry.chosen.clone();
                    let [with, without] = [&chosen, &without].map(|x| error(&mut trellis, x));
                    assert!(
                        with <= without * (1.0 + 1e-9),
                        "{seed} {frame}: {with}, {without}"
                    );
                    // Nor than with what was held, as long as it fits.
                    let mut reached = [0.0; MAX_OBJECTS];
                    dry.reached(&mut reached);
                    let first = dry.error();
                    trellis.chosen.clone_from(&held);
                    for (rows, object) in trellis.chosen.objects.iter_mut().zip(&trellis.objects) {
                        if !object.sounds {
                            rows.silence();
                        }
                    }
                    let stale = trellis.error() > STALE * first || trellis.astray(&reached, heard);
                    let again = trellis.chosen.clone();
                    if held.objects.iter().any(wet) && !stale && again.bits(before) <= most {
                        let again = error(&mut trellis, &again);
                        assert!(
                            with <= again * (1.0 + 1e-9),
                            "{seed} {frame}: {with}, {again}"
                        );
                        same += usize::from(with == again);
                    }
                    few += 1;
                    better += usize::from(with < 0.99 * without);
                }
                filled += usize::from(chosen.objects.iter().any(wet));
                held = chosen;
                estimator.advance();
            }
        }
        assert!(few > 100 && filled > 100, "{few}, {filled}");
        assert!(better > 25 && same > 1, "{better}, {same}");
    }

    /// The search is not of all there is, but not far from the best of it.
    #[test]
    fn what_is_chosen_is_near_the_best_there_is() {
        let gaps = go_through(0..12, true, 0, &mut Subsets::default());
        let [tenth, last] = [0.9, 0.95].map(|share| quantile(&gaps, share));
        assert!(tenth < 0.05 && last < 0.15, "{tenth}, {last} of silence");
    }

    /// By hand: `cargo test --release -p hz-ac4 far_from -- --ignored --nocapture`.
    #[test]
    #[ignore = "takes minutes"]
    fn how_far_from_the_best_it_is() {
        let mut subsets = Subsets::default();
        go_through(0..100_000, false, 0, &mut subsets);
        println!("{subsets:?}");
        for seeds in [0..330, 330..1330] {
            let mut subsets = Subsets::default();
            let gaps = go_through(seeds.clone(), true, 0, &mut subsets);
            let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
            println!("seeds {seeds:?}: {} frames, mean {mean:.4}", gaps.len());
            for share in [0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1.0] {
                println!("  {share}: {:.4}", quantile(&gaps, share));
            }
            println!("  {subsets:?}");
        }
    }
}
