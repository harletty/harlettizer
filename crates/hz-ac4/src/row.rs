//! The gains of a row to write, one for each band: those of the least error and of the
//! fewest bits, for what the other rows of the object are.
//!
//! A gain is coded after that of the band below it, or after its own in the frame
//! before. So a row is a way from band to band through some values of each, and the
//! best of all ways is found in one pass (Viterbi). The bands next to one another are
//! taken together, those further apart as they are.

use crate::ajoc::{BANDS, Priced, Row, Steps, Values};
use crate::wide::wide;

/// What the gains of a row have in common, a step of each: symmetric.
pub(crate) type Own = [[f64; BANDS]; BANDS];

/// How far the error of a row can go down from that of nothing, whatever its gains:
/// the triangle whose product with its mirror is what they have in common.
#[derive(Clone, Debug, Default)]
pub(crate) struct Depth {
    /// By column, and one over each of the diagonal.
    under: Own,
    over: [f64; BANDS],
}

/// The share of the energy of a band that has to be its own, beside the others of
/// the row, for [`Depth`] to be told of it but for rounding.
const APART: f64 = 1e-6;

/// How much more than what is found a depth is taken to be, for that rounding.
const ROUNDING: f64 = 1.0 + 1e-3;

impl Depth {
    pub fn of(own: &Own) -> Self {
        let mut depth = Self::default();
        let mut left = *own;
        for band in 0..BANDS {
            let row = left[band];
            depth.over[band] = match row[band] > APART * own[band][band] {
                true => 1.0 / row[band].sqrt(),
                // A band with no sound has no slope either.
                false if own[band] == [0.0; BANDS] => 0.0,
                false => f64::INFINITY,
            };
            let under = row.map(|x| x * depth.over[band]);
            for (other, left) in left.iter_mut().enumerate().skip(band + 1) {
                for (left, x) in left.iter_mut().zip(&under) {
                    *left -= under[other] * x;
                }
            }
            depth.under[band] = under;
        }
        depth
    }

    /// Whether it may be as much as that by the slopes of the error at nothing.
    #[inline(always)]
    fn reaches(&self, enough: f64, slope: &[f64; BANDS]) -> bool {
        let mut left = *slope;
        let mut sum = 0.0;
        for (band, (under, over)) in self.under.iter().zip(&self.over).enumerate() {
            let x = left[band] * over;
            sum += x * x;
            // Nor is it told of what is no number.
            let under_it = ROUNDING * sum < enough;
            if !under_it {
                return true;
            }
            for (left, under) in left.iter_mut().zip(under) {
                *left -= x * under;
            }
        }
        false
    }
}

/// A price of gains `y` in one row, in steps: `yᵀ·own·y + 2·y·slope`.
pub(crate) struct RowProblem<'a> {
    pub own: &'a Own,
    pub slope: [f64; BANDS],
    /// How far the error can go down, if it is known, and the energy of the step of
    /// that against one of this.
    pub depth: Option<&'a Depth>,
    pub scale: f64,
}

/// The product of a row with values. Its sums are added up beside one another, by
/// the symmetry of the one, each in the order it has alone.
#[inline(always)]
pub(crate) fn with(own: &Own, values: &Values) -> [f64; BANDS] {
    let mut sums = [-0.0; BANDS];
    for (own, &value) in own.iter().zip(values) {
        let value = f64::from(value);
        for (sum, own) in sums.iter_mut().zip(own) {
            *sum += own * value;
        }
    }
    sums
}

impl RowProblem<'_> {
    /// Whether there may be gains that make the error so much less than nothing does.
    #[inline(always)]
    pub fn can_save(&self, error: f64) -> bool {
        let enough = error * self.scale;
        self.depth
            .is_none_or(|depth| depth.reaches(enough, &self.slope))
    }

    pub fn error(&self, values: &Values) -> f64 {
        let with = with(self.own, values);
        let rows = with.iter().zip(&self.slope).zip(values);
        rows.map(|((with, slope), &value)| f64::from(value) * (with + 2.0 * slope))
            .sum()
    }
}

/// A row that was tried: its cost, beside that of a row of nothing, and its error.
pub(crate) struct Tried {
    pub cost: f64,
    pub error: f64,
    pub row: Option<Row>,
}

/// The nearest value to a gain, the one farther from nothing of two, or the largest
/// there is that way.
#[inline(always)]
pub(crate) fn nearest(gain: f64, largest: f64) -> i8 {
    let gain = gain.clamp(-largest, largest);
    let under = gain as i32;
    let over = gain - f64::from(under);
    (under + i32::from(over >= 0.5) - i32::from(over <= -0.5)) as i8
}

/// The most values tried in a band.
const TRIED: usize = 8;

/// The values tried in a band, the first so many, no two the same.
#[derive(Clone, Copy)]
struct Candidates {
    values: [i8; TRIED],
    count: usize,
}

impl Candidates {
    fn all(&self) -> &[i8] {
        &self.values[..self.count]
    }
}

impl RowProblem<'_> {
    /// The best row: none, in frequency or in time.
    pub fn solve(
        &self,
        now: &Values,
        priced: &Priced,
        before: Option<Values>,
        price: f64,
        in_time: bool,
    ) -> Tried {
        wide!(self.solve_here(now, priced, before, price, in_time))
    }

    #[inline(always)]
    fn solve_here(
        &self,
        now: &Values,
        priced: &Priced,
        before: Option<Values>,
        price: f64,
        in_time: bool,
    ) -> Tried {
        let mut best = Tried {
            cost: 0.0,
            error: 0.0,
            row: None,
        };
        let steps = priced.steps;
        // Whatever is found takes so many bits.
        let least = priced.least_bits(None);
        let least = before.map_or(least, |before| least.min(priced.least_bits(Some(&before))));
        if !self.can_save(price * (least + usize::from(in_time)) as f64) {
            return best;
        }
        let ways = Ways::new(self, now, self.candidates(now, steps, before));
        for before in [None, before]
            .into_iter()
            .take(1 + usize::from(before.is_some()))
        {
            let values = ways.best(priced, before.as_ref());
            // diff_type, unless no row at all is coded in time.
            let bits = steps.row_bits(before.as_ref(), &values) + usize::from(in_time);
            let error = self.error(&values);
            let cost = error + price * bits as f64;
            if cost < best.cost {
                let in_time = before.is_some();
                best = Tried {
                    cost,
                    error,
                    row: Some(Row { values, in_time }),
                };
            }
        }
        best
    }

    #[inline(always)]
    fn candidates(
        &self,
        now: &Values,
        steps: Steps,
        before: Option<Values>,
    ) -> [Candidates; BANDS] {
        let alone = self.alone(now, steps);
        let largest = steps.largest();
        std::array::from_fn(|band| {
            let value = alone[band];
            // A byte for each, and what no value is in those that are left.
            const EACH: u64 = 0x0101_0101_0101_0101;
            let (mut tried, mut count) = (0x80 * EACH, 0);
            let mut try_one = |value: i8| {
                let value = u64::from(value as u8);
                let off = tried ^ (value * EACH);
                let new = off.wrapping_sub(EACH) & !off & (0x80 * EACH) == 0;
                tried ^= (u64::from(new) * (value ^ 0x80)) << (8 * count);
                count += u32::from(new);
            };
            try_one(value);
            try_one(0);
            try_one((value - 1).max(-largest));
            try_one((value + 1).min(largest));
            try_one(now[band]);
            if let Some(before) = before {
                try_one(before[band]);
            }
            if band > 0 {
                try_one(alone[band - 1]);
            }
            if band + 1 < BANDS {
                try_one(alone[band + 1]);
            }
            Candidates {
                values: tried.to_le_bytes().map(|value| value as i8),
                count: count as usize,
            }
        })
    }

    /// The values of least error in at most so many bits, if there are any: those
    /// between nothing, what the bands want and what they had, with the bands
    /// taken together as in [`Ways::best`].
    ///
    /// Of more bits than [`SQUEEZED`], no more than those are looked at.
    pub fn within(
        &self,
        now: &Values,
        steps: Steps,
        before: Option<Values>,
        most: usize,
        paths: &mut Paths,
    ) -> Option<Values> {
        wide!(self.within_here(now, steps, before, most, paths))
    }

    #[inline(always)]
    fn within_here(
        &self,
        now: &Values,
        steps: Steps,
        before: Option<Values>,
        most: usize,
        paths: &mut Paths,
    ) -> Option<Values> {
        // No codeword has less than a bit.
        let spare = most.min(SQUEEZED).checked_sub(BANDS)?;
        let wanted = self.alone(now, steps);
        // What was held takes the fewest bits in time, however far it is.
        let all = || wanted.iter().chain(before.iter().flatten());
        let low = all().fold(0, |a, &b| a.min(b));
        let count = (all().fold(0, |a, &b| a.max(b)) - low) as usize + 1;
        let value = |n: usize| low + n as i8;
        let bits = |band: usize, below: i8, value: i8| {
            usize::from(match (before, band) {
                (Some(before), _) => steps.later_bits(before[band], value),
                (None, 0) => steps.first_bits(value),
                (None, _) => steps.above_bits(below, value),
            })
        };
        // Each `more` is what a value adds to the error after one of the band below,
        // and `over` the bits it takes over one: those are counted over one a band.
        let slopes = self.beside(now);
        let alone = |band: usize, value: i8| {
            let gain = f64::from(value);
            gain * (self.own[band][band] * gain + 2.0 * slopes[band])
        };
        let step = |band: usize, below: i8, value: i8| {
            let across = 2.0 * self.own[band][band - 1] * f64::from(value);
            let more = alone(band, value) + across * f64::from(below);
            (bits(band, below, value) - 1, more)
        };
        let (first, rest) = paths.errors.split_at_mut(VALUES);
        for (n, errors) in first[..count].iter_mut().enumerate() {
            errors.fill(f64::INFINITY);
            let over = bits(0, 0, value(n)) - 1;
            if let Some(error) = errors[..=spare].get_mut(over) {
                *error = alone(0, value(n));
            }
        }
        let mut last = first;
        for (band, next) in (1..).zip(rest.chunks_exact_mut(VALUES)) {
            for (n, errors) in next[..count].iter_mut().enumerate() {
                errors.fill(f64::INFINITY);
                for (m, last) in last[..count].iter().enumerate() {
                    let (over, more) = step(band, value(m), value(n));
                    let Some(errors) = errors[..=spare].get_mut(over..) else {
                        continue;
                    };
                    for (error, below) in errors.iter_mut().zip(last) {
                        let with = below + more;
                        *error = if with < *error { with } else { *error };
                    }
                }
            }
            last = next;
        }
        let ends = (0..count).flat_map(|n| (0..=spare).map(move |used| (n, used)));
        let (mut n, mut used) =
            ends.min_by(|&(n, a), &(m, b)| last[n][a].total_cmp(&last[m][b]))?;
        if last[n][used] == f64::INFINITY {
            return None;
        }
        let mut values = [0; BANDS];
        for band in (1..BANDS).rev() {
            values[band] = value(n);
            let [below, here] = [band - 1, band].map(|band| &paths.errors[band * VALUES..]);
            // The first that is as little is the one it came from.
            let from = (0..count).find_map(|m| {
                let (over, more) = step(band, value(m), value(n));
                let left = used.checked_sub(over)?;
                (below[m][left] + more == here[n][used]).then_some((m, left))
            });
            (n, used) = from?;
        }
        values[0] = value(n);
        Some(values)
    }

    /// The slope of the error with each band, for what those not next to it are.
    #[inline(always)]
    fn beside(&self, now: &Values) -> [f64; BANDS] {
        // One more on either side, for the bands next to the first and the last.
        let mut slopes = [0.0; BANDS + 2];
        slopes[1..=BANDS].copy_from_slice(&self.slope);
        for (other, (own, &value)) in self.own.iter().zip(now).enumerate() {
            let value = f64::from(value);
            let kept = [slopes[other], slopes[other + 1], slopes[other + 2]];
            for (slope, own) in slopes[1..=BANDS].iter_mut().zip(own) {
                *slope += own * value;
            }
            slopes[other..other + 3].copy_from_slice(&kept);
        }
        std::array::from_fn(|band| slopes[band + 1])
    }

    /// The best value of each band for what the others are.
    #[inline(always)]
    fn alone(&self, now: &Values, steps: Steps) -> Values {
        let largest = f64::from(steps.largest());
        let with = with(self.own, now);
        std::array::from_fn(|band| {
            let own = self.own[band][band];
            let slope = self.slope[band] + with[band] - own * f64::from(now[band]);
            match own > 0.0 {
                true => nearest(-slope / own, largest),
                false => 0,
            }
        })
    }
}

/// The ways through the values tried, from band to band. The bands next to one
/// another are taken together, those further apart as they are.
struct Ways {
    tried: [Candidates; BANDS],
    /// Of each value: it, its error for what is not beside it, and what it has in
    /// common with a step of the band below.
    gains: [Lanes; BANDS],
    alone: [Lanes; BANDS],
    across: [Lanes; BANDS],
}

impl Ways {
    #[inline(always)]
    fn new(problem: &RowProblem, now: &Values, tried: [Candidates; BANDS]) -> Self {
        let gains = tried.each_ref().map(|tried| tried.values.map(f64::from));
        let (mut alone, mut across) = ([[0.0; TRIED]; BANDS], [[0.0; TRIED]; BANDS]);
        for (band, slope) in problem.beside(now).into_iter().enumerate() {
            let own = &problem.own[band];
            let below = match band {
                0 => 0.0,
                _ => 2.0 * own[band - 1],
            };
            let out = alone[band].iter_mut().zip(&mut across[band]);
            for ((alone, across), gain) in out.zip(&gains[band]) {
                *alone = gain * (own[band] * gain + 2.0 * slope);
                *across = below * gain;
            }
        }
        Self {
            tried,
            gains,
            alone,
            across,
        }
    }

    /// What a value takes after one below, or after that before.
    fn bits(band: usize, below: i8, value: i8, priced: &Priced, before: Option<&Values>) -> f64 {
        match (before, band) {
            (Some(before), _) => priced.later(before[band], value),
            (None, 0) => priced.first(value),
            (None, _) => priced.above(below, value),
        }
    }

    /// The best values in frequency, or in time after others.
    #[inline(always)]
    fn best(&self, priced: &Priced, before: Option<&Values>) -> Values {
        // The least of what goes before each value, without its own error, and with.
        let (mut least, mut costs) = ([[0.0; TRIED]; BANDS], [[0.0; TRIED]; BANDS]);
        let [first, next @ ..] = &mut least;
        *first = (self.tried[0].values).map(|value| Self::bits(0, 0, value, priced, before));
        costs[0] = std::array::from_fn(|n| first[n] + self.alone[0][n]);
        for (below, least) in next.iter_mut().enumerate() {
            match self.tried[below + 1].count <= TRIED / 2 {
                true => self.after::<{ TRIED / 2 }>(below, &costs[below], priced, before, least),
                false => self.after::<TRIED>(below, &costs[below], priced, before, least),
            }
            costs[below + 1] = std::array::from_fn(|n| least[n] + self.alone[below + 1][n]);
        }
        let ends = &costs[BANDS - 1][..self.tried[BANDS - 1].count];
        let ends = ends.iter().enumerate();
        let last = ends.min_by(|(_, a), (_, b)| a.total_cmp(b));
        let mut at = last.expect("some value was tried").0;
        let mut values = [0; BANDS];
        for band in (1..BANDS).rev() {
            let value = self.tried[band].values[at];
            values[band] = value;
            // The first that is as little is the one it came from.
            let (least, across) = (least[band][at], self.across[band][at]);
            let from = self.tried[band - 1].all().iter().zip(&self.gains[band - 1]);
            let mut from = from.zip(&costs[band - 1]).map(|((&below, gain), cost)| {
                cost + across * gain + Self::bits(band, below, value, priced, before)
            });
            at = from.position(|cost| cost == least).unwrap_or(0);
        }
        values[0] = self.tried[0].values[at];
        values
    }

    /// The least that so many values of a band cost after any of those of the band
    /// below, which cost so much.
    #[inline(always)]
    fn after<const N: usize>(
        &self,
        below: usize,
        costs: &Lanes,
        priced: &Priced,
        before: Option<&Values>,
        out: &mut Lanes,
    ) {
        let band = below + 1;
        let (values, _) = self.tried[band]
            .values
            .split_first_chunk::<N>()
            .expect("fewer");
        let (across, _) = self.across[band].split_first_chunk::<N>().expect("fewer");
        let bits = |value: i8| values.map(|to| Self::bits(band, value, to, priced, before));
        // In time what a value takes is the same after any.
        let later = before.map(|_| bits(0));
        let mut least = [f64::INFINITY; N];
        let from = self.tried[below].all().iter().zip(&self.gains[below]);
        for ((&value, gain), cost) in from.zip(costs) {
            let bits = later.unwrap_or_else(|| bits(value));
            for ((least, across), bits) in least.iter_mut().zip(across).zip(bits) {
                let cost = cost + across * gain + bits;
                *least = if cost < *least { cost } else { *least };
            }
        }
        out[..N].copy_from_slice(&least);
    }
}

/// Something for each value tried in a band.
type Lanes = [f64; TRIED];

/// The most bits looked for in one row that has to be made to fit.
const SQUEEZED: usize = 63;

/// The best rows up to a band by its value and by the bits they take.
#[derive(Clone, Debug)]
pub(crate) struct Paths {
    /// Their errors, for each value of each band in turn.
    errors: Vec<[f64; SQUEEZED + 1]>,
}

impl Paths {
    pub fn new() -> Self {
        Self {
            errors: vec![[0.0; SQUEEZED + 1]; BANDS * VALUES],
        }
    }
}

/// The most values of a gain: as many either way, and nothing.
const VALUES: usize = 101;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ajoc::Quantiser;
    use crate::testing::Noise;

    /// The search of a row as it is told: one value after the other, and nothing given
    /// up before the end.
    struct Plain<'a>(&'a RowProblem<'a>);

    impl Plain<'_> {
        fn error(&self, values: &Values) -> f64 {
            let rows = self.0.own.iter().zip(&self.0.slope).zip(values);
            rows.map(|((own, slope), &value)| {
                let with = own.iter().zip(values).map(|(a, &b)| a * f64::from(b));
                f64::from(value) * (with.sum::<f64>() + 2.0 * slope)
            })
            .sum()
        }

        /// The slope with a band for the others that are so far from it at least.
        fn slope(&self, now: &Values, band: usize, from: usize) -> f64 {
            let others = now.iter().enumerate();
            let others = others.filter(|(other, _)| other.abs_diff(band) >= from);
            others.fold(self.0.slope[band], |slope, (other, &value)| {
                slope + self.0.own[band][other] * f64::from(value)
            })
        }

        fn alone(&self, now: &Values, steps: Steps) -> Values {
            let largest = f64::from(steps.largest());
            std::array::from_fn(|band| match self.0.own[band][band] {
                own if own > 0.0 => {
                    let best = -self.slope(now, band, 1) / own;
                    best.round().clamp(-largest, largest) as i8
                }
                _ => 0,
            })
        }

        fn bits(steps: Steps, before: Option<Values>, band: usize, below: i8, value: i8) -> usize {
            usize::from(match (before, band) {
                (Some(before), _) => steps.later_bits(before[band], value),
                (None, 0) => steps.first_bits(value),
                (None, _) => steps.above_bits(below, value),
            })
        }

        /// What a value adds to the error after one of the band below.
        fn more(&self, now: &Values, band: usize, below: i8, value: i8) -> f64 {
            let (own, gain) = (&self.0.own[band], f64::from(value));
            let alone = gain * (own[band] * gain + 2.0 * self.slope(now, band, 2));
            let across = band.checked_sub(1).map_or(0.0, |under| 2.0 * own[under]);
            alone + across * gain * f64::from(below)
        }

        fn candidates(&self, now: &Values, steps: Steps, before: Option<Values>) -> Vec<Vec<i8>> {
            let alone = self.alone(now, steps);
            let largest = steps.largest();
            let of = |band: usize| {
                let value = alone[band];
                let (less, more) = ((value - 1).max(-largest), (value + 1).min(largest));
                let mut all = vec![value, 0, less, more, now[band]];
                all.extend(before.map(|before| before[band]));
                all.extend(band.checked_sub(1).map(|below| alone[below]));
                all.extend(alone.get(band + 1));
                let mut tried = Vec::new();
                for value in all {
                    if !tried.contains(&value) {
                        tried.push(value);
                    }
                }
                tried
            };
            (0..BANDS).map(of).collect()
        }

        /// The first way of least cost through the values tried.
        fn path(
            &self,
            now: &Values,
            tried: &[Vec<i8>],
            steps: Steps,
            before: Option<Values>,
            price: f64,
        ) -> Values {
            // Its cost, and where it came from, for each value of each band.
            let mut ways: Vec<Vec<(f64, usize)>> = Vec::new();
            for band in 0..BANDS {
                let of = |&value: &i8| {
                    let cost = |below: i8| {
                        let bits = Self::bits(steps, before, band, below, value) as f64;
                        self.more(now, band, below, value) + price * bits
                    };
                    let Some(under) = band.checked_sub(1) else {
                        return (cost(0), 0);
                    };
                    let from = ways[under].iter().zip(&tried[under]).enumerate();
                    let from = from.map(|(m, ((so_far, _), &below))| (so_far + cost(below), m));
                    from.min_by(|a, b| a.0.total_cmp(&b.0)).expect("one")
                };
                let next = tried[band].iter().map(of).collect();
                ways.push(next);
            }
            let ends = ways[BANDS - 1].iter().enumerate();
            let mut at = ends.min_by(|a, b| a.1.0.total_cmp(&b.1.0)).expect("one").0;
            let mut values = [0; BANDS];
            for band in (0..BANDS).rev() {
                values[band] = tried[band][at];
                at = ways[band][at].1;
            }
            values
        }

        fn solve(
            &self,
            now: &Values,
            steps: Steps,
            before: Option<Values>,
            price: f64,
            in_time: bool,
        ) -> (f64, Option<Row>) {
            let tried = self.candidates(now, steps, before);
            let mut best = (0.0, None);
            let ways = [Some(None), before.map(Some)];
            for before in ways.into_iter().flatten() {
                let values = self.path(now, &tried, steps, before, price);
                let bits = steps.row_bits(before.as_ref(), &values) + usize::from(in_time);
                let cost = self.error(&values) + price * bits as f64;
                if cost < best.0 {
                    let in_time = before.is_some();
                    best = (cost, Some(Row { values, in_time }));
                }
            }
            best
        }

        /// The least error in at most so many bits, of values from the least to the
        /// most there may be.
        fn within(
            &self,
            now: &Values,
            steps: Steps,
            before: Option<Values>,
            most: usize,
        ) -> Option<Values> {
            let wanted = self.alone(now, steps);
            let all = || wanted.into_iter().chain(before.into_iter().flatten());
            let values = all().min()?.min(0)..=all().max()?.max(0);
            let count = values.clone().count();
            // By the value and the bits: the error, and the value before.
            let mut ways: Vec<Vec<Vec<(f64, usize)>>> = Vec::new();
            for band in 0..BANDS {
                let mut next = vec![vec![(f64::INFINITY, 0); most + 1]; count];
                for (value, next) in values.clone().zip(&mut next) {
                    for (m, below) in values.clone().enumerate() {
                        let bits = Self::bits(steps, before, band, below, value);
                        let more = self.more(now, band, below, value);
                        for used in bits..=most {
                            let so_far = match band.checked_sub(1) {
                                Some(under) => ways[under][m][used - bits].0,
                                None if used == bits && below == 0 => 0.0,
                                None => f64::INFINITY,
                            };
                            if so_far + more < next[used].0 {
                                next[used] = (so_far + more, m);
                            }
                        }
                    }
                }
                ways.push(next);
            }
            let ends = (0..count).flat_map(|n| (0..=most).map(move |used| (n, used)));
            let error = |&(n, used): &(usize, usize)| ways[BANDS - 1][n][used].0;
            let (mut n, mut used) = ends.min_by(|a, b| error(a).total_cmp(&error(b)))?;
            if error(&(n, used)) == f64::INFINITY {
                return None;
            }
            let value = |n: usize| values.start() + n as i8;
            let mut found = [0; BANDS];
            for band in (0..BANDS).rev() {
                found[band] = value(n);
                let from = ways[band][n][used].1;
                if band > 0 {
                    used -= Self::bits(steps, before, band, value(from), value(n));
                }
                n = from;
            }
            Some(found)
        }
    }

    /// What rows have in common, one of them, and what it was: all in small whole
    /// numbers, so that sums are the same in any order and many ways cost as much.
    fn whole_row(source: &mut Noise, largest: i8) -> (Own, [f64; BANDS], Values, Option<Values>) {
        let mut whole = |most: f64| (source.next() * (most + 0.5)).round();
        // Bands that have next to nothing of their own, and some without sound.
        let kind = whole(2.0);
        let rows: [[f64; BANDS]; BANDS] = std::array::from_fn(|_| {
            let same = whole(2.0);
            std::array::from_fn(|_| if kind > 0.0 { same } else { whole(2.0) })
        });
        let silent: [bool; BANDS] = std::array::from_fn(|_| whole(3.0) == 3.0);
        let mut own = [[0.0; BANDS]; BANDS];
        for (row, silent) in rows.iter().map(|row| (row, &silent)) {
            for band in (0..BANDS).filter(|&band| !silent[band]) {
                for other in (0..BANDS).filter(|&other| !silent[other]) {
                    own[band][other] += row[band] * row[other];
                }
            }
        }
        // The slope of what is wanted: no gains make an error less than none.
        let size = 1.0 + whole(4.0).abs();
        let mut wanted: [f64; BANDS] = std::array::from_fn(|_| whole(size));
        if whole(1.0) == 0.0 {
            // The same in all bands takes the fewest bits in frequency.
            wanted = [wanted[0]; BANDS];
        }
        let slope = own.map(|own| -own.iter().zip(wanted).map(|(a, b)| a * b).sum::<f64>());
        let most = f64::from(largest).min(size);
        let now = std::array::from_fn(|_| whole(most) as i8);
        let before = match whole(2.0) as i8 {
            // What it wants: it takes the fewest bits there may be.
            2 => Some(wanted.map(|value| value.clamp(-most, most) as i8)),
            1 => Some(std::array::from_fn(|_| whole(most) as i8)),
            _ => None,
        };
        (own, slope, now, before)
    }

    /// What is given up is never what would have been taken, and of ways that cost the
    /// same the first is, whatever is worked out beside what.
    #[test]
    fn a_row_is_the_one_that_is_found_without_a_shortcut() {
        let mut source = Noise::new(12);
        let (mut coded, mut silent, mut squeezed, mut limited) = (0, 0, 0, 0);
        let mut paths = Paths::new();
        for round in 0..12_000 {
            let quantiser = [Quantiser::Fine, Quantiser::Coarse][round % 2];
            let steps = [quantiser.dry(), quantiser.wet()][round / 2 % 2];
            let (own, slope, now, before) = whole_row(&mut source, steps.largest());
            // The depth is told of by steps half as long, as those of the fine quantiser are.
            let scale = [1.0, 4.0][round % 2];
            let depth = Depth::of(&own.map(|own| own.map(|x| x / scale)));
            let problem = RowProblem {
                own: &own,
                slope,
                depth: Some(&depth),
                scale,
            };
            let plain = Plain(&problem);
            // Around what makes the row worth its bits, in a step that sums are exact in.
            let least = plain.error(&plain.alone(&now, steps)).min(0.0);
            let bits = 40.0 * (1.5 * source.next()).exp2();
            let price = (-least / bits * 64.0).round().max(1.0) / 64.0;
            let in_time = before.is_some() || round % 3 == 0;
            let (cost, row) = plain.solve(&now, steps, before, price, in_time);
            let mut same = |price: f64, (cost, row): (f64, Option<Row>)| {
                let priced = Priced::new(steps, price);
                let tried = problem.solve(&now, &priced, before, price, in_time);
                assert_eq!((tried.cost, tried.row), (cost, row), "{round} at {price}");
                match row {
                    Some(_) => coded += 1,
                    None => silent += 1,
                }
            };
            same(price, (cost, row));
            // At the price where that row is but just worth its bits, too.
            if let Some(row) = row {
                let error = plain.error(&row.values);
                let bits = (cost - error) / price;
                let price = (-error / bits * 1024.0 * 1023.0).floor() / (1024.0 * 1024.0);
                same(price, plain.solve(&now, steps, before, price, in_time));
            }
            if round % 16 < 4 {
                let most = BANDS + (20.0 * (1.0 + source.next())) as usize;
                let found = problem.within(&now, steps, before, most, &mut paths);
                assert_eq!(found, plain.within(&now, steps, before, most), "{round}");
                squeezed += usize::from(found.is_some());
                // More than are looked at are as good as those, and no better.
                let found = problem.within(&now, steps, before, SQUEEZED + 9, &mut paths);
                let most = plain.within(&now, steps, before, SQUEEZED);
                assert_eq!(found, most, "{round}");
                limited += usize::from(most != plain.within(&now, steps, before, SQUEEZED + 9));
            }
        }
        assert!(coded > 1000 && silent > 1000 && squeezed > 500);
        assert!(limited > 10, "{limited}");
    }
}
