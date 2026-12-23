//! Choosing a channel's filters over a whole restart interval at once.
//!
//! [`filter::choose_with`] decides one block at a time, and what it cannot
//! know is how long the filter it describes will live: it charges a fixed
//! share of the description (see [`crate::rate`]) and hopes. This search
//! charges the whole description where it is written, and keeps several ways
//! of having coded the interval so far — *paths* — so that a filter dear to
//! describe now and good for the next ten blocks is still there when those ten
//! blocks have paid for it.
//!
//! # What a path is
//!
//! What a decoder would hold after the blocks so far — the coding in force and
//! the last residuals — and what it cost to get there, counted as the writer
//! counts it: entropy-coded residuals, every description in full, and the
//! eleven bits a channel spends as soon as it says anything against the one it
//! spends saying nothing. The past *samples* are the same on every path,
//! because the coding is lossless whatever the filter; the past residuals are
//! not, and the second filter runs over them.
//!
//! # Which paths are kept
//!
//! The cheapest [`WIDTH`], one for each filter in force. Not the cheapest
//! outright: a path that has just described a filter is dearer than one that
//! has not by exactly the thing being bought, and would be dropped before it
//! paid. So a description is discounted while it is fresh — see [`standing`] —
//! for the ranking only. What a path has spent is never discounted, and the
//! path that spent least at the end of the interval is the one written.
//!
//! # Why it costs little more than one path
//!
//! A fit reads samples and nothing else, so there is one a block however many
//! paths there are, and the candidates it gives leave the same residuals on
//! every path unless a second filter runs over that path's own history. Those
//! are coded once. Only the filter each path already holds, and the pairs that
//! start from its own residuals, are coded path by path.

use crate::filter::{
    self, Coding, FIT_CONTEXT, Filter, FitWindows, MAX_IIR_ORDER, SECOND_FILTERS, State,
};
use crate::format::MAX_BLOCK;
use crate::lanes::Runs;
use crate::lpc::{self, MAX_ORDER};
use crate::model::Held;

/// How many paths are kept. Over a set of programmes, against choosing block by
/// block: four paths take 2.1 % off the stream, eight 2.4 %, sixteen 2.5 % and
/// sixty-four 2.6 %, for 1.4, 1.8, 2.5 and 7.6 times the processor time.
///
/// Those are against that search before it priced the coding in force too; the
/// whole gain is nearer 1.4 % since.
const WIDTH: usize = 16;

/// How many blocks a description stays discounted for. Ten is a tenth of a per
/// cent worse than forty and five is two tenths; past twenty it hardly moves.
const FRESH: u32 = 40;

/// The part of a fresh description left out of the ranking, in quarters.
const DISCOUNT: i64 = 3;

/// What a channel spends on saying its coding again, filters apart: that it
/// does, whether each filter and the offset follow, the codebook and the
/// width.
const RESTATED: usize = 1 + 1 + 1 + 1 + 2 + 5;

/// And on saying that everything it holds still stands.
const UNCHANGED: usize = 1;

/// What a coding already in force saves by saying nothing, which bounds how
/// much dearer one that is kept can be.
#[cfg(hz_gpu)]
pub(crate) const SAID: usize = RESTATED - UNCHANGED;

// `search_paths` in kernel.hip repeats these. Change both together, or the
// device writes another stream than this search does.
#[cfg(hz_gpu)]
const _: () =
    assert!(WIDTH == 16 && FRESH == 40 && DISCOUNT == 3 && RESTATED == 11 && UNCHANGED == 1);

/// One way of having coded the interval so far.
#[derive(Debug, Clone, Copy)]
struct Path {
    /// The coding of its last block.
    coding: Coding,
    /// The last residuals, most recent first.
    residual: [i32; MAX_IIR_ORDER],
    /// Bits written since the restart.
    spent: i64,
    /// What it is ranked by: see [`standing`].
    rank: i64,
    /// What its last filter description cost, and how many blocks ago.
    described: i64,
    age: u32,
    /// Which path of the block before it continues.
    parent: usize,
}

impl Path {
    fn held(&self) -> Held {
        let mut held = Held::default();
        held.state(&self.coding);
        held
    }
}

/// What a rank counts in: parts of a bit small enough that a discounted
/// description is a whole number of them.
const PER_BIT: i64 = 4 * FRESH as i64;

/// What a path is ranked by: its bits, less a part of its last description
/// that shrinks to nothing over [`FRESH`] blocks.
fn standing(spent: i64, described: i64, age: u32) -> i64 {
    let left = i64::from(FRESH.saturating_sub(age));
    spent * PER_BIT - described * DISCOUNT * left
}

/// A filter whose residuals no path's history enters into, coded once for all
/// of them.
#[derive(Debug, Clone, Copy)]
struct Shared {
    coding: Coding,
    bits: usize,
    residual: [i32; MAX_IIR_ORDER],
}

/// What a shift cap makes of a block's fit: the pairs, and those of them that
/// arrive with a history of their own.
struct Group {
    cap: u32,
    filters: [Filter; MAX_ORDER],
    installed: [Option<Shared>; MAX_ORDER],
}

/// The search over one channel's interval, and the memory it keeps between
/// intervals so that no block allocates.
#[derive(Debug, Default)]
pub(crate) struct Search {
    /// The channel's samples from as far back as a fit looks.
    signal: Vec<i32>,
    paths: Vec<Path>,
    next: Vec<Path>,
    /// Every kept path's last coding, and the path it continues, `WIDTH` to a
    /// block.
    steps: Vec<Option<(Coding, usize)>>,
    codings: Vec<Coding>,
    /// Where filters run side by side.
    runs: Runs,
}

impl Search {
    /// The coding of every unit of an interval, `width` samples each, opening
    /// with a restart block of `split` samples that is coded apart and not
    /// among them.
    pub(crate) fn plan(
        &mut self,
        second: Option<usize>,
        past: &[i32],
        interval: &[i32],
        width: usize,
        split: usize,
    ) -> &[Coding] {
        let units = interval.len() / width;
        self.codings.clear();
        if units == 0 {
            return &self.codings;
        }
        let behind = &past[past.len().saturating_sub(FIT_CONTEXT)..];
        self.signal.clear();
        self.signal.extend_from_slice(behind);
        self.signal.extend_from_slice(interval);
        let start = behind.len();
        self.steps.clear();
        self.steps.resize(units * WIDTH, None);

        // The restart block, which every path shares.
        let mut head = [0i32; MAX_BLOCK];
        let head = &mut head[..split];
        let (coding, _) = filter::plain(&interval[..split], head);
        self.paths.clear();
        self.paths.push(Path {
            coding,
            residual: last(head),
            spent: 0,
            rank: 0,
            described: 0,
            age: FRESH,
            parent: 0,
        });

        let mut windows = FitWindows::new();
        for unit in 0..units {
            let end = start + (unit + 1) * width;
            // The restart block is no part of the first unit's context: a fit
            // is made over what the encoder had before the unit.
            let context = start + unit * width;
            let (at, window) = if unit == 0 {
                (context + split, None)
            } else {
                let window = windows.take(
                    second,
                    &self.signal[..context],
                    &self.signal[context..],
                    width,
                );
                (context, window)
            };
            let signal = if unit == 0 {
                filter::state_from(&interval[..split], &[]).signal
            } else {
                filter::state_from(&self.signal[..context], &[]).signal
            };
            self.next.clear();
            Block {
                second,
                past: &self.signal[..context],
                signal,
                samples: &self.signal[at..end],
                window,
            }
            .extend(&self.paths, &mut self.next, &mut self.runs);
            for (slot, path) in self.steps[unit * WIDTH..].iter_mut().zip(&self.next) {
                *slot = Some((path.coding, path.parent));
            }
            std::mem::swap(&mut self.paths, &mut self.next);
        }

        let mut path = (0..self.paths.len())
            .min_by_key(|&path| self.paths[path].spent)
            .expect("a block can always be coded with no filter");
        for unit in (0..units).rev() {
            let (coding, parent) =
                self.steps[unit * WIDTH + path].expect("a kept path recorded its step");
            self.codings.push(coding);
            path = parent;
        }
        self.codings.reverse();
        &self.codings
    }
}

/// One block, as every path meets it.
struct Block<'a> {
    second: Option<usize>,
    past: &'a [i32],
    /// The last samples a decoder holds, most recent first.
    signal: [i32; MAX_ORDER],
    samples: &'a [i32],
    /// The samples a fit is made over, already run through the second filter,
    /// where that has been done.
    window: Option<&'a [f64]>,
}

impl Block<'_> {
    /// Continue every path by every candidate, and keep the best in `next`.
    fn extend(&self, paths: &[Path], next: &mut Vec<Path>, runs: &mut Runs) {
        let mut buffer = [0i32; MAX_BLOCK];
        let residuals = &mut buffer[..self.samples.len()];
        // Always there, as it is block by block: what nothing can code, which
        // would be a bug and not an input, goes on for the writer to catch.
        let (coding, bits) = filter::plain(self.samples, residuals);
        let plain = Shared {
            coding,
            bits: bits.min(residuals.len() * u64::BITS as usize),
            residual: last(residuals),
        };

        // Each path's own filter first: they are the ones most often kept,
        // and what they cost is what the rest have to come under.
        for (index, path) in paths.iter().enumerate() {
            let held = path.held();
            offer(next, index, path, &held, &plain);
            let in_force = held.in_force();
            if !self.run(&in_force, path.residual, residuals) {
                continue;
            }
            // As the path is coded already, which says nothing at all, and as
            // these residuals would best be.
            if let Some(bits) = filter::cost_as_held(held.codebook, held.huff_lsbs, residuals) {
                let candidate = Shared {
                    coding: Coding {
                        filter: in_force,
                        ..path.coding
                    },
                    bits,
                    residual: last(residuals),
                };
                offer(next, index, path, &held, &candidate);
            }
            self.offer_own(next, index, path, &held, &in_force, residuals);
        }

        // Nothing to predict, so nothing a filter described here could save.
        if self.samples.iter().all(|&sample| sample == 0) {
            return;
        }
        let mut input = [0.0f64; FIT_CONTEXT + MAX_BLOCK];
        let mut filtered = [0.0f64; FIT_CONTEXT + MAX_BLOCK];
        let window = match self.window {
            Some(window) => window,
            None => {
                let behind = &self.past[self.past.len().saturating_sub(FIT_CONTEXT)..];
                let total = behind.len() + self.samples.len();
                for (slot, sample) in input.iter_mut().zip(behind.iter().chain(self.samples)) {
                    *slot = f64::from(*sample);
                }
                match self.second {
                    Some(design) => {
                        filter::prefilter(
                            &input[..total],
                            SECOND_FILTERS[design],
                            &mut filtered[..total],
                        );
                        &filtered[..total]
                    }
                    None => &input[..total],
                }
            }
        };
        match self.second {
            None => self.first_filters(window, paths, next, residuals),
            Some(design) => {
                let next = (next, runs);
                self.pairs(window, SECOND_FILTERS[design], paths, next, residuals)
            }
        }
    }

    /// Every order of the fit, with no second filter.
    fn first_filters(
        &self,
        window: &[f64],
        paths: &[Path],
        next: &mut Vec<Path>,
        residuals: &mut [i32],
    ) {
        let fitted = lpc::fit(window, MAX_ORDER);
        for order in 1..=fitted.orders {
            let Some(quantised) = lpc::quantise(&fitted.coefficients[order - 1], order) else {
                continue;
            };
            let candidate = Filter {
                fir: filter::describe(&quantised.coefficients, order),
                iir: filter::Taps::default(),
                shift: quantised.shift,
            };
            let Some(candidate) = self.shared(candidate, State::default(), residuals) else {
                continue;
            };
            for (index, path) in paths.iter().enumerate() {
                offer(next, index, path, &path.held(), &candidate);
            }
        }
    }

    /// Every order of the fit, each a pair with the second filter: over the
    /// residuals a path left, and over the ones the pair would have left.
    fn pairs(
        &self,
        window: &[f64],
        design: &[f64],
        paths: &[Path],
        (next, runs): (&mut Vec<Path>, &mut Runs),
        residuals: &mut [i32],
    ) {
        let fitted = lpc::fit(window, MAX_ORDER - design.len());
        let fresh = filter::shift_that_fits(design);
        // One for each shift a path may already hold the design at, which it
        // keeps so that the taps need not be restated, and one for the paths
        // that do not hold it.
        let mut groups: [Option<Group>; WIDTH] = [const { None }; WIDTH];
        for (index, path) in paths.iter().enumerate() {
            let held = path.held();
            let cap = if filter::same_design(&held.iir, held.shift, design) {
                held.shift
            } else {
                fresh
            };
            let slot = groups
                .iter()
                .position(|group| group.as_ref().is_none_or(|group| group.cap == cap))
                .expect("no more caps than paths");
            let group = groups[slot].get_or_insert_with(|| {
                let (filters, warm) = filter::pairs(&fitted, design, cap, self.past, runs);
                let installed = std::array::from_fn(|order| {
                    let mut candidate = filters[order];
                    if candidate.fir.order == 0 {
                        return None;
                    }
                    candidate.iir.state = Some(filter::install(&warm[order], candidate.iir.order));
                    self.shared(candidate, State::default(), residuals)
                });
                Group {
                    cap,
                    filters,
                    installed,
                }
            });
            for candidate in group.installed.iter().flatten() {
                offer(next, index, path, &held, candidate);
            }
            for candidate in &group.filters {
                if candidate.fir.order > 0 && self.run(candidate, path.residual, residuals) {
                    self.offer_own(next, index, path, &held, candidate, residuals);
                }
            }
        }
    }

    /// Run a filter over the block from the residuals a decoder holds, or
    /// from the ones the filter arrives with. False where the result does not
    /// fit the format.
    fn run(&self, filter: &Filter, residual: [i32; MAX_IIR_ORDER], out: &mut [i32]) -> bool {
        let state = State {
            signal: self.signal,
            residual,
        };
        filter::usable(
            filter,
            filter::residuals_from(filter, state, self.samples, out),
        )
    }

    fn shared(&self, filter: Filter, state: State, residuals: &mut [i32]) -> Option<Shared> {
        if !self.run(&filter, state.residual, residuals) {
            return None;
        }
        let (codebook, huff_lsbs, bits) = filter::best_entropy_within(residuals, usize::MAX)?;
        Some(Shared {
            coding: Coding {
                filter,
                codebook,
                huff_lsbs,
            },
            bits,
            residual: last(residuals),
        })
    }

    /// Offer residuals only this path has, priced only as far as could matter.
    fn offer_own(
        &self,
        next: &mut Vec<Path>,
        index: usize,
        path: &Path,
        held: &Held,
        filter: &Filter,
        residuals: &[i32],
    ) {
        let budget = match next.last() {
            Some(worst) if next.len() == WIDTH => {
                // The rank these would have at no bits at all, saying as
                // little as can be said: how far that is ahead of the worst
                // path kept is all they may spend.
                let described = description(held, filter);
                let (last, age) = lasting(path, described);
                let floor = standing(path.spent + described + UNCHANGED as i64, last, age);
                let room = (worst.rank - floor).max(0);
                (room as usize).div_ceil(PER_BIT as usize)
            }
            _ => usize::MAX,
        };
        if let Some((codebook, huff_lsbs, bits)) = filter::best_entropy_within(residuals, budget) {
            let candidate = Shared {
                coding: Coding {
                    filter: *filter,
                    codebook,
                    huff_lsbs,
                },
                bits,
                residual: last(residuals),
            };
            offer(next, index, path, held, &candidate);
        }
    }
}

/// What a block writes of a filter over what the decoder holds.
fn description(held: &Held, filter: &Filter) -> i64 {
    let mut bits = 0;
    if held.restates_fir(filter) {
        bits += filter.fir.cost_bits();
    }
    if held.restates_iir(filter) {
        bits += filter.iir.cost_bits();
    }
    bits as i64
}

/// The last description a path carries once it has written `described` bits of
/// one, and its age.
fn lasting(path: &Path, described: i64) -> (i64, u32) {
    if described > 0 {
        (described, 0)
    } else {
        (path.described, path.age.saturating_add(1))
    }
}

/// Continue `path` by a candidate, and keep the result if it ranks: `next`
/// stays sorted, no longer than [`WIDTH`], and holds each filter once.
///
/// One path a filter, because paths that hold the same filter differ from here
/// on by their residual history alone, which a few samples wash out: a second
/// one is a slot wasted. Which of the two stays goes by rank like the rest.
///
/// What is kept does not depend on when a filter is met: whatever drops out
/// has [`WIDTH`] better paths of different filters ahead of it, and replacing
/// one of those by a better path of the same filter leaves as many.
fn offer(next: &mut Vec<Path>, parent: usize, path: &Path, held: &Held, candidate: &Shared) {
    let Shared {
        coding,
        bits,
        residual,
    } = candidate;
    let written = description(held, &coding.filter);
    let said = if held.restates(coding) {
        RESTATED
    } else {
        UNCHANGED
    };
    let spent = path.spent + (*bits + said) as i64 + written;
    let (described, age) = lasting(path, written);
    let rank = standing(spent, described, age);
    if next.len() == WIDTH && next.last().is_some_and(|worst| rank >= worst.rank) {
        return;
    }
    let kept = &coding.filter;
    let same = next.iter().position(|other| {
        let other = &other.coding.filter;
        other.shift == kept.shift
            && other.fir.same_taps(&kept.fir)
            && other.iir.same_taps(&kept.iir)
    });
    match same {
        Some(same) if next[same].rank <= rank => return,
        Some(same) => {
            next.remove(same);
        }
        None if next.len() == WIDTH => {
            next.pop();
        }
        None => {}
    }
    let at = next.partition_point(|other| other.rank <= rank);
    next.insert(
        at,
        Path {
            coding: *coding,
            residual: *residual,
            spent,
            rank,
            described,
            age,
            parent,
        },
    );
}

/// The end of a block's residuals as a decoder holds them, most recent first.
fn last(residuals: &[i32]) -> [i32; MAX_IIR_ORDER] {
    filter::state_from(&[], residuals).residual
}

#[cfg(test)]
mod tests {
    use super::*;
    use hz_core::bits::BitCounter;

    const SPLIT: usize = crate::encoder::RESTART_BLOCK;

    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Uniform, within `peak` of zero.
        fn within(&mut self, peak: f64) -> f64 {
            ((self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0) * peak
        }
    }

    /// Noise through a pair of poles that move, and that go quiet or loud, so
    /// that no one filter is right for the whole of it.
    fn wandering(seed: u64, samples: usize) -> Vec<i32> {
        let mut noise = Noise(seed | 1);
        let (mut one, mut two) = (0.0f64, 0.0f64);
        let (mut a, mut b, mut loud) = (1.6, 0.7, 2_000.0);
        (0..samples)
            .map(|at| {
                if at % 700 == 0 {
                    b = 0.6 + noise.within(0.35);
                    a = noise.within(1.9) * f64::sqrt(b);
                    loud = f64::exp2(8.0 + noise.within(6.0));
                }
                let next = a * one - b * two + noise.within(loud);
                (two, one) = (one, next);
                (next.round() as i64).clamp(-(1 << 23), (1 << 23) - 1) as i32
            })
            .collect()
    }

    /// Bits an interval takes in these codings, counted with the writer's own
    /// functions, from a decoder that has just read a restart header. The
    /// restart block is not counted: it is the same whatever follows.
    fn written(past: &[i32], interval: &[i32], width: usize, codings: &[Coding]) -> i64 {
        let mut signal = past.to_vec();
        signal.extend_from_slice(interval);
        let mut head = vec![0; SPLIT];
        let mut held = Held::default();
        held.state(&filter::plain(&interval[..SPLIT], &mut head).0);
        let mut residuals = head;
        let mut total = 0;
        for (unit, coding) in codings.iter().enumerate() {
            let split = if unit == 0 { SPLIT } else { 0 };
            let at = past.len() + unit * width + split;
            let end = past.len() + (unit + 1) * width;
            let seen = if unit == 0 {
                &signal[past.len()..at]
            } else {
                &signal[..at]
            };
            let state = filter::state_from(seen, &residuals);
            residuals = vec![0; end - at];
            let needed =
                filter::residuals_from(&coding.filter, state, &signal[at..end], &mut residuals);
            assert!(
                filter::usable(&coding.filter, needed),
                "unit {unit} does not fit"
            );
            total += crate::huffman::cost(coding.codebook, coding.huff_lsbs, 0, &residuals)
                .expect("the coding holds the residuals");
            let mut counter = BitCounter::new();
            if held.restates(coding) {
                if held.restates_fir(&coding.filter) {
                    crate::frame::write_filter_params(
                        &mut counter,
                        &coding.filter.fir,
                        coding.filter.shift,
                    );
                }
                if held.restates_iir(&coding.filter) {
                    crate::frame::write_filter_params(
                        &mut counter,
                        &coding.filter.iir,
                        coding.filter.shift,
                    );
                }
                // Spelt out, so that the price is not checked against itself:
                // that a coding follows, a bit for each filter and one for the
                // offset, then the codebook and the width.
                total += 11;
            } else {
                total += 1;
            }
            total += counter.bits();
            held.state(coding);
        }
        total as i64
    }

    /// What choosing block by block makes of the same interval.
    fn block_by_block(
        second: Option<usize>,
        past: &[i32],
        interval: &[i32],
        width: usize,
    ) -> Vec<Coding> {
        let mut signal = past.to_vec();
        signal.extend_from_slice(interval);
        let mut residuals = vec![0; SPLIT];
        let _ = filter::plain(&interval[..SPLIT], &mut residuals);
        let mut in_force = Filter::default();
        (0..interval.len() / width)
            .map(|unit| {
                let split = if unit == 0 { SPLIT } else { 0 };
                let context = past.len() + unit * width;
                let at = context + split;
                let seen = if unit == 0 {
                    &signal[context..at]
                } else {
                    &signal[..at]
                };
                let state = filter::state_from(seen, &residuals);
                residuals = vec![0; width - split];
                let (coding, _) = filter::choose_with(
                    second,
                    &signal[..context],
                    state,
                    &signal[at..context + width],
                    &mut residuals,
                    &in_force,
                );
                in_force = coding.filter;
                in_force.iir.state = None;
                coding
            })
            .collect()
    }

    /// The search is only as good as its prices, and a price that is not what
    /// the writer writes is one that picks the wrong path without a sign of it.
    /// With and without a second filter, at every block length, from no past at
    /// all and from a whole one — and cheaper than block by block, which is
    /// what it is for.
    #[test]
    fn a_path_spends_what_the_writer_writes_and_less_than_block_by_block() {
        let mut search = Search::default();
        for (case, second) in [None, Some(0), Some(1), Some(2), Some(3)]
            .into_iter()
            .enumerate()
        {
            for (width, behind) in [(40, 0), (40, 300), (40, 2048), (80, 2048), (160, 2048)] {
                let units = if behind == 300 { 43 } else { 128 };
                let signal = wandering(0x51ed_2701 + case as u64, behind + units * width);
                let (past, interval) = signal.split_at(behind);
                let codings = search.plan(second, past, interval, width, SPLIT).to_vec();
                assert_eq!(codings.len(), units);
                let spent = search.paths.iter().map(|path| path.spent).min();
                let bits = written(past, interval, width, &codings);
                assert_eq!(spent, Some(bits), "{second:?} at {width} after {behind}");
                let greedy = block_by_block(second, past, interval, width);
                assert!(
                    bits < written(past, interval, width, &greedy),
                    "{second:?} at {width} after {behind}: {bits} bits is no gain"
                );
            }
        }
    }

    /// Silence, the widest samples there are, a lone unit, and an impulse from
    /// each end of the range: whatever comes in, each coding fits the format.
    #[test]
    fn material_no_filter_suits_is_still_coded() {
        let full = (1 << 23) - 1;
        let mut noise = Noise(0x0bad_cafe);
        let cases: [Vec<i32>; 6] = [
            vec![0; 5120],
            (0..5120)
                .map(|at| if at % 2 == 0 { full } else { !full })
                .collect(),
            (0..5120)
                .map(|_| noise.within(f64::from(full)) as i32)
                .collect(),
            (0..5120)
                .map(|at| match at % 97 {
                    3 => full,
                    60 => !full,
                    _ => 0,
                })
                .collect(),
            vec![!full; 40],
            // Wider than a sample, which a matrix may leave a channel: no raw
            // field holds these, and the codebooks do.
            (0..5120)
                .map(|_| noise.within(13_500_000.0) as i32)
                .collect(),
        ];
        let mut search = Search::default();
        for (case, interval) in cases.iter().enumerate() {
            for second in [None, Some(0), Some(2)] {
                let codings = search.plan(second, &[], interval, 40, SPLIT).to_vec();
                let bits = written(&[], interval, 40, &codings);
                if case == 0 {
                    // One bit a unit, and the plain coding said once after
                    // the restart block has said it.
                    assert_eq!(bits, 128 * UNCHANGED as i64);
                }
            }
        }
        assert!(search.plan(None, &[], &[], 40, SPLIT).is_empty());
    }

    /// The memory a search keeps between intervals is only memory.
    #[test]
    fn an_interval_does_not_remember_the_one_before() {
        let one = wandering(7, 2048 + 5120);
        let other = wandering(8, 2048 + 5120);
        let mut used = Search::default();
        used.plan(Some(2), &one[..2048], &one[2048..], 40, SPLIT);
        assert_eq!(
            used.plan(None, &other[..2048], &other[2048..], 40, SPLIT),
            Search::default().plan(None, &other[..2048], &other[2048..], 40, SPLIT),
        );
    }

    /// What is kept is the best path of each filter and the best of those,
    /// whatever order they came in: against sorting the lot.
    #[test]
    fn the_paths_kept_are_the_best_of_each_filter() {
        let mut noise = Noise(0x1357_9bdf);
        let path = Path {
            coding: Coding {
                filter: Filter::default(),
                codebook: 1,
                huff_lsbs: 5,
            },
            residual: [0; MAX_IIR_ORDER],
            spent: 0,
            rank: 0,
            described: 90,
            age: 2,
            parent: 0,
        };
        for _ in 0..200 {
            let mut next = Vec::new();
            let mut all: Vec<(i64, i32)> = Vec::new();
            for _ in 0..150 {
                let tap = 1024 + 2 * (noise.next() % 40) as i32;
                let mut taps = [0; MAX_ORDER];
                taps[0] = tap;
                let coding = Coding {
                    filter: Filter {
                        fir: filter::describe(&taps, 1),
                        iir: filter::Taps::default(),
                        shift: 12,
                    },
                    codebook: 1,
                    huff_lsbs: 5,
                };
                let bits = (noise.next() % 400) as usize;
                let candidate = Shared {
                    coding,
                    bits,
                    residual: [0; MAX_IIR_ORDER],
                };
                offer(&mut next, 0, &path, &path.held(), &candidate);
                let described = coding.filter.fir.cost_bits() as i64;
                // The second filter is restated too: the shift they share moved.
                let described = described + coding.filter.iir.cost_bits() as i64;
                let spent = (bits + RESTATED) as i64 + described;
                all.push((standing(spent, described, 0), tap));
            }
            all.sort_unstable();
            let mut expected: Vec<(i64, i32)> = Vec::new();
            for (rank, tap) in all {
                if expected.iter().all(|(_, other)| *other != tap) {
                    expected.push((rank, tap));
                }
            }
            expected.truncate(WIDTH);
            let ranks: Vec<i64> = next.iter().map(|path| path.rank).collect();
            assert_eq!(
                ranks,
                expected.iter().map(|(rank, _)| *rank).collect::<Vec<_>>()
            );
            let mut kept: Vec<i32> = next
                .iter()
                .map(|path| path.coding.filter.fir.coefficients[0])
                .collect();
            kept.sort_unstable();
            kept.dedup();
            assert_eq!(kept.len(), WIDTH, "a filter kept twice");
        }
    }
}
