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
    self, Coding, Extent, FIT_CONTEXT, Filter, FitWindows, MAX_IIR_ORDER, SECOND_FILTERS,
};
use crate::format::MAX_BLOCK;
use crate::lanes::{self, LANES, Runs};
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
    print: Print,
    /// The last residuals, most recent first.
    residual: [i32; MAX_IIR_ORDER],
    /// Bits written since the restart.
    spent: i64,
    /// What it is ranked by: see [`standing`].
    rank: i64,
    /// When it was met, among the block's candidates: the earlier of equals
    /// ranks first.
    arrival: u32,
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

    /// What a block writes of a candidate's filters over what this path holds.
    fn description(&self, candidate: &Candidate) -> i64 {
        // The questions `Held` answers, asked without making one: this is asked
        // of every path for every candidate.
        let held = &self.coding.filter;
        let filter = &candidate.coding.filter;
        let fir = candidate.print.fir != self.print.fir
            || held.shift != filter.shift
            || !held.fir.same_taps(&filter.fir);
        let iir = filter.iir.state.is_some()
            || candidate.print.iir != self.print.iir
            || held.shift != filter.shift
            || !held.iir.same_taps(&filter.iir);
        debug_assert_eq!(fir, self.held().restates_fir(filter));
        debug_assert_eq!(iir, self.held().restates_iir(filter));
        i64::from(fir) * candidate.fir_bits + i64::from(iir) * candidate.iir_bits
    }

    /// The last description this path carries once it has written `described`
    /// bits of one, and its age.
    fn lasting(&self, described: i64) -> (i64, u32) {
        if described > 0 {
            (described, 0)
        } else {
            (self.described, self.age.saturating_add(1))
        }
    }
}

/// A number for each of a filter's halves, the shift they share included, the
/// same wherever the taps are the same. Different numbers are different taps;
/// equal ones still have to be compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Print {
    fir: u64,
    iir: u64,
}

impl Print {
    fn of(filter: &Filter) -> Self {
        let half = |taps: &filter::Taps| {
            let fields = [
                taps.order as u32,
                taps.coeff_bits,
                taps.coeff_shift,
                filter.shift,
            ]
            .into_iter()
            .fold(0, |fields, field| fields << 8 | u64::from(field));
            taps.coefficients[..taps.order]
                .iter()
                .fold(fields, |print, &tap| {
                    (print ^ u64::from(tap as u32))
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .rotate_left(29)
                })
        };
        Self {
            fir: half(&filter.fir),
            iir: half(&filter.iir),
        }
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

/// A way to code the block, priced apart from the path it would continue.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    coding: Coding,
    print: Print,
    /// What describing each half of its filter takes.
    fir_bits: i64,
    iir_bits: i64,
    /// What its residuals take, and the last of them.
    bits: usize,
    residual: [i32; MAX_IIR_ORDER],
}

impl Candidate {
    /// A filter not run yet.
    fn new(filter: Filter) -> Self {
        Self {
            coding: Coding {
                filter,
                codebook: crate::huffman::NONE,
                huff_lsbs: 0,
            },
            print: Print::of(&filter),
            fir_bits: filter.fir.cost_bits() as i64,
            iir_bits: filter.iir.cost_bits() as i64,
            bits: 0,
            residual: [0; MAX_IIR_ORDER],
        }
    }

    /// The same filter, having left `residuals`, written as cheaply as can be
    /// — or `None` where that is not under `budget`.
    fn priced(&self, extent: Option<Extent>, residuals: &[i32], budget: usize) -> Option<Self> {
        let (codebook, huff_lsbs, bits) = filter::best_entropy_of(extent, residuals, budget)?;
        Some(Self {
            coding: Coding {
                filter: self.coding.filter,
                codebook,
                huff_lsbs,
            },
            bits,
            residual: last(residuals),
            ..*self
        })
    }
}

/// What a shift cap makes of a block's fit, and the paths it is for.
struct Group {
    cap: u32,
    paths: [usize; WIDTH],
    len: usize,
}

/// The paths a block keeps: the best [`WIDTH`], one for each filter.
///
/// One path a filter, because paths that hold the same filter differ from here
/// on by their residual history alone, which a few samples wash out: a second
/// one is a slot wasted. Which of the two stays goes by rank like the rest.
///
/// What is kept does not depend on the order candidates are offered in, only
/// on the arrival each is given: whatever drops out has [`WIDTH`] better paths
/// of different filters ahead of it, and replacing one of those by a better
/// path of the same filter leaves as many. So a candidate can be run for every
/// path at once and still tie as if the paths had been taken one by one.
#[derive(Debug, Default)]
struct Kept {
    /// In no order; a path stays where it was put.
    paths: Vec<Path>,
    /// Where each is, best first.
    ranking: [u8; WIDTH],
}

impl Kept {
    fn clear(&mut self) {
        self.paths.clear();
    }

    /// The worst path kept, once one has to go for another to come.
    fn worst(&self) -> Option<&Path> {
        (self.paths.len() == WIDTH).then(|| &self.paths[usize::from(self.ranking[WIDTH - 1])])
    }

    /// Nothing but the path every other continues.
    fn start(&mut self, path: Path) {
        self.paths.push(path);
        self.ranking[0] = 0;
    }

    /// The paths, best first.
    fn ranked(&self) -> Ranked<'_> {
        Ranked {
            paths: &self.paths,
            ranking: &self.ranking[..self.paths.len()],
        }
    }

    /// The fewest bits a candidate described in `described` bits cannot be
    /// kept at if it continues `path`, saying as little as can be said.
    fn budget(&self, path: &Path, described: i64) -> usize {
        let Some(worst) = self.worst() else {
            return usize::MAX;
        };
        let (last, age) = path.lasting(described);
        let floor = standing(path.spent + described + UNCHANGED as i64, last, age);
        let room = worst.rank - floor;
        if room < 0 {
            0
        } else {
            // As many bits as make it even with the worst are not too many:
            // it may have arrived first.
            (room / PER_BIT) as usize + 1
        }
    }

    /// Continue `path` by a candidate described in `described` bits, and keep
    /// the result if it ranks.
    fn offer(
        &mut self,
        arrival: u32,
        parent: usize,
        path: &Path,
        described: i64,
        candidate: &Candidate,
    ) {
        let coding = &candidate.coding;
        let said = if described > 0
            || coding.codebook != path.coding.codebook
            || coding.huff_lsbs != path.coding.huff_lsbs
        {
            RESTATED
        } else {
            UNCHANGED
        };
        let spent = path.spent + (candidate.bits + said) as i64 + described;
        let (last, age) = path.lasting(described);
        let rank = standing(spent, last, age);
        let key = (rank, arrival);
        if self
            .worst()
            .is_some_and(|worst| key >= (worst.rank, worst.arrival))
        {
            return;
        }
        let kept = &coding.filter;
        let same = self.paths.iter().position(|other| {
            let filter = &other.coding.filter;
            other.print == candidate.print
                && filter.shift == kept.shift
                && filter.fir.same_taps(&kept.fir)
                && filter.iir.same_taps(&kept.iir)
        });
        let next = Path {
            coding: *coding,
            print: candidate.print,
            residual: candidate.residual,
            spent,
            rank,
            arrival,
            described: last,
            age,
            parent,
        };
        // Where it goes, and how many of the ranking stand to be moved.
        let (slot, held) = match same {
            Some(slot) if (self.paths[slot].rank, self.paths[slot].arrival) <= key => return,
            Some(slot) => {
                let at = self.ranking[..self.paths.len()]
                    .iter()
                    .position(|&other| usize::from(other) == slot)
                    .expect("every path kept is ranked");
                self.paths[slot] = next;
                (slot, at)
            }
            None if self.paths.len() == WIDTH => {
                let slot = usize::from(self.ranking[WIDTH - 1]);
                self.paths[slot] = next;
                (slot, WIDTH - 1)
            }
            None => {
                self.paths.push(next);
                (self.paths.len() - 1, self.paths.len() - 1)
            }
        };
        let at = self.ranking[..held].partition_point(|&other| {
            let other = &self.paths[usize::from(other)];
            (other.rank, other.arrival) < key
        });
        self.ranking.copy_within(at..held, at + 1);
        self.ranking[at] = slot as u8;
    }
}

/// [`Kept`] paths by rank: what a path's index means everywhere else.
#[derive(Clone, Copy)]
struct Ranked<'a> {
    paths: &'a [Path],
    ranking: &'a [u8],
}

impl<'a> Ranked<'a> {
    fn len(&self) -> usize {
        self.ranking.len()
    }

    fn iter(&self) -> impl Iterator<Item = &'a Path> {
        let paths = self.paths;
        self.ranking.iter().map(move |&at| &paths[usize::from(at)])
    }
}

impl std::ops::Index<usize> for Ranked<'_> {
    type Output = Path;

    fn index(&self, rank: usize) -> &Path {
        &self.paths[usize::from(self.ranking[rank])]
    }
}

/// The search over one channel's interval, and the memory it keeps between
/// intervals so that no block allocates.
#[derive(Debug, Default)]
pub(crate) struct Search {
    /// The channel's samples from as far back as a fit looks.
    signal: Vec<i32>,
    paths: Kept,
    next: Kept,
    /// Every kept path's last coding, and the path it continues, a block's
    /// after another's, best first.
    steps: Vec<(Coding, usize)>,
    /// Where each block's begin.
    starts: Vec<usize>,
    codings: Vec<Coding>,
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
        self.starts.clear();
        self.steps.reserve(units * WIDTH);

        // The restart block, which every path shares.
        let mut head = [0i32; MAX_BLOCK];
        let head = &mut head[..split];
        let (coding, _) = filter::plain(&interval[..split], head);
        self.paths.clear();
        self.paths.start(Path {
            coding,
            print: Print::of(&coding.filter),
            residual: last(head),
            spent: 0,
            rank: 0,
            arrival: 0,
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
            .extend(&self.paths.ranked(), &mut self.next, &mut self.runs);
            std::mem::swap(&mut self.paths, &mut self.next);
            // Where the block's steps begin is where the last block's ended.
            self.starts.push(self.steps.len());
            let steps = self.paths.ranked();
            self.steps
                .extend(steps.iter().map(|path| (path.coding, path.parent)));
        }

        let paths = self.paths.ranked();
        let mut path = (0..paths.len())
            .min_by_key(|&path| paths[path].spent)
            .expect("a block can always be coded with no filter");
        for &start in self.starts.iter().rev() {
            let (coding, parent) = self.steps[start + path];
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

/// When a candidate made from the block's fit arrives: after every path's own
/// filter, and then by path and candidate, or by candidate and path.
const FITTED: u32 = 1 << 16;

const _: () = assert!(WIDTH <= LANES && MAX_ORDER <= LANES);

impl Block<'_> {
    /// Continue every path by every candidate, and keep the best in `next`.
    fn extend(&self, paths: &Ranked<'_>, next: &mut Kept, runs: &mut Runs) {
        let mut buffer = [0i32; MAX_BLOCK];
        let residuals = &mut buffer[..self.samples.len()];
        // Always there, as it is block by block: what nothing can code, which
        // would be a bug and not an input, goes on for the writer to catch.
        let (coding, bits) = filter::plain(self.samples, residuals);
        let plain = Candidate {
            coding,
            bits: bits.min(residuals.len() * u64::BITS as usize),
            residual: last(residuals),
            ..Candidate::new(coding.filter)
        };

        // Each path's own filter first: they are the ones most often kept,
        // and what they cost is what the rest have to come under.
        let mut filters = [Filter::default(); WIDTH];
        let mut histories = [[0; MAX_IIR_ORDER]; WIDTH];
        for (index, path) in paths.iter().enumerate() {
            filters[index] = path.held().in_force();
            histories[index] = path.residual;
        }
        lanes::each_filter(
            &filters[..paths.len()],
            &self.signal,
            &histories[..paths.len()],
            self.samples,
            runs,
        );
        for (index, path) in paths.iter().enumerate() {
            let arrival = 3 * index as u32;
            next.offer(arrival, index, path, path.description(&plain), &plain);
            let in_force = &filters[index];
            if in_force.fir.order == 0 && in_force.iir.order == 0 {
                // The samples themselves, which may be wider than a filter is
                // allowed to leave them: see `filter::usable`.
                residuals.copy_from_slice(self.samples);
            } else if runs.extent(index).is_some() {
                runs.copy(index, residuals);
            } else {
                continue;
            }
            let own = Candidate {
                coding: Coding {
                    filter: *in_force,
                    ..path.coding
                },
                print: path.print,
                fir_bits: 0,
                iir_bits: 0,
                bits: 0,
                residual: last(residuals),
            };
            // As the path is coded already, which says nothing at all, and as
            // these residuals would best be.
            let Coding {
                codebook,
                huff_lsbs,
                ..
            } = path.coding;
            if let Some(bits) = filter::cost_as_held(codebook, huff_lsbs, residuals) {
                next.offer(arrival + 1, index, path, 0, &Candidate { bits, ..own });
            }
            if let Some(own) = own.priced(runs.extent(index), residuals, next.budget(path, 0)) {
                next.offer(arrival + 2, index, path, 0, &own);
            }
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
            None => self.first_filters(window, paths, next, residuals, runs),
            Some(design) => {
                self.pairs(window, SECOND_FILTERS[design], paths, next, residuals, runs)
            }
        }
    }

    /// Every order of the fit, with no second filter: residuals no path's
    /// history enters into, coded once for all of them.
    fn first_filters(
        &self,
        window: &[f64],
        paths: &Ranked<'_>,
        next: &mut Kept,
        residuals: &mut [i32],
        runs: &mut Runs,
    ) {
        let fitted = lpc::fit(window, MAX_ORDER);
        let mut filters = [Filter::default(); MAX_ORDER];
        for order in 1..=fitted.orders {
            if let Some(quantised) = lpc::quantise(&fitted.coefficients[order - 1], order) {
                filters[order - 1] = Filter {
                    fir: filter::describe(&quantised.coefficients, order),
                    iir: filter::Taps::default(),
                    shift: quantised.shift,
                };
            }
        }
        let everyone: [usize; WIDTH] = std::array::from_fn(|index| index);
        self.alone(
            &filters,
            paths,
            &everyone[..paths.len()],
            |order, index| order * WIDTH + index,
            next,
            residuals,
            runs,
        );
    }

    /// Every order of the fit, each a pair with the second filter: over the
    /// residuals a path left, and over the ones the pair would have left.
    fn pairs(
        &self,
        window: &[f64],
        design: &[f64],
        paths: &Ranked<'_>,
        next: &mut Kept,
        residuals: &mut [i32],
        runs: &mut Runs,
    ) {
        let fitted = lpc::fit(window, MAX_ORDER - design.len());
        let fresh = filter::shift_that_fits(design);
        // One for each shift a path may already hold the design at, which it
        // keeps so that the taps need not be restated, and one for the paths
        // that do not hold it.
        let mut groups: [Option<Group>; WIDTH] = [const { None }; WIDTH];
        for (index, path) in paths.iter().enumerate() {
            let held = &path.coding.filter;
            let cap = if filter::same_design(&held.iir, held.shift, design) {
                held.shift
            } else {
                fresh
            };
            let slot = groups
                .iter()
                .position(|group| group.as_ref().is_none_or(|group| group.cap == cap))
                .expect("no more caps than paths");
            let group = groups[slot].get_or_insert(Group {
                cap,
                paths: [0; WIDTH],
                len: 0,
            });
            group.paths[group.len] = index;
            group.len += 1;
        }
        for group in groups.iter().flatten() {
            let members = &group.paths[..group.len];
            let (filters, warm) = filter::pairs(&fitted, design, group.cap, self.past, runs);
            // Those that arrive with a history of their own leave the same
            // residuals on every path.
            let installed: [Filter; MAX_ORDER] = std::array::from_fn(|order| {
                let mut filter = filters[order];
                if filter.fir.order > 0 {
                    filter.iir.state = Some(filter::install(&warm[order], filter.iir.order));
                }
                filter
            });
            self.alone(
                &installed,
                paths,
                members,
                |order, index| index * 2 * MAX_ORDER + order,
                next,
                residuals,
                runs,
            );

            let mut histories = [[0; MAX_IIR_ORDER]; WIDTH];
            for (history, &index) in histories.iter_mut().zip(members) {
                *history = paths[index].residual;
            }
            for (order, filter) in filters.iter().enumerate() {
                if filter.fir.order == 0 {
                    continue;
                }
                let candidate = Candidate::new(*filter);
                lanes::one_filter(
                    filter,
                    &self.signal,
                    &histories[..members.len()],
                    self.samples,
                    runs,
                );
                for (lane, &index) in members.iter().enumerate() {
                    let path = &paths[index];
                    let described = path.description(&candidate);
                    let budget = next.budget(path, described);
                    let Some(extent) = runs
                        .extent(lane)
                        .filter(|extent| filter::may_cost_less(extent, self.samples.len(), budget))
                    else {
                        continue;
                    };
                    runs.copy(lane, residuals);
                    if let Some(candidate) = candidate.priced(Some(extent), residuals, budget) {
                        let arrival = FITTED + (index * 2 * MAX_ORDER + MAX_ORDER + order) as u32;
                        next.offer(arrival, index, path, described, &candidate);
                    }
                }
            }
        }
    }

    /// Offer `members` of the paths filters whose residuals no path's history
    /// enters into: the ones with no second filter, or that bring its history
    /// with them. Each is run and priced once. One of order zero is an order
    /// the fit had nothing for.
    #[allow(clippy::too_many_arguments)]
    fn alone(
        &self,
        filters: &[Filter; MAX_ORDER],
        paths: &Ranked<'_>,
        members: &[usize],
        arrival: impl Fn(usize, usize) -> usize,
        next: &mut Kept,
        residuals: &mut [i32],
        runs: &mut Runs,
    ) {
        let mut histories = [[0; MAX_IIR_ORDER]; MAX_ORDER];
        for (history, filter) in histories.iter_mut().zip(filters) {
            if let Some(state) = &filter.iir.state {
                history.copy_from_slice(&state.values[..MAX_IIR_ORDER]);
            }
        }
        lanes::each_filter(filters, &self.signal, &histories, self.samples, runs);
        for (order, filter) in filters.iter().enumerate() {
            let Some(extent) = runs.extent(order).filter(|_| filter.fir.order > 0) else {
                continue;
            };
            let candidate = Candidate::new(*filter);
            let mut described = [0; WIDTH];
            // As much as the path that can spend the most on it may.
            let mut budget = 0;
            for (described, &index) in described.iter_mut().zip(members) {
                *described = paths[index].description(&candidate);
                budget = budget.max(next.budget(&paths[index], *described));
            }
            if !filter::may_cost_less(&extent, self.samples.len(), budget) {
                continue;
            }
            runs.copy(order, residuals);
            let Some(candidate) = candidate.priced(Some(extent), residuals, budget) else {
                continue;
            };
            for (&described, &index) in described.iter().zip(members) {
                let arrival = FITTED + arrival(order, index) as u32;
                next.offer(arrival, index, &paths[index], described, &candidate);
            }
        }
    }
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
                let spent = search.paths.ranked().iter().map(|path| path.spent).min();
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
        let coding = Coding {
            filter: Filter::default(),
            codebook: 1,
            huff_lsbs: 5,
        };
        let path = Path {
            coding,
            print: Print::of(&coding.filter),
            residual: [0; MAX_IIR_ORDER],
            spent: 0,
            rank: 0,
            arrival: 0,
            described: 90,
            age: 2,
            parent: 0,
        };
        for _ in 0..200 {
            let mut offers = Vec::new();
            let mut all: Vec<(i64, u32, i32)> = Vec::new();
            for arrival in 0..150 {
                let tap = 1024 + 2 * (noise.next() % 40) as i32;
                let mut taps = [0; MAX_ORDER];
                taps[0] = tap;
                let filter = Filter {
                    fir: filter::describe(&taps, 1),
                    iir: filter::Taps::default(),
                    shift: 12,
                };
                // Few enough different prices that many tie.
                let bits = (noise.next() % 100) as usize;
                let mut candidate = Candidate::new(filter);
                candidate.bits = bits;
                candidate.coding.codebook = 1;
                candidate.coding.huff_lsbs = 5;
                // The second filter is restated too: the shift they share moved.
                let described = (filter.fir.cost_bits() + filter.iir.cost_bits()) as i64;
                assert_eq!(path.description(&candidate), described);
                let spent = (bits + RESTATED) as i64 + described;
                all.push((standing(spent, described, 0), arrival, tap));
                offers.push((arrival, described, candidate));
            }
            // In any order but the one they arrive in.
            for at in (1..offers.len()).rev() {
                offers.swap(at, noise.next() as usize % (at + 1));
            }
            let mut next = Kept::default();
            for (arrival, described, candidate) in &offers {
                if candidate.bits < next.budget(&path, *described) {
                    next.offer(*arrival, 0, &path, *described, candidate);
                }
            }
            all.sort_unstable();
            let mut expected: Vec<(i64, u32, i32)> = Vec::new();
            for (rank, arrival, tap) in all {
                if expected.iter().all(|(_, _, other)| *other != tap) {
                    expected.push((rank, arrival, tap));
                }
            }
            expected.truncate(WIDTH);
            let kept: Vec<(i64, u32, i32)> = next
                .ranked()
                .iter()
                .map(|path| {
                    let tap = path.coding.filter.fir.coefficients[0];
                    (path.rank, path.arrival, tap)
                })
                .collect();
            assert_eq!(kept, expected);
            assert_eq!(kept.len(), WIDTH, "a filter kept twice");
        }
    }
}
