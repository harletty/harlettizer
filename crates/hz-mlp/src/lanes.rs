//! Filters run over one block side by side, a residual history to a lane.
//!
//! The second filter runs over its own output, so one run of it cannot be
//! vectorised: each sample waits for the one before. What can be done at once
//! is several runs. The search over an interval has plenty — the same filter
//! from the history each path left, and the filter each path already holds —
//! and they never look at each other.
//!
//! Each kernel is written once, as loops over [`LANES`] independent lanes, and
//! built twice: for the target's baseline and for AVX2. Where thirty-two bits
//! hold a run there are two more, written out for AVX2 and for AVX-512. It is
//! integer arithmetic throughout, so no build can differ from another but by a
//! bug, and the tests hold each to [`filter::residuals_from`](crate::filter).

use crate::filter::{Extent, Filter, MAX_IIR_ORDER};
use crate::format::MAX_BLOCK;
use crate::lpc::MAX_ORDER;

/// How many runs go side by side. Sixteen are the paths the search keeps, and
/// four vectors of four products are about what hides the latency of the
/// feedback.
pub(crate) const LANES: usize = 16;

/// The feedback taps a design has at most. A filter with more is refused
/// outright rather than run without them.
pub(crate) const FEEDBACK: usize = 2;

/// The widest residual a filter may leave is one of the codec's own samples.
const HALF_RANGE: i64 = 1 << 23;

/// What a set of runs left.
pub(crate) struct Runs {
    /// By sample, then by lane.
    residuals: [[i32; LANES]; MAX_BLOCK],
    len: usize,
    /// Bits above the codec's range, for a lane that ever left it.
    beyond: [u64; LANES],
    lowest: [i32; LANES],
    highest: [i32; LANES],
    sums: [u32; LANES],
}

impl Default for Runs {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Runs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runs").field("len", &self.len).finish()
    }
}

impl Runs {
    pub(crate) const fn new() -> Self {
        Self {
            residuals: [[0; LANES]; MAX_BLOCK],
            len: 0,
            beyond: [0; LANES],
            lowest: [0; LANES],
            highest: [0; LANES],
            sums: [0; LANES],
        }
    }

    /// What `lane` left, or `None` where the format cannot carry it: a
    /// residual wider than a sample.
    pub(crate) fn extent(&self, lane: usize) -> Option<Extent> {
        (self.beyond[lane] < 2 * HALF_RANGE as u64).then(|| Extent {
            lowest: self.lowest[lane],
            highest: self.highest[lane],
            sum: self.sums[lane],
        })
    }

    /// The last residuals of a lane, most recent first, as a decoder holds
    /// them after a block no shorter than it holds.
    pub(crate) fn last(&self, lane: usize) -> [i32; MAX_IIR_ORDER] {
        std::array::from_fn(|back| self.residuals[self.len - 1 - back][lane])
    }

    /// Copy out one lane's residuals.
    pub(crate) fn copy(&self, lane: usize, out: &mut [i32]) {
        for (slot, row) in out.iter_mut().zip(&self.residuals[..self.len]) {
            *slot = row[lane];
        }
    }
}

/// One filter, from each of several residual histories.
///
/// `signal` is what the decoder reconstructed last, most recent first, and is
/// the same for every lane, so the first filter's products are too. Lanes past
/// the histories given hold nothing of meaning.
pub(crate) fn one_filter(
    filter: &Filter,
    signal: &[i32; MAX_ORDER],
    histories: &[[i32; MAX_IIR_ORDER]],
    samples: &[i32],
    out: &mut Runs,
) {
    assert!(histories.len() <= LANES && filter.iir.order <= FEEDBACK);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        if narrow::holds(std::slice::from_ref(filter), signal, histories, samples) {
            if crate::wide_vectors() {
                // SAFETY: `wide_vectors` checked for every feature.
                return unsafe { wide::one_filter(filter, signal, histories, samples, out) };
            }
            // SAFETY: this CPU supports AVX2.
            return unsafe { narrow::one_filter(filter, signal, histories, samples, out) };
        }
        // SAFETY: this CPU supports AVX2.
        return unsafe { one_filter_avx2(filter, signal, histories, samples, out) };
    }
    one_filter_inner(filter, signal, histories, samples, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn one_filter_avx2(
    filter: &Filter,
    signal: &[i32; MAX_ORDER],
    histories: &[[i32; MAX_IIR_ORDER]],
    samples: &[i32],
    out: &mut Runs,
) {
    one_filter_inner(filter, signal, histories, samples, out);
}

#[inline(always)]
fn one_filter_inner(
    filter: &Filter,
    signal: &[i32; MAX_ORDER],
    histories: &[[i32; MAX_IIR_ORDER]],
    samples: &[i32],
    out: &mut Runs,
) {
    let input = &timeline(signal, samples);
    let mut sums = [0i64; MAX_BLOCK];
    let sums = &mut sums[..samples.len()];
    products(filter, input, sums);
    let taps: [i32; FEEDBACK] =
        std::array::from_fn(|k| tap(&filter.iir.coefficients, filter.iir.order, k));
    let shift = filter.shift;
    feed_back(
        histories,
        samples,
        out,
        [[taps[0]; LANES], [taps[1]; LANES]],
        |at| [sums[at]; LANES],
        #[inline(always)]
        |sum| sum.map(|sum| sum >> shift),
    );
}

/// A filter to each lane, over the same samples.
pub(crate) fn each_filter(
    filters: &[Filter],
    signal: &[i32; MAX_ORDER],
    histories: &[[i32; MAX_IIR_ORDER]],
    samples: &[i32],
    out: &mut Runs,
) {
    assert!(filters.len() <= LANES && filters.len() == histories.len());
    assert!(filters.iter().all(|filter| filter.iir.order <= FEEDBACK));
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        if narrow::holds(filters, signal, histories, samples) {
            if crate::wide_vectors() {
                // SAFETY: `wide_vectors` checked for every feature.
                return unsafe { wide::each_filter(filters, signal, histories, samples, out) };
            }
            // SAFETY: this CPU supports AVX2.
            return unsafe { narrow::each_filter(filters, signal, histories, samples, out) };
        }
        // SAFETY: this CPU supports AVX2.
        return unsafe { each_filter_avx2(filters, signal, histories, samples, out) };
    }
    each_filter_inner(filters, signal, histories, samples, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn each_filter_avx2(
    filters: &[Filter],
    signal: &[i32; MAX_ORDER],
    histories: &[[i32; MAX_IIR_ORDER]],
    samples: &[i32],
    out: &mut Runs,
) {
    each_filter_inner(filters, signal, histories, samples, out);
}

#[inline(always)]
fn each_filter_inner(
    filters: &[Filter],
    signal: &[i32; MAX_ORDER],
    histories: &[[i32; MAX_IIR_ORDER]],
    samples: &[i32],
    out: &mut Runs,
) {
    if filters.len() <= LANES / 2 {
        each_filter_in::<{ LANES / 2 }>(filters, signal, histories, samples, out);
    } else {
        each_filter_in::<LANES>(filters, signal, histories, samples, out);
    }
}

#[inline(always)]
fn each_filter_in<const N: usize>(
    filters: &[Filter],
    signal: &[i32; MAX_ORDER],
    histories: &[[i32; MAX_IIR_ORDER]],
    samples: &[i32],
    out: &mut Runs,
) {
    let input = &timeline(signal, samples)[..MAX_ORDER + samples.len()];
    // By tap, then by lane; nought where a lane's filter has no such tap.
    let mut first = [[0i32; N]; MAX_ORDER];
    let mut taps = [[0i32; N]; FEEDBACK];
    let mut shifts = [0u32; N];
    let mut deepest = 0;
    for (lane, filter) in filters.iter().enumerate() {
        for (k, row) in first.iter_mut().enumerate() {
            row[lane] = tap(&filter.fir.coefficients, filter.fir.order, k);
        }
        for (k, row) in taps.iter_mut().enumerate() {
            row[lane] = tap(&filter.iir.coefficients, filter.iir.order, k);
        }
        shifts[lane] = filter.shift;
        deepest = deepest.max(filter.fir.order);
    }
    let first = &first[..deepest];
    feed_back(
        histories,
        samples,
        out,
        taps,
        #[inline(always)]
        |at| {
            let mut sums = [0i64; N];
            for (row, &past) in first.iter().zip(input[..MAX_ORDER + at].iter().rev()) {
                for (sum, &tap) in sums.iter_mut().zip(row) {
                    *sum += i64::from(tap) * i64::from(past);
                }
            }
            sums
        },
        #[inline(always)]
        |mut sums| {
            for (sum, shift) in sums.iter_mut().zip(&shifts) {
                *sum >>= shift & 63;
            }
            sums
        },
    );
}

/// The first filter's part of each prediction, a tap at a time.
#[inline(always)]
fn products(filter: &Filter, input: &[i32; MAX_ORDER + MAX_BLOCK], sums: &mut [i64]) {
    for (back, &tap) in filter.fir.coefficients[..filter.fir.order]
        .iter()
        .enumerate()
    {
        for (sum, &past) in sums.iter_mut().zip(&input[MAX_ORDER - 1 - back..]) {
            *sum += i64::from(tap) * i64::from(past);
        }
    }
}

/// The samples behind a block and the block, in time order.
#[inline(always)]
fn timeline(signal: &[i32; MAX_ORDER], samples: &[i32]) -> [i32; MAX_ORDER + MAX_BLOCK] {
    let mut input = [0; MAX_ORDER + MAX_BLOCK];
    for (slot, past) in input.iter_mut().zip(signal.iter().rev()) {
        *slot = *past;
    }
    input[MAX_ORDER..MAX_ORDER + samples.len()].copy_from_slice(samples);
    input
}

#[inline(always)]
fn tap(coefficients: &[i32; MAX_ORDER], order: usize, k: usize) -> i32 {
    if k < order { coefficients[k] } else { 0 }
}

/// The recursion: `products` gives the first filters' part of a prediction at
/// a sample, and `scale` shifts whole predictions down.
///
/// A lane that leaves the codec's range goes on, cut to thirty-two bits so
/// that no product can overflow, and what it leaves is refused at the end.
#[inline(always)]
fn feed_back<const N: usize>(
    histories: &[[i32; MAX_IIR_ORDER]],
    samples: &[i32],
    out: &mut Runs,
    [near, far]: [[i32; N]; FEEDBACK],
    products: impl Fn(usize) -> [i64; N],
    scale: impl Fn([i64; N]) -> [i64; N],
) {
    let mut previous = [0i32; N];
    let mut older = [0i32; N];
    for (lane, history) in histories.iter().enumerate() {
        previous[lane] = history[0];
        older[lane] = history[1];
    }
    let mut beyond = [0u64; N];
    let mut lowest = [i32::MAX; N];
    let mut highest = [i32::MIN; N];
    let mut totals = [0u32; N];
    for (at, (&sample, row)) in samples.iter().zip(&mut out.residuals).enumerate() {
        let mut sums = products(at);
        for lane in 0..N {
            sums[lane] += i64::from(far[lane]) * i64::from(older[lane])
                + i64::from(near[lane]) * i64::from(previous[lane]);
        }
        let predictions = scale(sums);
        let mut next = [0i32; N];
        for lane in 0..N {
            let value = i64::from(sample) - predictions[lane];
            beyond[lane] |= (value + HALF_RANGE) as u64;
            next[lane] = value as i32;
        }
        for lane in 0..N {
            let value = next[lane];
            lowest[lane] = lowest[lane].min(value);
            highest[lane] = highest[lane].max(value);
            // Inside the codec's range a block's sum fits; outside it, the
            // lane is refused whatever this says.
            totals[lane] = totals[lane].wrapping_add((value ^ (value >> 31)) as u32);
        }
        row[..N].copy_from_slice(&next);
        older = previous;
        previous = next;
    }
    out.len = samples.len();
    out.beyond[..N].copy_from_slice(&beyond);
    out.lowest[..N].copy_from_slice(&lowest);
    out.highest[..N].copy_from_slice(&highest);
    out.sums[..N].copy_from_slice(&totals);
}

/// The same runs in thirty-two bits, eight lanes to a vector of AVX2.
///
/// A prediction is `(Σ c·x) >> shift`, and the shift is never less than eight,
/// so the products can be taken in two parts: with `x = 256·h + l`, the sum is
/// `256·H + L` and the prediction `(H + (L >> 8)) >> (shift − 8)`, exactly.
/// Both halves of a sample of twenty-four bits fit in sixteen, as a tap does,
/// and `vpmaddwd` takes two such products a lane and adds them.
///
/// What that needs is that `H` stay inside thirty-two bits, which taps and
/// samples both at their widest would not: [`holds`](narrow::holds) says so
/// before a run starts.
#[cfg(target_arch = "x86_64")]
mod narrow {
    use super::*;
    use std::arch::x86_64::*;

    /// How much of a sample is its low half.
    pub(super) const LOW: u32 = 8;
    /// Lanes to a vector.
    const EIGHT: usize = 8;
    pub(super) const PAIRS: usize = MAX_ORDER / 2;

    /// Whether every run stays inside thirty-two bits until its residuals
    /// leave the codec's range, from which on it is refused whatever it does.
    pub(super) fn holds(
        filters: &[Filter],
        signal: &[i32; MAX_ORDER],
        histories: &[[i32; MAX_IIR_ORDER]],
        samples: &[i32],
    ) -> bool {
        let widest = |values: &[i32]| {
            values
                .iter()
                .fold(0u32, |widest, &x| widest | (x ^ (x >> 31)) as u32)
        };
        let range = HALF_RANGE as u32;
        let past = widest(signal) | widest(samples);
        if past >= range
            || histories
                .iter()
                .any(|history| widest(&history[..FEEDBACK]) >= range)
        {
            return false;
        }
        // No high half is further from nought than this, nor any low one's
        // share once it is carried up.
        let past = i64::from(past >> LOW) + 2;
        let residual = (HALF_RANGE >> LOW) + 2;
        filters.iter().all(|filter| {
            let weight = |taps: &crate::filter::Taps| -> Option<i64> {
                taps.coefficients[..taps.order]
                    .iter()
                    .try_fold(0, |sum, &tap| {
                        i16::try_from(tap)
                            .ok()
                            .map(|tap| sum + i64::from(tap).abs())
                    })
            };
            match (weight(&filter.fir), weight(&filter.iir)) {
                // A bit to spare, so that taking the prediction from a sample
                // cannot wrap either.
                (Some(fir), Some(iir)) => {
                    fir * past + iir * residual < 1 << 30 && (filter.shift >= LOW || fir + iir == 0)
                }
                _ => false,
            }
        })
    }

    /// Two values as `vpmaddwd` takes them.
    #[inline(always)]
    fn pair(near: i32, far: i32) -> i32 {
        (near & 0xffff) | (far << 16)
    }

    /// What `N` lanes from `first` on start from.
    pub(super) struct Start<const N: usize> {
        /// Each lane's feedback taps, a pair.
        pub(super) taps: [i32; N],
        /// How far a prediction is shifted once the low half is off.
        pub(super) shifts: [i32; N],
        /// The last two residuals, their halves in pairs.
        pub(super) high: [i32; N],
        pub(super) low: [i32; N],
    }

    impl<const N: usize> Start<N> {
        pub(super) fn new(
            histories: &[[i32; MAX_IIR_ORDER]],
            first: usize,
            filter: impl Fn(usize) -> Option<Filter>,
        ) -> Self {
            let mut start = Self {
                taps: [0; N],
                shifts: [0; N],
                high: [0; N],
                low: [0; N],
            };
            for lane in 0..N {
                if let Some(filter) = filter(first + lane) {
                    let iir = &filter.iir;
                    start.taps[lane] = pair(
                        tap(&iir.coefficients, iir.order, 0),
                        tap(&iir.coefficients, iir.order, 1),
                    );
                    start.shifts[lane] = filter.shift.saturating_sub(LOW) as i32;
                }
                if let Some(history) = histories.get(first + lane) {
                    start.high[lane] = pair(history[0] >> LOW, history[1] >> LOW);
                    start.low[lane] = pair(history[0] & 0xff, history[1] & 0xff);
                }
            }
            start
        }
    }

    /// Each sample's halves beside those of the one before it, so that a pair
    /// of taps finds its pair of samples wherever it looks.
    pub(super) fn halves(
        signal: &[i32; MAX_ORDER],
        samples: &[i32],
    ) -> [[i32; MAX_ORDER + MAX_BLOCK]; 2] {
        let input = timeline(signal, samples);
        let mut halves = [[0; MAX_ORDER + MAX_BLOCK]; 2];
        let [high, low] = &mut halves;
        for at in 1..MAX_ORDER + samples.len() {
            high[at] = pair(input[at] >> LOW, input[at - 1] >> LOW);
            low[at] = pair(input[at] & 0xff, input[at - 1] & 0xff);
        }
        halves
    }

    /// The `k`th pair of each lane's first taps, from the first of `filters`.
    pub(super) fn pairs<const N: usize>(filters: &[Filter], k: usize) -> [i32; N] {
        let mut pairs = [0; N];
        for (slot, filter) in pairs.iter_mut().zip(filters) {
            let fir = &filter.fir;
            *slot = pair(
                tap(&fir.coefficients, fir.order, 2 * k),
                tap(&fir.coefficients, fir.order, 2 * k + 1),
            );
        }
        pairs
    }

    /// Note what lanes from `first` on left. The first residual out of range
    /// is exact, so the extremes have it.
    pub(super) fn note<const N: usize>(
        first: usize,
        [lowest, highest, sums]: [[i32; N]; 3],
        out: &mut Runs,
    ) {
        for lane in 0..N {
            out.lowest[first + lane] = lowest[lane];
            out.highest[first + lane] = highest[lane];
            out.sums[first + lane] = sums[lane] as u32;
            out.beyond[first + lane] = (i64::from(lowest[lane]) + HALF_RANGE) as u64
                | (i64::from(highest[lane]) + HALF_RANGE) as u64;
        }
    }

    #[target_feature(enable = "avx2")]
    fn load(values: &[i32; EIGHT]) -> __m256i {
        // SAFETY: the array is thirty-two bytes, and the load asks for no
        // alignment.
        unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn store(value: __m256i, out: &mut [i32]) {
        let out: &mut [i32; EIGHT] = out.try_into().expect("room for a vector");
        // SAFETY: as for the load.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), value) }
    }

    /// Eight lanes of the recursion, as [`Start`] has them.
    struct Lanes {
        taps: __m256i,
        shifts: __m256i,
        high: __m256i,
        low: __m256i,
        lowest: __m256i,
        highest: __m256i,
        sum: __m256i,
    }

    impl Lanes {
        #[target_feature(enable = "avx2")]
        fn new(
            histories: &[[i32; MAX_IIR_ORDER]],
            first: usize,
            filter: impl Fn(usize) -> Option<Filter>,
        ) -> Self {
            let start = Start::new(histories, first, filter);
            Self {
                taps: load(&start.taps),
                shifts: load(&start.shifts),
                high: load(&start.high),
                low: load(&start.low),
                lowest: _mm256_set1_epi32(i32::MAX),
                highest: _mm256_set1_epi32(i32::MIN),
                sum: _mm256_setzero_si256(),
            }
        }

        /// The residuals of one sample, given the halves of what the first
        /// filters make of the samples before it.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn step(&mut self, sample: __m256i, high: __m256i, low: __m256i) -> __m256i {
            let high = _mm256_add_epi32(high, _mm256_madd_epi16(self.taps, self.high));
            let low = _mm256_add_epi32(low, _mm256_madd_epi16(self.taps, self.low));
            let whole = _mm256_add_epi32(high, _mm256_srai_epi32::<{ LOW as i32 }>(low));
            let residual = _mm256_sub_epi32(sample, _mm256_srav_epi32(whole, self.shifts));
            self.high = _mm256_blend_epi16::<0x55>(
                _mm256_slli_epi32::<16>(self.high),
                _mm256_srai_epi32::<{ LOW as i32 }>(residual),
            );
            self.low = _mm256_or_si256(
                _mm256_slli_epi32::<16>(self.low),
                _mm256_and_si256(residual, _mm256_set1_epi32(0xff)),
            );
            self.lowest = _mm256_min_epi32(self.lowest, residual);
            self.highest = _mm256_max_epi32(self.highest, residual);
            let distance = _mm256_xor_si256(residual, _mm256_srai_epi32::<31>(residual));
            self.sum = _mm256_add_epi32(self.sum, distance);
            residual
        }

        #[target_feature(enable = "avx2")]
        fn finish(self, first: usize, out: &mut Runs) {
            let mut left = [[0; EIGHT]; 3];
            for (value, left) in [self.lowest, self.highest, self.sum]
                .into_iter()
                .zip(&mut left)
            {
                store(value, left);
            }
            note(first, left, out);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn one_filter(
        filter: &Filter,
        signal: &[i32; MAX_ORDER],
        histories: &[[i32; MAX_IIR_ORDER]],
        samples: &[i32],
        out: &mut Runs,
    ) {
        let mut sums = [0i64; MAX_BLOCK];
        products(
            filter,
            &timeline(signal, samples),
            &mut sums[..samples.len()],
        );
        for first in (0..histories.len()).step_by(2 * EIGHT) {
            let mut near = Lanes::new(histories, first, |_| Some(*filter));
            let mut far = Lanes::new(histories, first + EIGHT, |_| Some(*filter));
            let both = histories.len() > first + EIGHT;
            for ((&sample, &sum), row) in samples.iter().zip(&sums).zip(&mut out.residuals) {
                let sample = _mm256_set1_epi32(sample);
                let high = _mm256_set1_epi32((sum >> LOW) as i32);
                let low = _mm256_set1_epi32((sum & 0xff) as i32);
                store(near.step(sample, high, low), &mut row[first..first + EIGHT]);
                if both {
                    let lanes = first + EIGHT..first + 2 * EIGHT;
                    store(far.step(sample, high, low), &mut row[lanes]);
                }
            }
            near.finish(first, out);
            if both {
                far.finish(first + EIGHT, out);
            }
        }
        out.len = samples.len();
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn each_filter(
        filters: &[Filter],
        signal: &[i32; MAX_ORDER],
        histories: &[[i32; MAX_IIR_ORDER]],
        samples: &[i32],
        out: &mut Runs,
    ) {
        let [high, low] = halves(signal, samples);
        let deepest = filters.iter().map(|filter| filter.fir.order).max();
        match deepest.unwrap_or(0).div_ceil(2) {
            0 => run::<0>(filters, &high, &low, histories, samples, out),
            1 => run::<1>(filters, &high, &low, histories, samples, out),
            2 => run::<2>(filters, &high, &low, histories, samples, out),
            3 => run::<3>(filters, &high, &low, histories, samples, out),
            _ => run::<PAIRS>(filters, &high, &low, histories, samples, out),
        }
    }

    /// [`each_filter`], with no more than `P` pairs of taps to a filter.
    #[target_feature(enable = "avx2")]
    fn run<const P: usize>(
        filters: &[Filter],
        high: &[i32; MAX_ORDER + MAX_BLOCK],
        low: &[i32; MAX_ORDER + MAX_BLOCK],
        histories: &[[i32; MAX_IIR_ORDER]],
        samples: &[i32],
        out: &mut Runs,
    ) {
        for first in (0..filters.len()).step_by(EIGHT) {
            let mut taps = [_mm256_setzero_si256(); P];
            for (k, taps) in taps.iter_mut().enumerate() {
                *taps = load(&pairs(&filters[first..], k));
            }
            let mut lanes = Lanes::new(histories, first, |lane| filters.get(lane).copied());
            for (at, (&sample, row)) in samples.iter().zip(&mut out.residuals).enumerate() {
                let mut sums = [_mm256_setzero_si256(); 2];
                for (k, taps) in taps.iter().enumerate() {
                    let newest = MAX_ORDER + at - 1 - 2 * k;
                    for (sum, half) in sums.iter_mut().zip([high, low]) {
                        let past = _mm256_set1_epi32(half[newest]);
                        *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(*taps, past));
                    }
                }
                let residual = lanes.step(_mm256_set1_epi32(sample), sums[0], sums[1]);
                store(residual, &mut row[first..first + EIGHT]);
            }
            lanes.finish(first, out);
        }
        out.len = samples.len();
    }
}

/// [`narrow`], sixteen lanes to a vector of AVX-512: every run at once.
///
/// `vpdpwssd` adds the products `vpmaddwd` takes to a sum in one step.
#[cfg(target_arch = "x86_64")]
mod wide {
    use super::narrow::{LOW, PAIRS, Start, halves, note, pairs};
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    fn load(values: &[i32; LANES]) -> __m512i {
        // SAFETY: the array is sixty-four bytes, and the load asks for no
        // alignment.
        unsafe { _mm512_loadu_si512(values.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx512f")]
    fn store(value: __m512i, out: &mut [i32; LANES]) {
        // SAFETY: as for the load.
        unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), value) }
    }

    /// Sixteen lanes of the recursion, as [`Start`] has them.
    struct Lanes {
        taps: __m512i,
        shifts: __m512i,
        high: __m512i,
        low: __m512i,
        lowest: __m512i,
        highest: __m512i,
        sum: __m512i,
    }

    impl Lanes {
        #[target_feature(enable = "avx512f")]
        fn new(
            histories: &[[i32; MAX_IIR_ORDER]],
            filter: impl Fn(usize) -> Option<Filter>,
        ) -> Self {
            let start = Start::new(histories, 0, filter);
            Self {
                taps: load(&start.taps),
                shifts: load(&start.shifts),
                high: load(&start.high),
                low: load(&start.low),
                lowest: _mm512_set1_epi32(i32::MAX),
                highest: _mm512_set1_epi32(i32::MIN),
                sum: _mm512_setzero_si512(),
            }
        }

        /// The residuals of one sample, given the halves of what the first
        /// filters make of the samples before it.
        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        fn step(&mut self, sample: __m512i, high: __m512i, low: __m512i) -> __m512i {
            let high = _mm512_dpwssd_epi32(high, self.taps, self.high);
            let low = _mm512_dpwssd_epi32(low, self.taps, self.low);
            let whole = _mm512_add_epi32(high, _mm512_srai_epi32::<LOW>(low));
            let residual = _mm512_sub_epi32(sample, _mm512_srav_epi32(whole, self.shifts));
            self.high = _mm512_mask_blend_epi16(
                0x5555_5555,
                _mm512_slli_epi32::<16>(self.high),
                _mm512_srai_epi32::<LOW>(residual),
            );
            self.low = _mm512_or_si512(
                _mm512_slli_epi32::<16>(self.low),
                _mm512_and_si512(residual, _mm512_set1_epi32(0xff)),
            );
            self.lowest = _mm512_min_epi32(self.lowest, residual);
            self.highest = _mm512_max_epi32(self.highest, residual);
            let distance = _mm512_xor_si512(residual, _mm512_srai_epi32::<31>(residual));
            self.sum = _mm512_add_epi32(self.sum, distance);
            residual
        }

        #[target_feature(enable = "avx512f")]
        fn finish(self, out: &mut Runs) {
            let mut left = [[0; LANES]; 3];
            for (value, left) in [self.lowest, self.highest, self.sum]
                .into_iter()
                .zip(&mut left)
            {
                store(value, left);
            }
            note(0, left, out);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub(super) fn one_filter(
        filter: &Filter,
        signal: &[i32; MAX_ORDER],
        histories: &[[i32; MAX_IIR_ORDER]],
        samples: &[i32],
        out: &mut Runs,
    ) {
        let mut sums = [0i64; MAX_BLOCK];
        products(
            filter,
            &timeline(signal, samples),
            &mut sums[..samples.len()],
        );
        let mut lanes = Lanes::new(histories, |_| Some(*filter));
        for ((&sample, &sum), row) in samples.iter().zip(&sums).zip(&mut out.residuals) {
            let high = _mm512_set1_epi32((sum >> LOW) as i32);
            let low = _mm512_set1_epi32((sum & 0xff) as i32);
            store(lanes.step(_mm512_set1_epi32(sample), high, low), row);
        }
        lanes.finish(out);
        out.len = samples.len();
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub(super) fn each_filter(
        filters: &[Filter],
        signal: &[i32; MAX_ORDER],
        histories: &[[i32; MAX_IIR_ORDER]],
        samples: &[i32],
        out: &mut Runs,
    ) {
        let halves = halves(signal, samples);
        let deepest = filters.iter().map(|filter| filter.fir.order).max();
        match deepest.unwrap_or(0).div_ceil(2) {
            0 => run::<0>(filters, &halves, histories, samples, out),
            1 => run::<1>(filters, &halves, histories, samples, out),
            2 => run::<2>(filters, &halves, histories, samples, out),
            3 => run::<3>(filters, &halves, histories, samples, out),
            _ => run::<PAIRS>(filters, &halves, histories, samples, out),
        }
    }

    /// [`each_filter`], with no more than `P` pairs of taps to a filter.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    fn run<const P: usize>(
        filters: &[Filter],
        halves: &[[i32; MAX_ORDER + MAX_BLOCK]; 2],
        histories: &[[i32; MAX_IIR_ORDER]],
        samples: &[i32],
        out: &mut Runs,
    ) {
        let mut taps = [_mm512_setzero_si512(); P];
        for (k, taps) in taps.iter_mut().enumerate() {
            *taps = load(&pairs(filters, k));
        }
        let mut lanes = Lanes::new(histories, |lane| filters.get(lane).copied());
        for (at, (&sample, row)) in samples.iter().zip(&mut out.residuals).enumerate() {
            let mut sums = [_mm512_setzero_si512(); 2];
            for (k, taps) in taps.iter().enumerate() {
                let newest = MAX_ORDER + at - 1 - 2 * k;
                for (sum, half) in sums.iter_mut().zip(halves) {
                    *sum = _mm512_dpwssd_epi32(*sum, *taps, _mm512_set1_epi32(half[newest]));
                }
            }
            store(lanes.step(_mm512_set1_epi32(sample), sums[0], sums[1]), row);
        }
        lanes.finish(out);
        out.len = samples.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::{self, State, Taps};

    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A signed value of at most `bits`, both ends of the range included
        /// and met often.
        fn signed(&mut self, bits: u32) -> i32 {
            let top = (1i64 << (bits - 1)) - 1;
            match self.next() % 8 {
                0 => top as i32,
                1 => !top as i32,
                _ => ((self.next() as i64) >> (64 - bits)) as i32,
            }
        }

        fn taps(&mut self, order: usize, bits: u32) -> Taps {
            let mut coefficients = [0; MAX_ORDER];
            for slot in &mut coefficients[..order] {
                *slot = self.signed(bits);
            }
            filter::describe(&coefficients, order)
        }
    }

    type One = fn(&Filter, &[i32; MAX_ORDER], &[[i32; MAX_IIR_ORDER]], &[i32], &mut Runs);
    type Each = fn(&[Filter], &[i32; MAX_ORDER], &[[i32; MAX_IIR_ORDER]], &[i32], &mut Runs);

    /// Both builds, or the one there is.
    fn builds() -> Vec<(&'static str, One, Each)> {
        #[allow(unused_mut)]
        let mut builds: Vec<(&'static str, One, Each)> =
            vec![("portable", one_filter_inner, each_filter_inner)];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            builds.push((
                "AVX2",
                // SAFETY: the CPU feature was just checked.
                |a, b, c, d, e| unsafe { one_filter_avx2(a, b, c, d, e) },
                // SAFETY: as above.
                |a, b, c, d, e| unsafe { each_filter_avx2(a, b, c, d, e) },
            ));
        }
        builds
    }

    /// The kernels in thirty-two bits this CPU takes.
    #[cfg(target_arch = "x86_64")]
    fn narrow_builds() -> Vec<(&'static str, One, Each)> {
        let mut builds: Vec<(&'static str, One, Each)> = Vec::new();
        if std::is_x86_feature_detected!("avx2") {
            builds.push((
                "narrow, AVX2",
                // SAFETY: the CPU feature was just checked.
                |a, b, c, d, e| unsafe { narrow::one_filter(a, b, c, d, e) },
                // SAFETY: as above.
                |a, b, c, d, e| unsafe { narrow::each_filter(a, b, c, d, e) },
            ));
        }
        if crate::wide_vectors() {
            builds.push((
                "narrow, AVX-512",
                // SAFETY: the CPU features were just checked.
                |a, b, c, d, e| unsafe { wide::one_filter(a, b, c, d, e) },
                // SAFETY: as above.
                |a, b, c, d, e| unsafe { wide::each_filter(a, b, c, d, e) },
            ));
        }
        builds
    }

    fn check(name: &str, runs: &Runs, lane: usize, filter: &Filter, state: State, x: &[i32]) {
        let mut expected = vec![0; x.len()];
        let width = filter::residuals_from(filter, state, x, &mut expected);
        let extent = runs.extent(lane);
        assert_eq!(extent.is_some(), width <= 24, "{name}, lane {lane}");
        let Some(extent) = extent else { return };
        let mut got = vec![0; x.len()];
        runs.copy(lane, &mut got);
        assert_eq!(got, expected, "{name}, lane {lane}");
        let distance = |&x: &i32| if x < 0 { !x as u32 } else { x as u32 };
        assert_eq!(
            extent,
            Extent {
                lowest: *expected.iter().min().unwrap(),
                highest: *expected.iter().max().unwrap(),
                sum: expected.iter().map(distance).sum(),
            },
            "{name}, lane {lane}"
        );
    }

    /// Every lane of either kernel, in either build, leaves what the filter
    /// run alone leaves: at every order, block length and shift, from quiet
    /// material to the widest there is, with taps that are stable and taps
    /// that run away.
    #[test]
    fn a_lane_is_the_filter_run_alone() {
        let mut noise = Noise(0x6c61_6e65_7321);
        let mut runs = Runs::new();
        let mut refused = 0;
        #[cfg(target_arch = "x86_64")]
        let (mut narrow_runs, mut narrow_refused) = (0, 0);
        for case in 0..2_000 {
            let len = [1, 7, 8, 32, 40, 72, 80, 152, 160][case % 9];
            let bits = 2 + (noise.next() % 23) as u32;
            let samples: Vec<i32> = (0..len).map(|_| noise.signed(bits)).collect();
            let signal = std::array::from_fn(|_| noise.signed(bits));
            let lanes = 1 + noise.next() as usize % LANES;
            // As wide as a history can be, and as narrow as the block.
            let wide = if case % 5 == 0 { 32 } else { bits };
            let histories: Vec<[i32; MAX_IIR_ORDER]> = (0..lanes)
                .map(|_| std::array::from_fn(|_| noise.signed(wide)))
                .collect();
            let filters: Vec<Filter> = (0..lanes)
                .map(|_| {
                    let tap_bits = 2 + (noise.next() % 14) as u32;
                    let fir = noise.next() as usize % (MAX_ORDER + 1);
                    let iir = noise.next() as usize % (FEEDBACK + 1);
                    Filter {
                        fir: noise.taps(fir, tap_bits),
                        iir: noise.taps(iir, tap_bits),
                        shift: 8 + (noise.next() % 8) as u32,
                    }
                })
                .collect();
            #[cfg(target_arch = "x86_64")]
            for (name, one, each) in narrow_builds() {
                if narrow::holds(&filters, &signal, &histories, &samples) {
                    each(&filters, &signal, &histories, &samples, &mut runs);
                    for (lane, (filter, &residual)) in filters.iter().zip(&histories).enumerate() {
                        let state = State { signal, residual };
                        check(name, &runs, lane, filter, state, &samples);
                        narrow_refused += usize::from(runs.extent(lane).is_none());
                    }
                }
                if narrow::holds(&filters[..1], &signal, &histories, &samples) {
                    narrow_runs += 1;
                    one(&filters[0], &signal, &histories, &samples, &mut runs);
                    for (lane, &residual) in histories.iter().enumerate() {
                        let state = State { signal, residual };
                        check(name, &runs, lane, &filters[0], state, &samples);
                    }
                }
            }
            for (name, one, each) in builds() {
                each(&filters, &signal, &histories, &samples, &mut runs);
                for (lane, (filter, &residual)) in filters.iter().zip(&histories).enumerate() {
                    check(
                        name,
                        &runs,
                        lane,
                        filter,
                        State { signal, residual },
                        &samples,
                    );
                    refused += usize::from(runs.extent(lane).is_none());
                }
                one(&filters[0], &signal, &histories, &samples, &mut runs);
                for (lane, &residual) in histories.iter().enumerate() {
                    let state = State { signal, residual };
                    check(name, &runs, lane, &filters[0], state, &samples);
                }
            }
        }
        assert!(refused > 100, "no run ever left the range");
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            assert!(
                narrow_runs > 500 && narrow_refused > 100,
                "{narrow_runs} {narrow_refused}"
            );
        }
    }
}
