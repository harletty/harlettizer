//! Sums of products over an interval's channels, and the sums taken off them.
//!
//! What a matrix is chosen and fitted by are sums of products of samples,
//! accumulated in doubles in the samples' order — and the order is part of
//! the answer, since a double rounds. But a sample is an integer, and so is
//! every product and every partial sum, and a double holds an integer exactly
//! up to [`EXACT`]. No partial sum of `a·b`, taken in any order, is further
//! from nought than `√(Σa²·Σb²)`. So where both energies stay under it nothing
//! rounds, and the sum can be taken several samples at a time, or a piece at a
//! time, or read from a sum somebody else took. Where one does not, it is
//! taken in order.
//!
//! An energy says so of itself: its partial sums only grow, and rounding
//! cannot take one that reached [`EXACT`] back under it.
//!
//! Each kernel is written once and built three times: for the target's
//! baseline, for AVX2 and for AVX-512.

use crate::matrix::{FRACTION, MAX_FIT_SOURCES};

/// The largest magnitude up to which a double holds every integer.
const EXACT: f64 = (1u64 << f64::MANTISSA_DIGITS) as f64;

/// Build a kernel for AVX2 and for AVX-512 beside its baseline, and run the
/// widest the CPU takes.
macro_rules! built_for_each {
    ($(#[$doc:meta])* $vis:vis fn $name:ident / $avx2:ident / $avx512:ident / $inner:ident
        $([const $n:ident: usize])? ($($arg:ident: $of:ty),* $(,)?) $(-> $out:ty)?) => {
        $(#[$doc])*
        $vis fn $name$(<const $n: usize>)?($($arg: $of),*) $(-> $out)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn $avx2$(<const $n: usize>)?($($arg: $of),*) $(-> $out)? {
                    $inner($($arg),*)
                }
                #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
                fn $avx512$(<const $n: usize>)?($($arg: $of),*) $(-> $out)? {
                    $inner($($arg),*)
                }
                if crate::wide_vectors() {
                    // SAFETY: `wide_vectors` checked for every feature.
                    return unsafe { $avx512($($arg),*) };
                }
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: this CPU supports AVX2.
                    return unsafe { $avx2($($arg),*) };
                }
            }
            $inner($($arg),*)
        }
    };
}

/// The sum in the samples' order, whatever it rounds to.
fn in_order(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (a, b)| sum + a * b)
}

built_for_each! {
    /// The sum in no order in particular.
    fn in_any_order / in_any_order_avx2 / in_any_order_avx512 / in_any_order_inner(a: &[f64], b: &[f64]) -> f64
}

#[inline(always)]
fn in_any_order_inner(a: &[f64], b: &[f64]) -> f64 {
    const LANES: usize = 16;
    let mut sums = [0.0; LANES];
    let (a, b) = (&a[..a.len().min(b.len())], &b[..a.len().min(b.len())]);
    let (runs, others) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let left = in_order(runs.remainder(), others.remainder());
    for (a, b) in runs.zip(others) {
        for lane in 0..LANES {
            sums[lane] += a[lane] * b[lane];
        }
    }
    sums.iter().fold(left, |sum, lane| sum + lane)
}

/// `Σa²`, as [`in_order`] has it.
pub(crate) fn energy(a: &[f64]) -> f64 {
    let sum = in_any_order(a, a);
    if sum < EXACT { sum } else { in_order(a, a) }
}

/// `Σa·b`, as [`in_order`] has it, for channels of these energies.
pub(crate) fn dot(a: &[f64], b: &[f64], energies: [f64; 2]) -> f64 {
    if energies.iter().all(|&energy| energy < EXACT) {
        in_any_order(a, b)
    } else {
        in_order(a, b)
    }
}

/// An interval's channels thinned out to rank sources by, and every sum of
/// products of two of them.
pub(crate) struct Ranked {
    pub(crate) samples: Vec<Vec<i32>>,
    pub(crate) columns: Vec<Vec<f64>>,
    /// By channel, then by channel.
    pub(crate) sums: Vec<Vec<f64>>,
}

impl Ranked {
    /// One sample in `stride` of each channel.
    pub(crate) fn new(interval: &[Vec<i32>], stride: usize) -> Self {
        let samples: Vec<Vec<i32>> = interval
            .iter()
            .map(|channel| channel.iter().step_by(stride).copied().collect())
            .collect();
        let columns: Vec<Vec<f64>> = samples
            .iter()
            .map(|channel| channel.iter().copied().map(f64::from).collect())
            .collect();
        let energies: Vec<f64> = columns.iter().map(|column| energy(column)).collect();
        let mut sums = vec![vec![0.0; columns.len()]; columns.len()];
        for (row, column) in columns.iter().enumerate() {
            sums[row][row] = energies[row];
            for other in 0..row {
                let sum = dot(column, &columns[other], [energies[row], energies[other]]);
                sums[row][other] = sum;
                sums[other][row] = sum;
            }
        }
        Self {
            samples,
            columns,
            sums,
        }
    }

    pub(crate) fn energy(&self, channel: usize) -> f64 {
        self.sums[channel][channel]
    }
}

/// How many channels a fit reads: its target, then its sources.
const FITTED: usize = MAX_FIT_SOURCES + 1;

/// Every sum of products of two of a fit's channels, over some of an
/// interval; those of a longer passage are the sums of those of its pieces.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Moments([[f64; FITTED]; FITTED]);

impl Moments {
    /// The first of `channels` is the target.
    pub(crate) fn of(channels: &[&[i32]]) -> Self {
        match *channels {
            [a, b] => Self(moments([a, b])),
            [a, b, c] => Self(moments([a, b, c])),
            [a, b, c, d] => Self(moments([a, b, c, d])),
            _ => unreachable!("a fit of one source to three"),
        }
    }

    pub(crate) fn add(&mut self, piece: &Self) {
        for (row, other) in self.0.iter_mut().zip(&piece.0) {
            for (sum, other) in row.iter_mut().zip(other) {
                *sum += other;
            }
        }
    }

    /// Whether these sums, and those of every piece, are exact.
    pub(crate) fn exact(&self) -> bool {
        (0..FITTED).all(|channel| self.0[channel][channel] < EXACT)
    }

    /// Of source and source, from nought.
    pub(crate) fn normal(&self) -> [[f64; MAX_FIT_SOURCES]; MAX_FIT_SOURCES] {
        std::array::from_fn(|row| std::array::from_fn(|column| self.0[row + 1][column + 1]))
    }

    /// Of source and target.
    pub(crate) fn cross(&self) -> [f64; MAX_FIT_SOURCES] {
        std::array::from_fn(|source| self.0[source + 1][0])
    }
}

built_for_each! {
    fn moments / moments_avx2 / moments_avx512 / moments_inner [const N: usize] (channels: [&[i32]; N])
        -> [[f64; FITTED]; FITTED]
}

#[inline(always)]
fn moments_inner<const N: usize>(channels: [&[i32]; N]) -> [[f64; FITTED]; FITTED] {
    const LANES: usize = 4;
    let len = channels.iter().map(|channel| channel.len()).min();
    let len = len.unwrap_or(0);
    let channels = channels.map(|channel| &channel[..len]);
    let mut sums = [[[0.0; LANES]; FITTED]; FITTED];
    let whole = len / LANES * LANES;
    for at in (0..whole).step_by(LANES) {
        let run: [[f64; LANES]; N] = std::array::from_fn(|channel| {
            let run: &[i32; LANES] = channels[channel][at..at + LANES].try_into().expect("four");
            run.map(f64::from)
        });
        for row in 0..N {
            for column in 0..=row {
                for lane in 0..LANES {
                    sums[row][column][lane] += run[row][lane] * run[column][lane];
                }
            }
        }
    }
    let mut out = [[0.0; FITTED]; FITTED];
    for row in 0..N {
        for column in 0..=row {
            let rest = channels[row][whole..]
                .iter()
                .zip(&channels[column][whole..]);
            let sum = rest
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .chain(sums[row][column])
                .fold(0.0, |sum, part| sum + part);
            out[row][column] = sum;
            out[column][row] = sum;
        }
    }
    out
}

/// What a matrix of up to [`MAX_FIT_SOURCES`] sources leaves of its target.
///
/// The decoder accumulates every source at the matrix accumulator's own scale
/// and shifts once at the end, so the inverse has to as well: shifting each
/// term on its own rounds differently and the stream decodes to something
/// else.
pub(crate) fn take_off(target: &[i32], sources: &[&[i32]], weights: &[i32], out: &mut Vec<i32>) {
    out.clear();
    out.resize(target.len(), 0);
    match (sources, weights) {
        (&[a], &[u, ..]) => taken_off(target, [a], [u], out),
        (&[a, b], &[u, v, ..]) => taken_off(target, [a, b], [u, v], out),
        (&[a, b, c], &[u, v, w, ..]) => taken_off(target, [a, b, c], [u, v, w], out),
        _ => unreachable!("a matrix of one source to three"),
    }
}

built_for_each! {
    fn taken_off / taken_off_avx2 / taken_off_avx512 / taken_off_inner [const N: usize]
        (target: &[i32], sources: [&[i32]; N], weights: [i32; N], out: &mut [i32])
}

#[inline(always)]
fn taken_off_inner<const N: usize>(
    target: &[i32],
    sources: [&[i32]; N],
    weights: [i32; N],
    out: &mut [i32],
) {
    let sources = sources.map(|source| &source[..target.len()]);
    for (at, (slot, &sample)) in out[..target.len()].iter_mut().zip(target).enumerate() {
        let mut sum = 0i64;
        for k in 0..N {
            sum += i64::from(sources[k][at]) * i64::from(weights[k]);
        }
        *slot = sample - (sum >> FRACTION) as i32;
    }
}

built_for_each! {
    /// Whether every sample is in `-domain..domain`.
    pub(crate) fn within / within_avx2 / within_avx512 / within_inner(samples: &[i32], domain: i32) -> bool
}

#[inline(always)]
fn within_inner(samples: &[i32], domain: i32) -> bool {
    // Every one looked at: a run of them at once, and almost always all are.
    !samples.iter().fold(false, |out, &sample| {
        out | (sample < -domain) | (sample >= domain)
    })
}

built_for_each! {
    /// Add `by` times each of `samples` to a sum of its own.
    pub(crate) fn accumulate / accumulate_avx2 / accumulate_avx512 / accumulate_inner
        (sums: &mut [i64], samples: &[i32], by: i32)
}

#[inline(always)]
fn accumulate_inner(sums: &mut [i64], samples: &[i32], by: i32) {
    for (sum, &sample) in sums.iter_mut().zip(samples) {
        *sum += i64::from(sample) * i64::from(by);
    }
}

built_for_each! {
    /// Take each sum, `shift` bits down, off its sample.
    pub(crate) fn settle / settle_avx2 / settle_avx512 / settle_inner(samples: &mut [i32], sums: &[i64], shift: u32)
}

#[inline(always)]
fn settle_inner(samples: &mut [i32], sums: &[i64], shift: u32) {
    for (sample, &sum) in samples.iter_mut().zip(sums) {
        *sample -= (sum >> shift) as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// `len` signed values of `bits` bits, the ends of the range common.
        fn channel(&mut self, len: usize, bits: u32) -> Vec<i32> {
            let top = ((1i64 << (bits - 1)) - 1) as i32;
            (0..len)
                .map(|_| match self.next() % 8 {
                    0 => top,
                    1 => !top,
                    _ => ((self.next() as i64) >> (64 - bits)) as i32,
                })
                .collect()
        }
    }

    fn floats(channel: &[i32]) -> Vec<f64> {
        channel.iter().copied().map(f64::from).collect()
    }

    /// Quiet channels and channels so loud that a double rounds, at every
    /// length around a vector's: a sum is the one taken in order, to the bit.
    #[test]
    fn a_sum_is_the_one_taken_in_order() {
        crate::builds::each(|| {
            let mut noise = Noise(0x7072_6f64_7563_7473);
            let (mut exact, mut rounded) = (0, 0);
            for case in 0..600 {
                let len = [0, 1, 3, 4, 15, 16, 17, 33, 2560, 5120][case % 10];
                let bits = [2, 12, 20, 24, 32][case / 10 % 5];
                let other = [24, 4, 31, 18][case / 50 % 4];
                let (a, b) = (noise.channel(len, bits), noise.channel(len, other));
                let (a, b) = (floats(&a), floats(&b));
                assert_eq!(
                    in_any_order_inner(&a, &b).to_bits(),
                    in_any_order(&a, &b).to_bits()
                );
                let energies = [energy(&a), energy(&b)];
                assert_eq!(energies[0].to_bits(), in_order(&a, &a).to_bits());
                assert_eq!(dot(&a, &b, energies).to_bits(), in_order(&a, &b).to_bits());
                if energies.iter().all(|&energy| energy < EXACT) {
                    exact += 1;
                } else {
                    rounded += usize::from(in_any_order(&a, &b) != in_order(&a, &b));
                }
            }
            assert!(exact > 100 && rounded > 10, "{exact} {rounded}");
        });
    }

    /// The moments of a passage are the sums taken in order wherever they say
    /// they are exact, taken whole or in pieces, in every build.
    #[test]
    fn moments_are_the_sums_taken_in_order() {
        crate::builds::each(|| {
            let mut noise = Noise(0x6d6f_6d65_6e74_7321);
            let mut inexact = 0;
            for case in 0..240 {
                let len = [1, 3, 4, 41, 160, 5120][case % 6];
                let count = 2 + case / 6 % 3;
                let channels: Vec<Vec<i32>> = (0..count)
                    .map(|channel| {
                        noise.channel(len, [8, 16, 20, 24, 32][(case / 18 + channel) % 5])
                    })
                    .collect();
                let views: Vec<&[i32]> = channels.iter().map(Vec::as_slice).collect();
                let whole = Moments::of(&views);
                let cut = len / 3;
                let head: Vec<&[i32]> = views.iter().map(|view| &view[..cut]).collect();
                let tail: Vec<&[i32]> = views.iter().map(|view| &view[cut..]).collect();
                let mut pieces = Moments::of(&head);
                pieces.add(&Moments::of(&tail));
                assert_eq!(whole.exact(), pieces.exact());
                match *views.as_slice() {
                    [a, b] => assert_eq!(moments_inner([a, b]), whole.0),
                    [a, b, c] => assert_eq!(moments_inner([a, b, c]), whole.0),
                    [a, b, c, d] => assert_eq!(moments_inner([a, b, c, d]), whole.0),
                    _ => unreachable!(),
                }
                if !whole.exact() {
                    inexact += 1;
                    continue;
                }
                assert_eq!(whole, pieces);
                for (row, a) in channels.iter().enumerate() {
                    for (column, b) in channels.iter().enumerate() {
                        let sum = in_order(&floats(a), &floats(b));
                        assert_eq!(whole.0[row][column].to_bits(), sum.to_bits());
                    }
                }
            }
            assert!((20..200).contains(&inexact), "{inexact}");
        });
    }

    /// The integer kernels are the same in every build, up to the widest
    /// samples and weights a matrix has.
    #[test]
    fn the_builds_of_the_integer_kernels_agree() {
        crate::builds::each(|| {
            let mut noise = Noise(0x696e_7465_6765_7221);
            for case in 0..200 {
                let len = [0, 1, 5, 8, 40, 160, 1000][case % 7];
                let bits = [4, 16, 24, 28][case / 7 % 4];
                let target = noise.channel(len, bits);
                let sources: [Vec<i32>; 3] = std::array::from_fn(|_| noise.channel(len, bits));
                // The weights of a fit reach two; their terms may add up past
                // the word only where the samples are wider than any stored one.
                let weights = noise.channel(3, 16);
                let views: Vec<&[i32]> = sources.iter().map(Vec::as_slice).collect();
                for count in 1..=3 {
                    let mut out = Vec::new();
                    take_off(&target, &views[..count], &weights, &mut out);
                    for at in 0..len {
                        let sum: i64 = (0..count)
                            .map(|k| i64::from(sources[k][at]) * i64::from(weights[k]))
                            .sum();
                        assert_eq!(out[at], target[at] - (sum >> FRACTION) as i32);
                    }
                }
                for domain in [1 << 3, 1 << 23, (1 << 23) - 1, i32::MAX] {
                    let expected = target.iter().all(|s| (-domain..domain).contains(s));
                    assert_eq!(within(&target, domain), expected);
                    assert_eq!(within_inner(&target, domain), expected);
                }
                let (mut fast, mut slow) = (vec![1i64 << 40; len], vec![1i64 << 40; len]);
                let mut settled = target.clone();
                let mut expected = target.clone();
                for (source, &weight) in views.iter().zip(&weights) {
                    accumulate(&mut fast, source, weight << 4);
                    accumulate_inner(&mut slow, source, weight << 4);
                }
                assert_eq!(fast, slow);
                settle(&mut settled, &fast, 18);
                settle_inner(&mut expected, &slow, 18);
                assert_eq!(settled, expected);
            }
            for edge in [i32::MIN, i32::MAX, -i32::MAX, i32::MAX - 1] {
                assert_eq!(
                    within(&[0, edge], i32::MAX),
                    (-i32::MAX..i32::MAX).contains(&edge)
                );
            }
        });
    }
}
