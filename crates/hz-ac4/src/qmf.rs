//! The filter banks of a decoder, TS 103 190-1 §5.7.3 and §5.7.4: what A-JOC
//! works in, and what every signal goes through on its way out.
//!
//! An encoder writes nothing of them, but they are part of what a decoder
//! plays. They do not give a signal back exactly: the gain moves by 1.6e-4 with
//! the frequency, which leaves an error 75 dB down where it is worst. A decoder
//! can only be held closer than that to a signal that has been through them.

use crate::qmf_tables::QWIN;
use crate::wide::wide;
use std::f64::consts::PI;
use std::ops::{Add, Mul, Range, Sub};
use std::sync::LazyLock;

/// Subbands, and samples in a time slot.
pub const SUBBANDS: usize = 64;

/// Samples from what goes into one bank to what comes out of the other.
pub const DELAY: usize = 577;

/// A time slot: the real and the imaginary part of each subband.
pub type Slot = [(f64, f64); SUBBANDS];

/// The cosine or the sine of `π/128·(sb + 1/2)·phase`.
fn wave(sine: bool, sb: usize, phase: f64) -> f64 {
    let angle = PI / 128.0 * (sb as f64 + 0.5) * phase;
    if sine { angle.sin() } else { angle.cos() }
}

/// The cosines and the sines a bank is made of: 64 rows of 64 columns of both. They
/// are kept some columns at a time, of one row after the other, as [`Self::sums`]
/// reads them. All the banks of a kind have the same: one for each would not be in
/// the cache when its turn comes.
#[derive(Debug)]
pub(crate) struct Waves<T, const WIDE: usize>(Vec<[Row<T, WIDE>; 64]>);

/// Some columns of a row of cosines and of one of sines.
type Row<T, const WIDE: usize> = [[T; WIDE]; 2];

/// What the banks reckon in.
pub(crate) trait Real:
    Copy + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
}
impl Real for f32 {}
impl Real for f64 {}

/// [`Waves::sums`] of some columns, which are in registers all along.
#[inline(always)]
fn sums_of<T: Real, const WIDE: usize>(
    rows: &[Row<T, WIDE>],
    by: &[(T, T)],
) -> ([T; WIDE], [T; WIDE]) {
    let (mut a, mut b) = ([T::default(); WIDE], [T::default(); WIDE]);
    for (&(x, y), [cos, sin]) in by.iter().zip(rows) {
        for (a, &cos) in a.iter_mut().zip(cos) {
            *a = *a + x * cos;
        }
        for (b, &sin) in b.iter_mut().zip(sin) {
            *b = *b + y * sin;
        }
    }
    (a, b)
}

/// The same on its own, for the compiler to have all registers for it where there
/// are many rows. Few are done sooner than it is called.
#[inline(never)]
fn sums_apart<T: Real, const WIDE: usize>(
    rows: &[Row<T, WIDE>],
    by: &[(T, T)],
) -> ([T; WIDE], [T; WIDE]) {
    wide!(sums_of(rows, by))
}

impl<T: Real, const WIDE: usize> Waves<T, WIDE> {
    /// `at` gives the cosine or the sine of a row and a column.
    fn new(at: impl Fn(bool, usize, usize) -> T) -> Self {
        let row = |row: usize, from: usize| {
            [false, true].map(|sine| std::array::from_fn(|column| at(sine, row, from + column)))
        };
        let froms = (0..64).step_by(WIDE);
        Self(
            froms
                .map(|from| std::array::from_fn(|at| row(at, from)))
                .collect(),
        )
    }

    /// Those of the analysis: a row for each of 64 angles, a column a subband.
    pub fn of_analysis(rounded: impl Fn(f64) -> T) -> Self {
        Self::new(|sine, n, sb| rounded(wave(sine, sb, (2 * n + 1) as f64)))
    }

    /// The sum of some rows of cosines, each times the first of its pair, and that
    /// of the rows of sines times the second. Rows are added in their order: which
    /// columns are done at a time does not change a bit.
    #[inline(always)]
    fn sums(&self, rows: Range<usize>, by: &[(T, T)]) -> ([T; 64], [T; 64]) {
        let (mut cosines, mut sines) = ([T::default(); 64], [T::default(); 64]);
        let out = cosines.as_chunks_mut::<WIDE>().0.iter_mut();
        let out = out.zip(sines.as_chunks_mut::<WIDE>().0);
        for (columns, (cosines, sines)) in self.0.iter().zip(out) {
            let rows = &columns[rows.clone()];
            (*cosines, *sines) = if by.len() < 64 {
                sums_of(rows, by)
            } else {
                sums_apart(rows, by)
            };
        }
        (cosines, sines)
    }

    /// A slot of the analysis, of the last 640 samples, the newest first.
    #[inline(always)]
    pub fn analyse(&self, past: &[T; 640], window: &[T; 640]) -> ([T; 64], [T; 64]) {
        let mut u = [T::default(); 128];
        for (n, u) in u.iter_mut().enumerate() {
            for tap in 0..5 {
                *u = *u + past[128 * tap + n] * window[128 * tap + n];
            }
        }
        // The angle of sample 128 − n is half a turn and whole ones less that of
        // n + 1, and that of the newest is that of the next, the other way.
        let mut by = [(T::default(), T::default()); 64];
        by[0] = (u[1] + u[0], u[1] - u[0]);
        for (n, by) in by.iter_mut().enumerate().skip(1) {
            let (one, other) = (u[n + 1], u[128 - n]);
            *by = (one - other, one + other);
        }
        self.sums(0..64, &by)
    }
}

/// As many columns as there are registers for, of two samples each.
static ANALYSIS: LazyLock<Waves<f64, 8>> = LazyLock::new(|| Waves::of_analysis(|x| x));

/// A row for each subband, a column for each of the first 64 angles.
static SYNTHESIS: LazyLock<Waves<f64, 8>> =
    LazyLock::new(|| Waves::new(|sine, sb, n| wave(sine, sb, 2.0 * n as f64 - 255.0)));

/// The last so many samples, or what is made of them, the newest first. New ones go
/// before the others in some room there is for that, so that those are moved only
/// once in a while.
#[derive(Clone, Debug)]
pub(crate) struct Past<T, const ROOM: usize> {
    kept: [T; ROOM],
    first: usize,
}

impl<T: Copy + Default, const ROOM: usize> Past<T, ROOM> {
    /// As many as are looked at, all of them nothing.
    pub fn new(length: usize) -> Self {
        Self {
            kept: [T::default(); ROOM],
            first: ROOM - length,
        }
    }

    /// Drop the oldest `count`, and give the place of as many new ones and then all.
    pub fn go_on<const LENGTH: usize>(&mut self, count: usize) -> &mut [T; LENGTH] {
        let length = LENGTH;
        if self.first < count {
            let kept = self.first..self.first + length - count;
            self.kept.copy_within(kept, ROOM - length + count);
            self.first = ROOM - length + count;
        }
        self.first -= count;
        let all = &mut self.kept[self.first..];
        all.first_chunk_mut().expect("as many as there were")
    }
}

/// §5.7.3, pseudocode 65.
#[derive(Clone, Debug)]
pub struct Analysis {
    /// `qmf_filt`: 640 samples.
    past: Past<f64, { 640 + 4 * SUBBANDS }>,
}

impl Default for Analysis {
    fn default() -> Self {
        // Made here, for a frame to allocate nothing.
        LazyLock::force(&ANALYSIS);
        Self {
            past: Past::new(640),
        }
    }
}

impl Analysis {
    pub fn slot(&mut self, pcm: &[f32; SUBBANDS]) -> Slot {
        let past = self.past.go_on::<640>(SUBBANDS);
        for (past, &sample) in past.iter_mut().zip(pcm.iter().rev()) {
            *past = sample.into();
        }
        wide!({
            let (re, im) = ANALYSIS.analyse(past, &QWIN);
            std::array::from_fn(|sb| (re[sb], im[sb]))
        })
    }
}

/// §5.7.4, pseudocode 66.
#[derive(Clone, Debug)]
pub struct Synthesis {
    /// `qsyn_filt`: ten slots of 128.
    past: Past<f64, { 1280 + 4 * 128 }>,
}

impl Default for Synthesis {
    fn default() -> Self {
        // Made here, for a frame to allocate nothing.
        LazyLock::force(&SYNTHESIS);
        Self {
            past: Past::new(1280),
        }
    }
}

impl Synthesis {
    pub fn slot(&mut self, slot: &Slot) -> [f32; SUBBANDS] {
        self.part(slot, 0..SUBBANDS)
    }

    /// The slot with some of its subbands alone.
    pub(crate) fn part(&mut self, slot: &Slot, subbands: Range<usize>) -> [f32; SUBBANDS] {
        wide!(self.part_in_lanes(slot, subbands.clone()))
    }

    #[inline(always)]
    fn part_in_lanes(&mut self, slot: &Slot, subbands: Range<usize>) -> [f32; SUBBANDS] {
        let past = self.past.go_on::<1280>(128);
        let (even, odd) = SYNTHESIS.sums(subbands.clone(), &slot[subbands]);
        // The angle of 127 − n is that of n the other way, less an odd number of
        // half turns.
        let (first, second) = past[..128].split_at_mut(64);
        for (past, (even, odd)) in first.iter_mut().zip(even.iter().zip(&odd)) {
            *past = (even - odd) / SUBBANDS as f64;
        }
        for (past, (even, odd)) in second.iter_mut().rev().zip(even.iter().zip(&odd)) {
            *past = -(even + odd) / SUBBANDS as f64;
        }
        std::array::from_fn(|sb| {
            let mut sum = 0.0;
            for two in 0..5 {
                let (past, window) = (&past[256 * two..][..256], &QWIN[128 * two..][..128]);
                sum += past[sb] * window[sb] + past[192 + sb] * window[64 + sb];
            }
            sum as f32
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Noise;

    fn round_trip(signal: &[f32]) -> Vec<f32> {
        let (mut analysis, mut synthesis) = (Analysis::default(), Synthesis::default());
        let (slots, rest) = signal.as_chunks();
        assert!(rest.is_empty(), "whole slots");
        let slots = slots.iter();
        slots
            .flat_map(|pcm| synthesis.slot(&analysis.slot(pcm)))
            .collect()
    }

    #[test]
    fn the_banks_give_a_signal_back_later_and_nearly_the_same() {
        let mut noise = Noise::new(7);
        let signal: Vec<f32> = (0..64 * 200).map(|_| noise.next() as f32).collect();
        let out = round_trip(&signal);
        let (mut error, mut energy) = (0.0, 0.0);
        for (&x, &y) in signal[1000..].iter().zip(&out[1000 + DELAY..]) {
            error += f64::from(x - y).powi(2);
            energy += f64::from(x).powi(2);
        }
        let snr = 10.0 * (energy / error).log10();
        assert!((70.0..100.0).contains(&snr), "{snr}");
    }

    /// The banks take each angle for two samples. This is each as it is written.
    #[test]
    fn the_banks_are_those_of_the_text() {
        let mut noise = Noise::new(3);
        let mut signal: Vec<f32> = (0..640).map(|_| noise.next() as f32).collect();
        let mut analysis = Analysis::default();
        let slots = signal.as_chunks::<SUBBANDS>().0.iter();
        let slot = slots.map(|pcm| analysis.slot(pcm)).last().expect("ten");
        signal.reverse();
        for (sb, (re, im)) in slot.into_iter().enumerate() {
            let sum = |sine| {
                let each = signal.iter().zip(&QWIN).enumerate();
                let each = each.map(|(n, (&x, window))| {
                    f64::from(x) * window * wave(sine, sb, 2.0 * (n % 128) as f64 - 1.0)
                });
                each.sum::<f64>()
            };
            assert!((re - sum(false)).abs() < 1e-12 && (im - sum(true)).abs() < 1e-12);
        }
        let mut synthesis = Synthesis::default();
        synthesis.part(&slot, 3..40);
        let past = &synthesis.past.kept[synthesis.past.first..];
        for (n, &past) in past[..128].iter().enumerate() {
            let phase = 2.0 * n as f64 - 255.0;
            let each = (3..40).map(|sb| {
                let (re, im) = slot[sb];
                (re * wave(false, sb, phase) - im * wave(true, sb, phase)) / 64.0
            });
            assert!((past - each.sum::<f64>()).abs() < 1e-12, "{n}");
        }
    }

    #[test]
    fn a_tone_is_in_the_subband_of_its_frequency() {
        let mut analysis = Analysis::default();
        // The middle of subband 10, each 375 Hz wide.
        let tone = |n: usize| (PI / 64.0 * 10.5 * n as f64).sin() as f32;
        let mut slot = [(0.0, 0.0); SUBBANDS];
        for at in 0..20 {
            slot = analysis.slot(&std::array::from_fn(|n| tone(64 * at + n)));
        }
        let power = slot.map(|(re, im)| re * re + im * im);
        let all: f64 = power.iter().sum();
        assert!(power[10] > 0.99 * all, "{power:?}");
    }
}
