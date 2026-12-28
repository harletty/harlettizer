//! The transforms of the audio spectral front end: TS 103 190-1 §5.5, whose
//! inverse this is, and the forward transforms they invert.
//!
//! The standard gives the decoder's side. Its pseudocodes 60 to 62 come to, for
//! a block of `N` lines,
//!
//! ```text
//! y[n] = 1/N · Σ X[k]·cos(π/N · (n + 1/2 + N/2)·(k + 1/2)),   n < 2N
//! ```
//!
//! which pseudocodes 63 and 64 window and overlap: a test holds the transform
//! here to them as they are printed. What gives the signal back is then
//!
//! ```text
//! X[k] = 2 · Σ w[n]·x[n]·cos(π/N · (n + 1/2 + N/2)·(k + 1/2))
//! ```
//!
//! **Windows.** Two blocks that follow each other overlap over the length of the
//! shorter, around where one ends and the other begins. So the right half of a
//! block depends on the one after, and the last block of a frame on the frame
//! after.
//!
//! **Delay.** The blocks of a frame are the samples from half a frame after the
//! start of a decoder's output for it to half a frame after its end, and reach
//! as far again. That is one frame ([`SPAN`]); how the next frame is cut has to
//! be known too, which takes another. Sample `n` given to the encoder is sample
//! `n + DELAY` of the frames a decoder puts out.

use crate::FRAME_LENGTH;
use crate::framing::{Framing, Size};
use crate::wide::wide;
use hz_analysis::fft::Fft;
use std::f64::consts::PI;

/// Spectral lines of a frame, and samples it advances by.
pub(crate) const LINES: usize = FRAME_LENGTH as usize;

/// The samples that the blocks of a frame can reach. The first block starts at
/// [`FIRST`].
pub(crate) const SPAN: usize = 2 * LINES;
pub(crate) const FIRST: usize = LINES / 2;

/// Samples between what goes into the encoder and what comes out of the
/// spectral front end of a decoder. The delays of what follows in a decoder
/// (TS 103 190-1 §5.6.2 and §5.7) come on top.
pub const DELAY: usize = 2 * LINES;

/// Room for lines or samples.
pub(crate) fn boxed<T: Copy + Default + std::fmt::Debug, const N: usize>() -> Box<[T; N]> {
    vec![T::default(); N]
        .try_into()
        .expect("as many as asked for")
}

/// Table 186 at 48 kHz, for blocks of 128 lines and doubles of it.
const ALPHAS: [f64; Size::COUNT] = [6.0, 5.0, 4.5, 4.0, 3.0];

/// `KBD_LEFT(N, n)` of §5.5.3. Its other half is the same from the end.
///
/// The kernel is defined up to `n = N − 1` and summed up to `N`: it is taken
/// at `N` too, which makes the window and its mirror add up to unit power, and
/// so the overlap exact.
fn kbd_left(size: Size) -> Vec<f64> {
    let (length, alpha) = (size.lines(), ALPHAS[size.index()]);
    let kernel: Vec<f64> = (0..=length)
        .map(|n| {
            let from_middle = 2.0 * n as f64 / length as f64 - 1.0;
            bessel(PI * alpha * (1.0 - from_middle * from_middle).sqrt()) / bessel(PI * alpha)
        })
        .collect();
    let all: f64 = kernel.iter().sum();
    let mut sum = 0.0;
    kernel[..length]
        .iter()
        .map(|w| {
            sum += w;
            (sum / all).sqrt()
        })
        .collect()
}

/// `I0(x)` of §5.5.3: Σ ((x/2)^k / k!)².
fn bessel(x: f64) -> f64 {
    let (mut term, mut sum) = (1.0, 1.0);
    for k in 1..200 {
        term *= x / 2.0 / f64::from(k);
        sum += term * term;
        if term * term < sum * 1e-18 {
            break;
        }
    }
    sum
}

/// A block among those of a signal: where it starts, and the lengths it overlaps
/// over with those before and after it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Block {
    pub size: Size,
    pub start: usize,
    pub before: Size,
    pub after: Size,
}

/// The blocks of a frame between two others, starting at [`FIRST`].
pub(crate) fn blocks(before: Size, framing: Framing, after: Size) -> impl Iterator<Item = Block> {
    let sizes = framing.blocks().map(|(size, _)| size);
    let last = std::iter::once(before).chain(sizes.clone());
    let next = sizes.skip(1).chain(std::iter::once(after));
    framing
        .blocks()
        .zip(last.zip(next))
        .map(|((size, at), (before, after))| Block {
            size,
            start: FIRST + at,
            before: before.min(size),
            after: after.min(size),
        })
}

/// How many lines are rotated beside each other.
const LANES: usize = 2;

/// The cosines of some rotations and their sines.
type Turns = [[f64; LANES]; 2];

/// One length of block: its rotations and scratch.
#[derive(Debug, Clone)]
struct Transform {
    turns: Rotations,
    folded: Vec<f64>,
}

/// What a [`Transform`] is made of.
#[derive(Debug, Clone)]
struct Rotations {
    /// `e^(−iπ(4n+1)/4N)` and `e^(−iπn/N)`: into the FFT, and out of it.
    pre: Vec<Turns>,
    post: Vec<Turns>,
    fft: Fft,
}

/// The transforms of every length, with their windows: a block allocates
/// nothing.
#[derive(Debug, Clone)]
pub(crate) struct Mdct {
    /// For each length of overlap, its rising half.
    rising: [Vec<f64>; Size::COUNT],
    transforms: [Transform; Size::COUNT],
}

impl Mdct {
    pub fn new() -> Self {
        Self {
            rising: Size::ALL.map(kbd_left),
            transforms: Size::ALL.map(Transform::new),
        }
    }

    /// The gain of a window that rises over `overlap` samples around sample 0,
    /// at a sample from there.
    pub fn rise(&self, overlap: Size, at: isize) -> f64 {
        let into = at + (overlap.lines() / 2) as isize;
        match usize::try_from(into) {
            Ok(n) => self.rising[overlap.index()].get(n).copied().unwrap_or(1.0),
            Err(_) => 0.0,
        }
    }

    /// The spectrum of a block of `samples`.
    pub fn forward(&mut self, samples: &[f64], block: Block, spectrum: &mut [f64]) {
        wide!(self.forward_in_lanes(samples, block, spectrum));
    }

    #[inline(always)]
    fn forward_in_lanes(&mut self, samples: &[f64], block: Block, spectrum: &mut [f64]) {
        let transform = &mut self.transforms[block.size.index()];
        let (n, half) = (block.size.lines(), block.size.lines() / 2);
        let (start, end) = (block.start, block.start + n);
        // The window's four quarters a, b, c, d fold to (−c' − d, a − b'),
        // where ' is back to front: each boundary is a mirror, and only what
        // the overlap reaches is on both sides of it.
        let (left, right) = transform.folded.split_at_mut(half);
        let window = &self.rising[block.after.index()];
        let reach = window.len() / 2;
        let (rising, falling) = (&window[reach..], window[..reach].iter().rev());
        let (inside, outside) = (&samples[end - half..end], &samples[end..end + reach]);
        let (mirrored, alone) = left.split_at_mut(reach);
        for (to, sample) in alone.iter_mut().zip(inside[..half - reach].iter().rev()) {
            *to = -sample;
        }
        let both = inside[half - reach..].iter().rev().zip(outside);
        for ((to, (inside, outside)), (w, v)) in mirrored
            .iter_mut()
            .zip(both)
            .zip(rising.iter().zip(falling))
        {
            *to = -inside * w - outside * v;
        }
        let window = &self.rising[block.before.index()];
        let reach = window.len() / 2;
        let (rising, falling) = (window[reach..].iter().rev(), &window[..reach]);
        let (outside, inside) = (
            &samples[start - reach..start],
            &samples[start..start + half],
        );
        let (alone, mirrored) = right.split_at_mut(half - reach);
        for (to, sample) in alone.iter_mut().zip(inside[reach..].iter().rev()) {
            *to = -sample;
        }
        let both = outside.iter().zip(inside[..reach].iter().rev());
        for ((to, (outside, inside)), (w, v)) in
            mirrored.iter_mut().zip(both).zip(rising.zip(falling))
        {
            *to = outside * v - inside * w;
        }
        let Transform { turns, folded, .. } = transform;
        turns.dct4(folded, &mut spectrum[..n], 2.0);
    }

    /// Add a block to the `samples` that the blocks around it make up.
    pub fn inverse(&mut self, spectrum: &[f64], block: Block, samples: &mut [f64]) {
        wide!(self.inverse_in_lanes(spectrum, block, samples));
    }

    #[inline(always)]
    fn inverse_in_lanes(&mut self, spectrum: &[f64], block: Block, samples: &mut [f64]) {
        let transform = &mut self.transforms[block.size.index()];
        let (n, half) = (block.size.lines(), block.size.lines() / 2);
        let (start, end) = (block.start, block.start + n);
        let Transform { turns, folded, .. } = transform;
        turns.dct4(&spectrum[..n], folded, 1.0 / n as f64);
        let (left, right) = folded.split_at(half);
        // As in [`Self::forward`].
        let window = &self.rising[block.after.index()];
        let reach = window.len() / 2;
        let (falling, rising) = window.split_at(reach);
        let (inside, outside) = samples[end - half..].split_at_mut(half);
        let (mirrored, alone) = left.split_at(reach);
        let (inside_alone, inside) = inside.split_at_mut(half - reach);
        for (to, u) in inside_alone.iter_mut().rev().zip(alone) {
            *to -= u;
        }
        for (to, (u, w)) in inside.iter_mut().rev().zip(mirrored.iter().zip(rising)) {
            *to -= u * w;
        }
        for (to, (u, w)) in outside
            .iter_mut()
            .zip(mirrored.iter().zip(falling.iter().rev()))
        {
            *to -= u * w;
        }
        let window = &self.rising[block.before.index()];
        let reach = window.len() / 2;
        let (falling, rising) = window.split_at(reach);
        let (outside, inside) = samples[..start + half].split_at_mut(start);
        let (alone, mirrored) = right.split_at(half - reach);
        let (inside, inside_alone) = inside.split_at_mut(reach);
        for (to, u) in inside_alone.iter_mut().rev().zip(alone) {
            *to -= u;
        }
        for (to, (u, w)) in inside
            .iter_mut()
            .rev()
            .zip(mirrored.iter().zip(rising.iter().rev()))
        {
            *to -= u * w;
        }
        let outside = &mut outside[start - reach..];
        for (to, (u, w)) in outside.iter_mut().zip(mirrored.iter().zip(falling)) {
            *to += u * w;
        }
    }
}

impl Transform {
    fn new(size: Size) -> Self {
        let n = size.lines() as f64;
        let turns = |angle: &dyn Fn(usize) -> f64| -> Vec<Turns> {
            (0..size.lines() / 2)
                .step_by(LANES)
                .map(|from| {
                    let angles: [f64; LANES] = std::array::from_fn(|lane| angle(from + lane));
                    [angles.map(f64::cos), angles.map(f64::sin)]
                })
                .collect()
        };
        Self {
            turns: Rotations {
                pre: turns(&|k| -PI * (4 * k + 1) as f64 / (4.0 * n)),
                post: turns(&|k| -PI * k as f64 / n),
                fft: Fft::new(size.lines() / 2),
            },
            folded: vec![0.0; size.lines()],
        }
    }
}

impl Rotations {
    /// `to[k] = scale · Σ from[n]·cos(π/N · (n + 1/2)·(k + 1/2))`: the lines paired
    /// from both ends into half as many complex ones, between two rotations.
    #[inline(always)]
    fn dct4(&mut self, from: &[f64], to: &mut [f64], scale: f64) {
        const LINES: usize = 2 * LANES;
        let Self { pre, post, fft } = self;
        let (re, im) = fft.complex(|re, im| {
            let out = re.as_chunks_mut::<LANES>().0.iter_mut();
            let out = out.zip(im.as_chunks_mut::<LANES>().0);
            // Those of even places from the start, those of odd ones from the end.
            let ends = from.as_chunks::<LINES>().0;
            let ends = ends.iter().zip(ends.iter().rev());
            for (([c, s], (re, im)), (first, last)) in pre.iter().zip(out).zip(ends) {
                for n in 0..LANES {
                    let (r, i) = (first[2 * n], last[LINES - 1 - 2 * n]);
                    (re[n], im[n]) = (r * c[n] - i * s[n], r * s[n] + i * c[n]);
                }
            }
        });
        // And back: some lines are of even places from there on, and as many of odd
        // ones from the other end.
        let from = re.as_chunks::<LANES>().0.iter();
        let from = from.zip(im.as_chunks::<LANES>().0).zip(&*post);
        let ends = from.clone().zip(from.rev());
        for (to, (first, last)) in to.as_chunks_mut::<LINES>().0.iter_mut().zip(ends) {
            let ((re, im), [c, s]) = first;
            for n in 0..LANES {
                to[2 * n] = (re[n] * c[n] - im[n] * s[n]) * scale;
            }
            let ((re, im), [c, s]) = last;
            for n in 0..LANES {
                to[LINES - 1 - 2 * n] = -(re[n] * s[n] + im[n] * c[n]) * scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::tests::framings;
    use crate::testing::Noise;
    use std::sync::LazyLock;

    /// A decoder's transform as pseudocodes 60 to 64 have it: `overlap` holds
    /// what is not windowed yet, and the lengths are those of any two blocks.
    struct Printed {
        overlap: Vec<f64>,
        previous: usize,
    }

    /// The left window of the text, and the right one mirrored.
    fn window(nw: usize, n: usize, length: usize) -> f64 {
        // Each slope once: it is asked for sample by sample.
        static SLOPES: LazyLock<Vec<(usize, Vec<f64>)>> = LazyLock::new(|| {
            Size::ALL
                .map(|size| (size.lines(), kbd_left(size)))
                .into_iter()
                .collect()
        });
        let slope = &SLOPES.iter().find(|(lines, _)| *lines == nw).unwrap().1;
        let skip = (length - nw) / 2;
        match n {
            n if n < skip => 0.0,
            n if n < skip + nw => slope[n - skip],
            _ => 1.0,
        }
    }

    impl Printed {
        fn decode(&mut self, x: &[f64]) -> Vec<f64> {
            let (n, full) = (x.len(), LINES);
            let turn = |k: usize| {
                let angle = 2.0 * PI * (8 * k + 1) as f64 / (16 * n) as f64;
                (-angle.cos(), -angle.sin())
            };
            let z: Vec<(f64, f64)> = (0..n / 2)
                .map(|k| {
                    let (c, s) = turn(k);
                    (
                        x[n - 2 * k - 1] * c - x[2 * k] * s,
                        x[2 * k] * c + x[n - 2 * k - 1] * s,
                    )
                })
                .collect();
            let circle: Vec<(f64, f64)> = (0..n / 2)
                .map(|i| {
                    let angle = 4.0 * PI * i as f64 / n as f64;
                    (angle.cos(), angle.sin())
                })
                .collect();
            let y: Vec<(f64, f64)> = (0..n / 2)
                .map(|i| {
                    let (mut re, mut im) = (0.0, 0.0);
                    for (k, &(zr, zi)) in z.iter().enumerate() {
                        let (c, s) = circle[k * i % (n / 2)];
                        re += zr * c - zi * s;
                        im += zr * s + zi * c;
                    }
                    let (c, s) = turn(i);
                    ((re * c - im * s) / n as f64, (im * c + re * s) / n as f64)
                })
                .collect();
            let nw = n.min(self.previous);
            let left: Vec<f64> = (0..n).map(|i| window(nw, i, n)).collect();
            let mut x = vec![0.0; 2 * n];
            for i in 0..n / 4 {
                x[2 * i] = y[n / 4 + i].1 * left[2 * i];
                x[2 * i + 1] = -y[n / 4 - i - 1].0 * left[2 * i + 1];
                x[n / 2 + 2 * i] = y[i].0 * left[n / 2 + 2 * i];
                x[n / 2 + 2 * i + 1] = -y[n / 2 - i - 1].1 * left[n / 2 + 2 * i + 1];
                x[n + 2 * i] = y[n / 4 + i].0;
                x[n + 2 * i + 1] = -y[n / 4 - i - 1].1;
                x[3 * n / 2 + 2 * i] = -y[i].1;
                x[3 * n / 2 + 2 * i + 1] = y[n / 2 - i - 1].0;
            }
            let (skip, skip_previous) = ((full - n) / 2, (full - self.previous) / 2);
            for i in 0..self.previous {
                let mirrored = self.previous - 1 - i;
                self.overlap[skip_previous + i] *= window(nw, mirrored, self.previous);
            }
            for i in 0..n {
                self.overlap[skip + i] += x[i];
            }
            let pcm = self.overlap[..n].to_vec();
            for i in 0..skip {
                self.overlap[i] = self.overlap[n + i];
            }
            self.overlap[skip..skip + n].copy_from_slice(&x[n..]);
            self.previous = n;
            pcm
        }
    }

    /// Frames of every framing, and one that starts in blocks of every length
    /// after one that ends in each: the decoder as it is printed gives what the
    /// inverse here does, and both the input.
    #[test]
    fn every_switch_gives_the_input_back_in_the_decoder_printed() {
        let mut order: Vec<Framing> = framings().collect();
        let of = |size: Size| match size {
            Size::LONG => Framing::LONG,
            _ => Framing::halves(size, size),
        };
        order.extend(
            Size::ALL
                .into_iter()
                .flat_map(|a| Size::ALL.map(|b| [of(a), of(b)]))
                .flatten(),
        );
        order.push(Framing::LONG);
        let mut mdct = Mdct::new();
        let mut source = Noise::new(2);
        let input: Vec<f64> = (0..(order.len() + 1) * LINES)
            .map(|_| source.next())
            .collect();
        let mut output = vec![0.0; input.len()];
        let mut printed = Printed {
            overlap: vec![0.0; LINES],
            previous: LINES,
        };
        let mut pcm = Vec::new();
        let mut spectrum = vec![0.0; LINES];
        for (frame, &framing) in order.iter().enumerate() {
            let before = frame.checked_sub(1).map_or(Size::LONG, |f| order[f].last());
            let after = order.get(frame + 1).map_or(Size::LONG, |f| f.first());
            let place = frame * LINES..frame * LINES + SPAN;
            for block in blocks(before, framing, after) {
                mdct.forward(&input[place.clone()], block, &mut spectrum);
                mdct.inverse(&spectrum, block, &mut output[place.clone()]);
                pcm.extend(printed.decode(&spectrum[..block.size.lines()]));
            }
        }
        for n in 0..pcm.len() {
            assert!((pcm[n] - output[n]).abs() < 1e-12, "{n}");
            // The first half of the first block has nothing before it.
            assert!(n < LINES || (pcm[n] - input[n]).abs() < 1e-12, "{n}");
        }
    }

    #[test]
    fn the_windows_are_those_defined() {
        for size in Size::ALL {
            let w = kbd_left(size);
            let last = size.lines() - 1;
            for n in 0..=last {
                let power = w[n] * w[n] + w[last - n] * w[last - n];
                assert!((power - 1.0).abs() < 1e-12);
            }
            assert!(w.windows(2).all(|pair| pair[0] < pair[1]));
        }
        // I0(0) = 1, and I0(1) from its tables.
        assert_eq!(bessel(0.0), 1.0);
        assert!((bessel(1.0) - 1.266_065_877_752_008_4).abs() < 1e-15);
    }
}
