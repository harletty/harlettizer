//! An FFT of powers of two.
//!
//! `hz-analysis` has no dependencies on purpose — it is measurement code that
//! runs over whole programmes and has no business pulling a graph of crates
//! in — and the speech gate needs a spectrum. What it needs is small: one
//! transform size, chosen once, real input, forward direction only. The
//! inverse it needs is the inverse of a real *even* sequence, which the
//! forward transform already computes (see [`Fft::real_even`]). A codec's
//! lapped transform needs one thing more, complex input: [`Fft::complex`].

/// A Cooley-Tukey FFT with its tables precomputed.
///
/// Its butterflies are those of the textbook's radix-2 transform, in time, with
/// the same rounding: what is read out of it is the same to the bit, but for the sign
/// of a nought. They are only taken in another order. Two stages are done at a
/// time, and each writes its results where the next has beside each other what it
/// does alike (the order of Stockham), which leaves nothing to be permuted.
#[derive(Debug, Clone)]
pub struct Fft {
    size: usize,
    passes: Vec<Pass>,
    /// Scratch, so a transform allocates nothing.
    re: Vec<f64>,
    im: Vec<f64>,
    /// What a pass writes.
    next: (Vec<f64>, Vec<f64>),
}

/// Two stages of an [`Fft`], or one, which make transforms of `span` numbers into
/// ones of four times or twice as many.
#[derive(Debug, Clone)]
struct Pass {
    /// How many there are when it is done.
    count: usize,
    /// For each output of the transforms there are, the cosine and the sine of the
    /// rotation of the first stage, and those of the two of the second. None are
    /// needed for a single stage: that is the first of all.
    turns: [Vec<f64>; 6],
}

impl Fft {
    /// # Panics
    /// If `size` is not a power of two, or is smaller than two.
    pub fn new(size: usize) -> Self {
        assert!(size >= 2 && size.is_power_of_two(), "FFT size must be 2^n");

        let angle = |k: usize| -2.0 * std::f64::consts::PI * k as f64 / size as f64;
        let mut passes = Vec::new();
        let mut span = 1;
        if size.trailing_zeros() % 2 == 1 {
            passes.push(Pass {
                count: size / 2,
                turns: Default::default(),
            });
            span = 2;
        }
        while span < size {
            let count = size / (4 * span);
            let turns = std::array::from_fn(|n| {
                let turn = |k: usize| angle([2 * k, k, k + span][n / 2] * count);
                let part = [f64::cos, f64::sin][n % 2];
                (0..span).map(|k| part(turn(k))).collect()
            });
            passes.push(Pass { count, turns });
            span *= 4;
        }

        Self {
            size,
            passes,
            re: vec![0.0; size],
            im: vec![0.0; size],
            next: (vec![0.0; size], vec![0.0; size]),
        }
    }

    /// Power spectrum of a real signal: `|X[k]|²` for `k` in `0..=size/2`.
    ///
    /// `input` is zero-padded if it is shorter than the transform.
    pub fn power_spectrum(&mut self, input: &[f64], power: &mut [f64]) {
        debug_assert_eq!(power.len(), self.size / 2 + 1);

        let n = input.len().min(self.size);
        self.re[..n].copy_from_slice(&input[..n]);
        self.re[n..].fill(0.0);
        self.im.fill(0.0);
        self.transform();

        for (k, slot) in power.iter_mut().enumerate() {
            *slot = self.re[k] * self.re[k] + self.im[k] * self.im[k];
        }
    }

    /// The inverse transform of a real, even sequence given by its first half.
    ///
    /// A real even sequence has a real even transform, and the forward and
    /// inverse transforms of such a sequence differ only by the `1/N` — so the
    /// cepstrum, which is the inverse transform of a log spectrum, is computed
    /// here with the same forward pass rather than with a second routine that
    /// could disagree with it.
    ///
    /// `half` holds indices `0..=size/2`; the rest is mirrored.
    pub fn real_even(&mut self, half: &[f64], out: &mut [f64]) {
        debug_assert_eq!(half.len(), self.size / 2 + 1);

        self.re[..half.len()].copy_from_slice(half);
        for (k, &value) in half.iter().enumerate().take(self.size / 2).skip(1) {
            self.re[self.size - k] = value;
        }
        self.im.fill(0.0);
        self.transform();

        let scale = 1.0 / self.size as f64;
        for (q, slot) in out.iter_mut().enumerate() {
            *slot = self.re[q] * scale;
        }
    }

    /// The forward transform of a complex signal, which `load` puts into the
    /// real and imaginary parts it is given: both hold what the transform
    /// before left there.
    pub fn complex(&mut self, load: impl FnOnce(&mut [f64], &mut [f64])) -> (&[f64], &[f64]) {
        load(&mut self.re, &mut self.im);
        self.transform();
        (&self.re, &self.im)
    }

    /// Where the CPU has AVX2, [`Self::transform_in_lanes`] built for it, four
    /// numbers at a time and not two. They are the same operations, and Rust fuses
    /// none: the result is the same to the bit.
    fn transform(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2, the one feature this is built for.
            return unsafe { self.transform_avx2() };
        }
        self.transform_in_lanes();
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn transform_avx2(&mut self) {
        self.transform_in_lanes();
    }

    /// [`Self::transform`] itself, inlined into each build of it.
    #[inline(always)]
    fn transform_in_lanes(&mut self) {
        for pass in &self.passes {
            let (re, im) = (&self.re[..], &self.im[..]);
            let out = (&mut self.next.0[..], &mut self.next.1[..]);
            match pass.count {
                _ if pass.turns[0].is_empty() => {
                    halves(re, out.0);
                    halves(im, out.1);
                }
                1 => pass.last(re, im, out),
                _ => pass.run(re, im, out),
            }
            std::mem::swap(&mut self.re, &mut self.next.0);
            std::mem::swap(&mut self.im, &mut self.next.1);
        }
    }
}

/// The first stage on its own: its rotation is none.
#[inline(always)]
fn halves(from: &[f64], to: &mut [f64]) {
    let (a, b) = from.split_at(from.len() / 2);
    let (sums, differences) = to.split_at_mut(from.len() / 2);
    let to = sums.iter_mut().zip(differences);
    for ((a, b), (sum, difference)) in a.iter().zip(b).zip(to) {
        (*sum, *difference) = (a + b, a - b);
    }
}

#[inline(always)]
fn quarters_mut(x: &mut [f64]) -> [&mut [f64]; 4] {
    let (one, other) = x.split_at_mut(x.len() / 2);
    let (a, b) = one.split_at_mut(one.len() / 2);
    let (c, d) = other.split_at_mut(other.len() / 2);
    [a, b, c, d]
}

type Four<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [f64]);

#[inline(always)]
fn quarters(x: &[f64], quarter: usize) -> Four<'_> {
    let ((a, b), (c, d)) = {
        let (one, other) = x.split_at(2 * quarter);
        (one.split_at(quarter), other.split_at(quarter))
    };
    (a, b, c, d)
}

/// Two stages of butterflies on a number of each of four transforms, with the
/// rotations of a [`Pass`].
#[inline(always)]
fn butterflies(
    [ar, br, cr, dr]: [f64; 4],
    [ai, bi, ci, di]: [f64; 4],
    turns: [f64; 6],
) -> ([f64; 4], [f64; 4]) {
    let turn = |n: usize, r: f64, i: f64| {
        let (wr, wi) = (turns[2 * n], turns[2 * n + 1]);
        (wr * r - wi * i, wr * i + wi * r)
    };
    let (tr, ti) = turn(0, cr, ci);
    let (er, ei, fr, fi) = (ar + tr, ai + ti, ar - tr, ai - ti);
    let (tr, ti) = turn(0, dr, di);
    let (gr, gi, hr, hi) = (br + tr, bi + ti, br - tr, bi - ti);
    let (tr, ti) = turn(1, gr, gi);
    let (ur, ui) = turn(2, hr, hi);
    (
        [er + tr, fr + ur, er - tr, fr - ur],
        [ei + ti, fi + ui, ei - ti, fi - ui],
    )
}

/// [`butterflies`] of what is alike in all transforms. Each slice is an argument of
/// its own: the compiler then knows that none is in another, and takes some numbers
/// at a time.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn along(
    turns: [f64; 6],
    (ar, br, cr, dr): Four<'_>,
    (ai, bi, ci, di): Four<'_>,
    er: &mut [f64],
    fr: &mut [f64],
    gr: &mut [f64],
    hr: &mut [f64],
    ei: &mut [f64],
    fi: &mut [f64],
    gi: &mut [f64],
    hi: &mut [f64],
) {
    let count = er.len();
    let (ar, br, cr, dr) = (&ar[..count], &br[..count], &cr[..count], &dr[..count]);
    let (ai, bi, ci, di) = (&ai[..count], &bi[..count], &ci[..count], &di[..count]);
    let (fr, gr, hr) = (&mut fr[..count], &mut gr[..count], &mut hr[..count]);
    let (ei, fi) = (&mut ei[..count], &mut fi[..count]);
    let (gi, hi) = (&mut gi[..count], &mut hi[..count]);
    for n in 0..count {
        let (re, im) = ([ar[n], br[n], cr[n], dr[n]], [ai[n], bi[n], ci[n], di[n]]);
        let (re, im) = butterflies(re, im, turns);
        [er[n], fr[n], gr[n], hr[n]] = re;
        [ei[n], fi[n], gi[n], hi[n]] = im;
    }
}

/// [`butterflies`] of the last pass, one output after the other.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn across(
    turns: &[Vec<f64>; 6],
    re: &[f64],
    im: &[f64],
    er: &mut [f64],
    fr: &mut [f64],
    gr: &mut [f64],
    hr: &mut [f64],
    ei: &mut [f64],
    fi: &mut [f64],
    gi: &mut [f64],
    hi: &mut [f64],
) {
    let count = er.len();
    let [a, b, c, d, e, f] = turns.each_ref().map(|turns| &turns[..count]);
    let (re, im) = (&re[..4 * count], &im[..4 * count]);
    let (fr, gr, hr) = (&mut fr[..count], &mut gr[..count], &mut hr[..count]);
    let (ei, fi) = (&mut ei[..count], &mut fi[..count]);
    let (gi, hi) = (&mut gi[..count], &mut hi[..count]);
    for n in 0..count {
        let from = |x: &[f64]| [x[4 * n], x[4 * n + 1], x[4 * n + 2], x[4 * n + 3]];
        let turns = [a[n], b[n], c[n], d[n], e[n], f[n]];
        let (re, im) = butterflies(from(re), from(im), turns);
        [er[n], fr[n], gr[n], hr[n]] = re;
        [ei[n], fi[n], gi[n], hi[n]] = im;
    }
}

impl Pass {
    /// Where there is more than one transform left.
    #[inline(always)]
    fn run(&self, re: &[f64], im: &[f64], out: (&mut [f64], &mut [f64])) {
        let count = self.count;
        let from = re.chunks_exact(4 * count).zip(im.chunks_exact(4 * count));
        let [a, b, c, d] = quarters_mut(out.0).map(|x| x.chunks_exact_mut(count));
        let [e, f, g, h] = quarters_mut(out.1).map(|x| x.chunks_exact_mut(count));
        let to = a.zip(b).zip(c.zip(d)).zip(e.zip(f).zip(g.zip(h)));
        for (k, ((re, im), to)) in from.zip(to).enumerate() {
            let turns = self.turns.each_ref().map(|turns| turns[k]);
            let (((a, b), (c, d)), ((e, f), (g, h))) = to;
            along(
                turns,
                quarters(re, count),
                quarters(im, count),
                a,
                b,
                c,
                d,
                e,
                f,
                g,
                h,
            );
        }
    }

    /// The last.
    #[inline(always)]
    fn last(&self, re: &[f64], im: &[f64], out: (&mut [f64], &mut [f64])) {
        let ([a, b, c, d], [e, f, g, h]) = (quarters_mut(out.0), quarters_mut(out.1));
        across(&self.turns, re, im, a, b, c, d, e, f, g, h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sine at bin `b` puts all its energy in bins `b` and `size-b`.
    #[test]
    fn a_tone_lands_on_its_bin() {
        let size = 64;
        let mut fft = Fft::new(size);
        let bin = 7;
        let input: Vec<f64> = (0..size)
            .map(|n| (2.0 * std::f64::consts::PI * bin as f64 * n as f64 / size as f64).sin())
            .collect();

        let mut power = vec![0.0; size / 2 + 1];
        fft.power_spectrum(&input, &mut power);

        let total: f64 = power.iter().sum();
        assert!(
            power[bin] / total > 0.99,
            "bin {bin} holds {:.4} of the energy",
            power[bin] / total
        );
    }

    /// The transform as the textbook has it, which this is to the bit.
    fn plain(re: &mut [f64], im: &mut [f64]) {
        let size = re.len();
        let bits = size.trailing_zeros();
        for i in 0..size {
            let j = (i as u32).reverse_bits() >> (32 - bits);
            if i < j as usize {
                re.swap(i, j as usize);
                im.swap(i, j as usize);
            }
        }
        let mut span = 1;
        while span < size {
            for start in (0..size).step_by(2 * span) {
                for k in 0..span {
                    let step = size / (2 * span);
                    let angle = -2.0 * std::f64::consts::PI * (k * step) as f64 / size as f64;
                    let (wr, wi) = (angle.cos(), angle.sin());
                    let (a, b) = (start + k, start + k + span);
                    let tr = wr * re[b] - wi * im[b];
                    let ti = wr * im[b] + wi * re[b];
                    (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            span *= 2;
        }
    }

    #[test]
    fn every_size_is_the_textbooks_to_the_bit() {
        for bits in 1..=12 {
            let size = 1 << bits;
            // Of many magnitudes, for sums that round.
            let part = |n: usize, by: usize| {
                let x = (n * by % 8191) as f64 / 4096.0 - 1.0;
                x * x * x * (n % 5) as f64
            };
            let mut expected: [Vec<f64>; 2] =
                [3571, 2741].map(|by| (0..size).map(|n| part(n, by)).collect());
            let mut fft = Fft::new(size);
            let (re, im) = fft.complex(|re, im| {
                re.copy_from_slice(&expected[0]);
                im.copy_from_slice(&expected[1]);
            });
            let [x, y] = &mut expected;
            plain(x, y);
            // As numbers: a nought may have the other sign.
            assert!(re == x && im == y, "{size}");
        }
    }

    #[test]
    fn a_complex_input_is_transformed_by_the_definition() {
        let size = 16;
        let part = |n: usize, step: usize| (n * step % 11) as f64 - 5.0;
        let mut fft = Fft::new(size);
        let (re, im) = fft.complex(|re, im| {
            for n in 0..size {
                (re[n], im[n]) = (part(n, 3), part(n, 7));
            }
        });
        for k in 0..size {
            let (mut x, mut y) = (0.0, 0.0);
            for n in 0..size {
                let angle = -2.0 * std::f64::consts::PI * (k * n) as f64 / size as f64;
                x += part(n, 3) * angle.cos() - part(n, 7) * angle.sin();
                y += part(n, 3) * angle.sin() + part(n, 7) * angle.cos();
            }
            assert!((re[k] - x).abs() < 1e-12 && (im[k] - y).abs() < 1e-12);
        }
    }

    /// Parseval, which catches a scaling or an indexing error at once.
    #[test]
    fn energy_is_conserved() {
        let size = 128;
        let mut fft = Fft::new(size);
        let input: Vec<f64> = (0..size)
            .map(|n| ((n * 37 % 61) as f64 / 61.0) - 0.5)
            .collect();

        let mut power = vec![0.0; size / 2 + 1];
        fft.power_spectrum(&input, &mut power);

        // Bins 1..size/2 stand for two conjugate halves each.
        let spectral: f64 =
            power[0] + power[size / 2] + 2.0 * power[1..size / 2].iter().sum::<f64>();
        let temporal: f64 = size as f64 * input.iter().map(|x| x * x).sum::<f64>();

        assert!(
            (spectral - temporal).abs() / temporal < 1e-12,
            "spectral {spectral} vs temporal {temporal}"
        );
    }

    /// The round trip the cepstrum depends on: an even sequence, forward and
    /// back, is itself.
    #[test]
    fn an_even_sequence_survives_the_round_trip() {
        let size = 64;
        let mut fft = Fft::new(size);
        let half: Vec<f64> = (0..=size / 2)
            .map(|k| (k as f64 * 0.3).cos() + 2.0)
            .collect();

        let mut cepstrum = vec![0.0; size];
        fft.real_even(&half, &mut cepstrum);

        // Transforming back: the cepstrum is itself even, so the same call
        // works, and the 1/N applies once in each direction.
        let mut back_half = vec![0.0; size / 2 + 1];
        back_half.copy_from_slice(&cepstrum[..size / 2 + 1]);
        let mut again = vec![0.0; size];
        fft.real_even(&back_half, &mut again);

        for k in 0..=size / 2 {
            let expected = half[k] / size as f64;
            assert!(
                (again[k] - expected).abs() < 1e-12,
                "index {k}: {} vs {expected}",
                again[k]
            );
        }
    }
}
