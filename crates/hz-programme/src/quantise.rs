//! A sample at ±1 into a writer's integers.
//!
//! Every writer ends the same way: a sum it made — a fold's element, a
//! render, an overlay's mix — or a master's sample with a gain on it goes
//! into the codec's integers, rounded, clamped and counted when it had to be
//! clamped. What differs between writers is only the domain: how many bits,
//! and what a mixed sample is rounded to. So the rule is stated once, here.

/// What the samples a [`Quantiser`] coded came to: the loudest, and how many
/// had to be clamped.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Levels {
    /// The loudest sample, as a fraction of full scale.
    pub peak: f64,
    /// Samples outside the domain, clamped to it.
    pub clipped: u64,
}

/// One writer's integer domain, and the step a sample is rounded to.
///
/// An element is a *sum*, and a sum of objects that happen to agree is louder
/// than any of them. Clamped rather than wrapped, and counted, because a mix
/// that clips is one whose elements had no headroom left for what was added
/// to them. Counted against the domain *before* the step is applied: a sample
/// the mix pushed past full scale is a clip, and one the rounding nudged over
/// is not. The ceiling is the top of the domain that lands on the step, so
/// that one sample near full scale does not take a block's wasted low bits
/// with it.
///
/// The bounds are worked out once: [`Quantiser::code`] runs once a sample
/// for the length of a programme.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quantiser {
    full_scale: f64,
    step: f64,
    floor: f64,
    ceiling: f64,
    top: f64,
}

impl Quantiser {
    /// `full_scale` integers to the unit, every sample rounded to `step`.
    pub fn new(full_scale: f64, step: f64) -> Self {
        let (floor, ceiling) = (-full_scale, full_scale - 1.0);
        Self {
            full_scale,
            step,
            floor,
            ceiling,
            top: (ceiling / step).floor() * step,
        }
    }

    /// `bits` deep, every integer of the domain used.
    pub fn bits(bits: u32) -> Self {
        Self::new(f64::from(1u32 << (bits - 1)), 1.0)
    }

    /// The same domain, rounded to `step` instead.
    pub fn stepped(self, step: f64) -> Self {
        Self::new(self.full_scale, step)
    }

    /// Integers to the unit.
    pub fn full_scale(&self) -> f64 {
        self.full_scale
    }

    /// What a sample is rounded to, in the domain's integers.
    pub fn step(&self) -> f64 {
        self.step
    }

    /// The top of the domain as a fraction of full scale — what a limiter
    /// keeps a mix under.
    pub fn ceiling(&self) -> f64 {
        self.ceiling / self.full_scale
    }

    /// Quantise a whole block. At unit step, the rounded value is
    /// already on the grid. Convert just the largest magnitude back to
    /// full scale, using the same rounding and clipping as `code`.
    pub fn code_block(&self, input: &[f64], output: &mut [i32], levels: &mut Levels) {
        assert_eq!(input.len(), output.len());
        if input.is_empty() {
            return;
        }
        if self.step != 1.0 || !(self.full_scale > 0.0 && self.full_scale.is_finite()) {
            for (dst, &x) in output.iter_mut().zip(input) {
                *dst = self.code(x, levels);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if input.len() >= 8
            && self.floor <= self.top
            && self.floor >= f64::from(i32::MIN)
            && self.top <= f64::from(i32::MAX)
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: the CPU supports the vector build of the unit grid.
            return unsafe { self.unit_avx2(input, output, levels) };
        }
        self.unit(input, output, levels);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn unit_avx2(&self, input: &[f64], output: &mut [i32], levels: &mut Levels) {
        use std::arch::x86_64::*;
        const N: usize = 4;
        let scale = _mm256_set1_pd(self.full_scale);
        let lo = _mm256_set1_pd(self.floor);
        let hi = _mm256_set1_pd(self.ceiling);
        let top = _mm256_set1_pd(self.top);
        let sign = _mm256_set1_pd(-0.0);
        let mut peaks = _mm256_setzero_pd();
        let mut clips = 0u64;
        let whole = input.len() / N * N;
        for (src, dst) in input.chunks_exact(N).zip(output.chunks_exact_mut(N)) {
            // SAFETY: each input chunk contains four f64 values.
            let x = unsafe { _mm256_loadu_pd(src.as_ptr()) };
            let v = _mm256_mul_pd(x, scale);
            // Truncate first. Testing the exact remainder avoids
            // rounding a neighbour just below a half up to the tie.
            let t = _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(v);
            let frac = _mm256_andnot_pd(sign, _mm256_sub_pd(v, t));
            let up = _mm256_cmp_pd::<_CMP_GE_OQ>(frac, _mm256_set1_pd(0.5));
            let one = _mm256_or_pd(_mm256_and_pd(v, sign), _mm256_set1_pd(1.0));
            let raw = _mm256_add_pd(t, _mm256_and_pd(up, one));
            // Keep the previous peak for NaN. Ordered comparisons count
            // NaN as clipped, and its integer value is zero as in Rust.
            peaks = _mm256_max_pd(_mm256_andnot_pd(sign, raw), peaks);
            let valid = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(raw, lo),
                _mm256_cmp_pd::<_CMP_LE_OQ>(raw, hi),
            );
            clips += u64::from(N as u32 - _mm256_movemask_pd(valid).count_ones());
            let bounded = _mm256_min_pd(_mm256_max_pd(lo, raw), top);
            let values = _mm256_and_pd(_mm256_cmp_pd::<_CMP_ORD_Q>(raw, raw), bounded);
            // SAFETY: the four outputs fit the unaligned destination.
            unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm256_cvttpd_epi32(values)) };
        }
        let mut lanes = [0.0; N];
        // SAFETY: the array holds one complete vector.
        unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), peaks) };
        levels.peak = levels
            .peak
            .max(lanes.into_iter().fold(0.0, f64::max) / self.full_scale);
        levels.clipped += clips;
        self.unit(&input[whole..], &mut output[whole..], levels);
    }

    fn unit(&self, input: &[f64], output: &mut [i32], levels: &mut Levels) {
        let mut peak = 0.0f64;
        for (dst, &x) in output.iter_mut().zip(input) {
            let raw = (x * self.full_scale).round();
            peak = peak.max(raw.abs());
            levels.clipped += u64::from(!(self.floor..=self.ceiling).contains(&raw));
            *dst = raw.clamp(self.floor, self.top) as i32;
        }
        levels.peak = levels.peak.max(peak / self.full_scale);
    }

    /// `value`, at ±1, into the domain: rounded to the step, clamped, and
    /// counted in `levels`.
    #[inline]
    pub fn code(&self, value: f64, levels: &mut Levels) -> i32 {
        let raw = (value * self.full_scale).round();
        levels.peak = levels.peak.max(raw.abs() / self.full_scale);
        if !(self.floor..=self.ceiling).contains(&raw) {
            levels.clipped += 1;
        }
        ((raw / self.step).round() * self.step).clamp(self.floor, self.top) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_matches_individual_samples() {
        for bits in [16, 24, 32] {
            for step in [1.0, 16.0] {
                let q = Quantiser::bits(bits).stepped(step);
                let mut x = vec![0.0, -0.0, 1.0, -1.0, 1.25, -2.0, f64::INFINITY, f64::NAN];
                for v in [-q.full_scale, 0.0, q.full_scale] {
                    for d in -6..=6 {
                        x.push((v + f64::from(d) * 0.5) / q.full_scale);
                    }
                }
                let mut actual = Levels {
                    peak: 0.7,
                    clipped: 3,
                };
                let mut expected = actual;
                let scalar: Vec<_> = x.iter().map(|&v| q.code(v, &mut expected)).collect();
                let mut out = vec![0; x.len()];
                q.code_block(&x, &mut out, &mut actual);
                assert_eq!(out, scalar);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn unit_grid_matches_saturating_cast_for_custom_scales() {
        let mut state = 23u64;
        let mut input: Vec<f64> = (0..4099)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                f64::from_bits(state)
            })
            .collect();
        input.extend([f64::NAN, -1.0, 1.0, f64::INFINITY, f64::NEG_INFINITY]);
        for scale in [1.0, 4095.25, 8388608.0, 2147483648.0, 4294967296.0] {
            let q = Quantiser::new(scale, 1.0);
            let mut expected = Levels {
                peak: 0.1,
                clipped: 2,
            };
            let mut actual = expected;
            let reference: Vec<_> = input.iter().map(|&x| q.code(x, &mut expected)).collect();
            let mut out = vec![0; input.len()];
            q.code_block(&input, &mut out, &mut actual);
            assert_eq!(out, reference);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn unit_blocks_match_scalar_rounding_at_neighbours_of_ties() {
        for bits in [16, 24, 32] {
            let q = Quantiser::bits(bits);
            let mut input = Vec::new();
            for half in [0.5f64, 1.5, 1024.5, q.full_scale - 0.5, q.full_scale + 0.5] {
                for x in [half.next_down(), half, half.next_up()] {
                    input.extend([x / q.full_scale, -x / q.full_scale]);
                }
            }
            input.extend([f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0]);
            for start in 0..8 {
                let mut expected = Levels::default();
                let mut actual = Levels::default();
                let samples = &input[start..];
                let reference: Vec<_> = samples.iter().map(|&v| q.code(v, &mut expected)).collect();
                let mut out = vec![0; samples.len()];
                q.code_block(samples, &mut out, &mut actual);
                assert_eq!(out, reference);
                assert_eq!(actual, expected);
            }
        }
    }

    /// Rounded to the step, clamped to the top of the domain that lands on
    /// it, and a clip counted only where the mix itself went past full scale.
    #[test]
    fn a_mixed_sample_lands_on_the_step_inside_the_domain() {
        let mut levels = Levels::default();
        let full = 8_388_608.0;
        let q = Quantiser::new(full, 16.0);
        assert_eq!(q.code(0.5, &mut levels), 4_194_304);
        assert_eq!(q.code(f64::from(1.0 / full as f32 * 23.0), &mut levels), 16);
        assert_eq!(levels.clipped, 0);
        assert_eq!(q.code(1.0, &mut levels), 8_388_592);
        assert_eq!(levels.clipped, 1);
        assert_eq!(q.code(-1.0, &mut levels), -8_388_608);
        assert_eq!(levels.clipped, 1);
    }

    /// At a step of one every integer of the domain is reachable, and the
    /// top is the domain's own.
    #[test]
    fn at_a_step_of_one_the_domain_is_whole() {
        let mut levels = Levels::default();
        let q = Quantiser::bits(16);
        assert_eq!(q.code(1.0, &mut levels), 32_767);
        assert_eq!(levels.clipped, 1);
        assert_eq!(q.code(-1.0, &mut levels), -32_768);
        assert_eq!(q.code(3.0 / 32_768.0, &mut levels), 3);
        assert_eq!(levels.clipped, 1);
        assert_eq!(q.ceiling(), 32_767.0 / 32_768.0);
        assert_eq!(levels.peak, 1.0);
    }
}
