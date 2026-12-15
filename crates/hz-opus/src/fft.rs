/*Copyright (c) 2003-2004, Mark Borgerding
Lots of modifications by Jean-Marc Valin
Copyright (c) 2005-2007, Xiph.Org Foundation
Copyright (c) 2008,      Xiph.Org Foundation, CSIRO

All rights reserved.

Redistribution and use in source and binary forms, with or without
 modification, are permitted provided that the following conditions are met:

  * Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above copyright notice,
     this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.*/

//! Mixed-radix forward FFT for the four standard CELT transforms.

use crate::tables::TWIDDLE;
use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Default)]
pub(super) struct Complex<T = f32>(pub T, pub T);

// The butterflies have identical operation order for scalar samples and
// independent lanes. All twiddles stay scalar in both cases.
pub(super) trait Sample:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<f32, Output = Self>
    + std::ops::Neg<Output = Self>
{
}
impl Sample for f32 {}

impl<T: Sample> Add for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }
}
impl<T: Sample> Sub for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0, self.1 - rhs.1)
    }
}
impl<T: Sample> Mul<f32> for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {
        Self(self.0 * rhs, self.1 * rhs)
    }
}
impl<T: Sample> Mul<Complex> for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Complex) -> Self {
        Self(
            self.0 * rhs.0 - self.1 * rhs.1,
            self.0 * rhs.1 + self.1 * rhs.0,
        )
    }
}
impl<T: Sample> Complex<T> {
    #[inline(always)]
    fn minus_i(self) -> Self {
        Self(self.1, -self.0)
    }
}

fn twiddle(i: usize) -> Complex {
    Complex(TWIDDLE[2 * i], TWIDDLE[2 * i + 1])
}

const fn factors(n: usize) -> &'static [usize] {
    match n {
        60 => &[5, 3, 4],
        120 => &[5, 3, 2, 4],
        240 => &[5, 3, 4, 4],
        480 => &[5, 3, 4, 2, 4],
        _ => panic!("validated MDCT size"),
    }
}

// Permutation for the four supported transforms, computed once at build time.
const fn permutation<const N: usize>() -> [u16; N] {
    let radices = factors(N);
    let mut table = [0; N];
    let mut i = 0;
    while i < N {
        let mut src = i;
        let mut dst = 0;
        let mut j = 0;
        while j < radices.len() {
            let radix = radices[j];
            dst = dst * radix + src % radix;
            src /= radix;
            j += 1;
        }
        table[i] = dst as u16;
        i += 1;
    }
    table
}

pub(super) fn order(n: usize) -> &'static [u16] {
    match n {
        60 => &const { permutation::<60>() },
        120 => &const { permutation::<120>() },
        240 => &const { permutation::<240>() },
        480 => &const { permutation::<480>() },
        _ => panic!("validated MDCT size"),
    }
}

/// Input is already permuted and scaled by the MDCT pre-rotation.
/// Keep the reference's grouping, including the radix-2 rotations.
pub(super) fn forward(x: &mut [Complex]) {
    // All lengths begin with four-point butterflies. Specialise the remaining
    // stages so the twiddle stride and radix are constant in each loop.
    stage::<4, 1, _>(x);
    match x.len() {
        60 => finish::<4, 12>(x),
        120 => {
            stage::<2, 4, _>(x);
            finish::<8, 24>(x);
        }
        240 => {
            stage::<4, 4, _>(x);
            finish::<16, 48>(x);
        }
        480 => {
            stage::<2, 4, _>(x);
            stage::<4, 8, _>(x);
            finish::<32, 96>(x);
        }
        _ => unreachable!("validated MDCT size"),
    }
}

fn finish<const M: usize, const TRIPLE: usize>(x: &mut [Complex]) {
    debug_assert_eq!(TRIPLE, M * 3);
    stage::<3, M, _>(x);
    stage::<5, TRIPLE, _>(x);
}

#[inline(always)]
pub(super) fn stage<const RADIX: usize, const M: usize, T: Sample>(x: &mut [Complex<T>]) {
    let radix = RADIX;
    let m = M;
    let size = m * radix;
    for group in x.chunks_exact_mut(size) {
        for j in 0..m {
            let t = j * (480 / size);
            let a = group[j];
            let b = group[j + m];
            match radix {
                2 => {
                    debug_assert_eq!(m, 4);
                    let q = std::f32::consts::FRAC_1_SQRT_2;
                    let z = match j {
                        0 => b,
                        1 => Complex(b.0 + b.1, b.1 - b.0) * q,
                        2 => b.minus_i(),
                        _ => Complex(b.1 - b.0, -(b.1 + b.0)) * q,
                    };
                    group[j] = a + z;
                    group[j + m] = a - z;
                }
                3 => {
                    let b = b * twiddle(t);
                    let c = group[j + 2 * m] * twiddle(2 * t);
                    let mid = a - (b + c) * 0.5;
                    let delta = ((b - c) * twiddle(160).1).minus_i();
                    group[j] = a + (b + c);
                    group[j + m] = mid - delta;
                    group[j + 2 * m] = mid + delta;
                }
                4 => {
                    let rotate = |z: Complex<T>, k| if m == 1 { z } else { z * twiddle(k) };
                    let b = rotate(b, t);
                    let c = rotate(group[j + 2 * m], 2 * t);
                    let d = rotate(group[j + 3 * m], 3 * t);
                    group[j] = (a + c) + (b + d);
                    group[j + m] = (a - c) + (b - d).minus_i();
                    group[j + 2 * m] = (a + c) - (b + d);
                    group[j + 3 * m] = (a - c) - (b - d).minus_i();
                }
                5 => {
                    let b = b * twiddle(t);
                    let c = group[j + 2 * m] * twiddle(2 * t);
                    let d = group[j + 3 * m] * twiddle(3 * t);
                    let e = group[j + 4 * m] * twiddle(4 * t);
                    let p = twiddle(96);
                    let q = twiddle(192);
                    let mid1 = a + ((b + e) * p.0 + (c + d) * q.0);
                    let side1 = ((b - e) * p.1 + (c - d) * q.1).minus_i();
                    let mid2 = a + ((b + e) * q.0 + (c + d) * p.0);
                    let u = (c - d) * p.1;
                    let v = (b - e) * q.1;
                    let side2 = Complex(u.1 - v.1, v.0 - u.0);
                    group[j] = a + ((b + e) + (c + d));
                    group[j + m] = mid1 - side1;
                    group[j + 2 * m] = mid2 + side2;
                    group[j + 3 * m] = mid2 - side2;
                    group[j + 4 * m] = mid1 + side1;
                }
                _ => unreachable!("standard mode radix"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_permuted_impulse_has_the_expected_phase() {
        // Check the permutation and specialised stages together for
        // every input index, independently of the factor tables.
        for n in [60, 120, 240, 480] {
            let mut work = vec![Complex::default(); n];
            for (i, &slot) in order(n).iter().enumerate() {
                work.fill(Complex::default());
                work[usize::from(slot)] = Complex(1., 0.);
                forward(&mut work);
                for (j, &Complex(re, im)) in work.iter().enumerate() {
                    let phase = -std::f64::consts::TAU * (i * j % n) as f64 / n as f64;
                    assert!((f64::from(re) - phase.cos()).abs() < 1e-6);
                    assert!((f64::from(im) - phase.sin()).abs() < 1e-6);
                }
            }
        }
    }
}
