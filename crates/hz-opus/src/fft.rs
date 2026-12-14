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
pub(super) struct Complex(pub f32, pub f32);

impl Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }
}
impl Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0, self.1 - rhs.1)
    }
}
impl Mul<f32> for Complex {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self(self.0 * rhs, self.1 * rhs)
    }
}
impl Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self(
            self.0 * rhs.0 - self.1 * rhs.1,
            self.0 * rhs.1 + self.1 * rhs.0,
        )
    }
}
impl Complex {
    fn minus_i(self) -> Self {
        Self(self.1, -self.0)
    }
}

fn twiddle(i: usize) -> Complex {
    Complex(TWIDDLE[2 * i], TWIDDLE[2 * i + 1])
}

pub(super) fn factors(n: usize) -> &'static [usize] {
    match n {
        60 => &[5, 3, 4],
        120 => &[5, 3, 2, 4],
        240 => &[5, 3, 4, 4],
        480 => &[5, 3, 4, 2, 4],
        _ => unreachable!("validated MDCT size"),
    }
}

pub(super) fn reverse(mut index: usize, factors: &[usize]) -> usize {
    let mut dst = 0;
    for &radix in factors {
        dst = dst * radix + index % radix;
        index /= radix;
    }
    dst
}

/// Input is already permuted and scaled by the MDCT pre-rotation.
/// Keep the reference's grouping, including the radix-2 rotations.
pub(super) fn forward(x: &mut [Complex], factors: &[usize]) {
    let mut m = 1;
    for &radix in factors.iter().rev() {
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
                        let rotate = |z: Complex, k| if m == 1 { z } else { z * twiddle(k) };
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
        m = size;
    }
}
