//! Logarithms that are near enough to tell which ways of coding are worth working
//! out. Plain arithmetic, for a loop of them to be done several at a time.
//!
//! No choice may hang on one: what they leave open is settled by those of the
//! standard library.

use std::f64::consts::{LN_2, LOG2_E, SQRT_2};

/// How far off [`ln`] is at most.
pub(crate) const OFF: f64 = 1e-10;

/// The natural logarithm of a normal number over 0, [`OFF`] at most.
#[inline(always)]
pub(crate) fn ln(x: f64) -> f64 {
    // x = m · 2^k, with m from √½ to √2.
    const ONE: u64 = 1 << 52;
    const MIDDLE: u64 = 1024;
    // The bits of a whole number under 2^52 in those of 2^52 plus it.
    const WHOLE: f64 = (1u64 << 52) as f64;
    let from = (SQRT_2 / 2.0).to_bits();
    let power = (x.to_bits().wrapping_add(MIDDLE * ONE).wrapping_sub(from)) >> 52;
    let m = f64::from_bits(
        x.to_bits()
            .wrapping_sub(power << 52)
            .wrapping_add(MIDDLE * ONE),
    );
    let k = f64::from_bits(power | WHOLE.to_bits()) - (WHOLE + MIDDLE as f64);
    // The series of the inverse hyperbolic tangent.
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let series = 1.0 / 9.0 + z * (1.0 / 11.0 + z / 13.0);
    let series = 1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z * series)));
    2.0 * s * series + k * LN_2
}

/// How far off [`log2`] is at most.
#[cfg(test)]
pub(crate) const LOG2_OFF: f64 = 1e-7;

/// The logarithm to base 2 of a normal number over 0: a whole number, and what is
/// to be added to it.
#[inline(always)]
pub(crate) fn log2(x: f32) -> (i32, f32) {
    // As in [`ln`].
    const FROM: i32 = (SQRT_2 as f32 / 2.0).to_bits() as i32;
    let power = (x.to_bits() as i32 - FROM) >> 23;
    let m = f32::from_bits((x.to_bits() as i32 - (power << 23)) as u32);
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    const OF: [f32; 4] = [
        2.0 * LOG2_E as f32,
        (2.0 * LOG2_E / 3.0) as f32,
        (2.0 * LOG2_E / 5.0) as f32,
        (2.0 * LOG2_E / 7.0) as f32,
    ];
    let series = OF[0] + z * (OF[1] + z * (OF[2] + z * (OF[3] + z * (OF[0] / 9.0))));
    (power, s * series)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_near_the_logarithm() {
        let mut x = 1e-300;
        while x < 1e300 {
            for x in [x, 1.0 / x] {
                assert!((ln(x) - x.ln()).abs() < OFF, "{x}");
            }
            x *= 1.00317;
        }
        for x in [1.0, SQRT_2, SQRT_2 / 2.0, 2.0, 0.5, f64::MIN_POSITIVE] {
            for x in [x, x.next_up(), x * (1.0 - f64::EPSILON)] {
                if x.is_normal() {
                    assert!((ln(x) - x.ln()).abs() < OFF, "{x}");
                }
            }
        }
    }

    #[test]
    fn it_is_near_the_logarithm_to_base_2() {
        let mut x = 1.2e-38f32;
        while x < 3e38 {
            let (whole, rest) = log2(x);
            let off = f64::from(whole) + f64::from(rest) - f64::from(x).log2();
            assert!(off.abs() < LOG2_OFF, "{x}: {off}");
            x *= 1.00017;
        }
        assert_eq!(log2(1.0), (0, 0.0));
    }
}
