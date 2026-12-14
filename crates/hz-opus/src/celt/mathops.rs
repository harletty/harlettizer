/* Adapted from opus1 0.3.0, src/mathops.rs.
Copyright 2026 restsend.com
Copyright 2026 gaojiangjie <gaojiangjie@live.com>

Copyright 2001-2023 Xiph.Org, Skype Limited, Octasic,
                    Jean-Marc Valin, Timothy B. Terriberry,
                    CSIRO, Gregory Maxwell, Mark Borgerding,
                    Erik de Castro Lopo, Mozilla, Amazon
Copyright 2013 Koen Vos
Copyright 2014-2020 Cisco Systems, Inc.
Copyright 2014-2015 Vidyo
Copyright 2017, 2021 Google Inc.
Copyright 2018 David Rowe
Copyright 2024 Arm Limited

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

- Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

- Neither the name of Internet Society, IETF or IETF Trust, nor the
names of specific contributors, may be used to endorse or promote
products derived from this software without specific prior written
permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#[inline(always)]
pub(crate) fn mac(acc: f32, a: f32, b: f32) -> f32 {
    acc + a * b
}

#[inline(always)]
pub(crate) fn mac_f64(acc: f64, a: f64, b: f64) -> f64 {
    acc + a * b
}

// The constants are written with the digits libopus has.
#[allow(clippy::excessive_precision)]
#[inline]
pub(crate) fn celt_log2(x: f32) -> f32 {
    const X_NORM: [f32; 8] = [
        1.0,
        8.888_888_955_116_272e-1,
        8.0e-1,
        7.272_727_489_471_436e-1,
        6.666_666_865_348_816e-1,
        6.153_846_383_094_788e-1,
        5.714_285_969_734_192e-1,
        5.333_333_611_488_342e-1,
    ];
    const Y_NORM: [f32; 8] = [
        0.0,
        1.699_250_042_438_507e-1,
        3.219_280_838_966_369_6e-1,
        4.594_316_184_520_721_4e-1,
        5.849_624_872_207_642e-1,
        7.004_396_915_435_791e-1,
        8.073_549_270_629_883e-1,
        9.068_905_711_174_011e-1,
    ];
    let bits = x.to_bits() as i32;
    let integer = (bits >> 23) - 127;
    let bits = bits.wrapping_sub(((integer as u32) << 23) as i32);
    // "Normalize the mantissa range from [1, 2] to [1,1.125], and then
    // shift x by 1.0625 to [-0.0625, 0.0625]."
    let range_idx = ((bits >> 20) & 0x7) as usize;
    let m = mac(-1.0625, f32::from_bits(bits as u32), X_NORM[range_idx]);
    // The polynomial, innermost bracket first.
    let p = mac(4.019_712_507_724_762e-1, m, -2.841_544_449_329_376e-1);
    let p = mac(-6.389_770_507_812_5e-1, m, p);
    let p = mac(1.357_829_570_770_263_7, m, p);
    let p = mac(8.746_284_246_444_702e-2, m, p);
    integer as f32 + p + Y_NORM[range_idx]
}

#[allow(clippy::excessive_precision)]
#[inline]
pub(crate) fn celt_exp2(x: f32) -> f32 {
    let integer = x.floor() as i32;
    if integer < -50 {
        return 0.0;
    }
    let frac = x - integer as f32;
    // The polynomial, innermost bracket first.
    let p = mac(8.989_339_694_380_76e-3, frac, 1.877_576_694_823_801_5e-3);
    let p = mac(5.582_631_751_894_951e-2, frac, p);
    let p = mac(2.401_536_107_063_293_5e-1, frac, p);
    let p = mac(6.931_530_833_244_324e-1, frac, p);
    let p = mac(9.999_999_403_953_552e-1, frac, p);
    let bits =
        (p.to_bits() as i32).wrapping_add(((integer as u32) << 23) as i32) as u32 & 0x7fff_ffff;
    f32::from_bits(bits)
}

#[inline(always)]
pub(crate) fn float2int(x: f32) -> i32 {
    {
        // A float at or beyond 2^23 has no fraction bits. Below, adding
        // 2^23 leaves no fraction bits either, so the sum rounds to an
        // integer, to nearest and ties to even.
        const TWO_23: f32 = 8_388_608.0;
        // NaN must take this branch, so the comparison is negated.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let r = if !(x.abs() < TWO_23) {
            x
        } else if x >= 0.0 {
            (x + TWO_23) - TWO_23
        } else {
            (x - TWO_23) + TWO_23
        };
        r as i32
    }
}
