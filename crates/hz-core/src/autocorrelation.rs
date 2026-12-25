//! Correlation of one window of samples at consecutive lags.

/// Accumulate the lags side by side, in the same order within each lag
/// as a separate dot product. The last few samples have fewer partners.
pub fn lags<const N: usize>(samples: &[f64]) -> [f64; N] {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::wide_vectors() {
        // SAFETY: `wide_vectors` checked for every feature. As below, each
        // lane is one lag.
        return unsafe { lags_avx512(samples) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports the vector build. Each lane still
        // accumulates one lag, without reassociation or fused products.
        return unsafe { lags_avx2(samples) };
    }
    lags_inner(samples)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn lags_avx2<const N: usize>(samples: &[f64]) -> [f64; N] {
    lags_inner(samples)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn lags_avx512<const N: usize>(samples: &[f64]) -> [f64; N] {
    lags_inner(samples)
}

#[inline(always)]
fn lags_inner<const N: usize>(samples: &[f64]) -> [f64; N] {
    let mut sums = [0.0; N];
    let full = samples.len().saturating_sub(N.saturating_sub(1));
    for i in 0..full {
        let x = samples[i];
        for (sum, &y) in sums.iter_mut().zip(&samples[i..i + N]) {
            *sum += y * x;
        }
    }
    for i in full..samples.len() {
        for (sum, &y) in sums.iter_mut().zip(&samples[i..]) {
            *sum += y * samples[i];
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_lag_matches_its_own_dot_product() {
        let signal: Vec<_> = (0..4096).map(|i| (f64::from(i) * 0.123).sin()).collect();
        for n in [0, 1, 12, 13, 15, 16, 17, 512, 4096] {
            let frame = &signal[..n];
            check::<8>(frame);
            check::<9>(frame);
            check::<13>(frame);
            check::<16>(frame);
        }
        fn check<const N: usize>(frame: &[f64]) {
            let actual = lags::<N>(frame);
            assert_eq!(
                actual.map(f64::to_bits),
                lags_inner::<N>(frame).map(f64::to_bits)
            );
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: the CPU feature was just checked.
                let narrower = unsafe { lags_avx2::<N>(frame) };
                assert_eq!(actual.map(f64::to_bits), narrower.map(f64::to_bits));
            }
            for (lag, got) in actual.into_iter().enumerate() {
                let expected: f64 = frame.iter().skip(lag).zip(frame).map(|(a, b)| a * b).sum();
                assert_eq!(got, expected);
            }
        }
    }
}
