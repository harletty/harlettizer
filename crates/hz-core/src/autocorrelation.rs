//! Correlation of one window of samples at consecutive lags.

/// Accumulate the lags side by side, in the same order within each lag
/// as a separate dot product. The last few samples have fewer partners.
pub fn lags<const N: usize>(samples: &[f64]) -> [f64; N] {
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
            for (lag, got) in lags::<16>(frame).into_iter().enumerate() {
                let expected: f64 = frame.iter().skip(lag).zip(frame).map(|(a, b)| a * b).sum();
                assert_eq!(got, expected);
            }
        }
    }
}
