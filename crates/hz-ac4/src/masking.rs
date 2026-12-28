//! How much noise the ear lets pass in each scale factor band of a block: a
//! simultaneous masking estimate. What time does to it is in
//! [`crate::temporal`].
//!
//! The method is that of J. D. Johnston, "Transform coding of audio signals
//! using perceptual noise criteria", IEEE J. Sel. Areas Commun. 6 (2), 1988:
//! the power of each band is spread over its neighbours on the Bark scale, and
//! lowered by an offset that depends on how tonal it is. What it takes from
//! elsewhere:
//!
//! - the spreading function: M. R. Schroeder, B. S. Atal, J. L. Hall,
//!   "Optimizing digital speech coders by exploiting masking properties of the
//!   human ear", J. Acoust. Soc. Am. 66 (6), 1979;
//! - the Bark scale: E. Zwicker, E. Terhardt, "Analytical expressions for
//!   critical-band rate and critical bandwidth as a function of frequency",
//!   J. Acoust. Soc. Am. 68 (5), 1980;
//! - the threshold in quiet: E. Terhardt, "Calculating virtual pitch", Hearing
//!   Research 1, 1979.
//!
//! How tonal a band is comes from the flatness of the lines around it, not from
//! that of the whole block as in Johnston: a tone over noise is a tone where it
//! is, and noise elsewhere.
//!
//! It knows nothing of the scene: each signal is taken as heard alone.

use crate::SAMPLE_RATE;
use crate::framing::Size;
use crate::mdct::LINES;
use crate::temporal;
use std::ops::Range;

/// Scale factor bands of a long block, the most of any.
pub(crate) const BANDS: usize = 63;

/// Full scale in the samples that pseudocode 64 puts out: those of 16 bits.
/// The standard does not say; it is a shared reading (docs/ac4-notes.md).
pub(crate) const FULL_SCALE: f64 = 32768.0;

/// The offsets of Johnston 1988, equations 10 and 11: a tone hides noise
/// 14.5 dB and its Bark number lower, noise hides 5.5 dB lower.
const TONE_DB: f64 = 14.5;
const NOISE_DB: f64 = 5.5;

/// The flatness, in decibels, of what is taken as noise and as a pure tone.
/// That of noise itself is 2.5 dB under 0, and chance has it lower over a few
/// lines.
const FLATNESS_DB: std::ops::Range<f64> = -16.0..-4.0;
/// The fewest lines that a flatness is taken over.
const FLATNESS_LINES: usize = 24;

/// The threshold in quiet goes up without end at both ends of the spectrum, and
/// what is there would never get a bit. Outside these it is held: a signal is
/// not always played as it is coded, but rendered with others, at a gain.
const QUIET_HZ: std::ops::RangeInclusive<f64> = 100.0..=12_000.0;

fn bark(hz: f64) -> f64 {
    13.0 * (0.00076 * hz).atan() + 3.5 * (hz / 7500.0).powi(2).atan()
}

/// The threshold in quiet, in dB SPL.
fn quiet(hz: f64) -> f64 {
    let khz = hz.clamp(*QUIET_HZ.start(), *QUIET_HZ.end()) / 1000.0;
    3.64 * khz.powf(-0.8) - 6.5 * (-0.6 * (khz - 3.3).powi(2)).exp() + 1e-3 * khz.powi(4)
}

/// How much of the power at one place reaches another so many Bark over it.
fn spreading(apart: f64) -> f64 {
    let apart = apart + 0.474;
    power(15.81 + 7.5 * apart - 17.5 * (1.0 + apart * apart).sqrt())
}

fn power(decibels: f64) -> f64 {
    10f64.powf(decibels / 10.0)
}

/// The middle of a band, in lines of a block of 2048.
fn middle(size: Size, band: usize) -> f64 {
    let lines = size.band(band);
    (lines.start + lines.end) as f64 / 2.0 * (LINES / size.lines()) as f64
}

/// The frequency of a line of a long block.
fn hz(line: f64) -> f64 {
    line * f64::from(SAMPLE_RATE) / 2.0 / LINES as f64
}

/// How tonal the bands of a long block are, from 0 to 1.
type Tonality = [f64; BANDS];

/// The power at each line as if its phase did not matter: the difference of the
/// lines beside it stands in for the other part of a complex transform
/// (L. Daudet, M. Sandler, "MDCT analysis of sinusoids: exact results and
/// applications to coding artifacts reduction", IEEE Trans. Speech Audio
/// Process. 12 (3), 2004).
pub(crate) fn pseudo_power(spectrum: &[f64], line: usize) -> f64 {
    let at = |n: Option<usize>| n.and_then(|n| spectrum.get(n)).copied().unwrap_or(0.0);
    let across = at(Some(line + 1)) - at(line.checked_sub(1));
    spectrum[line] * spectrum[line] + across * across
}

/// By the flatness of the lines around.
fn tonality(spectrum: &[f64; LINES]) -> Tonality {
    // Sums of powers and of their logarithms up to every fourth line.
    let mut sums = [(0.0, 0.0); LINES / 4 + 1];
    for four in 0..LINES / 4 {
        let (mut sum, mut product) = (0.0, 1.0);
        for line in 4 * four..4 * four + 4 {
            // Under one step of 16 bits there is nothing whose shape matters.
            let power = pseudo_power(spectrum, line) + 1.0;
            sum += power;
            product *= power;
        }
        let (all, logarithms) = sums[four];
        sums[four + 1] = (all + sum, logarithms + f64::ln(product));
    }
    std::array::from_fn(|band| {
        let lines = Size::LONG.band(band);
        let more = FLATNESS_LINES.saturating_sub(lines.len()).div_ceil(8);
        let from = (lines.start / 4).saturating_sub(more);
        let to = (from + (lines.len() / 4 + 2 * more)).min(LINES / 4);
        let count = (4 * (to - from)) as f64;
        let mean = (sums[to].0 - sums[from].0) / count;
        let logarithm = (sums[to].1 - sums[from].1) / count;
        let flatness_db = 10.0 / std::f64::consts::LN_10 * (logarithm - mean.ln());
        let over = flatness_db - FLATNESS_DB.end;
        (over / (FLATNESS_DB.start - FLATNESS_DB.end)).clamp(0.0, 1.0)
    })
}

/// What of a block of one length does not depend on the signal, by band.
#[derive(Debug, Clone)]
struct Scale {
    /// The bands of a long block that have a line of it.
    long: Vec<Range<usize>>,
    /// The band of the shortest block that it is in the middle of.
    short: Vec<usize>,
    /// The power of a line at the threshold in quiet.
    quiet: Vec<f64>,
}

impl Scale {
    fn new(size: Size) -> Self {
        let longer = LINES / size.lines();
        let holder = |of: Size, line: usize| {
            let holds = |&band: &usize| of.band(band).contains(&line);
            (0..of.bands()).find(holds).expect("a band has every line")
        };
        let bands = 0..size.bands();
        let long = |band| {
            let lines = size.band(band);
            let last = longer * lines.end - 1;
            holder(Size::LONG, longer * lines.start)..holder(Size::LONG, last) + 1
        };
        let short = |band| {
            let line = middle(size, band) as usize / (LINES / Size::SHORTEST.lines());
            holder(Size::SHORTEST, line)
        };
        let long: Vec<Range<usize>> = bands.clone().map(long).collect();
        // Where it is the least of all the band covers.
        let quiet = |band: usize| {
            let lines = long[band].clone().map(|of| middle(Size::LONG, of));
            lines.fold(f64::INFINITY, |least, line| {
                least.min(quiet_line(size, line))
            })
        };
        Self {
            short: bands.clone().map(short).collect(),
            quiet: bands.map(quiet).collect(),
            long,
        }
    }
}

/// The power of a line of a block, at the threshold in quiet.
///
/// As in Johnston 1988, §III: a tone at 4 kHz that peaks at one step of 16 bits
/// is at the threshold. A tone of amplitude A has a power of (N·A)² in all, over
/// a block of N lines. The noise that is as loud is spread over a critical band:
/// a power for each line that goes as N does.
fn quiet_line(size: Size, line: f64) -> f64 {
    let place = hz(line);
    let amplitude = power(quiet(place) - quiet(4000.0)).sqrt();
    let to = bark(place);
    let reached: f64 = (0..BANDS)
        .map(|from| {
            let from_bark = bark(hz(middle(Size::LONG, from)));
            spreading(to - from_bark) * Size::LONG.band(from).len() as f64
        })
        .sum();
    (LINES as f64 * amplitude).powi(2) / reached * size.lines() as f64 / LINES as f64
}

#[derive(Debug, Clone)]
pub(crate) struct Masking {
    bark: [f64; BANDS],
    /// For each band of a long block, how much of its power reaches a line of
    /// each other, so that a flat spectrum is spread to itself.
    spread: Vec<[f64; BANDS]>,
    scales: [Scale; Size::COUNT],
    quiet_sounds: [f64; temporal::BANDS],
}

impl Masking {
    pub fn new() -> Self {
        let bark: [f64; BANDS] = std::array::from_fn(|band| bark(hz(middle(Size::LONG, band))));
        let row = |to: f64| {
            let shares = bark.map(|from| spreading(to - from));
            let lines = (0..BANDS).map(|from| Size::LONG.band(from).len() as f64);
            let reached: f64 = shares.iter().zip(lines).map(|(share, n)| share * n).sum();
            shares.map(|share| share / reached)
        };
        let reaching = bark.map(row);
        let scales = Size::ALL.map(Scale::new);
        let quiet = &scales[Size::SHORTEST.index()].quiet;
        Self {
            spread: (0..BANDS)
                .map(|from| std::array::from_fn(|to| reaching[to][from]))
                .collect(),
            bark,
            quiet_sounds: std::array::from_fn(|band| quiet[band] * power(NOISE_DB)),
            scales,
        }
    }

    /// The power of a line of the shortest block, in each of its bands, of a
    /// sound that hides no more than quiet does.
    pub fn quiet_sounds(&self) -> &[f64; temporal::BANDS] {
        &self.quiet_sounds
    }

    /// The noise power that each line of each band of a long block may have for
    /// what the block has, in the scale of [`FULL_SCALE`]. Quiet is not in it.
    pub fn thresholds(&self, spectrum: &[f64; LINES]) -> [f64; BANDS] {
        let tonal = tonality(spectrum);
        // It is the sound that hides, not what it hides, that is a tone or not.
        let hiding: [f64; BANDS] = std::array::from_fn(|band| {
            let lines = &spectrum[Size::LONG.band(band)];
            let sum: f64 = lines.iter().map(|x| x * x).sum();
            let offset = tonal[band] * (TONE_DB + self.bark[band]) + (1.0 - tonal[band]) * NOISE_DB;
            sum * power(-offset)
        });
        let mut thresholds = [0.0; BANDS];
        for (shares, power) in self.spread.iter().zip(hiding) {
            for (threshold, share) in thresholds.iter_mut().zip(shares) {
                *threshold += share * power;
            }
        }
        thresholds
    }

    /// The same of each band of any block, by the [`Self::thresholds`] of the
    /// long block in its place and what time makes of them; and no less than
    /// quiet hides.
    ///
    /// Only a long block tells a tone from the noise beside it. The lines of a
    /// shorter one are wider than what a tone hides, and its noise is in all of
    /// them: it may have what the least of the bands it covers may.
    pub fn allowed(
        &self,
        size: Size,
        thresholds: &[f64; BANDS],
        factors: &[f64; temporal::BANDS],
        allowed: &mut [f64; BANDS],
    ) {
        let scale = &self.scales[size.index()];
        // The power of a line goes as the length of the block.
        let shorter = size.lines() as f64 / LINES as f64;
        for (band, allowed) in allowed[..size.bands()].iter_mut().enumerate() {
            let covered = thresholds[scale.long[band].clone()].iter();
            let least = covered.copied().fold(f64::INFINITY, f64::min);
            *allowed = (least * shorter * factors[scale.short[band]]).max(scale.quiet[band]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Noise;

    fn frame_of_zeros() -> Box<[f64; LINES]> {
        vec![0.0; LINES].try_into().expect("as many as asked for")
    }

    fn allowed(size: Size, spectrum: &[f64; LINES]) -> [f64; BANDS] {
        let masking = Masking::new();
        let mut allowed = [0.0; BANDS];
        let steady = [1.0; temporal::BANDS];
        masking.allowed(size, &masking.thresholds(spectrum), &steady, &mut allowed);
        allowed
    }

    #[test]
    fn a_tone_hides_less_further_away_and_more_above_than_below() {
        let mut spectrum = frame_of_zeros();
        let band = 30;
        let lines = Size::LONG.band(band);
        spectrum[lines.start + 4] = 1e7;
        assert_eq!(tonality(&spectrum)[band], 1.0);
        let allowed = allowed(Size::LONG, &spectrum);
        assert!(allowed[band] > allowed[band + 6]);
        assert!(allowed[band + 6] > allowed[band - 6]);
        // Far under the tone itself, and over the threshold in quiet.
        let total = allowed[band] * lines.len() as f64;
        assert!(total < 1e14 / power(TONE_DB));
        assert!(allowed[band] > Masking::new().scales[4].quiet[band]);
    }

    #[test]
    fn flat_noise_is_allowed_its_own_level_less_the_offset() {
        let mut source = Noise::new(3);
        let mut spectrum = frame_of_zeros();
        spectrum.fill_with(|| source.next() * 1e6);
        let tonal = tonality(&spectrum);
        assert!(tonal.iter().sum::<f64>() < 0.05 * BANDS as f64, "{tonal:?}");
        for size in Size::ALL {
            let level = 1e12 / 3.0 * size.lines() as f64 / LINES as f64;
            for (band, allowed) in allowed(size, &spectrum)[..size.bands()].iter().enumerate() {
                let below = 10.0 * (level / allowed).log10();
                assert!((2.0..10.0).contains(&below), "{size:?} {band}: {below} dB");
            }
        }
    }

    #[test]
    fn a_tone_over_noise_is_one_only_where_it_is() {
        let mut source = Noise::new(5);
        let mut spectrum = frame_of_zeros();
        spectrum.fill_with(|| source.next() * 1e3);
        let (tone, elsewhere) = (30, 45);
        spectrum[Size::LONG.band(tone).start + 7] = 1e6;
        let tonal = tonality(&spectrum);
        assert!(tonal[tone] > 0.9 && tonal[elsewhere] < 0.2);
    }

    /// The threshold in quiet is one of the noise in a critical band, whatever
    /// the length of the block that holds it.
    #[test]
    fn quiet_is_as_loud_in_every_block() {
        let scales = Masking::new().scales;
        for size in Size::ALL {
            let quiet = |size: Size| scales[size.index()].quiet[size.bands() - 1];
            let expected = size.lines() as f64 / LINES as f64;
            let ratio = quiet(size) / quiet(Size::LONG) / expected;
            assert!((0.8..1.25).contains(&ratio), "{size:?} {ratio}");
        }
    }
}
