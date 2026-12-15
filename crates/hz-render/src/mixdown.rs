//! A programme rendered onto a channel layout, sample for sample.
//!
//! Each source is either a speaker — a bed channel the layout has, fed
//! straight through at unity — or an object, whose gains the [`Room`] sets
//! at each update and which ramps to them over the samples the update asks
//! for. Objects are panned on the room's cube rather than by direction, so
//! that a master's corners are the layout's speakers: see [`crate::room`].
//!
//! **Gains ramp, positions do not**: the room is asked once per update, as
//! the panner is everywhere else in this workspace, and an object moving
//! across a ramp passes along the chord between its two gain vectors rather
//! than through the positions between. Panning per sample would buy nothing
//! audible for its cost.
//!
//! What the room does not honour is not honoured here either: an object's
//! size, and its rendering mode — snapping to a speaker, zone exclusions,
//! screen scaling — which are statements to a decoder's renderer, and a bed
//! has no renderer after it. Every object renders as a free point.

use crate::{Keyframe, Layout, Room};
use hz_core::Result;

/// Renders sources onto one layout.
pub struct Mixdown {
    room: Room,
    channels: usize,
    sources: Vec<Source>,
}

struct Source {
    /// Where its signal is in an interleaved input frame.
    input: usize,
    route: Route,
}

enum Route {
    /// Straight to one channel at unity.
    Speaker(usize),
    Object {
        gains: Vec<f64>,
        target: Vec<f64>,
        step: Vec<f64>,
        /// Samples left until `gains` reaches `target`.
        remaining: u32,
    },
}

impl Mixdown {
    pub fn new(layout: &Layout) -> Result<Self> {
        Ok(Self {
            room: Room::new(layout)?,
            channels: layout.channels(),
            sources: Vec::new(),
        })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// A source read from input channel `input` and fed to `channel` as it
    /// is. Returns its index.
    pub fn speaker(&mut self, input: usize, channel: usize) -> usize {
        assert!(
            channel < self.channels,
            "channel {channel} is not in the layout"
        );
        self.sources.push(Source {
            input,
            route: Route::Speaker(channel),
        });
        self.sources.len() - 1
    }

    /// An object read from input channel `input`, silent until its first
    /// [`Mixdown::update`]. Returns its index.
    pub fn object(&mut self, input: usize) -> usize {
        self.sources.push(Source {
            input,
            route: Route::Object {
                gains: vec![0.0; self.channels],
                target: vec![0.0; self.channels],
                step: vec![0.0; self.channels],
                remaining: 0,
            },
        });
        self.sources.len() - 1
    }

    /// Move object `source` to `state`: its gains start ramping towards the
    /// room's for the new position, scaled by its gain, and get there
    /// after `state.ramp_samples`. A ramp still running is abandoned where
    /// it stands, which is what a renderer handed a new update does.
    pub fn update(&mut self, source: usize, state: &Keyframe) {
        let Route::Object {
            gains,
            target,
            step,
            remaining,
        } = &mut self.sources[source].route
        else {
            panic!("source {source} is a speaker, which does not move");
        };
        self.room.gains(state.position, target.as_mut_slice());
        for t in target.iter_mut() {
            *t *= state.gain;
        }
        if state.ramp_samples == 0 {
            gains.copy_from_slice(target);
            *remaining = 0;
        } else {
            let length = f64::from(state.ramp_samples);
            for ((s, &g), &t) in step.iter_mut().zip(gains.iter()).zip(target.iter()) {
                *s = (t - g) / length;
            }
            *remaining = state.ramp_samples;
        }
    }

    /// Add `frames` frames of `input` — interleaved, `stride` channels a
    /// frame — into `out`, interleaved in layout order. `out` is added to,
    /// not overwritten, so that a block split at its updates is rendered
    /// span by span into one buffer.
    ///
    /// Where the CPU has AVX2, the loops built for it: a vector takes four
    /// of a frame's channels where the baseline build's takes two. Each
    /// channel is the same product added in the same order — nothing fuses
    /// one into a sum, FMA not being asked for and Rust fusing none by
    /// itself — so the mix is the same to the bit.
    pub fn render(&mut self, input: &[f32], stride: usize, frames: usize, out: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2, the one feature `render_avx2` is
            // built for.
            return unsafe { self.render_avx2(input, stride, frames, out) };
        }
        self.render_baseline(input, stride, frames, out)
    }

    /// [`Self::render`] built for AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn render_avx2(&mut self, input: &[f32], stride: usize, frames: usize, out: &mut [f64]) {
        self.render_in_lanes(input, stride, frames, out)
    }

    /// [`Self::render`] built for the baseline: what every other CPU runs,
    /// and what the AVX2 build is compared with.
    fn render_baseline(&mut self, input: &[f32], stride: usize, frames: usize, out: &mut [f64]) {
        self.render_in_lanes(input, stride, frames, out)
    }

    /// [`Self::render`] itself, inlined into each build of it.
    #[inline(always)]
    fn render_in_lanes(&mut self, input: &[f32], stride: usize, frames: usize, out: &mut [f64]) {
        let channels = self.channels;
        assert!(input.len() >= frames * stride, "the input is short");
        assert!(out.len() >= frames * channels, "the output is short");
        for source in &mut self.sources {
            let sample = |i: usize| f64::from(input[i * stride + source.input]);
            match &mut source.route {
                Route::Speaker(channel) => {
                    for i in 0..frames {
                        out[i * channels + *channel] += sample(i);
                    }
                }
                Route::Object {
                    gains,
                    target,
                    step,
                    remaining,
                } => {
                    let samples = (0..frames).map(sample);
                    match channels {
                        8 => mix_fixed::<8>(samples, out, gains, target, step, remaining),
                        12 => mix_fixed::<12>(samples, out, gains, target, step, remaining),
                        _ => mix_object(samples, out, gains, target, step, remaining),
                    }
                }
            }
        }
    }
}

/// Keep a local copy of one object's gains for the whole span on the
/// two common bed widths. Only the final values need to be written back.
#[inline(always)]
fn mix_fixed<const N: usize>(
    samples: impl ExactSizeIterator<Item = f64>,
    out: &mut [f64],
    gains: &mut [f64],
    target: &[f64],
    step: &[f64],
    remaining: &mut u32,
) {
    let mut current: [f64; N] = (&*gains).try_into().unwrap();
    let steps: [f64; N] = step.try_into().unwrap();
    mix_object(samples, out, &mut current, target, &steps, remaining);
    gains.copy_from_slice(&current);
}

#[inline(always)]
fn mix_object(
    mut samples: impl ExactSizeIterator<Item = f64>,
    out: &mut [f64],
    gains: &mut [f64],
    target: &[f64],
    step: &[f64],
    remaining: &mut u32,
) {
    let channels = gains.len();
    let mut frames = out.chunks_exact_mut(channels);
    let count = (*remaining as usize).min(samples.len());
    for (x, frame) in samples.by_ref().take(count).zip(&mut frames) {
        for j in 0..channels {
            frame[j] += x * gains[j];
            gains[j] += step[j];
        }
    }
    *remaining -= count as u32;
    // Land exactly on the target, independent of accumulated rounding.
    if *remaining == 0 {
        gains.copy_from_slice(target);
    }
    if gains.iter().all(|&x| x == 0.0) {
        return;
    }
    for (x, frame) in samples.zip(frames) {
        for j in 0..channels {
            frame[j] += x * gains[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(position: [f64; 3], ramp_samples: u32) -> Keyframe {
        Keyframe {
            position,
            ramp_samples,
            ..Keyframe::default()
        }
    }

    #[test]
    fn object_spans_match_sample_order_and_leave_the_tail_untouched() {
        for layout in [
            Layout::stereo(),
            Layout::surround_7_1(),
            Layout::surround_7_1_4(),
        ] {
            let mut mixer = Mixdown::new(&layout).unwrap();
            let channels = mixer.channels();
            mixer.speaker(0, 0);
            let id = mixer.object(2);
            mixer.speaker(1, 0);
            let input: Vec<f32> = (0..96).map(|i| (i as f32 - 24.0) / 37.0).collect();
            let mut expected = vec![0.125; 32 * channels];
            let mut got = expected.clone();
            let mut gains = vec![0.0; channels];
            for (position, ramp, scale) in [
                ([0.2, 0.3, 0.5], 0, 0.8),
                ([-0.7, 0.5, 0.0], 47, 0.3),
                ([0.3, -0.5, 0.2], 13, 1.0),
                ([0.0, 0.0, 0.0], 8, 0.0),
            ] {
                let mut key = at(position, ramp);
                key.gain = scale;
                mixer.update(id, &key);
                let Route::Object { target, step, .. } = &mixer.sources[id].route else {
                    unreachable!()
                };
                let (target, step) = (target.clone(), step.clone());
                let mut left = ramp;
                for frames in [0, 1, 7, 15, 2] {
                    for i in 0..frames {
                        let frame = &mut expected[i * channels..(i + 1) * channels];
                        frame[0] += f64::from(input[3 * i]);
                        if left == 0 {
                            gains.copy_from_slice(&target);
                        }
                        if left > 0 || gains.iter().any(|&g| g != 0.0) {
                            for (v, &g) in frame.iter_mut().zip(&gains) {
                                *v += f64::from(input[3 * i + 2]) * g;
                            }
                        }
                        frame[0] += f64::from(input[3 * i + 1]);
                        if left > 0 {
                            for (g, &s) in gains.iter_mut().zip(&step) {
                                *g += s;
                            }
                            left -= 1;
                        }
                    }
                    if left == 0 {
                        gains.copy_from_slice(&target);
                    }
                    mixer.render(&input, 3, frames, &mut got);
                    assert!(
                        got.iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    let Route::Object {
                        gains: actual,
                        remaining,
                        ..
                    } = &mixer.sources[id].route
                    else {
                        unreachable!()
                    };
                    assert_eq!(*remaining, left);
                    assert_eq!(*actual, gains);
                }
            }
        }
    }

    /// The build a CPU is given mixes what the baseline build does, to the
    /// bit, and leaves the same gains behind: objects moving and at rest,
    /// spans that end inside a ramp, on it and past it, on every layout the
    /// cube has a place for — the two whose width has a loop of its own, and
    /// stereo, which has not — and samples a build could round another way:
    /// noughts of both signs and numbers too small to be normal.
    #[test]
    fn the_build_for_the_cpu_mixes_what_the_baseline_does() {
        for layout in [
            Layout::stereo(),
            Layout::surround_7_1(),
            Layout::surround_7_1_4(),
        ] {
            let build = || {
                let mut mixer = Mixdown::new(&layout).unwrap();
                mixer.speaker(0, 1);
                let objects: Vec<_> = (1..6).map(|input| mixer.object(input)).collect();
                (mixer, objects)
            };
            let (mut wide, objects) = build();
            let (mut base, _) = build();
            let channels = wide.channels();
            let stride = 6;
            let input: Vec<f32> = (0..stride * 211)
                .map(|i| match i % 53 {
                    0 => -0.0,
                    1 => 1.0e-42,
                    2 => -3.0e-39,
                    _ => ((i * 331 % 997) as f32 - 498.0) / 613.0,
                })
                .collect();
            let (mut got, mut expected) = (vec![0.0; 211 * channels], vec![0.0; 211 * channels]);
            for (n, frames) in [1, 211, 0, 64, 3, 200, 17, 96].into_iter().enumerate() {
                for (k, &object) in objects.iter().enumerate() {
                    if (n + k) % 3 != 2 {
                        let turn = (n * 5 + k * 3) as f64 / 7.0;
                        let mut key = at([turn.sin(), turn.cos(), (k % 2) as f64 * 0.7], 0);
                        key.ramp_samples = [0, 5, 64, 150, 400][(n + k) % 5];
                        key.gain = [1.0, 0.4, 0.0][(n + 2 * k) % 3];
                        wide.update(object, &key);
                        base.update(object, &key);
                    }
                }
                wide.render(&input, stride, frames, &mut got);
                base.render_baseline(&input, stride, frames, &mut expected);
                assert!(
                    got.iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{channels} channels, span {n}"
                );
                for (a, b) in wide.sources.iter().zip(&base.sources) {
                    if let (
                        Route::Object {
                            gains, remaining, ..
                        },
                        Route::Object {
                            gains: kept,
                            remaining: left,
                            ..
                        },
                    ) = (&a.route, &b.route)
                    {
                        assert_eq!(remaining, left);
                        assert!(
                            gains
                                .iter()
                                .zip(kept)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                        );
                    }
                }
            }
            assert!(got.iter().any(|&x| x != 0.0));
        }
    }

    /// A speaker source is copied, an object on a speaker lands on it alone.
    #[test]
    fn a_speaker_is_copied_and_an_object_on_one_lands_there() {
        let layout = Layout::surround_7_1_4();
        let mut mixdown = Mixdown::new(&layout).unwrap();
        mixdown.speaker(0, 3);
        let object = mixdown.object(1);
        // Front left is at negative X.
        mixdown.update(object, &at([-1.0, 1.0, 0.0], 0));
        let input = [0.5f32, 0.25, -0.5, 0.25];
        let mut out = vec![0.0; 2 * 12];
        mixdown.render(&input, 2, 2, &mut out);
        assert_eq!(out[3], 0.5);
        assert_eq!(out[12 + 3], -0.5);
        let left = layout.index_of("M+030").unwrap();
        assert!((out[left] - 0.25).abs() < 1e-9, "{:?}", &out[..12]);
        let elsewhere: f64 = out[..12]
            .iter()
            .enumerate()
            .filter(|&(c, _)| c != left && c != 3)
            .map(|(_, v)| v.abs())
            .sum();
        assert!(elsewhere < 1e-9, "{:?}", &out[..12]);
    }

    /// A ramp passes through the midpoint halfway and stops on the target,
    /// across spans that split it anywhere.
    #[test]
    fn a_ramp_lands_on_its_target_across_spans() {
        let layout = Layout::surround_7_1_4();
        let left = layout.index_of("M+030").unwrap();
        let right = layout.index_of("M-030").unwrap();
        let mut mixdown = Mixdown::new(&layout).unwrap();
        let object = mixdown.object(0);
        mixdown.update(object, &at([-1.0, 1.0, 0.0], 0));
        mixdown.update(object, &at([1.0, 1.0, 0.0], 100));
        let input = vec![1.0f32; 300];
        let mut out = vec![0.0; 300 * 12];
        // Three spans, the first ending inside the ramp.
        mixdown.render(&input[..37], 1, 37, &mut out[..37 * 12]);
        mixdown.render(&input[37..250], 1, 213, &mut out[37 * 12..250 * 12]);
        mixdown.render(&input[250..], 1, 50, &mut out[250 * 12..]);
        let frame = |i: usize| &out[i * 12..(i + 1) * 12];
        assert!((frame(50)[left] - 0.5).abs() < 1e-9);
        assert!((frame(50)[right] - 0.5).abs() < 1e-9);
        assert_eq!(frame(100)[left], 0.0);
        assert_eq!(frame(100)[right], 1.0);
        assert_eq!(frame(299)[right], 1.0);
    }
}
