//! An object's path through the room, from a master's updates.
//!
//! A master moves an object by updates: be here, this loud, and take this
//! long getting there. Between updates it holds; across a ramp it moves in a
//! straight line through the cube. So an object's path is piecewise linear,
//! and is worked out once from the updates, whatever a writer then does with
//! it — cut a format's position blocks from it, or put the gain it carries
//! on the object's samples.

use hz_render::Keyframe;

/// Where an object is, how loud and how large, at one moment: what an update gives it
/// time to reach. How it is rendered beyond that ([`hz_render::Mode`]) has nothing
/// between two values, and changes as an update says so.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    pub position: [f64; 3],
    pub gain: f64,
    pub spread: f64,
}

impl State {
    /// What an update asks for.
    pub fn of(keyframe: &Keyframe) -> State {
        State {
            position: keyframe.position,
            gain: keyframe.gain,
            spread: keyframe.spread,
        }
    }

    /// An update that asks for this, and is `like` another in everything else.
    pub fn update(self, like: &Keyframe) -> Keyframe {
        Keyframe {
            position: self.position,
            gain: self.gain,
            spread: self.spread,
            ..*like
        }
    }

    pub fn lerp(self, to: State, a: f64) -> State {
        State {
            position: [0, 1, 2].map(|i| self.position[i] + (to.position[i] - self.position[i]) * a),
            gain: self.gain + (to.gain - self.gain) * a,
            spread: self.spread + (to.spread - self.spread) * a,
        }
    }
}

/// A stretch of an object's path: a straight line from `from` at `start` to
/// `to` at `end`, which is a standstill when they agree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    pub start: u64,
    /// `u64::MAX` for the last, which lasts.
    pub end: u64,
    pub from: State,
    pub to: State,
}

impl Segment {
    pub fn at(&self, t: u64) -> State {
        if self.end == u64::MAX || self.from == self.to {
            return self.from;
        }
        let a = (t.saturating_sub(self.start)) as f64 / (self.end - self.start) as f64;
        self.from.lerp(self.to, a.min(1.0))
    }

    pub fn still(&self) -> bool {
        self.from.position == self.to.position
    }
}

/// An object's path through the programme, from the master's updates.
#[derive(Debug, Clone)]
pub struct Path {
    segments: Vec<Segment>,
}

impl Path {
    /// The updates as a path: each one moves the object from wherever it is
    /// when the update arrives — part way along a ramp the update cuts short,
    /// if it does — to where it asks, over the samples it asks for.
    ///
    /// Before its first update it is where and as loud as that update says,
    /// which is what `encode` seeds an element with: a master whose first
    /// update comes a few samples in still has audio before it, and a path
    /// that was silent until then dropped those samples from every object —
    /// near-silence on the masters seen, 171 samples of it, but not the
    /// master's.
    pub fn new(keyframes: &[Keyframe]) -> Self {
        let mut keyframes = keyframes.to_vec();
        keyframes.sort_by_key(|k| k.sample_pos);
        let mut from = State::of(&start(&keyframes));
        let mut to = from;
        let (mut ramp_start, mut ramp_end) = (0u64, 0u64);
        let mut last = 0u64;
        let mut segments = Vec::new();
        let value = |from: State, to: State, start: u64, end: u64, t: u64| {
            if t >= end || end == start {
                to
            } else {
                from.lerp(to, (t - start) as f64 / (end - start) as f64)
            }
        };
        let close = |segments: &mut Vec<Segment>,
                     from: State,
                     to: State,
                     start: u64,
                     end: u64,
                     last: u64,
                     t: u64| {
            // The ramp's share of [last, t), then the hold after it.
            if end > last {
                let stop = end.min(t);
                if stop > last {
                    segments.push(Segment {
                        start: last,
                        end: stop,
                        from: value(from, to, start, end, last),
                        to: value(from, to, start, end, stop),
                    });
                }
            }
            let hold = end.max(last);
            if t > hold {
                let at = value(from, to, start, end, hold);
                segments.push(Segment {
                    start: hold,
                    end: t,
                    from: at,
                    to: at,
                });
            }
        };
        for keyframe in &keyframes {
            let t = keyframe.sample_pos;
            close(&mut segments, from, to, ramp_start, ramp_end, last, t);
            let now = value(from, to, ramp_start, ramp_end, t);
            let target = State::of(keyframe);
            from = if keyframe.ramp_samples == 0 {
                target
            } else {
                now
            };
            to = target;
            ramp_start = t;
            // An update can be stated for any sample, up to the last there is.
            ramp_end = t.saturating_add(u64::from(keyframe.ramp_samples));
            last = last.max(t);
        }
        close(
            &mut segments,
            from,
            to,
            ramp_start,
            ramp_end,
            last,
            ramp_end.max(last),
        );
        segments.push(Segment {
            start: ramp_end.max(last),
            end: u64::MAX,
            from: to,
            to,
        });
        segments.retain(|s| s.end > s.start);
        Self { segments }
    }

    /// Every stretch of it, in order and end to end; the last one lasts.
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// The segment holding sample `t`, searched from `hint` onwards: the
    /// callers walk forwards, or go back and walk on from there.
    pub fn segment(&self, t: u64, hint: &mut usize) -> &Segment {
        if self.segments[*hint].start > t {
            *hint = self.segments.partition_point(|s| s.end <= t);
        }
        while self.segments[*hint].end <= t {
            *hint += 1;
        }
        &self.segments[*hint]
    }

    /// Where the object starts.
    pub fn origin(&self) -> [f64; 3] {
        self.segments[0].from.position
    }

    /// The gain at sample `t`.
    pub fn gain(&self, t: u64, hint: &mut usize) -> f64 {
        self.segment(t, hint).at(t).gain
    }
}

/// The gains of the objects of a programme that do not keep the one they start
/// with, a sample at a time. A mix takes one gain a block, and an object is seldom
/// silenced, or as loud as it gets, where a block ends: these have theirs on their
/// samples instead, whether they move or not.
#[derive(Debug, Clone, Default)]
pub struct Gains(Vec<Option<(Path, usize)>>);

/// A part of a block over which a gain goes in a straight line, from `from` at
/// sample `first` of the block to `to`, `frames` samples later.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fade {
    pub first: usize,
    pub frames: usize,
    pub from: f64,
    pub to: f64,
}

impl Fade {
    /// The gain at sample `n` of the block, one of this part's.
    pub fn at(&self, n: usize) -> f64 {
        self.from + (self.to - self.from) * (n - self.first) as f64 / self.frames as f64
    }
}

impl Gains {
    /// By the number of each object, from its updates as the master has them:
    /// before they are restated for whoever writes them. `None` for what is no
    /// object. The programme is over at `end`: what is said of a gain after it is
    /// not heard.
    pub fn new<'a>(objects: impl IntoIterator<Item = Option<&'a [Keyframe]>>, end: u64) -> Self {
        let changing = |keyframes| {
            let path = Path::new(keyframes);
            let first = path.segments[0].from.gain;
            let changes = |s: &Segment| s.from.gain != first || s.to.gain != first;
            let mut heard = path.segments.iter().take_while(|s| s.start < end);
            heard.any(changes).then_some((path, 0))
        };
        Self(objects.into_iter().map(|o| changing(o?)).collect())
    }

    /// The gain of object `index` over the `frames` samples from `at`, in the
    /// straight lines it goes in: what [`Gains::of`] says of each, to write down.
    pub fn fades(
        &self,
        index: usize,
        at: u64,
        frames: usize,
    ) -> Option<impl Iterator<Item = Fade> + '_> {
        let (path, _) = self.0.get(index)?.as_ref()?;
        let end = at + frames as u64;
        let first = path.segments.partition_point(|s| s.end <= at);
        let within = path.segments[first..].iter();
        let within = within.take_while(move |s| s.start < end);
        let fade = move |s: &Segment| {
            let (start, stop) = (s.start.max(at), s.end.min(end));
            Fade {
                first: (start - at) as usize,
                frames: (stop - start) as usize,
                from: s.at(start).gain,
                to: s.at(stop).gain,
            }
        };
        Some(within.map(fade))
    }

    /// Whether no object has its gain here.
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(Option::is_none)
    }

    /// The gain of object `index` so many samples after `at`.
    pub fn of(&mut self, index: usize, at: u64) -> Option<impl FnMut(usize) -> f64 + '_> {
        let (path, hint) = self.0.get_mut(index)?.as_mut()?;
        Some(move |n| path.gain(at + n as u64, hint))
    }
}

/// What an object is before its first update, `keyframes` in order: what that
/// update says. Without one it is silent, and in front for want of a place:
/// nobody has said where it would be heard.
pub fn start(keyframes: &[Keyframe]) -> Keyframe {
    keyframes.first().copied().unwrap_or(Keyframe {
        gain: 0.0,
        ..Keyframe::default()
    })
}

/// Move `state` to the latest of `keyframes` in force at sample `at`,
/// walking on from `next`: the update a writer places an element on — its
/// target, not part way along its ramp. Returns whether any update was
/// taken, which is what decides that something moved.
///
/// The callers walk forwards, so this is one comparison an element once
/// nothing is due.
pub fn advance(keyframes: &[Keyframe], next: &mut usize, state: &mut Keyframe, at: u64) -> bool {
    let mut moved = false;
    while let Some(keyframe) = keyframes.get(*next) {
        if keyframe.sample_pos > at {
            break;
        }
        *state = *keyframe;
        *next += 1;
        moved = true;
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keyframe(sample_pos: u64, x: f64, gain: f64, ramp_samples: u32) -> Keyframe {
        Keyframe {
            sample_pos,
            position: [x, 1.0, 0.0],
            gain,
            ramp_samples,
            ..Keyframe::default()
        }
    }

    fn x_at(path: &Path, t: u64) -> f64 {
        path.segment(t, &mut 0).at(t).position[0]
    }

    /// An update can be stated for any sample, and its ramp is then cut at the
    /// last one there is.
    #[test]
    fn a_ramp_that_runs_past_the_last_sample_moves_nothing_before_it() {
        for at in [u64::MAX - 100, u64::MAX] {
            let path = Path::new(&[keyframe(0, -1.0, 1.0, 0), keyframe(at, 1.0, 1.0, 4800)]);
            assert_eq!(x_at(&path, 1000), -1.0);
            assert_eq!(x_at(&path, at - 1), -1.0);
        }
    }

    /// The update in force is the latest one due, and nothing moves until
    /// the next is.
    #[test]
    fn the_update_in_force_is_the_latest_due() {
        let keyframes = [keyframe(0, -1.0, 1.0, 0), keyframe(100, 1.0, 1.0, 0)];
        let (mut next, mut state) = (0, Keyframe::default());
        assert!(advance(&keyframes, &mut next, &mut state, 99));
        assert_eq!(state, keyframes[0]);
        assert!(!advance(&keyframes, &mut next, &mut state, 99));
        assert!(advance(&keyframes, &mut next, &mut state, 1000));
        assert_eq!((next, state), (2, keyframes[1]));
    }

    /// Holds, ramps, a ramp cut short by the next update, and a jump.
    #[test]
    fn a_path_follows_the_updates() {
        let path = Path::new(&[
            keyframe(0, -1.0, 1.0, 0),
            keyframe(100, 1.0, 1.0, 200),
            // Cuts the ramp at its midpoint, x = 0, and heads back.
            keyframe(200, -1.0, 0.5, 100),
            keyframe(400, 0.5, 1.0, 0),
        ]);
        assert_eq!(x_at(&path, 50), -1.0);
        assert!((x_at(&path, 150) + 0.5).abs() < 1e-12);
        assert!(x_at(&path, 200).abs() < 1e-12);
        assert!((x_at(&path, 250) + 0.5).abs() < 1e-12);
        assert_eq!(x_at(&path, 300), -1.0);
        assert_eq!(x_at(&path, 399), -1.0);
        assert_eq!(x_at(&path, 400), 0.5);
        assert_eq!(x_at(&path, 1_000_000), 0.5);
        let gain = |t| path.segment(t, &mut 0).at(t).gain;
        assert!((gain(250) - 0.75).abs() < 1e-12);
    }

    /// Only what changes is on the samples, and what is written down of it is what
    /// is on them.
    #[test]
    fn the_gains_that_change_are_on_the_samples() {
        let fading = [
            keyframe(0, 0.0, 0.0, 0),
            keyframe(1000, 0.0, 1.0, 0),
            keyframe(3000, 0.0, 0.25, 700),
        ];
        let still = [keyframe(0, 0.0, 0.5, 0), keyframe(1000, 1.0, 0.5, 700)];
        let mut gains = Gains::new([None, Some(&still[..]), Some(&fading[..])], 5120);
        assert!(gains.of(0, 0).is_none() && gains.of(1, 0).is_none());
        assert!(gains.fades(1, 0, 1280).is_none());
        let path = Path::new(&fading);
        for at in (0..5120).step_by(1280) {
            let fades: Vec<Fade> = gains.fades(2, at, 1280).unwrap().collect();
            assert_eq!(fades.iter().map(|f| f.frames).sum::<usize>(), 1280);
            let mut gain = gains.of(2, at).unwrap();
            for n in 0..1280 {
                let written = fades.iter().rfind(|f| f.first <= n).unwrap().at(n);
                let wanted = path.gain(at + n as u64, &mut 0);
                assert_eq!(gain(n), wanted);
                assert!((written - wanted).abs() < 1e-12, "{at} + {n}");
            }
        }
        // Nothing of it is heard before the programme is over.
        assert!(Gains::new([Some(&fading[..])], 1000).is_empty());
        assert!(!Gains::new([Some(&fading[..])], 1001).is_empty());
        assert_eq!(gains.of(2, 0).unwrap()(999), 0.0);
        assert_eq!(gains.of(2, 0).unwrap()(1000), 1.0);
    }

    /// Before its first update an object is where and as loud as that update
    /// says — its audio from the first sample, as `encode` carries it — and
    /// a ramp the first update asks for has nothing to ramp from.
    #[test]
    fn an_object_plays_from_the_first_sample() {
        let path = Path::new(&[keyframe(171, 0.3, 0.5, 0)]);
        assert_eq!(path.segment(0, &mut 0).at(0).gain, 0.5);
        assert_eq!(path.segment(171, &mut 0).at(171).gain, 0.5);
        assert_eq!(path.origin(), [0.3, 1.0, 0.0]);
        let ramped = Path::new(&[keyframe(171, 0.3, 0.5, 1000)]);
        assert_eq!(ramped.segment(500, &mut 0).at(500).gain, 0.5);
    }
}
