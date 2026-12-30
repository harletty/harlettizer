//! Where a programme's elements are, as the object metadata of AC-4 frames.
//!
//! A frame takes up to seven updates, and every object has a say in each: they
//! share the sample it starts at and how long it takes. The starts of a frame
//! are a multiple of 32 samples apart. A master moves each object at samples of
//! its own, so [`Moves`] cuts time wherever any object starts, stops, jumps or
//! changes how it renders, and has every object ramp from cut to cut in a
//! straight line, which is what it does in the master.
//!
//! What does not fit moves in time, never in place. A frame whose cuts are not
//! a multiple of 32 apart has them on the nearest that are; one with more than
//! seven, counting one for what may move on after a jump, has some joined, those
//! that take the objects the least far.
//! [`Moves::latest`] is the furthest any was taken.

use hz_ac4::oamd::{Level, MAX_RAMP, MAX_UPDATES, Object, Update, Zones};
use hz_ac4::{FRAME_LENGTH, METADATA_LEAD};
use hz_programme::path::{self, Path};
use hz_render::{Keyframe, Mode};

const FRAME: u64 = FRAME_LENGTH as u64;

/// The starts of a frame's updates are this far apart, or a multiple.
const GRID: u32 = 32;

/// An object at a place of the master's room, rendering by `mode`.
///
/// Zones without a snap are left out: decoders do not agree on their flags, and
/// one loses the rest of the frame (docs/ac4-notes.md). So is the screen
/// factor, which the encoder does not write.
pub fn object(position: [f64; 3], mode: Mode, size: f64, priority: f64) -> Object {
    let [x, y, z] = position;
    Object {
        level: Level {
            gain_db: 0.0,
            priority,
        },
        position: [
            (0.5 + 0.5 * x).clamp(0.0, 1.0),
            (0.5 - 0.5 * y).clamp(0.0, 1.0),
            z.clamp(-1.0, 1.0),
        ],
        size: [size; 3],
        snap: mode.snap,
        elevation: mode.elevation,
        zones: zones(carried(mode)),
    }
}

fn zones(mode: Mode) -> Zones {
    match mode.zones {
        1 => Zones::NoBack,
        2 => Zones::NoSide,
        3 => Zones::CentreAndBack,
        4 => Zones::Screen,
        5 => Zones::Surround,
        _ => Zones::All,
    }
}

/// What of a mode [`object`] says: two that differ in the rest are one.
pub fn carried(mode: Mode) -> Mode {
    let said = mode.snap && zones(mode) != Zones::All;
    Mode {
        zones: if said { mode.zones } else { 0 },
        screen: None,
        ..mode
    }
}

/// Whether an event is over before the last sample there is a number for, on the
/// clock of the metadata, which is [`METADATA_LEAD`] ahead.
pub fn in_time(keyframe: &Keyframe) -> bool {
    keyframe
        .sample_pos
        .checked_add(u64::from(keyframe.ramp_samples))
        .and_then(|end| end.checked_add(u64::from(METADATA_LEAD)))
        .is_some()
}

/// The same place, but for the rounding of what is worked out twice.
fn same(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-9)
}

fn unchanged(a: &Object, b: &Object) -> bool {
    same(a.position, b.position)
        && Object {
            position: b.position,
            ..*a
        } == *b
}

/// An element walked from cut to cut.
struct Walk {
    path: Path,
    /// Where the walk is just before a cut, and from it on.
    before: usize,
    after: usize,
    keyframes: Vec<Keyframe>,
    next: usize,
    state: Keyframe,
}

/// Moments of one frame at which something changes, taken as one.
#[derive(Clone, Debug)]
struct Cut {
    /// The sample of the frame its update is at.
    at: u32,
    /// The first and the last sample it stands for.
    span: (u32, u32),
    /// Where every object has got to, and what it is from here on.
    before: Vec<[f64; 3]>,
    after: Vec<Object>,
    /// Whether an object is not where it had got to.
    jump: bool,
}

impl Cut {
    /// This and the next one, as one.
    fn join(&mut self, next: Cut) {
        if next.jump && !self.jump {
            self.at = next.at;
        }
        self.span.1 = next.span.1;
        self.after = next.after;
        // What was on its way between the two is there at once.
        self.jump |= next.jump || self.displaced();
    }

    /// Whether an object is further from where it had got to than half the step
    /// its position is coded in.
    fn displaced(&self) -> bool {
        self.before.iter().zip(&self.after).any(|(before, after)| {
            let far = |i: usize| (before[i] - after.position[i]).abs();
            far(0) > 0.5 / 62.0 || far(1) > 0.5 / 62.0 || far(2) > 0.5 / 15.0
        })
    }

    fn moved(&self) -> u32 {
        self.at
            .abs_diff(self.span.0)
            .max(self.at.abs_diff(self.span.1))
    }
}

/// The updates of objects that follow a master's, frame by frame.
pub struct Moves {
    walks: Vec<Walk>,
    lfe: bool,
    /// Every sample of the master at which something changes, in order.
    changes: Vec<u64>,
    next_change: usize,
    /// The cuts of the next frame to be written, and how many frames were
    /// cut.
    ahead: Vec<Cut>,
    cut: u64,
    /// The last cut made, and its frame.
    last: Option<(u64, Cut)>,
    /// What the last update written said.
    said: Vec<Object>,
    /// How far from its sample of the master any change was taken, in samples.
    pub latest: u32,
}

impl Moves {
    /// For elements with these updates of the master, at least one each: the
    /// ones they are given in the stream's order.
    pub fn new(elements: Vec<Vec<Keyframe>>, lfe: bool) -> Self {
        let mut changes = Vec::new();
        let walks: Vec<Walk> = elements
            .into_iter()
            .map(|mut keyframes| {
                keyframes.sort_by_key(|k| k.sample_pos);
                changes_of(&keyframes, &mut changes);
                Walk {
                    path: Path::new(&keyframes),
                    before: 0,
                    after: 0,
                    next: 0,
                    state: keyframes.first().copied().unwrap_or_default(),
                    keyframes,
                }
            })
            .collect();
        changes.sort_unstable();
        changes.dedup();
        let mut moves = Self {
            walks,
            lfe,
            changes,
            next_change: 0,
            ahead: Vec::new(),
            cut: 0,
            last: None,
            said: Vec::new(),
            latest: 0,
        };
        moves.ahead = moves.cuts(true);
        moves
    }

    /// What is at sample `at` of a frame, which stands for the samples `span`.
    /// Called forwards only.
    fn look(&mut self, frame: u64, at: u32, span: (u32, u32)) -> Cut {
        let time = |sample: u32| {
            (frame * FRAME + u64::from(sample)).saturating_sub(u64::from(METADATA_LEAD))
        };
        let (first, last) = (time(span.0), time(span.1));
        let mut cut = Cut {
            at,
            span,
            before: Vec::with_capacity(self.walks.len()),
            after: Vec::with_capacity(self.walks.len()),
            jump: false,
        };
        for walk in &mut self.walks {
            let point = |position, state: &Keyframe| {
                object(position, state.mode, state.spread, state.importance)
            };
            // The end of the stretch that holds the sample before.
            let segment = walk.path.segment(first.saturating_sub(1), &mut walk.before);
            let before = point(segment.at(first).position, &walk.state).position;
            path::advance(&walk.keyframes, &mut walk.next, &mut walk.state, last);
            let segment = walk.path.segment(last, &mut walk.after);
            let after = point(segment.at(last).position, &walk.state);
            cut.jump |= !same(before, after.position);
            cut.before.push(before);
            cut.after.push(after);
        }
        cut
    }

    /// The cuts of the next frame. In one that is independent there is at
    /// least one.
    fn cuts(&mut self, independent: bool) -> Vec<Cut> {
        let frame = self.cut;
        self.cut += 1;
        let start = frame * FRAME;
        let mut samples = Vec::new();
        while let Some(&change) = self.changes.get(self.next_change) {
            let sample = change + u64::from(METADATA_LEAD);
            if sample >= start + FRAME {
                break;
            }
            samples.push((sample - start) as u32);
            self.next_change += 1;
        }
        let offset = match samples.first() {
            Some(_) => remainder(&samples),
            None => self.last.as_ref().map_or(0, |(_, cut)| cut.at % GRID),
        };

        let mut cuts: Vec<Cut> = Vec::new();
        if frame == 0 {
            // Before the programme, with nothing to ramp from.
            let mut first = self.look(0, offset, (0, 0));
            (first.jump, first.span) = (true, (offset, offset));
            cuts.push(first);
        }
        for &sample in &samples {
            let cut = self.look(frame, nearest(sample, offset), (sample, sample));
            match cuts.last_mut() {
                Some(last) if last.at == cut.at => last.join(cut),
                _ => cuts.push(cut),
            }
        }
        if let Some((of, last)) = self.last.take() {
            let since = (frame - of) as u32 * FRAME_LENGTH;
            if let Some(first) = cuts.first() {
                // The first sample this frame can name is further from the last
                // cut than a ramp lasts. That cut is then the only one of its
                // frame, being before a step into it, so there is room for one
                // a step later. After a jump, the move starts there as it is.
                if since == FRAME_LENGTH && offset > last.at && !last.jump && !still(&last, first) {
                    let way = f64::from(GRID) / f64::from(since + first.at - last.at);
                    let cut = on_the_way(&last, first, way, last.at + GRID);
                    self.ahead.push(cut);
                }
            }
            // A jump with no room left in its frame for the move after it, which
            // then starts here.
            let waiting = last.jump && since == FRAME_LENGTH && last.at + GRID >= FRAME_LENGTH;
            match cuts.first() {
                Some(first) => {
                    // As far after the last cut as a ramp lasts.
                    let furthest = last.at.saturating_sub(offset) / GRID * GRID + offset;
                    let at = if waiting { offset } else { furthest };
                    let needed = waiting || since + first.at > last.at + MAX_RAMP;
                    if needed && first.at > at && !still(&last, first) {
                        let way =
                            f64::from(since + at - last.at) / f64::from(since + first.at - last.at);
                        let cut = on_the_way(&last, first, way, at);
                        cuts.insert(0, cut);
                    }
                }
                None => {
                    let at = if waiting {
                        last.at + GRID - FRAME_LENGTH
                    } else {
                        last.at
                    };
                    let cut = self.look(frame, at, (at, at));
                    if independent || !still(&last, &cut) {
                        cuts.push(cut);
                    }
                }
            }
            self.last = Some((of, last));
        }
        while cuts.len() + moves_after_jumps(&cuts) > MAX_UPDATES {
            let least = (1..cuts.len())
                .min_by(|&a, &b| {
                    let harm = |i: usize| harm(&cuts[i - 1], &cuts[i]);
                    harm(a).total_cmp(&harm(b))
                })
                .expect("more than one");
            let next = cuts.remove(least);
            cuts[least - 1].join(next);
        }
        if let Some(last) = cuts.last() {
            self.last = Some((frame, last.clone()));
        }
        cuts
    }

    /// The updates of the next frame, given whether it is independent and
    /// whether the one after it is.
    pub fn frame(&mut self, independent: bool, next_independent: bool) -> Vec<Update> {
        let ahead = self.cuts(next_independent);
        let cuts = std::mem::replace(&mut self.ahead, ahead);
        let mut updates: Vec<Update> = Vec::with_capacity(cuts.len());
        let lfe = self.lfe;
        let said = &mut self.said;
        let mut say = |at: u32, ramp: u32, cut: &Cut, to: &[[f64; 3]]| {
            let objects: Vec<Object> = cut
                .after
                .iter()
                .zip(to)
                .map(|(object, &position)| Object {
                    position,
                    ..*object
                })
                .collect();
            let needed = independent && updates.is_empty();
            if !needed
                && said.len() == objects.len()
                && said.iter().zip(&objects).all(|(a, b)| unchanged(a, b))
            {
                return;
            }
            said.clone_from(&objects);
            updates.push(Update {
                at,
                ramp,
                lfe: lfe.then(Level::default),
                objects,
            });
        };
        // Updates there is room for beside one a cut.
        let mut spare = MAX_UPDATES - cuts.len();
        let mut latest = self.latest;
        for (index, cut) in cuts.iter().enumerate() {
            let next = match cuts.get(index + 1) {
                Some(next) => Some((next, next.at)),
                None => self
                    .ahead
                    .first()
                    .map(|next| (next, next.at + FRAME_LENGTH)),
            };
            latest = latest.max(cut.moved());
            match next.filter(|(next, _)| !still(cut, next)) {
                None => {
                    let here: Vec<_> = cut.after.iter().map(|o| o.position).collect();
                    say(cut.at, 0, cut, &here);
                }
                Some((next, then)) if !cut.jump => {
                    let (ramp, off) = ramp(cut.at, next, then);
                    latest = latest.max(off);
                    say(cut.at, ramp, cut, &next.before);
                }
                // An object jumps and one moves on from here, at once or
                // another: the jump first, and the move a step later.
                Some((next, then))
                    if spare > 0 && then > cut.at + GRID && cut.at + GRID < FRAME_LENGTH =>
                {
                    spare -= 1;
                    let (ramp, off) = ramp(cut.at + GRID, next, then);
                    latest = latest.max(cut.moved() + GRID).max(off);
                    let here: Vec<_> = cut.after.iter().map(|o| o.position).collect();
                    say(cut.at, 0, cut, &here);
                    say(cut.at + GRID, ramp, cut, &next.before);
                }
                // No room for both, or no time: everything jumps to where it
                // is going.
                Some((next, then)) => {
                    latest = latest.max(cut.moved() + then - cut.at);
                    say(cut.at, 0, cut, &next.before);
                }
            }
        }
        self.latest = latest;
        updates
    }
}

/// How long the ramp from sample `from` to the cut `next`, at `then`, lasts;
/// and, where that is less than all the way, how far from its time it ends.
fn ramp(from: u32, next: &Cut, then: u32) -> (u32, u32) {
    if then - from <= MAX_RAMP {
        return (then - from, 0);
    }
    let due = then - next.at + next.span.0;
    (MAX_RAMP, due.abs_diff(from + MAX_RAMP))
}

/// The cuts that may take two updates: a jump, then the move that goes on from
/// it. What the last one goes on to is not known yet.
fn moves_after_jumps(cuts: &[Cut]) -> usize {
    let on = cuts
        .windows(2)
        .filter(|w| w[0].jump && !still(&w[0], &w[1]));
    on.count() + usize::from(cuts.last().is_some_and(|cut| cut.jump))
}

/// What joining two cuts costs: how far the object that changes most gets over the
/// two, in place or size, there and back too, for all the samples they stand for,
/// those of cuts joined before included. What that keeps off its path for over
/// half a frame is joined last.
fn harm(cut: &Cut, next: &Cut) -> f64 {
    let places = (0..cut.before.len()).flat_map(|object| {
        let was = [cut.before[object], cut.after[object].position];
        let goes_on = [next.before[object], next.after[object].position];
        [0, 1, 2].map(|axis| {
            let along = was.iter().chain(&goes_on).map(|place| place[axis]);
            along.clone().fold(f64::MIN, f64::max) - along.fold(f64::MAX, f64::min)
        })
    });
    let sizes = cut
        .after
        .iter()
        .zip(&next.after)
        .flat_map(|(a, b)| a.size.iter().zip(b.size).map(|(a, b)| (a - b).abs()));
    let far = places.chain(sizes).fold(0.0, f64::max);
    let long = next.span.1 - cut.span.0;
    let told = far > 1e-3 && long > FRAME_LENGTH / 2;
    // Among those where nothing changes, the closest.
    (far + 1e-6) * f64::from(long + 1) * if told { 1e6 } else { 1.0 }
}

/// Whether nothing moves from one cut to the next.
fn still(from: &Cut, to: &Cut) -> bool {
    from.after
        .iter()
        .zip(&to.before)
        .all(|(from, &to)| same(from.position, to))
}

/// A cut at `at`, `way` of the way along the straight line from one to the
/// other.
fn on_the_way(from: &Cut, to: &Cut, way: f64, at: u32) -> Cut {
    let after: Vec<Object> = from
        .after
        .iter()
        .zip(&to.before)
        .map(|(object, to)| Object {
            position: [0, 1, 2].map(|i| {
                let start = object.position[i];
                start + (to[i] - start) * way
            }),
            ..*object
        })
        .collect();
    Cut {
        at,
        span: (at, at),
        before: after.iter().map(|o| o.position).collect(),
        after,
        jump: false,
    }
}

/// The samples at which an element moves otherwise than before, or renders
/// otherwise. An update that says again what holds is none, nor is one that
/// changes only the gain, which is on the samples.
fn changes_of(keyframes: &[Keyframe], changes: &mut Vec<u64>) {
    let Some(mut held) = keyframes.first().copied() else {
        return;
    };
    let mut arrived = held.sample_pos;
    for (index, keyframe) in keyframes.iter().enumerate().skip(1) {
        let at = keyframe.sample_pos;
        let again = Keyframe {
            sample_pos: held.sample_pos,
            gain: held.gain,
            ramp_samples: held.ramp_samples,
            ..*keyframe
        } == held;
        if !(again && arrived <= at) {
            changes.push(at);
            arrived = at + u64::from(keyframe.ramp_samples);
            let next = keyframes.get(index + 1).map_or(u64::MAX, |k| k.sample_pos);
            if arrived > at && arrived <= next {
                changes.push(arrived);
            }
        }
        held = *keyframe;
    }
}

/// The sample nearest to one, of those of a frame at this remainder.
fn nearest(sample: u32, offset: u32) -> u32 {
    let steps = (f64::from(sample) - f64::from(offset)) / f64::from(GRID);
    let most = (FRAME_LENGTH - 1 - offset) / GRID;
    offset + GRID * (steps.round().max(0.0) as u32).min(most)
}

/// The remainder modulo [`GRID`] that takes the furthest of these samples the
/// least far, their own if they have one.
fn remainder(samples: &[u32]) -> u32 {
    (0..GRID)
        .min_by_key(|&offset| {
            let far = |&s: &u32| nearest(s, offset).abs_diff(s);
            samples.iter().map(far).max()
        })
        .expect("a remainder")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keyframe(at: u64, ramp: u32, x: f64) -> Keyframe {
        Keyframe {
            sample_pos: at,
            ramp_samples: ramp,
            position: [x, 0.0, 0.0],
            ..Keyframe::default()
        }
    }

    /// The updates of `frames` frames, every 24th independent, held to what any
    /// frame takes, with the sample of the master each acts from.
    fn updates(elements: &[Vec<Keyframe>], frames: u64) -> (Vec<(i64, Update)>, u32) {
        let mut moves = Moves::new(elements.to_vec(), true);
        let mut all = Vec::new();
        for frame in 0..frames {
            let independent = frame.is_multiple_of(24);
            let updates = moves.frame(independent, (frame + 1).is_multiple_of(24));
            assert!(updates.len() <= MAX_UPDATES);
            assert!(!independent || !updates.is_empty(), "a place to start at");
            for pair in updates.windows(2) {
                assert!(pair[0].at < pair[1].at, "in order");
                assert_eq!(pair[0].at % GRID, pair[1].at % GRID, "one remainder");
            }
            for update in updates {
                assert!(update.at < FRAME_LENGTH && update.ramp <= MAX_RAMP);
                assert_eq!(update.objects.len(), elements.len());
                let at = (frame * FRAME + u64::from(update.at)) as i64 - i64::from(METADATA_LEAD);
                all.push((at, update));
            }
        }
        (all, moves.latest)
    }

    /// Where a decoder has object `index` at a sample: each update ramps from
    /// where the object is to where it says.
    fn heard(updates: &[(i64, Update)], index: usize, time: i64) -> f64 {
        let mut x = updates[0].1.objects[index].position[0];
        for (n, (at, update)) in updates.iter().enumerate() {
            if *at > time {
                break;
            }
            let end = updates.get(n + 1).map_or(time, |next| next.0.min(time));
            let way = match update.ramp {
                0 => 1.0,
                ramp => ((end - at) as f64 / f64::from(ramp)).min(1.0),
            };
            x += (update.objects[index].position[0] - x) * way;
        }
        2.0 * x - 1.0
    }

    #[test]
    fn a_ramp_is_followed_to_the_sample() {
        // Longer than an update lasts, and from and to the middle of a frame.
        let master = vec![vec![keyframe(0, 0, -1.0), keyframe(3000, 10_000, 1.0)]];
        let (updates, latest) = updates(&master, 10);
        for time in (0..18_000).step_by(50) {
            let there = ((time - 3000) as f64 / 10_000.0).clamp(0.0, 1.0) * 2.0 - 1.0;
            let off = (heard(&updates, 0, time) - there).abs();
            // The end is on another remainder than the start, by 16 at most.
            assert!(off <= 2.0 * 16.0 / 10_000.0, "{off} at {time}");
        }
        assert!(latest <= GRID / 2);
    }

    /// From every place in a frame to every other, the next frames' too: no
    /// further from the master's path than its ends are from their samples.
    #[test]
    fn a_ramp_takes_as_long_as_the_masters_wherever_it_starts() {
        // The first starts at sample 0 of a frame, and ends at 31 of the next.
        let sweep = (0..FRAME).step_by(31).flat_map(|n| {
            let lengths = (64..5000).step_by(97).map(move |length| (1023 + n, length));
            lengths.chain(
                (2040..2090)
                    .step_by(3)
                    .map(move |length| (1023 + n, length)),
            )
        });
        for (start, length) in [(1023, 2079)].into_iter().chain(sweep) {
            let master = vec![vec![keyframe(0, 0, -1.0), keyframe(start, length, 1.0)]];
            let (updates, latest) = updates(&master, 6);
            let (from, over) = (start as i64, f64::from(length));
            let one_frame = (start + 1025) / FRAME == (start + 1025 + u64::from(length)) / FRAME;
            assert!(
                latest <= if one_frame { GRID / 2 } else { 0 },
                "{start}, {length}: {latest}"
            );
            for time in (from - 40..from + i64::from(length) + 40).step_by(13) {
                let there = ((time - from) as f64 / over).clamp(0.0, 1.0) * 2.0 - 1.0;
                let off = (heard(&updates, 0, time) - there).abs();
                let most = 2.0 * f64::from(latest) / over + 1e-9;
                assert!(off <= most, "{off} at {time}: {start}, {length}");
            }
        }
    }

    #[test]
    fn a_ramp_cut_short_is_told_by_how_much() {
        let master = vec![vec![keyframe(0, 0, 0.0)]];
        let cut = Moves::new(master, false).look(0, 31, (30, 40));
        assert_eq!(ramp(0, &cut, 31 + FRAME_LENGTH), (MAX_RAMP, 30));
        assert_eq!(ramp(31, &cut, 31 + FRAME_LENGTH), (MAX_RAMP, 0));
    }

    #[test]
    fn a_jump_is_at_its_sample_and_nothing_goes_there_before() {
        let master = vec![vec![keyframe(0, 0, -1.0), keyframe(5001, 0, 1.0)]];
        let (updates, latest) = updates(&master, 6);
        assert_eq!(heard(&updates, 0, 5000), -1.0);
        assert_eq!(heard(&updates, 0, 5001), 1.0);
        assert_eq!(latest, 0);
    }

    /// Both ends of a short ramp are one cut, wherever the other object's are.
    #[test]
    fn a_ramp_shorter_than_a_step_is_over_at_once() {
        for ramp in [1, 8, 16, 31] {
            let master = vec![
                vec![keyframe(0, 0, -1.0), keyframe(5000, ramp, 1.0)],
                vec![keyframe(0, 0, -1.0), keyframe(2000, 20_000, 1.0)],
            ];
            let (updates, latest) = updates(&master, 14);
            assert_eq!(heard(&updates, 0, 5000 - 33), -1.0);
            assert!(heard(&updates, 0, 5000 + 64) > 0.98, "a ramp of {ramp}");
            assert!((1..=2 * GRID).contains(&latest), "{latest}");
        }
    }

    /// One jumps while the other moves, at every place in a frame: the last
    /// ones leave no room there for the move that goes on.
    #[test]
    fn a_jump_does_not_disturb_what_moves() {
        for at in (6000..6000 + FRAME).step_by(7) {
            let master = vec![
                vec![keyframe(0, 0, -1.0), keyframe(at, 0, 1.0)],
                vec![keyframe(0, 0, -1.0), keyframe(4000, 6000, 1.0)],
            ];
            let (updates, _) = updates(&master, 8);
            for time in (0..12_000).step_by(40) {
                let there = ((time - 4000) as f64 / 6000.0).clamp(0.0, 1.0) * 2.0 - 1.0;
                let off = (heard(&updates, 1, time) - there).abs();
                // Held for a step, and up to half a one from its time.
                assert!(off <= 2.0 * 64.0 / 6000.0, "{off} at {time}, jump at {at}");
            }
            assert_eq!(heard(&updates, 0, at as i64 - 33), -1.0);
            assert_eq!(heard(&updates, 0, at as i64 + 32), 1.0);
        }
    }

    #[test]
    fn a_frame_with_too_many_moves_joins_the_least_of_them() {
        // Eight objects that barely move, and one jump across the room.
        let mut master: Vec<Vec<Keyframe>> = (0..8u64)
            .map(|n| {
                let moves = (0..6).map(|k| keyframe(3100 + 251 * n + 7 * k, 0, 0.001 * k as f64));
                [keyframe(0, 0, 0.0)].into_iter().chain(moves).collect()
            })
            .collect();
        master.push(vec![keyframe(0, 0, -1.0), keyframe(4000, 0, 1.0)]);
        let (updates, latest) = updates(&master, 5);
        assert!(latest > GRID, "some were joined");
        assert_eq!(heard(&updates, 8, 4000 - 33), -1.0);
        assert_eq!(heard(&updates, 8, 4000 + 32), 1.0);
    }

    /// An object that is where it was once it is back has been far between.
    #[test]
    fn a_move_there_and_back_is_not_the_least_of_them() {
        let start = 2 * FRAME - u64::from(METADATA_LEAD);
        for small in 3..10 {
            for ramp in [0, 900] {
                let steps = (0..small).map(|k| {
                    let x = 0.002 * (k + 1) as f64;
                    keyframe(start + 1696 + 32 * k, 0, x)
                });
                let master = vec![
                    vec![
                        keyframe(0, 0, -1.0),
                        keyframe(start + 32, 0, 1.0),
                        keyframe(start + 1632 - u64::from(ramp), ramp, -1.0),
                    ],
                    [keyframe(0, 0, 0.0)].into_iter().chain(steps).collect(),
                ];
                let (updates, _) = updates(&master, 5);
                let heard = |sample: u64| heard(&updates, 0, (start + sample) as i64);
                assert_eq!(heard(0), -1.0, "{small}, {ramp}");
                assert_eq!(heard(600), 1.0, "{small}, {ramp}");
                assert_eq!(heard(1696), -1.0, "{small}, {ramp}");
            }
        }
    }

    /// The next event says again where a ramp ends, at the sample it does.
    #[test]
    fn a_ramp_ends_on_time_where_the_next_event_says_the_same() {
        let master = vec![vec![
            keyframe(0, 0, -1.0),
            keyframe(970, 9, 1.0),
            keyframe(979, 1470, 1.0),
        ]];
        let (updates, latest) = updates(&master, 4);
        assert_eq!(heard(&updates, 0, 970 - 33), -1.0);
        assert_eq!(heard(&updates, 0, 979 + 33), 1.0);
        assert!(latest <= 2 * GRID, "{latest}");
    }

    /// Nine busy objects, more changes than frames carry: each size is the
    /// master's of some sample within half a frame.
    #[test]
    fn joined_changes_of_size_stay_within_half_a_frame() {
        let end = 4690 * FRAME;
        let master: Vec<Vec<Keyframe>> = (10..19u64)
            .map(|id| {
                let mut state = id * 7919;
                let mut below = |limit: u64| {
                    state = state.wrapping_mul(6_364_136_223_846_793_005);
                    state = state.wrapping_add(1_442_695_040_888_963_407);
                    (state >> 33) % limit
                };
                let mut events = Vec::new();
                let (mut at, mut index) = (0, 0);
                while at < end {
                    let gap = 700 + below(4301);
                    let ramp = [0, gap / 2, gap.min(1536), gap + 500, gap][index % 5];
                    let mut place = || below(2001) as f64 / 1000.0 - 1.0;
                    events.push(Keyframe {
                        sample_pos: at,
                        ramp_samples: ramp as u32,
                        position: [place(), place(), place()],
                        spread: [0.0, 0.0, 0.25, 1.0][index % 4],
                        mode: Mode {
                            snap: index % 4 == 1,
                            elevation: index % 7 != 3,
                            ..Mode::default()
                        },
                        ..Keyframe::default()
                    });
                    (at, index) = (at + gap, index + 1);
                }
                events
            })
            .collect();
        let (updates, _) = updates(&master, 4690);
        for (index, events) in master.iter().enumerate() {
            for time in (4096..end - 8192).step_by(64) {
                let after = updates.partition_point(|u| u.0 <= time as i64);
                let heard = updates[after - 1].1.objects[index].size[0];
                let from = events.partition_point(|k| k.sample_pos <= time - 1024);
                let to = events.partition_point(|k| k.sample_pos <= time + 1024);
                assert!(
                    events[from - 1..to].iter().any(|k| k.spread == heard),
                    "object {index} of size {heard} at {time}"
                );
            }
        }
    }

    #[test]
    fn what_holds_is_said_only_where_decoding_can_start() {
        let still = vec![vec![keyframe(0, 0, 0.5), keyframe(9000, 512, 0.5)]];
        let (updates, _) = updates(&still, 49);
        assert_eq!(updates.len(), 3);
    }
}
