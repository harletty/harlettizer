//! An object's updates restated at the moments a writer can state them.
//!
//! A path redrawn by [`crate::curve`] is a few long straight lines: an update
//! may ask an object to take seconds to get where it is going. That is what a
//! format of paths wants, and not what the others do.
//!
//! - A render ramps its *gains* across an update, not the position
//!   ([`hz_render::Mixdown`]): over a line from one wall to the other it would
//!   fade one side into the other and never pass through the middle. A fold
//!   or an overlay places an object where its update sends it, which is right
//!   only when it is nearly there. Both want the same path in short ramps:
//!   [`short_ramps`].
//! - A payload of object metadata states every object at once, with **one**
//!   ramp for them all. Two objects whose updates fall at different moments
//!   cannot both be on time in it, unless every payload says where each of
//!   them will be at the moment of the next one: [`in_step`].
//!
//! Neither moves anything: at every update the objects are where the path had
//! them, and between two updates a path was straight already.
//!
//! All of them are told where the programme ends, and say nothing more of a
//! ramp past it: an update may ask for a day, at any time there is.

use crate::path::{Path, Segment, State};
use hz_render::Keyframe;

/// The samples a ramp may last: a divisor of the block a fold or an overlay
/// places its elements by, at every rate, so that the update in force at a
/// block's end is the one that ends there; and under what a payload of object
/// metadata can state.
pub const SPAN: u64 = 1280;

/// The same path in ramps that cross no multiple of `span`.
///
/// An update whose ramp crosses none is the caller's own, untouched. A ramp
/// that the next update cuts short stops there, and so does one still going
/// at `end`, where the programme does, wherever in a `span` that is.
pub fn short_ramps(keyframes: &[Keyframe], span: u64, end: u64) -> Vec<Keyframe> {
    let mut sorted = keyframes.to_vec();
    sorted.sort_by_key(|k| k.sample_pos);
    let path = Path::new(&sorted);
    let segments = path.segments();
    let mut out = Vec::with_capacity(sorted.len());
    for (index, keyframe) in sorted.iter().enumerate() {
        let start = keyframe.sample_pos;
        let arrives = start.saturating_add(u64::from(keyframe.ramp_samples));
        let stops = stops(&sorted, index).min(end);
        // One that never gets going says where the object was before it: it
        // stays.
        if boundary(start, span).min(end) >= arrives || stops <= start {
            out.push(*keyframe);
            continue;
        }
        let mut at = start;
        while at < stops {
            let to = boundary(at, span).min(stops);
            let state = arriving(segments, to);
            out.push(Keyframe {
                sample_pos: at,
                ramp_samples: (to - at) as u32,
                ..state.update(keyframe)
            });
            at = to;
        }
    }
    out
}

/// The same path, with one update more where a ramp ends and nothing follows at
/// once: that the object is there now, and asks for no time. A payload has one
/// ramp for all of its objects, and takes the longest that those in force ask.
///
/// The keyframes are in order. The programme is over at `end`.
pub fn settled(keyframes: &[Keyframe], end: u64) -> Vec<Keyframe> {
    let mut out = Vec::with_capacity(keyframes.len());
    for (index, keyframe) in keyframes.iter().enumerate() {
        out.push(*keyframe);
        let arrives = stops(keyframes, index);
        let next = keyframes.get(index + 1).map_or(end, |k| k.sample_pos);
        if keyframe.ramp_samples > 0 && arrives < next.min(end) {
            out.push(Keyframe {
                sample_pos: arrives,
                ramp_samples: 0,
                ..*keyframe
            });
        }
    }
    out
}

/// The same path, with one update more where a ramp longer than [`LONGEST`] ends, or
/// is cut short, if no other as long takes over there: that the object has got that
/// far, and asks for no time. Once such a ramp is cut in shorter ones no length
/// tells it from the ramps of a master set, and that does: see [`glides`].
///
/// The programme is over at `end`, and what starts from there on is not cut like the
/// rest. The last ramp before it is so ended too where it goes on in one after it, if
/// it is a move ([`stepped`]).
///
/// The keyframes are in order.
pub fn ended(keyframes: &[Keyframe], end: u64) -> Vec<Keyframe> {
    let path = Path::new(keyframes);
    let heard = keyframes.partition_point(|k| k.sample_pos < end);
    let moves = stepped(keyframes, end);
    let mut out = Vec::with_capacity(keyframes.len() + 1);
    for (index, keyframe) in keyframes.iter().enumerate() {
        out.push(*keyframe);
        let next = keyframes.get(index + 1);
        let stops = stops(keyframes, index);
        let is_over = if keyframe.ramp_samples > LONGEST {
            let stops = stops.min(end);
            let next = next.filter(|k| k.sample_pos == stops);
            let goes_on = next.is_some_and(|k| {
                k.ramp_samples == 0 || (k.ramp_samples > LONGEST && index + 1 < heard)
            });
            (keyframe.sample_pos < stops && !goes_on).then_some(stops)
        } else {
            let goes_on = next.is_some_and(|k| k.ramp_samples > 0) && joined(&keyframes[index..]);
            (index + 1 == heard && moves && goes_on).then_some(stops)
        };
        if let Some(stops) = is_over {
            let state = arriving(path.segments(), stops);
            out.push(Keyframe {
                sample_pos: stops,
                ramp_samples: 0,
                ..state.update(keyframe)
            });
        }
    }
    out
}

/// Whether the ramp of the first of these updates ends where the next one is.
fn joined(keyframes: &[Keyframe]) -> bool {
    let [one, next, ..] = keyframes else {
        return false;
    };
    let ramp = u64::from(one.ramp_samples);
    ramp > 0 && one.sample_pos.saturating_add(ramp) == next.sample_pos
}

/// Whether an object goes all the way to where an update has it, and is not sent
/// there for the update's sake: a ramp ends where the next update has none. A
/// description's block that moves an object all through itself reads so
/// ([`hz_io::adm::model::AudioChannelFormat::placed`]), and so does the master set
/// it is converted to. What a master set says of its own is the ramp to an update's
/// place, over long before the next, or with the programme if it is the last.
///
/// The keyframes are in order.
pub fn glides(keyframes: &[Keyframe]) -> bool {
    let mut each = keyframes.windows(2);
    each.any(|two| joined(two) && two[1].ramp_samples == 0)
}

/// Whether [`in_blocks`] has an object's path in short ramps, in a programme that is
/// over at `end`: by the ramps that start before that, as nothing else is heard.
///
/// Moves that follow one another without a pause are one, and only the update after the
/// last says that they are moves. It counts wherever it is, for a programme that is cut
/// short to be the start of the whole one.
pub fn stepped(keyframes: &[Keyframe], end: u64) -> bool {
    let heard = keyframes.partition_point(|k| k.sample_pos < end);
    let from_last = keyframes[heard.saturating_sub(1)..].windows(2);
    let after = from_last.take_while(|two| joined(two)).count();
    let said = if heard > 0 { heard + after } else { 0 };
    too_long(&keyframes[..heard]) || glides(&keyframes[..said])
}

/// An object's updates as a mix takes them that has it, all through a block, where
/// it is as the block ends. One that an update moves all the way to the next
/// ([`glides`]), or for longer than a payload can say ([`too_long`]), would be there
/// long before it is: its path is in short ramps, and it asks for no time once
/// there, or every later jump of another object would take as long as the last of
/// them. Any other is as the master has it.
///
/// Where it is only: how loud it is changes on its samples
/// ([`crate::path::Gains`]). A block ends at a multiple of `span`, which is [`SPAN`]
/// for an encoder, or at `end`, where the programme does.
pub fn in_blocks(keyframes: &[Keyframe], span: u64, end: u64) -> Vec<Keyframe> {
    if stepped(keyframes, end) {
        settled(&short_ramps(keyframes, span, end), end)
    } else {
        keyframes.to_vec()
    }
}

/// The longest ramp a payload of object metadata states outright.
pub const LONGEST: u32 = 2047;

/// Whether any of an object's updates asks for longer than [`LONGEST`]: a
/// path [`crate::curve`] drew does, and so does one that was drawn before it
/// got here, in a description that spells its lines out.
pub fn too_long(keyframes: &[Keyframe]) -> bool {
    keyframes.iter().any(|k| k.ramp_samples > LONGEST)
}

/// The same path in ramps no longer than `longest`: what an encoder that
/// reads a master, and has a payload to put its ramps in, can say.
///
/// An update whose ramp is no longer is the caller's own, untouched. The
/// programme is over at `end`.
pub fn ramps_within(keyframes: &[Keyframe], longest: u32, end: u64) -> Vec<Keyframe> {
    divided(keyframes, longest, end, |ramp, _| {
        ramp.div_ceil(u64::from(longest))
    })
}

/// The same path in ramps that go no further than a step of `grid` each, or
/// last [`SPAN`] samples if that is further: what a renderer that fades an
/// object's gains from one update to the next needs, and no more of them
/// than that, for a format that spells every one out.
///
/// An update that asks for less than two [`SPAN`]s is the caller's own,
/// untouched. The programme is over at `end`.
pub fn ramps_by_step(keyframes: &[Keyframe], grid: &[f64; 3], end: u64) -> Vec<Keyframe> {
    divided(keyframes, u32::MAX, end, |ramp, [from, to]| {
        let steps = (0..3)
            .map(|axis| (to.position[axis] - from.position[axis]).abs() / grid[axis])
            .fold(0.0, f64::max);
        // Less a hair, so that a step which is one is not taken for two.
        ((steps - 1e-6).ceil().max(1.0) as u64).min(ramp / SPAN)
    })
}

/// The same path, each ramp in as many equal parts as `parts` says of its
/// length and its ends. No update left asks for more than `longest`, those
/// the next one cuts short included.
fn divided(
    keyframes: &[Keyframe],
    longest: u32,
    end: u64,
    parts: impl Fn(u64, [&State; 2]) -> u64,
) -> Vec<Keyframe> {
    let mut sorted = keyframes.to_vec();
    sorted.sort_by_key(|k| k.sample_pos);
    let path = Path::new(&sorted);
    let segments = path.segments();
    let mut out = Vec::with_capacity(sorted.len());
    for (index, keyframe) in sorted.iter().enumerate() {
        let start = keyframe.sample_pos;
        let stops = stops(&sorted, index).min(end);
        if stops <= start {
            // At once, over before it begins, or after the end: where it
            // starts from is all it says, and that it is not at once.
            out.push(Keyframe {
                ramp_samples: keyframe.ramp_samples.min(longest),
                ..*keyframe
            });
            continue;
        }
        let length = stops - start;
        let from = segments[segments.partition_point(|s| s.end <= start)].at(start);
        let count = parts(length, [&from, &arriving(segments, stops)]).max(1);
        if count == 1 && keyframe.ramp_samples <= longest {
            out.push(*keyframe);
            continue;
        }
        let nth = |n: u64| start + (u128::from(length) * u128::from(n) / u128::from(count)) as u64;
        for n in 0..count {
            let (at, to) = (nth(n), nth(n + 1));
            let state = arriving(segments, to);
            out.push(Keyframe {
                sample_pos: at,
                ramp_samples: (to - at) as u32,
                ..state.update(keyframe)
            });
        }
    }
    out
}

/// Where the ramp of one of an object's updates stops: where it arrives, or
/// where the next update cuts it short.
fn stops(sorted: &[Keyframe], index: usize) -> u64 {
    let k = &sorted[index];
    let arrives = k.sample_pos.saturating_add(u64::from(k.ramp_samples));
    let next = sorted.get(index + 1).map_or(u64::MAX, |k| k.sample_pos);
    arrives.min(next)
}

/// The first multiple of `span` after `t`.
fn boundary(t: u64, span: u64) -> u64 {
    (t / span).saturating_add(1).saturating_mul(span)
}

/// Where a path arrives at `t`: at an update that takes effect at once, what
/// it was before it.
fn arriving(segments: &[Segment], t: u64) -> State {
    segments[segments.partition_point(|s| s.end < t)].at(t)
}

/// Every object's path restated at moments they all share, at most one in
/// each `unit` samples: at each of them, every object is sent where its path
/// has it at the next, over the samples in between.
///
/// The moments are those a path bends at, and the multiples of `span` while
/// anything moves. Where several fall in one unit the first is taken, which is
/// out by less than a unit, or by as much as `span` where what bends after it
/// is the end of a move — unless an object jumps in it, when the jump is:
/// everything is then stated at once, as it is at the unit's end, and moves on
/// from there.
///
/// `span` is a multiple of `unit`, and `end` where the programme does. An
/// object is given an update at the moments it is told something new, and one
/// more, with no ramp, at the first moment it is not: so of those in force at
/// any time the longest ramp is the one they all want, and an object that
/// stands still costs nothing. One with no updates at all is given none.
pub fn in_step(objects: &[&[Keyframe]], unit: u64, span: u64, end: u64) -> Vec<Vec<Keyframe>> {
    let sorted: Vec<Vec<Keyframe>> = objects
        .iter()
        .map(|keyframes| {
            let mut keyframes = keyframes.to_vec();
            keyframes.sort_by_key(|k| k.sample_pos);
            keyframes
        })
        .collect();
    let paths: Vec<Path> = sorted.iter().map(|k| Path::new(k)).collect();
    let moments = moments(&sorted, &paths, unit, span, end);

    // Twice over the moments for each object: which of them say anything to
    // any object, and then what they say to each.
    let mut news = vec![false; moments.len()];
    for (keyframes, path) in sorted.iter().zip(&paths) {
        let mut before = None;
        restate(keyframes, path, &moments, unit, span, |index, now| {
            news[index] |= before.is_none_or(|before| !same(&before, &now));
            before = Some(now);
        });
    }
    sorted
        .iter()
        .zip(&paths)
        .map(|(keyframes, path)| {
            let mut out: Vec<Keyframe> = Vec::new();
            restate(keyframes, path, &moments, unit, span, |index, now| {
                if !news[index] {
                    return;
                }
                match out.last() {
                    Some(last) if same(last, &now) => {
                        if last.ramp_samples > 0 {
                            out.push(Keyframe {
                                ramp_samples: 0,
                                ..now
                            });
                        }
                    }
                    _ => out.push(now),
                }
            });
            out
        })
        .collect()
}

/// Whether two updates say the same but for when.
fn same(a: &Keyframe, b: &Keyframe) -> bool {
    let what = |k: &Keyframe| Keyframe {
        sample_pos: 0,
        ramp_samples: 0,
        ..*k
    };
    what(a) == what(b)
}

/// What one object is told at every one of the moments.
fn restate(
    keyframes: &[Keyframe],
    path: &Path,
    moments: &[Moment],
    unit: u64,
    span: u64,
    mut say: impl FnMut(usize, Keyframe),
) {
    if keyframes.is_empty() {
        return;
    }
    let segments = path.segments();
    let (mut segment, mut force) = (0, 0);
    for (index, moment) in moments.iter().enumerate() {
        let last = unit_end(moment.at, unit);
        let (to, ramp) = match (moment.at_once, moments.get(index + 1)) {
            (true, _) => (last, 0),
            (false, Some(next)) => (next.at, next.at - moment.at),
            // Whatever else bends does so in this unit.
            (false, None) => (last, last - moment.at),
        };
        while segments[segment].end < to {
            segment += 1;
        }
        let state = segments[segment].at(to);
        while keyframes
            .get(force + 1)
            .is_some_and(|k| k.sample_pos < last)
        {
            force += 1;
        }
        say(
            index,
            Keyframe {
                sample_pos: moment.at,
                // While anything moves the next moment is within a span and
                // a unit; further off, nothing does.
                ramp_samples: if ramp > span + unit { 0 } else { ramp as u32 },
                ..state.update(&keyframes[force])
            },
        );
    }
}

/// A moment every object is stated at.
struct Moment {
    at: u64,
    /// Whether something jumps in its unit, so that it is stated as it is at
    /// the unit's end, with no ramp.
    at_once: bool,
}

fn unit_end(t: u64, unit: u64) -> u64 {
    (t / unit).saturating_add(1).saturating_mul(unit)
}

/// The moments to state, in order, no two in one unit.
fn moments(
    keyframes: &[Vec<Keyframe>],
    paths: &[Path],
    unit: u64,
    span: u64,
    end: u64,
) -> Vec<Moment> {
    // Each with whether an object jumps there. The programme's start is one:
    // nothing is anywhere before it.
    let mut bends: Vec<(u64, bool)> = vec![(0, true)];
    for path in paths {
        let segments = path.segments();
        let heard = segments.partition_point(|s| s.start < end);
        for (index, segment) in segments[..heard].iter().enumerate() {
            // A size that changes at once does so by an update of its own, below, but
            // for one that goes on from there in the same unit.
            let ends = unit_end(segment.start, unit);
            let mut within = segments[index..].iter().take_while(|s| s.start < ends);
            let grows = within.any(|s| s.from.spread != s.to.spread);
            let jumps = index > 0 && {
                let (before, after) = (segments[index - 1].to, segment.from);
                let put = |state: State| (state.position, state.gain);
                put(before) != put(after) || grows && before.spread != after.spread
            };
            let moves = segment.end != u64::MAX && segment.from != segment.to;
            // Over within the unit it starts in: a payload has no time to
            // say it moves.
            let hurried = moves && segment.end <= unit_end(segment.start, unit);
            bends.push((segment.start, jumps || hurried));
            if moves {
                // Still going at the end, it is sent as far as it gets.
                bends.push((segment.end.min(end), false));
                let mut at = boundary(segment.start, span);
                while at < segment.end.min(end) {
                    bends.push((at, false));
                    at = at.saturating_add(span);
                }
            }
        }
    }
    for keyframes in keyframes {
        for pair in keyframes.windows(2) {
            let how = |k: &Keyframe| (k.spread, k.importance, k.mode);
            if pair[1].sample_pos < end && how(&pair[0]) != how(&pair[1]) {
                bends.push((pair[1].sample_pos, false));
            }
        }
    }
    bends.sort_unstable();
    bends.dedup();

    let mut out: Vec<Moment> = Vec::new();
    let mut index = 0;
    // A unit after a jump is stated from its start: what was moving moves on.
    let mut resumes = None;
    while index < bends.len() || resumes.is_some() {
        let bend = bends.get(index).map(|b| b.0);
        let first = match (resumes.take(), bend) {
            (Some(resumed), Some(bend)) => bend.min(resumed),
            (Some(at), None) | (None, Some(at)) => at,
            (None, None) => break,
        };
        let end = unit_end(first, unit);
        let mut jump = None;
        while let Some(&(at, jumps)) = bends.get(index)
            && at < end
        {
            if jumps && jump.is_none() {
                jump = Some(at);
            }
            index += 1;
        }
        if jump.is_some() {
            resumes = Some(end);
        }
        out.push(Moment {
            at: jump.unwrap_or(first),
            at_once: jump.is_some(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    /// A ramp that ends where something without one follows. The rampLength of a
    /// master is over before, or cut short, or the last there is.
    #[test]
    fn what_goes_all_the_way_glides() {
        let object = |updates: &[(u64, u32)]| -> Vec<Keyframe> {
            let updates = updates.iter();
            updates
                .map(|&(sample_pos, ramp_samples)| Keyframe {
                    sample_pos,
                    ramp_samples,
                    ..Keyframe::default()
                })
                .collect()
        };
        for updates in [
            &[(0, 0), (1000, 500), (1500, 0)][..],
            &[(0, 0), (1000, 500), (1500, 500), (2000, 0)],
        ] {
            assert!(glides(&object(updates)), "{updates:?}");
        }
        for updates in [
            &[][..],
            &[(0, 0), (1000, 0)],
            &[(0, 0), (1000, 500), (1600, 0)],
            &[(0, 0), (1000, 500), (1500, 500), (2100, 500)],
            &[(0, 0), (1000, 500), (1400, 0)],
            &[(0, 0), (8000, 1536)],
            &[(0, 0), (9000, 1536)],
        ] {
            assert!(!glides(&object(updates)), "{updates:?}");
        }
    }

    use super::*;

    const UNIT: u64 = 40;

    fn to(sample_pos: u64, x: f64, ramp_samples: u32) -> Keyframe {
        Keyframe {
            sample_pos,
            position: [x, 0.0, 0.0],
            ramp_samples,
            ..Keyframe::default()
        }
    }

    /// To a millionth.
    fn said(keyframes: &[Keyframe]) -> Vec<(u64, f64, u32)> {
        let place = |k: &Keyframe| (k.position[0] * 1e6).round() / 1e6;
        let said = |k: &Keyframe| (k.sample_pos, place(k), k.ramp_samples);
        keyframes.iter().map(said).collect()
    }

    /// What an object is told once the programme is over does not change the mix.
    #[test]
    fn a_long_ramp_after_the_end_is_not_heard() {
        let told = [
            to(0, 0.0, 0),
            to(480, 1.0, 1800),
            to(9_749, 0.0, 3_000),
            to(12_749, 0.0, 0),
        ];
        for told in [&told[..3], &told] {
            assert_eq!(in_blocks(told, SPAN, 9_450), told);
            assert_eq!(in_blocks(told, SPAN, 9_749), told);
            assert_ne!(in_blocks(told, SPAN, 9_750), told);
        }
        // Nor is a shorter one that arrives, but one that does at the end or after is.
        let told = [to(0, 0.0, 0), to(9_000, 1.0, 1_000), to(10_000, 1.0, 0)];
        let of = [9_000, 9_001, 10_000, 10_001].map(|end| stepped(&told, end));
        assert_eq!(of, [false, true, true, true]);
    }

    /// Moves without a pause between them are said to be moves once, after the last: so
    /// many as are heard are cut in short ramps, wherever that is.
    #[test]
    fn moves_are_gone_along_with_wherever_the_programme_is_over() {
        let slides = |until: u64| (0..until).map(|n| to(n * 1536, (n % 2) as f64, 1536));
        let whole: Vec<Keyframe> = slides(6).chain([to(6 * 1536, 1.0, 0)]).collect();
        let at = |told: &[Keyframe], end: u64, t: u64| {
            let mixed = in_blocks(told, SPAN, end);
            let (mut next, mut state) = (0, crate::path::start(&mixed));
            crate::path::advance(&mixed, &mut next, &mut state, t);
            state.position
        };
        for end in (1..=10_000).step_by(127) {
            assert!(stepped(&whole, end), "{end}");
            for t in (SPAN - 1..end).step_by(SPAN as usize) {
                assert_eq!(at(&whole, end, t), at(&whole, 10_000, t), "{end}, {t}");
            }
        }
        assert!(!stepped(&whole, 0) && !stepped(&[], 10));
        // Not if they never arrive, or another starts later than the last one ends.
        let paused = [&whole[..3], &[to(4_700, 0.0, 300), to(5_000, 0.0, 0)]].concat();
        for told in [&whole[..6], &paused] {
            assert!((1..=4_608).all(|end| !stepped(told, end)));
        }
        assert!(stepped(&paused, 4_701));
    }

    /// A size that changes at once while nothing is on its way does so at once.
    #[test]
    fn a_size_alone_changes_at_once() {
        let sized = |sample_pos: u64, spread: f64| Keyframe {
            spread,
            ..to(sample_pos, 0.5, 0)
        };
        let grows = [sized(0, 0.0), sized(20_000, 0.5), sized(40_000, 0.2)];
        let still = [to(0, -1.0, 0)];
        let sizes = |stated: &[Keyframe]| -> Vec<(u64, f64, u32)> {
            let changes = stated.chunk_by(|a, b| a.spread == b.spread);
            let first =
                changes.map(|same| (same[0].sample_pos, same[0].spread, same[0].ramp_samples));
            first.collect()
        };
        let wanted = [(0, 0.0, 0), (20_000, 0.5, 0), (40_000, 0.2, 0)];
        let stated = in_step(&[&grows, &still], UNIT, SPAN, 60_000);
        // The last moment there is has its unit to be there.
        let last = [wanted[0], wanted[1], (40_000, 0.2, UNIT as u32)];
        assert_eq!(sizes(&stated[0]), last);
        // One that goes on from there in the same unit goes on from that size.
        let on = [sized(0, 0.0), sized(20_000, 0.5)];
        let on = [
            &on[..],
            &[Keyframe {
                ramp_samples: 1000,
                ..sized(20_010, 1.0)
            }],
        ]
        .concat();
        let stated = &in_step(&[&on], UNIT, SPAN, 60_000)[0];
        assert_eq!((stated[1].sample_pos, stated[1].ramp_samples), (20_000, 0));
        assert!((0.5..0.55).contains(&stated[1].spread));
    }

    /// Wherever a move starts and stops, and wherever the programme ends, what is in
    /// force as a block ends says where the object is there.
    #[test]
    fn a_block_ends_where_the_move_has_got() {
        for span in [1000, 1280, 1920] {
            for (start, ramp) in [(0, 700), (640, 1280), (640, 3840), (1900, 2100), (1279, 1)] {
                let slide = [
                    to(0, -1.0, 0),
                    to(start, 1.0, ramp),
                    to(start + u64::from(ramp), 1.0, 0),
                ];
                let path = Path::new(&slide);
                for end in (1..6000).step_by(53) {
                    let stated = in_blocks(&slide, span, end);
                    let (mut next, mut state) = (0, stated[0]);
                    let mut at = 0;
                    while at < end {
                        at = boundary(at, span).min(end);
                        crate::path::advance(&stated, &mut next, &mut state, at - 1);
                        let there = arriving(path.segments(), at).position[0];
                        let off = (state.position[0] - there).abs();
                        assert!(off < 1e-9, "{span}, {start}, {ramp}, {end}: {off} at {at}");
                    }
                }
            }
        }
    }

    /// The furthest two paths are apart, over `samples`.
    fn apart(a: &[Keyframe], b: &[Keyframe], samples: u64) -> f64 {
        let (a, b) = (Path::new(a), Path::new(b));
        let (mut i, mut j) = (0, 0);
        (0..samples)
            .map(|t| {
                let (a, b) = (a.segment(t, &mut i).at(t), b.segment(t, &mut j).at(t));
                (0..3)
                    .map(|axis| (a.position[axis] - b.position[axis]).abs())
                    .fold((a.gain - b.gain).abs(), f64::max)
            })
            .fold(0.0, f64::max)
    }

    /// A long line in short ramps is the same line, no ramp of it crossing a
    /// multiple of the span; an update that was short already is untouched,
    /// and so is one that takes effect at once.
    #[test]
    fn a_long_ramp_in_short_ones_is_the_same_path() {
        let long = [
            to(0, -1.0, 0),
            to(100, 1.0, 100_000),
            // Cuts the line above short.
            to(50_000, 0.5, 0),
            to(60_200, 0.25, 200),
        ];
        let short = short_ramps(&long, SPAN, u64::MAX);
        assert!(apart(&long, &short, 110_000) < 1e-9);
        for k in &short {
            let end = k.sample_pos + u64::from(k.ramp_samples);
            assert!(end <= boundary(k.sample_pos, SPAN), "{k:?}");
        }
        assert_eq!(short[0], long[0]);
        assert_eq!(short[short.len() - 2..], long[2..]);
        assert_eq!(short_ramps(&short, SPAN, u64::MAX), short);
    }

    /// A long line in parts is the same line: none longer than a payload can
    /// say, or none further than a step, and no more than either takes. An
    /// update as short as a master's own are is untouched.
    #[test]
    fn a_long_ramp_in_parts_is_the_same_path() {
        let long = [
            to(0, -1.0, 0),
            to(100, 1.0, 100_000),
            to(50_000, 0.5, 0),
            to(60_000, 0.25, 2_047),
        ];
        let within = ramps_within(&long, LONGEST, u64::MAX);
        assert!(apart(&long, &within, 110_000) < 1e-9);
        assert!(within.iter().all(|k| k.ramp_samples <= LONGEST));
        assert_eq!(within.len(), 3 + 49_900usize.div_ceil(2_047));

        let grid = [0.1, 0.1, 0.1];
        let steps = ramps_by_step(&long, &grid, u64::MAX);
        assert!(apart(&long, &steps, 110_000) < 1e-9);
        // Half of the way across was cut off: ten steps of a tenth.
        assert_eq!(steps.len(), 3 + 10);
        // A grid too fine for the time there is.
        let quick = ramps_by_step(&long, &[1e-4; 3], u64::MAX);
        assert_eq!(quick.len() as u64, 3 + 49_900 / SPAN);
        for parts in [&within, &steps, &quick] {
            assert_eq!(parts[0], long[0]);
            assert_eq!(parts[parts.len() - 2..], long[2..]);
        }
    }

    /// Two objects whose updates never fall together are both where they
    /// should be, stated together: one moment a unit, one ramp for both.
    #[test]
    fn objects_out_of_step_are_stated_in_step() {
        let slow = [to(0, -1.0, 0), to(1_003, 1.0, 90_000)];
        let quick: Vec<Keyframe> = (0..60)
            .map(|n| to(n * 1_511, (n % 7) as f64 / 10.0, 900))
            .collect();
        let still = [to(0, 0.3, 0)];
        let stated = in_step(&[&slow, &quick, &still, &[]], UNIT, SPAN, u64::MAX);
        assert!(stated[3].is_empty());
        for (object, path) in [&slow[..], &quick[..], &still[..]].iter().enumerate() {
            // A bend that shares its unit with another is stated with it, so
            // up to a unit early: at the quickest, 0.6 in 900 samples.
            let off = apart(path, &stated[object], 95_000);
            assert!(
                off < 0.6 / 900.0 * UNIT as f64 + 1e-9,
                "object {object}: {off}"
            );
        }
        one_ramp_for_all(&stated, UNIT);
        // Two objects moving, and one that is not.
        assert!(stated[0].len() > 70 && stated[1].len() > 100);
        assert_eq!(stated[2].len(), 1);
    }

    /// At every moment anything is stated, whatever is on its way is given
    /// the same time to get there, and nothing in force asks for longer.
    fn one_ramp_for_all(stated: &[Vec<Keyframe>], unit: u64) {
        let mut moments: Vec<u64> = stated.iter().flatten().map(|k| k.sample_pos).collect();
        moments.sort_unstable();
        moments.dedup();
        for pair in moments.windows(2) {
            assert!(pair[0] / unit < pair[1] / unit, "{pair:?} in one unit");
        }
        for (index, &moment) in moments.iter().enumerate() {
            let mut told = None;
            let mut in_force = 0;
            for keyframes in stated {
                let after = keyframes.partition_point(|k| k.sample_pos <= moment);
                let Some(k) = after.checked_sub(1).map(|i| &keyframes[i]) else {
                    continue;
                };
                in_force = in_force.max(k.ramp_samples);
                if k.sample_pos == moment && k.ramp_samples > 0 {
                    assert_eq!(*told.get_or_insert(k.ramp_samples), k.ramp_samples);
                }
            }
            let ramp = u64::from(told.unwrap_or(0));
            assert_eq!(u64::from(in_force), ramp, "at {moment}");
            assert!(ramp <= SPAN + unit);
            if let Some(next) = moments.get(index + 1) {
                assert!(moment + ramp <= *next);
            }
        }
    }

    /// Two bends in the last unit of all: the second is where the object
    /// ends up.
    #[test]
    fn the_last_unit_is_stated_as_it_ends() {
        for unit in [40, 80, 160] {
            for start in [12_801, 12_829, 12_839] {
                let last = Keyframe {
                    gain: 0.0,
                    ..to(start, 1.0, SPAN as u32)
                };
                let stated = &in_step(&[&[to(0, 0.0, 0), last]], unit, SPAN, u64::MAX)[0];
                let end = stated[stated.len() - 1];
                assert_eq!((end.position, end.gain), (last.position, 0.0));
            }
        }
    }

    /// Two updates of one sample: the first is where the object was, however
    /// long it asks for.
    #[test]
    fn an_update_that_never_gets_going_is_kept() {
        let path = [to(0, -1.0, 5_000), to(0, 1.0, 5_000), to(9_000, 0.0, 9_000)];
        let short = short_ramps(&path, SPAN, u64::MAX);
        assert!(apart(&path, &short, 20_000) < 1e-9);
        let within = ramps_within(&path, LONGEST, u64::MAX);
        assert!(apart(&path, &within, 20_000) < 1e-9);
        assert!(within.iter().all(|k| k.ramp_samples <= LONGEST));
    }

    /// A ramp too long to state is not stated, though the next update cuts it
    /// down to one that would have done.
    #[test]
    fn a_ramp_cut_short_asks_for_no_more_than_it_gets() {
        let path = [to(0, -1.0, 0), to(1_000, 1.0, 96_000), to(2_000, 0.0, 500)];
        let within = ramps_within(&path, LONGEST, u64::MAX);
        assert!(apart(&path, &within, 5_000) < 1e-9);
        assert!(within.iter().all(|k| k.ramp_samples <= LONGEST));
    }

    /// What is asked for after the programme's end, or on past it, takes no
    /// time and no room, at any time there is.
    #[test]
    fn nothing_is_said_of_what_is_past_the_end() {
        let end = 96_000;
        for (late, ramp) in [
            (90_000, 7_000),
            (90_000, u32::MAX),
            (200_000, u32::MAX),
            (u64::MAX - 700, u32::MAX),
            (u64::MAX - 5, u32::MAX),
        ] {
            let path = [to(0, -1.0, 0), to(500, 0.0, 4_000), to(late, 1.0, ramp)];
            let restated = [
                short_ramps(&path, SPAN, end),
                ramps_within(&path, LONGEST, end),
                ramps_by_step(&path, &[1e-9; 3], end),
                in_step(&[&path], UNIT, SPAN, end).remove(0),
            ];
            for (index, restated) in restated.iter().enumerate() {
                assert!(restated.len() < 20, "{late}, {index}: {}", restated.len());
                let off = apart(&path, restated, end);
                assert!(off <= UNIT as f64 / 4_000.0, "{late}, {index}: {off}");
            }
        }
    }

    /// An object that jumps while another moves arrives at once, on its
    /// sample, and the other is a unit's movement out at most. A ramp too
    /// short for its unit is a jump too.
    #[test]
    fn a_jump_is_a_jump_and_what_moves_moves_on() {
        for ramp in [0, 1, 6] {
            let moving = [to(0, -1.0, 0), to(500, 1.0, 40_000)];
            let jumping = [to(0, -1.0, 0), to(20_010, 1.0, ramp)];
            let stated = in_step(&[&moving, &jumping], UNIT, SPAN, u64::MAX);
            let path = Path::new(&stated[1]);
            let at = |t| path.segment(t, &mut 0).at(t).position[0];
            assert_eq!((at(20_009), at(20_010)), (-1.0, 1.0), "ramp {ramp}");
            let off = apart(&moving, &stated[0], 45_000);
            assert!(off <= 2.0 / 40_000.0 * UNIT as f64 + 1e-9, "{off}");
        }
    }

    /// What gets there right after a moment, with the next one far off, is there at once
    /// and not over all of the time to the next.
    #[test]
    fn an_arrival_is_not_drawn_out() {
        let step = |at, x: f64, ramp| to(at, x / 31.0, ramp);
        for (arrives, then) in [
            (step(2559, 31.0, 40), 8000),
            (step(2495, 31.0, 100), 8000),
            (step(2087, 31.0, 512), 8000),
        ] {
            let moving = [step(0, -31.0, 0), arrives];
            let other = [step(0, 0.0, 0), step(then, 10.0, 0)];
            let stated = in_step(&[&moving, &other], UNIT, SPAN, 20_000);
            assert_eq!(
                said(&stated[0]).last(),
                Some(&(2560, 1.0, 0)),
                "{arrives:?}"
            );
        }
    }

    /// Nothing is stated while nothing moves, and a change of size alone is.
    #[test]
    fn a_standstill_says_nothing() {
        let still = [to(0, 0.5, 0), to(9_600, 0.5, 480), to(48_000, 0.5, 480)];
        assert_eq!(in_step(&[&still], UNIT, SPAN, u64::MAX)[0].len(), 1);
        let grown = [
            to(0, 0.5, 0),
            Keyframe {
                spread: 0.4,
                ..to(9_610, 0.5, 480)
            },
        ];
        let stated = &in_step(&[&grown], UNIT, SPAN, u64::MAX)[0];
        assert_eq!(stated.len(), 2);
        assert_eq!((stated[1].sample_pos, stated[1].spread), (9_610, 0.4));
    }

    /// On drawn updates of every kind — late, early, cut short, at once — no
    /// object is ever further from its path than what one unit moves it by,
    /// and all of them end where it does.
    #[test]
    fn drawn_scenes_are_stated_where_they_are() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut draw = |below: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        };
        for scene in 0..300 {
            let unit = [40, 80, 160][scene % 3];
            let objects: Vec<Vec<Keyframe>> = (0..5)
                .map(|_| {
                    let mut at = 0;
                    (0..10 + draw(50))
                        .map(|_| {
                            let k = Keyframe {
                                gain: draw(5) as f64 / 4.0,
                                ..to(at, draw(100) as f64 / 100.0, 400 + draw(9_000) as u32)
                            };
                            at += 1 + draw(6_000);
                            k
                        })
                        .collect()
                })
                .collect();
            let borrowed: Vec<&[Keyframe]> = objects.iter().map(Vec::as_slice).collect();
            let stated = in_step(&borrowed, unit, SPAN, u64::MAX);
            one_ramp_for_all(&stated, unit);
            for (path, stated) in objects.iter().zip(&stated) {
                // The quickest a ramp of 400 moves anything, over a unit
                // on either side of a bend.
                if scene < 45 {
                    let off = apart(path, stated, 300_000);
                    assert!(off <= 2.0 * unit as f64 / 400.0, "{off}");
                }
                let (path, stated) = (Path::new(path), Path::new(stated));
                let [want, end] = [&path, &stated].map(|p| p.segments().last().unwrap().from);
                assert_eq!(want, end, "scene {scene}");
            }
        }
    }
}
