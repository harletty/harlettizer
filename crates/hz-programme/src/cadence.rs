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
//!   them will be at the moment of the next one: [`in_step`]. Nor can one be
//!   put somewhere and sent on in the same payload: [`in_units`].
//!
//! The first two move nothing: at every update the objects are where the path had
//! them, and between two updates a path was straight already. The last can have them
//! early or late by less than a unit, where a payload would lose more.
//!
//! All of them are told where the programme ends, and say nothing more of a
//! ramp past it: an update may ask for a day, at any time there is.

use crate::path::{Path, Segment, State};
use hz_render::{Keyframe, Mode};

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

/// An object as a payload states it, one of all those it does.
pub struct Object<'a> {
    /// In order.
    pub updates: &'a [Keyframe],
    /// Whether it asks for what is left of its ramp, and for nothing once it is over
    /// ([`ramp_left`]); or else for all of the last one there was.
    pub left: bool,
}

/// Every object's updates for a payload that states them all, has room for one update
/// of each in each `unit` of samples, and one ramp for all of them. `read` is what a
/// decoder reads of an update, and `again` whether a payload is written that says what
/// the one before did: its ramp starts over then. No object moves for longer than
/// [`LONGEST`], and the programme is over at `end`.
///
/// Of several updates of an object in one unit the last is stated, and sends it on from
/// wherever the decoder has it: the place it goes on from is lost. So it is if it is
/// sent on early in the next unit, with a long ramp of another in force: it has no time
/// to get there. It is not if all of them are stated in step ([`in_step`]) until it is
/// where it is sent: that is as they are when the unit ends, with no ramp, and from
/// there on by moments they all share. Until all that move by then are where they are
/// sent, one that stands still asks for no ramp, or they would take as long. But what
/// they do is up to a unit early or late. So both are played as a decoder does
/// ([`Decoder`]), and they are in step if that has the objects nearer to their paths, by
/// a step over a unit: a move that goes on through many updates is as it was. So is
/// everything else.
pub fn in_units(
    objects: &[Object],
    unit: u64,
    end: u64,
    again: bool,
    read: impl Fn(&Keyframe) -> State,
) -> Vec<Vec<Keyframe>> {
    let tracks: Vec<Track> = objects.iter().map(Track::new).collect();
    let mut out: Vec<Vec<Keyframe>> = vec![Vec::new(); objects.len()];
    let none = tracks.iter().all(|track| {
        let mut pairs = track.updates.windows(2);
        pairs.all(|two| two[1].sample_pos - two[0].sample_pos >= unit)
    });
    let moments = match none {
        true => Vec::new(),
        false => moments(&tracks, unit, u64::MAX, end, true),
    };
    let mut decoder = Decoder::new(&tracks, &moments, unit, end, again, &read);
    while let Some(index) = decoder.due() {
        if let Some(mut ends) = decoder.put(index).map(Vec::from) {
            // Those that are in step stay so if that is no worse: no ramp is left over.
            let less = if decoder.until > index { 0 } else { unit };
            // As far for each: past the last of the units they can go on from.
            let follow = ends[1].saturating_mul(unit).saturating_add(FOLLOWED);
            let mut nearest = decoder.missing(index, follow) - less as f64;
            ends.dedup();
            let before = decoder.clone();
            for until in ends {
                let in_step = Decoder {
                    until,
                    ..before.clone()
                };
                let missing = in_step.missing(index, follow);
                if missing <= nearest {
                    (nearest, decoder) = (missing, in_step);
                }
            }
        }
        decoder.state(index, |object, update| out[object].push(update));
    }
    out
}

/// One object, and the way it goes.
struct Track {
    /// In order.
    updates: Vec<Keyframe>,
    path: Path,
    /// See [`Object`].
    left: bool,
}

impl Track {
    fn new(object: &Object) -> Self {
        let mut updates = object.updates.to_vec();
        updates.sort_by_key(|k| k.sample_pos);
        Self {
            path: Path::new(&updates),
            updates,
            left: object.left,
        }
    }

    /// Whether an update sends it anywhere: it is not there already.
    fn moves(&self, update: &Keyframe) -> bool {
        arriving(self.path.segments(), update.sample_pos) != State::of(update)
    }
}

/// What a decoder of the payloads stated so far has, and what is still to be stated.
struct Decoder<'a, R> {
    tracks: &'a [Track],
    moments: &'a [Moment],
    unit: u64,
    end: u64,
    again: bool,
    read: &'a R,
    objects: Vec<Element>,
    /// The first unit that is not stated, and the first that is not in step: 0 once
    /// the objects go by their own updates again.
    next: u64,
    until: u64,
    /// The sample at which those that were in step are where they were sent then.
    quiet: u64,
    /// The sample the last payload took effect at, and its ramp.
    start: u64,
    ramp: u64,
}

impl<R> Clone for Decoder<'_, R> {
    fn clone(&self) -> Self {
        Self {
            objects: self.objects.clone(),
            ..*self
        }
    }
}

/// One object of a [`Decoder`].
#[derive(Clone)]
struct Element {
    /// The first of its updates that is not stated.
    next: usize,
    /// The last update stated.
    force: Keyframe,
    /// What the last payload written has of it: how it is rendered, and where it is
    /// sent from, and to.
    mode: Mode,
    from: State,
    to: State,
}

/// How long what is stated is followed to tell how near it is, from where the objects go
/// by their own updates: no ramp of then is left, nor one that was asked for as it ended.
const FOLLOWED: u64 = 2 * LONGEST as u64;

impl<'a, R: Fn(&Keyframe) -> State> Decoder<'a, R> {
    /// At the programme's start, where every object is as its first update has it.
    fn new(
        tracks: &'a [Track],
        moments: &'a [Moment],
        unit: u64,
        end: u64,
        again: bool,
        read: &'a R,
    ) -> Self {
        let element = |track: &Track| {
            let force = crate::path::start(&track.updates);
            let state = read(&force);
            Element {
                next: 0,
                force,
                mode: force.mode,
                from: state,
                to: state,
            }
        };
        Self {
            tracks,
            moments,
            unit,
            end,
            again,
            read,
            objects: tracks.iter().map(element).collect(),
            next: 0,
            until: 0,
            quiet: 0,
            start: 0,
            ramp: 0,
        }
    }

    /// The next unit something is stated in.
    fn due(&self) -> Option<u64> {
        let next = |(object, track): (&Element, &Track)| {
            let next = track.updates.get(object.next)?;
            Some(next.sample_pos / self.unit)
        };
        let own = self.objects.iter().zip(self.tracks).filter_map(next).min();
        let moment = (self.until > 0).then(|| self.moments.get(self.moment(self.next)));
        let moment = moment.flatten().map(|moment| moment.at / self.unit);
        own.into_iter().chain(moment).min()
    }

    /// The first moment from a unit on.
    fn moment(&self, index: u64) -> usize {
        self.moments
            .partition_point(|moment| moment.at / self.unit < index)
    }

    /// The updates of an object in a unit.
    fn within(&self, object: usize, index: u64) -> &'a [Keyframe] {
        let rest = &self.tracks[object].updates[self.objects[object].next..];
        &rest[..rest.partition_point(|k| k.sample_pos / self.unit <= index)]
    }

    /// Whether an object is put somewhere in a unit and sent on, there or less than a
    /// unit later; and if so, the units from which the objects can go by their own updates
    /// again. In the first the last of those is where it is sent, or is sent elsewhere.
    /// From the moment of the second it is, and nothing jumps in it, which would take as
    /// long as the others go on for; but one that is sent elsewhere by then may miss it.
    /// Where something jumps in every unit, it is as long after as the longest ramp.
    fn put(&self, index: u64) -> Option<[u64; 2]> {
        let put = |object: usize| {
            let own = self.within(object, index).len();
            let rest = &self.tracks[object].updates[self.objects[object].next..];
            let sent = match (own, rest) {
                (0, _) => return None,
                (1, [put, sent, ..])
                    if put.ramp_samples == 0 && sent.sample_pos - put.sample_pos < self.unit =>
                {
                    1
                }
                (1, _) => return None,
                _ => own - 1,
            };
            let stops = stops(rest, sent);
            let index = stops / self.unit;
            let units = self.moments[self.moment(index)..].iter().zip(index..);
            let busy = |(moment, index): &(&Moment, u64)| {
                moment.at / self.unit == *index && (moment.at_once || moment.at < stops)
            };
            let most = u64::from(LONGEST) / self.unit;
            let busy = units.take(most as usize).take_while(busy).count() as u64;
            Some([index, index + busy])
        };
        let last = (0..self.objects.len()).filter_map(put);
        let last = last.reduce(|a, b| [a[0].max(b[0]), a[1].max(b[1])])?;
        Some(last.map(|last| last.max(index + 1).max(self.until)))
    }

    /// What sends an object on at sample `at` of a unit, the first after being in step, if
    /// none of its updates is in it: what is left of its last one, if that moves it.
    fn goes_on(&self, object: usize, index: u64, at: u64) -> Option<Keyframe> {
        let track = &self.tracks[object];
        if !self.within(object, index).is_empty() {
            return None;
        }
        let last = track.updates[self.objects[object].next.checked_sub(1)?];
        let left = arrives(&last).saturating_sub(at);
        let sent = Keyframe {
            sample_pos: at,
            ramp_samples: left as u32,
            ..last
        };
        (left > 0 && track.moves(&sent)).then_some(sent)
    }

    /// State a unit: every object in step, or each by the last of its updates there.
    /// Returns the sample the payload takes effect at. `say` has the updates that come
    /// of it.
    fn state(&mut self, index: u64, mut say: impl FnMut(usize, Keyframe)) -> u64 {
        let starts = index * self.unit;
        let which = self.moment(index);
        let shared = self.moments.get(which).map(|moment| moment.at);
        let shared = shared.filter(|at| self.until > 0 && at / self.unit == index);
        let in_step = shared.is_some() && index < self.until;
        // The first unit after being in step: who is still on the way says how long the
        // others ask for no ramp, before any of them is asked.
        let resumed = shared.filter(|_| !in_step);
        if let Some(at) = resumed {
            let sent = (0..self.objects.len()).filter_map(|n| self.goes_on(n, index, at));
            self.quiet = sent
                .map(|k| arrives(&k))
                .max()
                .map_or(self.quiet, |arrives| arrives.max(self.quiet));
        }
        for object in 0..self.objects.len() {
            let own = self.within(object, index);
            let sent = resumed.and_then(|at| self.goes_on(object, index, at));
            let element = &mut self.objects[object];
            let track = &self.tracks[object];
            let first = element.next == 0;
            element.next += own.len();
            if track.updates.is_empty() {
                continue;
            }
            if in_step {
                let mut told = told(track, self.moments, which, self.unit, LONGEST.into(), true);
                match (first, own.first()) {
                    // It is where its first update has it from the programme's start, with
                    // the ramp of that, which has nothing to move.
                    (true, None) if element.force.ramp_samples == 0 => continue,
                    (true, None) => {
                        told = Keyframe {
                            sample_pos: told.sample_pos,
                            ..element.force
                        };
                        say(object, told);
                        told.ramp_samples = 0;
                    }
                    // What says where it is before its first update is kept for that.
                    (true, Some(&update)) => {
                        say(object, update);
                        told.sample_pos = told.sample_pos.max(update.sample_pos);
                    }
                    _ => {}
                }
                element.force = told;
                say(object, told);
                continue;
            }
            for &update in own {
                let quiet = update.sample_pos < self.quiet;
                element.force = Keyframe {
                    ramp_samples: match quiet && !track.moves(&update) {
                        true => 0,
                        false => update.ramp_samples,
                    },
                    ..update
                };
                say(object, element.force);
            }
            // It is sent on by its last update, or it is there.
            if let (true, false, Some(at)) = (own.is_empty(), first, resumed) {
                let there = Keyframe {
                    sample_pos: at,
                    ramp_samples: 0,
                    ..track.updates[element.next - 1]
                };
                let force = sent.unwrap_or(there);
                self.objects[object].force = force;
                say(object, force);
            }
        }
        self.next = index + 1;
        if !in_step {
            self.until = 0;
        }
        let forces = || self.objects.iter().map(|object| &object.force);
        let moment = starts + moment(forces().map(|k| k.sample_pos), starts, self.unit);
        let asked = forces()
            .zip(self.tracks)
            .map(|(k, track)| match track.left {
                true => ramp_left(k, moment),
                false => k.ramp_samples.min(LONGEST),
            });
        let ramp = u64::from(asked.max().unwrap_or(0));
        // A programme starts with its objects where they are said to be.
        let (begins, read) = (index == 0, self.read);
        let news =
            |object: &Element| read(&object.force) != object.to || object.force.mode != object.mode;
        if begins || self.again || ramp != self.ramp || self.objects.iter().any(news) {
            let (start, before) = (self.start, self.ramp);
            for object in &mut self.objects {
                let to = read(&object.force);
                let from = object.at(start, before, moment);
                (object.from, object.to) = (if begins { to } else { from }, to);
                object.mode = object.force.mode;
            }
            (self.start, self.ramp) = (moment, ramp);
        }
        moment
    }

    /// How far from their paths the objects are, all of them together, in steps by
    /// samples, from a unit on: the least of what it is if none is in step from there on
    /// that is not yet, and if all are that can be.
    fn missing(&self, index: u64, until: u64) -> f64 {
        let (none, puts) = self.clone().misses(index, until, false);
        match puts {
            true => none.min(self.clone().misses(index, until, true).0),
            false => none,
        }
    }

    /// The same, for one of the two, and whether there is anything to put in step from
    /// there on. What comes after the programme is not heard.
    fn misses(mut self, index: u64, until: u64, later: bool) -> (f64, bool) {
        let mut at = index * self.unit;
        let until = until.min(self.end).max(at);
        let (mut misses, mut puts) = (0.0, false);
        let mut stated = Some(index);
        while let Some(now) = stated {
            if now > index
                && (later || !puts)
                && let Some([_, until]) = self.put(now)
            {
                puts = true;
                if later {
                    self.until = until;
                }
            }
            let before = self.clone();
            let moment = self.state(now, |_, _| ()).min(until);
            misses += before.missed(at, moment);
            at = moment;
            stated = self.due().filter(|index| index * self.unit < until);
        }
        (misses + self.missed(at, until), puts)
    }

    /// The same from one sample to another, by what is stated.
    fn missed(&self, from: u64, until: u64) -> f64 {
        /// Over a line it is told at so many places.
        const TOLD: u64 = 4;
        let arrives = self.start.saturating_add(self.ramp);
        let missed = |(object, track): (&Element, &Track)| {
            let segments = track.path.segments();
            let mut segment = segments.partition_point(|s| s.end <= from);
            let (mut at, mut sum) = (from, 0.0);
            while at < until {
                let path = &segments[segment];
                let mut to = path.end.min(until);
                if at < arrives {
                    to = to.min(arrives);
                }
                let off = |t: u64| object.at(self.start, self.ramp, t).off(&path.at(t));
                let length = to - at;
                sum += match at >= arrives && path.from == path.to {
                    true => off(at) * length as f64,
                    false => {
                        let told = (0..TOLD).map(|n| off(at + length * (2 * n + 1) / (2 * TOLD)));
                        told.sum::<f64>() * length as f64 / TOLD as f64
                    }
                };
                segment += usize::from(to == path.end);
                at = to;
            }
            sum
        };
        self.objects.iter().zip(self.tracks).map(missed).sum()
    }
}

impl Element {
    /// Where a decoder has it at `t`, of a payload that took effect at `start`.
    fn at(&self, start: u64, ramp: u64, t: u64) -> State {
        let gone = t.saturating_sub(start);
        if gone >= ramp {
            return self.to;
        }
        self.from.lerp(self.to, gone as f64 / ramp as f64)
    }
}

/// The sample of the unit from `starts` on that a payload takes effect at: one of
/// those its objects' last updates are at, `stated`, and that of the most of them; the
/// first of these if there are several, and of the unit if none is in it.
///
/// One payload states one moment, so that what is stated off its sample is the fewest
/// objects by the least.
pub fn moment(stated: impl IntoIterator<Item = u64>, starts: u64, unit: u64) -> u64 {
    // The unit at the highest rate the format carries is 160 samples.
    let mut moved = [0u16; 160];
    for at in stated {
        let offset = at.checked_sub(starts).filter(|offset| *offset < unit);
        if let Some(count) = offset.and_then(|offset| moved.get_mut(offset as usize)) {
            *count += 1;
        }
    }
    let most = moved.iter().copied().max().unwrap_or(0);
    moved.iter().position(|count| *count == most).unwrap_or(0) as u64
}

/// What is left at sample `at` of the ramp of an update, as a payload stated
/// it: one that asked for more than a payload can say has arrived by then.
pub fn ramp_left(state: &Keyframe, at: u64) -> u32 {
    let gone = at.saturating_sub(state.sample_pos);
    u64::from(state.ramp_samples.min(LONGEST)).saturating_sub(gone) as u32
}

/// The steps of the places a payload states, on each axis: from the middle to a wall,
/// and from the floor to the ceiling.
const PLACES: [f64; 3] = [31.0, 31.0, 15.0];

/// A gain in decibels, as far as a payload states them, which it does in whole ones.
/// `None` is silence, which it states as such.
pub fn decibels(gain: f64) -> Option<f64> {
    if gain <= 1e-5 {
        return None;
    }
    Some((20.0 * gain.log10()).clamp(QUIETEST, 15.0))
}

/// A size in the steps a payload states it in, which are whole ones, or a point.
pub fn sizes(spread: f64) -> f64 {
    if spread <= 0.0 {
        return 0.0;
    }
    (spread * 31.0).clamp(1.0, 31.0)
}

/// The quietest gain a payload states, in decibels. Silence is a step below it.
const QUIETEST: f64 = -49.0;

/// When an update is over, if nothing cuts it short.
fn arrives(keyframe: &Keyframe) -> u64 {
    let ramp = u64::from(keyframe.ramp_samples);
    keyframe.sample_pos.saturating_add(ramp)
}

impl State {
    /// How far off another it is, in the steps a payload states them in: along each
    /// axis, in gain and in size, all together.
    fn off(&self, other: &State) -> f64 {
        let steps = |state: &State| {
            let [x, y, z] = std::array::from_fn(|axis| state.position[axis] * PLACES[axis]);
            [x, y, z, sizes(state.spread)]
        };
        let (a, b) = (steps(self), steps(other));
        let off: f64 = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum();
        if self.gain == other.gain {
            return off;
        }
        let level = |state: &State| decibels(state.gain).unwrap_or(QUIETEST - 1.0);
        off + (level(self) - level(other)).abs()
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
    let track = |&updates: &&[Keyframe]| {
        Track::new(&Object {
            updates,
            left: false,
        })
    };
    let tracks: Vec<Track> = objects.iter().map(track).collect();
    let moments = moments(&tracks, unit, span, end, false);

    // Twice over the moments for each object: which of them say anything to
    // any object, and then what they say to each.
    let mut news = vec![false; moments.len()];
    let restate = |track: &Track, say: &mut dyn FnMut(usize, Keyframe)| {
        if !track.updates.is_empty() {
            for index in 0..moments.len() {
                say(
                    index,
                    told(track, &moments, index, unit, span + unit, false),
                );
            }
        }
    };
    for track in &tracks {
        let mut before = None;
        restate(track, &mut |index, now| {
            news[index] |= before.is_none_or(|before| !same(&before, &now));
            before = Some(now);
        });
    }
    tracks
        .iter()
        .map(|track| {
            let mut out: Vec<Keyframe> = Vec::new();
            restate(track, &mut |index, now| {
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

/// What one object is told at one of the moments. While anything moves the next is within
/// `longest` samples, as those of [`in_step`] are.
///
/// Over more than that nothing does, or it is there up to a unit before: it is told so
/// with no ramp. `on` is for moments that can be further apart: what moves then goes on
/// for as long as it can be told.
fn told(
    track: &Track,
    moments: &[Moment],
    index: usize,
    unit: u64,
    longest: u64,
    on: bool,
) -> Keyframe {
    let moment = &moments[index];
    let last = unit_end(moment.at, unit);
    let (to, ramp) = match (moment.at_once, moments.get(index + 1)) {
        (true, _) => (last, 0),
        (false, Some(next)) => (next.at, next.at - moment.at),
        // Whatever else bends does so in this unit.
        (false, None) => (last, last - moment.at),
    };
    let force = track.updates.partition_point(|k| k.sample_pos < last);
    let segments = track.path.segments();
    let state = arriving(segments, to);
    let moves = ramp <= longest || on && arriving(segments, moment.at) != state;
    Keyframe {
        sample_pos: moment.at,
        ramp_samples: if moves { ramp.min(longest) as u32 } else { 0 },
        ..state.update(&track.updates[force.max(1) - 1])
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
///
/// What bends after the moment of its unit goes on from there to the next one, however
/// far off that is. If it is to be `prompt` the next unit has one.
fn moments(tracks: &[Track], unit: u64, span: u64, end: u64, prompt: bool) -> Vec<Moment> {
    // Each with whether an object jumps there. The programme's start is one:
    // nothing is anywhere before it.
    let mut bends: Vec<(u64, bool)> = vec![(0, true)];
    for track in tracks {
        let segments = track.path.segments();
        let heard = segments.partition_point(|s| s.start < end);
        for (index, segment) in segments[..heard].iter().enumerate() {
            // A size that changes at once does so by an update of its own, below, but
            // for one that goes on from there in the same unit: or, if it is to be
            // `prompt`, for an object that does in any way.
            let ends = unit_end(segment.start, unit);
            let mut within = segments[index..].iter().take_while(|s| s.start < ends);
            let goes = |s: &Segment| match prompt {
                true => s.from != s.to,
                false => s.from.spread != s.to.spread,
            };
            let grows = within.any(goes);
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
    for track in tracks {
        for pair in track.updates.windows(2) {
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
    // A unit after a jump is stated from its start: what was moving moves on. So is one
    // after a bend that has no moment of its own, where that is asked for.
    let mut resumes = None;
    while index < bends.len() || resumes.is_some() {
        let bend = bends.get(index).map(|b| b.0);
        let first = match (resumes.take(), bend) {
            (Some(resumed), Some(bend)) => bend.min(resumed),
            (Some(at), None) | (None, Some(at)) => at,
            (None, None) => break,
        };
        let end = unit_end(first, unit);
        let (mut jump, mut late) = (None, false);
        while let Some(&(at, jumps)) = bends.get(index)
            && at < end
        {
            if jumps && jump.is_none() {
                jump = Some(at);
            }
            late |= prompt && at > first;
            index += 1;
        }
        if jump.is_some() || late {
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

    /// As a decoder that rounds nothing has them.
    fn in_units(objects: &[&[Keyframe]], unit: u64) -> Vec<Vec<Keyframe>> {
        let mut stated = Vec::new();
        for updates in objects {
            stated.push(Object {
                updates,
                left: false,
            });
        }
        super::in_units(&stated, unit, u64::MAX, true, State::of)
    }

    /// An object that is put somewhere and sent on in one unit: at once, by a move as
    /// short, or by what is said of it first.
    #[test]
    fn a_unit_loses_where_a_move_starts_from() {
        // Where the first is that is stated at once there and was not.
        let moments = |updates: &[Keyframe]| -> Vec<u64> {
            let stated = &in_units(&[updates], UNIT)[0];
            let new = stated.iter().filter(|k| !updates.contains(k));
            let at_once = new.filter(|k| k.ramp_samples == 0);
            at_once.map(|k| k.sample_pos).take(1).collect()
        };
        for (updates, lost) in [
            (&[to(0, 0.0, 0), to(0, 1.0, 100)][..], &[0][..]),
            (&[to(0, 0.5, 0), to(20, 1.5, 100)], &[0]),
            (&[to(0, 0.5, 100), to(20, 1.5, 100)], &[0]),
            (
                &[to(0, -1.0, 0), to(410, 0.0, 0), to(410, 1.0, 100)],
                &[410],
            ),
            (
                &[to(0, -1.0, 0), to(400, 0.0, 10), to(410, 1.0, 100)],
                &[400],
            ),
            (
                &[
                    to(0, -1.0, 0),
                    to(400, 0.0, 0),
                    to(405, 0.5, 0),
                    to(410, 1.0, 100),
                ],
                &[400],
            ),
            // One that is a sample from over as the next starts.
            (
                &[to(0, 0.5, 0), to(405, -1.0, 20), to(424, 1.0, 1280)],
                &[405],
            ),
            // In units of their own, over within one, to where it is, or said again.
            (&[to(0, 0.0, 0), to(40, 1.0, 100)], &[]),
            (&[to(0, 0.0, 0), to(10, 1.0, 30)], &[]),
            (&[to(0, 0.0, 0), to(10, 0.0, 100)], &[]),
            (&[to(0, 0.0, 0), to(400, 0.0, 0), to(410, 1.0, 100)], &[]),
            (&[to(400, 0.0, 0), to(410, 1.0, 100)], &[]),
            (&[to(0, 0.0, 0), to(400, 1.0, 100), to(410, 0.5, 0)], &[]),
            (&[], &[]),
        ] {
            assert_eq!(moments(updates), lost, "{updates:?}");
            assert!(!lost.is_empty() || in_units(&[updates], UNIT)[0] == updates);
        }
        // What it goes on in need not be what it was put in: a size, and then a way.
        let sized = |to: Keyframe| Keyframe { spread: 1.0, ..to };
        for sent in [400, 420] {
            let put = [
                to(0, 0.0, 0),
                sized(to(400, 0.0, 0)),
                sized(to(sent, 1.0, 1280)),
            ];
            assert_eq!(moments(&put), [400], "{sent}");
        }
        // One that takes a while to get where it already is is there after a unit.
        let there = [to(0, 0.0, 0), to(400, 1.0, 0), to(410, 1.0, 100)];
        let (_, with, _) = weighed(&[there.to_vec()], 1_000);
        assert!(with <= 31.0 * UNIT as f64, "{with}");
        // Nor anything of a move that goes on, however dense, or that is said
        // again where it got, which is out by how a line is rounded.
        let dense: Vec<_> = (0..100)
            .map(|n| to(40 + 32 * n, (n as f64 / 20.0).sin(), 64))
            .collect();
        assert_eq!(in_units(&[&dense], UNIT)[0], dense);
        let slides = [to(0, -1.0, 0), to(50, 0.1, 1280), to(1330, 1.0, 1280)];
        assert_eq!(in_units(&[&slides], UNIT)[0], slides);
        for n in 0..1000 {
            let (from, there) = (f64::from(n) / 997.0, f64::from(n * 7 % 1000) / 991.0);
            let arrived = [to(0, from, 0), to(400, there, 1600), to(2000, there, 0)];
            let on = [&arrived[..], &[to(2010, 3.0, 100)]].concat();
            assert_eq!(in_units(&[&on], UNIT)[0], on, "{from} {there}");
        }
    }

    /// How far from their paths a decoder has the objects of these updates, one sample
    /// after another: as a payload rounds them, and with its one ramp and one moment. One
    /// that says what the one before did is written, or it is not.
    fn missed(
        objects: &[Vec<Keyframe>],
        stated: &[Vec<Keyframe>],
        samples: u64,
        again: bool,
    ) -> Vec<f64> {
        let paths: Vec<Path> = objects.iter().map(|k| Path::new(k)).collect();
        let mut force: Vec<Keyframe> = objects.iter().map(|k| k[0]).collect();
        let mut from: Vec<State> = force.iter().map(rounded).collect();
        let mut to = from.clone();
        let mut next = vec![0; objects.len()];
        let (mut start, mut ramp) = (0u64, 0u64);
        let mut missed = vec![0.0; objects.len()];
        for unit in 0..samples / UNIT {
            let mut offsets = Vec::new();
            for (n, updates) in stated.iter().enumerate() {
                let due = |k: &&Keyframe| k.sample_pos < (unit + 1) * UNIT;
                let own = updates[next[n]..].iter().take_while(due);
                if let Some(last) = own.last() {
                    offsets.push(last.sample_pos - unit * UNIT);
                    force[n] = *last;
                }
                next[n] = updates.partition_point(|k| k.sample_pos < (unit + 1) * UNIT);
            }
            let count = |offset: u64| offsets.iter().filter(|o| **o == offset).count();
            let moment = (0..UNIT).rev().max_by_key(|&offset| count(offset));
            for n in 0..UNIT {
                let t = unit * UNIT + n;
                let along = |t: u64| match ramp {
                    0 => 1.0,
                    ramp => ((t - start) as f64 / ramp as f64).min(1.0),
                };
                let asked = force.iter().map(|k| k.ramp_samples.min(LONGEST));
                let asked = asked.max().map_or(0, u64::from);
                let news = || force.iter().zip(&to).any(|(k, to)| rounded(k) != *to);
                let written = again || unit == 0 || asked != ramp || news();
                if !offsets.is_empty() && moment == Some(n) && written {
                    for object in 0..objects.len() {
                        from[object] = from[object].lerp(to[object], along(t));
                        to[object] = rounded(&force[object]);
                        if unit == 0 {
                            from[object] = to[object];
                        }
                    }
                    (start, ramp) = (t, asked);
                }
                let along = match ramp {
                    0 => 1.0,
                    ramp => ((t - start) as f64 / ramp as f64).min(1.0),
                };
                for (object, path) in paths.iter().enumerate() {
                    let has = from[object].lerp(to[object], along);
                    missed[object] += has.off(&path.segment(t, &mut 0).at(t));
                }
            }
        }
        missed
    }

    /// What is read of an update that a payload rounds.
    fn rounded(update: &Keyframe) -> State {
        let whole = |value: f64, steps: f64| (value * steps).round() / steps;
        let [x, y, z] = update.position;
        State {
            position: [whole(x, 31.0), whole(y, 31.0), whole(z, 15.0)],
            gain: decibels(update.gain).map_or(0.0, |db| 10f64.powf(db.round() / 20.0)),
            spread: sizes(update.spread).round() / 31.0,
        }
    }

    /// What the payloads have of these updates: the last of each object in each unit.
    fn written(stated: &[Vec<Keyframe>]) -> Vec<Vec<(u64, State, u32)>> {
        let of = |updates: &Vec<Keyframe>| {
            let units = updates.chunk_by(|a, b| a.sample_pos / UNIT == b.sample_pos / UNIT);
            let last = units.map(|unit| unit.last().expect("one at least"));
            last.map(|k| (k.sample_pos, rounded(k), k.ramp_samples))
                .collect()
        };
        stated.iter().map(of).collect()
    }

    /// The updates of these objects as payloads state them, and how far off a decoder
    /// has them, and would have them without that: all of them, in steps by samples.
    fn weighed(objects: &[Vec<Keyframe>], samples: u64) -> (Vec<Vec<Keyframe>>, f64, f64) {
        let stated: Vec<Object> = objects
            .iter()
            .map(|updates| Object {
                updates,
                left: false,
            })
            .collect();
        let stated = super::in_units(&stated, UNIT, u64::MAX, true, rounded);
        let off = |stated| missed(objects, stated, samples, true).iter().sum();
        let (with, without) = (off(&stated), off(objects));
        (stated, with, without)
    }

    /// And what a fade starts from, in the decibels a payload states it in, however
    /// quiet: a decoder has it within a decibel or so, wherever it comes from.
    #[test]
    fn a_unit_loses_where_a_fade_starts_from() {
        let fade = |at: u64, gain: f64, ramp_samples: u32| Keyframe {
            gain,
            ..to(at, 0.0, ramp_samples)
        };
        let gains = (-49..=15).map(|db| 10f64.powf(f64::from(db) / 20.0));
        let gains: Vec<f64> = [0.0].into_iter().chain(gains).step_by(3).collect();
        for first in [0, 20] {
            for &from in &gains {
                for &there in &gains {
                    // At the start of the programme, and after having been there.
                    let starts = vec![fade(0, from, 0), fade(first, there, 1280)];
                    let later = vec![
                        fade(0, there, 0),
                        fade(400, from, 0),
                        fade(400 + first, there, 1280),
                    ];
                    for updates in [starts, later] {
                        let (_, with, without) = weighed(&[updates], 2400);
                        // Within a unit it is early, by what it fades there.
                        assert!(with <= without, "{first}: {from}, {there}");
                        assert!(with < 2400.0, "{first}: {from}, {there}: {with}");
                    }
                }
            }
        }
        // Nor anything of a fade that goes on.
        let dense: Vec<_> = (0..100)
            .map(|n| fade(40 + 32 * n, 1.0 - n as f64 / 110.0, 32))
            .collect();
        assert_eq!(in_units(&[&dense], UNIT)[0], dense);
    }

    /// Stating everything at once puts the others early, and what an object goes on to in
    /// the next unit, where the ramp of another can slow it down or an update of its own
    /// come before it. It is done only where that is less than what is lost without.
    #[test]
    fn nothing_is_stated_at_once_that_would_be_further_off() {
        let step = |at: u64, steps: f64, ramp: u32| to(at, steps / 31.0, ramp);
        let other = |from: f64| vec![step(0, from, 0), step(410, 31.0, 100)];
        for objects in [
            // It would be there in ten samples, and take 1280 behind the other's.
            vec![
                vec![step(0, 31.0, 0), step(429, -31.0, 0), step(439, 31.0, 10)],
                vec![step(0, 0.0, 0), step(453, 3.0, 1280)],
            ],
            // It would not be sent on before its own update.
            vec![vec![
                step(0, 30.0, 0),
                step(434, 29.0, 0),
                step(438, -18.0, 50),
                step(465, -26.0, 50),
            ]],
            // Nine others would be early.
            [
                vec![vec![
                    step(0, 0.0, 0),
                    step(410, 1.0, 0),
                    step(410, 3.0, 100),
                ]],
                vec![other(-31.0); 9],
            ]
            .concat(),
        ] {
            assert_eq!(weighed(&objects, 4000).0, objects);
        }
        // Three updates at one sample, and starts a step or half of one from where it
        // was, that add up.
        let put = |at: u64, start: f64| vec![step(at, start, 0), step(at, 31.0, 1280)];
        let thrice = |start| [vec![step(400, -31.0, 0)], put(400, start)].concat();
        let near = |start| [vec![step(0, 0.5, 0)], put(400, start)].concat();
        for starts in [[thrice(0.0), thrice(15.0)], [near(0.0), near(1.0)]] {
            let [a, b] = starts.map(|updates| weighed(&[updates], 2400));
            assert_ne!(a.0, b.0);
            assert!(a.1 < 900.0 && b.1 < 900.0, "{}, {}", a.1, b.1);
        }
        let mut creeping = vec![step(0, 0.0, 0)];
        for n in 1..60 {
            let at = |t: u64| Path::new(&creeping).segment(t, &mut 0).at(t).position[0] * 31.0;
            let start = at(40 * n) + 0.45;
            creeping.extend([step(40 * n, start, 0), step(40 * n + 1, 0.0, 1280)]);
        }
        let (_, with, without) = weighed(&[creeping], 2400);
        assert!(with < 2400.0 && without > 4.0 * with, "{with}, {without}");
    }

    /// Any objects at all, close together: all that a payload has steps for, at random.
    #[test]
    fn what_is_stated_is_never_further_from_the_paths() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut random = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let (mut with, mut without) = (0.0, 0.0);
        for scene in 0..2_000 {
            let mut objects = Vec::new();
            for _ in 0..=random(3) {
                let mut updates: Vec<Keyframe> = Vec::new();
                let mut at = random(3) * random(500);
                for _ in 0..2 + random(6) {
                    updates.push(Keyframe {
                        sample_pos: at,
                        position: [
                            random(63) as f64 / 31.0 - 1.0,
                            random(63) as f64 / 31.0 - 1.0,
                            random(16) as f64 / 15.0,
                        ],
                        gain: match random(4) {
                            0 => 0.0,
                            _ => 10f64.powf(-(random(50) as f64) / 20.0),
                        },
                        spread: random(32) as f64 / 31.0,
                        ramp_samples: [0, 0, 40, 200, 1280][random(5) as usize],
                        ..Keyframe::default()
                    });
                    at += [0, 1, 10, 30, 60, 400][random(6) as usize];
                }
                objects.push(updates);
            }
            let (_, now, before) = weighed(&objects, 6_000);
            // One choice is weighed with what comes after as it comes, and is not
            // always the best of all there are.
            assert!(now <= before * 1.1 + 1_000.0, "{scene}: {now}, {before}");
            (with, without) = (with + now, without + before);
        }
        assert!(with < without / 2.0, "{with}, {without}");
    }

    /// Whatever the others do, two starts a step apart or more are not stated alike: an
    /// object that is put somewhere is seen to have been there, on its way back to where
    /// it was as well, and with others that say again where they stand.
    #[test]
    fn no_two_starts_are_stated_alike() {
        let step = |at: u64, steps: f64, ramp: u32| to(at, steps / 31.0, ramp);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        // As an encode of the objects alone writes them, as an overlay does those it
        // keeps, and the sources in spare elements.
        let ways = [(false, true), (false, false), (true, false)];
        let alike = |starts: [f64; 2], objects: &dyn Fn(f64) -> Vec<Vec<Keyframe>>| {
            ways.map(|(left, again)| {
                let [a, b] = starts.map(|start| {
                    let objects = objects(start);
                    let of = |updates| Object { updates, left };
                    let stated: Vec<Object> = objects.iter().map(|k| of(&k[..])).collect();
                    let stated = super::in_units(&stated, UNIT, 20_000, again, rounded);
                    written(&stated)
                });
                a == b
            })
        };
        let still = |at: u64, ramp: u32| vec![step(0, 5.0, 0), step(at, 5.0, ramp)];
        for others in [
            vec![still(4040, 2000)],
            vec![still(4096, 1536)],
            vec![still(4319, 2000)],
            vec![
                [still(0, 1280), still(2650, 1280), still(4733, 2000)].concat(),
                vec![step(1268, -21.0, 1280), step(3840, 19.0, 2000)],
            ],
        ] {
            let objects = |start: f64| {
                let back = vec![
                    step(0, 31.0, 0),
                    step(4000, start, 0),
                    step(4000, 31.0, 512),
                ];
                [vec![back], others.clone()].concat()
            };
            assert_eq!(alike([-31.0, 0.0], &objects), [false; 3], "{others:?}");
        }
        let mut told = 0;
        for scene in 0..6_000 {
            let mut place = || random(63) as f64 - 31.0;
            let (starts, there) = ([place(), place()], place());
            let at = 1_000 + random(5_000);
            let sent = at + [0, 0, 1, 10, 30][random(5) as usize];
            let ramp = [200, 512, 1280, 2000][random(4) as usize];
            let mut others = Vec::new();
            for _ in 0..=random(3) {
                let (mut t, mut x) = (0, random(63) as f64 - 31.0);
                let mut updates = vec![step(0, x, 0)];
                for _ in 0..random(5) {
                    t += 200 + random(3_000);
                    if random(2) == 0 {
                        x = random(63) as f64 - 31.0;
                    }
                    updates.push(step(t, x, [0, 512, 1280, 1536, 2000][random(5) as usize]));
                }
                others.push(updates);
            }
            let was = [there, random(63) as f64 - 31.0][random(2) as usize];
            let near = |a: f64, b: f64| (a - b).abs() < 2.0;
            if near(starts[0], starts[1]) || starts.iter().any(|&x| near(x, there) || near(x, was))
            {
                continue;
            }
            let objects = |start: f64| {
                let sent = vec![step(0, was, 0), step(at, start, 0), step(sent, there, ramp)];
                [vec![sent], others.clone()].concat()
            };
            let objects = &objects;
            assert_eq!(alike(starts, objects), [false; 3], "{scene}: {starts:?}");
            told += 1;
        }
        assert!(told > 4_000, "{told}");
    }

    /// What is weighed for a start is no longer for what goes on for ever after it.
    #[test]
    fn what_never_rests_is_not_waited_for() {
        let put = [to(0, -1.0, 0), to(4000, 0.0, 0), to(4001, 1.0, 100)];
        let jumps = |n: u64| to(n * UNIT + 5, if n % 2 == 0 { -0.7 } else { 0.7 }, 0);
        let jumps: Vec<Keyframe> = (0..5_000).map(jumps).collect();
        let tracks = [&put[..], &jumps].map(|updates| {
            Track::new(&Object {
                updates,
                left: false,
            })
        });
        let moments = moments(&tracks, UNIT, u64::MAX, u64::MAX, true);
        let mut decoder = Decoder::new(&tracks, &moments, UNIT, u64::MAX, true, &rounded);
        while decoder.due().is_some_and(|index| index < 100) {
            decoder.state(decoder.due().expect("one"), |_, _| ());
        }
        assert_eq!(decoder.put(100), Some([102, 102 + 2047 / UNIT]));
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
        let others = [to(0, -1.0, 0), to(12_000, 0.0, 0), to(12_000, 1.0, 512)];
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
        // Beside one that is put somewhere and sent on, long before and as they change.
        assert_eq!(sizes(&in_units(&[&grows, &others], UNIT)[0]), wanted);
        let put = [to(0, -1.0, 0), to(19_000, 0.0, 0), to(19_000, 1.0, 1000)];
        let stated = &in_units(&[&grows, &put], UNIT)[0];
        assert!(
            stated
                .iter()
                .all(|k| k.sample_pos < 20_000 || k.ramp_samples == 0)
        );
    }

    /// What is foreseen is what a decoder does: a payload that says what the one before
    /// did has its ramp start over, and what moves is late, if it is written.
    #[test]
    fn what_is_foreseen_is_what_is_played() {
        let step = |at: u64, steps: f64, ramp: u32| to(at, steps / 31.0, ramp);
        let objects = [
            vec![step(0, -31.0, 0), step(1000, 31.0, 1280)],
            vec![step(0, 5.0, 0), step(1640, 5.0, 1280)],
        ];
        let foreseen = |again: bool| {
            let left = false;
            let tracks = objects
                .each_ref()
                .map(|k| Track::new(&Object { updates: k, left }));
            Decoder::new(&tracks, &[], UNIT, u64::MAX, again, &rounded)
                .misses(0, FOLLOWED, false)
                .0
        };
        // Half of the way is left at 1640, for as long again.
        let played: f64 = missed(&objects, &objects, FOLLOWED, true).iter().sum();
        assert!(played > 9_000.0, "{played}");
        let ratio = foreseen(true) / played;
        assert!((0.98..1.02).contains(&ratio), "{ratio}");
        assert!(foreseen(false) < 1.0, "{}", foreseen(false));
    }

    /// The end of time is a time an update can be at.
    #[test]
    fn an_update_at_the_end_of_time_is_stated() {
        for before in [0, 100, 5_000] {
            let at = u64::MAX - before;
            let objects = [vec![to(0, 0.0, 0), to(at, -1.0, 0), to(at, 1.0, 1280)]];
            let stated: Vec<&[Keyframe]> = objects.iter().map(|k| &k[..]).collect();
            assert!(in_units(&stated, UNIT)[0].len() >= 3, "{before}");
        }
    }

    /// There, all of them are where they are as the unit ends. From there on they go by
    /// moments they share, until the one that was put is where it was sent.
    #[test]
    fn a_unit_that_loses_a_place_states_everything_at_once() {
        // Put somewhere at 410, and sent on.
        let put = [
            to(0, -1.0, 0),
            to(410, 0.0, 0),
            to(410, 1.0, 100),
            to(900, 0.0, 0),
        ];
        let beside = |other: &[Keyframe]| {
            let [put, other] = &in_units(&[&put, other], UNIT)[..] else {
                unreachable!("two of them")
            };
            assert_eq!(
                said(put),
                [
                    (0, -1.0, 0),
                    (410, 0.3, 0),
                    (440, 1.0, 70),
                    (510, 1.0, 0),
                    (900, 0.0, 0)
                ]
            );
            said(other)
        };
        // On its way, arrived long ago or in that unit, and still.
        assert_eq!(
            beside(&[to(0, 0.0, 0), to(340, 1.0, 200)]),
            [
                (0, 0.0, 0),
                (340, 1.0, 200),
                (410, 0.5, 0),
                (440, 0.85, 70),
                (510, 1.0, 30)
            ]
        );
        let still = |x: f64| [(410, x, 0), (440, x, 70), (510, x, 0)];
        assert_eq!(
            beside(&[to(0, 0.0, 512)]),
            [&[(0, 0.0, 512)][..], &still(0.0)].concat()
        );
        assert_eq!(
            beside(&[to(0, 0.0, 0), to(420, 1.0, 20)]),
            [&[(0, 0.0, 0)][..], &still(1.0)].concat()
        );
        assert_eq!(
            beside(&[to(0, 0.0, 0), to(420, 1.0, 0)]),
            [&[(0, 0.0, 0)][..], &still(1.0)].concat()
        );
        // It is sent on by an update of its own.
        assert_eq!(
            beside(&[to(340, 1.0, 100), to(440, 0.0, 100)]),
            [
                (340, 1.0, 100),
                (410, 1.0, 0),
                (440, 0.3, 70),
                (510, 0.0, 30)
            ]
        );
        // It is there from the start, with the ramp of its first update until then; or
        // nothing is said of it at all.
        assert_eq!(
            beside(&[to(900, 1.0, 512)]),
            [(410, 1.0, 512), (410, 1.0, 0), (900, 1.0, 512)]
        );
        assert_eq!(beside(&[]), []);
        // Its first place is kept for all there is before it. It is there at 450, which
        // the next unit says.
        let late = [to(420, 0.0, 0), to(430, 1.0, 20)];
        assert_eq!(
            said(&in_units(&[&put, &late], UNIT)[1]),
            [(420, 0.0, 0), (420, 0.5, 0), (440, 1.0, 40), (480, 1.0, 0)]
        );
    }

    /// In step because of another, an object loses nothing either that it did before.
    #[test]
    fn a_unit_after_one_that_is_stated_at_once_loses_nothing() {
        let short = [to(0, 0.5, 0), to(430, -1.0, 20), to(450, 1.0, 1280)];
        assert_eq!(in_units(&[&short], UNIT)[0], short);
        let put = [to(0, -1.0, 0), to(410, 0.0, 0), to(410, 1.0, 100)];
        let restated = in_units(&[&short, &put], UNIT);
        let along = |t: u64| ((2.0 * (t - 450) as f64 / 1280.0 - 1.0) * 1e6).round() / 1e6;
        assert_eq!(
            said(&restated[0]),
            [
                (0, 0.5, 0),
                (410, -0.25, 0),
                (440, along(480), 40),
                (480, along(520), 40),
                (520, 1.0, 1210)
            ]
        );
        assert_eq!(
            said(&restated[1]),
            [
                (0, -1.0, 0),
                (410, 0.3, 0),
                (440, 0.7, 40),
                (480, 1.0, 40),
                (520, 1.0, 0)
            ]
        );
    }

    /// Being in step costs none of these: each has been far off, by it or for want of it.
    #[test]
    fn what_goes_in_step_and_on_is_on_its_way() {
        let step = |at: u64, steps: f64, ramp: u32| to(at, steps / 31.0, ramp);
        let still = |at: u64, ramp: u32| vec![step(0, 5.0, 0), step(at, 5.0, ramp)];
        let back = |ramp: u32| {
            vec![
                step(0, 31.0, 0),
                step(4000, -31.0, 0),
                step(4000, -31.0, ramp),
            ]
        };
        let put = vec![
            step(0, 31.0, 0),
            step(4000, -31.0, 0),
            step(4000, 31.0, 512),
        ];
        let slides = vec![step(0, -31.0, 0), step(3500, 31.0, 1500)];
        let from = |start: f64| {
            let sent = [step(15_600, start, 0), step(15_600, 31.0, 512)];
            [vec![step(0, 31.0, 0)], sent.to_vec()].concat()
        };
        let cases = [
            // Put near the programme's end, and sent past it.
            (vec![from(-31.0)], 16_000),
            (vec![from(0.0)], 16_000),
            // Beside one that has no update yet: it is where it will be, and asks for no
            // more time than before.
            (
                vec![
                    vec![
                        step(0, -15.0, 0),
                        step(3000, 31.0, 0),
                        step(4041, 31.0, 0),
                        step(4042, -20.0, 1280),
                    ],
                    vec![step(4968, 25.0, 0)],
                ],
                20_000,
            ),
            (
                vec![
                    vec![step(0, 0.0, 0), step(4000, 0.0, 0), step(4010, 31.0, 2000)],
                    vec![
                        step(0, 0.0, 0),
                        step(1000, 31.0, 0),
                        step(5500, -31.0, 1280),
                    ],
                    vec![step(10_000, 5.0, 0)],
                ],
                20_000,
            ),
            // Another arrives in a unit after its moment, and the next is far off.
            (
                vec![back(2000), vec![step(0, -31.0, 0), step(3965, 31.0, 100)]],
                20_000,
            ),
            (
                vec![back(2000), vec![step(0, -31.0, 0), step(3560, 31.0, 512)]],
                20_000,
            ),
            // One that stands still, before the one that moves on or behind it.
            (vec![still(4515, 2000), put.clone(), slides.clone()], 20_000),
            (vec![put, slides, still(4515, 2000)], 20_000),
            // Put again before it is there.
            (
                vec![vec![
                    step(0, -19.0, 0),
                    step(4005, 16.0, 0),
                    step(4009, 16.0, 1280),
                    step(4309, -17.0, 0),
                    step(4315, -3.0, 1280),
                ]],
                20_000,
            ),
            // Put in one unit and sent on in the next, a sample later.
            (
                vec![
                    vec![
                        step(0, 31.0, 0),
                        step(4039, -31.0, 0),
                        step(4040, 31.0, 512),
                    ],
                    still(2000, 1536),
                ],
                20_000,
            ),
            (
                vec![
                    vec![step(0, 31.0, 0), step(400, -31.0, 0), step(420, 31.0, 40)],
                    vec![step(0, 0.0, 0), step(470, 3.0, 1280)],
                ],
                20_000,
            ),
            // Another sets off in the unit it arrives in, before it does.
            (
                vec![
                    vec![
                        step(0, -31.0, 0),
                        step(4000, 31.0, 0),
                        step(4000, -31.0, 100),
                    ],
                    vec![step(0, -14.0, 0), step(4055, 20.0, 1536)],
                ],
                9_000,
            ),
            // Another jumps in that unit, after it has arrived, and in the one before.
            (
                vec![
                    vec![
                        step(0, -31.0, 0),
                        step(4063, 31.0, 0),
                        step(4063, -31.0, 1536),
                    ],
                    vec![step(0, -10.0, 0), step(5550, -5.0, 0), step(5599, 3.0, 0)],
                ],
                20_000,
            ),
            // Another jumps as it arrives and in the next unit, while a third goes on.
            (
                vec![
                    vec![
                        step(0, 18.0, 0),
                        step(2455, 31.0, 0),
                        step(2485, -14.0, 512),
                    ],
                    vec![
                        step(0, -6.0, 0),
                        step(2688, 18.0, 2000),
                        step(4688, 18.0, 0),
                    ],
                    vec![step(0, 28.0, 0), step(2985, -10.0, 0), step(3025, 28.0, 0)],
                ],
                20_000,
            ),
            // Another is sent on twice as it arrives, and has to be told of both.
            (
                vec![
                    vec![
                        step(0, -13.0, 0),
                        step(4000, -31.0, 0),
                        step(4010, 30.0, 500),
                    ],
                    vec![
                        step(0, 0.0, 0),
                        step(4500, 29.0, 36),
                        step(4545, 31.0, 2047),
                    ],
                ],
                20_000,
            ),
            // Sent on for longer than two of the longest ramps are told, among others.
            (
                vec![
                    vec![step(4078, 10.0, 0), step(4505, 30.0, 0)],
                    vec![
                        step(0, -27.0, 512),
                        step(19, -17.0, 2000),
                        step(58, 16.0, 2000),
                        step(58, -5.0, 1280),
                    ],
                    vec![
                        step(5024, -24.0, 1280),
                        step(5102, 12.0, 512),
                        step(5108, 5.0, 40),
                        step(5510, -25.0, 10),
                        step(5544, -4.0, 1280),
                        step(8581, -6.0, 512),
                    ],
                ],
                16_000,
            ),
            // It jumps right after the longest of ramps.
            (
                vec![vec![
                    step(0, -31.0, 0),
                    step(4000, 31.0, 0),
                    step(4039, -31.0, 2047),
                    step(6119, 0.0, 0),
                ]],
                20_000,
            ),
        ];
        for (objects, end) in &cases {
            for again in [true, false] {
                let of = |updates| Object {
                    updates,
                    left: false,
                };
                let stated: Vec<Object> = objects.iter().map(|k| of(&k[..])).collect();
                let stated = super::in_units(&stated, UNIT, *end, again, rounded);
                let off: f64 = missed(objects, &stated, *end, again).iter().sum();
                let said = |k: &Vec<Keyframe>| said(k);
                let stated: Vec<_> = stated.iter().map(said).collect();
                assert!(off < 1_500.0, "{again}, {off}: {stated:?}");
            }
        }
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
