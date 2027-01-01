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
//! seven, counting one for what moves on after a jump, has some joined, those that
//! keep the objects the least off their paths.
//! [`Moves::latest`] is the furthest any was taken.

use hz_ac4::oamd::{Level, MAX_RAMP, MAX_UPDATES, Object, Update, Zones};
use hz_ac4::{FRAME_LENGTH, METADATA_LEAD};
use hz_programme::path::{self, Path, Segment, State};
use hz_render::{Keyframe, Mode};
use std::collections::VecDeque;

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

/// What of an object goes in a straight line over a ramp: its position in the
/// stream's room, and its size.
type Place = [f64; 4];

fn place(object: &Object) -> Place {
    let [x, y, z] = object.position;
    [x, y, z, object.size[0]]
}

/// An object as it is, at another place.
fn put(object: &Object, [x, y, z, size]: Place) -> Object {
    Object {
        position: [x, y, z],
        size: [size; 3],
        ..*object
    }
}

/// The same place, but for the rounding of what is worked out twice.
fn same(a: Place, b: Place) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-9)
}

fn unchanged(a: &Object, b: &Object) -> bool {
    same(place(a), place(b)) && put(a, place(b)) == *b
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
    before: Vec<Place>,
    after: Vec<Object>,
    /// The least and the most each has been at meanwhile, in each direction.
    reach: Vec<[Place; 2]>,
    /// Whether an object is not where it had got to.
    jump: bool,
}

/// What the last cut of a frame goes on to: where everything has got to at the
/// next change there is, and its sample, counted from the start of that frame.
struct Onward {
    at: u64,
    before: Vec<Place>,
    /// Where the first cut of the next frame is, and the remainder of them all, if that
    /// is the change.
    first: Option<(u32, u32)>,
}

impl Cut {
    fn new(at: u32, span: (u32, u32), before: Vec<Place>, after: Vec<Object>) -> Self {
        let both = || before.iter().zip(&after).map(|(&a, b)| (a, place(b)));
        Self {
            at,
            span,
            jump: both().any(|(a, b)| !same(a, b)),
            reach: both().map(|(a, b)| around([a, a], [b, b])).collect(),
            before,
            after,
        }
    }

    /// Where the update of this and the next one, as one, is.
    fn joined_at(&self, next: &Cut) -> u32 {
        if next.jump && !self.jump {
            next.at
        } else {
            self.at
        }
    }

    /// This and the next one, as one.
    fn join(&mut self, next: Cut) {
        self.at = self.joined_at(&next);
        self.span.1 = next.span.1;
        for (reach, next) in self.reach.iter_mut().zip(next.reach) {
            *reach = around(*reach, next);
        }
        self.after = next.after;
        // What was on its way between the two is there at once.
        self.jump |= next.jump || self.displaced();
    }

    /// Whether an object is further from where it had got to than half the step
    /// its place is coded in.
    fn displaced(&self) -> bool {
        self.before.iter().zip(&self.after).any(|(before, after)| {
            let after = place(after);
            let steps = [62.0, 62.0, 15.0, 31.0];
            (0..4).any(|i| (before[i] - after[i]).abs() > 0.5 / steps[i])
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
                let path = Path::new(&keyframes);
                changes_of(&keyframes, &path, &mut changes);
                Walk {
                    path,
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
        let before = self.got_to(first);
        let after = self.walks.iter_mut().map(|walk| {
            path::advance(&walk.keyframes, &mut walk.next, &mut walk.state, last);
            let there = walk.path.segment(last, &mut walk.after).at(last);
            let state = &walk.state;
            object(there.position, state.mode, there.spread, state.importance)
        });
        let after = after.collect();
        Cut::new(at, span, before, after)
    }

    /// Where every object has got to at a sample of the master, before what
    /// changes there.
    fn got_to(&mut self, sample: u64) -> Vec<Place> {
        let walks = self.walks.iter_mut().map(|walk| {
            // The end of the stretch that holds the sample before.
            let segment = walk
                .path
                .segment(sample.saturating_sub(1), &mut walk.before);
            let there = segment.at(sample);
            place(&object(there.position, walk.state.mode, there.spread, 0.0))
        });
        walks.collect()
    }

    /// The changes to come before the end of the frame that starts here, as samples
    /// of it.
    fn samples(&self, start: u64) -> Vec<u32> {
        let changes = self.changes[self.next_change..].iter();
        let samples = changes.map(|change| change + u64::from(METADATA_LEAD) - start);
        let within = samples.take_while(|&sample| sample < FRAME);
        within.map(|sample| sample as u32).collect()
    }

    /// The cuts of the next frame. In one that is independent there is at
    /// least one.
    fn cuts(&mut self, independent: bool) -> Vec<Cut> {
        let frame = self.cut;
        self.cut += 1;
        let start = frame * FRAME;
        let samples = self.samples(start);
        self.next_change += samples.len();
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
            match cuts.first() {
                Some(first) => {
                    let stops = stops(&last, since, first.at, offset);
                    let moves = !still(&last, &first.before);
                    let whole = f64::from(since + first.at - last.at);
                    let [there, here] = stops.map(|stop| stop.filter(|_| moves));
                    if let Some(at) = there {
                        let way = f64::from(at - last.at) / whole;
                        self.ahead.push(on_the_way(&last, first, way, at));
                    }
                    if let Some(at) = here {
                        let way = f64::from(since + at - last.at) / whole;
                        let cut = on_the_way(&last, first, way, at);
                        cuts.insert(0, cut);
                    }
                }
                None => {
                    let at = if waiting(&last, since) {
                        last.at + GRID - FRAME_LENGTH
                    } else {
                        last.at
                    };
                    let cut = self.look(frame, at, (at, at));
                    if independent || !still(&last, &cut.before) {
                        cuts.push(cut);
                    }
                }
            }
            self.last = Some((of, last));
        }
        let onward = self.changes.get(self.next_change).copied();
        let following = self.samples(start + FRAME);
        let onward = onward.map(|change| Onward {
            at: change + u64::from(METADATA_LEAD) - start,
            before: self.got_to(change),
            first: following.first().map(|&first| {
                let offset = remainder(&following);
                (nearest(first, offset), offset)
            }),
        });
        let last = self.last.as_ref().map(|(_, last)| last);
        while updates_of(&cuts, last.filter(|_| !independent), onward.as_ref()) > MAX_UPDATES {
            let least = (1..cuts.len())
                .min_by(|&a, &b| {
                    let harm = |i| harm(&cuts, i, onward.as_ref());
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
        let mut say = |at: u32, ramp: u32, cut: &Cut, to: &[Place]| {
            let needed = independent && updates.is_empty();
            let Some(objects) = says(cut, to, said, needed) else {
                return;
            };
            updates.push(Update {
                at,
                ramp,
                lfe: lfe.then(Level::default),
                objects,
            });
        };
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
            match next.filter(|(next, _)| !still(cut, &next.before)) {
                None => {
                    let here: Vec<_> = cut.after.iter().map(place).collect();
                    say(cut.at, 0, cut, &here);
                }
                Some((next, then)) if !cut.jump => {
                    let (ramp, off) = ramp(cut.at, next, then);
                    latest = latest.max(off);
                    say(cut.at, ramp, cut, &next.before);
                }
                // An object jumps and one moves on from here, at once or
                // another: the jump first, and the move a step later.
                Some((next, then)) if moves_later(cut, u64::from(then)) => {
                    let (ramp, off) = ramp(cut.at + GRID, next, then);
                    latest = latest.max(cut.moved() + GRID).max(off);
                    let here: Vec<_> = cut.after.iter().map(place).collect();
                    say(cut.at, 0, cut, &here);
                    say(cut.at + GRID, ramp, cut, &next.before);
                }
                // No time for both: everything jumps to where it is going.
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

/// Whether what moves on from a jump, to a cut at `then`, starts a step after it:
/// there is time, and that is in the frame.
fn moves_later(cut: &Cut, then: u64) -> bool {
    then > u64::from(cut.at + GRID) && cut.at + GRID < FRAME_LENGTH
}

/// Whether a jump has no room left in its frame for the move after it, which then
/// starts in the next one.
fn waiting(last: &Cut, since: u32) -> bool {
    last.jump && since == FRAME_LENGTH && last.at + GRID >= FRAME_LENGTH
}

/// Where a move from the last cut stops on its way to the first one of a frame that
/// starts `since` samples after that of the last: in the frame of the last, and in
/// this one.
fn stops(last: &Cut, since: u32, first: u32, offset: u32) -> [Option<u32>; 2] {
    // The first sample this frame can name is further from the last cut than a ramp
    // lasts. That cut is then the only one of its frame, being before a step into it,
    // so there is room for one a step later. After a jump, the move starts there as it
    // is.
    let short = since == FRAME_LENGTH && offset > last.at && !last.jump;
    // As far after the last cut as a ramp lasts.
    let furthest = last.at.saturating_sub(offset) / GRID * GRID + offset;
    let waiting = waiting(last, since);
    let at = if waiting { offset } else { furthest };
    let needed = waiting || since + first > last.at + MAX_RAMP;
    [
        short.then_some(last.at + GRID),
        (needed && first > at).then_some(at),
    ]
}

/// The objects of a cut, each at the place it is to get to; none where that is what
/// was said, unless it has to be again.
fn says(cut: &Cut, to: &[Place], said: &mut Vec<Object>, needed: bool) -> Option<Vec<Object>> {
    let objects = cut.after.iter().zip(to);
    let objects: Vec<Object> = objects.map(|(object, &to)| put(object, to)).collect();
    let again =
        said.len() == objects.len() && said.iter().zip(&objects).all(|(a, b)| unchanged(a, b));
    if again && !needed {
        return None;
    }
    said.clone_from(&objects);
    Some(objects)
}

/// How many updates [`Moves::frame`] makes of these cuts, `last` being the one before
/// them, if they need not say again what holds. One that [`stops`] adds later to a
/// frame of one cut is not among them.
fn updates_of(cuts: &[Cut], last: Option<&Cut>, onward: Option<&Onward>) -> usize {
    // What the one before says: where everything has got to by the first of these.
    let mut said = Vec::new();
    if let (Some(last), Some(first)) = (last, cuts.first()) {
        says(last, &first.before, &mut said, true);
    }
    let mut count = 0;
    for (index, cut) in cuts.iter().enumerate() {
        let next = match cuts.get(index + 1) {
            Some(next) => Some((&next.before, u64::from(next.at))),
            None => onward.map(|onward| (&onward.before, onward.at)),
        };
        let mut say = |to: &[Place]| {
            count += usize::from(says(cut, to, &mut said, false).is_some());
        };
        let moves = next.filter(|(before, _)| !still(cut, before));
        if moves.is_none_or(|(_, then)| cut.jump && moves_later(cut, then)) {
            say(&cut.after.iter().map(place).collect::<Vec<_>>());
        }
        if let Some((before, _)) = moves {
            let first = onward.and_then(|onward| onward.first);
            let straight = index + 1 < cuts.len()
                || first.is_some_and(|(first, offset)| {
                    stops(cut, FRAME_LENGTH, first, offset) == [None; 2]
                });
            if straight {
                say(before);
            } else {
                // To a place on the way, which has not been said.
                count += 1;
            }
        }
    }
    count
}

/// What joining the cut at `index` to the one before it costs: the most any object is
/// kept off its path, in place or size, times the samples it is for. That is how
/// far it gets over the two, there and back too, for all they stand for, cuts joined
/// before included; and the move before or after them, which then takes longer. What
/// is off for over half a frame is joined last.
fn harm(cuts: &[Cut], index: usize, onward: Option<&Onward>) -> f64 {
    let (cut, next) = (&cuts[index - 1], &cuts[index]);
    let long = f64::from(next.span.1 - cut.span.0 + 1);
    let late = f64::from(cut.joined_at(next) - cut.at);
    let early = f64::from(next.at - cut.joined_at(next));
    let before = index.checked_sub(2).map(|i| &cuts[i]);
    let then = match cuts.get(index + 1) {
        Some(then) => Some((&then.before, f64::from(then.at))),
        None => onward.map(|onward| (&onward.before, onward.at as f64)),
    };
    let half = f64::from(FRAME_LENGTH / 2);
    let (mut most, mut told) = (0.0f64, false);
    for object in 0..cut.before.len() {
        let [low, high] = around(cut.reach[object], next.reach[object]);
        let from = before.map(|before| (place(&before.after[object]), before.at));
        let to = then.map(|(then, at)| (then[object], at));
        let (arrives, leaves) = (cut.before[object], place(&next.after[object]));
        for i in 0..4 {
            let far = high[i] - low[i];
            // A move that starts early or ends late is off by a triangle.
            let mut moved = 0.0;
            let mut off = |way: f64, by: f64, lasts: f64| {
                moved += way.abs() * by / 2.0;
                told |= by > half && way.abs() * by / (lasts + by) > 1e-3;
            };
            if let Some((from, at)) = from {
                off(arrives[i] - from[i], late, f64::from(cut.at - at));
            }
            if let Some((to, at)) = to {
                off(to[i] - leaves[i], early, at - f64::from(next.at));
            }
            most = most.max(far * long + moved);
            told |= far > 1e-3 && long > half;
        }
    }
    // Among those where nothing changes, the closest.
    (most + 1e-6 * long) * if told { 1e6 } else { 1.0 }
}

/// The least and the most of both.
fn around([low, high]: [Place; 2], [a, b]: [Place; 2]) -> [Place; 2] {
    let all = [0, 1, 2, 3];
    [
        all.map(|i| low[i].min(a[i])),
        all.map(|i| high[i].max(b[i])),
    ]
}

/// Whether nothing moves from a cut to where everything has got to at the next.
fn still(from: &Cut, to: &[Place]) -> bool {
    let places = from.after.iter().map(place);
    places.zip(to).all(|(from, &to)| same(from, to))
}

/// A cut at `at`, `way` of the way along the straight line from one to the
/// other.
fn on_the_way(from: &Cut, to: &Cut, way: f64, at: u32) -> Cut {
    let after = from.after.iter().zip(&to.before).map(|(object, to)| {
        let start = place(object);
        let there = [0, 1, 2, 3].map(|i| start[i] + (to[i] - start[i]) * way);
        put(object, there)
    });
    let after: Vec<Object> = after.collect();
    let before = after.iter().map(place).collect();
    Cut::new(at, (at, at), before, after)
}

/// The samples at which an element moves otherwise than before, or renders
/// otherwise, in the stream: its gain is on the samples, and what of it is not
/// [`carried`] is nowhere. An update that says again what holds, or has a move go
/// on as it does, is none.
fn changes_of(keyframes: &[Keyframe], path: &Path, changes: &mut Vec<u64>) {
    let renders = |k: &Keyframe| object([0.0; 3], k.mode, 0.0, k.importance);
    let mut hint = 0;
    let mut turns = |at: u64| {
        let (here, goes) = course(path.segment(at, &mut hint), at);
        // Before the programme, nothing moves.
        let before = at.checked_sub(1);
        let (was, went) = before.map_or((here, [0.0; 4]), |before| {
            course(path.segment(before, &mut hint), at)
        });
        !same(was, here) || !same(went, goes)
    };
    // Of those at one sample, the last says how it renders from there.
    let moments = keyframes.chunk_by(|a, b| a.sample_pos == b.sample_pos);
    let mut moments = moments.filter_map(<[_]>::last).peekable();
    let mut was = keyframes.first();
    while let Some(keyframe) = moments.next() {
        let at = keyframe.sample_pos;
        // What is said at the first sample holds before it.
        let other = at > 0 && was.map(renders) != Some(renders(keyframe));
        if other || turns(at) {
            changes.push(at);
        }
        let end = at.saturating_add(u64::from(keyframe.ramp_samples));
        let next = moments.peek().map_or(u64::MAX, |k| k.sample_pos);
        if end > at && end <= next && turns(end) {
            changes.push(end);
        }
        was = Some(keyframe);
    }
}

/// Where a stretch of a path has an object at a sample, and how far it takes it over
/// the longest ramp there is: nowhere in a direction in which the stream has it stay.
fn course(stretch: &Segment, at: u64) -> (Place, Place) {
    let place = |s: State| place(&object(s.position, Mode::default(), s.spread, 0.0));
    let (from, to) = (place(stretch.from), place(stretch.to));
    let values = |s: State| [s.position[0], s.position[1], s.position[2], s.spread];
    let (start, stop) = (values(stretch.from), values(stretch.to));
    let ramps = (stretch.end - stretch.start) as f64 / f64::from(MAX_RAMP);
    let goes = [0, 1, 2, 3].map(|i| {
        let stays = from[i] == to[i];
        if stays {
            0.0
        } else {
            (stop[i] - start[i]) / ramps
        }
    });
    (place(stretch.at(at)), goes)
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

/// The updates of a fold's elements, whose blocks are a frame long: each goes
/// in a straight line through a block, to where the fold has it at the end.
pub struct Blocks {
    /// How far the metadata is ahead of the blocks, in samples.
    lead: u32,
    /// The objects of the frames whose sound a decoder's metadata is not at yet:
    /// it is that many whole frames ahead of what goes in.
    waiting: VecDeque<Vec<Object>>,
    said: Vec<Object>,
    frames: u64,
    /// Those that are done with, to be used again.
    spare: Vec<Vec<Object>>,
}

impl Blocks {
    /// A block's first sample is `lead` after the first that the metadata given
    /// with it is about: [`METADATA_LEAD`] if it is the block of the frame.
    pub fn new(lead: u32) -> Self {
        Self {
            lead,
            waiting: VecDeque::new(),
            said: Vec::new(),
            frames: 0,
            spare: Vec::new(),
        }
    }

    /// The updates of the next frame: `objects` as they are at its block's end. They go
    /// in the place of those of a frame that is done with.
    pub fn frame(
        &mut self,
        objects: impl Iterator<Item = Object>,
        independent: bool,
        lfe: bool,
        into: &mut Vec<Update>,
    ) {
        self.spare.extend(into.drain(..).map(|done| done.objects));
        let mut next = self.spare.pop().unwrap_or_default();
        next.clear();
        next.extend(objects);
        let ahead = u64::from(self.lead / FRAME_LENGTH);
        // The first block's elements start where they are.
        let (at, ramp) = match self.frames <= ahead {
            true => (0, 0),
            false => (self.lead % FRAME_LENGTH, FRAME_LENGTH),
        };
        if self.frames == 0 {
            self.waiting.extend((0..ahead).map(|_| next.clone()));
        }
        self.waiting.push_back(next);
        let objects = self.waiting.pop_front().expect("one just put in");
        self.frames += 1;
        if !independent && self.said == objects {
            self.spare.push(objects);
            return;
        }
        self.said.clone_from(&objects);
        into.push(Update {
            at,
            ramp,
            lfe: lfe.then(Level::default),
            objects,
        });
    }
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
        2.0 * followed(updates, time, |update| update.objects[index].position[0]) - 1.0
    }

    /// The same of its size.
    fn size(updates: &[(i64, Update)], index: usize, time: i64) -> f64 {
        followed(updates, time, |update| update.objects[index].size[0])
    }

    fn followed(updates: &[(i64, Update)], time: i64, of: impl Fn(&Update) -> f64) -> f64 {
        let mut x = of(&updates[0].1);
        for (n, (at, update)) in updates.iter().enumerate() {
            if *at > time {
                break;
            }
            let end = updates.get(n + 1).map_or(time, |next| next.0.min(time));
            let way = match update.ramp {
                0 => 1.0,
                ramp => ((end - at) as f64 / f64::from(ramp)).min(1.0),
            };
            x += (of(update) - x) * way;
        }
        x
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

    /// Whether the object moves or not, and where another event cuts the ramp short.
    #[test]
    fn a_size_goes_in_a_line_over_its_ramp() {
        let sized = |at, ramp, x, spread| Keyframe {
            spread,
            ..keyframe(at, ramp, x)
        };
        for x in [0.0, 1.0] {
            let master = vec![vec![
                sized(0, 0, 0.0, 0.0),
                sized(3200, 4096, x, 1.0),
                sized(5248, 1024, x, 0.0),
            ]];
            let (updates, latest) = updates(&master, 6);
            for time in (0..8000i64).step_by(32) {
                let grown = (time - 3200).clamp(0, 2048) as f64 / 4096.0;
                let there = grown * (1.0 - (time - 5248).clamp(0, 1024) as f64 / 1024.0);
                let off = (size(&updates, 0, time) - there).abs();
                assert!(off < 1e-9, "{off} at {time}, to {x}");
            }
            assert_eq!(latest, 0);
        }
    }

    /// Nothing moves on after the last, and where a ramp has ended needs no update.
    #[test]
    fn as_many_moves_as_a_frame_takes_are_all_there() {
        let start = 2 * FRAME - u64::from(METADATA_LEAD);
        let x = |n: u64| if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        let jumps = (0..7).map(|n| keyframe(start + 256 * n, 0, x(n)));
        let ramps = (0..7).map(|n| keyframe(start + 288 * n, 128, x(n)));
        for (moves, every) in [
            (jumps.collect::<Vec<_>>(), 256),
            (ramps.collect::<Vec<_>>(), 288),
        ] {
            let master = vec![[keyframe(0, 0, -1.0)].into_iter().chain(moves).collect()];
            let (updates, latest) = updates(&master, 6);
            assert_eq!(latest, 0);
            for n in 0..7 {
                let end = (start + every * n) as i64 + 128;
                assert_eq!(heard(&updates, 0, end), x(n), "{n}, {every} apart");
            }
        }
    }

    /// The last two jumps, as one, go nowhere, and what moves on then is one update.
    #[test]
    fn jumps_that_cancel_out_leave_room_for_the_others() {
        let start = 2 * FRAME - u64::from(METADATA_LEAD);
        let at = [0, 256, 512, 768, 1024, 1280, 1664, 1696];
        let jumps = at.into_iter().enumerate().map(|(n, at)| {
            let x = if n % 2 == 0 { 1.0 } else { -1.0 };
            keyframe(start + at, 0, x)
        });
        let master = vec![
            [keyframe(0, 0, -1.0)].into_iter().chain(jumps).collect(),
            vec![keyframe(0, 0, 0.0), keyframe(start + 1696, 1024, 1.0)],
        ];
        let (updates, _) = updates(&master, 6);
        for (n, at) in at.into_iter().enumerate().take(6) {
            let x = if n % 2 == 0 { 1.0 } else { -1.0 };
            assert_eq!(heard(&updates, 0, (start + at) as i64 + 128), x, "{n}");
        }
    }

    /// Where what the last one goes on to is past the next frame's first update, that is
    /// on the way there: one more to say, though the end of it was said already.
    #[test]
    fn a_move_into_the_next_frame_has_its_update_counted() {
        let start = 2 * FRAME - u64::from(METADATA_LEAD);
        for (from, ramp) in [(2020, 1024), (2032, 4096)] {
            let jumps = (0..7).map(|n| {
                let x = if n % 2 == 0 { 1.0 } else { -1.0 };
                keyframe(start + 256 * n, 0, x)
            });
            let last = [
                keyframe(start + 2016, 0, -1.0),
                keyframe(start + from, ramp, 1.0),
            ];
            let first = [keyframe(0, 0, -1.0)];
            let master = vec![first.into_iter().chain(jumps).chain(last).collect()];
            let (updates, _) = updates(&master, 8);
            assert_eq!(heard(&updates, 0, 20_000), 1.0);
        }
    }

    /// A ramp that is turned back at once, before it has got anywhere, is no update.
    #[test]
    fn a_ramp_turned_back_at_once_leaves_room_for_the_others() {
        let start = 2 * FRAME - u64::from(METADATA_LEAD);
        let at = [0, 128, 384, 640, 896, 1152, 1408];
        let x = |n: usize| if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        let jumps = at.iter().enumerate();
        let jumps = jumps.map(|(n, at)| keyframe(start + at, 0, x(n)));
        let turned = [
            keyframe(start + 1792, 1024, -1.0),
            keyframe(start + 1800, 1024, 1.0),
        ];
        let first = [keyframe(0, 0, -1.0)];
        let master = vec![first.into_iter().chain(jumps).chain(turned).collect()];
        let (updates, _) = updates(&master, 6);
        for (n, at) in at.iter().enumerate() {
            assert_eq!(heard(&updates, 0, (start + at) as i64 + 64), x(n), "{n}");
        }
    }

    /// Changes at any distance, and many where a frame ends: [`updates`] holds each
    /// frame to what it takes.
    #[test]
    fn no_frame_has_more_than_it_takes() {
        let mut state = 7u64;
        let mut below = |limit: u64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005);
            state = state.wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % limit
        };
        for round in 0..2000 {
            let step = [1, 16, 32, 256][round % 4];
            let master: Vec<Vec<Keyframe>> = (0..1 + round % 3)
                .map(|_| {
                    let (mut at, mut events) = (0, Vec::new());
                    while at < 6 * FRAME {
                        let ramp = [0, 0, 32, 1024, 4096][below(5) as usize];
                        let x = [-1.0, 0.0, 1.0][below(3) as usize];
                        events.push(keyframe(at, ramp, x));
                        at += step * (1 + below(8));
                        if below(4) == 0 {
                            at = at.next_multiple_of(FRAME) + 1023 - 64 + below(96);
                        }
                    }
                    events
                })
                .collect();
            updates(&master, 9);
        }
    }

    /// What holds is a place to keep too: a move after it would start with it.
    #[test]
    fn a_move_after_a_hold_does_not_start_with_it() {
        let start = 2 * FRAME - u64::from(METADATA_LEAD);
        for out in [false, true] {
            // There and back at first, or a ramp that ends.
            let first = if out {
                vec![keyframe(start, 0, 1.0), keyframe(start + 128, 0, -1.0)]
            } else {
                vec![keyframe(start, 256, -1.0)]
            };
            let back = keyframe(start + 1408, 96, 1.0);
            let jumps = (0..4).map(|n| {
                let x = if n % 2 == 0 { 0.0 } else { 1.0 };
                keyframe(start + 1600 + 96 * n, 0, x)
            });
            let at = if out { -1.0 } else { 1.0 };
            let moves = first.into_iter().chain([back]).chain(jumps);
            let master = vec![[keyframe(0, 0, at)].into_iter().chain(moves).collect()];
            let (updates, latest) = updates(&master, 5);
            for time in (start + 300..start + 1408).step_by(32) {
                assert_eq!(heard(&updates, 0, time as i64), -1.0, "{time}, {out}");
            }
            assert!(latest < 300, "{latest}, {out}");
        }
    }

    /// Nine busy objects, more changes than frames carry: each size is
    /// within those the master has over half a frame around.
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
            let (path, mut hint) = (Path::new(events), 0);
            for (n, pair) in updates.windows(2).enumerate() {
                let (time, until) = (pair[0].0, pair[1].0);
                if time < 4096 || time > end as i64 - 8192 {
                    continue;
                }
                let heard = size(&updates[n.saturating_sub(4)..n + 2], index, until - 1);
                let around = (until - 1 - 1024..until + 1024).step_by(16);
                let sizes = around.map(|t| path.segment(t as u64, &mut hint).at(t as u64).spread);
                let (low, high) = sizes.fold((1.0f64, 0.0f64), |(a, b), s| (a.min(s), b.max(s)));
                assert!(
                    (low - 0.02..=high + 0.02).contains(&heard),
                    "object {index} of size {heard} at {until}, not {low} to {high}"
                );
            }
        }
    }

    /// The screen factor and zones without a snap are not in the stream: where they
    /// change, what moves is not cut.
    #[test]
    fn what_the_stream_does_not_say_cuts_nothing() {
        let with = |mode: Mode| {
            let other = Keyframe {
                mode,
                ..keyframe(3216, 0, 0.0)
            };
            let moving = vec![keyframe(0, 0, -1.0), keyframe(3200, 64, 1.0)];
            updates(&[moving, vec![keyframe(0, 0, 0.0), other]], 4)
        };
        let free = Mode::default();
        let screen = Some((3, 1));
        let (alone, latest) = with(free);
        assert_eq!(latest, 0);
        assert!(
            alone
                .iter()
                .any(|(at, update)| (*at, update.ramp) == (3200, 64))
        );
        for mode in [Mode { screen, ..free }, Mode { zones: 2, ..free }] {
            let (updates, latest) = with(mode);
            assert_eq!(latest, 0, "{mode:?}");
            assert!(updates == alone, "{mode:?}");
        }
        // With a snap the zones are said, and the move is cut there.
        let snap = Mode {
            snap: true,
            zones: 2,
            ..free
        };
        assert!(with(snap).0.len() > alone.len());
    }

    /// An object that stays where it is and renders otherwise does so at once, however
    /// long its ramp: what moves where that would end is not cut. One stopped on its
    /// way goes on to the end of the ramp it is given.
    #[test]
    fn a_change_that_does_not_move_has_no_end() {
        let snap = Mode {
            snap: true,
            ..Mode::default()
        };
        let low = Mode {
            elevation: false,
            ..Mode::default()
        };
        let still = keyframe(3200, 240, 0.0);
        for change in [
            Keyframe {
                mode: snap,
                ..still
            },
            Keyframe { mode: low, ..still },
            Keyframe {
                importance: 0.5,
                ..still
            },
        ] {
            let moving = vec![keyframe(0, 0, -1.0), keyframe(3424, 64, 1.0)];
            let master = [moving, vec![keyframe(0, 0, 0.0), change]];
            let (updates, latest) = updates(&master, 4);
            assert_eq!(latest, 0, "{change:?}");
            for (time, there) in [(3424, -1.0), (3456, 0.0), (3488, 1.0)] {
                assert_eq!(heard(&updates, 0, time), there, "{change:?} at {time}");
            }
        }
        let stopped = Keyframe {
            mode: snap,
            ..keyframe(3200, 256, 1.0)
        };
        let master = [vec![
            keyframe(0, 0, -1.0),
            keyframe(3072, 256, 1.0),
            stopped,
        ]];
        let (updates, _) = updates(&master, 4);
        for (time, there) in [(3200, 0.0), (3328, 0.5), (3456, 1.0)] {
            assert_eq!(heard(&updates, 0, time), there, "stopped, at {time}");
        }
    }

    /// Nor has one that stops a move where the object is by then, in place or in size.
    #[test]
    fn a_move_stopped_where_it_is_has_no_other_end() {
        let sized = |at, ramp, spread| Keyframe {
            spread,
            ..keyframe(at, ramp, -1.0)
        };
        let placed = [(0, 0, -1.0), (3072, 256, 1.0), (3200, 240, 0.0)];
        let stopped = [
            placed.map(|(at, ramp, x)| keyframe(at, ramp, x)),
            placed.map(|(at, ramp, x)| sized(at, ramp, (x + 1.0) / 2.0)),
        ];
        for stopped in stopped {
            let moving = vec![keyframe(0, 0, -1.0), keyframe(3424, 64, 1.0)];
            let (updates, latest) = updates(&[moving, stopped.to_vec()], 4);
            assert_eq!(latest, 0);
            for (time, there) in [(3424, -1.0), (3456, 0.0), (3488, 1.0)] {
                assert_eq!(heard(&updates, 0, time), there, "at {time}");
            }
            for (time, way) in [(3072, 0.0), (3136, 0.25), (3200, 0.5), (3440, 0.5)] {
                let is = (heard(&updates, 1, time) + 1.0) / 2.0;
                let is = is.max(size(&updates, 1, time));
                assert_eq!(is, way, "stopped, at {time}");
            }
        }
    }

    /// Nor does an event that has a move go on as it does change anything, whether it
    /// comes on the way or takes over where the last one ends.
    #[test]
    fn a_move_that_goes_on_is_not_cut() {
        let sized = |at, ramp, spread| Keyframe {
            spread,
            ..keyframe(at, ramp, -1.0)
        };
        let on = [(0, 0, -1.0), (3072, 512, 1.0), (3440, 144, 1.0)];
        let after = [(0, 0, -1.0), (3072, 368, 0.4375), (3440, 144, 1.0)];
        for goes in [on, after] {
            let all = [
                goes.map(|(at, ramp, x)| keyframe(at, ramp, x)),
                goes.map(|(at, ramp, x)| sized(at, ramp, (x + 1.0) / 2.0)),
            ];
            for goes in all {
                let moving = vec![keyframe(0, 0, -1.0), keyframe(3424, 64, 1.0)];
                let (updates, latest) = updates(&[moving, goes.to_vec()], 4);
                assert_eq!(latest, 0);
                for (time, there) in [(3424, -1.0), (3456, 0.0), (3488, 1.0)] {
                    assert_eq!(heard(&updates, 0, time), there, "at {time}");
                }
                for (time, way) in [(3072, 0.0), (3328, 0.5), (3456, 0.75), (3584, 1.0)] {
                    let is = (heard(&updates, 1, time) + 1.0) / 2.0;
                    let is = is.max(size(&updates, 1, time));
                    assert!((is - way).abs() < 1e-9, "{is} at {time}");
                }
            }
        }
    }

    /// Nor does what is taken back at the sample it is said at, and what is said at the
    /// first sample is how it starts.
    #[test]
    fn of_what_is_said_at_one_sample_the_last_holds() {
        let snaps = |at, snap| Keyframe {
            mode: Mode {
                snap,
                ..Mode::default()
            },
            ..keyframe(at, 0, 0.0)
        };
        let back = [snaps(0, false), snaps(3216, true), snaps(3216, false)];
        let first = [snaps(0, true), snaps(0, false)];
        for still in [back.to_vec(), first.to_vec()] {
            for from in [5, 3200] {
                let moving = vec![keyframe(0, 0, -1.0), keyframe(from, 64, 1.0)];
                let (updates, latest) = updates(&[moving, still.clone()], 4);
                assert_eq!(latest, 0);
                let from = from as i64;
                for (time, there) in [(from, -1.0), (from + 32, 0.0), (from + 64, 1.0)] {
                    assert_eq!(heard(&updates, 0, time), there, "at {time}");
                }
                assert!(updates.iter().all(|(_, u)| !u.objects[1].snap));
            }
        }
        let late = vec![snaps(3200, true), snaps(3200, false)];
        let (updates, _) = updates(&[late], 4);
        let snaps = |time| updates.iter().rfind(|u| u.0 <= time).unwrap().1.objects[0].snap;
        assert_eq!([snaps(3199), snaps(3200)], [true, false]);
    }

    #[test]
    fn what_holds_is_said_only_where_decoding_can_start() {
        let still = vec![vec![keyframe(0, 0, 0.5), keyframe(9000, 512, 0.5)]];
        let (updates, _) = updates(&still, 49);
        assert_eq!(updates.len(), 3);
    }

    #[test]
    fn a_folds_blocks_go_across_the_samples_they_were_read_from() {
        let there = |x| vec![object([x, 0.0, 0.0], Mode::default(), 0.0, 1.0)];
        let mut blocks = Blocks::new(METADATA_LEAD);
        // In the place of another frame's, which are not in it.
        let mut frame = |x, independent| {
            let objects = there(0.3);
            let (at, ramp, lfe) = (7, 7, None);
            let mut said = vec![Update {
                at,
                ramp,
                lfe,
                objects,
            }];
            blocks.frame(there(x).into_iter(), independent, false, &mut said);
            said
        };
        let first = frame(0.0, true);
        assert_eq!((first[0].at, first[0].ramp), (0, 0));
        // The second block's place, in the frame it is heard in: from sample
        // 2048 of the master to the block's end.
        assert!(frame(1.0, false).is_empty());
        let second = frame(1.0, false);
        let at = 2 * FRAME_LENGTH + second[0].at - METADATA_LEAD;
        assert_eq!((at, second[0].ramp), (FRAME_LENGTH, FRAME_LENGTH));
        assert_eq!(second[0].objects, there(1.0));
        assert!(frame(1.0, false).is_empty());
        assert_eq!(frame(1.0, true).len(), 1);
    }

    /// Blocks on the metadata's own clock are in the frame they are given with.
    #[test]
    fn a_block_the_metadata_is_not_ahead_of_does_not_wait() {
        let there = |x| vec![object([x, 0.0, 0.0], Mode::default(), 0.0, 1.0)];
        let mut blocks = Blocks::new(0);
        for (block, ramp) in [(0, 0), (1, FRAME_LENGTH), (2, FRAME_LENGTH)] {
            let place = there(f64::from(block) / 2.0);
            let mut said = Vec::new();
            blocks.frame(place.clone().into_iter(), block == 0, false, &mut said);
            assert_eq!((said[0].at, said[0].ramp), (0, ramp));
            assert_eq!(said[0].objects, place);
        }
    }
}
