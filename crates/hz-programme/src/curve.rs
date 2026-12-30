//! The movement behind a path that was rounded to a grid.
//!
//! A payload codes a position on a coarse grid, one part in 62 of the room
//! across it and one in 15 up it, and states an update when the code changes.
//! A slow movement read back from one is therefore a staircase: the object
//! stands still, crosses one step in one ramp, and stands still again. What
//! was mixed was a movement that did neither. This module looks for the
//! movement and puts it back.
//!
//! # What it may not do
//!
//! **It never leaves the path that was played by more than
//! [`Settings::tolerance`] of a step**, on any axis, at any sample. Half a
//! step is what the rounding took; the rest is for drawing the curve. That one bound is what
//! keeps a corner a corner and a stop a stop, and it holds by construction
//! rather than by a check afterwards: see [`chords`].
//!
//! Within it, the path chosen is the one that accelerates least. A straight
//! line does not accelerate at all, so a movement a line explains becomes that
//! line, and only one that no line explains is bent.
//!
//! # What it leaves alone
//!
//! Everything it is not sure of, update for update as it came:
//!
//! - an object whose positions are not on the grid, which nobody rounded;
//! - a jump, a silence, a change of rendering mode, an update that takes
//!   effect at once: a movement stops on one side of these and another starts
//!   on the other;
//! - a stop, which is a hold much longer than the pace around it accounts
//!   for — see [`Settings::pause`];
//! - an object with a gain or a size that is not a finite number;
//! - an axis that moved by fewer than [`Settings::least_range`] steps in all,
//!   which is a value trembling between two codes and not a movement;
//! - a movement that would come out hardly more even than it went in — see
//!   [`Settings::evenness`].
//!
//! The gain an object plays at, its size, its importance and its mode are the
//! source's at every sample, whatever happens to its position.
//!
//! # One axis at a time
//!
//! The rounding is done to each axis on its own, so it is undone on each axis
//! on its own. A path that turns a corner in the room is one axis stopping and
//! another starting, and neither knows about the other.

use crate::path::{Path, Segment, State};
use hz_render::Keyframe;

/// The steps a delivery payload rounds a position to, in the master's own
/// coordinates: 62 across a room two wide, 15 up a room one high.
pub const PAYLOAD_GRID: [f64; 3] = [2.0 / 62.0, 2.0 / 62.0, 1.0 / 15.0];

/// What counts as one movement, and how far it may be moved.
///
/// Distances are in steps of the grid, times in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The step each axis was rounded to.
    pub grid: [f64; 3],
    /// How far from the path played the new one may go: the half step that
    /// rounding takes, and [`Settings::chord`] on top of it. With less than
    /// the half there are movements no path within it explains; with more the
    /// path starts cutting corners that were there.
    pub tolerance: f64,
    /// The part of `tolerance` spent on drawing the curve with straight
    /// lines, which is all an update can say.
    pub chord: f64,
    /// How strongly the path keeps to the middle of what the tolerance
    /// allows, against accelerating less. Measured: see `cargo xtask curves`.
    pub centring: f64,
    /// A hold this many times longer than the pace on either side of it is a
    /// stop, when the movement carries on the same way after it…
    pub pause: f64,
    /// …and when it comes back, where a hold is longer without being a stop:
    /// anything that turns round is slowest where it turns.
    pub pause_turning: f64,
    /// No hold shorter than this is a stop.
    pub shortest_pause: f64,
    /// And every hold longer than this is one.
    pub longest_hold: f64,
    /// A move of more steps than this, taken at once and out of proportion
    /// with the moves next to it, is a jump.
    pub jump: f64,
    /// How much of the unevenness of the path played the new one may keep and
    /// still be worth having: the changes of its velocity, added up, over the
    /// changes of the other's. A movement the grid broke up keeps a tenth of
    /// it or less; one that is all edits, or too fast for the grid to have
    /// troubled, keeps most of it, and is better left as it is.
    pub evenness: f64,
    /// The fewest moves, and the fewest steps from end to end, that make a
    /// movement on an axis.
    pub least_moves: usize,
    pub least_range: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            grid: PAYLOAD_GRID,
            tolerance: 0.55,
            chord: 0.05,
            centring: 0.01,
            pause: 3.5,
            pause_turning: 6.0,
            shortest_pause: 0.128,
            longest_hold: 2.0,
            jump: 6.0,
            evenness: 0.5,
            least_moves: 3,
            least_range: 2.0,
        }
    }
}

/// An object's updates with the grid taken out of them, and what was done.
#[derive(Debug, Clone, PartialEq)]
pub struct Curved {
    pub keyframes: Vec<Keyframe>,
    /// The stretches that were redrawn, in samples, in order and apart.
    /// Outside them every update is the source's own.
    pub redrawn: Vec<(u64, u64)>,
    /// Movements redrawn, counted on each axis.
    pub movements: usize,
    /// Movements found and then left as they were, because the redrawn path
    /// went back and forth more than the one played or was hardly more even.
    pub refused: usize,
}

/// How far off the grid a position may be and still be on it, in steps: what
/// a coordinate written to three decimals is off by.
const ON_GRID: f64 = 0.02;

/// Fewer moves than this have no pace, whatever [`Settings::least_moves`]
/// says.
const LEAST_MOVES: usize = 2;

/// The longest ramp an update can ask for.
const LONGEST_RAMP: u64 = u32::MAX as u64;

/// Two blocks of the payload's own clock, the longest a jump takes, in
/// samples at the rates up to 48 kHz. The clock counts samples there, and
/// twice and four times as many at the rates twice and four times as high.
const AT_ONCE: u64 = 3072;

/// Take the steps of a grid out of an object's path.
///
/// `keyframes` are one object's, whole: a movement is recognised by what comes
/// after it as much as by what came before. An object with a gain or a size that
/// is not a number has no path to speak of, and is left alone.
pub fn curve(keyframes: &[Keyframe], sample_rate: u32, settings: &Settings) -> Curved {
    let mut curved = Curved {
        keyframes: keyframes.to_vec(),
        redrawn: Vec::new(),
        movements: 0,
        refused: 0,
    };
    let room = settings.tolerance > settings.chord && settings.chord >= 0.0;
    if !room
        || keyframes.len() < settings.least_moves.max(LEAST_MOVES)
        || !keyframes
            .iter()
            .all(|k| k.gain.is_finite() && k.spread.is_finite())
        || !on_grid(keyframes, &settings.grid)
    {
        return curved;
    }
    let mut keyframes = keyframes.to_vec();
    keyframes.sort_by_key(|k| k.sample_pos);
    let path = Path::new(&keyframes);
    let segments = path.segments();
    let rate = f64::from(sample_rate);
    let passing = passing(&keyframes);
    let cuts = cuts(&keyframes, segments, &passing, sample_rate, settings);

    let floor = if keyframes.iter().all(|k| k.position[2] >= 0.0) {
        0.0
    } else {
        -1.0
    };
    let mut pieces: [Vec<Piece>; 3] = Default::default();
    for (axis, pieces) in pieces.iter_mut().enumerate() {
        let line = Axis {
            segments,
            passing: &passing,
            axis,
            step: settings.grid[axis],
            room: [if axis == 2 { floor } else { -1.0 }, 1.0],
        };
        // The first update is where the object is before anything moves it,
        // whatever its ramp: it stays, and a movement starts after it.
        let first = keyframes[0].sample_pos.saturating_add(1);
        for movement in movements(&line, &cuts, first, rate, settings) {
            match redraw(&line, &movement, settings) {
                Some(piece) => pieces.push(piece),
                None => curved.refused += 1,
            }
        }
        curved.movements += pieces.len();
    }
    if curved.movements > 0 {
        curved.redrawn = stretches(segments, &pieces);
        curved.keyframes = restate(&keyframes, segments, &pieces, &curved.redrawn);
    }
    curved
}

fn on_grid(keyframes: &[Keyframe], grid: &[f64; 3]) -> bool {
    keyframes.iter().all(|k| {
        // Counted from the wall across the room and from the floor up it,
        // which is where the codes are counted from.
        let codes = [
            (k.position[0] + 1.0) / grid[0],
            (k.position[1] + 1.0) / grid[1],
            k.position[2] / grid[2],
        ];
        codes
            .iter()
            .all(|code| (code - code.round()).abs() <= ON_GRID)
    })
}

/// Where an update cuts short the ramp it finds under way, in order, and the
/// axes on which it sends the object where it was going already. The path has
/// a corner there, or none at all, and the object did not arrive anywhere.
fn passing(keyframes: &[Keyframe]) -> Vec<(u64, [bool; 3])> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(next) = keyframes.get(from) {
        // Of the updates of one sample, the last is the one that stands.
        let t = next.sample_pos;
        let to = from + keyframes[from..].partition_point(|k| k.sample_pos == t);
        if let Some(before) = from.checked_sub(1).map(|i| &keyframes[i])
            && before
                .sample_pos
                .saturating_add(u64::from(before.ramp_samples))
                > t
        {
            let after = &keyframes[to - 1];
            out.push((
                t,
                std::array::from_fn(|axis| after.position[axis] == before.position[axis]),
            ));
        }
        from = to;
    }
    out
}

/// The stretches no movement may reach into, in order. One of no length is an
/// instant that a movement may reach but not cross.
fn cuts(
    keyframes: &[Keyframe],
    segments: &[Segment],
    passing: &[(u64, [bool; 3])],
    sample_rate: u32,
    settings: &Settings,
) -> Vec<(u64, u64)> {
    let mut cuts = Vec::new();
    for (index, k) in keyframes.iter().enumerate() {
        let until = keyframes.get(index + 1).map_or(u64::MAX, |n| n.sample_pos);
        if k.mode.snap {
            // At the nearest speaker whatever its position says: there is no
            // path to draw.
            cuts.push((k.sample_pos, until));
        }
        if index > 0 {
            let before = &keyframes[index - 1];
            // An update with no ramp also ends the ramp it finds under way,
            // and the object is then somewhere else at once even when it is
            // sent where it was going.
            let under_way = before
                .sample_pos
                .saturating_add(u64::from(before.ramp_samples))
                > k.sample_pos;
            let elsewhere = State::of(k) != State::of(before);
            let at_once = k.ramp_samples == 0 && (elsewhere || under_way);
            if at_once {
                // The sample it takes effect on is its own: a movement after
                // it starts on the next, from where it put the object.
                cuts.push((k.sample_pos, k.sample_pos.saturating_add(1)));
            } else if k.mode != before.mode {
                cuts.push((k.sample_pos, k.sample_pos));
            }
        }
    }
    for s in segments {
        if s.from.gain == 0.0 && s.to.gain == 0.0 {
            cuts.push((s.start, s.end));
        }
    }

    // The jumps, which are the room's and not an axis's: an object that jumps
    // across the room while it creeps up it does not creep across the jump.
    let at_once = match sample_rate {
        0..=48_000 => AT_ONCE,
        48_001..=96_000 => 2 * AT_ONCE,
        _ => 4 * AT_ONCE,
    };
    struct Leap {
        start: u64,
        end: u64,
        by: [f64; 3],
    }
    let mut moving: Vec<Leap> = Vec::new();
    for s in segments.iter().filter(|s| !s.still()) {
        let by: [f64; 3] =
            std::array::from_fn(|i| (s.to.position[i] - s.from.position[i]) / settings.grid[i]);
        // A jump is one jump however many updates say so on the way.
        let widest = (0..3).fold(0, |w, i| if by[i].abs() > by[w].abs() { i } else { w });
        let restated = passing
            .binary_search_by_key(&s.start, |p| p.0)
            .is_ok_and(|i| passing[i].1[widest]);
        match moving.last_mut() {
            Some(last) if restated && last.end == s.start && s.end - last.start <= at_once => {
                last.end = s.end;
                for (sum, by) in last.by.iter_mut().zip(by) {
                    *sum += by;
                }
            }
            _ => moving.push(Leap {
                start: s.start,
                end: s.end,
                by,
            }),
        }
    }
    let size = |s: &Leap| s.by.iter().fold(0.0, |size: f64, by| size.max(by.abs()));
    for (index, s) in moving.iter().enumerate() {
        if s.end - s.start > at_once || size(s) <= settings.jump {
            continue;
        }
        let near = |other: Option<&Leap>| match other {
            Some(o) if o.start.max(s.start) - o.end.min(s.end) <= at_once => size(o),
            _ => 0.0,
        };
        let before = near(index.checked_sub(1).and_then(|i| moving.get(i)));
        let after = near(moving.get(index + 1));
        if size(s) > 2.5 * before.max(after) {
            cuts.push((s.start, s.end));
        }
    }
    cuts.sort_unstable();
    // Apart from each other, so that the last one to start is the last one to
    // end and a search by either finds it.
    let mut apart: Vec<(u64, u64)> = Vec::with_capacity(cuts.len());
    for cut in cuts {
        match apart.last_mut() {
            Some(last) if cut.0 <= last.1 => last.1 = last.1.max(cut.1),
            _ => apart.push(cut),
        }
    }
    apart
}

/// The path played, as one axis sees it.
struct Axis<'a> {
    segments: &'a [Segment],
    /// See [`passing`].
    passing: &'a [(u64, [bool; 3])],
    axis: usize,
    /// One step of the grid: everything below is counted in them.
    step: f64,
    room: [f64; 2],
}

impl Axis<'_> {
    fn ends(&self, s: &Segment) -> [f64; 2] {
        [s.from.position[self.axis], s.to.position[self.axis]]
    }

    /// The value at `t`, from the segment that ends there when one does.
    fn value(&self, t: u64) -> f64 {
        let index = self.segments.partition_point(|s| s.end < t);
        self.segments[index].at(t).position[self.axis]
    }

    /// The value at `t`, from the segment that starts there when one does:
    /// not the same where an update takes effect at once.
    fn value_after(&self, t: u64) -> f64 {
        let index = self.segments.partition_point(|s| s.end <= t);
        self.segments[index].at(t).position[self.axis]
    }
}

/// One change of place along an axis, from one stated value to the next.
#[derive(Debug, Clone, Copy)]
struct Move {
    start: u64,
    end: u64,
    /// Steps of the grid, signed.
    by: f64,
    /// Whether it is, or crosses, something no movement may.
    cut: bool,
}

impl Move {
    fn middle(&self) -> f64 {
        (self.start as f64 + self.end as f64) / 2.0
    }
}

/// A run of moves that are one movement: where it starts and ends, and how
/// long it takes over a step.
#[derive(Debug, Clone, Copy)]
struct Movement {
    start: u64,
    end: u64,
    pace: f64,
    /// How many times it turns back.
    turns: usize,
}

fn moves(line: &Axis, cuts: &[(u64, u64)]) -> Vec<Move> {
    let mut moves: Vec<Move> = Vec::new();
    // Whether the last move is still on its way to the value it was sent to:
    // an update that restates where an object is going splits its ramp in two
    // and is not somewhere it went.
    let mut under_way = false;
    for s in line.segments {
        let [from, to] = line.ends(s);
        if from == to {
            under_way = false;
            continue;
        }
        let by = (to - from) / line.step;
        match moves.last_mut() {
            Some(last) if under_way && last.end == s.start && last.by * by > 0.0 => {
                last.end = s.end;
                last.by += by;
            }
            _ => moves.push(Move {
                start: s.start,
                end: s.end,
                by,
                cut: false,
            }),
        }
        under_way = line.passing.binary_search_by_key(&s.end, |p| p.0).is_ok();
    }
    for m in &mut moves {
        let first = cuts.partition_point(|c| c.0 < m.start);
        m.cut = first.checked_sub(1).is_some_and(|i| cuts[i].1 > m.start)
            || cuts[first..]
                .iter()
                .take_while(|c| c.0 < m.end)
                .any(|c| c.1 > m.start);
    }
    moves
}

fn movements(
    line: &Axis,
    cuts: &[(u64, u64)],
    first: u64,
    rate: f64,
    settings: &Settings,
) -> Vec<Movement> {
    let moves = moves(line, cuts);
    // How long each gap took over a step: from the middle of one move to the
    // middle of the next, shared out between the steps they made.
    let paces: Vec<f64> = moves
        .windows(2)
        .map(|w| {
            let steps = ((w[0].by.abs() + w[1].by.abs()) / 2.0).max(1.0);
            (w[1].middle() - w[0].middle()) / steps
        })
        .collect();
    // The gaps with a cut in them, and those too long to be anything but a
    // stop. No pace is measured across one, nor beyond it.
    let barred: Vec<bool> = moves
        .windows(2)
        .map(|w| {
            let from = cuts.partition_point(|c| c.0 < w[0].end);
            w[0].cut
                || w[1].cut
                || cuts.get(from).is_some_and(|c| c.0 <= w[1].start)
                || (w[1].start - w[0].end) as f64 > settings.longest_hold * rate
        })
        .collect();
    let parted = |index: usize| {
        if barred[index] {
            return true;
        }
        let (a, b) = (&moves[index], &moves[index + 1]);
        let hold = (b.start - a.end) as f64;
        if hold <= settings.shortest_pause * rate {
            return false;
        }
        let around = (index.saturating_sub(2)..index)
            .rev()
            .take_while(|&i| !barred[i])
            .chain((index + 1..(index + 3).min(paces.len())).take_while(|&i| !barred[i]))
            .map(|i| paces[i])
            .fold(0.0, f64::max);
        let times = if a.by * b.by < 0.0 {
            settings.pause_turning
        } else {
            settings.pause
        };
        around > 0.0 && hold > times * around
    };

    let mut out = Vec::new();
    let mut from = 0;
    while from < moves.len() {
        let mut to = from;
        while to + 1 < moves.len() && !parted(to) {
            to += 1;
        }
        let run = &moves[from..=to];
        let (mut at, mut low, mut high) = (0.0f64, 0.0f64, 0.0f64);
        for m in run {
            at += m.by;
            low = low.min(at);
            high = high.max(at);
        }
        if !run[0].cut
            && run.len() >= settings.least_moves.max(LEAST_MOVES)
            // Both ends of the range are stated, each as near the grid as
            // that.
            && high - low >= settings.least_range - 2.0 * ON_GRID
        {
            // The movement was under way before the first code changed, by the
            // half step it takes to change one; and after the last. But never
            // over more than half the hold there, which the movement on the
            // other side of it may want as well, nor over a cut.
            let (head, tail) = (paces[from], paces[to - 1]);
            let open = from.checked_sub(1).map_or(first, |i| {
                let hold = run[0].start - moves[i].end;
                moves[i].end + hold / 2
            });
            // They are apart and in order, so this looks at two at most.
            let cut = cuts[..cuts.partition_point(|c| c.0 <= run[0].start)]
                .iter()
                .rev()
                .map(|c| c.1)
                .find(|&end| end <= run[0].start)
                .unwrap_or(0);
            let start = ((run[0].middle() - head / 2.0).max(0.0) as u64)
                .min(run[0].start)
                .max(open)
                .max(cut);
            let last = &run[run.len() - 1];
            let close = moves
                .get(to + 1)
                .map_or(u64::MAX, |next| last.end + (next.start - last.end) / 2);
            let cut = cuts[cuts.partition_point(|c| c.0 < last.end)..]
                .first()
                .map_or(u64::MAX, |c| c.0);
            let end = ((last.middle() + tail / 2.0) as u64)
                .min(close)
                .min(cut)
                .max(last.end);
            let steps: f64 = run.iter().map(|m| m.by.abs()).sum();
            out.push(Movement {
                start,
                end,
                pace: (end - start) as f64 / steps,
                turns: run.windows(2).filter(|w| w[0].by * w[1].by < 0.0).count(),
            });
        }
        from = to + 1;
    }
    out
}

/// A stretch of one axis redrawn: straight lines between these, in the
/// master's coordinates. The first and the last are the path played.
#[derive(Debug, Clone, Default)]
struct Piece {
    points: Vec<(u64, f64)>,
}

impl Piece {
    fn start(&self) -> u64 {
        self.points[0].0
    }

    fn end(&self) -> u64 {
        self.points[self.points.len() - 1].0
    }

    fn value(&self, t: u64) -> f64 {
        let after = self
            .points
            .partition_point(|p| p.0 < t)
            .clamp(1, self.points.len() - 1);
        let (a, b) = (self.points[after - 1], self.points[after]);
        a.1 + (b.1 - a.1) * ((t - a.0) as f64 / (b.0 - a.0) as f64)
    }
}

/// The nodes a movement is redrawn over: every corner of the path played, so
/// that what holds at the nodes holds between them, and enough points between
/// the corners to bend at.
fn nodes(line: &Axis, movement: &Movement) -> Vec<u64> {
    // A ramp can be stated to last a day. It is a straight line however long
    // it is, and does not need a node for every block of it.
    let spacing = ((movement.pace / 4.0) as u64)
        .clamp(256, 1536)
        .max((movement.end - movement.start) >> 16);
    let mut nodes = vec![movement.start];
    let first = line.segments.partition_point(|s| s.end <= movement.start);
    let corners = line.segments[first..]
        .iter()
        .map(|s| s.end)
        .take_while(|&end| end < movement.end)
        .chain([movement.end]);
    for corner in corners {
        let from = nodes[nodes.len() - 1];
        let parts = (corner - from).div_ceil(spacing).max(1);
        nodes.extend((1..=parts).map(|i| from + (corner - from) * i / parts));
    }
    nodes
}

/// The path of least acceleration within the tolerance, or `None` when it is
/// not clearly better than what was there.
fn redraw(line: &Axis, movement: &Movement, settings: &Settings) -> Option<Piece> {
    let nodes = nodes(line, movement);
    if nodes.len() < 4 {
        return None;
    }
    // In steps and in paces, so that one weight does for a slow movement and
    // a fast one: at a steady walk everything is one.
    let mut played: Vec<f64> = nodes.iter().map(|&t| line.value(t) / line.step).collect();
    played[0] = line.value_after(movement.start) / line.step;
    let times: Vec<f64> = nodes
        .iter()
        .map(|&t| (t - movement.start) as f64 / movement.pace)
        .collect();
    let reach = settings.tolerance - settings.chord;
    let bounds: Vec<[f64; 2]> = played
        .iter()
        .map(|&p| {
            // The walls bound it too, unless the source is already past them.
            let [floor, ceiling] = line.room.map(|wall| wall / line.step);
            [
                (p - reach).max(floor.min(p)),
                (p + reach).min(ceiling.max(p)),
            ]
        })
        .collect();
    let smooth = least_acceleration(&times, &played, &bounds, settings.centring)?;

    let travel = |values: &[f64]| -> f64 { values.windows(2).map(|w| (w[1] - w[0]).abs()).sum() };
    // Where a movement turns it was up to half a step past the last code it
    // reached, there and back. Anything further than that is not the movement
    // but the path swinging about inside the tolerance, which is what comes of
    // drawing a curve through something that went in steps.
    if travel(&smooth) > travel(&played) + 0.5 + movement.turns as f64 {
        return None;
    }
    let unevenness = |values: &[f64]| -> f64 {
        let velocity = |i: usize| (values[i + 1] - values[i]) / (times[i + 1] - times[i]);
        (1..values.len() - 1)
            .map(|i| (velocity(i) - velocity(i - 1)).abs())
            .sum()
    };
    if unevenness(&smooth) > settings.evenness * unevenness(&played) {
        return None;
    }
    let mut points: Vec<(u64, f64)> = chords(&times, &smooth, settings.chord)
        .into_iter()
        .map(|(node, value)| (nodes[node], value * line.step))
        .collect();
    // The ends to the last bit: what comes before and after them is the
    // source's own.
    let last = points.len() - 1;
    points[0].1 = line.value_after(movement.start);
    points[last].1 = line.value(movement.end);
    Some(Piece { points })
}

/// Of the paths through `bounds`, fixed at both ends, the one that
/// accelerates least, held off the bounds by `centring`.
///
/// Newton's method on the sum of the squared acceleration and a logarithmic
/// barrier. The acceleration at a node takes its two neighbours, so the
/// system has five diagonals and a step costs a few operations a node.
fn least_acceleration(
    times: &[f64],
    ends: &[f64],
    bounds: &[[f64; 2]],
    centring: f64,
) -> Option<Vec<f64>> {
    let n = times.len();
    // The acceleration at node i: what multiplies each of the three values
    // around it, already scaled by the root of the time it stands for.
    let bend: Vec<[f64; 3]> = (1..n - 1)
        .map(|i| {
            let (a, b) = (times[i] - times[i - 1], times[i + 1] - times[i]);
            let scale = (2.0 / (a + b)).sqrt();
            [scale / a, -scale * (1.0 / a + 1.0 / b), scale / b]
        })
        .collect();
    let weight: Vec<f64> = (0..n)
        .map(|i| centring * (times[(i + 1).min(n - 1)] - times[i.saturating_sub(1)]) / 2.0)
        .collect();
    let mut x: Vec<f64> = bounds.iter().map(|b| (b[0] + b[1]) / 2.0).collect();
    x[0] = ends[0];
    x[n - 1] = ends[n - 1];

    let cost = |x: &[f64], softened: f64| -> f64 {
        let bending: f64 = bend
            .iter()
            .enumerate()
            .map(|(i, c)| (c[0] * x[i] + c[1] * x[i + 1] + c[2] * x[i + 2]).powi(2))
            .sum();
        let barrier: f64 = (1..n - 1)
            .map(|i| weight[i] * ((x[i] - bounds[i][0]).ln() + (bounds[i][1] - x[i]).ln()))
            .sum();
        bending / 2.0 - softened * barrier
    };

    let mut diagonals = vec![[0.0f64; 3]; n];
    let mut step = vec![0.0f64; n];
    let mut trial = x.clone();
    let mut descent = vec![0.0f64; n];
    // From the middle of the bounds outwards: a strong barrier first, where
    // Newton's method is at home, then the one asked for.
    for softened in [1000.0, 100.0, 10.0, 1.0] {
        for _ in 0..30 {
            diagonals.fill([0.0; 3]);
            step.fill(0.0);
            for (i, c) in bend.iter().enumerate() {
                let bent = c[0] * x[i] + c[1] * x[i + 1] + c[2] * x[i + 2];
                for j in 0..3 {
                    step[i + j] -= c[j] * bent;
                    for k in j..3 {
                        diagonals[i + j][k - j] += c[j] * c[k];
                    }
                }
            }
            for i in 1..n - 1 {
                let (below, above) = (1.0 / (x[i] - bounds[i][0]), 1.0 / (bounds[i][1] - x[i]));
                let w = softened * weight[i];
                step[i] += w * (below - above);
                diagonals[i][0] += w * (below * below + above * above);
            }
            // The two ends stay where they are.
            step[0] = 0.0;
            step[n - 1] = 0.0;
            diagonals[0] = [1.0, 0.0, 0.0];
            diagonals[n - 1] = [1.0, 0.0, 0.0];
            diagonals[n - 2][1] = 0.0;
            diagonals[n - 3][2] = 0.0;
            descent.copy_from_slice(&step);
            solve(&mut diagonals, &mut step)?;
            let gain: f64 = descent.iter().zip(&step).map(|(g, s)| g * s).sum();
            if !gain.is_finite() {
                return None;
            }
            if gain < 1e-9 * n as f64 * centring {
                break;
            }
            let mut length = 1.0f64;
            for i in 1..n - 1 {
                let room = if step[i] > 0.0 {
                    bounds[i][1] - x[i]
                } else {
                    bounds[i][0] - x[i]
                };
                if step[i] != 0.0 {
                    length = length.min(0.95 * room / step[i]);
                }
            }
            let now = cost(&x, softened);
            let mut better = false;
            for _ in 0..30 {
                for i in 0..n {
                    trial[i] = x[i] + length * step[i];
                }
                if cost(&trial, softened) <= now - 0.1 * length * gain {
                    better = true;
                    break;
                }
                length /= 2.0;
            }
            if !better {
                // As low as the arithmetic goes.
                break;
            }
            std::mem::swap(&mut x, &mut trial);
        }
    }
    let within = |i: usize| x[i] >= bounds[i][0] && x[i] <= bounds[i][1];
    (1..n - 1).all(within).then_some(x)
}

/// Solve a symmetric system of five diagonals in place: the main one and the
/// two above it in `a`, the right-hand side in `b`, the answer left there.
/// `None` when it is not positive definite, which only rounding can make it.
fn solve(a: &mut [[f64; 3]], b: &mut [f64]) -> Option<()> {
    let n = b.len();
    for i in 0..n {
        let pivot = a[i][0];
        if pivot.is_nan() || pivot <= 0.0 {
            return None;
        }
        let [_, one, two] = a[i];
        let (l1, l2) = (one / pivot, two / pivot);
        if i + 1 < n {
            a[i + 1][0] -= l1 * one;
            a[i + 1][1] -= l1 * two;
            b[i + 1] -= l1 * b[i];
        }
        if i + 2 < n {
            a[i + 2][0] -= l2 * two;
            b[i + 2] -= l2 * b[i];
        }
        a[i] = [pivot, l1, l2];
    }
    for i in (0..n).rev() {
        let mut value = b[i] / a[i][0];
        if i + 1 < n {
            value -= a[i][1] * b[i + 1];
        }
        if i + 2 < n {
            value -= a[i][2] * b[i + 2];
        }
        b[i] = value;
    }
    Some(())
}

/// Few straight lines, end to end, that pass within `reach` of every value:
/// the nodes they meet at, and the values there.
///
/// They meet on the values themselves and at nodes, which is what makes the
/// module's bound hold everywhere. The path played and the lines are both
/// straight between two nodes, so they are furthest apart at one; and there
/// the lines are within `reach` of a value that is itself within the rest of
/// the tolerance.
fn chords(times: &[f64], values: &[f64], reach: f64) -> Vec<(usize, f64)> {
    let mut out = vec![(0, values[0])];
    let mut from = 0;
    while from + 1 < values.len() {
        // The slopes of the lines from here that pass within reach of every
        // value so far.
        let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut best = from + 1;
        for to in from + 1..values.len() {
            let over = times[to] - times[from];
            let slope = (values[to] - values[from]) / over;
            if slope >= low && slope <= high {
                best = to;
            }
            low = low.max(slope - reach / over);
            high = high.min(slope + reach / over);
            if low > high {
                break;
            }
        }
        out.push((best, values[best]));
        from = best;
    }
    out
}

/// The stretches the updates have to be stated anew over: wherever an axis was
/// redrawn, and on to where the source's own updates can take over.
fn stretches(segments: &[Segment], pieces: &[Vec<Piece>; 3]) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> = pieces
        .iter()
        .flatten()
        .map(|p| (p.start(), p.end()))
        .collect();
    spans.sort_unstable();
    // Part way along a ramp there is nothing to take over: the update that
    // started it is one of those replaced.
    let settled = |t: u64| {
        let s = &segments[segments.partition_point(|s| s.end < t)];
        if s.from == s.to { t } else { s.end }
    };
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (start, end) in spans {
        let end = settled(end);
        match out.last_mut() {
            Some(last) if start < last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// The source's updates, with those inside `redrawn` replaced by ones that
/// follow the pieces.
fn restate(
    keyframes: &[Keyframe],
    segments: &[Segment],
    pieces: &[Vec<Piece>; 3],
    redrawn: &[(u64, u64)],
) -> Vec<Keyframe> {
    let within = |axis: usize, t: u64| -> Option<&Piece> {
        let list = &pieces[axis];
        let index = list.partition_point(|p| p.end() < t);
        list.get(index).filter(|p| p.start() <= t)
    };
    let mut out = Vec::with_capacity(keyframes.len());
    let mut next = 0;
    let mut times: Vec<u64> = Vec::new();
    for &(start, end) in redrawn {
        while keyframes[next].sample_pos < start {
            out.push(keyframes[next]);
            next += 1;
        }

        // Every moment something changes how it is changing.
        times.clear();
        times.extend([start, end]);
        for list in pieces {
            let first = list.partition_point(|p| p.end() <= start);
            for piece in list[first..].iter().take_while(|p| p.start() < end) {
                times.extend(piece.points.iter().map(|p| p.0));
            }
        }
        let first = segments.partition_point(|s| s.end <= start);
        for pair in segments[first..].windows(2) {
            let at = pair[0].end;
            if at >= end {
                break;
            }
            let bends = |value: &dyn Fn(&Segment) -> [f64; 2]| {
                let rate = |s: &Segment| {
                    let [from, to] = value(s);
                    if from == to {
                        0.0
                    } else {
                        (to - from) / (s.end - s.start) as f64
                    }
                };
                rate(&pair[0]) != rate(&pair[1])
            };
            if bends(&|s| [s.from.gain, s.to.gain])
                || bends(&|s| [s.from.spread, s.to.spread])
                || (0..3).any(|axis| {
                    within(axis, at).is_none()
                        && bends(&|s| [s.from.position[axis], s.to.position[axis]])
                })
            {
                times.push(at);
            }
        }
        let first = keyframes.partition_point(|k| k.sample_pos <= start).max(1);
        for pair in keyframes[first - 1..].windows(2) {
            if pair[1].sample_pos >= end {
                break;
            }
            let how = |k: &Keyframe| (k.importance, k.mode);
            if how(&pair[0]) != how(&pair[1]) {
                times.push(pair[1].sample_pos);
            }
        }
        times.sort_unstable();
        times.dedup();
        // No update takes longer than it can say. There are few of these: a
        // movement is as long as the ramps and the holds it was made of.
        for index in 1..times.len() {
            let (from, to) = (times[index - 1], times[index]);
            times.extend((1..=(to - from - 1) / LONGEST_RAMP).map(|i| from + i * LONGEST_RAMP));
        }
        times.sort_unstable();

        for pair in times.windows(2) {
            let (at, to) = (pair[0], pair[1]);
            let state = segments[segments.partition_point(|s| s.end < to)].at(to);
            let force = keyframes.partition_point(|k| k.sample_pos <= at);
            out.push(Keyframe {
                sample_pos: at,
                position: std::array::from_fn(|axis| {
                    // The piece that covers the way there, not one that only
                    // starts where it ends.
                    within(axis, to)
                        .filter(|p| p.start() < to)
                        .map_or(state.position[axis], |p| p.value(to))
                }),
                ramp_samples: (to - at) as u32,
                ..state.update(&keyframes[force.saturating_sub(1)])
            });
        }
        next = keyframes.partition_point(|k| k.sample_pos < end).max(next);
    }
    out.extend_from_slice(&keyframes[next..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const RATE: u32 = 48_000;
    /// A payload's clock: a position is read, rounded and stated once in this
    /// many samples, and reached over as many.
    const BLOCK: u64 = 1536;

    fn round(position: [f64; 3]) -> [f64; 3] {
        let across = |v: f64| ((v + 1.0) * 31.0).round() / 31.0 - 1.0;
        [
            across(position[0]),
            across(position[1]),
            (position[2] * 15.0).round() / 15.0,
        ]
    }

    /// What a payload would say of an object that moved like this.
    fn payload(seconds: f64, truth: impl Fn(f64) -> [f64; 3]) -> Vec<Keyframe> {
        let at = |block: u64| round(truth((block * BLOCK) as f64 / f64::from(RATE)));
        let mut out = vec![Keyframe {
            position: at(0),
            ..Keyframe::default()
        }];
        for block in 1..=(seconds * f64::from(RATE)) as u64 / BLOCK {
            if at(block) != out[out.len() - 1].position {
                out.push(Keyframe {
                    sample_pos: (block - 1) * BLOCK,
                    position: at(block),
                    ramp_samples: BLOCK as u32,
                    ..Keyframe::default()
                });
            }
        }
        out
    }

    fn at(path: &Path, t: u64) -> crate::path::State {
        path.segment(t, &mut 0).at(t)
    }

    /// How far apart two paths get, in steps, looked at every 64 samples.
    fn apart(a: &[Keyframe], b: &[Keyframe], end: u64) -> f64 {
        let (a, b) = (Path::new(a), Path::new(b));
        (0..end / 64)
            .map(|i| {
                let (p, q) = (at(&a, i * 64).position, at(&b, i * 64).position);
                (0..3)
                    .map(|x| (p[x] - q[x]).abs() / PAYLOAD_GRID[x])
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max)
    }

    /// The mean distance from the movement that was rounded, in steps.
    fn error(keyframes: &[Keyframe], seconds: f64, truth: impl Fn(f64) -> [f64; 3]) -> f64 {
        let path = Path::new(keyframes);
        let end = (seconds * f64::from(RATE)) as u64 / 256;
        let sum: f64 = (0..end)
            .map(|i| {
                let (p, q) = (
                    at(&path, i * 256).position,
                    truth((i * 256) as f64 / f64::from(RATE)),
                );
                (0..3)
                    .map(|x| ((p[x] - q[x]) / PAYLOAD_GRID[x]).powi(2))
                    .sum::<f64>()
            })
            .sum();
        (sum / end as f64).sqrt()
    }

    fn circle(period: f64) -> impl Fn(f64) -> [f64; 3] {
        move |t| {
            let turn = TAU * t / period;
            [0.8 * turn.sin(), 0.8 * turn.cos(), 0.0]
        }
    }

    /// Repeatable noise, 0 to 1.
    fn noise(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The point of the module: a circle rounded to the grid comes back
    /// several times nearer to the circle than the payload left it.
    #[test]
    fn a_circle_comes_back() {
        for period in [4.0, 10.0, 30.0] {
            let source = payload(period, circle(period));
            let curved = curve(&source, RATE, &Settings::default());
            assert!(curved.movements >= 2, "{period} s: nothing redrawn");
            let (before, after) = (
                error(&source, period, circle(period)),
                error(&curved.keyframes, period, circle(period)),
            );
            assert!(after < before / 2.0, "{period} s: {before} to {after}");
        }
    }

    /// A pan at a steady speed is a line, and comes back as one: hardly more
    /// than its two ends.
    #[test]
    fn a_steady_pan_comes_back_straight() {
        let source = payload(12.0, |t| {
            [-0.8 + 1.6 * (t - 1.0).clamp(0.0, 10.0) / 10.0, 1.0, 0.0]
        });
        let curved = curve(&source, RATE, &Settings::default());
        assert_eq!(curved.movements, 1);
        assert!(curved.keyframes.len() < 12, "{}", curved.keyframes.len());
        assert!(source.len() > 40);
    }

    /// The bound the module promises, on scenes nobody drew: any walk, any
    /// ramp, any gain, updates that cut each other short.
    #[test]
    fn nothing_leaves_the_path_played_by_more_than_the_tolerance() {
        let settings = Settings::default();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut redrawn = 0;
        for scene in 0..200 {
            let rate = [RATE, 44_100, 96_000][scene % 3];
            let mut code = [31.0f64, 31.0, 7.0];
            let mut t = (noise(&mut seed) * 3000.0) as u64;
            let mut source = Vec::new();
            let lively = noise(&mut seed);
            let mut heading = [0.0f64; 3];
            for _ in 0..150 {
                for (axis, code) in code.iter_mut().enumerate() {
                    if noise(&mut seed) < 0.1 {
                        heading[axis] = (noise(&mut seed) * 4.0).floor() - 1.5;
                    }
                    if noise(&mut seed) < lively {
                        let top = if axis == 2 { 15.0 } else { 62.0 };
                        *code = (*code + heading[axis].round()).clamp(0.0, top);
                    }
                }
                let still = noise(&mut seed) < 0.02;
                source.push(Keyframe {
                    sample_pos: t,
                    position: [code[0] / 31.0 - 1.0, code[1] / 31.0 - 1.0, code[2] / 15.0],
                    gain: if noise(&mut seed) < 0.1 {
                        (noise(&mut seed) * 3.0).floor() / 2.0
                    } else {
                        source.last().map_or(1.0, |k: &Keyframe| k.gain)
                    },
                    ramp_samples: if still {
                        0
                    } else {
                        (noise(&mut seed) * 2500.0) as u32
                    },
                    spread: if noise(&mut seed) < 0.05 { 0.5 } else { 0.0 },
                    importance: if noise(&mut seed) < 0.02 { 0.5 } else { 1.0 },
                    mode: hz_render::Mode {
                        snap: noise(&mut seed) < 0.02,
                        zones: u8::from(noise(&mut seed) < 0.01),
                        ..source.last().map_or_else(Default::default, |k| k.mode)
                    },
                });
                // Now and then two for one sample, of which the first may be
                // a jump that nothing else says.
                if noise(&mut seed) >= 0.03 {
                    t += 1 + (noise(&mut seed) * 4000.0) as u64;
                }
            }
            let curved = curve(&source, rate, &settings);
            redrawn += curved.movements;
            let (before, after) = (Path::new(&source), Path::new(&curved.keyframes));
            for i in 0..=(t + 5000) / 16 {
                let (a, b) = (at(&before, i * 16), at(&after, i * 16));
                for axis in 0..3 {
                    let off = (a.position[axis] - b.position[axis]).abs() / PAYLOAD_GRID[axis];
                    assert!(off <= settings.tolerance + 1e-6, "{off} at {}", i * 16);
                    assert!(b.position[axis] <= 1.0 + 1e-12 && b.position[axis] >= -1.0 - 1e-12);
                }
                assert!(b.position[2] >= -1e-12, "under the floor");
                assert!((a.gain - b.gain).abs() < 1e-9, "gain at {}", i * 16);
                assert!((a.spread - b.spread).abs() < 1e-9, "size at {}", i * 16);
                let force = |list: &[Keyframe]| {
                    let k = list[list.partition_point(|k| k.sample_pos <= i * 16).max(1) - 1];
                    (k.importance, k.mode)
                };
                assert_eq!(force(&source), force(&curved.keyframes));
            }
            // In order, and no two for one sample but the source's own.
            assert!(curved.keyframes.windows(2).all(|w| {
                w[0].sample_pos < w[1].sample_pos
                    || w[0].sample_pos == w[1].sample_pos
                        && source.contains(&w[0])
                        && source.contains(&w[1])
            }));
            // And outside what it says it redrew, the updates are the source's.
            let outside = |list: &[Keyframe]| -> Vec<Keyframe> {
                let clear = |k: &&Keyframe| {
                    !curved
                        .redrawn
                        .iter()
                        .any(|r| (r.0..r.1).contains(&k.sample_pos))
                };
                list.iter().filter(clear).copied().collect()
            };
            assert_eq!(outside(&source), outside(&curved.keyframes));
        }
        assert!(redrawn > 100, "only {redrawn} movements to judge by");
    }

    /// What is not a movement comes back update for update.
    #[test]
    fn what_is_not_a_movement_is_left_alone() {
        let mut seed = 1u64;
        let trembling: Vec<f64> = (0..400).map(|_| noise(&mut seed) * 0.02).collect();
        let still = payload(10.0, |_| [0.3, 0.3, 0.2]);
        let trembles = payload(10.0, |t| {
            [
                0.5 / 31.0 - 0.01 + trembling[(t * 31.25) as usize],
                0.0,
                0.0,
            ]
        });
        let jumps = payload(10.0, |t| {
            [
                if (t as u64).is_multiple_of(2) {
                    -0.5
                } else {
                    0.5
                },
                0.0,
                0.0,
            ]
        });
        // A rhythm: five steps at a time, twice a second.
        let stepped = payload(6.0, |t| [-0.9 + (t * 2.0).floor() * 5.0 / 31.0, 0.0, 0.0]);
        for (name, source) in [
            ("still", still),
            ("trembling", trembles),
            ("jumping", jumps),
            ("stepped", stepped),
        ] {
            let curved = curve(&source, RATE, &Settings::default());
            assert_eq!(curved.keyframes, source, "{name}");
            assert!(curved.redrawn.is_empty(), "{name}");
        }
    }

    /// An object whose positions nobody rounded has no steps to take out.
    #[test]
    fn a_path_off_the_grid_is_left_alone() {
        let source: Vec<Keyframe> = (0..200u64)
            .map(|i| Keyframe {
                sample_pos: i * BLOCK,
                position: circle(4.0)(i as f64 * 0.032),
                ramp_samples: BLOCK as u32,
                ..Keyframe::default()
            })
            .collect();
        assert_eq!(curve(&source, RATE, &Settings::default()).keyframes, source);
    }

    /// Pan, stop, pan on: the stop is somewhere the mix put the object, and
    /// it stays there without moving at all.
    #[test]
    fn a_stop_stays_a_stop() {
        let pan = |t: f64| [-0.8 + 0.4 * (t.min(2.0) + (t - 4.0).max(0.0)), 1.0, 0.0];
        let source = payload(6.0, pan);
        let curved = curve(&source, RATE, &Settings::default());
        assert_eq!(curved.movements, 2);
        let path = Path::new(&curved.keyframes);
        let stopped = at(&path, 3 * u64::from(RATE)).position;
        for i in 0..150 {
            let t = (2.25 * f64::from(RATE)) as u64 + i * 480;
            assert_eq!(at(&path, t).position, stopped);
        }
    }

    /// Along a wall and round into the next one: the corner is in the room's
    /// corner and the walls are the walls.
    #[test]
    fn a_corner_stays_a_corner() {
        let source = payload(6.0, |t| {
            [
                (-1.0 + 2.0 * t / 3.0).min(1.0),
                (1.0 - 2.0 * (t - 3.0) / 3.0).min(1.0),
                0.0,
            ]
        });
        let curved = curve(&source, RATE, &Settings::default());
        assert_eq!(curved.movements, 2);
        let path = Path::new(&curved.keyframes);
        let nearest = (0..6 * u64::from(RATE) / 64)
            .map(|i| at(&path, i * 64).position)
            .map(|p| (1.0 - p[0]).max(1.0 - p[1]) / PAYLOAD_GRID[0])
            .fold(f64::MAX, f64::min);
        assert!(nearest < 0.6, "{nearest} steps short of the corner");
    }

    /// A movement on either side of a cut, and nothing across it: what jumps,
    /// goes silent, or starts being rendered another way does so when and
    /// where it did.
    #[test]
    fn a_movement_does_not_reach_across_a_cut() {
        let pan = |t: f64| [-0.9 + 0.25 * t, 0.0, 0.0];
        let middle = 3 * u64::from(RATE);
        let plain = payload(6.0, pan);
        let after = |k: &Keyframe| k.sample_pos >= middle;

        let mut silenced = plain.clone();
        for k in silenced.iter_mut().filter(|k| after(k)).take(3) {
            k.gain = 0.0;
        }
        let mut switched = plain.clone();
        for k in switched.iter_mut().filter(|k| after(k)) {
            k.mode.zones = 1;
        }
        let mut at_once = plain.clone();
        let index = at_once.iter().position(after).unwrap();
        at_once[index].ramp_samples = 0;
        let jumped = payload(6.0, |t| {
            let [x, ..] = pan(t);
            [if t < 3.0 { x } else { x + 0.5 }, 0.0, 0.0]
        });

        assert_eq!(curve(&plain, RATE, &Settings::default()).movements, 1);
        for (name, source) in [
            ("silenced", silenced),
            ("switched", switched),
            ("at once", at_once),
            ("jumped", jumped),
        ] {
            let curved = curve(&source, RATE, &Settings::default());
            assert_eq!(curved.movements, 2, "{name}");
            assert!(
                apart(&source, &curved.keyframes, 6 * u64::from(RATE))
                    <= Settings::default().tolerance + 1e-6,
                "{name}"
            );
            assert!(
                curved.redrawn.windows(2).all(|w| w[0].1 <= w[1].0),
                "{name}"
            );
        }
    }

    /// A snapped object is at a speaker, not on a path.
    #[test]
    fn a_snapped_object_is_left_alone() {
        let mut source = payload(10.0, circle(10.0));
        for k in &mut source {
            k.mode.snap = true;
        }
        assert_eq!(curve(&source, RATE, &Settings::default()).keyframes, source);
    }

    /// A circle that takes more than a step a block all the way round was
    /// never held up by the grid, and there is little to give back: it is
    /// left as it is rather than restated for nothing.
    #[test]
    fn what_would_hardly_gain_is_refused() {
        let source = payload(4.0, circle(1.0));
        let curved = curve(&source, RATE, &Settings::default());
        assert_eq!((curved.movements, curved.refused), (0, 2));
        assert_eq!(curved.keyframes, source);
    }

    /// One-step moves of a block each along a wall, so far apart, from
    /// `start` on; and where the last of them ends.
    fn walk(out: &mut Vec<Keyframe>, start: u64, moves: u64, apart: u64) -> u64 {
        for i in 0..moves {
            let mut to = out.last().copied().unwrap_or(Keyframe {
                position: [-1.0, 0.0, 0.0],
                ..Keyframe::default()
            });
            to.sample_pos = start + i * apart;
            to.position[0] += PAYLOAD_GRID[0];
            to.ramp_samples = BLOCK as u32;
            out.push(to);
        }
        start + (moves - 1) * apart + BLOCK
    }

    fn placed(code: f64, sample_pos: u64, ramp_samples: u32) -> Keyframe {
        Keyframe {
            sample_pos,
            position: [code / 31.0 - 1.0, 0.0, 0.0],
            ramp_samples,
            ..Keyframe::default()
        }
    }

    /// Two updates for one sample, the first of them snapped and at once: the
    /// second stands, but the object has jumped all the same.
    #[test]
    fn a_jump_under_another_update_is_a_jump() {
        for snap in [false, true] {
            let mut source: Vec<Keyframe> = (0..8)
                .map(|i| placed(i as f64, i * 6144, BLOCK as u32))
                .collect();
            let mut jump = placed(37.0, 8 * 6144, 0);
            jump.mode.snap = snap;
            source.push(jump);
            source.extend((0..8).map(|i| placed(38.0 + i as f64, (8 + i) * 6144, BLOCK as u32)));
            let curved = curve(&source, RATE, &Settings::default());
            assert!(curved.movements > 0);
            let off = apart(&source, &curved.keyframes, 17 * 6144);
            assert!(off <= Settings::default().tolerance + 1e-6, "{snap}: {off}");
        }
    }

    /// A jump is a jump when an update says it again half way across, and
    /// when it takes two blocks of the payload's clock, whatever the rate.
    #[test]
    fn a_jump_is_one_however_it_is_stated() {
        for (rate, scale) in [(44_100, 1), (48_000, 1), (96_000, 2), (192_000, 4)] {
            for (ramp, again) in [(1536, false), (1536, true), (3072, false), (3072, true)] {
                let ramp = ramp * scale;
                let mut source: Vec<Keyframe> = (0..12)
                    .map(|i| placed(i as f64, i * 6144 * scale, (BLOCK * scale) as u32))
                    .collect();
                let at = 12 * 6144 * scale;
                source.push(placed(31.0, at, ramp as u32));
                if again {
                    source.push(Keyframe {
                        gain: 0.5,
                        ..placed(31.0, at + ramp / 2, (ramp / 2) as u32)
                    });
                }
                source.extend((1..12).map(|i| {
                    placed(
                        31.0 + i as f64,
                        at + i * 6144 * scale,
                        (BLOCK * scale) as u32,
                    )
                }));
                let curved = curve(&source, rate, &Settings::default());
                assert_eq!(curved.movements, 2, "{rate} Hz, {ramp} samples, {again}");
                assert!(
                    curved.redrawn.iter().all(|r| r.1 <= at || r.0 >= at + ramp),
                    "{rate} Hz, {ramp} samples, {again}: {:?}",
                    curved.redrawn
                );
            }
        }
    }

    /// A stop is measured against the pace of the movement it is in, not
    /// against a longer one next to it.
    #[test]
    fn a_stop_next_to_a_longer_one_is_a_stop() {
        let second = u64::from(RATE);
        for (step, stop) in [(second / 20, second), (second / 10, second / 2)] {
            let mut source = Vec::new();
            let end = walk(&mut source, second, 8, step);
            let end = walk(&mut source, end + 10 * second, 2, step);
            walk(&mut source, end + stop, 12, step);
            let curved = curve(&source, RATE, &Settings::default());
            assert_eq!(curved.refused, 0);
            let path = Path::new(&curved.keyframes);
            let places: Vec<_> = (2..=8)
                .map(|i| at(&path, end + stop * i / 10).position)
                .collect();
            assert!(places.iter().all(|p| *p == places[0]), "{places:?}");
        }
    }

    /// However slow the pace, a hold of seconds is not part of a movement;
    /// and how long a second is, is the rate's to say.
    #[test]
    fn seconds_are_counted_at_the_rate() {
        for rate in [44_100u32, 48_000, 96_000] {
            for (seconds, movements) in [(1.2, 1), (3.0, 0)] {
                let mut source = Vec::new();
                walk(&mut source, 0, 12, (seconds * f64::from(rate)) as u64);
                source.insert(0, placed(0.0, 0, 0));
                let curved = curve(&source, rate, &Settings::default());
                assert_eq!(curved.movements, movements, "{rate} Hz, {seconds} s");
            }
        }
    }

    /// Less than two steps in all is no movement, though it be in three moves.
    #[test]
    fn a_movement_goes_two_steps_at_least() {
        let mut source = vec![placed(20.0, 0, 0)];
        source.extend([
            placed(21.0, 10_000, 1536),
            placed(20.0, 20_000, 1536),
            // Cut short at three fifths, so 1.6 from end to end.
            placed(19.0, 30_000, 1536),
            placed(20.0, 30_000 + 922, 1536),
        ]);
        let curved = curve(&source, RATE, &Settings::default());
        assert_eq!((curved.movements, curved.refused), (0, 0));
    }

    /// A gain that is not a number would spread along every ramp it is on.
    #[test]
    fn a_gain_that_is_not_a_number_is_left_alone() {
        for gain in [f64::NAN, f64::INFINITY] {
            let mut source = payload(10.0, circle(10.0));
            source[40].gain = gain;
            let curved = curve(&source, RATE, &Settings::default());
            assert!(curved.redrawn.is_empty());
            assert_eq!(curved.keyframes.len(), source.len());
        }
    }

    /// Settings that ask for no moves at all still need two to have a pace.
    #[test]
    fn no_least_is_still_two() {
        for least_moves in [0, 1, 2] {
            let settings = Settings {
                least_moves,
                least_range: 0.0,
                ..Settings::default()
            };
            assert!(curve(&[], RATE, &settings).keyframes.is_empty());
            let one = [placed(4.0, 0, 0), placed(8.0, 5_000, 1536)];
            assert_eq!(curve(&one, RATE, &settings).keyframes, one);
        }
    }

    /// A line longer than an update can ask for is several updates.
    #[test]
    fn a_line_of_days_is_drawn_to_its_end() {
        let ramp = 7_200 * u64::from(RATE);
        let hold = u64::from(RATE);
        let mut source = vec![placed(0.0, 0, 0)];
        source.extend(
            (0..31).map(|i| placed(2.0 * (i + 1) as f64, 10 + i * (ramp + hold), ramp as u32)),
        );
        let curved = curve(&source, RATE, &Settings::default());
        assert_eq!(curved.movements, 1);
        assert!(curved.keyframes.len() < source.len());
        let (a, b) = (Path::new(&source), Path::new(&curved.keyframes));
        let end = 31 * (ramp + hold);
        for i in 0..=10_000 {
            let t = end / 10_000 * i;
            let off = (at(&a, t).position[0] - at(&b, t).position[0]).abs() / PAYLOAD_GRID[0];
            assert!(off <= Settings::default().tolerance + 1e-6, "{off} at {t}");
        }
    }

    /// One way in steps of any size, and any time apart: a path through them
    /// that goes back and forth between the steps is not what was meant.
    #[test]
    fn what_goes_one_way_does_not_swing() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut redrawn = 0;
        for _ in 0..3_000 {
            let (mut code, mut t) = (0.0, 0);
            let mut source = vec![placed(0.0, 0, 0)];
            for _ in 0..8 {
                code += 1.0 + (noise(&mut seed) * 6.0).floor();
                source.push(placed(code, t, BLOCK as u32));
                t += BLOCK + (noise(&mut seed) * 16_000.0) as u64;
            }
            let curved = curve(&source, RATE, &Settings::default());
            redrawn += curved.movements;
            let travel: f64 = Path::new(&curved.keyframes)
                .segments()
                .iter()
                .map(|s| (s.to.position[0] - s.from.position[0]).abs() / PAYLOAD_GRID[0])
                .sum();
            let most = code + 0.5 * curved.movements as f64 + 1e-6;
            assert!(travel <= most, "{travel} over {code}");
        }
        assert!(redrawn > 100, "only {redrawn}");
    }

    /// Settings that leave no room to move anything move nothing.
    #[test]
    fn no_tolerance_is_no_change() {
        let source = payload(10.0, circle(10.0));
        for tolerance in [0.0, 0.05, f64::NAN] {
            let settings = Settings {
                tolerance,
                ..Settings::default()
            };
            assert_eq!(curve(&source, RATE, &settings).keyframes, source);
        }
    }

    /// Ramps as long as a ramp can be, one after another.
    #[test]
    fn a_ramp_of_a_day_is_not_a_day_of_nodes() {
        let source: Vec<Keyframe> = (0..5u64)
            .map(|i| Keyframe {
                sample_pos: i << 32,
                position: [(i * 10) as f64 / 31.0 - 1.0, 0.0, 0.0],
                ramp_samples: u32::MAX,
                ..Keyframe::default()
            })
            .collect();
        let curved = curve(&source, RATE, &Settings::default());
        assert!(curved.keyframes.len() <= source.len() + 2);
    }

    /// An update can be stated for any sample there is.
    #[test]
    fn the_ends_of_time_are_survived() {
        let mut source = payload(5.0, circle(5.0));
        let last = source[source.len() - 1];
        source.push(Keyframe {
            sample_pos: u64::MAX - 10,
            position: [1.0, 1.0, 1.0],
            ramp_samples: u32::MAX,
            ..last
        });
        let curved = curve(&source, RATE, &Settings::default());
        assert!(curved.movements >= 2);
        assert_eq!(curve(&[], RATE, &Settings::default()).keyframes, []);
    }
}
