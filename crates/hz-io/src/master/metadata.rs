//! The master set's event stream — the `.atmos.metadata` file.
//!
//! One entry per object per update, in sample order. A real programme runs to
//! tens of thousands of entries per master, so this is the one document in the
//! format where reading and writing cost anything: everything here avoids a
//! second pass over the text.
//!
//! A stream of a megabyte or more, in the shape this module writes, is
//! read in parts on up to eight threads ([`EventStream::parse`]), and each
//! part without the parser where its values are spelt as this module spells
//! them; any other text is parsed whole.

use crate::yaml::{Num, Real, Writer};
use hz_core::{Error, Result};
use serde::Deserialize;
use std::fmt;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EventStream {
    #[serde(default)]
    pub sample_rate: Option<u32>,
    #[serde(default)]
    pub events: Vec<Event>,
}

impl EventStream {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        Self::parse(&text).map_err(|e| Error::malformed(path, e))
    }

    pub fn parse(text: &str) -> std::result::Result<Self, String> {
        if text.len() >= PARTS_FROM {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            if let Some(stream) = in_parts(text, cores.min(PARTS)) {
                return Ok(stream);
            }
        }
        serde_yaml_ng::from_str(text).map_err(|e| e.to_string())
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_yaml()).map_err(|e| Error::io(path, e))
    }

    pub fn to_yaml(&self) -> String {
        // Roughly what an event costs in this format, so a programme-length
        // stream is written into one allocation instead of a few dozen.
        const BYTES_PER_EVENT: usize = 96;

        let mut w = Writer::with_capacity(32 + self.events.len() * BYTES_PER_EVENT);
        if let Some(rate) = self.sample_rate {
            w.pair(0, "sampleRate", rate);
        }
        w.key(0, "events");
        for event in &self.events {
            w.dash(Writer::dash_indent(0));
            event.write_into(&mut w, Writer::item_indent(0));
        }
        w.finish()
    }
}

/// Below this a stream is parsed whole: starting threads costs more.
const PARTS_FROM: usize = 1 << 20;

/// The most threads a stream is parsed on.
const PARTS: usize = 8;

/// A long stream parsed in parts, on threads, by the parser that parses it
/// whole; or None for the whole to be parsed, which is the answer wherever
/// the text is not, line for line, in the shape [`EventStream::to_yaml`]
/// writes, and wherever a part is refused — so that an error is the one the
/// whole document gives, with its own line numbers.
///
/// Parts can be parsed apart because in that shape an entry is a run of
/// whole lines that begins at a `  - ` and nothing in it reaches another:
/// no anchor, alias, tag, quote, comment or block scalar, no scalar or flow
/// sequence going on to a next line. What stands before the entries is held
/// to the writer's shape as strictly: nothing, or the sample rate's line.
fn in_parts(text: &str, threads: usize) -> Option<EventStream> {
    if threads < 2 {
        return None;
    }
    const KEY: &str = "events:\n";
    let (sample_rate, body) = match text.strip_prefix(KEY) {
        Some(body) => (None, body),
        None => {
            let (rate, rest) = text.strip_prefix("sampleRate: ")?.split_once('\n')?;
            // Digits a `u32` is read from the same way by any parser: no
            // sign, no leading nought that could make them octal.
            let plain = !rate.is_empty()
                && rate.len() <= 9
                && rate.bytes().all(|c| c.is_ascii_digit())
                && (rate == "0" || !rate.starts_with('0'));
            if !plain {
                return None;
            }
            (Some(rate.parse().ok()?), rest.strip_prefix(KEY)?)
        }
    };
    if !body.starts_with("  - ") || !body.ends_with('\n') {
        return None;
    }
    // Cut where an entry begins, nearest each even share of the bytes. The
    // text is searched as bytes: a share may end inside a character, and the
    // byte after a line feed never does.
    const ENTRY: &[u8] = b"\n  - ";
    let bytes = body.as_bytes();
    let mut cuts = vec![0];
    for part in 1..threads {
        let from = (bytes.len() / threads * part).max(*cuts.last()?);
        let Some(next) = bytes[from..].windows(ENTRY.len()).position(|w| w == ENTRY) else {
            break;
        };
        cuts.push(from + next + 1);
    }
    cuts.push(bytes.len());
    let parts: Vec<&str> = cuts.windows(2).map(|w| &body[w[0]..w[1]]).collect();
    let parsed: Vec<Option<Vec<Event>>> = std::thread::scope(|scope| {
        let threads: Vec<_> = parts
            .iter()
            .map(|part| {
                std::thread::Builder::new()
                    .name("events".into())
                    .spawn_scoped(scope, move || entries(part))
            })
            .collect();
        // A thread that could not be started, or that panicked, leaves the
        // whole to the parser.
        threads
            .into_iter()
            .map(|thread| thread.ok()?.join().ok().flatten())
            .collect()
    });
    let mut events = Vec::with_capacity(parsed.iter().flatten().map(Vec::len).sum());
    for part in parsed {
        events.append(&mut part?);
    }
    Some(EventStream {
        sample_rate,
        events,
    })
}

/// The entries of a run of whole entries, if every line of it is in the
/// writer's shape: read here where every value is spelt the way the writer
/// spells it, and by the parser otherwise.
fn entries(part: &str) -> Option<Vec<Event>> {
    as_written(part).or_else(|| in_shape(part))
}

/// The entries of a run of whole entries whose every line is a key of an
/// entry and a value in the one spelling the writer has for it, read without
/// the parser; or None, for the parser to say what the part holds.
///
/// Each spelling taken here is one the parser reads to the same value, and
/// everything it would read another way is left to it: a null, a number in
/// another base, with a plus sign, an exponent or a leading nought, a key
/// stated twice. The tests below hold the two readings together, value by
/// value and key by key.
fn as_written(part: &str) -> Option<Vec<Event>> {
    /// Roughly what an entry takes in a programme's stream.
    const BYTES_PER_EVENT: usize = 64;

    fn set<T>(field: &mut Option<T>, value: T) -> Option<()> {
        // A key stated twice is the parser's to refuse.
        field.is_none().then(|| *field = Some(value))
    }
    /// Digits read the same in any base rule: no sign, no leading nought,
    /// few enough to fit.
    fn natural(v: &str, digits: usize) -> Option<u64> {
        let plain = !v.is_empty()
            && v.len() <= digits
            && v.bytes().all(|c| c.is_ascii_digit())
            && (v.len() == 1 || !v.starts_with('0'));
        plain.then(|| v.bytes().fold(0, |n, c| n * 10 + u64::from(c - b'0')))
    }
    fn integer(v: &str, digits: usize) -> Option<i64> {
        match v.strip_prefix('-') {
            Some(v) => natural(v, digits).map(|n| -(n as i64)),
            None => natural(v, digits).map(|n| n as i64),
        }
    }
    /// A number as [`Num`] reads one from the parser: an integer through
    /// the integer it is, so that `-0` is nought; a decimal fraction as a
    /// float; and silence.
    fn number(v: &str) -> Option<f64> {
        /// More digits than any float is written with, and far fewer than
        /// overflow one.
        const LONGEST: usize = 40;

        let unsigned = v.strip_prefix('-').unwrap_or(v);
        match unsigned.split_once('.') {
            None if v == "-inf" => Some(f64::NEG_INFINITY),
            // Through the integer, as the parser goes, and with few enough
            // digits for it to be a float exactly.
            None => integer(v, 15).map(|n| n as f64),
            Some((whole, fraction)) => {
                let plain = v.len() <= LONGEST
                    && !whole.is_empty()
                    && whole.bytes().all(|c| c.is_ascii_digit())
                    && (whole.len() == 1 || !whole.starts_with('0'))
                    && !fraction.is_empty()
                    && fraction.bytes().all(|c| c.is_ascii_digit());
                if plain { v.parse().ok() } else { None }
            }
        }
    }
    fn flag(v: &str) -> Option<bool> {
        match v {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        }
    }
    fn numbers(v: &str) -> Option<Vec<Num>> {
        let inner = v.strip_prefix('[')?.strip_suffix(']')?;
        let mut list = Vec::with_capacity(3);
        for number_text in inner.split(", ") {
            list.push(Num(number(number_text)?));
        }
        Some(list)
    }
    /// A word: letters alone, and not the ones that state no value.
    fn word(v: &str) -> Option<String> {
        let plain = !v.is_empty()
            && v.bytes().all(|c| c.is_ascii_alphabetic())
            && !matches!(v, "null" | "Null" | "NULL");
        plain.then(|| v.to_owned())
    }
    fn zones(v: &str) -> Option<Zones> {
        Some(match v {
            "all" => Zones::All,
            "no back" => Zones::NoBack,
            "no sides" => Zones::NoSides,
            "center back" => Zones::CenterBack,
            "screen only" => Zones::ScreenOnly,
            "surround only" => Zones::SurroundOnly,
            _ => return None,
        })
    }

    let mut events: Vec<Event> = Vec::with_capacity(part.len() / BYTES_PER_EVENT);
    for line in part.split_terminator('\n') {
        let pair = match line.strip_prefix("  - ") {
            Some(pair) => {
                events.push(Event::default());
                pair
            }
            None => line.strip_prefix("    ")?,
        };
        let event = events.last_mut()?;
        let (key, v) = pair.split_once(": ")?;
        match key {
            "ID" => set(&mut event.id, natural(v, 9)? as u32)?,
            "samplePos" => set(&mut event.sample_pos, natural(v, 18)?)?,
            "active" => set(&mut event.active, flag(v)?)?,
            "pos" => set(&mut event.pos, numbers(v)?)?,
            "snap" => set(&mut event.snap, flag(v)?)?,
            "elevation" => set(&mut event.elevation, flag(v)?)?,
            "zones" => set(&mut event.zones, zones(v)?)?,
            "size" => set(&mut event.size, Real(number(v)?))?,
            "size3D" => set(&mut event.size_3d, numbers(v)?)?,
            "decorr" => set(&mut event.decorr, natural(v, 9)? as u32)?,
            "importance" => set(&mut event.importance, Real(number(v)?))?,
            "gain" => set(&mut event.gain, Num(number(v)?))?,
            "rampLength" => set(&mut event.ramp_length, natural(v, 9)? as u32)?,
            "trimBypass" => set(&mut event.trim_bypass, flag(v)?)?,
            "dialog" => set(&mut event.dialog, integer(v, 9)? as i32)?,
            "music" => set(&mut event.music, integer(v, 9)? as i32)?,
            "distance" => set(&mut event.distance, Real(number(v)?))?,
            "screenFactor" => set(&mut event.screen_factor, Real(number(v)?))?,
            "depthFactor" => set(&mut event.depth_factor, Real(number(v)?))?,
            "headTrackMode" => set(&mut event.head_track_mode, word(v)?)?,
            "binauralRenderMode" => set(&mut event.binaural_render_mode, word(v)?)?,
            _ => return None,
        }
    }
    Some(events)
}

/// The entries of a run of whole entries, if every line of it is in the
/// writer's shape, as the parser reads them.
fn in_shape(part: &str) -> Option<Vec<Event>> {
    for line in part.split_terminator('\n') {
        let pair = line
            .strip_prefix("  - ")
            .or_else(|| line.strip_prefix("    "))?;
        let (key, value) = pair.split_once(": ")?;
        let plain = |c: u8| c.is_ascii_alphanumeric();
        if key.is_empty() || !key.bytes().all(plain) {
            return None;
        }
        // A value is a plain scalar of the characters the writer writes, or
        // a flow sequence of them closed on its line.
        let scalars = |v: &str| {
            !v.is_empty()
                && !v.starts_with(' ')
                && v.bytes()
                    .all(|c| plain(c) || matches!(c, b' ' | b'-' | b'.' | b'+' | b','))
        };
        let inner = value
            .strip_prefix('[')
            .map(|v| v.strip_suffix(']'))
            .unwrap_or(Some(value))?;
        if !scalars(inner) || inner.ends_with(' ') {
            return None;
        }
    }
    serde_yaml_ng::from_str(part).ok()
}

/// One object's state at one sample position.
///
/// Every field is optional because the format is a delta stream: an entry
/// states what changed, and what it omits stays in force. That is also why
/// this type must not invent defaults on read — an absent `gain` and a gain of
/// zero mean different things.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Event {
    #[serde(rename = "ID", default)]
    pub id: Option<u32>,
    #[serde(default)]
    pub sample_pos: Option<u64>,
    #[serde(default)]
    pub active: Option<bool>,
    #[serde(default)]
    pub pos: Option<Vec<Num>>,
    #[serde(default)]
    pub snap: Option<bool>,
    #[serde(default)]
    pub elevation: Option<bool>,
    #[serde(default)]
    pub zones: Option<Zones>,
    #[serde(default)]
    pub size: Option<Real>,
    #[serde(rename = "size3D", default)]
    pub size_3d: Option<Vec<Num>>,
    #[serde(default)]
    pub decorr: Option<u32>,
    #[serde(default)]
    pub importance: Option<Real>,
    /// Carried as `-inf` for silence, which is why it is a [`Num`] and not a
    /// plain float.
    #[serde(default)]
    pub gain: Option<Num>,
    #[serde(default)]
    pub ramp_length: Option<u32>,
    #[serde(default)]
    pub trim_bypass: Option<bool>,
    #[serde(default)]
    pub dialog: Option<i32>,
    #[serde(default)]
    pub music: Option<i32>,
    #[serde(default)]
    pub distance: Option<Real>,
    #[serde(default)]
    pub screen_factor: Option<Real>,
    #[serde(default)]
    pub depth_factor: Option<Real>,
    #[serde(default)]
    pub head_track_mode: Option<String>,
    #[serde(default)]
    pub binaural_render_mode: Option<String>,
}

impl Event {
    pub fn with_id(id: u32) -> Self {
        Self {
            id: Some(id),
            ..Self::default()
        }
    }

    /// What it states that is no value of its kind, if anything: a position
    /// that is not three coordinates, a number that is not finite, or a gain
    /// that is no finite factor. `-inf` decibels are, that of silence.
    pub(crate) fn misstated(&self) -> Option<&'static str> {
        let not_finite = |value: &Option<Real>| value.is_some_and(|v| !v.0.is_finite());
        let numbers = |list: &Option<Vec<Num>>| {
            let mut numbers = list.iter().flatten();
            numbers.all(|n| n.0.is_finite())
        };
        if self.pos.as_ref().is_some_and(|pos| pos.len() != 3) {
            return Some("the position, which is not three coordinates,");
        }
        if !numbers(&self.pos) {
            return Some("the position, which is not in finite numbers,");
        }
        let gain = self.gain.map_or(1.0, |gain| 10f64.powf(gain.0 / 20.0));
        if !gain.is_finite() {
            return Some("the gain, which is no finite factor,");
        }
        [
            (not_finite(&self.size), "the size"),
            (!numbers(&self.size_3d), "the size"),
            (not_finite(&self.importance), "the importance"),
            (not_finite(&self.distance), "the distance"),
            (not_finite(&self.screen_factor), "the screen factor"),
            (not_finite(&self.depth_factor), "the depth factor"),
        ]
        .into_iter()
        .find_map(|(wrong, what)| wrong.then_some(what))
    }

    fn write_into(&self, w: &mut Writer, indent: usize) {
        w.pair_opt(indent, "ID", self.id);
        w.pair_opt(indent, "samplePos", self.sample_pos);
        w.pair_opt(indent, "active", self.active);
        if let Some(pos) = &self.pos {
            w.flow(indent, "pos", pos);
        }
        w.pair_opt(indent, "snap", self.snap);
        w.pair_opt(indent, "elevation", self.elevation);
        w.pair_opt(indent, "zones", self.zones);
        w.pair_opt(indent, "size", self.size);
        if let Some(size) = &self.size_3d {
            w.flow(indent, "size3D", size);
        }
        w.pair_opt(indent, "decorr", self.decorr);
        w.pair_opt(indent, "importance", self.importance);
        w.pair_opt(indent, "gain", self.gain);
        w.pair_opt(indent, "rampLength", self.ramp_length);
        w.pair_opt(indent, "trimBypass", self.trim_bypass);
        w.pair_opt(indent, "dialog", self.dialog);
        w.pair_opt(indent, "music", self.music);
        w.pair_opt(indent, "distance", self.distance);
        w.pair_opt(indent, "screenFactor", self.screen_factor);
        w.pair_opt(indent, "depthFactor", self.depth_factor);
        w.text_opt(indent, "headTrackMode", self.head_track_mode.as_deref());
        w.text_opt(
            indent,
            "binauralRenderMode",
            self.binaural_render_mode.as_deref(),
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum Zones {
    #[default]
    #[serde(rename = "all")]
    All,
    #[serde(rename = "no back")]
    NoBack,
    #[serde(rename = "no sides")]
    NoSides,
    #[serde(rename = "center back")]
    CenterBack,
    #[serde(rename = "screen only")]
    ScreenOnly,
    #[serde(rename = "surround only")]
    SurroundOnly,
}

impl Zones {
    /// The zone constraint as the object metadata payload codes it: nought
    /// for none, then the five constraints in the order the master names
    /// them. The order is the one the bridge's master writer reads the
    /// payload's code back into a name with — see `docs/provenance.md`.
    pub fn code(self) -> u8 {
        match self {
            Self::All => 0,
            Self::NoBack => 1,
            Self::NoSides => 2,
            Self::CenterBack => 3,
            Self::ScreenOnly => 4,
            Self::SurroundOnly => 5,
        }
    }
}

/// The screen and depth factors as the object metadata payload codes them:
/// three bits for how far an object follows the screen, in eighths above
/// nought, and two for how far into it, in quarters. A screen factor of
/// nought is an object following the room, which the payload states by
/// leaving the pair out. See `docs/provenance.md` for the quantisation.
pub fn screen_codes(screen_factor: f64, depth_factor: f64) -> Option<(u8, u8)> {
    if !screen_factor.is_finite() || screen_factor <= 0.0 {
        return None;
    }
    let screen = ((screen_factor * 8.0).round() as i64)
        .saturating_sub(1)
        .clamp(0, 7) as u8;
    let depth = ((depth_factor / 0.25).round() as i64)
        .saturating_sub(1)
        .clamp(0, 3) as u8;
    Some((screen, depth))
}

impl fmt::Display for Zones {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::All => "all",
            Self::NoBack => "no back",
            Self::NoSides => "no sides",
            Self::CenterBack => "center back",
            Self::ScreenOnly => "screen only",
            Self::SurroundOnly => "surround only",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A master can state any finite factor.
    #[test]
    fn a_factor_past_every_code_takes_the_nearest() {
        assert_eq!(screen_codes(0.5, -1e20), Some((3, 0)));
        assert_eq!(screen_codes(1e20, 1e20), Some((7, 3)));
    }

    /// One bed entry and one object entry, in the exact shape real masters use.
    const SAMPLE: &str = "sampleRate: 48000\n\
        events:\n\
        \x20 - ID: 3\n\
        \x20   samplePos: 0\n\
        \x20   active: true\n\
        \x20   importance: 1.0\n\
        \x20   gain: 0\n\
        \x20   rampLength: 1152\n\
        \x20   trimBypass: false\n\
        \x20   headTrackMode: undefined\n\
        \x20   binauralRenderMode: off\n\
        \x20 - ID: 10\n\
        \x20   samplePos: 0\n\
        \x20   active: true\n\
        \x20   pos: [-1, 1, 0]\n\
        \x20   snap: false\n\
        \x20   elevation: true\n\
        \x20   zones: all\n\
        \x20   size: 0.0\n\
        \x20   importance: 1.0\n\
        \x20   gain: -inf\n\
        \x20   rampLength: 1152\n\
        \x20   trimBypass: false\n\
        \x20   dialog: -1\n\
        \x20   music: -1\n\
        \x20   screenFactor: 0.0\n\
        \x20   depthFactor: 0.25\n\
        \x20   headTrackMode: undefined\n\
        \x20   binauralRenderMode: undefined\n";

    /// `SAMPLE`'s entries, then `entries` of moving objects.
    fn stream(entries: usize) -> String {
        let mut text = String::from(SAMPLE);
        for n in 0..entries {
            let x = n as f64 / entries as f64 - 0.5;
            text += &format!(
                "  - ID: {}\n    samplePos: {}\n    pos: [{x}, {}, 0.8]\n",
                10 + n % 7,
                n * 1536,
                -x * 0.3
            );
            if n % 97 == 0 {
                text += "    gain: -inf\n    zones: no back\n    binauralRenderMode: off\n";
            }
        }
        text
    }

    /// Enough entries for eight parts, few enough to parse many times over.
    fn long() -> String {
        stream(400)
    }

    fn whole(text: &str) -> std::result::Result<EventStream, String> {
        serde_yaml_ng::from_str(text).map_err(|e| e.to_string())
    }

    /// What [`EventStream::parse`] does with `threads`: parts, or the whole.
    fn parse(text: &str, threads: usize) -> std::result::Result<EventStream, String> {
        match in_parts(text, threads) {
            Some(stream) => Ok(stream),
            None => whole(text),
        }
    }

    /// The byte each part but the first is cut after: an even share's end.
    fn shares(text: &str, threads: usize) -> Vec<usize> {
        let body = text.find("events:\n").unwrap() + "events:\n".len();
        (1..threads)
            .map(|part| body + (text.len() - body) / threads * part)
            .collect()
    }

    #[test]
    fn a_long_stream_parsed_in_parts_is_the_stream_parsed_whole() {
        let text = long();
        let expected = whole(&text).unwrap();
        for threads in [2, 3, 8] {
            assert_eq!(
                in_parts(&text, threads).expect("the writer's shape"),
                expected
            );
        }
        assert!(in_parts(&text, 1).is_none());
        // Without the sample rate, too.
        let bare = &text[text.find("events:").unwrap()..];
        assert_eq!(in_parts(bare, 8).unwrap(), whole(bare).unwrap());
        // More threads than entries: as many parts as there are entries.
        assert_eq!(in_parts(SAMPLE, 8).unwrap(), whole(SAMPLE).unwrap());
        // And through the door, at a length that is parsed in parts.
        let text = stream(22_000);
        assert!(text.len() > PARTS_FROM);
        assert_eq!(EventStream::parse(&text), whole(&text));
        let refused = text.replacen("    gain: -inf\n", "    gain: -inf\n    newField: 1\n", 1);
        assert_eq!(EventStream::parse(&refused), whole(&refused));
        assert!(
            EventStream::parse(&refused)
                .unwrap_err()
                .contains("newField")
        );
    }

    /// Whatever stands before the entries, other than the writer's own line,
    /// leaves the whole to the parser: a head that is a document by itself
    /// is not one the entries can follow.
    #[test]
    fn a_long_stream_under_another_head_is_parsed_whole() {
        let text = long();
        let body = &text[text.find("events:").unwrap()..];
        for head in [
            "sampleRate: 48000\n...\n",
            "{sampleRate: 48000}\n",
            "{}\n",
            "  sampleRate: 48000\n",
            "\"\\x65vents\": []\n",
            "events: []\n",
            "sampleRate: 48000\nsampleRate: 48000\n",
            "sampleRate: 048000\n",
            "sampleRate: +48000\n",
            "sampleRate: 0x10\n",
            "sampleRate: 4294967296\n",
            "sampleRate: 48000 \n",
            "sampleRate: 48000 # Hz\n",
            "sampleRate: 48000\r\n",
            "sampleRate:\n",
            "---\n",
            "---\nsampleRate: 48000\n",
            "# a master\nsampleRate: 48000\n",
            "\u{feff}sampleRate: 48000\n",
            "sampleRate: 48000\n\n",
            "frameRate: 24\n",
        ] {
            let text = format!("{head}{body}");
            assert!(in_parts(&text, 8).is_none(), "{head:?}");
            assert_eq!(EventStream::parse(&text), whole(&text), "{head:?}");
        }
        for rate in ["0", "1", "44100", "999999999"] {
            let text = format!("sampleRate: {rate}\n{body}");
            assert_eq!(
                in_parts(&text, 8).expect(rate),
                whole(&text).unwrap(),
                "{rate}"
            );
        }
    }

    /// Anything a part could not be parsed apart for leaves the whole to the
    /// parser, and an error is the whole document's: wherever it stands —
    /// in the first part, the last, at the very end, or where a part is cut.
    #[test]
    fn a_long_stream_out_of_the_writers_shape_is_parsed_whole() {
        let text = long();
        let boundary = |near: usize| near + text[near..].find("\n  - ").unwrap() + 1;
        let first = boundary(text.find("events:").unwrap());
        let mut places = vec![first, boundary(text.len() / 2), text.len()];
        places.extend(shares(&text, 8).into_iter().map(boundary));
        for extra in [
            "  - ID: &a 4\n",
            "  - ID: *a\n",
            "  - ID: !!int 4\n",
            "  - headTrackMode: \"a b\"\n",
            "  - headTrackMode: 'a'\n",
            "  - headTrackMode: a\n      b\n",
            "  - headTrackMode: a\n    b\n",
            "  - pos: [1,\n      2, 3]\n",
            "  - pos: [[1], 2, 3]\n",
            "  - pos: [1, 2, 3] \n",
            "  - pos: []\n",
            "  - ID: 4 # four\n",
            "  - headTrackMode: |\n      a\n",
            "  - headTrackMode: a: b\n",
            "  - headTrackMode: é\n",
            "  - headTrackMode:\n",
            "  - headTrackMode:  a\n",
            "  - ID: 4\r\n",
            "  - ID: 4\n\tsnap: true\n",
            "\n",
            "  - 5\n",
            "  - {ID: 4}\n",
            "  -   ID: 4\n",
            "  - ID: 4\n     snap: true\n",
            "  - ID: 4\n  snap: true\n",
            "sampleRate: 44100\n",
            "---\n",
            "...\n",
            "  - ID: 4\n    newField: 1\n",
            "  - ID: 4\n    ID: 5\n",
            "  - ID: four\n",
            "  - <<: 4\n",
        ] {
            for &at in &places {
                let text = format!("{}{extra}{}", &text[..at], &text[at..]);
                assert!(in_parts(&text, 8).is_none(), "{extra:?} at {at}");
                assert_eq!(EventStream::parse(&text), whole(&text), "{extra:?} at {at}");
            }
        }
        // Without its last line feed, and with entries stated twice.
        let open = text.trim_end();
        assert!(in_parts(open, 8).is_none());
        assert_eq!(EventStream::parse(open), whole(open));
        let twice = format!("events:\n  - ID: 1\n{text}");
        assert!(in_parts(&twice, 8).is_none());
        assert_eq!(EventStream::parse(&twice), whole(&twice));
    }

    /// Values the writer does not write but the shape lets through are the
    /// parser's to read, in a part as in the whole: the same value, or the
    /// whole document's error. Not `.nan`, which no value equals, itself
    /// included.
    #[test]
    fn a_long_stream_with_values_of_any_kind_reads_as_the_whole_does() {
        let text = long();
        let at = text.len() / 2 + text[text.len() / 2..].find("\n  - ").unwrap() + 1;
        for value in [
            "- 1", "-", "--- a", ".inf", "-.inf", "null", "Null", "yes", "no", "on", "off", "true",
            "0x1F", "0o17", "017", "1e3", "1.5", "+1", ", a", "a, b", "a - b", "1 2", "1.2.3",
            "-inf", "+.inf",
        ] {
            for key in ["headTrackMode", "gain", "ID", "active", "size", "zones"] {
                let extra = format!("  - {key}: {value}\n");
                let text = format!("{}{extra}{}", &text[..at], &text[at..]);
                assert_eq!(parse(&text, 8), whole(&text), "{extra:?}");
            }
            let extra = format!("  - pos: [{value}, 1, 0]\n");
            let text = format!("{}{extra}{}", &text[..at], &text[at..]);
            assert_eq!(parse(&text, 8), whole(&text), "{extra:?}");
        }
    }

    /// A share of the bytes may end inside a character: the text is cut at
    /// an entry all the same, and what is not in the writer's shape is read
    /// whole.
    #[test]
    fn a_share_ending_inside_a_character_is_no_place_to_cut() {
        let text = long();
        for threads in [2, 8] {
            for share in shares(&text, threads) {
                let line = share - text[..share].rfind('\n').unwrap();
                let start = share - line + 1;
                // A line of two-byte characters across the share's end,
                // at either parity.
                for pad in [0, 1] {
                    let extra = format!(
                        "  - headTrackMode: {}{}\n",
                        "a".repeat(pad),
                        "é".repeat(200)
                    );
                    let text = format!("{}{extra}{}", &text[..start], &text[start..]);
                    assert!(in_parts(&text, threads).is_none());
                    assert_eq!(EventStream::parse(&text), whole(&text));
                }
            }
        }
    }

    /// What two readings must share to be the same: every value, and the
    /// spelling it is written back with, which tells a nought from a minus
    /// nought where `==` does not.
    fn same(a: &Option<Vec<Event>>, b: &std::result::Result<EventStream, String>) -> bool {
        let Some(a) = a else { return true };
        let a = EventStream {
            sample_rate: None,
            events: a.clone(),
        };
        b.as_ref()
            .is_ok_and(|b| a == *b && a.to_yaml() == b.to_yaml())
    }

    /// An entry stating every field, as the writer writes it.
    fn full() -> Event {
        Event {
            id: Some(4_000_000),
            sample_pos: Some(123_456_789_012_345_678),
            active: Some(false),
            pos: Some(vec![Num(-0.4516129032258065), Num(1.0), Num(0.0)]),
            snap: Some(true),
            elevation: Some(false),
            zones: Some(Zones::SurroundOnly),
            size: Some(Real(0.0)),
            size_3d: Some(vec![Num(0.25), Num(0.5), Num(1.0)]),
            decorr: Some(2),
            importance: Some(Real(1.0)),
            gain: Some(Num(f64::NEG_INFINITY)),
            ramp_length: Some(1536),
            trim_bypass: Some(true),
            dialog: Some(-1),
            music: Some(7),
            distance: Some(Real(2.5)),
            screen_factor: Some(Real(0.125)),
            depth_factor: Some(Real(0.25)),
            head_track_mode: Some("undefined".into()),
            binaural_render_mode: Some("off".into()),
        }
    }

    /// What the writer writes is read without the parser, every field of
    /// it, to what the parser reads.
    #[test]
    fn what_the_writer_writes_is_read_as_written() {
        let body = |text: &str| text[text.find("events:\n").unwrap() + 8..].to_owned();
        for text in [SAMPLE.to_owned(), long()] {
            let read = as_written(&body(&text)).expect("the writer's spelling");
            assert_eq!(read, whole(&text).unwrap().events);
        }
        let stream = EventStream {
            sample_rate: None,
            events: vec![full(), Event::with_id(0), full()],
        };
        let text = stream.to_yaml();
        assert_eq!(text.lines().count(), 1 + 21 + 1 + 21);
        assert_eq!(as_written(&body(&text)), Some(stream.events.clone()));
        assert_eq!(whole(&text).unwrap(), stream);
        // Each field alone, so that none is read into another's place.
        let empty = Event::default();
        for line in text.lines().skip(1).take(21) {
            let entry = format!("  - {}\n", line.trim_start().trim_start_matches("- "));
            let read = as_written(&entry).expect(line);
            assert_eq!(read, whole(&format!("events:\n{entry}")).unwrap().events);
            assert_ne!(read[0], empty, "{line}");
        }
        // Numbers as floats are written: the shortest that reads back.
        let numbers = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.1,
            -0.32258064516129037,
            1e-7,
            5e-324,
            123456789012345.0,
            1234567890123456.0,
            9007199254740993.0,
            0.1 + 0.2,
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::NEG_INFINITY,
        ];
        for x in numbers {
            let event = Event {
                pos: Some(vec![Num(x), Num(-x), Num(x / 3.0)]),
                gain: Some(Num(x)),
                size: Some(Real(x)),
                ..Event::default()
            };
            let stream = EventStream {
                sample_rate: None,
                events: vec![event],
            };
            let text = stream.to_yaml();
            let read = as_written(&body(&text));
            assert!(same(&read, &whole(&text)), "{x}: {read:?}");
        }
    }

    /// The reading without the parser takes a value only where the parser
    /// reads the same one: any other spelling, under any key, is either left
    /// to the parser or read to its value, sign of nought included.
    #[test]
    fn a_value_is_read_as_written_only_where_the_parser_agrees() {
        const KEYS: [&str; 21] = [
            "ID",
            "samplePos",
            "active",
            "pos",
            "snap",
            "elevation",
            "zones",
            "size",
            "size3D",
            "decorr",
            "importance",
            "gain",
            "rampLength",
            "trimBypass",
            "dialog",
            "music",
            "distance",
            "screenFactor",
            "depthFactor",
            "headTrackMode",
            "binauralRenderMode",
        ];
        let values = [
            "0",
            "-0",
            "+0",
            "00",
            "007",
            "-007",
            "1",
            "-1",
            "+1",
            "0.0",
            "-0.0",
            "0.5",
            "-0.5",
            "00.5",
            "1.",
            ".5",
            "-.5",
            "1.5.2",
            "1e3",
            "1.0e3",
            "1E3",
            "0x1F",
            "-0x1F",
            "0o17",
            "0b11",
            "999999999",
            "1000000000",
            "4294967295",
            "4294967296",
            "-2147483648",
            "2147483648",
            "-999999999",
            "999999999999999",
            "1000000000000000",
            "9007199254740993",
            "-9007199254740993",
            "999999999999999999",
            "1000000000000000000",
            "18446744073709551615",
            "18446744073709551616",
            "340282366920938463463374607431768211456",
            "0.30000000000000004",
            "0.1000000000000000055511151231257827021181583404541015625",
            "123456789012345678901234567890123456789.5",
            "99999999999999999999.5",
            "-18446744073709551616.25",
            "12345678901234567890123456789012345678.5",
            "[1, 18446744073709551616.25, 0]",
            "inf",
            "-inf",
            "+inf",
            ".inf",
            "-.inf",
            "+.inf",
            ".Inf",
            "nan",
            ".nan",
            "NaN",
            "-nan",
            "infinity",
            "-infinity",
            "true",
            "false",
            "True",
            "FALSE",
            "yes",
            "no",
            "on",
            "off",
            "y",
            "n",
            "null",
            "Null",
            "NULL",
            "~",
            "undefined",
            "all",
            "no back",
            "no sides",
            "center back",
            "screen only",
            "surround only",
            "No back",
            "no  back",
            "allx",
            "a",
            "A1",
            "a b",
            "a-b",
            "a.b",
            "-",
            "--",
            ".",
            "+",
            "1 2",
            "1, 2",
            "1 ,2",
            "- 1",
            "-a",
            "1_000",
            "１",
            "é",
            "[1, 2, 3]",
            "[1,2,3]",
            "[1, 2,3]",
            "[ 1, 2, 3]",
            "[1, 2, 3 ]",
            "[1]",
            "[]",
            "[-0]",
            "[-0.0, 0, 1e3]",
            "[1, -inf, 0.5]",
            "[1, null, 2]",
            "[~]",
            "[a]",
            "[true, 1, 2]",
            "[1, 2, 3, 4, 5]",
            "[[1], 2]",
            "[1, 2",
            "1, 2]",
            "[1; 2]",
            "[007, 1, 2]",
        ];
        let mut taken = 0;
        for key in KEYS {
            for value in values {
                let entry = format!("  - {key}: {value}\n");
                let read = as_written(&entry);
                let parsed = whole(&format!("events:\n{entry}"));
                assert!(same(&read, &parsed), "{entry:?}: {read:?} and {parsed:?}");
                taken += usize::from(read.is_some());
                // After another key of the entry, and stated twice.
                let other = if key == "ID" { "snap: true" } else { "ID: 4" };
                let entry = format!("  - {other}\n    {key}: {value}\n");
                let read = as_written(&entry);
                let parsed = whole(&format!("events:\n{entry}"));
                assert!(same(&read, &parsed), "{entry:?}: {read:?} and {parsed:?}");
                let twice = format!("  - {key}: {value}\n    {key}: {value}\n");
                assert_eq!(as_written(&twice), None, "{twice:?}");
            }
        }
        // Not a check that passes by taking nothing.
        assert!(taken > 150, "{taken}");
        // Lines that are no key of an entry.
        for part in [
            "    ID: 4\n",
            "  - ID: 4\n\n",
            "  - ID: 4\n  snap: true\n",
            "  - ID: 4\n     snap: true\n",
            "  - ID: 4\n    newField: 1\n",
            "  - ID: 4\n    id: 1\n",
            "  - ID: 4\r\n",
            "  - ID:  4\n",
            "  - ID: 4 \n",
            "  - ID:4\n",
            "  - ID:\n",
            "  - ID\n",
            "  -  ID: 4\n",
            "  - \n",
            "- ID: 4\n",
        ] {
            assert_eq!(as_written(part), None, "{part:?}");
        }
    }

    #[test]
    fn parses_a_real_event_stream() {
        let stream = EventStream::parse(SAMPLE).unwrap();
        assert_eq!(stream.sample_rate, Some(48000));
        assert_eq!(stream.events.len(), 2);

        let bed = &stream.events[0];
        assert_eq!(bed.id, Some(3));
        assert!(bed.pos.is_none(), "a bed entry carries no position");
        assert_eq!(bed.binaural_render_mode.as_deref(), Some("off"));

        let object = &stream.events[1];
        assert_eq!(object.pos, Some(vec![Num(-1.0), Num(1.0), Num(0.0)]));
        assert_eq!(object.zones, Some(Zones::All));
        assert!(object.gain.unwrap().0.is_infinite());
    }

    #[test]
    fn writes_back_exactly_what_it_read() {
        let stream = EventStream::parse(SAMPLE).unwrap();
        assert_eq!(stream.to_yaml(), SAMPLE);
    }

    /// `off` is a boolean in YAML 1.1 and a string in 1.2. Getting this wrong
    /// silently turns a render mode into `false`.
    #[test]
    fn off_stays_a_render_mode() {
        let stream = EventStream::parse(SAMPLE).unwrap();
        assert!(stream.to_yaml().contains("binauralRenderMode: off"));
        let again = EventStream::parse(&stream.to_yaml()).unwrap();
        assert_eq!(stream, again);
    }

    #[test]
    fn an_unknown_key_is_refused() {
        let text = SAMPLE.replace("    active: true\n", "    active: true\n    newField: 1\n");
        let err = EventStream::parse(&text).unwrap_err();
        assert!(err.contains("newField"), "{err}");
    }

    /// Absent is not zero: a delta stream that fills in omitted fields on read
    /// re-asserts values that were never sent.
    #[test]
    fn an_omitted_field_stays_omitted() {
        let stream = EventStream::parse("events:\n  - ID: 3\n").unwrap();
        assert_eq!(stream.events[0], Event::with_id(3));
        assert_eq!(stream.to_yaml(), "events:\n  - ID: 3\n");
    }
}
