//! The master set's event stream — the `.atmos.metadata` file.
//!
//! One entry per object per update, in sample order. A real programme runs to
//! tens of thousands of entries per master, so this is the one document in the
//! format where reading and writing cost anything: everything here avoids a
//! second pass over the text.
//!
//! A stream of a megabyte or more, in the shape this module writes, is
//! parsed in parts on up to eight threads ([`EventStream::parse`]); any
//! other text is parsed whole.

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
/// writer's shape.
fn entries(part: &str) -> Option<Vec<Event>> {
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
    let screen = ((screen_factor * 8.0).round() as i64 - 1).clamp(0, 7) as u8;
    let depth = ((depth_factor / 0.25).round() as i64 - 1).clamp(0, 3) as u8;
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
