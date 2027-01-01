//! Reading and writing the `axml` payload.
//!
//! # Strict where there is proof, tolerant where there is not
//!
//! The master-format model in this crate is `deny_unknown_fields`, and that is
//! defensible because real masters prove it complete. Nothing comparable
//! exists for ADM here: no third-party ADM file is available on this machine,
//! and the only local ADM implementation is one whose licence forbids using it
//! as a source. Being equally strict would mean rejecting real files on the
//! strength of a model nothing has tested.
//!
//! So the reader is tolerant — and tolerant is not the same as careless. An
//! element it does not model is **counted and reported**, never silently
//! dropped. A conversion that loses something says what it lost, which is the
//! honest form of "lossless" when the target format genuinely cannot hold the
//! source's every element.
//!
//! Namespace prefixes are ignored: `<adm:audioObject>` and `<audioObject>` are
//! the same element, and real documents disagree about which to write.

use super::model::*;
use super::time::Time;
use hz_core::{Error, Result};
use quick_xml::Reader;
use quick_xml::events::Event;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// What a read left behind, so a caller can say so rather than pretend.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ignored {
    /// Element name to how many times it was skipped.
    pub elements: BTreeMap<String, usize>,
    /// The same of values that cannot be read and that nothing is made of. One
    /// that something would be made of is refused.
    pub unreadable: BTreeMap<String, usize>,
}

impl Ignored {
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty() && self.unreadable.is_empty()
    }

    fn note(&mut self, name: &str) {
        *self.elements.entry(name.to_string()).or_default() += 1;
    }

    fn note_unreadable(&mut self, name: &str) {
        *self.unreadable.entry(name.to_string()).or_default() += 1;
    }
}

/// The result of reading an `axml` payload.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Parsed {
    pub adm: AudioFormatExtended,
    pub ignored: Ignored,
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

pub fn parse(path: &Path, text: &str) -> Result<Parsed> {
    let mut reader = Reader::from_str(text);
    // `read_text` trims the whole of a text, which can come in several pieces.
    reader.config_mut().trim_text(false);
    // `<a/>` is `<a></a>`, and is to be read and refused alike.
    reader.config_mut().expand_empty_elements = true;

    let mut parsed = Parsed::default();
    let mut found = false;

    loop {
        match reader
            .read_event()
            .map_err(|e| Error::malformed(path, format!("axml: {e}")))?
        {
            // `audioFormatExtended` may sit at any depth: bare, or wrapped in
            // an ebuCore document. Finding it by name rather than by path
            // accepts both without caring which.
            Event::Start(e) if local(e.local_name().as_ref()) == "audioFormatExtended" => {
                found = true;
                read_format_extended(path, &mut reader, &mut parsed)?;
            }
            Event::Eof => break,
            _ => {}
        }
    }

    if !found {
        return Err(Error::malformed(path, "axml has no audioFormatExtended"));
    }
    Ok(parsed)
}

fn read_format_extended(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    parsed: &mut Parsed,
) -> Result<()> {
    loop {
        let event = reader
            .read_event()
            .map_err(|e| Error::malformed(path, format!("axml: {e}")))?;
        match event {
            Event::Start(e) => {
                let name = local(e.local_name().as_ref()).to_string();
                let attrs = attributes(path, &e)?;
                match name.as_str() {
                    "audioProgramme" => {
                        let v = read_programme(path, reader, &attrs, parsed)?;
                        parsed.adm.programmes.push(v);
                    }
                    "audioContent" => {
                        let v = read_content(path, reader, &attrs, parsed)?;
                        parsed.adm.contents.push(v);
                    }
                    "audioObject" => {
                        let v = read_object(path, reader, &attrs, parsed)?;
                        parsed.adm.objects.push(v);
                    }
                    "audioPackFormat" => {
                        let v = read_pack_format(path, reader, &attrs, parsed)?;
                        parsed.adm.pack_formats.push(v);
                    }
                    "audioChannelFormat" => {
                        let v = read_channel_format(path, reader, &attrs, parsed)?;
                        parsed.adm.channel_formats.push(v);
                    }
                    "audioStreamFormat" => {
                        let v = read_stream_format(path, reader, &attrs, parsed)?;
                        parsed.adm.stream_formats.push(v);
                    }
                    "audioTrackFormat" => {
                        let v = read_track_format(path, reader, &attrs, parsed)?;
                        parsed.adm.track_formats.push(v);
                    }
                    "audioTrackUID" => {
                        let v = read_track_uid(path, reader, &attrs, parsed)?;
                        parsed.adm.track_uids.push(v);
                    }
                    other => {
                        parsed.ignored.note(other);
                        skip(path, reader, other)?;
                    }
                }
            }
            Event::End(_) => return Ok(()),
            Event::Eof => return Err(cut_short(path)),
            _ => {}
        }
    }
}

/// What [`read_children`]'s `child` made of an element.
enum Child {
    Read,
    NotModelled,
    /// Of an element that nothing is made of.
    Unreadable,
}

/// Read the children of the element in progress, handing each to `child`.
///
/// What it does not model is noted as ignored and skipped, so no branch can
/// drop an element by omission. One it read is refused if it holds elements,
/// which may be where its value is, or nothing: it would pass for one that is
/// not there. Those named in `spare` are kept in the model and nothing is made
/// of them, so they are noted instead.
fn read_children<F>(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    parsed: &mut Parsed,
    spare: &[&str],
    mut child: F,
) -> Result<()>
where
    F: FnMut(&str, &Attrs, &str) -> Child,
{
    loop {
        let event = reader
            .read_event()
            .map_err(|e| Error::malformed(path, format!("axml: {e}")))?;
        match event {
            Event::Start(e) => {
                let name = local(e.local_name().as_ref()).to_string();
                let attrs = attributes(path, &e)?;
                let (text, nested) = read_text(path, reader, &name)?;
                if spare.contains(&name.as_str()) && (nested || text.is_empty()) {
                    parsed.ignored.note_unreadable(&name);
                    continue;
                }
                match child(&name, &attrs, &text) {
                    Child::NotModelled => parsed.ignored.note(&name),
                    Child::Unreadable => parsed.ignored.note_unreadable(&name),
                    Child::Read if nested => {
                        return Err(Error::malformed(
                            path,
                            format!("axml: `{name}` holds elements where its value should be"),
                        ));
                    }
                    Child::Read if text.is_empty() => {
                        return Err(Error::malformed(
                            path,
                            format!("axml: `{name}` is there and holds no value"),
                        ));
                    }
                    Child::Read => {}
                }
            }
            Event::End(_) => return Ok(()),
            Event::Eof => return Err(cut_short(path)),
            _ => {}
        }
    }
}

fn read_programme(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    attrs: &Attrs,
    parsed: &mut Parsed,
) -> Result<AudioProgramme> {
    let mut value = AudioProgramme {
        id: attrs.get("audioProgrammeID"),
        name: attrs.get("audioProgrammeName"),
        start: attrs.spare("start", parsed, |text| Time::parse(path, text).ok()),
        end: attrs.spare("end", parsed, |text| Time::parse(path, text).ok()),
        content_refs: Vec::new(),
    };
    let mut refs = Vec::new();
    read_children(
        path,
        reader,
        parsed,
        &["audioContentIDRef"],
        |name, _, text| match name {
            "audioContentIDRef" => {
                refs.push(text.to_string());
                Child::Read
            }
            _ => Child::NotModelled,
        },
    )?;
    value.content_refs = refs;
    Ok(value)
}

fn read_content(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    attrs: &Attrs,
    parsed: &mut Parsed,
) -> Result<AudioContent> {
    let mut refs = Vec::new();
    read_children(
        path,
        reader,
        parsed,
        &["audioObjectIDRef"],
        |name, _, text| match name {
            "audioObjectIDRef" => {
                refs.push(text.to_string());
                Child::Read
            }
            _ => Child::NotModelled,
        },
    )?;
    Ok(AudioContent {
        id: attrs.get("audioContentID"),
        name: attrs.get("audioContentName"),
        object_refs: refs,
    })
}

fn read_object(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    attrs: &Attrs,
    parsed: &mut Parsed,
) -> Result<AudioObject> {
    let mut packs = Vec::new();
    let mut uids = Vec::new();
    let importance = attrs.0.get("importance");
    let importance =
        importance.and_then(|rank| of_the_whole("importance", &Attrs::default(), rank));
    if importance.is_some() {
        parsed.ignored.note("importance");
    }
    let mut overall: Vec<_> = importance.into_iter().collect();
    read_children(
        path,
        reader,
        parsed,
        &["audioPackFormatIDRef", "audioTrackUIDRef"],
        |name, attrs, text| match name {
            "gain" | "mute" | "positionOffset" => {
                overall.extend(of_the_whole(name, attrs, text));
                Child::NotModelled
            }
            "audioPackFormatIDRef" => {
                packs.push(text.to_string());
                Child::Read
            }
            "audioTrackUIDRef" => {
                uids.push(text.to_string());
                Child::Read
            }
            _ => Child::NotModelled,
        },
    )?;
    overall.sort();
    Ok(AudioObject {
        id: attrs.get("audioObjectID"),
        name: attrs.get("audioObjectName"),
        start: attrs.time(path, "start")?,
        duration: attrs.time(path, "duration")?,
        pack_format_refs: packs,
        track_uid_refs: uids,
        overall,
    })
}

/// What an `audioObject` states of the whole of itself, the same for the same value
/// however it is written, or as it is written where that is no value. Nothing where
/// it is what holds where nothing is stated.
fn of_the_whole(name: &str, attrs: &Attrs, text: &str) -> Option<String> {
    let mut bad = None;
    let (unit, axis) = (attrs.get("gainUnit"), attrs.get("coordinate"));
    let value = match (name, unit.as_str()) {
        ("mute", _) => flag(name, text, &mut bad).map(|mute| f64::from(u8::from(mute))),
        ("gain", "dB") => decibels(name, text, &mut bad),
        (_, "" | "linear") => finite(name, text, &mut bad),
        _ => None,
    };
    let usual = match name {
        "gain" => 1.0,
        "importance" => 10.0,
        _ => 0.0,
    };
    match value.filter(|_| bad.is_none()) {
        Some(value) if value == usual => None,
        Some(value) => Some(format!("{name} {axis} {value}")),
        None => Some(format!("{name} {axis} {unit} {text}")),
    }
}

fn read_pack_format(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    attrs: &Attrs,
    parsed: &mut Parsed,
) -> Result<AudioPackFormat> {
    let mut refs = Vec::new();
    read_children(
        path,
        reader,
        parsed,
        &["audioChannelFormatIDRef"],
        |name, _, text| match name {
            "audioChannelFormatIDRef" => {
                refs.push(text.to_string());
                Child::Read
            }
            _ => Child::NotModelled,
        },
    )?;
    // Its channels state their own, which is the one that is gone by.
    let type_definition = attrs.type_definition(path).unwrap_or_else(|_| {
        parsed.ignored.note_unreadable("typeDefinition");
        TypeDefinition::Objects
    });
    Ok(AudioPackFormat {
        id: attrs.get("audioPackFormatID"),
        name: attrs.get("audioPackFormatName"),
        type_definition,
        channel_format_refs: refs,
    })
}

fn read_channel_format(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    attrs: &Attrs,
    parsed: &mut Parsed,
) -> Result<AudioChannelFormat> {
    let id = attrs.get("audioChannelFormatID");
    let name = attrs.get("audioChannelFormatName");
    let type_definition = attrs.type_definition(path)?;

    let mut frequency = Frequency::default();
    let mut blocks = Vec::new();
    loop {
        let event = reader
            .read_event()
            .map_err(|e| Error::malformed(path, format!("axml: {e}")))?;
        match event {
            Event::Start(e) => {
                let child = local(e.local_name().as_ref()).to_string();
                let child_attrs = attributes(path, &e)?;
                if child == "audioBlockFormat" {
                    blocks.push(read_block_format(path, reader, &child_attrs, parsed)?);
                } else if child == "frequency" {
                    // `<frequency typeDefinition="lowPass">120</frequency>`
                    let (text, nested) = read_text(path, reader, &child)?;
                    let limit = match child_attrs.get("typeDefinition").as_str() {
                        "lowPass" => &mut frequency.low_pass,
                        "highPass" => &mut frequency.high_pass,
                        other => {
                            parsed.ignored.note(&format!("frequency[{other}]"));
                            continue;
                        }
                    };
                    let value = text.parse().ok().filter(|hz: &f64| hz.is_finite());
                    if nested || value.is_none() {
                        parsed.ignored.note_unreadable(&child);
                        continue;
                    }
                    *limit = value;
                } else {
                    parsed.ignored.note(&child);
                    skip(path, reader, &child)?;
                }
            }
            Event::End(_) => break,
            Event::Eof => return Err(cut_short(path)),
            _ => {}
        }
    }

    Ok(AudioChannelFormat {
        id,
        name,
        type_definition,
        frequency,
        blocks,
    })
}

fn read_block_format(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    attrs: &Attrs,
    parsed: &mut Parsed,
) -> Result<AudioBlockFormat> {
    let mut block = AudioBlockFormat {
        id: attrs.get("audioBlockFormatID"),
        rtime: attrs.time(path, "rtime")?,
        duration: attrs.time(path, "duration")?,
        ..Default::default()
    };

    // Coordinates arrive one element at a time, each tagged by axis, and the
    // set that arrives says which system is in use.
    let mut cartesian = [None; 3];
    let mut polar = [None; 3];
    let mut positioned = false;
    let mut unit_error = None;
    let mut jump_flag = None;
    let mut jump_length: Option<Time> = None;
    let mut jump_length_error = None;
    let mut unreadable = None;

    read_children(
        path,
        reader,
        parsed,
        &["height", "depth", "diffuse"],
        |name, attrs, text| {
            match name {
                "cartesian" => block.cartesian = flag(name, text, &mut unreadable),
                "position" => {
                    // How far a speaker may stand from its place is not its place.
                    match attrs.0.get("bound").map(String::as_str) {
                        None => {}
                        Some("min" | "max") => return Child::NotModelled,
                        Some(bound) => {
                            unreadable = Some(("position bound".to_string(), bound.to_string()));
                        }
                    }
                    positioned = true;
                    let value = finite(name, text, &mut unreadable);
                    match attrs.get("coordinate").as_str() {
                        "X" => cartesian[0] = value,
                        "Y" => cartesian[1] = value,
                        "Z" => cartesian[2] = value,
                        "azimuth" => polar[0] = value,
                        "elevation" => polar[1] = value,
                        "distance" => polar[2] = value,
                        axis => {
                            unreadable =
                                Some(("position coordinate".to_string(), axis.to_string()));
                        }
                    }
                }
                "gain" => match attrs.0.get("gainUnit").map(String::as_str) {
                    None | Some("linear") => {
                        block.gain = finite(name, text, &mut unreadable);
                        // One that turns the sound over: a master states its gains in
                        // decibels, which have no word for it but silence.
                        if block.gain.is_some_and(|gain| gain < 0.0) {
                            unreadable = Some((name.to_string(), text.to_string()));
                        }
                    }
                    Some("dB") => block.gain = decibels(name, text, &mut unreadable),
                    Some(unit) => unit_error = Some(unit.to_string()),
                },
                "width" => block.width = finite(name, text, &mut unreadable),
                "height" | "depth" | "diffuse" => {
                    let value = text.parse().ok().filter(|value: &f64| value.is_finite());
                    if value.is_none() {
                        return Child::Unreadable;
                    }
                    match name {
                        "height" => block.height = value,
                        "depth" => block.depth = value,
                        _ => block.diffuse = value,
                    }
                }
                "importance" => block.importance = stated(name, text, &mut unreadable),
                "speakerLabel" => block.speaker_label = Some(text.to_string()),
                "jumpPosition" => {
                    jump_flag = flag(name, text, &mut unreadable);
                    if let Some(length) = attrs.0.get("interpolationLength") {
                        // An interpolation length is a duration, and the elapsed
                        // seconds form is what the attribute carries.
                        match parse_interpolation_length(length) {
                            Some(time) => jump_length = Some(time),
                            None => jump_length_error = Some(length.clone()),
                        }
                    }
                }
                _ => return Child::NotModelled,
            }
            Child::Read
        },
    )?;

    if let Some((name, bad)) = unreadable {
        return Err(Error::malformed(
            path,
            format!("{name} `{bad}` in a block is no value of its kind"),
        ));
    }
    if let Some(unit) = unit_error {
        return Err(Error::malformed(
            path,
            format!("gainUnit `{unit}` in a block is neither `linear` nor `dB`"),
        ));
    }
    if let Some(bad) = jump_length_error {
        return Err(Error::malformed(
            path,
            format!("interpolationLength `{bad}` is neither a time nor a number of seconds"),
        ));
    }

    block.position = match (cartesian, polar) {
        ([Some(x), Some(y), Some(z)], _) => Some(Position::Cartesian { x, y, z }),
        (_, [Some(azimuth), Some(elevation), distance]) => Some(Position::Polar {
            azimuth,
            elevation,
            // Distance is optional and defaults to the unit sphere.
            distance: distance.unwrap_or(1.0),
        }),
        // So is the height of a position on the floor plan.
        ([Some(x), Some(y), None], _) => Some(Position::Cartesian { x, y, z: 0.0 }),
        // No position at all is a block that states none; a part of one is
        // not, and read as none it would leave its object silent.
        _ if positioned => {
            return Err(Error::malformed(
                path,
                format!(
                    "the position in block `{}` needs X and Y, or azimuth and elevation",
                    block.id
                ),
            ));
        }
        _ => None,
    };
    if let Some(flag) = jump_flag {
        block.jump_position = Some(JumpPosition {
            flag,
            interpolation_length: jump_length,
        });
    }

    Ok(block)
}

/// What a block states for a value, told in `bad` where it cannot be read: it
/// would pass for nothing stated.
fn stated<T: std::str::FromStr>(
    name: &str,
    text: &str,
    bad: &mut Option<(String, String)>,
) -> Option<T> {
    let text = text.trim();
    let value = text.parse().ok();
    if value.is_none() {
        *bad = Some((name.to_string(), text.to_string()));
    }
    value
}

/// [`stated`] of a flag, which is 0 or 1 or their names.
fn flag(name: &str, text: &str, bad: &mut Option<(String, String)>) -> Option<bool> {
    match text.trim() {
        "0" => Some(false),
        "1" => Some(true),
        word => stated(name, &word.to_ascii_lowercase(), bad),
    }
}

/// [`stated`] of a number, which is finite: `NaN` and `inf` parse as one.
fn finite(name: &str, text: &str, bad: &mut Option<(String, String)>) -> Option<f64> {
    let value = stated::<f64>(name, text, bad);
    if value.is_some_and(|value| !value.is_finite()) {
        *bad = Some((name.to_string(), text.trim().to_string()));
    }
    value
}

/// [`finite`] of a gain stated in decibels, as the linear factor the model
/// holds. `-inf` is silence.
fn decibels(name: &str, text: &str, bad: &mut Option<(String, String)>) -> Option<f64> {
    let db = stated::<f64>(name, text, bad)?;
    let linear = 10f64.powf(db / 20.0);
    // Zero of `-inf`; no number of `NaN`, and none of more decibels than a
    // factor holds.
    if !linear.is_finite() {
        *bad = Some((name.to_string(), text.trim().to_string()));
    }
    Some(linear)
}

fn read_stream_format(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    attrs: &Attrs,
    parsed: &mut Parsed,
) -> Result<AudioStreamFormat> {
    let mut channel = None;
    let mut pack = None;
    let mut tracks = Vec::new();
    read_children(
        path,
        reader,
        parsed,
        &["audioPackFormatIDRef", "audioTrackFormatIDRef"],
        |name, _, text| match name {
            "audioChannelFormatIDRef" => {
                channel = Some(text.to_string());
                Child::Read
            }
            "audioPackFormatIDRef" => {
                pack = Some(text.to_string());
                Child::Read
            }
            "audioTrackFormatIDRef" => {
                tracks.push(text.to_string());
                Child::Read
            }
            _ => Child::NotModelled,
        },
    )?;
    Ok(AudioStreamFormat {
        id: attrs.get("audioStreamFormatID"),
        name: attrs.get("audioStreamFormatName"),
        format_definition: attrs.get("formatLabel"),
        channel_format_ref: channel,
        pack_format_ref: pack,
        track_format_refs: tracks,
    })
}

fn read_track_format(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    attrs: &Attrs,
    parsed: &mut Parsed,
) -> Result<AudioTrackFormat> {
    let mut stream = None;
    read_children(path, reader, parsed, &[], |name, _, text| match name {
        "audioStreamFormatIDRef" => {
            stream = Some(text.to_string());
            Child::Read
        }
        _ => Child::NotModelled,
    })?;
    Ok(AudioTrackFormat {
        id: attrs.get("audioTrackFormatID"),
        name: attrs.get("audioTrackFormatName"),
        format_definition: attrs.get("formatLabel"),
        stream_format_ref: stream,
    })
}

fn read_track_uid(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    attrs: &Attrs,
    parsed: &mut Parsed,
) -> Result<AudioTrackUid> {
    let mut track = None;
    let mut pack = None;
    let mut channel = None;
    read_children(
        path,
        reader,
        parsed,
        &["audioPackFormatIDRef"],
        |name, _, text| match name {
            "audioTrackFormatIDRef" => {
                track = Some(text.to_string());
                Child::Read
            }
            "audioPackFormatIDRef" => {
                pack = Some(text.to_string());
                Child::Read
            }
            "audioChannelFormatIDRef" => {
                channel = Some(text.to_string());
                Child::Read
            }
            _ => Child::NotModelled,
        },
    )?;
    Ok(AudioTrackUid {
        uid: attrs.get("UID"),
        sample_rate: attrs.spare("sampleRate", parsed, |text| text.trim().parse().ok()),
        bit_depth: attrs.spare("bitDepth", parsed, |text| text.trim().parse().ok()),
        track_format_ref: track,
        pack_format_ref: pack,
        channel_format_ref: channel,
    })
}

// ---------------------------------------------------------------------------
// Reader plumbing
// ---------------------------------------------------------------------------

/// An element's attributes, by local name.
#[derive(Debug, Default)]
struct Attrs(BTreeMap<String, String>);

impl Attrs {
    fn get(&self, name: &str) -> String {
        self.0.get(name).cloned().unwrap_or_default()
    }

    fn time(&self, path: &Path, name: &str) -> Result<Option<Time>> {
        let text = self.0.get(name);
        text.map(|text| Time::parse(path, text)).transpose()
    }

    /// One that is kept in the model and that nothing is made of: what cannot be
    /// read of it is noted, and is no reason to refuse the file.
    fn spare<T>(
        &self,
        name: &str,
        parsed: &mut Parsed,
        read: impl Fn(&str) -> Option<T>,
    ) -> Option<T> {
        let value = read(self.0.get(name)?);
        if value.is_none() {
            parsed.ignored.note_unreadable(name);
        }
        value
    }

    /// The element's type, from either of the two attributes that state it.
    ///
    /// `typeLabel` is the coded one and is preferred; `typeDefinition` is the
    /// written name and is read when the label is missing or is not a number,
    /// which is a file this used to read as an object. Objects remains the
    /// default because a master set's axml is objects and files exist that
    /// state neither — but it is the answer only when nothing was said: what
    /// was, and names no type, is refused.
    fn type_definition(&self, path: &Path) -> Result<TypeDefinition> {
        let label = self.0.get("typeLabel");
        // Its way of saying nothing.
        let name = self.0.get("typeDefinition");
        let name = name.filter(|name| name.trim() != "Undefined");
        if let Some(kind) = label
            .and_then(|label| TypeDefinition::from_label(label))
            .or_else(|| name.and_then(|name| TypeDefinition::from_name(name)))
        {
            return Ok(kind);
        }
        match label.or(name) {
            None => Ok(TypeDefinition::Objects),
            Some(said) => Err(Error::malformed(
                path,
                format!("axml: `{said}` is no type of audio"),
            )),
        }
    }
}

fn attributes(path: &Path, e: &quick_xml::events::BytesStart<'_>) -> Result<Attrs> {
    let mut map = BTreeMap::new();
    for attribute in e.attributes() {
        let attribute =
            attribute.map_err(|e| Error::malformed(path, format!("axml attribute: {e}")))?;
        let name = local(attribute.key.local_name().as_ref()).to_string();
        let value = attribute
            .normalized_value(quick_xml::XmlVersion::Implicit1_0)
            .map_err(|e| Error::malformed(path, format!("axml attribute value: {e}")))?
            .into_owned();
        map.insert(name, value);
    }
    Ok(Attrs(map))
}

/// The part of a name after any namespace prefix.
fn local(name: &[u8]) -> &str {
    let text = std::str::from_utf8(name).unwrap_or_default();
    match text.rsplit_once(':') {
        Some((_, local)) => local,
        None => text,
    }
}

/// Read the text of the element in progress, up to its end tag, without the
/// space around it: its character data, sections of CDATA, and what references
/// stand for. A `speakerLabel` is a name, and keeps the space that a reference
/// spells at its ends, which [`leaf`] writes there. A reference to an entity that XML does not define is refused, as
/// the text without it would be another. What elements inside this one hold is
/// not its text; whether there are any is told beside it.
fn read_text(path: &Path, reader: &mut Reader<&[u8]>, name: &str) -> Result<(String, bool)> {
    const VERSION: quick_xml::XmlVersion = quick_xml::XmlVersion::Implicit1_0;
    let mut text = String::new();
    // From the first character that a reference spells to past the last.
    let mut spelled: Option<(usize, usize)> = None;
    let failed =
        |e: &dyn std::fmt::Display| Error::malformed(path, format!("axml text in `{name}`: {e}"));
    let nested = read_inside(path, reader, name, |event| {
        match event {
            Event::Text(t) => text.push_str(&t.xml_content(VERSION).map_err(|e| failed(&e))?),
            Event::CData(t) => text.push_str(&t.xml_content(VERSION).map_err(|e| failed(&e))?),
            Event::GeneralRef(reference) => {
                match reference.resolve_char_ref().map_err(|e| failed(&e))? {
                    Some(character) => {
                        let start = text.len();
                        text.push(character);
                        spelled = Some((spelled.map_or(start, |(first, _)| first), text.len()));
                    }
                    None => {
                        let entity = reference.decode().map_err(|e| failed(&e))?;
                        let stands_for = quick_xml::escape::resolve_xml_entity(&entity);
                        text.push_str(stands_for.ok_or_else(|| {
                            failed(&format!("`&{entity};` stands for nothing here"))
                        })?);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let (mut start, mut end) = (text.len() - text.trim_start().len(), text.trim_end().len());
    if let Some((first, last)) = spelled.filter(|_| name == "speakerLabel") {
        (start, end) = (start.min(first), end.max(last));
    }
    // All of it is space, whatever spells it: it says nothing.
    let said = if text.trim().is_empty() {
        ""
    } else {
        &text[start..end]
    };
    Ok((said.to_string(), nested))
}

/// What was to come would be missing without a word.
fn cut_short(path: &Path) -> Error {
    Error::malformed(path, "axml ends inside its audioFormatExtended")
}

/// Consume the element in progress and everything inside it.
fn skip(path: &Path, reader: &mut Reader<&[u8]>, name: &str) -> Result<()> {
    read_inside(path, reader, name, |_| Ok(())).map(|_| ())
}

/// Go through the element in progress to its end tag, handing `each` what is
/// directly in it but elements. Whether it has any.
fn read_inside(
    path: &Path,
    reader: &mut Reader<&[u8]>,
    name: &str,
    mut each: impl FnMut(&Event<'_>) -> Result<()>,
) -> Result<bool> {
    let mut depth = 0usize;
    let mut nested = false;
    loop {
        match reader
            .read_event()
            .map_err(|e| Error::malformed(path, format!("axml in `{name}`: {e}")))?
        {
            Event::Start(_) => {
                depth += 1;
                nested = true;
            }
            Event::End(_) => {
                if depth == 0 {
                    return Ok(nested);
                }
                depth -= 1;
            }
            Event::Eof => return Err(cut_short(path)),
            event if depth == 0 => each(&event)?,
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// Serialise an `audioFormatExtended` document, wrapped for a BW64 `axml`
/// chunk.
pub fn to_xml(adm: &AudioFormatExtended) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<ebuCoreMain xmlns=\"urn:ebu:metadata-schema:ebuCore_2015\">\n");
    out.push_str("  <coreMetadata>\n    <format>\n      <audioFormatExtended>\n");

    let indent = 8;
    for programme in &adm.programmes {
        open(
            &mut out,
            indent,
            "audioProgramme",
            &[
                ("audioProgrammeID", &programme.id),
                ("audioProgrammeName", &programme.name),
                ("start", &opt_time(programme.start)),
                ("end", &opt_time(programme.end)),
            ],
        );
        for reference in &programme.content_refs {
            leaf(&mut out, indent + 2, "audioContentIDRef", &[], reference);
        }
        close(&mut out, indent, "audioProgramme");
    }

    for content in &adm.contents {
        open(
            &mut out,
            indent,
            "audioContent",
            &[
                ("audioContentID", &content.id),
                ("audioContentName", &content.name),
            ],
        );
        for reference in &content.object_refs {
            leaf(&mut out, indent + 2, "audioObjectIDRef", &[], reference);
        }
        close(&mut out, indent, "audioContent");
    }

    for object in &adm.objects {
        open(
            &mut out,
            indent,
            "audioObject",
            &[
                ("audioObjectID", &object.id),
                ("audioObjectName", &object.name),
                ("start", &opt_time(object.start)),
                ("duration", &opt_time(object.duration)),
            ],
        );
        for reference in &object.pack_format_refs {
            leaf(&mut out, indent + 2, "audioPackFormatIDRef", &[], reference);
        }
        for reference in &object.track_uid_refs {
            leaf(&mut out, indent + 2, "audioTrackUIDRef", &[], reference);
        }
        close(&mut out, indent, "audioObject");
    }

    for pack in &adm.pack_formats {
        open(
            &mut out,
            indent,
            "audioPackFormat",
            &[
                ("audioPackFormatID", &pack.id),
                ("audioPackFormatName", &pack.name),
                ("typeLabel", &pack.type_definition.label()),
                ("typeDefinition", &pack.type_definition.to_string()),
            ],
        );
        for reference in &pack.channel_format_refs {
            leaf(
                &mut out,
                indent + 2,
                "audioChannelFormatIDRef",
                &[],
                reference,
            );
        }
        close(&mut out, indent, "audioPackFormat");
    }

    for channel in &adm.channel_formats {
        open(
            &mut out,
            indent,
            "audioChannelFormat",
            &[
                ("audioChannelFormatID", &channel.id),
                ("audioChannelFormatName", &channel.name),
                ("typeLabel", &channel.type_definition.label()),
                ("typeDefinition", &channel.type_definition.to_string()),
            ],
        );
        if let Some(value) = channel.frequency.low_pass {
            leaf(
                &mut out,
                indent + 2,
                "frequency",
                &[("typeDefinition", "lowPass")],
                &number(value),
            );
        }
        if let Some(value) = channel.frequency.high_pass {
            leaf(
                &mut out,
                indent + 2,
                "frequency",
                &[("typeDefinition", "highPass")],
                &number(value),
            );
        }
        for block in &channel.blocks {
            write_block(&mut out, indent + 2, block);
        }
        close(&mut out, indent, "audioChannelFormat");
    }

    for stream in &adm.stream_formats {
        open(
            &mut out,
            indent,
            "audioStreamFormat",
            &[
                ("audioStreamFormatID", &stream.id),
                ("audioStreamFormatName", &stream.name),
                ("formatLabel", &stream.format_definition),
                (
                    "formatDefinition",
                    pcm_definition(&stream.format_definition),
                ),
            ],
        );
        if let Some(reference) = &stream.channel_format_ref {
            leaf(
                &mut out,
                indent + 2,
                "audioChannelFormatIDRef",
                &[],
                reference,
            );
        }
        if let Some(reference) = &stream.pack_format_ref {
            leaf(&mut out, indent + 2, "audioPackFormatIDRef", &[], reference);
        }
        for reference in &stream.track_format_refs {
            leaf(
                &mut out,
                indent + 2,
                "audioTrackFormatIDRef",
                &[],
                reference,
            );
        }
        close(&mut out, indent, "audioStreamFormat");
    }

    for track in &adm.track_formats {
        open(
            &mut out,
            indent,
            "audioTrackFormat",
            &[
                ("audioTrackFormatID", &track.id),
                ("audioTrackFormatName", &track.name),
                ("formatLabel", &track.format_definition),
                ("formatDefinition", pcm_definition(&track.format_definition)),
            ],
        );
        if let Some(reference) = &track.stream_format_ref {
            leaf(
                &mut out,
                indent + 2,
                "audioStreamFormatIDRef",
                &[],
                reference,
            );
        }
        close(&mut out, indent, "audioTrackFormat");
    }

    for uid in &adm.track_uids {
        open(
            &mut out,
            indent,
            "audioTrackUID",
            &[
                ("UID", &uid.uid),
                ("sampleRate", &opt_number(uid.sample_rate)),
                ("bitDepth", &opt_number(uid.bit_depth)),
            ],
        );
        if let Some(reference) = &uid.track_format_ref {
            leaf(
                &mut out,
                indent + 2,
                "audioTrackFormatIDRef",
                &[],
                reference,
            );
        }
        if let Some(reference) = &uid.channel_format_ref {
            leaf(
                &mut out,
                indent + 2,
                "audioChannelFormatIDRef",
                &[],
                reference,
            );
        }
        if let Some(reference) = &uid.pack_format_ref {
            leaf(&mut out, indent + 2, "audioPackFormatIDRef", &[], reference);
        }
        close(&mut out, indent, "audioTrackUID");
    }

    out.push_str("      </audioFormatExtended>\n    </format>\n  </coreMetadata>\n");
    out.push_str("</ebuCoreMain>\n");
    out
}

fn write_block(out: &mut String, indent: usize, block: &AudioBlockFormat) {
    open(
        out,
        indent,
        "audioBlockFormat",
        &[
            ("audioBlockFormatID", &block.id),
            ("rtime", &opt_time(block.rtime)),
            ("duration", &opt_time(block.duration)),
        ],
    );

    let inner = indent + 2;
    if let Some(cartesian) = block.cartesian {
        leaf(
            out,
            inner,
            "cartesian",
            &[],
            if cartesian { "1" } else { "0" },
        );
    }
    match block.position {
        Some(Position::Cartesian { x, y, z }) => {
            for (axis, value) in [("X", x), ("Y", y), ("Z", z)] {
                leaf(
                    out,
                    inner,
                    "position",
                    &[("coordinate", axis)],
                    &number(value),
                );
            }
        }
        Some(Position::Polar {
            azimuth,
            elevation,
            distance,
        }) => {
            for (axis, value) in [
                ("azimuth", azimuth),
                ("elevation", elevation),
                ("distance", distance),
            ] {
                leaf(
                    out,
                    inner,
                    "position",
                    &[("coordinate", axis)],
                    &number(value),
                );
            }
        }
        None => {}
    }
    if let Some(label) = &block.speaker_label {
        leaf(out, inner, "speakerLabel", &[], label);
    }
    for (name, value) in [
        ("width", block.width),
        ("height", block.height),
        ("depth", block.depth),
        ("diffuse", block.diffuse),
        ("gain", block.gain),
    ] {
        if let Some(value) = value {
            leaf(out, inner, name, &[], &number(value));
        }
    }
    if let Some(importance) = block.importance {
        leaf(out, inner, "importance", &[], &importance.to_string());
    }
    if let Some(jump) = &block.jump_position {
        let flag = if jump.flag { "1" } else { "0" };
        match jump.interpolation_length {
            // A number of seconds, which is what this attribute carries and
            // what implementations expect. Exactness is not lost by the form:
            // 1151/48000 s printed at full precision multiplies back to 1151
            // samples. A timestamp here is read but never written.
            Some(length) => leaf(
                out,
                inner,
                "jumpPosition",
                &[("interpolationLength", &number(length.to_seconds()))],
                flag,
            ),
            None => leaf(out, inner, "jumpPosition", &[], flag),
        }
    }

    close(out, indent, "audioBlockFormat");
}

fn open(out: &mut String, indent: usize, name: &str, attrs: &[(&str, &str)]) {
    pad(out, indent);
    let _ = write!(out, "<{name}");
    push_attrs(out, attrs);
    out.push_str(">\n");
}

fn close(out: &mut String, indent: usize, name: &str) {
    pad(out, indent);
    let _ = writeln!(out, "</{name}>");
}

/// An element that holds a text. Space at the ends of it is written as
/// references: as it is, it would be read as laying the document out.
fn leaf(out: &mut String, indent: usize, name: &str, attrs: &[(&str, &str)], text: &str) {
    pad(out, indent);
    let _ = write!(out, "<{name}");
    push_attrs(out, attrs);
    out.push('>');
    let inner = text.trim_start();
    let (before, inner) = (&text[..text.len() - inner.len()], inner.trim_end());
    let after = &text[before.len() + inner.len()..];
    let spell = |out: &mut String, space: &str| {
        for c in space.chars() {
            let _ = write!(out, "&#{};", u32::from(c));
        }
    };
    spell(out, before);
    out.push_str(&escape(inner));
    spell(out, after);
    let _ = writeln!(out, "</{name}>");
}

fn push_attrs(out: &mut String, attrs: &[(&str, &str)]) {
    for (name, value) in attrs {
        // An empty optional attribute is absent, not empty.
        if value.is_empty() {
            continue;
        }
        let value = escape(value).replace('\t', "&#9;").replace('\n', "&#10;");
        let _ = write!(out, " {name}=\"{value}\"");
    }
}

fn pad(out: &mut String, indent: usize) {
    out.extend(std::iter::repeat_n(' ', indent));
}

/// Text an element can hold. A carriage return written as it is would be read as
/// a line feed; in an attribute, tabs and line feeds as spaces too, which
/// [`push_attrs`] sees to.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\r' => out.push_str("&#13;"),
            _ => out.push(c),
        }
    }
    out
}

fn number(value: f64) -> String {
    // `{}` gives the shortest form that reads back as the same double, which
    // is what a coordinate wants: no invented precision, no lost precision.
    format!("{value}")
}

fn opt_number<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map(|v| v.to_string()).unwrap_or_default()
}

/// Times go out in the decimal form. See [`super::time`] for why: it is exact
/// at nanoseconds, and the fractional form is a second-edition feature the
/// most widely deployed ADM implementation rejects outright.
fn opt_time(time: Option<Time>) -> String {
    time.map(|t| t.to_decimal().to_string()).unwrap_or_default()
}

/// Read an interpolation length in either form the model has used.
///
/// The second edition writes a time; the first wrote a bare number of
/// seconds. A reader that only accepts one silently loses every ramp written
/// by the other.
///
/// It is written as a number, which does not tell how many digits a time had: a
/// decimal one is taken for what it says, as a number is.
fn parse_interpolation_length(text: &str) -> Option<Time> {
    if let Ok(time) = Time::parse(Path::new("axml"), text) {
        return Some(match time {
            Time::Decimal { nanos, .. } => Time::from_nanos(nanos),
            time => time,
        });
    }
    text.trim()
        .parse::<f64>()
        .ok()
        // Cast, any of these would read as a jump or as a ramp for ever.
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
        .map(|seconds| Time::from_nanos((seconds * 1e9).round() as u64))
}

fn pcm_definition(label: &str) -> &'static str {
    if label.trim() == "0001" { "PCM" } else { "" }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> AudioFormatExtended {
        AudioFormatExtended {
            programmes: vec![AudioProgramme {
                id: "APR_1001".into(),
                name: "Programme".into(),
                start: Some(Time::at_sample(0, 48_000)),
                end: Some(Time::at_sample(96_000, 48_000)),
                content_refs: vec!["ACO_1001".into()],
            }],
            contents: vec![AudioContent {
                id: "ACO_1001".into(),
                name: "Content".into(),
                object_refs: vec!["AO_1001".into()],
            }],
            objects: vec![AudioObject {
                id: "AO_1001".into(),
                name: "Object 1".into(),
                start: Some(Time::at_sample(0, 48_000)),
                duration: Some(Time::at_sample(96_000, 48_000)),
                pack_format_refs: vec!["AP_00031001".into()],
                track_uid_refs: vec!["ATU_00000001".into()],
                overall: Vec::new(),
            }],
            pack_formats: vec![AudioPackFormat {
                id: "AP_00031001".into(),
                name: "Object 1".into(),
                type_definition: TypeDefinition::Objects,
                channel_format_refs: vec!["AC_00031001".into()],
            }],
            channel_formats: vec![AudioChannelFormat {
                id: "AC_00031001".into(),
                name: "Object 1".into(),
                type_definition: TypeDefinition::Objects,
                frequency: Frequency::default(),
                blocks: vec![AudioBlockFormat {
                    id: "AB_00031001_00000001".into(),
                    rtime: Some(Time::at_sample(0, 48_000)),
                    duration: Some(Time::at_sample(1152, 48_000)),
                    cartesian: Some(true),
                    position: Some(Position::Cartesian {
                        x: -1.0,
                        y: 1.0,
                        z: 0.0,
                    }),
                    gain: Some(1.0),
                    width: Some(0.0),
                    importance: Some(10),
                    jump_position: Some(JumpPosition {
                        flag: true,
                        interpolation_length: Some(Time::at_sample(1152, 48_000)),
                    }),
                    ..Default::default()
                }],
            }],
            stream_formats: vec![AudioStreamFormat {
                id: "AS_00031001".into(),
                name: "Object 1".into(),
                format_definition: "0001".into(),
                channel_format_ref: Some("AC_00031001".into()),
                pack_format_ref: None,
                track_format_refs: vec!["AT_00031001_01".into()],
            }],
            track_formats: vec![AudioTrackFormat {
                id: "AT_00031001_01".into(),
                name: "Object 1".into(),
                format_definition: "0001".into(),
                stream_format_ref: Some("AS_00031001".into()),
            }],
            track_uids: vec![AudioTrackUid {
                uid: "ATU_00000001".into(),
                sample_rate: Some(48_000),
                bit_depth: Some(24),
                track_format_ref: Some("AT_00031001_01".into()),
                pack_format_ref: Some("AP_00031001".into()),
                channel_format_ref: None,
            }],
        }
    }

    fn reparse(adm: &AudioFormatExtended) -> Parsed {
        parse(Path::new("t.wav"), &to_xml(adm)).unwrap()
    }

    /// XML reads a carriage return as a line feed, and any of these in an
    /// attribute as a space, unless they are written as references. At the ends
    /// of an element's text they are taken for the document's layout.
    #[test]
    fn a_name_keeps_its_tabs_and_line_breaks() {
        let odd = [" ", "\t", "\n", "\r", "\r\n", "\n\r\t", "&#13;\r", "\u{a0}"];
        let names = odd.iter().flat_map(|odd| {
            [
                format!("a{odd}b"),
                format!("{odd}M+030"),
                format!("M+030{odd}"),
                format!("{odd}a {odd} b{odd}"),
            ]
        });
        for name in names {
            let mut adm = sample();
            adm.programmes[0].name = name.clone();
            adm.objects[0].name = name.clone();
            let channel = &mut adm.channel_formats[0];
            channel.name = name.clone();
            channel.blocks[0].speaker_label = Some(name.clone());

            let read = reparse(&adm).adm;
            assert_eq!(read.programmes[0].name, name);
            assert_eq!(read.objects[0].name, name);
            let channel = &read.channel_formats[0];
            assert_eq!(channel.name, name);
            assert_eq!(channel.blocks[0].speaker_label, Some(name));
        }
    }

    /// The same document with every time in the form the writer emits, so a
    /// comparison tests the content rather than the spelling.
    fn decimal(mut adm: AudioFormatExtended) -> AudioFormatExtended {
        let convert = |time: &mut Option<Time>| {
            if let Some(t) = time {
                *t = t.to_decimal();
            }
        };
        for programme in &mut adm.programmes {
            convert(&mut programme.start);
            convert(&mut programme.end);
        }
        for object in &mut adm.objects {
            convert(&mut object.start);
            convert(&mut object.duration);
        }
        for channel in &mut adm.channel_formats {
            for block in &mut channel.blocks {
                convert(&mut block.rtime);
                convert(&mut block.duration);
                if let Some(jump) = &mut block.jump_position {
                    if let Some(length) = jump.interpolation_length {
                        jump.interpolation_length = Some(length.to_decimal());
                    }
                }
            }
        }
        adm
    }

    /// Everything survives; times come back in the decimal form they were
    /// written in, naming the same samples.
    #[test]
    fn a_document_survives_being_written_and_read() {
        let adm = decimal(sample());
        let parsed = reparse(&adm);
        assert_eq!(parsed.adm, adm);
        assert!(parsed.ignored.is_empty(), "{:?}", parsed.ignored);
    }

    /// Sample-exact times are the whole reason the fractional form is written.
    #[test]
    fn block_times_come_back_at_the_same_sample() {
        let parsed = reparse(&sample());
        let block = &parsed.adm.channel_formats[0].blocks[0];
        assert_eq!(block.rtime.unwrap().to_samples(48_000), 0);
        assert_eq!(block.duration.unwrap().to_samples(48_000), 1152);
    }

    /// A ramp length is a number of samples, written as seconds. Full
    /// precision is what keeps 1151/48000 s worth 1151 samples on the way
    /// back.
    #[test]
    fn a_ramp_length_keeps_its_exact_sample_count() {
        let mut adm = sample();
        let length = Time::at_sample(1151, 48_000);
        adm.channel_formats[0].blocks[0].jump_position = Some(JumpPosition {
            flag: true,
            interpolation_length: Some(length),
        });

        let parsed = reparse(&adm);
        let jump = parsed.adm.channel_formats[0].blocks[0]
            .jump_position
            .unwrap();
        assert_eq!(jump.interpolation_length.unwrap().to_samples(48_000), 1151);
    }

    #[test]
    fn a_ramp_length_that_is_no_length_is_not_read() {
        for text in ["NaN", "inf", "-1"] {
            assert_eq!(parse_interpolation_length(text), None, "{text}");
        }
        assert!(parse_interpolation_length("0.5").is_some());
    }

    #[test]
    fn a_value_that_cannot_be_read_is_not_taken_for_none() {
        let text = to_xml(&sample());
        let at = "</audioBlockFormat>";
        assert!(text.contains(at));
        for value in [
            "<importance>NaN</importance>",
            "<importance>2.5</importance>",
            "<gain>loud</gain>",
        ] {
            let broken = text.replacen(at, &format!("{value}{at}"), 1);
            assert!(parse(Path::new("axml"), &broken).is_err(), "{value}");
        }
    }

    /// A document of one object block holding `body`.
    fn block_of(body: &str) -> Result<AudioBlockFormat> {
        let xml = format!(
            "<audioFormatExtended><audioChannelFormat \
             audioChannelFormatID=\"AC_00031001\" audioChannelFormatName=\"o\" \
             typeLabel=\"0003\"><audioBlockFormat audioBlockFormatID=\"AB_1\">{body}\
             </audioBlockFormat></audioChannelFormat></audioFormatExtended>"
        );
        let parsed = parse(Path::new("t.wav"), &xml)?;
        Ok(parsed.adm.channel_formats[0].blocks[0].clone())
    }

    fn at(coordinates: &[(&str, &str)]) -> String {
        coordinates
            .iter()
            .map(|(axis, value)| format!("<position coordinate=\"{axis}\">{value}</position>"))
            .collect()
    }

    #[test]
    fn a_gain_is_read_in_its_unit() {
        let gain = |attribute: &str, value: &str| {
            block_of(&format!("<gain{attribute}>{value}</gain>")).map(|b| b.gain.unwrap())
        };
        assert_eq!(gain("", "0.5").unwrap(), 0.5);
        assert_eq!(gain(" gainUnit=\"linear\"", "0").unwrap(), 0.0);
        assert_eq!(gain("", "-0").unwrap(), 0.0);
        for unit in ["", " gainUnit=\"linear\""] {
            for value in ["-0.5", "&#45;0.5", "<![CDATA[-1]]>", "-1e-9"] {
                let said = gain(unit, value).unwrap_err().to_string();
                assert!(said.contains("is no value"), "{unit}, {value}: {said}");
            }
        }
        assert_eq!(gain(" gainUnit=\"dB\"", "0").unwrap(), 1.0);
        assert!((gain(" gainUnit=\"dB\"", "-20").unwrap() - 0.1).abs() < 1e-15);
        assert_eq!(gain(" gainUnit=\"dB\"", "-inf").unwrap(), 0.0);
        for unit in ["db", "percent", ""] {
            let said = gain(&format!(" gainUnit=\"{unit}\""), "1").unwrap_err();
            assert!(said.to_string().contains("gainUnit"), "{said}");
        }
    }

    #[test]
    fn a_height_left_out_is_the_floor_and_any_other_gap_is_refused() {
        let block = block_of(&at(&[("X", "0.5"), ("Y", "-1")])).unwrap();
        assert_eq!(
            block.position,
            Some(Position::Cartesian {
                x: 0.5,
                y: -1.0,
                z: 0.0
            })
        );
        let block = block_of(&at(&[("azimuth", "30"), ("elevation", "0")])).unwrap();
        assert!(matches!(
            block.position,
            Some(Position::Polar { distance: 1.0, .. })
        ));
        assert_eq!(block_of("").unwrap().position, None);
        for part in [
            &[("X", "0")][..],
            &[("Y", "0")],
            &[("Z", "0")],
            &[("X", "0"), ("Z", "0")],
            &[("azimuth", "0")],
            &[("elevation", "0"), ("distance", "1")],
            &[("distance", "1")],
        ] {
            let said = block_of(&at(part)).expect_err("a part of a position was read");
            assert!(said.to_string().contains("needs X and Y"), "{said}");
        }
    }

    /// Wherever it is stated, whether or not anything is made of it.
    #[test]
    fn a_value_that_is_not_finite_is_refused_where_it_is_stated() {
        let floor = at(&[("X", "0"), ("Y", "0")]);
        let mut bodies = vec![
            at(&[("X", "NaN"), ("Y", "0")]),
            at(&[("X", "0"), ("Y", "0"), ("Z", "NaN"), ("Z", "0")]),
            at(&[("X", "0"), ("Y", "0"), ("Z", "0"), ("azimuth", "inf")]),
            format!("{floor}{}", at(&[("distance", "-inf")])),
            format!("{floor}<gain>-inf</gain>"),
            format!("{floor}<gain>NaN</gain><gain>1</gain>"),
            format!("{floor}<gain gainUnit=\"dB\">NaN</gain>"),
            format!("{floor}<gain gainUnit=\"dB\">inf</gain>"),
            format!("{floor}<gain gainUnit=\"dB\">99999</gain>"),
        ];
        bodies.push(format!("{floor}<width>inf</width><width>0</width>"));
        for body in bodies {
            let said = block_of(&body).expect_err(&body);
            assert!(said.to_string().contains("is no value"), "{said}");
        }
    }

    /// `inner` in an element of the document, which is in what holds it.
    fn within(parent: &str, attributes: &str, inner: &str) -> Result<Parsed> {
        let mut xml = format!("<{parent} {attributes}>{inner}</{parent}>");
        if parent == "audioBlockFormat" {
            xml = format!("<audioChannelFormat>{xml}</audioChannelFormat>");
        }
        let xml = format!("<audioFormatExtended>{xml}</audioFormatExtended>");
        parse(Path::new("t.wav"), &xml)
    }

    /// Every element that is read for its value. One that changes what is heard,
    /// or where, is read or the document is refused: taken for one that is not
    /// there, an empty gain would have a silent object at full level.
    #[test]
    fn every_element_is_read_or_refused() {
        const NUMBER: &[&str] = &["loud", "NaN", "inf", "1,5", "1 2", "0x1"];
        const FLAG: &[&str] = &["yes", "2", "1.0", "-1"];
        const FLOOR: &str = "<position coordinate=\"X\">0</position>\
             <position coordinate=\"Y\">0</position>";
        const POLAR: &str = "<position coordinate=\"azimuth\">0</position>\
             <position coordinate=\"elevation\">0</position>";
        // What holds it, what is beside it, its tag, and what it can and cannot
        // hold.
        type Row<'a> = (&'a str, &'a str, &'a str, &'a [&'a str], &'a [&'a str]);
        let used: &[Row<'_>] = &[
            (
                "audioStreamFormat",
                "",
                "audioChannelFormatIDRef",
                &["AC_1"],
                &[],
            ),
            (
                "audioTrackFormat",
                "",
                "audioStreamFormatIDRef",
                &["AS_1"],
                &[],
            ),
            ("audioTrackUID", "", "audioTrackFormatIDRef", &["AT_1"], &[]),
            (
                "audioTrackUID",
                "",
                "audioChannelFormatIDRef",
                &["AC_1"],
                &[],
            ),
            (
                "audioBlockFormat",
                FLOOR,
                "position coordinate=\"X\"",
                &["-0.5", " 1 "],
                NUMBER,
            ),
            (
                "audioBlockFormat",
                FLOOR,
                "position coordinate=\"Y\"",
                &["-0.5"],
                NUMBER,
            ),
            (
                "audioBlockFormat",
                FLOOR,
                "position coordinate=\"Z\"",
                &["0.5"],
                NUMBER,
            ),
            (
                "audioBlockFormat",
                POLAR,
                "position coordinate=\"azimuth\"",
                &["-30"],
                NUMBER,
            ),
            (
                "audioBlockFormat",
                POLAR,
                "position coordinate=\"elevation\"",
                &["30"],
                NUMBER,
            ),
            (
                "audioBlockFormat",
                POLAR,
                "position coordinate=\"distance\"",
                &["0.5"],
                NUMBER,
            ),
            (
                "audioBlockFormat",
                FLOOR,
                "cartesian",
                &["0", "1", "true", "False"],
                FLAG,
            ),
            ("audioBlockFormat", FLOOR, "gain", &["0", "0.5"], NUMBER),
            (
                "audioBlockFormat",
                FLOOR,
                "gain gainUnit=\"linear\"",
                &["0"],
                NUMBER,
            ),
            (
                "audioBlockFormat",
                FLOOR,
                "gain gainUnit=\"dB\"",
                &["0", "-inf"],
                NUMBER,
            ),
            ("audioBlockFormat", FLOOR, "width", &["0", "0.5"], NUMBER),
            (
                "audioBlockFormat",
                FLOOR,
                "importance",
                &["0", "10"],
                &["2.5", "NaN", "high"],
            ),
            (
                "audioBlockFormat",
                FLOOR,
                "speakerLabel",
                &["L", " M+030 "],
                &[],
            ),
            (
                "audioBlockFormat",
                FLOOR,
                "jumpPosition",
                &["0", "1", "true"],
                FLAG,
            ),
            (
                "audioBlockFormat",
                FLOOR,
                "jumpPosition interpolationLength=\"0.005\"",
                &["1"],
                FLAG,
            ),
        ];
        // Those that nothing is made of: what cannot be read of them is noted, and
        // the file is as good as without it.
        let spare: &[Row<'_>] = &[
            ("audioProgramme", "", "audioContentIDRef", &["ACO_1"], &[]),
            ("audioContent", "", "audioObjectIDRef", &["AO_1"], &[]),
            ("audioObject", "", "audioPackFormatIDRef", &["AP_1"], &[]),
            ("audioObject", "", "audioTrackUIDRef", &["ATU_1"], &[]),
            (
                "audioPackFormat",
                "",
                "audioChannelFormatIDRef",
                &["AC_1"],
                &[],
            ),
            (
                "audioStreamFormat",
                "",
                "audioPackFormatIDRef",
                &["AP_1"],
                &[],
            ),
            (
                "audioStreamFormat",
                "",
                "audioTrackFormatIDRef",
                &["AT_1"],
                &[],
            ),
            ("audioTrackUID", "", "audioPackFormatIDRef", &["AP_1"], &[]),
            (
                "audioChannelFormat",
                "",
                "frequency typeDefinition=\"lowPass\"",
                &["120", "1.2e2"],
                NUMBER,
            ),
            (
                "audioChannelFormat",
                "",
                "frequency typeDefinition=\"highPass\"",
                &["120"],
                NUMBER,
            ),
            ("audioBlockFormat", FLOOR, "height", &["0", "0.5"], NUMBER),
            ("audioBlockFormat", FLOOR, "depth", &["0", "0.5"], NUMBER),
            ("audioBlockFormat", FLOOR, "diffuse", &["0", "0.5"], NUMBER),
        ];
        let rows = used.iter().map(|row| (row, false));
        for (&(parent, beside, tag, can, cannot), spare) in
            rows.chain(spare.iter().map(|row| (row, true)))
        {
            let name = tag.split(' ').next().unwrap();
            let without = within(parent, "", beside).unwrap();
            let read = |element: &str| within(parent, "", &format!("{beside}{element}"));
            let of = |content: &str| read(&format!("<{tag}>{content}</{name}>"));
            let is_out = |read: Result<Parsed>, what: &str| match (read, spare) {
                (Err(_), false) => {}
                (Ok(read), true) => {
                    assert_eq!(read.adm, without.adm, "{parent}, {tag}: {what}");
                    assert_eq!(read.ignored.unreadable.get(name), Some(&1), "{tag}");
                }
                (read, _) => panic!("{parent}, {tag}: {what}: {read:?}"),
            };
            for content in can {
                let with = of(content).unwrap_or_else(|e| panic!("{parent}, {tag}: {e}"));
                assert!(with.ignored.is_empty(), "{parent}, {tag}");
                assert_ne!(with, without, "{parent}, {tag}: {content}");
                for nested in [
                    format!("<v>{content}</v>"),
                    format!("{content}<v>{content}</v>"),
                    format!("<v/>{content}"),
                ] {
                    is_out(of(&nested), &nested);
                }
            }
            let empty = ["", " ", "\n", "<!-- 1 -->", "<![CDATA[]]>", "<![CDATA[ ]]>"];
            for content in empty.iter().chain(cannot) {
                is_out(of(content), content);
            }
            is_out(read(&format!("<{tag}/>")), "closed in its tag");
            // One that is not modelled can hold anything, and is told.
            let other = read("<other><v>1</v></other><other/>").unwrap();
            assert_eq!(other.ignored.elements.get("other"), Some(&2));
            assert_eq!(other.adm, without.adm);
        }
    }

    /// Every attribute that is read for a value, by the same rule.
    #[test]
    fn every_attribute_is_read_or_refused() {
        const TIME: &[&str] = &[
            "soon",
            "1",
            "00:00",
            "00:00:-1",
            "00:00:00.",
            "00:00:00.1S0",
        ];
        const TYPE: &[&str] = &["zz", "Object", "objects"];
        // The element, the attribute, and what it can and cannot be.
        // Whether anything is made of it is last.
        type Row<'a> = (&'a str, &'a str, &'a [&'a str], &'a [&'a str], bool);
        let rows: &[Row<'_>] = &[
            (
                "audioProgramme",
                "start",
                &["00:00:01", "00:00:00.5"],
                TIME,
                false,
            ),
            ("audioProgramme", "end", &["00:00:01.00000"], TIME, false),
            (
                "audioObject",
                "start",
                &["00:00:00.24000S48000"],
                TIME,
                true,
            ),
            ("audioObject", "duration", &["00:00:01"], TIME, true),
            ("audioBlockFormat", "rtime", &["00:00:01"], TIME, true),
            ("audioBlockFormat", "duration", &["00:00:01"], TIME, true),
            ("audioPackFormat", "typeLabel", &["0001", "1"], TYPE, false),
            (
                "audioPackFormat",
                "typeDefinition",
                &["DirectSpeakers", "HOA"],
                TYPE,
                false,
            ),
            ("audioChannelFormat", "typeLabel", &["0001"], TYPE, true),
            (
                "audioChannelFormat",
                "typeDefinition",
                &["Binaural"],
                TYPE,
                true,
            ),
            (
                "audioTrackUID",
                "sampleRate",
                &["48000"],
                &["48 kHz", "-1", "NaN"],
                false,
            ),
            (
                "audioTrackUID",
                "bitDepth",
                &["24"],
                &["24.5", "float"],
                false,
            ),
        ];
        for &(element, name, can, cannot, used) in rows {
            let without = within(element, "", "").unwrap();
            let of = |value: &str| within(element, &format!("{name}=\"{value}\""), "");
            for value in can {
                let with = of(value).unwrap_or_else(|e| panic!("{element}, {name}: {e}"));
                assert_ne!(with, without, "{element}, {name}: {value}");
            }
            for value in ["", " "].iter().chain(cannot) {
                let read = of(value);
                assert_eq!(read.is_err(), used, "{element}, {name}: `{value}`");
                if let Ok(read) = read {
                    assert_eq!(read.adm, without.adm, "{element}, {name}: `{value}`");
                    assert_eq!(read.ignored.unreadable.len(), 1, "{element}, {name}");
                }
            }
        }
        // Of a type, either tells what the other does not.
        let kind = |attributes: &str| {
            let read = within("audioChannelFormat", attributes, "");
            read.map(|p| p.adm.channel_formats[0].type_definition).ok()
        };
        for (attributes, is) in [
            (
                "typeLabel=\"\" typeDefinition=\"DirectSpeakers\"",
                Some(TypeDefinition::DirectSpeakers),
            ),
            (
                "typeLabel=\"0001\" typeDefinition=\"\"",
                Some(TypeDefinition::DirectSpeakers),
            ),
            (
                "typeDefinition=\"Undefined\"",
                Some(TypeDefinition::Objects),
            ),
            ("typeLabel=\"zz\" typeDefinition=\"Undefined\"", None),
        ] {
            assert_eq!(kind(attributes), is, "{attributes}");
        }

        // Those of what a block holds.
        let place = at(&[("X", "0"), ("Y", "0")]);
        for (attribute, element, can, cannot) in [
            (
                "gainUnit",
                "gain",
                &["dB", "linear"][..],
                &["db", "percent"][..],
            ),
            (
                "coordinate",
                "position",
                &["Z", "X", "distance"],
                &["z", "W"],
            ),
            (
                "bound",
                "position coordinate=\"X\"",
                &["min", "max"],
                &["least"],
            ),
            (
                "interpolationLength",
                "jumpPosition",
                &["0", "0.5", "00:00:01"],
                &["-1", "NaN", "00:00"],
            ),
        ] {
            let name = element.split(' ').next().unwrap();
            let of = |value: &str| {
                block_of(&format!(
                    "{place}<{element} {attribute}=\"{value}\">1</{name}>"
                ))
            };
            for value in can {
                assert!(of(value).is_ok(), "{attribute}: {value}");
            }
            for value in ["", " "].iter().chain(cannot) {
                assert!(of(value).is_err(), "{attribute}: `{value}`");
            }
        }
        assert!(block_of(&format!("{place}<position>0</position>")).is_err());
    }

    /// The bounds of a speaker's place are beside it, and are told apart.
    #[test]
    fn a_bound_is_not_a_position() {
        let place = at(&[("azimuth", "30"), ("elevation", "0")]);
        let bounds = "<position coordinate=\"azimuth\" bound=\"min\">25</position>\
             <position coordinate=\"azimuth\" bound=\"max\">35</position>";
        let block = block_of(&format!("{place}{bounds}")).unwrap();
        assert!(matches!(
            block.position,
            Some(Position::Polar { azimuth: 30.0, .. })
        ));
        assert_eq!(block_of(bounds).unwrap().position, None);
        let parsed = within("audioBlockFormat", "", bounds).unwrap();
        assert_eq!(parsed.ignored.elements.get("position"), Some(&2));
    }

    /// Whatever is cut off, or what is left would pass for the whole.
    #[test]
    fn a_document_cut_short_is_refused() {
        let xml = to_xml(&sample());
        let end = xml.find("</audioFormatExtended>").unwrap();
        for at in 0..end {
            let cut = &xml[..at];
            assert!(parse(Path::new("t.wav"), cut).is_err(), "{cut}");
        }
        // Past it there is nothing of the description.
        let whole = &xml[..end + "</audioFormatExtended>".len()];
        assert_eq!(
            parse(Path::new("t.wav"), whole).unwrap(),
            reparse(&sample())
        );
    }

    /// `<a/>` is `<a></a>`, in what is read and in what is refused.
    #[test]
    fn an_empty_element_reads_as_its_two_tags_do() {
        let of = |tag: &str, attributes: &str, short: bool| {
            let element = match short {
                true => format!("<{tag} {attributes}/>"),
                false => format!("<{tag} {attributes}></{tag}>"),
            };
            let element = match tag {
                "audioBlockFormat" => format!(
                    "<audioChannelFormat audioChannelFormatID=\"AC_00031001\" \
                     typeLabel=\"0003\">{element}</audioChannelFormat>"
                ),
                _ => element,
            };
            let xml = format!("<audioFormatExtended>{element}</audioFormatExtended>");
            parse(Path::new("t.wav"), &xml).map_err(|e| e.to_string())
        };
        for (tag, attributes, fine) in [
            ("audioBlockFormat", "rtime=\"00:00:00.1S10\"", true),
            ("audioBlockFormat", "rtime=\"00:00:00.1S0\"", false),
            ("audioBlockFormat", "duration=\"soon\"", false),
            ("audioObject", "audioObjectID=\"AO_1001\"", true),
            ("audioObject", "start=\"soon\"", false),
            ("audioProgramme", "end=\"soon\"", true),
            ("somethingElse", "start=\"soon\"", true),
        ] {
            let short = of(tag, attributes, true);
            assert_eq!(short.is_ok(), fine, "{tag} {attributes}: {short:?}");
            assert_eq!(short, of(tag, attributes, false), "{tag} {attributes}");
        }
        let block = of("audioBlockFormat", "", true).unwrap();
        assert_eq!(block.adm.channel_formats[0].blocks.len(), 1);
    }

    /// However a value is spelled, it is that value: a reference left out of
    /// `&#45;6` is 6, and one in CDATA left out is nothing stated.
    #[test]
    fn a_value_is_read_through_references_and_cdata() {
        let block = block_of(
            "<position coordinate=\"X\">&#45;0.5</position>\
             <position coordinate=\"Y\"> <![CDATA[-0.]]>25 </position>\
             <position coordinate=\"Z\">0&#x2E;5<!-- up --></position>\
             <gain gainUnit=\"dB\">&#45;20</gain><width>0<![CDATA[.5]]></width>\
             <importance>&#x33;</importance><cartesian>&#49;</cartesian>\
             <speakerLabel>M&#43;030</speakerLabel>\
             <jumpPosition interpolationLength=\"0&#46;024\">&#49;</jumpPosition>",
        )
        .unwrap();
        assert_eq!(
            block.position,
            Some(Position::Cartesian {
                x: -0.5,
                y: -0.25,
                z: 0.5
            })
        );
        assert!((block.gain.unwrap() - 0.1).abs() < 1e-15);
        assert_eq!((block.width, block.importance), (Some(0.5), Some(3)));
        assert_eq!(block.speaker_label.as_deref(), Some("M+030"));
        assert_eq!(block.cartesian, Some(true));
        let jump = block.jump_position.unwrap();
        assert!(jump.flag);
        assert_eq!(jump.interpolation_length.unwrap().to_samples(48_000), 1152);

        for bad in [
            "<![CDATA[NaN]]>",
            "&#78;aN",
            "&minus;6",
            "&#0;",
            "-<b>9</b>",
        ] {
            assert!(block_of(&format!("<gain>{bad}</gain>")).is_err(), "{bad}");
        }
    }

    /// The space that lays a document out is no part of a label, and one that a
    /// reference spells is. Of nothing else there is no label, and no other value
    /// has any.
    #[test]
    fn a_label_is_read_without_the_space_of_the_layout() {
        for (written, read) in [
            ("\n    M+030\n  ", Some("M+030")),
            ("<![CDATA[ M+030 ]]>", Some("M+030")),
            (" M&#43;030 ", Some("M+030")),
            ("&#77;+030\n", Some("M+030")),
            ("\n  &#10;M+030 &#9; \n", Some("\nM+030 \t")),
            ("&#32;&#10;", None),
            (" \n ", None),
        ] {
            let block = block_of(&format!("<speakerLabel>{written}</speakerLabel>"));
            let label = block.ok().and_then(|block| block.speaker_label);
            assert_eq!(label.as_deref(), read, "{written:?}");
        }
        let block = block_of("<gain>&#10;0.5&#32;</gain>").unwrap();
        assert_eq!(block.gain, Some(0.5));
    }

    /// The first edition wrote a bare number of seconds there. Still read.
    #[test]
    fn a_first_edition_ramp_length_is_still_read() {
        let xml = "<audioFormatExtended><audioChannelFormat \
             audioChannelFormatID=\"AC_00031001\" audioChannelFormatName=\"o\" \
             typeLabel=\"0003\"><audioBlockFormat audioBlockFormatID=\"AB_1\">\
             <jumpPosition interpolationLength=\"0.024\">1</jumpPosition>\
             </audioBlockFormat></audioChannelFormat></audioFormatExtended>";
        let parsed = parse(Path::new("t.wav"), xml).unwrap();
        let jump = parsed.adm.channel_formats[0].blocks[0]
            .jump_position
            .unwrap();
        assert_eq!(jump.interpolation_length.unwrap().to_samples(48_000), 1152);
    }

    #[test]
    fn polar_positions_survive_too() {
        let mut adm = decimal(sample());
        adm.channel_formats[0].blocks[0].position = Some(Position::Polar {
            azimuth: -30.0,
            elevation: 0.0,
            distance: 1.0,
        });
        adm.channel_formats[0].blocks[0].cartesian = Some(false);
        assert_eq!(reparse(&adm).adm, adm);
    }

    /// Namespace prefixes vary between producers and mean nothing here.
    #[test]
    fn a_prefixed_document_reads_the_same() {
        let xml = "<adm:audioFormatExtended xmlns:adm=\"urn:x\">\
             <adm:audioObject audioObjectID=\"AO_1001\" audioObjectName=\"o\">\
             <adm:audioPackFormatIDRef>AP_00031001</adm:audioPackFormatIDRef>\
             </adm:audioObject></adm:audioFormatExtended>";
        let parsed = parse(Path::new("t.wav"), xml).unwrap();
        assert_eq!(parsed.adm.objects[0].id, "AO_1001");
        assert_eq!(parsed.adm.objects[0].pack_format_refs, ["AP_00031001"]);
    }

    /// The point of a tolerant reader: what it does not model, it counts.
    #[test]
    fn an_unmodelled_element_is_reported_not_dropped_in_silence() {
        let xml = "<audioFormatExtended>\
             <audioObject audioObjectID=\"AO_1001\" audioObjectName=\"o\" importance=\"5\">\
             <gain>0.5</gain></audioObject>\
             <audioMatrixThing/></audioFormatExtended>";
        let parsed = parse(Path::new("t.wav"), xml).unwrap();
        assert_eq!(parsed.adm.objects.len(), 1);
        assert_eq!(
            parsed.adm.objects[0].overall,
            ["gain  0.5", "importance  5"]
        );
        assert_eq!(parsed.ignored.elements.get("gain"), Some(&1));
        assert_eq!(parsed.ignored.elements.get("importance"), Some(&1));
        assert_eq!(parsed.ignored.elements.get("audioMatrixThing"), Some(&1));
    }

    /// An LFE says it is an LFE with a low-pass. Losing it sends a bed
    /// channel full-range somewhere it should not go.
    #[test]
    fn a_band_limit_survives() {
        let mut adm = decimal(sample());
        adm.channel_formats[0].frequency = Frequency {
            low_pass: Some(120.0),
            high_pass: None,
        };
        let parsed = reparse(&adm);
        assert_eq!(parsed.adm, adm);
        assert!(parsed.ignored.is_empty(), "{:?}", parsed.ignored);
    }

    #[test]
    fn a_document_without_the_root_element_is_refused() {
        let err = parse(Path::new("t.wav"), "<somethingElse/>")
            .expect_err("a document with no audioFormatExtended was accepted");
        assert!(err.to_string().contains("audioFormatExtended"), "{err}");
    }

    #[test]
    fn names_with_markup_are_escaped_and_come_back_intact() {
        let mut adm = decimal(sample());
        adm.objects[0].name = "Bed & <Objects>".into();
        assert_eq!(reparse(&adm).adm.objects[0].name, "Bed & <Objects>");
    }

    #[test]
    fn an_empty_optional_attribute_is_absent_rather_than_empty() {
        let mut adm = decimal(sample());
        adm.objects[0].start = None;
        adm.objects[0].duration = None;
        let xml = to_xml(&adm);
        assert!(!xml.contains("start=\"\""), "{xml}");
        assert_eq!(reparse(&adm).adm.objects[0].start, None);
    }
}
