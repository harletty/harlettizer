//! An object that a master says no place of is silent, whichever command
//! writes it: the description made of the master has it so, and nobody has
//! said where it would be heard.
#[allow(dead_code)]
#[path = "../src/fixtures.rs"]
mod fixtures;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SAMPLES: usize = 9600;

/// The object the tests change, in a master of a 7.1 bed and in one of an LFE.
const IN_BED: u32 = 8 + 3;
/// One of the two an overlay takes as its sources.
const SOURCE: u32 = 8 + 5;
const ALONE: u32 = 4 + 3;

/// An overlay whatever it costs its sources, which is not the matter here.
const OVERLAY: [&str; 14] = [
    "--overlay",
    "2",
    "--overlay-cost",
    "0",
    "--overlay-drift",
    "0",
    "--overlay-spread",
    "0",
    "--overlay-wobble",
    "0",
    "--overlay-level",
    "0",
    "--overlay-masking",
    "0",
];

/// The master with other events of object `id`: these, before any other's.
fn with_events(master: &Path, id: u32, events: &str) -> PathBuf {
    let path = master.with_extension("atmos.metadata");
    let text = fs::read_to_string(&path).unwrap();
    let (head, rest) = text.split_once("events:\n").unwrap();
    let mine = format!("ID: {id}\n");
    let others: String = rest
        .split("  - ")
        .filter(|event| !event.is_empty() && !event.starts_with(&mine))
        .map(|event| format!("  - {event}"))
        .collect();
    assert!(others.len() < rest.len());
    fs::write(&path, format!("{head}events:\n{events}{others}")).unwrap();
    master.to_path_buf()
}

fn written(name: &str, id: u32, events: &str, args: &[&str]) -> Vec<u8> {
    let dir = fixtures::scratch("unplaced", name);
    let master = if id != ALONE {
        fixtures::master_with(&dir, SAMPLES, 6)
    } else {
        fixtures::master_of_objects(&dir, SAMPLES, 6)
    };
    let master = with_events(&master, id, events);
    // Settings that set nothing, whatever this machine has.
    let settings = dir.join("settings.yaml");
    fs::write(&settings, "evolution_key: null\n").unwrap();
    let out = dir.join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_harlettizer"))
        .args(args)
        .arg("--config")
        .arg(&settings)
        .arg(&master)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{name}: {said}");
    fs::read(&out).unwrap()
}

#[test]
fn an_object_with_no_place_is_silent() {
    let encode = [&["encode"][..], &OVERLAY].concat();
    let iamf = [&["iamf", "--objects"][..], &OVERLAY].concat();
    for (name, id, args) in [
        ("encode", ALONE, &["encode"][..]),
        ("cluster", IN_BED, &["encode", "--cluster", "12"]),
        ("overlay", IN_BED, &encode),
        ("iamf", IN_BED, &iamf),
        ("overlay-source", SOURCE, &encode),
        ("iamf-source", SOURCE, &iamf),
        ("joc", IN_BED, &["ac3", "--eac3", "--joc"]),
        ("ac3", IN_BED, &["ac3"]),
        ("dts", IN_BED, &["dts"]),
    ] {
        // In front, which is where an element has to be for want of a place.
        let placed = |gain: &str| {
            format!(
                "  - ID: {id}\n    samplePos: 0\n    pos: [0, 1, 0]\n    gain: {gain}\n    \
                 rampLength: 0\n"
            )
        };
        let written =
            |case: &str, events: &str| written(&format!("{name}-{case}"), id, events, args);
        let silent = written("silent", &placed("-inf"));
        assert!(silent != written("loud", &placed("0")), "{name}");
        assert!(silent == written("nothing", ""), "{name}: no events");
        let level = format!("  - ID: {id}\n    samplePos: 0\n    gain: 0\n");
        assert!(silent == written("level", &level), "{name}: a level alone");
    }
}
