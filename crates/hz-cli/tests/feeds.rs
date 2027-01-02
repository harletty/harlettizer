//! The gain that a description has on a speaker feed: `ac4` puts it on the
//! samples, and what does not refuses the file.
#[allow(dead_code)]
#[path = "../src/fixtures.rs"]
mod fixtures;

use std::path::Path;
use std::process::{Command, Output};

fn run(args: &[&str], from: &Path, to: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_harlettizer"));
    command.args(args).arg(from).args(to).output().unwrap()
}

#[test]
fn a_gain_on_a_speaker_feed_is_coded_by_ac4_and_refused_elsewhere() {
    let dir = fixtures::scratch("feeds", "gain");
    let master = fixtures::master_on(&dir, 9600, &[("L", 0), ("R", 1), ("C", 2)], 2);
    let whole = dir.join("whole.wav");
    let made = run(&["convert"], &master, &[whole.to_str().unwrap()]);
    assert!(made.status.success());
    // Twice as loud, by its block and on its samples.
    const FEED: usize = 1;
    let gain = fixtures::bw64_with(
        &whole,
        "gain.wav",
        |adm| adm.channel_formats[FEED].blocks[0].gain = Some(2.0),
        |_, _, sample| sample,
    );
    let louder = |_, channel, sample| if channel == FEED { 2 * sample } else { sample };
    let samples = fixtures::bw64_with(&whole, "samples.wav", |_| (), louder);

    let out = dir.join("out.ac4");
    let coded = |input: &Path| {
        // Elsewhere than on Unix an output that is there is refused.
        #[cfg(not(unix))]
        let _ = std::fs::remove_file(&out);
        let made = run(&["ac4"], input, &["--out", out.to_str().unwrap()]);
        let said = String::from_utf8_lossy(&made.stderr);
        assert!(made.status.success(), "{said}");
        std::fs::read(&out).unwrap()
    };
    let as_stated = coded(&gain);
    assert!(as_stated == coded(&samples), "as loud as it says");
    assert!(as_stated != coded(&whole), "and not as its samples are");

    let there = dir.join("out");
    let there = there.to_str().unwrap();
    let set = dir.join("back.atmos");
    let commands: [(&[&str], &[&str]); 7] = [
        (&["encode", "--cluster", "12"], &["--out", there]),
        (&["ac3"], &["--out", there]),
        (&["ac3", "--eac3", "--joc"], &["--out", there]),
        (&["iamf"], &["--out", there]),
        (&["iamf", "--objects"], &["--out", there]),
        (&["dts"], &["--out", there]),
        (&["convert"], &[set.to_str().unwrap()]),
    ];
    for (args, to) in commands {
        // The same but for the gain is no reason to refuse it.
        let taken = run(args, &samples, to);
        let said = String::from_utf8_lossy(&taken.stderr);
        assert!(taken.status.success(), "{args:?}: {said}");
        for left in [Path::new(there), &set] {
            let _ = std::fs::remove_file(left);
        }
        let refused = run(args, &gain, to);
        assert!(!refused.status.success(), "{args:?}");
        let said = String::from_utf8_lossy(&refused.stderr);
        assert!(said.contains("has a gain of 2"), "{args:?}: {said}");
        assert!(!Path::new(there).exists() && !set.exists(), "{args:?}");
    }
}

/// What an encode says of a sound that is over full scale, and of what it leaves out.
#[test]
fn ac4_says_what_is_not_as_it_was() {
    let dir = fixtures::scratch("feeds", "said");
    let master = fixtures::master_of_objects(&dir, 3000, 2);
    let said = |level: &str| {
        let out = dir.join("out.ac4");
        #[cfg(not(unix))]
        let _ = std::fs::remove_file(&out);
        let to = ["--out", out.to_str().unwrap(), "--dialnorm", level];
        let made = run(&["ac4"], &master, &to);
        assert!(made.status.success());
        [made.stdout, made.stderr].map(|said| String::from_utf8(said).unwrap())
    };
    let [level, nothing] = said("0.1");
    assert!(level.contains("a dialogue level of 0 dB"), "{level}");
    assert!(!nothing.contains("warning") && !nothing.contains("left out"));
    let events = master.with_extension("atmos.metadata");
    let text = std::fs::read_to_string(&events).unwrap();
    let text = text.replace(
        "gain: 0\n    rampLength: 512",
        "gain: 24\n    screenFactor: 0.5",
    );
    std::fs::write(&events, text).unwrap();
    let [_, notes] = said("-31");
    assert!(notes.contains("warning: a signal peaks at 1.98"), "{notes}");
    assert!(
        notes.contains("note: 2 objects with a screen factor"),
        "{notes}"
    );
}

/// One of more objects than signals, which are held under what is coded themselves.
#[test]
fn ac4_says_that_an_object_is_clipped() {
    let dir = fixtures::scratch("feeds", "clipped");
    let master = fixtures::master_of_objects(&dir, 3000, 12);
    let events = master.with_extension("atmos.metadata");
    let text = std::fs::read_to_string(&events).unwrap();
    std::fs::write(&events, text.replace("gain: 0\n", "gain: 40\n")).unwrap();
    let out = dir.join("out.ac4");
    let made = run(&["ac4"], &master, &["--out", out.to_str().unwrap()]);
    let said = String::from_utf8(made.stderr).unwrap();
    assert!(
        said.contains("an object peaks at 12.50 of full scale"),
        "{said}"
    );
}
