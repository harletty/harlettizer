// SPDX-License-Identifier: GPL-3.0-or-later
//! What `HZ_JOC_TRACE` writes is written while the encode runs, beside its
//! stream.
#[allow(dead_code)]
#[path = "../src/fixtures.rs"]
mod fixtures;

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

/// Neither the stream nor the master may be one of the trace's files,
/// whether or not they, or the trace's directory, are there yet.
#[test]
fn neither_the_stream_nor_the_master_is_a_file_of_the_trace() {
    // Beside the bed's seven channels: carried as they are, and folded into
    // the fifteen elements there may be.
    for (objects, elements) in [(6, 13), (12, 15)] {
        apart(objects, elements);
    }
}

fn apart(objects: usize, elements: usize) {
    let dir = fixtures::scratch("joc", &format!("trace-{objects}"));
    let master = fixtures::master_with(&dir, 4800, objects);
    let trace = dir.join("trace");
    let run = |out: &Path| -> Output {
        Command::new(env!("CARGO_BIN_EXE_harlettizer"))
            .env("HZ_JOC_TRACE", &trace)
            .args(["ac3", "--eac3", "--joc"])
            .arg(&master)
            .arg("--out")
            .arg(out)
            .output()
            .unwrap()
    };
    let said = |output: &Output| String::from_utf8_lossy(&output.stderr).into_owned();
    let out = dir.join("out.ec3");

    // Beside it, it is written as it always was.
    let output = run(&out);
    assert!(output.status.success(), "{}", said(&output));
    assert_eq!(fs::read_dir(&trace).unwrap().count(), elements + 1);
    let last = elements - 1;
    let files = [
        "element-0.f32",
        &format!("element-{last}.f32"),
        "positions.csv",
    ]
    .map(|file| trace.join(file));
    assert!(files.iter().all(|file| file.exists()), "{files:?}");

    for file in &files {
        for before in [None, Some(&b"what was there"[..])] {
            let _ = fs::remove_dir_all(&trace);
            if let Some(before) = before {
                fs::create_dir(&trace).unwrap();
                fs::write(file, before).unwrap();
            }
            let output = run(file);
            let case = file.display();
            assert!(!output.status.success(), "{case}: {}", said(&output));
            assert!(said(&output).contains("the same file"), "{case}");
            assert_eq!(fs::read(file).ok().as_deref(), before, "{case}");
        }
    }

    // Through the trace's directory, which names the master once it is made.
    let config = fs::read(&master).unwrap();
    let _ = fs::remove_dir_all(&trace);
    let output = run(&trace.join("..").join(master.file_name().unwrap()));
    assert!(fs::read(&master).unwrap() == config, "the master is gone");
    assert!(said(&output).contains("which this reads"));

    let audio = dir.join("m.atmos.audio");
    let before = fs::read(&audio).unwrap();
    let _ = fs::remove_dir_all(&trace);
    fs::create_dir(&trace).unwrap();
    fs::hard_link(&audio, &files[0]).unwrap();
    fs::remove_file(&out).unwrap();
    let output = run(&out);
    assert!(
        fs::read(&audio).unwrap() == before,
        "the input was overwritten"
    );
    assert!(said(&output).contains("which this reads"));
    assert!(!out.exists(), "the stream was opened");
    fs::remove_dir_all(dir).unwrap();
}
