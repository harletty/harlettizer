// SPDX-License-Identifier: GPL-3.0-or-later
//! The settings file may hold the only copy of a key: no command that reads
//! it writes its output over it.
#[allow(dead_code)]
#[path = "../src/fixtures.rs"]
mod fixtures;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SETTINGS: &str = "evolution_key: \"00 01 02 03\"\n";

/// Ask `encode` to write over the settings, by each way they are named and
/// each name they go by. It runs in the settings' directory and is given
/// the arguments of the whole command, the environment and the input.
fn refused(name: &str, encode: impl Fn(&[&str], Option<&Path>, &Path) -> std::process::Output) {
    let dir = fixtures::scratch("settings", name);
    let master = fixtures::master_with(&dir, 4800, 6);
    let settings = dir.join("settings.yaml");
    fs::write(&settings, SETTINGS).unwrap();
    let hard = dir.join("hard.thd");
    fs::hard_link(&settings, &hard).unwrap();
    fs::create_dir(dir.join("sub")).unwrap();
    let spelt: PathBuf = dir.join("sub").join("..").join("settings.yaml");
    for out in [&settings, &hard, &spelt] {
        let command = ["encode", "--fast", "--out", out.to_str().unwrap()];
        let input = master.to_str().unwrap();
        let named = ["--config", settings.to_str().unwrap()];
        for (config, variable) in [(&named[..], None), (&[], Some(settings.as_path()))] {
            let args = [config, &command, &[input]].concat();
            let output = encode(&args, variable, &dir);
            let said = String::from_utf8_lossy(&output.stderr);
            let case = format!("{name} {args:?}");
            assert_eq!(fs::read(&settings).unwrap(), SETTINGS.as_bytes(), "{case}");
            assert!(!output.status.success(), "{case}");
            assert!(said.contains("which this reads"), "{case}: {said}");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

fn harlettizer(variable: Option<&Path>, dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_harlettizer"));
    command
        .current_dir(dir)
        // Whatever this machine has is not this test's.
        .env("XDG_CONFIG_HOME", dir.join("none"))
        .env_remove("HARLETTIZER_CONFIG");
    if let Some(settings) = variable {
        command.env("HARLETTIZER_CONFIG", settings);
    }
    command
}

#[test]
fn encode_does_not_write_over_its_settings() {
    refused("encode", |args, variable, dir| {
        harlettizer(variable, dir).args(args).output().unwrap()
    });
}

#[test]
fn encode_batch_does_not_write_over_its_settings() {
    refused("encode-batch", |args, variable, dir| {
        // The settings are the batch's own, as a caller of many jobs gives
        // them.
        let at = args.iter().position(|arg| *arg == "encode").unwrap();
        let mut batch = harlettizer(variable, dir)
            .args(&args[..at])
            .arg("encode-batch")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let request = serde_json::json!(args[at..]);
        writeln!(batch.stdin.take().unwrap(), "{request}").unwrap();
        batch.wait_with_output().unwrap()
    });
}
