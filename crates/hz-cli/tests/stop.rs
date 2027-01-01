//! `harlettizer ac4` asked to stop while it encodes.
#![cfg(unix)]

#[allow(dead_code)]
#[path = "../src/fixtures.rs"]
mod fixtures;

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// The file that an encode writes until it is whole, if there are so many bytes in it.
fn partial(dir: &Path, bytes: u64) -> bool {
    let mut files = std::fs::read_dir(dir).unwrap().flatten();
    files.any(|file| {
        let name = file.file_name();
        let partial = name.to_string_lossy().ends_with(".partial");
        partial && file.metadata().is_ok_and(|there| there.len() >= bytes)
    })
}

/// Whether what started the tests has Ctrl-C ignored, as a script does for what it
/// starts beside it: the command then goes on.
fn interrupts_are_ignored() -> bool {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mask = status.lines().find_map(|line| line.strip_prefix("SigIgn:"));
    let mask = mask.and_then(|mask| u64::from_str_radix(mask.trim(), 16).ok());
    mask.is_some_and(|mask| mask >> 1 & 1 == 1)
}

/// One that writes to a FIFO has nothing to clear up, and may never get to look whether
/// it is to stop: where nobody reads it, or no more.
#[test]
fn an_encode_that_waits_for_a_fifo_can_be_stopped() {
    let dir = fixtures::scratch("stop", "fifo");
    let input = fixtures::master_of_objects(&dir, 60 * 48_000, 2);
    let out = dir.join("o.ac4");
    let made = Command::new("mkfifo").arg(&out).status();
    assert!(made.unwrap().success());
    for read in [false, true] {
        let mut encode = Command::new(env!("CARGO_BIN_EXE_harlettizer"))
            .arg("ac4")
            .arg(&input)
            .arg("--out")
            .arg(&out)
            .args(["--threads", "1", "--dialnorm", "-31"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        // Open, which waits for who writes, and never read.
        let _reader = read.then(|| std::fs::File::open(&out).unwrap());
        std::thread::sleep(Duration::from_millis(500));
        assert!(encode.try_wait().unwrap().is_none(), "over already");
        let pid = encode.id().to_string();
        let sent = Command::new("kill").args(["-TERM", &pid]).status();
        assert!(sent.unwrap().success());
        let start = Instant::now();
        while encode.try_wait().unwrap().is_none() {
            if start.elapsed() > Duration::from_secs(20) {
                encode.kill().unwrap();
                panic!("goes on, read: {read}");
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// It removes what it had written, leaves what was there before, and says so to
/// the shell.
#[test]
fn a_stopped_encode_leaves_nothing_behind() {
    let dir = fixtures::scratch("stop", "ac4");
    let input = fixtures::master_of_objects(&dir, 120 * 48_000, 2);
    let out = dir.join("o.ac4");
    std::fs::write(&out, "earlier").unwrap();
    let files = || std::fs::read_dir(&dir).unwrap().count();
    let before = files();
    // While the level is measured nothing is in the file yet.
    let coding: (&[&str], u64) = (&["--dialnorm", "-31"], 1);
    let measuring: (&[&str], u64) = (&[], 0);
    let cases = [("-INT", coding), ("-TERM", coding), ("-TERM", measuring)];
    for (signal, (level, written)) in cases {
        if signal == "-INT" && interrupts_are_ignored() {
            continue;
        }
        let mut encode = Command::new(env!("CARGO_BIN_EXE_harlettizer"))
            .arg("ac4")
            .arg(&input)
            .arg("--out")
            .arg(&out)
            .args(["--threads", "1"])
            .args(level)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let start = Instant::now();
        while !partial(&dir, written) {
            assert!(encode.try_wait().unwrap().is_none(), "over already");
            assert!(start.elapsed() < Duration::from_secs(60));
            std::thread::sleep(Duration::from_millis(2));
        }
        let pid = encode.id().to_string();
        // One that is not Ctrl-C may come with another, as from `timeout`, which
        // sends its own twice. Two of a kind at once would be one.
        let both = cfg!(target_os = "linux") && signal == "-TERM";
        let script = match both {
            true => "kill -TERM $0; kill -HUP $0",
            false => "kill $1 $0",
        };
        let sent = Command::new("sh")
            .args(["-c", script, &pid, signal])
            .status();
        assert!(sent.unwrap().success());
        let ended = encode.wait_with_output().unwrap();
        assert_eq!(ended.status.code(), Some(130), "{signal}");
        let said = String::from_utf8_lossy(&ended.stderr);
        assert!(said.contains("stopped"), "{said}");
        assert_eq!(files(), before);
        assert_eq!(std::fs::read(&out).unwrap(), b"earlier");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
