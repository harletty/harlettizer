//! A command that is asked to stop, by Ctrl-C or as a service manager does, and
//! clears up what it had begun.
#![allow(dead_code)]

use signal_hook::consts::signal::{SIGINT, SIGTERM};
use signal_hook::flag;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

static ASKED: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// What a shell takes for stopped by Ctrl-C.
pub(crate) const STATUS: u8 = 130;

/// Take note of being asked from here on, for [`asked`] to say. A Ctrl-C after that,
/// whatever asked first, ends the process there and then, as any of them does where no
/// note can be taken. The others may well come twice for once: `timeout` sends its own
/// to the process and to its group.
///
/// A signal the caller has ignored stays so: a shell script does that with Ctrl-C
/// for what it starts beside it, which is not to stop with what is in front.
pub(crate) fn watch() {
    let asked = Arc::default();
    // Once: a second time would have the first Ctrl-C end the process.
    if ASKED.set(Arc::clone(&asked)).is_err() {
        return;
    }
    for signal in signals().filter(|&signal| !is_ignored(signal)) {
        if signal == SIGINT {
            // Before the other: the first time, the flag is not up yet for it to see.
            let _ = flag::register_conditional_shutdown(signal, STATUS.into(), asked.clone());
        }
        let _ = flag::register(signal, asked.clone());
    }
}

/// Those that ask a process to stop. That its terminal has gone is one.
fn signals() -> impl Iterator<Item = i32> {
    #[cfg(unix)]
    let gone = Some(signal_hook::consts::signal::SIGHUP);
    #[cfg(not(unix))]
    let gone = None;
    [SIGINT, SIGTERM].into_iter().chain(gone)
}

/// Whether the caller has it ignored, as `nohup` does that the terminal has gone.
#[cfg(unix)]
fn is_ignored(signal: i32) -> bool {
    let mut action = std::mem::MaybeUninit::<libc::sigaction>::zeroed();
    // SAFETY: with no action to set, this only writes the one in force to `action`,
    // which is all zeros, a value it can have, where the call fails.
    let action = unsafe {
        libc::sigaction(signal, std::ptr::null(), action.as_mut_ptr());
        action.assume_init()
    };
    action.sa_sigaction == libc::SIG_IGN
}

/// Nobody can have one ignored for another.
#[cfg(not(unix))]
fn is_ignored(_: i32) -> bool {
    false
}

pub(crate) fn asked() -> bool {
    ASKED
        .get()
        .is_some_and(|asked| asked.load(Ordering::Relaxed))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::process::{Command, id};
    use std::time::{Duration, Instant};

    /// The test below, started by itself.
    const STARTED: &str = "HARLETTIZER_TEST_STOP";

    /// In a process of its own: a signal is for all of one.
    #[test]
    fn a_signal_that_the_caller_ignores_stays_so() {
        if std::env::var_os(STARTED).is_none() {
            let script = "trap '' INT HUP; exec \"$0\" \"$@\"";
            let name = "stop::tests::a_signal_that_the_caller_ignores_stays_so";
            let started = Command::new("sh")
                .args(["-c", script])
                .arg(std::env::current_exe().unwrap())
                .args(["--exact", name])
                .env(STARTED, "1")
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&started.stdout);
            assert!(started.status.success(), "{said}");
            assert!(said.contains("1 passed"), "{said}");
            return;
        }
        let send = |signal: &str| {
            let pid = id().to_string();
            let sent = Command::new("kill").args([signal, &pid]).status();
            assert!(sent.unwrap().success());
        };
        // The second time takes no note twice.
        watch();
        watch();
        send("-INT");
        send("-HUP");
        std::thread::sleep(Duration::from_millis(100));
        assert!(!asked());
        send("-TERM");
        let start = Instant::now();
        while !asked() {
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
