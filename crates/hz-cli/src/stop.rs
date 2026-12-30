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
    let ignored = ignored();
    for signal in signals().filter(|signal| ignored >> (signal - 1) & 1 == 0) {
        if signal == SIGINT {
            // Before the other: the first time, the flag is not up yet for it to see.
            let _ = flag::register_conditional_shutdown(signal, STATUS.into(), asked.clone());
        }
        let _ = flag::register(signal, asked.clone());
    }
}

/// Those that ask a process to stop. That its terminal has gone is one, but where it
/// is not known whether the caller has it ignored, as `nohup` does, it is left alone.
fn signals() -> impl Iterator<Item = i32> {
    #[cfg(target_os = "linux")]
    let gone = Some(signal_hook::consts::signal::SIGHUP);
    #[cfg(not(target_os = "linux"))]
    let gone = None;
    [SIGINT, SIGTERM].into_iter().chain(gone)
}

/// A bit for each signal that is ignored, the first being the lowest. Only Linux
/// says without a call that is not safe; elsewhere none is known to be.
fn ignored() -> u64 {
    if !cfg!(target_os = "linux") {
        return 0;
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mask = status.lines().find_map(|line| line.strip_prefix("SigIgn:"));
    mask.and_then(|mask| u64::from_str_radix(mask.trim(), 16).ok())
        .unwrap_or(0)
}

pub(crate) fn asked() -> bool {
    ASKED
        .get()
        .is_some_and(|asked| asked.load(Ordering::Relaxed))
}
