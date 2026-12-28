//! Loops built once more for wider registers.
//!
//! What a machine is known to have when this is compiled is SSE2: two numbers of 64
//! bits in a register. Most have AVX2, with four. They do the same operations, and
//! Rust never fuses a product into a sum, so the stream is the same to the byte
//! either way.

/// Do some work with what the CPU has. What is to gain by it has to be inlined into
/// the work: a function that is called stays as it is. The work is written out twice,
/// as one closure for both would be a function that is called.
macro_rules! wide {
    ($work:expr) => {
        match crate::wide::in_avx2(|| $work) {
            Some(done) => done,
            None => $work,
        }
    };
}
pub(crate) use wide;

/// What some work gives with AVX2, or nothing, and the work not done, where there is
/// none.
#[inline(always)]
pub(crate) fn in_avx2<R>(work: impl FnOnce() -> R) -> Option<R> {
    #[cfg(test)]
    if tests::PLAIN.get() {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2, the one feature `with_avx2` is built for. The
        // standard library asks the CPU once and keeps the answer.
        #[allow(unsafe_code)]
        return Some(unsafe { with_avx2(work) });
    }
    _ = work;
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn with_avx2<R>(work: impl FnOnce() -> R) -> R {
    work()
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    thread_local! {
        /// Whether this thread is to do as where there is no AVX2.
        pub(super) static PLAIN: Cell<bool> = const { Cell::new(false) };
    }
}
