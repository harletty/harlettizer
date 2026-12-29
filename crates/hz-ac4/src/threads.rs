//! Work that is shared out, a piece for each signal, object or time slot.
//!
//! With the `parallel` feature it is done by the threads of the Rayon pool that the
//! caller runs in, and in turn where that is in none: this starts no thread, nor
//! has another one start any. Each piece writes in what is its own, by the same
//! arithmetic in the same order, so the stream is the same to the bit however many
//! threads there are.

/// Whether there are other threads to do some of it.
#[cfg(feature = "parallel")]
fn shared() -> bool {
    rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}

/// Do the work of each, which is given with its index.
pub(crate) fn each<T: Send>(items: &mut [T], work: impl Fn(usize, &mut T) + Sync) {
    #[cfg(feature = "parallel")]
    if shared() {
        use rayon::prelude::*;
        let items = items.par_iter_mut().enumerate();
        return items.for_each(|(index, item)| work(index, item));
    }
    let items = items.iter_mut().enumerate();
    items.for_each(|(index, item)| work(index, item));
}

/// [`each`] of two at once.
///
/// # Panics
/// If there are not as many of both.
pub(crate) fn each_two<A: Send, B: Send>(
    a: &mut [A],
    b: &mut [B],
    work: impl Fn(usize, &mut A, &mut B) + Sync,
) {
    assert_eq!(a.len(), b.len(), "one for each");
    #[cfg(feature = "parallel")]
    if shared() {
        use rayon::prelude::*;
        let both = a.par_iter_mut().zip(b).enumerate();
        return both.for_each(|(index, (a, b))| work(index, a, b));
    }
    let both = a.iter_mut().zip(b).enumerate();
    both.for_each(|(index, (a, b))| work(index, a, b));
}

/// [`each`] of the parts of so many that a slice is made of.
pub(crate) fn each_part<T: Send>(
    items: &mut [T],
    size: usize,
    work: impl Fn(usize, &mut [T]) + Sync,
) {
    #[cfg(feature = "parallel")]
    if shared() {
        use rayon::prelude::*;
        let parts = items.par_chunks_exact_mut(size).enumerate();
        return parts.for_each(|(index, part)| work(index, part));
    }
    let parts = items.chunks_exact_mut(size).enumerate();
    parts.for_each(|(index, part)| work(index, part));
}

/// Do both.
pub(crate) fn both(a: impl FnOnce() + Send, b: impl FnOnce() + Send) {
    #[cfg(feature = "parallel")]
    if shared() {
        rayon::join(a, b);
        return;
    }
    a();
    b();
}
