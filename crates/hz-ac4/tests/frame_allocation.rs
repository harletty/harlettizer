//! Putting a frame together allocates nothing in buffers that have held one,
//! whatever its sizes and identifiers take to write.
//!
//! The house rule for a frame path (CONTRIBUTING.md), which no test of the
//! output can see broken. So the allocator counts.

use hz_ac4::Shape;
use hz_ac4::frame::{raw_frame, raw_frame_into, sync_frame};
use hz_ac4::toc::{Toc, Wait};
use hz_core::bits::BitWriter;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;

thread_local! {
    /// Of this thread alone: the one that runs the tests allocates as well,
    /// whenever it likes.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    ALLOCATIONS.set(ALLOCATIONS.get() + 1);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn a_frame_is_put_together_in_the_room_of_the_last() {
    // Beyond its ten bits a size takes a group of two from 1024 bytes on, two
    // from 4096 and three from 20480. The identifier and the fill have theirs.
    let audio = vec![0x5A; 30_000];
    let mut table = BitWriter::new();
    let (mut raw, mut synced) = (Vec::new(), Vec::new());
    for warm in [false, true] {
        for size in [30_000, 100, 1023, 1024, 4095, 4096, 8000, 20_479, 20_480] {
            for (presentation_id, payload_base) in [(None, 0), (Some(3), 39), (Some(31), 5000)] {
                let toc = Toc {
                    shape: Shape::new(9, 15, true).unwrap(),
                    sequence_counter: 1020,
                    wait: Some(Wait::VARIABLE_RATE),
                    independent: true,
                    payload_base,
                    presentation_id,
                    content: Some(0),
                };
                let substreams: [&[u8]; 3] = [&[1; 5], &[2; 3], &audio[..size]];
                let before = ALLOCATIONS.get();
                raw_frame_into(&toc, substreams, &mut table, &mut raw).unwrap();
                synced.clear();
                sync_frame(&raw, &mut synced).unwrap();
                let allocated = ALLOCATIONS.get() - before;
                let what = format!("{size} bytes, {presentation_id:?}, {payload_base}");
                assert!(!warm || allocated == 0, "{allocated} allocations: {what}");
                assert_eq!(raw, raw_frame(&toc, substreams).unwrap(), "{what}");
            }
        }
    }
}
