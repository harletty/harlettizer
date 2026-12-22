// SPDX-License-Identifier: GPL-3.0-or-later
use super::filter::Effort;
use super::{Coded, History, filter, frame};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
unsafe extern "C" {
    fn lpc_new(
        p: *mut *mut c_void,
        ch: i32,
        w: *const f64,
        layout: *const i32,
        books: *const u32,
    ) -> bool;
    fn lpc_input(p: *mut c_void) -> *mut i32;
    fn lpc_reserve(p: *mut c_void, blocks: usize) -> bool;
    fn lpc_start(p: *mut c_void, n: i32, ch: i32, modes: i32, whole: bool) -> bool;
    fn lpc_view(p: *mut c_void, ptr: *mut *const u32, blocked: *mut bool, wait: bool) -> bool;
    fn lpc_free(p: *mut c_void);
}
/// The most bits one channel's block takes: raw at the widest field, or a
/// coding kept for less than saying another takes.
const MOST: usize = 960 + crate::paths::SAID;

#[derive(Debug)]
pub(super) struct Slot {
    p: *mut c_void,
    channels: usize,
    units: usize,
    count: usize,
    wait: Duration,
    trials: usize,
    paths: usize,
    blocked: usize,
    retries: usize,
    peak: usize,
    verify: bool,
    modes: i32,
    /// Whether the filters are chosen over the whole interval at once.
    whole: bool,
    submissions: usize,
    capacity: usize,
    batch: usize,
    sent: bool,
    view: *const u32,
    left: usize,
    layout: Coded,
    returned: usize,
    entropy: usize,
    packed: usize,
    misses: usize,
}
// SAFETY: handles move with their unique owner, protected by a Mutex.
// All GPU work refers only to the slot's own device and pinned storage.
unsafe impl Send for Slot {}
impl Slot {
    // False means the producer may do useful work on another interval.
    // The pinned view is cached for all later consumers of this batch.
    fn ready(&mut self, wait: bool) -> bool {
        if !self.view.is_null() {
            return true;
        }
        if !self.sent {
            if !wait {
                return false;
            }
            self.submit();
        }
        let mut ptr = std::ptr::null();
        let mut blocked = false;
        let now = Instant::now();
        assert!(unsafe { lpc_view(self.p, &mut ptr, &mut blocked, wait) });
        self.wait += now.elapsed();
        if blocked && !wait {
            self.retries += 1;
            return false;
        }
        self.blocked += usize::from(blocked);
        self.submissions += 1;
        assert!(!ptr.is_null());
        self.view = ptr;
        true
    }

    fn submit(&mut self) {
        if !self.sent && self.batch > 0 {
            let lanes = self.batch * self.channels;
            assert!(unsafe {
                lpc_start(
                    self.p,
                    self.units as i32,
                    lanes as i32,
                    self.modes,
                    self.whole,
                )
            });
            self.sent = true;
        }
    }
}
impl Drop for Slot {
    fn drop(&mut self) {
        unsafe { lpc_free(self.p) };
        if self.count == 0 || !self.verify {
            return;
        }
        eprintln!(
            "{} MLP units={} trials={} submissions={} blocked={} wait={:?} paths={} retries={} peak={} returned={} entropy={} packed={} misses={}",
            env!("HZ_BACKEND"),
            self.count,
            self.trials,
            self.submissions,
            self.blocked,
            self.wait,
            self.paths,
            self.retries,
            self.peak,
            self.returned,
            self.entropy,
            self.packed,
            self.misses
        );
    }
}
/// The second filters a search has not handed back yet, by what it searched.
#[derive(Clone, Debug)]
pub(super) struct Trial {
    planes: Arc<Vec<Vec<i32>>>,
    effort: Effort,
    follower: bool,
}
impl Trial {
    pub(super) fn restore(&self, modes: &mut [Option<usize>]) {
        for (mode, plane) in modes.iter_mut().zip(self.planes.iter()) {
            *mode = filter::pick_second(plane, None, self.effort, 0);
        }
    }
}
#[derive(Debug)]
pub(super) struct Pending(Arc<Mutex<Slot>>, bool, Option<Trial>, usize);
#[derive(Debug)]
pub(super) struct Pool {
    slots: Vec<Arc<Mutex<Slot>>>,
    next: usize,
    limit: usize,
    lead: usize,
    verify: bool,

    fitted: Option<Trial>,
    carry: Option<Arc<Vec<Vec<i32>>>>,
}
impl Pool {
    pub fn reset_for(&mut self, channels: usize, layout: Coded) -> bool {
        if self.verify
            || !self.slots.iter_mut().all(|slot| {
                Arc::get_mut(slot)
                    .and_then(|m| m.get_mut().ok())
                    .is_some_and(|s| {
                        s.channels == channels
                            && s.layout == layout
                            && s.left == 0
                            && s.batch == 0
                            && !s.sent
                            && s.view.is_null()
                    })
            })
        {
            return false;
        }
        self.next = 0;
        self.fitted = None;
        self.carry = None;
        true
    }

    pub fn new(ch: usize, coded: Coded, verify: bool) -> Option<Self> {
        let width = coded.frame_size;
        if width != 40 || !(1..=64).contains(&ch) {
            return None;
        }
        let mut w = vec![0.0; 1104 + 14 * 552];
        // The first interval has no previous PCM. Its first fit spans
        // 32 samples and subsequent fits grow up to the 552 sample window.
        for (k, window) in w[1104..].chunks_exact_mut(552).enumerate() {
            let n = if k == 0 { 32 } else { 40 * k };
            let centre = (n as f64 - 1.0) / 2.0;
            for (i, v) in window[..n].iter_mut().enumerate() {
                let pos = (i as f64 - centre) / (centre + 1.0);
                *v = 1.0 - pos * pos;
            }
        }
        for (i, v) in w[560..1104].iter_mut().enumerate() {
            let pos = (i as f64 - 271.5) / 272.5;
            *v = 1.0 - pos * pos;
        }
        for (i, v) in w[..552].iter_mut().enumerate() {
            let pos = (i as f64 - 275.5) / 276.5;
            *v = 1.0 - pos * pos;
        }
        for (i, taps) in filter::SECOND_FILTERS.iter().enumerate() {
            w[552 + 2 * i..552 + 2 * i + taps.len()].copy_from_slice(taps);
        }
        let lead: usize = 36;
        let limit: usize = 12;
        // A rolling group can straddle the oldest and newest intervals.
        // Reserve two extra large slots for a split batch and the final drain.
        let groups = (lead + 1).div_ceil(limit).saturating_add(2).min(lead + 2);
        // The channel ranges must partition the plane, in wire order.
        let mut layout = [0i32; 6];
        layout[0] = ch as i32;
        layout[1] = coded.substreams as i32;
        let mut used = 0;
        for (i, r) in coded.ranges[..coded.substreams].iter().enumerate() {
            if r.first != used || r.last < used || r.last >= ch {
                return None;
            }
            used = r.last + 1;
            layout[i + 2] = used as i32;
        }
        if used != ch {
            return None;
        }

        let mut books = [0u32; 54];
        for (i, n) in [18, 16, 15].into_iter().enumerate() {
            for j in 0..n {
                let (code, bits) = crate::huffman::code(i as u8 + 1, j);
                books[18 * i + j] = (1 << bits) | code;
            }
        }
        let create = |_| {
            let mut p = std::ptr::null_mut();
            if !unsafe {
                lpc_new(
                    &mut p,
                    (ch * limit) as i32,
                    w.as_ptr(),
                    layout.as_ptr(),
                    books.as_ptr(),
                )
            } {
                unsafe { lpc_free(p) };

                return None;
            }
            Some(Arc::new(Mutex::new(Slot {
                p,
                channels: ch,
                units: 0,
                count: 0,
                wait: Duration::ZERO,
                trials: 0,
                blocked: 0,
                retries: 0,
                peak: 0,
                verify,
                modes: 1,
                whole: false,
                paths: 0,
                submissions: 0,
                batch: 0,
                left: 0,
                layout: coded,
                returned: 0,
                entropy: 0,
                packed: 0,
                misses: 0,
                sent: false,
                view: std::ptr::null(),
                capacity: limit,
            })))
        };
        let slots = (0..groups).map(create).collect::<Option<Vec<_>>>()?;
        Some(Self {
            slots,
            next: 0,
            limit,
            lead,
            verify,
            fitted: None,
            carry: None,
        })
    }
    pub fn flush(&self) {
        self.slots[self.next].lock().unwrap().submit();
    }
    pub fn threshold(&self) -> usize {
        (self.limit * 2).min(self.lead())
    }
    pub fn lead(&self) -> usize {
        self.lead
    }
    pub fn defer(&mut self, hist: Vec<Vec<i32>>, effort: Effort) {
        const _: () = assert!(
            filter::TRIAL_BLOCKS == 44
                && filter::TRIAL_SIZE == 40
                && filter::FIT_CONTEXT == 512
                && filter::FAST_DESIGN == 3
        );
        assert!(self.fitted.is_none() && hist.iter().all(|v| v.len() == 2272));
        self.carry = None;
        self.fitted = Some(Trial {
            planes: Arc::new(hist),
            effort,
            follower: false,
        });
    }
    pub fn follow(&mut self) -> bool {
        self.fitted = self.carry.take().map(|planes| Trial {
            planes,
            effort: Effort::Fast,
            follower: true,
        });
        self.fitted.is_some()
    }
    pub fn forget_pair(&mut self) {
        self.carry = None;
    }
    pub fn start(
        &mut self,
        n: usize,
        past: &[History],
        planes: &[Vec<i32>],
        modes: &mut [Option<usize>],
        effort: Effort,
    ) -> Option<Pending> {
        let whole = effort == Effort::Thorough;
        if !(1..=128).contains(&n) || past.iter().any(|h| (1..512).contains(&h.window().len())) {
            self.flush();
            if let Some(t) = self.fitted.take() {
                t.restore(modes);
            }
            return None;
        }
        // A batch occupies a slot until all its consumers have finished.
        // An abrupt series of effort changes can fragment the batches.
        // Never overwrite in-flight storage in that case.
        let mut trials = match self.fitted.as_ref().map(|t| t.effort) {
            Some(Effort::Full | Effort::Thorough) => 5,
            Some(Effort::Fast) => 2,
            None => 1,
        };
        let follower = self.fitted.as_ref().is_some_and(|t| t.follower);
        // Keep the lock across checking and appending. The consumer may
        // submit a partial batch as soon as the producer releases the lock.
        let mut remaining = self.slots.len();
        let (selected, mut slot) = loop {
            let selected = &self.slots[self.next];
            let mut slot = selected.lock().unwrap();
            // The leader may already have drained, or the tail may have
            // a different length. Recover its exact decision in that case.
            if trials == 2
                && follower
                && (slot.sent || slot.units != n || slot.modes != 2 || slot.batch % 2 != 1)
            {
                self.fitted.take().unwrap().restore(modes);
                trials = 1;
            }
            if slot.batch > 0
                && (slot.units != n
                    || slot.modes != trials
                    || slot.whole != whole
                    || (trials == 2 && slot.batch % 2 == 1 && !follower))
            {
                slot.submit();
            }
            if !slot.sent {
                break (selected, slot);
            }
            self.next = (self.next + 1) % self.slots.len();
            remaining -= 1;
            if remaining == 0 {
                drop(slot);
                if let Some(history) = self.fitted.take() {
                    history.restore(modes);
                }
                eprintln!("GPU MLP fragmented batch, CPU fallback");
                return None;
            }
        };
        // A full device is no reason to lose the stream.
        if whole && !unsafe { lpc_reserve(slot.p, 128) } {
            drop(slot);
            if let Some(history) = self.fitted.take() {
                history.restore(modes);
            }
            eprintln!("GPU MLP out of memory for this search, CPU fallback");
            return None;
        }
        slot.units = n;
        let history = self.fitted.take();
        slot.modes = trials;
        slot.whole = whole;
        if let Some(t) = &history {
            if trials == 2 && !t.follower {
                self.carry = Some(t.planes.clone());
            }
        }
        assert_eq!(planes.len(), slot.channels);
        // Place each plane directly into its pinned slot. The stream only
        // reads submitted slots, including while a graph is being replayed.
        // A regular batch is chronological. From its second member on,
        // the adjacent plane already contains all 512 history samples.
        let first = slot.batch == 0;
        let width = 40 * n;
        let stride = if first { 513 + width } else { width };
        let size = slot.channels * stride;
        let offset = if first {
            0
        } else {
            slot.channels * (513 + slot.batch * width)
        };
        assert!(slot.batch < slot.capacity && !slot.sent);
        // SAFETY: the batch is locked, idle and shorter than capacity. All
        // arithmetic is bounded by capacity * channels * (513 + 128 * 40).
        let input = unsafe { std::slice::from_raw_parts_mut(lpc_input(slot.p).add(offset), size) };
        for (i, dst) in input.chunks_exact_mut(stride).enumerate() {
            let prev = past[i].window();
            if first {
                let mode = if trials == 1 {
                    modes[i].map_or(0, |x| x + 1)
                } else {
                    0
                };
                assert!(mode <= 4);
                if prev.is_empty() {
                    assert_eq!(mode, 0);
                    dst[0] = 8;
                    dst[1..513].fill(0);
                } else {
                    dst[0] = mode as i32;
                    dst[1..513].copy_from_slice(&prev[prev.len() - 512..]);
                }
            } else {
                assert!(trials > 1 && n == 128 && prev.len() >= 512);
                if self.verify {
                    let end = if slot.batch == 1 {
                        (i + 1) * (width + 513)
                    } else {
                        offset - (slot.channels - i - 1) * width
                    };
                    // SAFETY: the previous plane ends at or before offset.
                    let sent = unsafe {
                        std::slice::from_raw_parts(lpc_input(slot.p).add(end - 512), 512)
                    };
                    assert_eq!(sent, &prev[prev.len() - 512..]);
                }
            }
            dst[stride - width..].copy_from_slice(&planes[i][..width]);
        }
        let index = slot.batch;
        slot.batch += 1;
        slot.left += 1;
        // First restart and short tails have no trial. Submit those directly.
        let limit = if trials > 1 { self.limit } else { 1 };
        if slot.batch == limit || n < 128 {
            slot.submit();
            self.next = (self.next + 1) % self.slots.len();
        }
        Some(Pending(Arc::clone(selected), self.verify, history, index))
    }
}
impl Pending {
    pub fn ready(&self, depth: usize) -> bool {
        let mut slot = self.0.lock().unwrap();
        let ready = slot.ready(false);
        slot.peak = slot.peak.max(depth + usize::from(!ready));
        ready
    }
    /// The history a full search was given, while its choice is not back.
    pub fn full_search(&self) -> Option<Trial> {
        self.2.clone().filter(|t| t.effort != Effort::Fast)
    }
    pub fn collect(
        self,
        modes: &mut [Option<usize>],
        threads: &super::Threads,
    ) -> Option<(Vec<filter::Pick>, frame::Payload)> {
        let mut slot = self.0.lock().unwrap();
        let n = slot.units;
        let channels = slot.channels;
        assert_eq!(modes.len(), channels);
        slot.ready(true);
        // A single completion check covers all members. The final member
        // releases the view; the slot cannot be reused until then.
        let offset = self.3 * channels;
        slot.count += n;
        let mut output = vec![filter::Pick::default(); channels * n];
        let coded = slot.layout;
        let payload = slot.read_packets(coded, offset, &mut output, self.1);
        if payload.is_none() {
            // Reject the whole interleaved interval and all its mode choices.
            output.fill(filter::Pick::default());
            slot.misses += 1;
        }
        if let Some(t) = self.2 {
            if t.effort == Effort::Fast {
                slot.trials += usize::from(!t.follower);
                if payload.is_none() || self.1 {
                    t.restore(modes);
                }
                if payload.is_some() {
                    for (ch, mode) in modes.iter_mut().enumerate() {
                        let chosen = output[ch * n].mode().unwrap().checked_sub(1);
                        if self.1 {
                            assert_eq!(*mode, chosen);
                        }
                        *mode = chosen;
                    }
                }
            } else {
                let history = t.planes;

                slot.trials += 1;
                slot.paths += output
                    .chunks_exact(n)
                    .map(|p| p[..5].iter().filter(|x| x.trial != 0).count())
                    .sum::<usize>();
                let reference = if self.1 {
                    let order: Vec<usize> = (0..channels * 5).collect();
                    threads.longest_first(&order, |&i| {
                        filter::trial(&history[i / 5], (i % 5).checked_sub(1))
                    })
                } else {
                    Vec::new()
                };
                for (ch, mode) in modes.iter_mut().enumerate() {
                    let picks = &output[ch * n..(ch + 1) * n];
                    if let Some(m) = picks[0].mode() {
                        *mode = m.checked_sub(1);
                    } else {
                        *mode = filter::pick_second(&history[ch], None, filter::Effort::Full, 0);
                    }
                    if self.1 {
                        let costs = &reference[ch * 5..ch * 5 + 5];
                        for i in 0..5 {
                            if picks[i].trial > 0 {
                                assert_eq!(
                                    picks[i].trial as usize,
                                    costs[i] + 1,
                                    "trial mode {i} ch {ch}"
                                );
                            }
                        }
                        assert_eq!(
                            *mode,
                            filter::cheapest_second(&[0, 1, 2, 3], costs),
                            "mode ch {ch}"
                        );
                    }
                }
            }
        }
        let Some(mut payload) = payload else {
            slot.release();
            return None;
        };
        // Transfer this member's reference to the writer. It can outlive
        // the encoder and the other members of the group.
        payload.lease = Some(Lease {
            slot: self.0.clone(),
            ptr: slot.view,
            len: slot.channels * slot.batch * n * CAP,
        });
        drop(slot);
        Some((output, payload))
    }
}
const CAP: usize = 48;

#[derive(Debug)]
pub(crate) struct Lease {
    slot: Arc<Mutex<Slot>>,
    ptr: *const u32,
    len: usize,
}
// SAFETY: all writes finish before ready(true) returns, sent remains
// true until the last lease drops, and the Arc keeps the allocation live.
unsafe impl Send for Lease {}
unsafe impl Sync for Lease {}
impl Lease {
    pub(crate) fn words(&self) -> &[u32] {
        // SAFETY: lpc_new initializes all capacity * 128 * CAP words,
        // including gaps. This slice is bounded by the submitted batch.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release();
    }
}
impl Slot {
    fn release(&mut self) {
        self.left -= 1;
        if self.left == 0 {
            self.units = 0;
            self.sent = false;
            self.batch = 0;
            self.view = std::ptr::null();
        }
    }
    // Validate all packet boundaries before handing offsets to the writer.
    fn read_packets(
        &mut self,
        coded: Coded,
        offset: usize,
        out: &mut [filter::Pick],
        verify: bool,
    ) -> Option<frame::Payload> {
        let n = self.units;
        let streams = coded.substreams;
        let mut result = frame::Payload {
            parts: vec![frame::Part::default(); (n + 1) * streams],
            lease: None,
            #[cfg(test)]
            words: Vec::new(),
            streams,
            verify,
            first: vec![0; self.channels],
        };
        let mut valid = true;
        for (s, r) in coded.ranges[..streams].iter().enumerate() {
            let width = r.last - r.first + 1;
            for k in 0..n {
                let at = ((offset + r.first) * n + width * k) * CAP;
                // SAFETY: ranges partition the batch. The device always writes
                // the first word and initialises exactly the declared prefix.
                let ptr = unsafe { self.view.add(at) };
                let len = (unsafe { ptr.read() } & 65535) as usize;
                self.returned += len.max(1) * 4;
                if len == 0 {
                    valid = false;
                }
                if !valid {
                    continue;
                }
                assert!((2..=width * CAP).contains(&len));
                let packet = unsafe { std::slice::from_raw_parts(ptr, len) };
                let head = if k == 0 { packet[1] as usize } else { 0 };
                let tail = (packet[0] >> 16) as usize;
                assert!((k == 0 || head == 0) && head + tail <= width * MOST);
                let tokens = if k == 0 { 2 } else { 1 };
                let mut pos = tokens + width.div_ceil(2);
                for ch in r.first..=r.last {
                    let j = ch * n + k;
                    let c = ch - r.first;
                    let desc = packet[tokens + c / 2] >> (16 * (c % 2)) & 65535;
                    if k == 0 {
                        result.first[ch] = packet[pos];
                        pos += 1;
                    }
                    let mode = (result.first[ch] >> 8) & 7;
                    let pick = &mut out[j];
                    pick.token = (1 << 29) | (mode << 26) | (desc << 10);
                    let rank = (pick.token >> 10) & 31;
                    assert!(rank <= 17 && pick.mode().is_some());
                    if rank >= 2 {
                        for i in (0..(rank / 2) as usize).step_by(2) {
                            pick.q[i] = packet[pos] as i16;
                            pick.q[i + 1] = (packet[pos] >> 16) as i16;
                            pos += 1;
                        }
                        if rank & 1 != 0 && pick.mode() != Some(0) {
                            pick.input = [packet[pos] as i32, packet[pos + 1] as i32];
                            pos += 2;
                        }
                    }
                    if k == 0 && self.modes == 5 {
                        for m in 0..5 {
                            out[j + m].trial = packet[pos];
                            pos += 1;
                        }
                    }
                }
                for (idx, bits) in [(0, head), (k + 1, tail)] {
                    if idx == 0 && k != 0 {
                        continue;
                    }
                    let next = pos + bits.div_ceil(32);
                    result.parts[streams * idx + s] = frame::Part {
                        start: at + pos,
                        bits,
                    };
                    assert!(next <= len);
                    pos = next;
                }
                assert_eq!(pos, len);
            }
        }
        if !valid {
            return None;
        }
        self.entropy += result.parts.iter().map(|p| p.bits).sum::<usize>();
        self.packed += self.channels * n;
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, Effort, Encoder, SampleBits};

    #[test]
    #[ignore = "requires a GPU matching the selected backend"]
    fn a_refused_reservation_leaves_no_error_behind() {
        let config = || Config {
            sample_rate: 48_000,
            channels: 2,
            bits: SampleBits::TwentyFour,
        };
        let mut cpu = Encoder::new(config()).unwrap();
        let mut gpu = Encoder::new_accelerated(config(), true).unwrap();
        cpu.set_effort(Effort::Thorough);
        gpu.set_effort(Effort::Thorough);

        // A slot of its own, asked for more steps than any device holds.
        let window = vec![0.0; 1104 + 14 * 552];
        let (layout, books) = ([2, 1, 2], [0u32; 54]);
        let mut slot = std::ptr::null_mut();
        // SAFETY: the tables have the sizes lpc_new reads, and the slot is
        // freed before they are dropped.
        unsafe {
            assert!(lpc_new(
                &mut slot,
                2,
                window.as_ptr(),
                layout.as_ptr(),
                books.as_ptr()
            ));
            assert!(!lpc_reserve(slot, 1 << 40));
        }

        // The next submission on this thread must not read that failure.
        let mut noise = 17u32;
        let mut unit = [0i32; 80];
        let (mut reference, mut actual) = (Vec::new(), Vec::new());
        for _ in 0..1800 {
            for sample in &mut unit {
                noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
                *sample = (noise as i32) >> 10;
            }
            reference.extend(cpu.push(&unit));
            actual.extend(gpu.push(&unit));
        }
        reference.extend(cpu.finish(&[]));
        actual.extend(gpu.finish(&[]));
        assert!(reference == actual);
        // SAFETY: nothing was submitted to this slot.
        unsafe { lpc_free(slot) };
    }
}
