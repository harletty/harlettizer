//! A unit's substreams coded on threads of their own, each thread its share
//! of them, the unit written once every share is back.
//!
//! A substream's coding depends on nothing but its own samples, its number
//! and — for Opus — its own encoder's state, so the shares can be coded at
//! once: each substream is coded by exactly the calls one thread makes, in
//! the same order, and the writer lays the frames out in the order it always
//! does. The bytes are the same whichever thread coded what.

use crate::stream::{Coder, Substream, carried, code};
#[cfg(feature = "opus")]
use crate::{opus::StreamEncoder, stream::opus_samples};
use std::io;
use std::sync::mpsc;
use std::thread::JoinHandle;

/// One thread's substreams, and the coder they share: FLAC's holds nothing
/// from one frame to the next, and Opus has an encoder per substream.
struct Share {
    coder: Coder,
    /// Each substream's channels, as indices into its batch's.
    substreams: Vec<Vec<usize>>,
    bits: u32,
    /// Whether an Opus encoder of its has a thread analysing ahead: its
    /// units are then handed over before the ones before them are coded.
    #[cfg(feature = "opus")]
    ahead: bool,
    /// A unit that could not be handed over: none is after it.
    #[cfg(feature = "opus")]
    refused: bool,
    /// A unit that could not be coded: those handed over since are not.
    #[cfg(feature = "opus")]
    broken: bool,
}

/// Why a unit after one that failed is not coded.
#[cfg(feature = "opus")]
fn after_a_failure() -> io::Error {
    io::Error::other("a unit before this one could not be coded")
}

#[cfg(feature = "opus")]
impl Share {
    /// Hand each used unit of `group` to the encoders, for [Self::take].
    fn queue(&mut self, group: &mut Group) {
        for batch in &mut group.frames[..group.used] {
            self.push(batch);
        }
    }

    /// Hand a unit's input to its substreams' encoders. One that refuses it
    /// is where the unit fails; the substreams before it are still coded.
    fn push(&mut self, batch: &mut Batch) {
        batch.payload.clear();
        batch.ends.clear();
        batch.failed = None;
        batch.queued = 0;
        if self.refused {
            batch.failed = Some((0, after_a_failure()));
            return;
        }
        let Coder::Opus { encoders, scratch } = &mut self.coder else {
            unreachable!("only Opus is handed over ahead")
        };
        for (local, encoder) in encoders.iter_mut().enumerate() {
            let encoder = encoder.native().expect("checked when the crew started");
            let pushed = match batch.prepared.get(local) {
                Some((pcm, analysis)) => encoder.push_prepared(pcm, analysis),
                None => {
                    let (slices, count) = carried(&batch.channels, &self.substreams[local]);
                    opus_samples(scratch, &slices[..count], self.bits);
                    encoder.push(scratch)
                }
            };
            if let Err(e) = pushed {
                batch.failed = Some((local, io::Error::other(e)));
                self.refused = true;
                return;
            }
            batch.queued += 1;
        }
    }

    /// Code the unit handed over the longest ago, which is `batch`.
    fn take(&mut self, batch: &mut Batch) {
        if self.broken {
            batch.failed = Some((0, after_a_failure()));
            return;
        }
        let Coder::Opus { encoders, .. } = &mut self.coder else {
            unreachable!("only Opus is handed over ahead")
        };
        for (local, encoder) in encoders[..batch.queued].iter_mut().enumerate() {
            let encoder = encoder.native().expect("checked when the crew started");
            match encoder.take() {
                Ok(packet) => {
                    batch.payload.extend_from_slice(packet);
                    batch.ends.push(batch.payload.len());
                }
                Err(e) => {
                    // As on one thread: the substreams after it are not coded.
                    batch.failed = Some((local, io::Error::other(e)));
                    self.broken = true;
                    return;
                }
            }
        }
    }

    /// A hand's thread when its encoders analyse ahead: each group handed
    /// over as soon as it is here, so that the first frame of one is
    /// analysed while the last of the group before it is coded.
    fn work_ahead(&mut self, inputs: mpsc::Receiver<Group>, results: mpsc::SyncSender<Group>) {
        let mut next: Option<Group> = None;
        loop {
            let mut group = match next.take() {
                Some(group) => group,
                None => match inputs.recv() {
                    Ok(mut group) => {
                        self.queue(&mut group);
                        group
                    }
                    Err(_) => return,
                },
            };
            for i in 0..group.used {
                if next.is_none() {
                    if let Ok(mut group) = inputs.try_recv() {
                        self.queue(&mut group);
                        next = Some(group);
                    }
                }
                self.take(&mut group.frames[i]);
            }
            if results.send(group).is_err() {
                return;
            }
        }
    }
}

impl Share {
    fn run(&mut self, batch: &mut Batch) {
        batch.payload.clear();
        batch.ends.clear();
        batch.failed = None;
        #[cfg(feature = "opus")]
        if !batch.prepared.is_empty() {
            let Coder::Opus { encoders, .. } = &mut self.coder else {
                unreachable!()
            };
            for (local, (pcm, analysis)) in batch.prepared.iter().enumerate() {
                let encoder = match &mut encoders[local] {
                    StreamEncoder::Native(e) => e,
                    #[cfg(all(feature = "libopus", test))]
                    StreamEncoder::Libopus(_) => unreachable!(),
                };
                match encoder.encode_prepared(pcm, analysis) {
                    Ok(packet) => {
                        batch.payload.extend_from_slice(packet);
                        batch.ends.push(batch.payload.len());
                    }
                    Err(e) => {
                        batch.failed = Some((local, io::Error::other(e)));
                        return;
                    }
                }
            }
            return;
        }
        for (local, indices) in self.substreams.iter().enumerate() {
            let (slices, count) = carried(&batch.channels, indices);
            if let Err(e) = code(
                &mut self.coder,
                local,
                &slices[..count],
                batch.number,
                self.bits,
                &mut batch.payload,
            ) {
                // As on one thread: the substreams after it are not coded.
                batch.failed = Some((local, e));
                return;
            }
            batch.ends.push(batch.payload.len());
        }
    }
}

/// A unit as one share sees it: its channels, and what they were coded to.
struct Batch {
    /// The unit's number, which a FLAC frame states.
    number: u64,
    /// The share's channels, a frame each.
    channels: Vec<Vec<i32>>,
    /// Replaces the planar channels when the writer analyses a whole bed.
    #[cfg(feature = "opus")]
    prepared: Vec<(Vec<f32>, hz_opus::Prepared)>,
    /// Its substreams handed to their encoders and not yet coded.
    #[cfg(feature = "opus")]
    queued: usize,
    /// Its substreams' payloads, back to back.
    payload: Vec<u8>,
    /// Where each one's ends in `payload`.
    ends: Vec<usize>,
    /// The first that could not be coded, by its place in the share, and why.
    failed: Option<(usize, io::Error)>,
}

/// Consecutive units owned by one hand. Only the final group or a
/// deliberate drain can leave the end unused.
struct Group {
    frames: Vec<Batch>,
    used: usize,
}

/// One thread and its share.
struct Hand {
    inbox: Option<mpsc::SyncSender<Group>>,
    outbox: mpsc::Receiver<Group>,
    /// Filled here, sent to the worker, then read here before reuse.
    group: Option<Group>,
    /// A second buffer overlaps coding with input and output.
    spare: Option<Group>,
    /// The writer's channels its batch carries, in the batch's order.
    channels: Vec<usize>,
    thread: Option<JoinHandle<()>>,
}

/// The threads coding a writer's substreams.
pub(crate) struct Crew {
    hands: Vec<Hand>,
    #[cfg(feature = "opus")]
    bed: Option<(hz_opus::BedAnalysis, u32)>,
    depth: usize,
    filling: usize,
    in_flight: usize,
    /// Each substream's hand, and its place among that hand's.
    at: Vec<(usize, usize)>,
}

impl Crew {
    /// `coder`'s substreams shared out among `hands` threads, or `coder`
    /// back where a thread cannot be started — boxed, a coder being large
    /// and this said once a writer.
    pub(crate) fn start(
        coder: Coder,
        substreams: &[Substream],
        hands: usize,
        config: &crate::stream::Config,
        rendered: bool,
        depth: usize,
        helpers: usize,
    ) -> Result<Self, Box<Coder>> {
        let (frame, bits) = (config.frame, config.bits);
        #[cfg(feature = "opus")]
        let bed = match &coder {
            Coder::Opus { encoders, .. }
                if rendered
                    && config.elements
                        == [crate::stream::Element::Channels(
                            crate::layout::SEVEN_ONE_FOUR,
                        )]
                    && encoders
                        .iter()
                        .all(|e| matches!(e, StreamEncoder::Native(_))) =>
            {
                hz_opus::BedAnalysis::new(frame).map(|state| (state, bits))
            }
            _ => None,
        };
        #[cfg(feature = "opus")]
        let shared = bed.is_some();
        #[cfg(not(feature = "opus"))]
        let shared = {
            let _ = rendered;
            false
        };
        // Every thread first, each waiting for its share: one that cannot
        // be started leaves every share, and so `coder`, here.
        let mut started = Vec::with_capacity(hands);
        for hand in 0..hands {
            let (give, take) = mpsc::channel::<Share>();
            let (inbox, inputs) = mpsc::sync_channel::<Group>(1);
            let (results, outbox) = mpsc::sync_channel::<Group>(2);
            let spawned = std::thread::Builder::new()
                .name(format!("iamf-{hand}"))
                .spawn(move || {
                    let Ok(mut share) = take.recv() else {
                        return;
                    };
                    #[cfg(feature = "opus")]
                    if share.ahead {
                        return share.work_ahead(inputs, results);
                    }
                    for mut group in inputs {
                        for batch in &mut group.frames[..group.used] {
                            share.run(batch);
                            if batch.failed.is_some() {
                                break;
                            }
                        }
                        if results.send(group).is_err() {
                            break;
                        }
                    }
                });
            match spawned {
                Ok(thread) => started.push((give, inbox, outbox, thread)),
                Err(_) => {
                    for (give, _, _, thread) in started {
                        drop(give);
                        let _ = thread.join();
                    }
                    return Err(Box::new(coder));
                }
            }
        }

        // The longest first, each to the hand with least to do: a pair is
        // twice a mono substream's work.
        let mut order: Vec<usize> = (0..substreams.len()).collect();
        order.sort_by_key(|&s| std::cmp::Reverse(substreams[s].channels.len()));
        // The same order for the analysis threads there are to give: a pair
        // gains the most from one.
        #[cfg(feature = "opus")]
        let helped = &order[..helpers.min(order.len())];
        #[cfg(not(feature = "opus"))]
        let _ = helpers;
        let mut load = vec![0usize; hands];
        let mut owner = vec![0usize; substreams.len()];
        for &s in &order {
            let hand = (0..hands).min_by_key(|&h| load[h]).expect("a hand");
            owner[s] = hand;
            load[hand] += substreams[s].channels.len();
        }
        // Each hand's substreams in the writer's order, which is the order
        // one thread codes them in.
        let mut mine: Vec<Vec<usize>> = vec![Vec::new(); hands];
        let mut at = vec![(0, 0); substreams.len()];
        for (s, &hand) in owner.iter().enumerate() {
            at[s] = (hand, mine[hand].len());
            mine[hand].push(s);
        }

        let mut crew = Self {
            hands: Vec::with_capacity(hands),
            #[cfg(feature = "opus")]
            bed,
            depth,
            filling: 0,
            in_flight: 0,
            at,
        };
        let shares = started.into_iter().zip(&mine).zip(split(coder, &mine));
        for (((give, inbox, outbox, thread), substreams_of), coder) in shares {
            let mut channels = Vec::new();
            let local: Vec<Vec<usize>> = substreams_of
                .iter()
                .map(|&s| {
                    substreams[s]
                        .channels
                        .iter()
                        .map(|&c| {
                            channels.push(c);
                            channels.len() - 1
                        })
                        .collect()
                })
                .collect();
            // Reserve packet space per substream for either backend. The
            // payload can still grow if a future encoder needs more.
            let capacity = match &coder {
                #[cfg(feature = "opus")]
                Coder::Opus { .. } if depth > 1 => 4096 * substreams_of.len(),
                _ => 0,
            };
            #[cfg_attr(not(feature = "opus"), allow(unused_mut))]
            let mut share = Share {
                coder,
                substreams: local,
                bits,
                #[cfg(feature = "opus")]
                ahead: false,
                #[cfg(feature = "opus")]
                refused: false,
                #[cfg(feature = "opus")]
                broken: false,
            };
            // A helper works ahead only on units handed over ahead, which
            // takes groups of more than one, and only for the native
            // encoder. A thread that cannot be started is done without.
            #[cfg(feature = "opus")]
            if let Coder::Opus { encoders, .. } = &mut share.coder {
                if depth > 1 && encoders.iter_mut().all(|e| e.native().is_some()) {
                    for (encoder, s) in encoders.iter_mut().zip(substreams_of) {
                        if helped.contains(s) {
                            share.ahead |= encoder.native().is_some_and(|e| e.with_helper());
                        }
                    }
                }
            }
            // The thread is waiting for it: started, it has not ended.
            give.send(share)
                .unwrap_or_else(|_| unreachable!("a started hand waits for its share"));
            let group = || Group {
                frames: (0..depth)
                    .map(|_| Batch {
                        number: 0,
                        channels: if shared {
                            Vec::new()
                        } else {
                            vec![vec![0; frame]; channels.len()]
                        },
                        #[cfg(feature = "opus")]
                        prepared: if shared {
                            substreams_of
                                .iter()
                                .map(|&s| {
                                    (
                                        Vec::with_capacity(frame * substreams[s].channels.len()),
                                        hz_opus::Prepared::default(),
                                    )
                                })
                                .collect()
                        } else {
                            Vec::new()
                        },
                        #[cfg(feature = "opus")]
                        queued: 0,
                        payload: Vec::with_capacity(capacity),
                        ends: Vec::with_capacity(substreams_of.len()),
                        failed: None,
                    })
                    .collect(),
                used: 0,
            };
            crew.hands.push(Hand {
                inbox: Some(inbox),
                outbox,
                group: Some(group()),
                spare: (depth > 1).then(group),
                channels,
                thread: Some(thread),
            });
        }
        Ok(crew)
    }

    #[cfg(all(feature = "opus", test))]
    pub(crate) fn shared_analysis(&self) -> bool {
        self.bed.is_some()
    }

    /// Queue a unit. Return the number of consecutive units ready for
    /// output, starting with the oldest outstanding one.
    pub(crate) fn code(
        &mut self,
        channels: &[Vec<i32>],
        number: u64,
        _streams: &[Substream],
    ) -> usize {
        #[cfg(feature = "opus")]
        if let Some((bed, bits)) = &mut self.bed {
            // Lane order is the writer's, independent of how many workers
            // there are or how the load was balanced between them.
            for (stream, &(h, local)) in _streams.iter().zip(&self.at) {
                let batch = &mut self.hands[h].group.as_mut().unwrap().frames[self.filling];
                let (slices, count) = carried(channels, &stream.channels);
                opus_samples(&mut batch.prepared[local].0, &slices[..count], *bits);
            }
            let pcm = std::array::from_fn(|s| {
                let (h, local) = self.at[s];
                let batch = &self.hands[h].group.as_ref().unwrap().frames[self.filling];
                batch.prepared[local].0.as_slice()
            });
            for (analysis, &(h, local)) in bed.analyse(pcm).into_iter().zip(&self.at) {
                let batch = &mut self.hands[h].group.as_mut().unwrap().frames[self.filling];
                batch.prepared[local].1 = analysis;
            }
        }
        for hand in &mut self.hands {
            let batch = &mut hand.group.as_mut().unwrap().frames[self.filling];
            batch.number = number;
            for (to, &from) in batch.channels.iter_mut().zip(&hand.channels) {
                to.copy_from_slice(&channels[from]);
            }
        }
        self.filling += 1;
        if self.filling == self.depth {
            self.advance()
        } else {
            0
        }
    }

    /// Send first, so that a worker can continue while we collect the
    /// preceding group. With one buffer, collect this very group. At most
    /// two groups can be outstanding, so workers can always return them
    /// even if a failed write makes the caller drop the crew immediately.
    pub(crate) fn advance(&mut self) -> usize {
        let count = std::mem::take(&mut self.filling);
        if count > 0 {
            for hand in &mut self.hands {
                let mut group = hand.group.take().unwrap();
                group.used = count;
                if hand.inbox.as_ref().unwrap().send(group).is_err() {
                    panicked(&mut hand.thread);
                }
            }
        } else if self.in_flight == 0 {
            return 0;
        }

        let ready = if self.depth == 1 {
            count
        } else {
            std::mem::replace(&mut self.in_flight, count)
        };
        for hand in &mut self.hands {
            if ready == 0 {
                hand.group = hand.spare.take();
            } else {
                if count == 0 {
                    hand.spare = hand.group.take();
                }
                match hand.outbox.recv() {
                    Ok(group) => {
                        debug_assert_eq!(group.used, ready);
                        hand.group = Some(group);
                    }
                    Err(_) => panicked(&mut hand.thread),
                }
            }
        }
        ready
    }

    /// What substream `substream` of the unit just coded was coded to, or
    /// why it could not be. Asked in the writer's order, an error is met
    /// where one thread would have met it.
    pub(crate) fn coded(&mut self, frame: usize, substream: usize) -> io::Result<&[u8]> {
        let (hand, i) = self.at[substream];
        let batch = &mut self.hands[hand].group.as_mut().unwrap().frames[frame];
        if batch
            .failed
            .as_ref()
            .is_some_and(|(failed, _)| *failed <= i)
        {
            let (_, e) = batch.failed.take().expect("just seen");
            return Err(e);
        }
        if i >= batch.ends.len() {
            // Asked again past a failure already handed over.
            return Err(io::Error::other(
                "a substream before it in this unit could not be coded",
            ));
        }
        let start = if i == 0 { 0 } else { batch.ends[i - 1] };
        Ok(&batch.payload[start..batch.ends[i]])
    }
}

impl Drop for Crew {
    fn drop(&mut self) {
        for hand in &mut self.hands {
            drop(hand.inbox.take());
        }
        for hand in &mut self.hands {
            if let Some(thread) = hand.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

/// One coder for each hand, holding what its substreams need.
fn split(coder: Coder, mine: &[Vec<usize>]) -> Vec<Coder> {
    match coder {
        Coder::Lpcm => mine.iter().map(|_| Coder::Lpcm).collect(),
        // Nothing carries over from one frame to the next: a copy codes
        // what the original does.
        Coder::Flac(encoder) => mine.iter().map(|_| Coder::Flac(encoder.clone())).collect(),
        #[cfg(feature = "opus")]
        Coder::Opus { encoders, scratch } => {
            let mut encoders: Vec<Option<_>> = encoders.into_iter().map(Some).collect();
            mine.iter()
                .map(|substreams| Coder::Opus {
                    encoders: substreams
                        .iter()
                        .map(|&s| encoders[s].take().expect("each substream in one share"))
                        .collect(),
                    scratch: Vec::with_capacity(scratch.capacity()),
                })
                .collect()
        }
    }
}

/// A hand's thread is gone before its work is, which only a panic does:
/// carry it on here.
fn panicked(thread: &mut Option<JoinHandle<()>>) -> ! {
    match thread.take().map(JoinHandle::join) {
        Some(Err(panic)) => std::panic::resume_unwind(panic),
        _ => panic!("a coding thread ended before its work did"),
    }
}
