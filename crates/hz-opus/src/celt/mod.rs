/* Copyright (c) 2010-2011 Xiph.Org Foundation, Skype Limited
Written by Jean-Marc Valin and Koen Vos */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/* Frame packing: Copyright (c) 2011 Xiph.Org Foundation, Jean-Marc Valin.
Distributed under the same terms as above. */
//! Opus mode selection, framing and state for 48 kHz IAMF profiles.
pub(crate) mod analysis;
mod bands;
mod celt_lpc;
mod encoder;
mod fixedvec;
mod mathops;
mod modes;
pub(crate) mod pitch;
mod pvq;
mod quant_bands;
pub(crate) mod range_coder;
mod rate;
#[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
mod x86;
use crate::{Error, cwrs::rank, fft as transform, mdct, tables as window};
const OPUS_BITRATE_MAX: i32 = -1;
fn bitrate_to_bits(bitrate: i32, fs: i32, n: usize) -> i32 {
    (bitrate as i64 * 6 / (6 * fs as i64 / n as i64)) as i32
}
fn sort_by<T>(a: &mut [T], f: impl FnMut(&T, &T) -> std::cmp::Ordering) {
    a.sort_unstable_by(f)
}
use crate::Profile;
use analysis::{AnalysisPcm, TonalityAnalysisState};
use encoder::{Asked, CeltEncoder, Front, Go, Rest, Work};
use range_coder::RangeCoder;
use std::collections::VecDeque;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[inline]
fn reject_dc<const CHANNELS: usize>(input: &[f32], output: &mut [f32], state: &mut [f32; 2]) {
    let coef = 6.3f32 * 3. / 48000.;
    let mut dc = *state;
    for (src, dst) in input
        .chunks_exact(CHANNELS)
        .zip(output.chunks_exact_mut(CHANNELS))
    {
        for c in 0..CHANNELS {
            dst[c] = src[c] - dc[c];
            dc[c] = coef * src[c] + 1e-30 + (1. - coef) * dc[c];
        }
    }
    *state = dc;
}

// OPUS_SIGNAL_MUSIC, VBR, complexity 10, fixed allocation. The channel
// and bandwidth hysteresis thresholds cannot be crossed after the first
// packet because rate and duration are constant. The detector still runs
// once per packet, including when a packet contains several CELT frames.
fn end_band(profile: Profile, rate: usize, channels: usize, info: analysis::AnalysisInfo) -> usize {
    if matches!(profile, Profile::Lfe) {
        return 13;
    }
    let automatic = match rate {
        ..=10_999 => 17,
        11_000..=11_999 => 19,
        _ => 21,
    };
    if !info.valid {
        return automatic;
    }
    // CELT uses Wideband for a Mediumband decision.
    let detected = match info.bandwidth {
        ..=12 => 13,
        13..=16 => 17,
        17..=18 => 19,
        _ => 21,
    };
    let floor = if rate <= 18_000 * channels {
        13
    } else if rate <= 30_000 * channels {
        17
    } else if rate <= 44_000 * channels {
        19
    } else {
        21
    };
    automatic.min(detected.max(floor))
}

fn reduce_width(pcm: &mut [f32], rate: usize, previous: &mut f32) {
    let reduction = match rate {
        ..=15_999 => 1.,
        16_000..=32_000 => (2048 * (32_000 - rate) / (rate - 14_000)) as f32 / 16384.,
        _ => 0.,
    };
    for (i, pair) in pcm.chunks_exact_mut(2).enumerate() {
        let gain = if i < 120 {
            let w = window::WINDOW[i] * window::WINDOW[i];
            w * reduction + (1. - w) * *previous
        } else {
            reduction
        };
        let side = gain * (0.5 * (pair[0] - pair[1]));
        pair[0] -= side;
        pair[1] += side;
    }
    *previous = reduction;
}

// At exactly 12,999 bit/s on a 10 ms stereo input, floating-point
// interpolation between two identical music thresholds can truncate
// 10,000 to 9,999. Only the very first packet can change the decision.
fn first_stereo_threshold(pcm: &[f32]) -> usize {
    let (mut xx, mut xy, mut yy) = (0f32, 0f32, 0f32);
    for block in pcm.chunks_exact(8) {
        let (mut l, mut c, mut r) = (0., 0., 0.);
        for pair in block.chunks_exact(2) {
            l += pair[0] * pair[0];
            c += pair[0] * pair[1];
            r += pair[1] * pair[1];
        }
        xx += l;
        xy += c;
        yy += r;
    }
    xx *= 0.25;
    yy *= 0.25;
    if xx.max(yy) <= 8e-4 {
        return 10_000;
    }
    let x = xx.sqrt();
    let y = yy.sqrt();
    let corr = (xy * 0.25).clamp(0., x * y) / (1e-15 + x * y);
    let loudness = (x.sqrt() - y.sqrt()).abs() / (1e-15 + x.sqrt() + y.sqrt());
    let width = 20. * (((1. - corr * corr).sqrt() * loudness) / 100.);
    ((1. - width) * 10_000. + width * 10_000.) as usize
}

enum Mode {
    Undecided,
    Celt(Box<Celt>),
    Silk(Box<crate::silk::State>),
}
impl Mode {
    fn celt(profile: Profile, rate: usize) -> Self {
        let mut encoder = CeltEncoder::new(modes::default_mode(), profile.channels());
        encoder.set_complexity(10);
        encoder.set_bitrate(rate as i32).unwrap();
        encoder.set_vbr(true);
        encoder.set_constrained_vbr(true);
        let (front, rest, works) = encoder.split();
        Self::Celt(Box::new(Celt {
            here: Some((Box::new(front), works)),
            helper: None,
            tail: Tail {
                rest,
                frames: [0; 3825],
                lens: [0; 3],
                end: 0,
                rng: 0,
            },
        }))
    }
}

/// The input's side of a stream: what depends on the samples alone.
struct Head {
    profile: Profile,
    rate: usize,
    analysis: TonalityAnalysisState,
    dc: [f32; 2],
    history: [f32; 384],
    previous_reduction: f32,
}

/// What a packet's CELT frames share.
#[derive(Clone, Copy)]
struct Plan {
    /// CELT frames in the packet, and samples a channel in each.
    count: usize,
    frame: usize,
    /// The last coded band and the channels coded.
    band: usize,
    coded: usize,
    equivalent: usize,
    /// The analysis the next frame is coded with.
    info: analysis::AnalysisInfo,
}

impl Head {
    /// Analyse a whole packet and decide what its frames share.
    fn open(&mut self, pcm: &[f32], prepared: Option<&crate::Prepared>) -> Plan {
        let ch = self.profile.channels();
        let n = pcm.len() / ch;
        let frame = n.min(960);
        let count = n / frame;
        // Analyse the whole input once. For 40/60 ms packets only rewind
        // the read cursor, so each 20 ms frame sees its own analysis.
        let cursor = self.analysis.read_cursor();
        let info = self.listen(pcm, prepared);
        let overhead = (48000 / n).saturating_sub(50);
        let coded = if ch == 2 && self.rate <= 16_000 + 100 * overhead {
            1
        } else {
            ch
        };
        let equivalent = self.rate - (40 * coded + 20) * overhead;
        let band = end_band(self.profile, equivalent, coded, info);
        if count > 1 {
            self.analysis.set_read_cursor(cursor);
        }
        Plan {
            count,
            frame,
            band,
            coded,
            equivalent,
            info,
        }
    }

    fn listen(
        &mut self,
        pcm: &[f32],
        prepared: Option<&crate::Prepared>,
    ) -> analysis::AnalysisInfo {
        let ch = self.profile.channels();
        let n = pcm.len() / ch;
        self.analysis.run(
            AnalysisPcm {
                pcm,
                channels: ch,
                frame_size: n,
            },
            n,
            24,
            prepared,
        )
    }

    /// Analyse frame `index` of the packet `pcm` into `work`.
    fn frame(
        &mut self,
        front: &mut Front,
        pcm: &[f32],
        plan: &mut Plan,
        index: usize,
        go: Go,
        work: &mut Work,
    ) {
        let ch = self.profile.channels();
        let frame = plan.frame;
        let input = &pcm[index * frame * ch..][..frame * ch];
        if plan.count > 1 {
            plan.info = self.analysis.get_info(frame);
        }
        // The Opus audio application adds 4 ms before CELT's 2.5 ms overlap.
        // Retain the tail even when the frame is shorter than that delay.
        let delay = 192 * ch;
        let mut filtered = [0.; 2304];
        filtered[..delay].copy_from_slice(&self.history[..delay]);
        // Keep each DC filter's history in a register across the frame.
        let dst = &mut filtered[delay..delay + input.len()];
        if ch == 1 {
            reject_dc::<1>(input, dst, &mut self.dc);
        } else {
            reject_dc::<2>(input, dst, &mut self.dc);
        }
        self.history[..delay].copy_from_slice(&filtered[input.len()..][..delay]);
        if ch == 2 && plan.equivalent < 32_000 {
            reduce_width(
                &mut filtered[..input.len()],
                plan.equivalent,
                &mut self.previous_reduction,
            );
        }
        // For long packets libopus limits each 20 ms payload to its
        // nominal byte budget less the TOC byte.
        let max = if plan.count == 1 {
            1275
        } else {
            (self.rate / 400 - 1).min(1275)
        };
        work.rc = RangeCoder::new_encoder(max as u32);
        let asked = Asked {
            end_band: plan.band,
            stream_channels: plan.coded,
            analysis: plan.info,
        };
        front.run(&filtered[..input.len()], frame, asked, go, work);
    }
}

/// The coded side of a CELT stream, and the packet it is filling.
struct Tail {
    rest: Rest,
    frames: [u8; 3825],
    lens: [usize; 3],
    end: usize,
    rng: u32,
}

impl Tail {
    /// Code frame `index` of a packet from `work`. `go` is [Rest::run]'s.
    fn frame(&mut self, index: usize, work: &mut Work, go: impl FnOnce(Go)) -> Result<(), Error> {
        if index == 0 {
            self.end = 0;
        }
        self.rest.run(work, go);
        let rc = &mut work.rc;
        rc.done();
        if rc.error != 0 {
            return Err(Error::NoSpace);
        }
        self.rng = rc.rng;
        let size = rc.storage as usize;
        self.lens[index] = size;
        self.frames[self.end..self.end + size].copy_from_slice(&rc.buf[..size]);
        self.end += size;
        Ok(())
    }

    /// The packet of the frames coded since the last, into `out`.
    fn close(&self, plan: &Plan, out: &mut [u8]) -> (usize, u32) {
        let Plan {
            count,
            frame,
            band,
            coded,
            ..
        } = *plan;
        let (lens, end) = (&self.lens, self.end);
        // RFC 6716 section 3.2, including variable-length frame sizes.
        let same = lens[..count].iter().all(|&l| l == lens[0]);
        let code = match count {
            1 => 0,
            2 if same => 1,
            2 => 2,
            _ => 3,
        };
        let base = match band {
            13 => 0x80,
            17 => 0xa0,
            19 => 0xc0,
            _ => 0xe0,
        };
        out[0] = base | (((frame / 120).ilog2() as u8) << 3) | ((coded as u8 - 1) << 2) | code;
        let mut pos = 1;
        if count == 3 {
            out[1] = 3 | if same { 0 } else { 128 };
            pos += 1;
        }
        if !same {
            for &size in &lens[..count - 1] {
                if size < 252 {
                    out[pos] = size as u8;
                    pos += 1;
                } else {
                    out[pos] = 252 + (size % 4) as u8;
                    out[pos + 1] = ((size - 252) / 4) as u8;
                    pos += 2;
                }
            }
        }
        out[pos..pos + end].copy_from_slice(&self.frames[..end]);
        (pos + end, self.rng)
    }
}

/// A CELT stream: its analysis, here or on a helper's thread, and its coding.
struct Celt {
    /// The analysis and the frames it fills, unless a helper has them.
    here: Option<(Box<Front>, [Box<Work>; 2])>,
    helper: Option<Helper>,
    tail: Tail,
}

/// One packet's input, kept until it is analysed.
struct Input {
    pcm: Vec<f32>,
    prepared: Option<crate::Prepared>,
}

pub(super) struct State {
    mode: Mode,
    /// The input's side, unless a helper has it.
    head: Option<Box<Head>>,
    profile: Profile,
    rate: usize,
    /// Packets pushed and not yet taken: those that are coded here, and
    /// how many in all.
    queue: VecDeque<Input>,
    pushed: usize,
    /// Buffers for the next packets pushed.
    spent: Vec<Vec<f32>>,
    /// A helper's stream that failed stays failed: the helper has analysed
    /// frames past the one that failed.
    failed: Option<Error>,
}
impl State {
    pub(super) fn new(profile: Profile, rate: usize, frame: Option<usize>) -> Self {
        let mode = if frame == Some(480) && rate == 12_999 && profile.channels() == 2 {
            Mode::Undecided
        } else if frame == Some(480) && rate < 13_000 {
            Mode::Silk(Box::new(crate::silk::State::new(matches!(
                profile,
                Profile::Lfe
            ))))
        } else {
            Mode::celt(profile, rate)
        };
        Self {
            mode,
            head: Some(Box::new(Head {
                profile,
                rate,
                analysis: TonalityAnalysisState::new(48000),
                dc: [0.; 2],
                history: [0.; 384],
                previous_reduction: 0.,
            })),
            profile,
            rate,
            queue: VecDeque::new(),
            pushed: 0,
            spent: Vec::new(),
            failed: None,
        }
    }

    /// Move a CELT stream's analysis to a thread of its own, which analyses
    /// each frame while the one before it is coded. Return whether the
    /// stream has one: not in another mode, not with packets waiting, and
    /// not when no thread can be started. The packets are the same.
    pub(super) fn with_helper(&mut self) -> bool {
        let Mode::Celt(celt) = &mut self.mode else {
            return false;
        };
        if celt.helper.is_some() {
            return true;
        }
        if self.pushed != 0 {
            return false;
        }
        let (Some(head), Some((front, works))) = (self.head.take(), celt.here.take()) else {
            unreachable!("a stream without a helper holds its own analysis")
        };
        match Helper::start((head, front, works), celt.tail.rest.go()) {
            Ok(helper) => {
                celt.helper = Some(helper);
                true
            }
            Err((head, front, works)) => {
                self.head = Some(head);
                celt.here = Some((front, works));
                false
            }
        }
    }

    /// Queue one packet's input. [Self::take] codes the packets in order.
    pub(super) fn push(&mut self, pcm: &[f32], prepared: Option<&crate::Prepared>) {
        self.decide(pcm);
        let mut buffer = self.spent.pop().unwrap_or_default();
        buffer.clear();
        buffer.extend_from_slice(pcm);
        let input = Input {
            pcm: buffer,
            prepared: prepared.copied(),
        };
        self.pushed += 1;
        let helper = match &self.mode {
            Mode::Celt(celt) => celt.helper.as_ref(),
            _ => None,
        };
        match helper {
            Some(helper) => helper.send(ToFront::Packet(input)),
            None => self.queue.push_back(input),
        }
    }

    /// Code the oldest packet pushed into `out`: its length and final range.
    pub(super) fn take(&mut self, out: &mut [u8]) -> Result<(usize, u32), Error> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.pushed == 0 {
            return Err(Error::InvalidFrame);
        }
        self.pushed -= 1;
        if let Some(input) = self.queue.pop_front() {
            let result = self.packet(&input.pcm, input.prepared.as_ref(), out);
            self.spent.push(input.pcm);
            return result;
        }
        let Mode::Celt(celt) = &mut self.mode else {
            unreachable!("only a helper's stream keeps its packets elsewhere")
        };
        let helper = celt.helper.as_mut().expect("a helper has the packet");
        loop {
            let Fronted {
                plan,
                index,
                mut work,
                spent,
            } = helper.recv();
            self.spent.extend(spent);
            let result = celt
                .tail
                .frame(index, &mut work, |go| helper.send(ToFront::Go(go)));
            helper.send(ToFront::Back(work));
            if let Err(error) = result {
                self.failed = Some(error);
                return Err(error);
            }
            if index + 1 == plan.count {
                return Ok(celt.tail.close(&plan, out));
            }
        }
    }

    /// Only the very first packet can settle an undecided mode.
    fn decide(&mut self, pcm: &[f32]) {
        if matches!(self.mode, Mode::Undecided) {
            self.mode = if first_stereo_threshold(pcm) == 10_000 {
                Mode::Silk(Box::new(crate::silk::State::new(false)))
            } else {
                Mode::celt(self.profile, self.rate)
            };
        }
    }

    /// Code one packet whole, after any that are waiting.
    pub(super) fn packet(
        &mut self,
        pcm: &[f32],
        prepared: Option<&crate::Prepared>,
        out: &mut [u8],
    ) -> Result<(usize, u32), Error> {
        self.decide(pcm);
        let Some(head) = self.head.as_mut() else {
            self.push(pcm, prepared);
            return self.take(out);
        };
        match &mut self.mode {
            Mode::Undecided => unreachable!(),
            Mode::Silk(silk) => {
                let info = head.listen(pcm, prepared);
                let mut filtered = [0.; 960];
                let dst = &mut filtered[..pcm.len()];
                if self.profile.channels() == 1 {
                    reject_dc::<1>(pcm, dst, &mut head.dc);
                } else {
                    reject_dc::<2>(pcm, dst, &mut head.dc);
                }
                silk.packet(
                    pcm,
                    dst,
                    self.rate,
                    info.valid.then_some(info.activity_probability),
                    out,
                )
            }
            Mode::Celt(celt) => {
                let (front, [work, _]) = celt.here.as_mut().expect("its analysis is here");
                let mut plan = head.open(pcm, prepared);
                for index in 0..plan.count {
                    let go = celt.tail.rest.go();
                    head.frame(front, pcm, &mut plan, index, go, work);
                    celt.tail.frame(index, work, |_| {})?;
                }
                Ok(celt.tail.close(&plan, out))
            }
        }
    }
}

/// How long a thread looks for the other's hand-over before it sleeps. A
/// frame's analysis or coding takes tens of microseconds, and waking a
/// sleeping thread costs about as much.
const LOOK: Duration = Duration::from_micros(60);

/// Receive, looking for a while before sleeping.
fn receive<T>(from: &mpsc::Receiver<T>) -> Result<T, mpsc::RecvError> {
    let start = Instant::now();
    loop {
        for _ in 0..32 {
            match from.try_recv() {
                Ok(message) => return Ok(message),
                Err(mpsc::TryRecvError::Disconnected) => return Err(mpsc::RecvError),
                Err(mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
            }
        }
        if start.elapsed() >= LOOK {
            return from.recv();
        }
    }
}

/// What a helper is sent.
enum ToFront {
    /// The next packet's input.
    Packet(Input),
    /// The frame last handed over has got as far as its bands.
    Go(Go),
    /// A frame coded: its buffers, for another.
    Back(Box<Work>),
}

/// A frame analysed, with what its packet's frames share.
struct Fronted {
    plan: Plan,
    index: usize,
    work: Box<Work>,
    /// The packet's input buffer, after its last frame.
    spent: Option<Vec<f32>>,
}

/// A thread analysing a stream's frames, each as soon as the coding of the
/// frame before it allows.
struct Helper {
    to: Option<mpsc::Sender<ToFront>>,
    from: mpsc::Receiver<Fronted>,
    thread: Option<JoinHandle<()>>,
}

type Parts = (Box<Head>, Box<Front>, [Box<Work>; 2]);

impl Helper {
    fn start(parts: Parts, go: Go) -> Result<Self, Parts> {
        let (to, inbox) = mpsc::channel();
        let (outbox, from) = mpsc::channel();
        // The thread is given its parts once it exists, so that one that
        // cannot be started leaves them here.
        let (give, given) = mpsc::channel::<Parts>();
        let spawned = std::thread::Builder::new()
            .name("opus-analysis".into())
            .spawn(move || {
                if let Ok(parts) = given.recv() {
                    analyse(parts, go, inbox, outbox);
                }
            });
        match spawned {
            Ok(thread) => {
                // A thread that is gone already is found out where its
                // first frame is waited for.
                let _ = give.send(parts);
                Ok(Self {
                    to: Some(to),
                    from,
                    thread: Some(thread),
                })
            }
            Err(_) => Err(parts),
        }
    }

    fn send(&self, message: ToFront) {
        // A helper that is gone is found out where its frame is waited for.
        let _ = self.to.as_ref().expect("open until dropped").send(message);
    }

    fn recv(&mut self) -> Fronted {
        match receive(&self.from) {
            Ok(fronted) => fronted,
            // Its thread ended before its work did, which only a panic does.
            Err(_) => match self.thread.take().map(JoinHandle::join) {
                Some(Err(panic)) => std::panic::resume_unwind(panic),
                _ => panic!("an analysis thread ended before its work did"),
            },
        }
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        drop(self.to.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A helper's thread: each packet opened as it arrives, each frame analysed
/// once the frame before it says go and a buffer is free.
fn analyse(
    (mut head, mut front, works): Parts,
    go: Go,
    inbox: mpsc::Receiver<ToFront>,
    outbox: mpsc::Sender<Fronted>,
) {
    let mut packets = VecDeque::new();
    let mut go = Some(go);
    let mut works = Vec::from(works);
    // Take messages until there is what `$ready` looks for, or the stream
    // is dropped.
    macro_rules! wait {
        ($ready:expr) => {
            loop {
                if let Some(found) = $ready {
                    break found;
                }
                match receive(&inbox) {
                    Ok(ToFront::Packet(input)) => packets.push_back(input),
                    Ok(ToFront::Go(next)) => go = Some(next),
                    Ok(ToFront::Back(work)) => works.push(work),
                    Err(_) => return,
                }
            }
        };
    }
    loop {
        let Input { pcm, prepared } = wait!(packets.pop_front());
        let mut plan = head.open(&pcm, prepared.as_ref());
        let mut pcm = Some(pcm);
        for index in 0..plan.count {
            let go = wait!(go.take());
            let mut work = wait!(works.pop());
            let input = pcm.as_deref().expect("kept until the last frame");
            head.frame(&mut front, input, &mut plan, index, go, &mut work);
            let spent = if index + 1 == plan.count {
                pcm.take()
            } else {
                None
            };
            let fronted = Fronted {
                plan,
                index,
                work,
                spent,
            };
            if outbox.send(fronted).is_err() {
                return;
            }
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", not(feature = "scalar"))))]
use crate::pvq::search;
#[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
use x86::search;
