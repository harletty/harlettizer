//! What advanced spectral extension (A-SPX) sends: TS 103 190-1 §4.2.12, and
//! the subband groups and borders it is about, §5.7.6.3.
//!
//! Above a crossover nothing of the spectrum is coded. A decoder copies subbands
//! from under it, and brings them to the energies that each frame states: signal
//! envelopes, over groups of time slots and of subbands, with a noise floor
//! beside them, how much is taken off the tones that are copied, and where a
//! tone is added.
//!
//! What is written is a part of what there is: docs/ac4-notes.md says which and
//! why. The two signals of a pair are coded apart, in steps of 1.5 dB, by the
//! finer of the two templates; no spectrum is interleaved, and companding is
//! off.

use crate::aspx_tables::*;
use crate::huffman::Codeword;
use hz_core::bits::BitWriter;

/// `num_aspx_timeslots`: a frame has 16 A-SPX time slots of two QMF slots each
/// (pseudocode 75a, table 192). All times here are in these.
pub const SLOTS: usize = 16;
/// `num_ts_in_ats`.
pub const QMF_SLOTS: usize = 2;
/// How far past the end of a frame its interval can go: `aspx_var_bord_right`.
pub const MOST_PAST: usize = 3;

/// The most signal envelopes, table 128, and noise envelopes.
pub const MOST_ENVELOPES: usize = 5;
pub const MOST_FLOORS: usize = 2;
/// The most subband groups of an envelope and of a floor, §5.7.6.3.1.
pub const MOST_GROUPS: usize = 22;
pub const MOST_NOISE_GROUPS: usize = 5;

/// The largest scale factors, what the codebooks of a first value end at. A
/// signal's is `64·2^(q/2)`, a floor's `2^(6 − q)`.
pub const MOST_LEVEL: i8 = ASPX_HCB_ENV_LEVEL_15_F0.len() as i8 - 1;
pub const MOST_FLOOR: i8 = ASPX_HCB_NOISE_LEVEL_F0.len() as i8 - 1;

/// `sbg_template_highres`, §5.7.6.3.1.1.
const TEMPLATE: [u8; 23] = [
    18, 19, 20, 21, 22, 23, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 47, 50, 53, 56, 59, 62,
];

/// Where a stream stops coding the spectrum, and how finely it states what is
/// above: `aspx_config()` and `aspx_xover_subband_offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// `aspx_start_freq`, `aspx_stop_freq` and the offset.
    start: u8,
    stop: u8,
    offset: u8,
    /// `aspx_noise_sbg`: noise groups an octave.
    noise: u8,
}

impl Config {
    /// The subbands a crossover can be at: 18 to 40 and up to 56 by the steps
    /// of the template, so that two groups are left over it at least.
    pub fn crossovers() -> impl Iterator<Item = u8> {
        TEMPLATE[..TEMPLATE.len() - 2].iter().copied()
    }

    /// With the spectrum coded up to the start of a subband and extended to that
    /// of subband 62, 23.25 kHz. None if no group starts there.
    pub fn from(crossover: u8) -> Option<Self> {
        let place = Self::crossovers().position(|subband| subband == crossover)? as u8;
        let start = (place / 2).min(7);
        Some(Self {
            start,
            stop: 0,
            offset: place - 2 * start,
            noise: 2,
        })
    }

    /// `aspx_config()`.
    pub fn write(&self, out: &mut BitWriter) {
        out.put(1, 0); // aspx_quant_mode_env: 1.5 dB
        out.put(3, self.start.into()); // aspx_start_freq
        out.put(2, self.stop.into()); // aspx_stop_freq
        out.put(1, 1); // aspx_master_freq_scale: the high-resolution template
        out.put(1, 0); // aspx_interpolation
        out.put(1, 0); // aspx_preflat
        out.put(1, 1); // aspx_limiter
        out.put(2, self.noise.into()); // aspx_noise_sbg
        out.put(1, 1); // aspx_num_env_bits_fixfix: two bits, up to four envelopes
        out.put(2, 0); // aspx_freq_res_mode: aspx_freq_res says it
    }
}

/// The bits of [`Config::write`].
pub const CONFIG_BITS: usize = 15;

/// Consecutive subbands that are copied, `sbg_patch_start_sb` and
/// `sbg_patch_num_sb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Patch {
    pub from: usize,
    pub count: usize,
}

/// The borders of the subband groups of a stream, each table with the end of its
/// last group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Groups {
    /// `sbg_sig_highres`, `sbg_sig_lowres` and `sbg_noise`.
    high: Vec<usize>,
    low: Vec<usize>,
    noise: Vec<usize>,
    /// `sbg_lim`.
    limiter: Vec<usize>,
    patches: Vec<Patch>,
}

impl Groups {
    pub fn new(config: Config) -> Self {
        let template = TEMPLATE.map(usize::from);
        // Pseudocode 67.
        let first = 2 * usize::from(config.start);
        let count = 22 - 2 * usize::from(config.start) - 2 * usize::from(config.stop);
        let master = &template[first..=first + count];
        // Pseudocodes 68 and 69: groups two by two, the first alone if they are
        // odd.
        let high = master[usize::from(config.offset)..].to_vec();
        let odd = (high.len() - 1) % 2;
        let low: Vec<usize> = std::iter::once(high[0])
            .chain(high[2 - odd..].iter().step_by(2).copied())
            .collect();
        // Pseudocode 70.
        let (crossover, end) = (high[0], high[high.len() - 1]);
        let octaves = (end as f64 / crossover as f64).log2();
        let floors = ((f64::from(config.noise) * octaves + 0.5).floor() as usize).max(1);
        let mut noise = vec![low[0]];
        let mut at = 0;
        for left in (1..=floors).rev() {
            at += (low.len() - 1 - at) / left;
            noise.push(low[at]);
        }
        debug_assert!(floors <= MOST_NOISE_GROUPS);
        let patches = patches(master, crossover, end);
        Self {
            limiter: limiter(&low, &patches),
            patches,
            high,
            low,
            noise,
        }
    }

    /// `sbx`, the first subband that is not coded.
    pub fn crossover(&self) -> usize {
        self.high[0]
    }

    /// The subband after the last that is made.
    pub fn end(&self) -> usize {
        self.high[self.high.len() - 1]
    }

    /// The borders of the groups of an envelope.
    pub fn signal(&self, high: bool) -> &[usize] {
        if high { &self.high } else { &self.low }
    }

    pub fn noise(&self) -> &[usize] {
        &self.noise
    }

    pub(crate) fn limiter(&self) -> &[usize] {
        &self.limiter
    }

    /// The subbands that are made, and what each is copied from.
    pub(crate) fn sources(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let from = self.patches.iter();
        let from = from.flat_map(|patch| patch.from..patch.from + patch.count);
        (self.crossover()..).zip(from)
    }

    /// The noise group that a subband is in.
    pub(crate) fn noise_group(&self, subband: usize) -> usize {
        let holds = self.noise[1..].iter().position(|&end| subband < end);
        holds.unwrap_or(self.noise.len() - 2)
    }

    /// The subband that a tone in a finer group is made in: pseudocode 92.
    pub(crate) fn tone(&self, group: usize) -> usize {
        (self.high[group] + self.high[group + 1]) / 2
    }

    /// The number of groups between borders.
    pub fn count(borders: &[usize]) -> usize {
        borders.len() - 1
    }

    /// The group of an envelope that a group of the one before it, of the other
    /// or the same resolution, is what a difference in time is taken from:
    /// pseudocode 80.
    fn before(&self, group: usize, high: bool, high_before: bool) -> usize {
        match (high, high_before) {
            (false, true) => {
                let start = self.low[group];
                self.high.iter().position(|&border| border == start)
            }
            (true, false) => {
                let start = self.high[group];
                self.low.iter().rposition(|&border| border <= start)
            }
            _ => Some(group),
        }
        .expect("each low group starts where a high one does")
    }
}

/// Pseudocode 71 at 48 kHz.
fn patches(master: &[usize], crossover: usize, end: usize) -> Vec<Patch> {
    const GOAL: usize = 43;
    const SOURCE_LOW: usize = 4;
    let first = master[0];
    let last = master.len() - 1;
    let mut group = match GOAL < end {
        true => master
            .iter()
            .position(|&border| border >= GOAL)
            .unwrap_or(last),
        false => last,
    };
    let (mut from, mut upper) = (first, crossover);
    let mut patches: Vec<Patch> = Vec::new();
    loop {
        // The highest border that the subbands under the first reach.
        let odd = |border: usize| (border + first) % 2;
        let reached = master[..=group]
            .iter()
            .rposition(|&border| border + odd(border) + SOURCE_LOW <= first + from);
        let border = master[reached.unwrap_or(0)];
        let count = border.saturating_sub(upper);
        if count > 0 {
            patches.push(Patch {
                from: first - odd(border) - count,
                count,
            });
            (upper, from) = (border, border);
        } else {
            from = crossover;
        }
        if master[group] - border < 3 {
            group = last;
        }
        if border == end {
            break;
        }
    }
    if patches.len() > 1 && patches[patches.len() - 1].count < 3 {
        patches.pop();
    }
    patches
}

/// Pseudocode 72: two groups an octave or so, none over a border of patches.
fn limiter(low: &[usize], patches: &[Patch]) -> Vec<usize> {
    let mut border = low[0];
    let mut between = vec![border];
    for patch in patches {
        border += patch.count;
        between.push(border);
    }
    let mut borders = low.to_vec();
    borders.extend(&between[1..patches.len()]);
    borders.sort_unstable();
    let mut at = 1;
    while at < borders.len() {
        let octaves = (borders[at] as f64 / borders[at - 1] as f64).log2();
        let kept = |border: usize| between.contains(&border);
        if octaves >= 0.245 {
            at += 1;
        } else if borders[at] == borders[at - 1] || !kept(borders[at]) {
            borders.remove(at);
        } else if kept(borders[at - 1]) {
            at += 1;
        } else {
            borders.remove(at - 1);
        }
    }
    borders
}

/// The time borders of an interval: `aspx_framing()`, pseudocode 76.
///
/// It starts where the one before ends, and that is at the end of a frame or up
/// to [`MOST_PAST`] slots later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Framing {
    borders: [u8; MOST_ENVELOPES + 1],
    envelopes: u8,
    /// How many of the borders inside are told from the start; the others are
    /// from the end.
    left: u8,
    class: Class,
}

/// `aspx_int_class`: whether an interval starts and ends with its frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    FixFix,
    FixVar,
    VarFix,
    VarVar,
}

impl Framing {
    /// One envelope of a whole frame.
    pub const WHOLE: Self = Self {
        borders: [0, SLOTS as u8, 0, 0, 0, 0],
        envelopes: 1,
        left: 0,
        class: Class::FixFix,
    };

    /// 1, 2 or 4 envelopes as long as one another, over a whole frame. Panics at
    /// any other number: 8 could be told, and table 128 prohibits it.
    pub fn even(envelopes: usize) -> Self {
        assert!(matches!(envelopes, 1 | 2 | 4), "{envelopes} even envelopes");
        let border = |n: usize| {
            if n <= envelopes {
                n * SLOTS / envelopes
            } else {
                0
            }
        };
        Self {
            borders: std::array::from_fn(|n| border(n) as u8),
            envelopes: envelopes as u8,
            left: 0,
            class: Class::FixFix,
        }
    }

    /// Envelopes between any borders: the first `left` inside are told from the
    /// start, and the others from the end. `open` is whether the frame before
    /// left where this one starts to be told, and `opens` whether this one does.
    /// None if that cannot be said, table 53: each from the start or the end or
    /// the next border is 2, 4, 6 or 8 slots away, three at most from either.
    ///
    /// An end with the frame can be told only by [`Self::even`] where the start
    /// is one too, and then nothing else can be said of it.
    ///
    /// A border that may be past its frame may also be with it. §5.7.6.3.3.1 has
    /// encoders move it by more than a QMF slot, but the field has a 0 like any
    /// other, pseudocode 76 adds it as one, and streams have it: a quarter of
    /// such ends in the test signals of the Online Delivery Kit 1.6 are at 0.
    pub fn uneven(borders: &[usize], left: usize, open: bool, opens: bool) -> Option<Self> {
        let envelopes = borders.len().checked_sub(1)?;
        let right = envelopes.checked_sub(1 + left)?;
        let class = match (open, opens) {
            (false, false) => return None,
            (false, true) => Class::FixVar,
            (true, false) => Class::VarFix,
            (true, true) => Class::VarVar,
        };
        let told = |pair: &[usize]| matches!(pair[1] - pair[0], 2 | 4 | 6 | 8);
        let past = |border: usize| border <= MOST_PAST;
        let sound = (1..=MOST_ENVELOPES).contains(&envelopes)
            && past(borders[0])
            && (open || borders[0] == 0)
            && borders[envelopes].checked_sub(SLOTS).is_some_and(past)
            && (opens || borders[envelopes] == SLOTS)
            && (open || left == 0)
            && (opens || right == 0)
            && left <= 3
            && right <= 3
            && borders.windows(2).all(|pair| pair[0] < pair[1])
            && borders[..=left].windows(2).all(told)
            && borders[left + 1..].windows(2).all(told);
        sound.then(|| Self {
            borders: std::array::from_fn(|n| borders.get(n).copied().unwrap_or(0) as u8),
            envelopes: envelopes as u8,
            left: left as u8,
            class,
        })
    }

    pub fn envelopes(&self) -> usize {
        self.envelopes.into()
    }

    /// The slots of an envelope.
    pub fn envelope(&self, index: usize) -> std::ops::Range<usize> {
        self.borders[index].into()..self.borders[index + 1].into()
    }

    /// `aspx_num_noise`.
    pub fn floors(&self) -> usize {
        self.envelopes().min(2)
    }

    /// The first envelope of the second noise floor: table 193 without a
    /// pointer, and the middle of table 194.
    pub fn middle(&self) -> usize {
        match self.class {
            Class::VarFix => 1,
            Class::FixFix => self.envelopes().div_ceil(2),
            Class::FixVar | Class::VarVar => self.envelopes() - 1,
        }
    }

    /// The slots of a noise floor.
    pub fn floor(&self, index: usize) -> std::ops::Range<usize> {
        let end = self.envelopes();
        let (from, to) = match (self.floors(), index) {
            (1, _) => (0, end),
            (_, 0) => (0, self.middle()),
            _ => (self.middle(), end),
        };
        self.borders[from].into()..self.borders[to].into()
    }

    /// The noise floor that an envelope has.
    pub(crate) fn floor_of(&self, envelope: usize) -> usize {
        (self.floors() == 2 && envelope >= self.middle()).into()
    }

    /// The slots of all of it.
    pub fn span(&self) -> std::ops::Range<usize> {
        self.borders[0].into()..self.borders[self.envelopes()].into()
    }

    /// Whether the next interval has to say where it starts from: whether this
    /// one may end past its frame, though by nothing.
    pub fn opens(&self) -> bool {
        matches!(self.class, Class::FixVar | Class::VarVar)
    }

    /// Whether an interval that is told as differences from one with the framing
    /// `before` can have this one: it starts where that ends, and says so if that
    /// left it to be told.
    fn follows(&self, before: &Self) -> bool {
        let open = matches!(self.class, Class::VarFix | Class::VarVar);
        open == before.opens() && self.span().start + SLOTS == before.span().end
    }

    /// Whether all envelopes are as long, and of the first one's resolution.
    pub(crate) fn is_even(&self) -> bool {
        self.class == Class::FixFix
    }

    /// `aspx_framing()`, `high` saying of each envelope whether its groups are
    /// the finer ones. All of even envelopes are as the first.
    fn write(&self, high: impl Fn(usize) -> bool, independent: bool, out: &mut BitWriter) {
        let borders = &self.borders[..=self.envelopes()];
        let (left, right) = (
            self.left.into(),
            self.envelopes() - 1 - usize::from(self.left),
        );
        let tell = |pair: &[u8], out: &mut BitWriter| {
            out.put(2, u32::from(pair[1] - pair[0]) / 2 - 1); // aspx_rel_bord_*
        };
        let from_start = |out: &mut BitWriter| {
            if independent {
                out.put(2, borders[0].into()); // aspx_var_bord_left
            }
            out.put(2, left as u32); // aspx_num_rel_left
            borders[..=left].windows(2).for_each(|pair| tell(pair, out));
        };
        let from_end = |out: &mut BitWriter| {
            let past = borders[borders.len() - 1] - SLOTS as u8;
            out.put(2, past.into()); // aspx_var_bord_right
            out.put(2, right as u32); // aspx_num_rel_right
            let told = borders[left + 1..].windows(2).rev();
            told.for_each(|pair| tell(pair, out));
        };
        match self.class {
            Class::FixFix => {
                out.put(1, 0b0);
                out.put(2, self.envelopes.ilog2()); // tmp_num_env
                out.put_bit(high(0)); // aspx_freq_res
                return;
            }
            Class::FixVar => {
                out.put(2, 0b10);
                from_end(out);
            }
            Class::VarFix => {
                out.put(3, 0b110);
                from_start(out);
            }
            Class::VarVar => {
                out.put(3, 0b111);
                from_start(out);
                from_end(out);
            }
        }
        // aspx_tsg_ptr is one less than what is sent: −1, no envelope is marked.
        out.put(if self.envelopes <= 2 { 2 } else { 3 }, 0);
        (0..self.envelopes()).for_each(|envelope| out.put_bit(high(envelope)));
    }
}

/// One signal envelope: `qscf_sig_sbg` of each of its groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Envelope {
    /// Whether its groups are the finer ones.
    pub high: bool,
    pub levels: [i8; MOST_GROUPS],
    /// Coded as differences from the envelope before, not from the group under
    /// each: [`Interval::settle`].
    in_time: bool,
}

/// One noise envelope: `qscf_noise_sbg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Floor {
    pub levels: [i8; MOST_NOISE_GROUPS],
    in_time: bool,
}

impl Envelope {
    pub fn new(high: bool, levels: [i8; MOST_GROUPS]) -> Self {
        Self {
            high,
            levels,
            in_time: false,
        }
    }
}

impl Floor {
    pub fn new(levels: [i8; MOST_NOISE_GROUPS]) -> Self {
        Self {
            levels,
            in_time: false,
        }
    }
}

/// What a frame says of one signal above the crossover: `aspx_data_1ch()`, or
/// its part of `aspx_data_2ch()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interval {
    framing: Framing,
    envelopes: [Envelope; MOST_ENVELOPES],
    floors: [Floor; MOST_FLOORS],
    /// `aspx_tna_mode` of each noise group, 0 to 3.
    pub whitening: [u8; MOST_NOISE_GROUPS],
    /// `aspx_add_harmonic`: a bit for each of the finer groups, the lowest first.
    pub tones: u32,
}

/// The codebooks of a kind of scale factors: of a first one, of differences
/// along frequency, and in time.
struct Books {
    first: &'static [Codeword],
    along: &'static [Codeword],
    in_time: &'static [Codeword],
}

const SIGNAL: Books = Books {
    first: &ASPX_HCB_ENV_LEVEL_15_F0,
    along: &ASPX_HCB_ENV_LEVEL_15_DF,
    in_time: &ASPX_HCB_ENV_LEVEL_15_DT,
};
const NOISE: Books = Books {
    first: &ASPX_HCB_NOISE_LEVEL_F0,
    along: &ASPX_HCB_NOISE_LEVEL_DF,
    in_time: &ASPX_HCB_NOISE_LEVEL_DT,
};

/// Where the word of a difference is: `cb_off` is the middle of its codebook.
fn place(book: &[Codeword], difference: i32) -> usize {
    (difference + (book.len() / 2) as i32) as usize
}

impl Books {
    /// The words of `aspx_huff_data()`. `before` gives what each is a
    /// difference in time from, if it is one.
    fn words(
        &self,
        levels: &[i8],
        before: Option<impl Fn(usize) -> i8>,
    ) -> impl Iterator<Item = Codeword> {
        levels.iter().enumerate().map(move |(group, &level)| {
            let from = |other: i8| i32::from(level) - i32::from(other);
            match &before {
                Some(before) => self.in_time[place(self.in_time, from(before(group)))],
                None if group == 0 => self.first[level as usize],
                None => self.along[place(self.along, from(levels[group - 1]))],
            }
        })
    }
}

impl Interval {
    /// `envelopes` and `floors` for as many as the framing has. Panics if there
    /// are not, or if even envelopes are not all of one resolution: only the
    /// first one's is told, table 53.
    pub fn new(framing: Framing, envelopes: &[Envelope], floors: &[Floor]) -> Self {
        assert_eq!(envelopes.len(), framing.envelopes());
        assert_eq!(floors.len(), framing.floors());
        assert!(
            !framing.is_even()
                || envelopes
                    .iter()
                    .all(|other| other.high == envelopes[0].high),
            "even envelopes of two resolutions"
        );
        let no_envelope = Envelope::new(false, [0; MOST_GROUPS]);
        let no_floor = Floor::new([0; MOST_NOISE_GROUPS]);
        Self {
            framing,
            envelopes: std::array::from_fn(|n| envelopes.get(n).copied().unwrap_or(no_envelope)),
            floors: std::array::from_fn(|n| floors.get(n).copied().unwrap_or(no_floor)),
            whitening: [0; MOST_NOISE_GROUPS],
            tones: 0,
        }
    }

    /// The least there can be: one envelope as quiet as it gets, without noise.
    pub fn silent(framing: Framing) -> Self {
        let envelope = Envelope::new(false, [0; MOST_GROUPS]);
        let floor = Floor::new([MOST_FLOOR; MOST_NOISE_GROUPS]);
        Self::new(
            framing,
            &[envelope; MOST_ENVELOPES][..framing.envelopes()],
            &[floor; MOST_FLOORS][..framing.floors()],
        )
    }

    pub fn framing(&self) -> &Framing {
        &self.framing
    }

    pub fn envelopes(&self) -> &[Envelope] {
        &self.envelopes[..self.framing.envelopes()]
    }

    pub fn floors(&self) -> &[Floor] {
        &self.floors[..self.framing.floors()]
    }

    /// Have each envelope and floor coded the way that takes fewer bits.
    /// `before` is the interval of the frame before, or none if this has to be
    /// read without it.
    pub fn settle(&mut self, before: Option<&Self>, groups: &Groups) {
        for index in 0..self.framing.envelopes() {
            let mut bits = [false, true].map(|in_time| {
                self.envelopes[index].in_time = in_time;
                self.signal_bits(index, before, groups)
            });
            // Nothing is there to be a difference from.
            if index == 0 && before.is_none() {
                bits[1] = usize::MAX;
            }
            self.envelopes[index].in_time = bits[1] < bits[0];
        }
        for index in 0..self.framing.floors() {
            let mut bits = [false, true].map(|in_time| {
                self.floors[index].in_time = in_time;
                self.noise_bits(index, before, groups)
            });
            if index == 0 && before.is_none() {
                bits[1] = usize::MAX;
            }
            self.floors[index].in_time = bits[1] < bits[0];
        }
    }

    /// The words of an envelope; if it has none before it, it is not in time.
    fn signal_words<'a>(
        &'a self,
        index: usize,
        before: Option<&'a Self>,
        groups: &'a Groups,
    ) -> impl Iterator<Item = Codeword> + 'a {
        let Envelope {
            high,
            ref levels,
            in_time,
        } = self.envelopes[index];
        let last = match index {
            0 => before.and_then(|before| before.envelopes().last()),
            _ => Some(&self.envelopes[index - 1]),
        };
        let from = last
            .filter(|_| in_time)
            .map(|last| move |group: usize| last.levels[groups.before(group, high, last.high)]);
        let count = Groups::count(groups.signal(high));
        SIGNAL.words(&levels[..count], from)
    }

    fn signal_bits(&self, index: usize, before: Option<&Self>, groups: &Groups) -> usize {
        let words = self.signal_words(index, before, groups);
        words.map(|(length, _)| usize::from(length)).sum()
    }

    fn noise_words<'a>(
        &'a self,
        index: usize,
        before: Option<&'a Self>,
        groups: &Groups,
    ) -> impl Iterator<Item = Codeword> + 'a {
        let Floor {
            ref levels,
            in_time,
        } = self.floors[index];
        let last = match index {
            0 => before.and_then(|before| before.floors().last()),
            _ => Some(&self.floors[index - 1]),
        };
        let from = last
            .filter(|_| in_time)
            .map(|last| move |group: usize| last.levels[group]);
        NOISE.words(&levels[..Groups::count(groups.noise())], from)
    }

    fn noise_bits(&self, index: usize, before: Option<&Self>, groups: &Groups) -> usize {
        let words = self.noise_words(index, before, groups);
        words.map(|(length, _)| usize::from(length)).sum()
    }

    fn write_framing(&self, independent: bool, out: &mut BitWriter) {
        let high = |envelope: usize| self.envelopes[envelope].high;
        self.framing.write(high, independent, out);
    }

    /// `aspx_delta_dir()`.
    fn write_directions(&self, out: &mut BitWriter) {
        let signal = self.envelopes().iter().map(|envelope| envelope.in_time);
        let noise = self.floors().iter().map(|floor| floor.in_time);
        signal.chain(noise).for_each(|in_time| out.put_bit(in_time));
    }

    fn write_whitening(&self, groups: &Groups, out: &mut BitWriter) {
        for mode in &self.whitening[..Groups::count(groups.noise())] {
            out.put(2, (*mode).into()); // aspx_tna_mode
        }
    }

    fn write_tones(&self, groups: &Groups, out: &mut BitWriter) {
        out.put_bit(self.tones != 0); // aspx_ah_present, _left or _right
        if self.tones != 0 {
            for group in 0..Groups::count(groups.signal(true)) {
                out.put_bit(self.tones >> group & 1 == 1); // aspx_add_harmonic
            }
        }
    }

    fn write_envelopes(&self, before: Option<&Self>, groups: &Groups, out: &mut BitWriter) {
        for index in 0..self.framing.envelopes() {
            for (length, word) in self.signal_words(index, before, groups) {
                out.put(length.into(), word);
            }
        }
    }

    fn write_floors(&self, before: Option<&Self>, groups: &Groups, out: &mut BitWriter) {
        for index in 0..self.framing.floors() {
            for (length, word) in self.noise_words(index, before, groups) {
                out.put(length.into(), word);
            }
        }
    }
}

/// What the frames before leave of a signal, if the one to write may refer to
/// it: `b_iframe` is that it may not.
pub(crate) type Told<'a> = (&'a Interval, Option<&'a Interval>);

/// `aspx_data_1ch()`, or `aspx_data_2ch()` with the two signals coded apart:
/// each settled ([`Interval::settle`]) after the one before it, and starting
/// where that ends. Panics if one does not, for a decoder takes its start from
/// there; or if one that has none before it here was settled after one.
pub(crate) fn write(config: Config, groups: &Groups, signals: &[Told], out: &mut BitWriter) {
    let independent = signals[0].1.is_none();
    debug_assert!(matches!(signals.len(), 1 | 2));
    debug_assert!(signals.iter().all(|told| told.1.is_none() == independent));
    for (signal, before) in signals {
        assert!(
            before.is_none_or(|before| signal.framing.follows(&before.framing)),
            "an interval that does not start where the one before ends"
        );
        let in_time = signal.envelopes[0].in_time || signal.floors[0].in_time;
        assert!(
            before.is_some() || !in_time,
            "a difference from an interval that is not there"
        );
    }
    if independent {
        out.put(3, config.offset.into()); // aspx_xover_subband_offset
    }
    signals[0].0.write_framing(independent, out);
    if let Some((second, _)) = signals.get(1) {
        out.put(1, 0); // aspx_balance
        second.write_framing(independent, out);
    }
    signals.iter().for_each(|told| told.0.write_directions(out));
    // aspx_hfgen_iwc_1ch() or _2ch()
    let each = || signals.iter().map(|told| told.0);
    each().for_each(|signal| signal.write_whitening(groups, out));
    each().for_each(|signal| signal.write_tones(groups, out));
    out.put(1, 0); // aspx_fic_present
    out.put(1, 0); // aspx_tic_present
    for (signal, before) in signals {
        signal.write_envelopes(*before, groups, out);
    }
    for (signal, before) in signals {
        signal.write_floors(*before, groups, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Noise;
    use hz_core::bits_read::BitReader;

    fn groups(crossover: u8) -> Groups {
        Groups::new(Config::from(crossover).unwrap())
    }

    #[test]
    fn a_configuration_says_its_crossover() {
        for crossover in Config::crossovers() {
            let config = Config::from(crossover).unwrap();
            assert!(config.start < 8 && config.stop < 4 && config.offset < 8);
            let groups = Groups::new(config);
            assert_eq!(groups.crossover(), usize::from(crossover));
            assert_eq!(groups.end(), 62);
            let mut out = BitWriter::new();
            config.write(&mut out);
            assert_eq!(out.bit_position(), CONFIG_BITS);
        }
        assert_eq!(Config::from(25), None);
        assert_eq!(Config::from(62), None);
    }

    /// What holds of the groups whatever the crossover is: §5.7.6.3.1.
    #[test]
    fn the_groups_go_from_the_crossover_to_the_end() {
        for crossover in Config::crossovers() {
            let groups = groups(crossover);
            let (high, low, noise) = (&groups.high, &groups.low, &groups.noise);
            for borders in [high, low, noise, &groups.limiter] {
                assert!(borders.windows(2).all(|pair| pair[0] < pair[1]));
                assert_eq!(borders[0], usize::from(crossover));
                assert_eq!(borders[borders.len() - 1], 62);
            }
            assert!(low.iter().all(|border| high.contains(border)));
            assert!(noise.iter().all(|border| low.contains(border)));
            assert!(Groups::count(high) <= MOST_GROUPS);
            assert!(Groups::count(noise) <= MOST_NOISE_GROUPS);
            assert_eq!(Groups::count(low), Groups::count(high).div_ceil(2));
            // Every subband is made, from one that is coded.
            assert!(groups.patches.len() <= 5);
            let sources: Vec<_> = groups.sources().collect();
            assert_eq!(sources.len(), 62 - usize::from(crossover), "{crossover}");
            assert!(sources.iter().all(|&(_, from)| from < crossover.into()));
        }
    }

    /// Worked out by hand from pseudocodes 67 to 72.
    #[test]
    fn the_groups_of_a_crossover_at_12_khz() {
        let groups = groups(32);
        let high = [32, 34, 36, 38, 40, 42, 44, 47, 50, 53, 56, 59, 62];
        assert_eq!(groups.high, high);
        assert_eq!(groups.low, [32, 36, 40, 44, 50, 56, 62]);
        // 2·log2(62/32) = 1.9: two of them.
        assert_eq!(groups.noise, [32, 44, 62]);
        let patches: Vec<_> = groups.patches.iter().map(|p| (p.from, p.count)).collect();
        assert_eq!(patches.iter().map(|p| p.1).sum::<usize>(), 30);
        assert_eq!(patches[0], (20, 12));
        assert_eq!(groups.limiter[..2], [32, 44]);
    }

    fn word(book: &[Codeword], bits: &mut BitReader) -> usize {
        let (mut length, mut word) = (0, 0);
        loop {
            word = word << 1 | bits.get(1).unwrap();
            length += 1;
            let found = book.iter().position(|&code| code == (length, word));
            if let Some(found) = found {
                return found;
            }
            assert!(length < 32, "no word");
        }
    }

    fn read_framing(
        bits: &mut BitReader,
        independent: bool,
        before: Option<Framing>,
    ) -> (Framing, Vec<bool>) {
        let mut get = |count| bits.get(count).unwrap() as usize;
        let class = match get(1) {
            0 => Class::FixFix,
            _ => match get(1) {
                0 => Class::FixVar,
                _ => [Class::VarFix, Class::VarVar][get(1)],
            },
        };
        if class == Class::FixFix {
            let envelopes = 1 << get(2);
            let high = get(1) == 1;
            return (Framing::even(envelopes), vec![high; envelopes]);
        }
        let mut start = vec![0];
        if matches!(class, Class::VarFix | Class::VarVar) {
            start[0] = match (independent, before) {
                (false, Some(before)) => before.span().end - SLOTS,
                _ => get(2),
            };
            for _ in 0..get(2) {
                start.push(start[start.len() - 1] + 2 * get(2) + 2);
            }
        }
        let mut end = vec![SLOTS];
        if matches!(class, Class::FixVar | Class::VarVar) {
            end[0] += get(2);
            for _ in 0..get(2) {
                end.push(end[end.len() - 1] - 2 * get(2) - 2);
            }
        }
        let left = start.len() - 1;
        start.extend(end.iter().rev());
        let envelopes = start.len() - 1;
        assert_eq!(
            get(if envelopes <= 2 { 2 } else { 3 }),
            0,
            "no envelope is marked"
        );
        let high = (0..envelopes).map(|_| get(1) == 1).collect();
        let (open, opens) = match class {
            Class::FixVar => (false, true),
            Class::VarFix => (true, false),
            _ => (true, true),
        };
        let framing = Framing::uneven(&start, left, open, opens).unwrap();
        (framing, high)
    }

    /// Read what a frame says as the syntax of §4.2.12 has it.
    fn read(
        bits: &mut BitReader,
        groups: &Groups,
        config: Config,
        before: Option<&[Interval]>,
        signals: usize,
    ) -> Vec<Interval> {
        if before.is_none() {
            assert_eq!(bits.get(3).unwrap(), config.offset.into());
        }
        let mut framings = Vec::new();
        for signal in 0..signals {
            if signal == 1 {
                assert_eq!(bits.get(1).unwrap(), 0, "aspx_balance");
            }
            let last = before.map(|before| before[signal].framing);
            framings.push(read_framing(bits, before.is_none(), last));
        }
        let directions: Vec<(Vec<bool>, Vec<bool>)> = framings
            .iter()
            .map(|(framing, _)| {
                let mut some = |count| {
                    (0..count)
                        .map(|_| bits.get(1).unwrap() == 1)
                        .collect::<Vec<_>>()
                };
                (some(framing.envelopes()), some(framing.floors()))
            })
            .collect();
        let floors = Groups::count(&groups.noise);
        let whitening: Vec<[u8; MOST_NOISE_GROUPS]> = (0..signals)
            .map(|_| {
                let mut modes = [0; MOST_NOISE_GROUPS];
                for mode in &mut modes[..floors] {
                    *mode = bits.get(2).unwrap() as u8;
                }
                modes
            })
            .collect();
        let tones: Vec<u32> = (0..signals)
            .map(|_| match bits.get(1).unwrap() {
                0 => 0,
                _ => (0..Groups::count(&groups.high))
                    .fold(0, |all, group| all | bits.get(1).unwrap() << group),
            })
            .collect();
        assert_eq!(bits.get(2).unwrap(), 0, "nothing is interleaved");
        let mut envelopes: Vec<Vec<Envelope>> = Vec::new();
        for signal in 0..signals {
            let last = before.map(|before| *before[signal].envelopes().last().unwrap());
            let mut all: Vec<Envelope> = Vec::new();
            for (&high, &in_time) in framings[signal].1.iter().zip(&directions[signal].0) {
                let last = all.last().copied().or(last);
                let borders = groups.signal(high);
                let mut levels = [0i8; MOST_GROUPS];
                for group in 0..Groups::count(borders) {
                    levels[group] = if in_time {
                        // The group of the envelope before that has the first
                        // subband of this one.
                        let last = last.unwrap();
                        let ends = &groups.signal(last.high)[1..];
                        let from = ends.iter().position(|&end| borders[group] < end).unwrap();
                        let step = (word(&ASPX_HCB_ENV_LEVEL_15_DT, bits) as i32
                            - i32::from(MOST_LEVEL)) as i8;
                        last.levels[from] + step
                    } else if group == 0 {
                        word(&ASPX_HCB_ENV_LEVEL_15_F0, bits) as i8
                    } else {
                        let step = (word(&ASPX_HCB_ENV_LEVEL_15_DF, bits) as i32
                            - i32::from(MOST_LEVEL)) as i8;
                        levels[group - 1] + step
                    };
                }
                all.push(Envelope {
                    high,
                    levels,
                    in_time,
                });
            }
            envelopes.push(all);
        }
        let mut read = Vec::new();
        for signal in 0..signals {
            let last = before.map(|before| *before[signal].floors().last().unwrap());
            let mut all: Vec<Floor> = Vec::new();
            for &in_time in &directions[signal].1 {
                let last = all.last().copied().or(last);
                let mut levels = [0i8; MOST_NOISE_GROUPS];
                for group in 0..floors {
                    levels[group] = if in_time {
                        let step = word(&ASPX_HCB_NOISE_LEVEL_DT, bits) as i8 - MOST_FLOOR;
                        last.unwrap().levels[group] + step
                    } else if group == 0 {
                        word(&ASPX_HCB_NOISE_LEVEL_F0, bits) as i8
                    } else {
                        let step = word(&ASPX_HCB_NOISE_LEVEL_DF, bits) as i8 - MOST_FLOOR;
                        levels[group - 1] + step
                    };
                }
                all.push(Floor { levels, in_time });
            }
            let mut interval = Interval::new(framings[signal].0, &envelopes[signal], &all);
            interval.whitening = whitening[signal];
            interval.tones = tones[signal];
            read.push(interval);
        }
        read
    }

    fn drawn(noise: &mut Noise, groups: &Groups, start: usize, open: bool) -> Interval {
        let mut below = |end: usize| ((noise.next() + 1.0) / 2.0 * end as f64) as usize % end;
        let framing = loop {
            let envelopes = 1 + below(MOST_ENVELOPES);
            let opens = below(2) == 0;
            if !open && !opens {
                break Framing::even(1 << below(3));
            }
            let mut borders = vec![start, SLOTS + usize::from(opens) * below(MOST_PAST + 1)];
            borders.extend((1..envelopes).map(|_| below(SLOTS + MOST_PAST)));
            borders.sort_unstable();
            let framing = Framing::uneven(&borders, below(envelopes.min(4)), open, opens);
            match framing {
                Some(framing) if borders[0] == start => break framing,
                _ => {}
            }
        };
        let first = below(2) == 0;
        let envelopes: Vec<Envelope> = (0..framing.envelopes())
            .map(|_| {
                let high = if framing.is_even() {
                    first
                } else {
                    below(2) == 0
                };
                let count = Groups::count(groups.signal(high));
                let mut levels = [0; MOST_GROUPS];
                levels[..count].fill_with(|| below(1 + MOST_LEVEL as usize) as i8);
                Envelope::new(high, levels)
            })
            .collect();
        let count = Groups::count(&groups.noise);
        let floors: Vec<Floor> = (0..framing.floors())
            .map(|_| {
                let mut levels = [0; MOST_NOISE_GROUPS];
                levels[..count].fill_with(|| below(1 + MOST_FLOOR as usize) as i8);
                Floor::new(levels)
            })
            .collect();
        let mut interval = Interval::new(framing, &envelopes, &floors);
        interval.whitening[..count].fill_with(|| below(4) as u8);
        interval.tones = below(2) as u32 * below(1 << Groups::count(&groups.high)) as u32;
        interval
    }

    #[test]
    fn what_is_written_is_read_back() {
        let mut noise = Noise::new(11);
        for crossover in Config::crossovers() {
            let config = Config::from(crossover).unwrap();
            let groups = Groups::new(config);
            for signals in [1, 2] {
                let mut before: Option<Vec<Interval>> = None;
                for _ in 0..40 {
                    let now: Vec<Interval> = (0..signals)
                        .map(|signal| {
                            let last = before.as_ref().map(|before| &before[signal]);
                            let start = last.map_or(0, |last| last.framing.span().end - SLOTS);
                            let open = last.is_some_and(|last| last.framing.opens());
                            let mut now = drawn(&mut noise, &groups, start, open);
                            now.settle(last, &groups);
                            now
                        })
                        .collect();
                    let told: Vec<Told> = (0..signals)
                        .map(|signal| (&now[signal], before.as_ref().map(|all| &all[signal])))
                        .collect();
                    let mut out = BitWriter::new();
                    write(config, &groups, &told, &mut out);
                    let bits = out.bit_position();
                    out.align_to(8);
                    let bytes = out.finish();
                    let mut reader = BitReader::new(&bytes);
                    let back = read(&mut reader, &groups, config, before.as_deref(), signals);
                    assert_eq!(reader.bit_position(), bits);
                    assert_eq!(back, now);
                    before = Some(now);
                }
            }
        }
    }

    #[test]
    fn framings_that_cannot_be_told_are_none() {
        let uneven = Framing::uneven;
        // From one end of the frame to the other there are only even envelopes.
        assert_eq!(uneven(&[0, 4, 16], 1, false, false), None);
        // An odd step is told of one envelope only.
        assert!(uneven(&[0, 5, 9, 17], 0, false, true).is_some());
        assert_eq!(uneven(&[0, 5, 10, 17], 0, false, true), None);
        assert!(uneven(&[1, 5, 16], 1, true, false).is_some());
        assert_eq!(uneven(&[1, 5, 17], 1, true, false), None);
        assert_eq!(uneven(&[4, 16], 0, true, false), None);
        assert_eq!(uneven(&[0, 20], 0, false, true), None);
        // Six envelopes, and one that ends before it starts.
        assert_eq!(uneven(&[0, 2, 4, 6, 12, 14, 16], 3, true, true), None);
        assert_eq!(uneven(&[0, 6, 4, 16], 1, true, true), None);
    }

    /// The start of a frame, or its end, told as a border that may be elsewhere.
    #[test]
    fn a_border_that_may_be_moved_may_stay() {
        assert!(Framing::uneven(&[0, 12, 16], 0, false, true).is_some());
        assert!(Framing::uneven(&[0, 4, 16], 1, true, false).is_some());
        assert!(Framing::uneven(&[0, 4, 12, 16], 1, true, true).is_some());
    }

    /// Whether something panics.
    fn refused(what: impl FnOnce() + std::panic::UnwindSafe) -> bool {
        std::panic::catch_unwind(what).is_err()
    }

    #[test]
    fn even_envelopes_are_of_one_resolution() {
        let of = |framing: Framing, high: [bool; 2]| {
            let envelopes = high.map(|high| Envelope::new(high, [0; MOST_GROUPS]));
            let floors = [Floor::new([0; MOST_NOISE_GROUPS]); 2];
            refused(move || drop(Interval::new(framing, &envelopes, &floors)))
        };
        let uneven = Framing::uneven(&[0, 12, 16], 0, false, true).unwrap();
        for one in [false, true] {
            assert!(!of(Framing::even(2), [one, one]));
            assert!(of(Framing::even(2), [one, !one]));
            // Each of these says its own.
            assert!(!of(uneven, [one, !one]));
        }
    }

    #[test]
    fn even_envelopes_are_one_or_two_or_four() {
        for envelopes in 0..=9 {
            let sound = matches!(envelopes, 1 | 2 | 4);
            assert_eq!(
                refused(|| _ = Framing::even(envelopes)),
                !sound,
                "{envelopes}"
            );
        }
    }

    /// Coded in time after an interval, and written as if there were none.
    #[test]
    fn an_independent_interval_has_no_difference_in_time() {
        let config = Config::from(32).unwrap();
        let groups = Groups::new(config);
        let before = Interval::silent(Framing::WHOLE);
        for (envelope, floor) in [(false, false), (true, false), (false, true)] {
            let mut one = before.clone();
            one.envelopes[0].in_time = envelope;
            one.floors[0].in_time = floor;
            let refused = |before: Option<&Interval>| {
                refused(|| write(config, &groups, &[(&one, before)], &mut BitWriter::new()))
            };
            assert!(!refused(Some(&before)));
            assert_eq!(refused(None), envelope || floor);
        }
    }

    #[test]
    fn an_interval_starts_where_the_one_before_ends() {
        let config = Config::from(32).unwrap();
        let groups = Groups::new(config);
        let uneven =
            |borders: &[usize], open, opens| Framing::uneven(borders, 0, open, opens).unwrap();
        let past = uneven(&[0, 19], false, true);
        let with = uneven(&[0, 16], false, true);
        let late = |start: usize| uneven(&[start, 16], true, false);
        // A signal of one frame and the next, by itself and as the second of two.
        let sound = (Framing::WHOLE, Framing::WHOLE);
        let of = |before: Framing, now: Framing| {
            [vec![(before, now)], vec![sound, (before, now)]].map(|signals| {
                let of = |framing| {
                    let mut interval = Interval::silent(framing);
                    interval.settle(None, &groups);
                    interval
                };
                let all: Vec<_> = signals.iter().map(|two| (of(two.0), of(two.1))).collect();
                let told: Vec<Told> = all.iter().map(|two| (&two.1, Some(&two.0))).collect();
                let (told, groups) = (&told, &groups);
                refused(move || write(config, groups, told, &mut BitWriter::new()))
            })
        };
        assert_eq!(of(past, late(3)), [false; 2]);
        assert_eq!(of(with, late(0)), [false; 2]);
        assert_eq!(of(late(3), Framing::even(2)), [false; 2]);
        // Elsewhere, and where the class says that it is not told, or is.
        assert_eq!(of(past, late(1)), [true; 2]);
        assert_eq!(of(past, Framing::WHOLE), [true; 2]);
        assert_eq!(of(with, Framing::WHOLE), [true; 2]);
        assert_eq!(of(Framing::WHOLE, late(0)), [true; 2]);
    }

    #[test]
    fn two_floors_part_where_table_193_says() {
        let middle = |borders: &[usize], left, open, opens| {
            Framing::uneven(borders, left, open, opens)
                .unwrap()
                .middle()
        };
        assert_eq!(Framing::even(4).middle(), 2);
        assert_eq!(Framing::even(4).floor(1), 8..16);
        assert_eq!(middle(&[0, 8, 12, 18], 0, false, true), 2);
        assert_eq!(middle(&[1, 5, 9, 16], 2, true, false), 1);
        assert_eq!(middle(&[1, 5, 9, 16], 2, true, true), 2);
    }

    /// The signal that says nothing takes next to no bits after the first time.
    #[test]
    fn differences_are_taken_where_they_are_shorter() {
        let groups = groups(32);
        let mut flat = Interval::silent(Framing::WHOLE);
        flat.settle(None, &groups);
        assert!(!flat.envelopes[0].in_time && !flat.floors[0].in_time);
        let mut steep = Interval::new(
            Framing::WHOLE,
            &[Envelope::new(
                true,
                std::array::from_fn(|n| 60 - 2 * n as i8),
            )],
            &flat.floors[..1],
        );
        let before = steep.clone();
        steep.settle(Some(&before), &groups);
        assert!(steep.envelopes[0].in_time);
    }
}
