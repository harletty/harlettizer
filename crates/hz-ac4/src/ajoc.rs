//! Advanced joint object coding: `ajoc()`, TS 103 190-2 §6.2.5.

use crate::huffman::{self, Codeword};
use crate::tables::{
    AJOC_HCB_DRY_COARSE_DF, AJOC_HCB_DRY_COARSE_DT, AJOC_HCB_DRY_COARSE_F0, AJOC_HCB_DRY_FINE_DF,
    AJOC_HCB_DRY_FINE_DT, AJOC_HCB_DRY_FINE_F0, AJOC_HCB_WET_COARSE_DF, AJOC_HCB_WET_COARSE_DT,
    AJOC_HCB_WET_COARSE_F0, AJOC_HCB_WET_FINE_DF, AJOC_HCB_WET_FINE_DT, AJOC_HCB_WET_FINE_F0,
};
use hz_core::bits::{BitCounter, BitSink, BitWriter};

/// The parameter bands of every matrix that is not a routing, the third most
/// of the eight numbers there are (table 78).
pub const BANDS: usize = 12;

/// The first subband of each parameter band, and the end: table 28.
pub const BAND_STARTS: [usize; BANDS + 1] = [0, 1, 2, 3, 4, 6, 8, 11, 14, 18, 23, 35, 64];

/// QMF time slots in a frame.
pub const SLOTS: usize = 32;

/// The most decorrelators that are written. `ajoc_num_decorr` goes to 7, but
/// there are three different ones, and the rest are those again.
pub const MAX_DECORRELATORS: usize = 3;

/// When the gains of a frame are reached, one data point for all its objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    /// `ajoc_start_pos`: the last slot that has the gains of before, below
    /// [`SLOTS`].
    pub start: usize,
    /// `ajoc_ramp_len`: slots from there to the first that has the new ones, 1
    /// to 64. The point of the next frame ends a ramp that is not done by then.
    pub length: usize,
}

impl Point {
    /// Over the whole frame.
    pub const RAMP: Self = Self {
        start: 0,
        length: SLOTS,
    };

    pub(crate) fn can_be_written(self) -> bool {
        self.start < SLOTS && (1..=64).contains(&self.length)
    }

    /// How much of the way from the old gains to the new ones a slot is:
    /// pseudocode 17, read as docs/ac4-notes.md says.
    pub fn reached(self, slot: usize) -> f64 {
        (slot.saturating_sub(self.start) as f64 / self.length as f64).min(1.0)
    }
}

/// `ajoc_quant_select`, table 79: the step between two gains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantiser {
    Fine,
    Coarse,
}

impl Quantiser {
    /// Table 29 and the one before it.
    pub fn step(self) -> f64 {
        match self {
            Self::Fine => 205.0 / 2048.0,
            Self::Coarse => 205.0 / 1024.0,
        }
    }

    /// The largest value of a dry gain, either way.
    pub fn largest(self) -> i8 {
        self.dry().largest()
    }

    /// How the gains of a signal are written.
    pub(crate) fn dry(self) -> Steps {
        Steps {
            quantiser: self,
            wet: false,
        }
    }

    /// How those of a decorrelator are.
    pub(crate) fn wet(self) -> Steps {
        Steps {
            quantiser: self,
            wet: true,
        }
    }
}

/// How a row is written: its steps are the object's, its range and its codebooks
/// those of a signal or of a decorrelator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Steps {
    quantiser: Quantiser,
    wet: bool,
}

impl Steps {
    pub fn step(self) -> f64 {
        self.quantiser.step()
    }

    /// The largest value, and the index of a gain of nothing: half of
    /// `nquant` (pseudocode 16).
    pub fn largest(self) -> i8 {
        match (self.quantiser, self.wet) {
            (Quantiser::Fine, false) => 50,
            (Quantiser::Coarse, false) => 25,
            (Quantiser::Fine, true) => 20,
            (Quantiser::Coarse, true) => 10,
        }
    }

    /// For the first band, for the difference from the band below, and for the
    /// one from the frame before.
    fn books(self) -> [&'static [Codeword]; 3] {
        match (self.quantiser, self.wet) {
            (Quantiser::Fine, false) => [
                &AJOC_HCB_DRY_FINE_F0,
                &AJOC_HCB_DRY_FINE_DF,
                &AJOC_HCB_DRY_FINE_DT,
            ],
            (Quantiser::Coarse, false) => [
                &AJOC_HCB_DRY_COARSE_F0,
                &AJOC_HCB_DRY_COARSE_DF,
                &AJOC_HCB_DRY_COARSE_DT,
            ],
            (Quantiser::Fine, true) => [
                &AJOC_HCB_WET_FINE_F0,
                &AJOC_HCB_WET_FINE_DF,
                &AJOC_HCB_WET_FINE_DT,
            ],
            (Quantiser::Coarse, true) => [
                &AJOC_HCB_WET_COARSE_F0,
                &AJOC_HCB_WET_COARSE_DF,
                &AJOC_HCB_WET_COARSE_DT,
            ],
        }
    }

    fn first(self, value: i8) -> &'static Codeword {
        &self.books()[0][usize::from((value + self.largest()) as u8)]
    }

    /// Differences between bands wrap: pseudocode 16 takes them modulo
    /// `nquant`.
    fn above(self, below: i8, value: i8) -> &'static Codeword {
        let count = 2 * i16::from(self.largest()) + 1;
        let index = (i16::from(value) - i16::from(below)).rem_euclid(count);
        &self.books()[1][index as usize]
    }

    fn later(self, before: i8, value: i8) -> &'static Codeword {
        let index = i16::from(value) - i16::from(before) + 2 * i16::from(self.largest());
        &self.books()[2][index as usize]
    }

    /// Bits of the value of the first band.
    pub fn first_bits(self, value: i8) -> u8 {
        self.first(value).0
    }

    /// Bits of a value above another in the same row.
    pub fn above_bits(self, below: i8, value: i8) -> u8 {
        self.above(below, value).0
    }

    /// Bits of a value where the frame before had another.
    pub fn later_bits(self, before: i8, value: i8) -> u8 {
        self.later(before, value).0
    }

    /// What a row adds to a frame, against one of this quantiser before if there
    /// is one.
    pub fn taken(self, before: Option<&Values>, values: &Values) -> Taken {
        let alone = self.row_bits(None, values);
        let later = before.map_or(alone, |before| self.row_bits(Some(before), values));
        Taken {
            alone,
            mixed: 1 + later.min(alone),
        }
    }

    /// Bits of a row, in time if there is one before.
    pub fn row_bits(self, before: Option<&Values>, values: &Values) -> usize {
        let [first, above, later] = self.books();
        let largest = i16::from(self.largest());
        let bits = |word: &Codeword| usize::from(word.0);
        if let Some(before) = before {
            let both = values.iter().zip(before);
            let by = both.map(|(&value, &before)| i16::from(value) - i16::from(before));
            return by.map(|by| bits(&later[(by + 2 * largest) as usize])).sum();
        }
        let above = values.windows(2).map(|pair| {
            let by = i16::from(pair[1]) - i16::from(pair[0]);
            let wrapped = by + i16::from(by < 0) * (2 * largest + 1);
            bits(&above[wrapped as usize])
        });
        bits(&first[(i16::from(values[0]) + largest) as usize]) + above.sum::<usize>()
    }
}

/// Something for each value, or for how far one is over another: no two are farther
/// from one another than a byte says.
#[derive(Clone, Debug)]
struct ByValue<T>([T; 256]);

impl<T: Copy> ByValue<T> {
    fn of(&self, value: i8, less: i8) -> T {
        self.0[usize::from(value.wrapping_sub(less) as u8)]
    }
}

/// What the values of a row cost at a price of a bit.
#[derive(Clone, Debug)]
pub(crate) struct Priced {
    pub steps: Steps,
    /// Of a value of the first band, of one by how far it is over that of the band
    /// below, and by how far over that of the frame before.
    first: ByValue<f64>,
    above: ByValue<f64>,
    later: ByValue<f64>,
    /// The fewest bits of a row that is not nothing in every band, and of one in time
    /// after nothing.
    least: [usize; 2],
}

impl Priced {
    pub fn new(steps: Steps, price: f64) -> Self {
        let none = || ByValue([0.0; 256]);
        let (mut first, mut above, mut later) = (none(), none(), none());
        let largest = steps.largest();
        for value in -largest..=largest {
            let at = usize::from(value as u8);
            first.0[at] = price * f64::from(steps.first_bits(value));
        }
        for by in -2 * largest..=2 * largest {
            // Of two values that are as far apart, of all there are.
            let less = -by / 2;
            let at = usize::from(by as u8);
            above.0[at] = price * f64::from(steps.above_bits(less, less + by));
            later.0[at] = price * f64::from(steps.later_bits(less, less + by));
        }
        let values = || (-largest..=largest).filter(|&value| value != 0);
        let least = |bits: &dyn Fn(i8) -> u8| values().map(bits).min().map_or(0, usize::from);
        // From nothing to something once, at the start or later, and a bit for each of
        // the other bands. The first is one of those where it is nothing.
        let later_on = least(&|value| steps.above_bits(0, value));
        let least = [
            least(&|value| steps.first_bits(value)).min(later_on),
            least(&|value| steps.later_bits(0, value)),
        ];
        Self {
            steps,
            first,
            above,
            later,
            least: least.map(|bits| bits + BANDS - 1),
        }
    }

    /// The fewest bits that any row takes but one of nothing. No codeword has less
    /// than one.
    pub fn least_bits(&self, before: Option<&Values>) -> usize {
        match before {
            None => self.least[0],
            Some(before) if *before == [0; BANDS] => self.least[1],
            Some(_) => BANDS,
        }
    }

    pub fn first(&self, value: i8) -> f64 {
        self.first.of(value, 0)
    }

    pub fn above(&self, below: i8, value: i8) -> f64 {
        self.above.of(value, below)
    }

    pub fn later(&self, before: i8, value: i8) -> f64 {
        self.later.of(value, before)
    }
}

/// The gains of one signal, or of one decorrelator, in one object, in steps, band
/// by band.
pub type Values = [i8; BANDS];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub values: Values,
    /// Coded as differences from the frame before: `diff_type`.
    pub in_time: bool,
}

/// How one object is made of the signals, and of what is decorrelated from them.
///
/// Its rows are counted from those of the signals on to those of the
/// decorrelators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectRows {
    pub quantiser: Quantiser,
    /// For each input of A-JOC; none where it has no part.
    pub rows: Vec<Option<Row>>,
    /// The same for each decorrelator.
    pub wet: Vec<Option<Row>>,
}

impl ObjectRows {
    pub fn silent(signals: usize, quantiser: Quantiser) -> Self {
        Self {
            quantiser,
            rows: vec![None; signals],
            wet: Vec::new(),
        }
    }

    /// How many rows there can be.
    pub(crate) fn count(&self) -> usize {
        self.rows.len() + self.wet.len()
    }

    pub(crate) fn all(&self) -> impl Iterator<Item = &Option<Row>> {
        self.rows.iter().chain(&self.wet)
    }

    pub(crate) fn all_mut(&mut self) -> impl Iterator<Item = &mut Option<Row>> {
        self.rows.iter_mut().chain(&mut self.wet)
    }

    pub(crate) fn row(&self, row: usize) -> Option<Row> {
        let signals = self.rows.len();
        match row < signals {
            true => self.rows[row],
            false => self.wet[row - signals],
        }
    }

    pub(crate) fn row_mut(&mut self, row: usize) -> &mut Option<Row> {
        let signals = self.rows.len();
        match row < signals {
            true => &mut self.rows[row],
            false => &mut self.wet[row - signals],
        }
    }

    /// Whether nothing is written of it.
    pub(crate) fn is_silent(&self) -> bool {
        self.all().all(Option::is_none)
    }

    /// Have each row coded the way that takes the fewest bits, and say what they
    /// add to those of the frame.
    pub(crate) fn code(&mut self, before: Option<&Self>) -> Taken {
        let quantiser = self.quantiser;
        let signals = self.rows.len();
        let before = before.filter(|before| before.quantiser == quantiser);
        let mut all = Taken::default();
        for (index, row) in self.all_mut().enumerate() {
            let Some(row) = row else { continue };
            let steps = match index < signals {
                true => quantiser.dry(),
                false => quantiser.wet(),
            };
            let before = before.map(|before| before.values(index));
            let taken = steps.taken(before.as_ref(), &row.values);
            row.in_time = taken.mixed <= taken.alone;
            all = all.with(Taken::default(), taken);
        }
        all
    }

    /// Have a row as it is in another, or all if there is no such row.
    pub(crate) fn take(&mut self, other: &Self, row: usize) {
        match row < self.count() {
            true => {
                self.quantiser = other.quantiser;
                *self.row_mut(row) = other.row(row);
            }
            false => self.copy(other),
        }
    }

    /// Make no sound, as [`Self::silent`].
    pub(crate) fn silence(&mut self) {
        self.quantiser = Quantiser::Fine;
        self.clear();
    }

    /// Have no row.
    pub(crate) fn clear(&mut self) {
        self.all_mut().for_each(|row| *row = None);
    }

    /// Be another of as many signals and decorrelators, in the room there is.
    pub(crate) fn copy(&mut self, other: &Self) {
        self.quantiser = other.quantiser;
        self.rows.copy_from_slice(&other.rows);
        self.wet.copy_from_slice(&other.wet);
    }

    /// The values of a row, of a signal or after those of a decorrelator.
    pub fn values(&self, row: usize) -> Values {
        self.row(row).map_or([0; BANDS], |row| row.values)
    }

    /// The gain of a row in a band.
    pub fn gain(&self, row: usize, band: usize) -> f64 {
        f64::from(self.values(row)[band]) * self.quantiser.step()
    }
}

/// The matrices of a frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrices {
    pub point: Point,
    /// `ajoc_decorr_enable` of each decorrelator. No row is written for one that
    /// is not. As many as every [`ObjectRows::wet`] has.
    pub enabled: Vec<bool>,
    pub objects: Vec<ObjectRows>,
}

/// The bits of an `ajoc()`, by how its rows are coded.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Taken {
    /// None in time.
    pub alone: usize,
    /// Each the way that takes the fewest, and says which.
    pub mixed: usize,
}

impl Taken {
    pub fn least(self) -> usize {
        self.alone.min(self.mixed)
    }

    /// With a part that takes other bits than it had.
    pub fn with(self, had: Self, has: Self) -> Self {
        Self {
            alone: self.alone - had.alone + has.alone,
            mixed: self.mixed - had.mixed + has.mixed,
        }
    }
}

impl Matrices {
    /// What a decoder starts from, and what makes nothing of any downmix.
    /// Without decorrelators.
    pub fn silent(signals: usize, objects: usize) -> Self {
        Self {
            point: Point::RAMP,
            enabled: Vec::new(),
            objects: vec![ObjectRows::silent(signals, Quantiser::Fine); objects],
        }
    }

    /// With so many decorrelators, none of them enabled nor in any object.
    ///
    /// # Panics
    /// If there are more than [`MAX_DECORRELATORS`].
    pub fn with_decorrelators(mut self, count: usize) -> Self {
        assert!(count <= MAX_DECORRELATORS, "{count} decorrelators");
        self.enabled = vec![false; count];
        for object in &mut self.objects {
            object.wet = vec![None; count];
        }
        self
    }

    /// The bits of the `ajoc()` of [`Self::silent`] matrices once all of so many
    /// decorrelators are enabled, a flag less in each object for each that is
    /// not. A row takes more than its codewords: `diff_type`, where any is coded
    /// in time.
    pub fn header_bits(signals: usize, objects: usize, decorrelators: usize) -> usize {
        let object = 1 + 3 + 1 + 1 + signals + decorrelators;
        3 + decorrelators + 2 + 5 + 6 + 1 + objects * object
    }

    /// The bits of the `ajoc()` that [`Self::write`] writes.
    ///
    /// # Panics
    /// As that does.
    pub fn bits(&self, before: Option<&Self>) -> usize {
        let mut out = BitCounter::new();
        self.write(before, &mut out);
        out.bits()
    }

    pub(crate) fn rows(&self) -> impl Iterator<Item = &Row> {
        self.objects.iter().flat_map(ObjectRows::all).flatten()
    }

    /// Have each row coded the way that takes the fewest bits in all: one in
    /// time has every other say that it is not.
    pub(crate) fn code(&mut self, before: Option<&Self>) -> Taken {
        let signals = self.objects.first().map_or(0, |object| object.rows.len());
        let off = self.enabled.iter().filter(|&&on| !on).count();
        let header = Self::header_bits(signals, self.objects.len(), self.enabled.len())
            - off * self.objects.len();
        let mut all = Taken {
            alone: header,
            mixed: header,
        };
        for (o, object) in self.objects.iter_mut().enumerate() {
            let taken = object.code(before.map(|before| &before.objects[o]));
            all = all.with(Taken::default(), taken);
        }
        if all.alone <= all.mixed {
            let rows = self.objects.iter_mut().flat_map(ObjectRows::all_mut);
            rows.flatten().for_each(|row| row.in_time = false);
        }
        all
    }

    /// `ajoc()`. The matrices of the frame before are needed for the rows coded
    /// in time; there are none in an independent frame.
    ///
    /// Every object is present. One that makes no sound has no row, which costs
    /// a few bits more than `ajoc_object_present` 0 but says that its gains are
    /// nothing, where the text leaves open whether an absent one holds them.
    ///
    /// # Panics
    /// If a gain or the point is not one that can be written, if the objects have
    /// not all as many rows, or the matrices before are of other signals or
    /// objects, if a row is coded in time against none, or against one of the other
    /// quantiser, or if there is one of a decorrelator that is not enabled. Nor can
    /// there be other decorrelators than in the frame before, or one off that was
    /// on: decoders do not agree on what those play (docs/ac4-notes.md). Of an
    /// independent frame, which is not told what was before, that is for the caller
    /// to see to.
    pub(crate) fn write(&self, before: Option<&Self>, out: &mut impl BitSink) {
        let Point { start, length } = self.point;
        assert!(self.point.can_be_written(), "{start}, {length}");
        let decorrelators = self.enabled.len();
        assert!(decorrelators <= MAX_DECORRELATORS, "{decorrelators}");
        let signals = self.objects.first().map_or(0, |object| object.rows.len());
        let rows = |of: &Self| of.objects.iter().all(|object| object.rows.len() == signals);
        assert!(rows(self), "a row for each of {signals} signals");
        if let Some(before) = before {
            assert!(rows(before), "other signals");
            assert_eq!(before.objects.len(), self.objects.len(), "other objects");
            assert_eq!(before.enabled.len(), decorrelators, "other decorrelators");
            let mut both = before.enabled.iter().zip(&self.enabled);
            assert!(both.all(|(was, is)| *is || !was), "one that was on is off");
        }
        out.put(3, decorrelators as u32); // ajoc_num_decorr
        // ajoc_ctrl_info()
        for &enabled in &self.enabled {
            out.put_bit(enabled); // ajoc_decorr_enable
        }
        for _ in &self.objects {
            out.put(1, 1); // ajoc_object_present
        }
        out.put(2, 1); // ajoc_num_dpoints
        out.put(5, start as u32); // ajoc_start_pos
        out.put(6, length as u32 - 1); // ajoc_ramp_len_minus1
        for object in &self.objects {
            out.put(3, 2); // ajoc_num_bands_code: twelve, table 78
            out.put_bit(object.quantiser == Quantiser::Coarse); // ajoc_quant_select
            out.put(1, 1); // ajoc_sparse_select
            for row in &object.rows {
                out.put_bit(row.is_some()); // ajoc_mix_mtx_dry_present
            }
            assert_eq!(object.wet.len(), decorrelators, "decorrelators");
            for (row, &enabled) in object.wet.iter().zip(&self.enabled) {
                assert!(enabled || row.is_none(), "not enabled");
                if enabled {
                    out.put_bit(row.is_some()); // ajoc_mix_mtx_wet_present
                }
            }
        }
        // ajoc_data()
        let in_time = self.rows().any(|row| row.in_time);
        out.put_bit(!in_time); // ajoc_b_nodt
        for (o, object) in self.objects.iter().enumerate() {
            let quantiser = object.quantiser;
            let mut put = |&(length, word): &Codeword| out.put(length.into(), word);
            for (index, row) in object.all().enumerate() {
                let steps = match index < object.rows.len() {
                    true => quantiser.dry(),
                    false => quantiser.wet(),
                };
                let Some(Row {
                    values,
                    in_time: row,
                }) = row
                else {
                    continue;
                };
                let largest = steps.largest();
                let written = -largest..=largest;
                assert!(values.iter().all(|v| written.contains(v)), "{values:?}");
                if in_time {
                    put(&(1, u32::from(*row))); // diff_type
                }
                if *row {
                    let before = &before.expect("a frame before").objects[o];
                    assert_eq!(before.quantiser, quantiser, "coded in time");
                    for (before, &value) in before.values(index).iter().zip(values) {
                        put(steps.later(*before, value));
                    }
                } else {
                    put(steps.first(values[0]));
                    for pair in values.windows(2) {
                        put(steps.above(pair[0], pair[1]));
                    }
                }
            }
        }
    }
}

/// The coarse dry value nearest 1: 1.0009766, or +0.0085 dB (table 29). No
/// value of either quantiser is 1.
const UNITY: usize = 30;

/// Write the matrices that make each object one downmix signal at unity gain:
/// `sources[o]` is the A-JOC input that is object `o`.
///
/// Every frame has the same bits, coded without reference to another: one data
/// point with the shortest ramp, one parameter band, no decorrelator. The
/// target never changes, so the ramp changes nothing after the first frame,
/// where it goes from nothing. Pseudocode 17 read to the letter takes one step
/// too many, which no decoder does: docs/ac4-notes.md.
///
/// The inputs are in the order of pseudocode 14a, which is not that of the
/// signals in `var_channel_element()` when there are more than three.
pub(crate) fn write_routing(inputs: usize, sources: &[usize], out: &mut BitWriter) {
    debug_assert!(sources.iter().all(|&source| source < inputs));
    out.put(3, 0); // ajoc_num_decorr
    // ajoc_ctrl_info()
    for _ in sources {
        out.put(1, 1); // ajoc_object_present
    }
    out.put(2, 1); // ajoc_num_dpoints
    out.put(5, 0); // ajoc_start_pos
    out.put(6, 0); // ajoc_ramp_len_minus1
    for &source in sources {
        out.put(3, 7); // ajoc_num_bands_code: one band, table 78
        out.put(1, 1); // ajoc_quant_select: coarse
        out.put(1, 1); // ajoc_sparse_select
        for input in 0..inputs {
            out.put_bit(input == source); // ajoc_mix_mtx_dry_present
        }
    }
    // ajoc_data()
    out.put(1, 1); // ajoc_b_nodt
    for _ in sources {
        huffman::put(&AJOC_HCB_DRY_COARSE_F0, UNITY, out);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::testing::Noise;

    /// What is written, read back as a decoder has to: bit by bit, from the
    /// syntax and nothing of the writer but its codebooks.
    struct Reader<'a> {
        bytes: &'a [u8],
        at: usize,
    }

    impl Reader<'_> {
        fn bits(&mut self, count: usize) -> u32 {
            (0..count).fold(0, |value, _| {
                let bit = self.bytes[self.at / 8] >> (7 - self.at % 8) & 1;
                self.at += 1;
                value << 1 | u32::from(bit)
            })
        }

        fn word(&mut self, book: &[Codeword]) -> i32 {
            let (mut length, mut read) = (0, 0);
            loop {
                read = read << 1 | self.bits(1);
                length += 1;
                let found = book
                    .iter()
                    .position(|&(l, word)| (l, word) == (length, read));
                if let Some(index) = found {
                    return index as i32;
                }
                assert!(length < 32, "no codeword");
            }
        }
    }

    /// The values a decoder has after these matrices, and the bits it read.
    fn read(bytes: &[u8], signals: usize, objects: usize, held: &Matrices) -> (Matrices, usize) {
        let mut input = Reader { bytes, at: 0 };
        let decorrelators = input.bits(3) as usize;
        let enabled: Vec<bool> = (0..decorrelators).map(|_| input.bits(1) == 1).collect();
        assert!((0..objects).all(|_| input.bits(1) == 1), "all present");
        assert_eq!(input.bits(2), 1, "a data point");
        let point = Point {
            start: input.bits(5) as usize,
            length: input.bits(6) as usize + 1,
        };
        let mut headers = Vec::new();
        for _ in 0..objects {
            assert_eq!(input.bits(3), 2, "twelve bands");
            let coarse = input.bits(1) == 1;
            assert_eq!(input.bits(1), 1, "sparse");
            let present: Vec<bool> = (0..signals).map(|_| input.bits(1) == 1).collect();
            let wet = enabled.iter().map(|&on| on && input.bits(1) == 1);
            headers.push((coarse, present.into_iter().chain(wet).collect::<Vec<_>>()));
        }
        let in_time = input.bits(1) == 0;
        let mut read = Matrices::silent(signals, objects).with_decorrelators(decorrelators);
        read.point = point;
        read.enabled = enabled;
        for (o, (coarse, present)) in headers.into_iter().enumerate() {
            let dry: (_, [&[Codeword]; 3]) = match coarse {
                true => (
                    25,
                    [
                        &AJOC_HCB_DRY_COARSE_F0,
                        &AJOC_HCB_DRY_COARSE_DF,
                        &AJOC_HCB_DRY_COARSE_DT,
                    ],
                ),
                false => (
                    50,
                    [
                        &AJOC_HCB_DRY_FINE_F0,
                        &AJOC_HCB_DRY_FINE_DF,
                        &AJOC_HCB_DRY_FINE_DT,
                    ],
                ),
            };
            let wet: (_, [&[Codeword]; 3]) = match coarse {
                true => (
                    10,
                    [
                        &AJOC_HCB_WET_COARSE_F0,
                        &AJOC_HCB_WET_COARSE_DF,
                        &AJOC_HCB_WET_COARSE_DT,
                    ],
                ),
                false => (
                    20,
                    [
                        &AJOC_HCB_WET_FINE_F0,
                        &AJOC_HCB_WET_FINE_DF,
                        &AJOC_HCB_WET_FINE_DT,
                    ],
                ),
            };
            let object = &mut read.objects[o];
            object.quantiser = [Quantiser::Fine, Quantiser::Coarse][usize::from(coarse)];
            for (index, _) in present.iter().enumerate().filter(|(_, present)| **present) {
                let (largest, books) = if index < signals { dry } else { wet };
                let row = in_time && input.bits(1) == 1;
                let mut values = [0i8; BANDS];
                for band in 0..BANDS {
                    let value = match (row, band) {
                        (true, _) => {
                            let before = held.objects[o].row(index);
                            let before = before.map_or(0, |row| row.values[band]);
                            i32::from(before) + input.word(books[2]) - 2 * largest
                        }
                        (false, 0) => input.word(books[0]) - largest,
                        (false, _) => {
                            let below = i32::from(values[band - 1]) + largest;
                            (below + input.word(books[1])) % (2 * largest + 1) - largest
                        }
                    };
                    assert!(value.abs() <= largest, "{value}");
                    values[band] = value as i8;
                }
                *object.row_mut(index) = Some(Row {
                    values,
                    in_time: row,
                });
            }
        }
        (read, input.at)
    }

    /// Hold what is written of some matrices to what is read of it.
    pub(crate) fn hold(matrices: &Matrices, before: Option<&Matrices>) {
        let (objects, signals) = (matrices.objects.len(), matrices.objects[0].rows.len());
        let mut out = BitWriter::new();
        matrices.write(before, &mut out);
        let bits = out.bit_position();
        assert_eq!(bits, matrices.bits(before));
        out.align_to(8);
        let decorrelators = matrices.enabled.len();
        let silent = Matrices::silent(signals, objects).with_decorrelators(decorrelators);
        let read = read(out.bytes(), signals, objects, before.unwrap_or(&silent));
        assert_eq!(read, (matrices.clone(), bits));
    }

    /// No row that is something takes fewer bits than are said to be the fewest, and one
    /// that is nothing up to a band and the same from there on takes as few.
    #[test]
    fn the_fewest_bits_of_a_row_are_those_of_one_that_changes_once() {
        for quantiser in [Quantiser::Fine, Quantiser::Coarse] {
            for steps in [quantiser.dry(), quantiser.wet()] {
                let priced = Priced::new(steps, 1.0);
                let largest = steps.largest();
                let values = || (-largest..=largest).filter(|&value| value != 0);
                let changes = (0..BANDS).flat_map(|from| {
                    values().map(move |value| {
                        std::array::from_fn(|band| if band < from { 0 } else { value })
                    })
                });
                let alone = (0..BANDS).flat_map(|only| {
                    values().map(move |value| {
                        std::array::from_fn(|band| if band == only { value } else { 0 })
                    })
                });
                let rows: Vec<Values> = changes.chain(alone).collect();
                let fewest = |before: Option<&Values>| {
                    let bits = rows.iter().map(|row| steps.row_bits(before, row));
                    bits.min().expect("some rows")
                };
                assert_eq!(priced.least_bits(None), fewest(None));
                let nothing = [0; BANDS];
                assert_eq!(priced.least_bits(Some(&nothing)), fewest(Some(&nothing)));
                for before in &rows {
                    assert!(priced.least_bits(Some(before)) <= fewest(Some(before)));
                }
            }
        }
    }

    /// Any gains, up to the largest either way, by both quantisers, and rows
    /// coded either way or not at all, of signals and of decorrelators.
    #[test]
    fn matrices_are_read_back() {
        let mut source = Noise::new(8);
        let mut below = |limit: usize| ((source.next() + 1.0) / 2.0 * limit as f64) as usize;
        let mut before: Option<Matrices> = None;
        for frame in 0..120 {
            let decorrelators = frame / 30;
            let mut matrices = Matrices::silent(7, 11).with_decorrelators(decorrelators);
            // One that is on stays on.
            let held = before.take().filter(|_| frame % 7 != 0 && frame % 30 != 0);
            for (d, on) in matrices.enabled.iter_mut().enumerate() {
                *on = below(4) == 0 || held.as_ref().is_some_and(|held| held.enabled[d]);
            }
            matrices.point = Point {
                start: below(32),
                length: 1 + below(64),
            };
            for (o, object) in matrices.objects.iter_mut().enumerate() {
                object.quantiser = [Quantiser::Fine, Quantiser::Coarse][below(2)];
                let quantiser = object.quantiser;
                let same = held
                    .as_ref()
                    .is_some_and(|held| held.objects[o].quantiser == object.quantiser);
                for (index, row) in object.all_mut().enumerate() {
                    let (steps, on) = match index.checked_sub(7) {
                        None => (quantiser.dry(), true),
                        Some(wet) => (quantiser.wet(), matrices.enabled[wet]),
                    };
                    let largest = steps.largest();
                    *row = (on && below(3) > 0).then(|| Row {
                        values: std::array::from_fn(|_| {
                            (below(2 * largest as usize + 1) as i8).wrapping_sub(largest)
                        }),
                        in_time: same && below(2) == 0,
                    });
                }
            }
            hold(&matrices, held.as_ref());
            // What is said to be the fewest bits is what is written.
            let taken = matrices.code(held.as_ref()).least();
            assert_eq!(taken, matrices.bits(held.as_ref()), "frame {frame}");
            before = Some(matrices);
        }
    }

    #[test]
    fn silent_matrices_are_a_header() {
        for (signals, objects) in [(1, 1), (5, 15), (9, 15)] {
            let silent = Matrices::silent(signals, objects);
            hold(&silent, None);
            let bits = Matrices::header_bits(signals, objects, 0);
            assert_eq!(silent.bits(None), bits);
            let mut silent = silent.with_decorrelators(3);
            hold(&silent, None);
            assert_eq!(silent.bits(None), bits + 3);
            silent.enabled.fill(true);
            hold(&silent, None);
            let bits = Matrices::header_bits(signals, objects, 3);
            assert_eq!(silent.bits(None), bits);
        }
    }

    /// Table 28 for twelve bands, table 79, and gains by them.
    #[test]
    fn bands_and_steps_are_those_of_the_tables() {
        let band = |subband| {
            BAND_STARTS
                .iter()
                .filter(|&&start| start <= subband)
                .count()
                - 1
        };
        let bands = [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 8, 9];
        assert_eq!(std::array::from_fn(band), bands);
        assert_eq!([22, 23, 34, 35, 63].map(band), [9, 10, 10, 11, 11]);
        let mut object = ObjectRows::silent(2, Quantiser::Fine);
        object.rows[1] = Some(Row {
            values: [10; BANDS],
            in_time: false,
        });
        assert_eq!(
            [0, 1].map(|signal| object.gain(signal, 3)),
            [0.0, 1.0009765625]
        );
        object.quantiser = Quantiser::Coarse;
        assert_eq!(object.gain(1, 3), 2.001953125);
    }

    /// What would be written as something else is refused.
    #[test]
    fn what_cannot_be_written_panics() {
        let row = |value, in_time| {
            Some(Row {
                values: [value; BANDS],
                in_time,
            })
        };
        let one = |quantiser, row| {
            let mut matrices = Matrices::silent(1, 1);
            matrices.objects[0].quantiser = quantiser;
            matrices.objects[0].rows[0] = row;
            matrices
        };
        let at = |start, length| Matrices {
            point: Point { start, length },
            ..Matrices::silent(1, 1)
        };
        let panics = |matrices: &Matrices, before: Option<&Matrices>| {
            std::panic::catch_unwind(|| matrices.bits(before)).is_err()
        };
        let (fine, coarse) = (Quantiser::Fine, Quantiser::Coarse);
        assert!(!panics(&at(31, 64), None));
        for matrices in [at(32, 1), at(0, 0), at(0, 65)] {
            assert!(panics(&matrices, None), "{:?}", matrices.point);
        }
        assert!(!panics(&one(coarse, row(-25, false)), None));
        assert!(panics(&one(coarse, row(26, false)), None));
        assert!(panics(&one(fine, row(-51, false)), None));
        let later = one(coarse, row(2, true));
        assert!(!panics(&later, Some(&one(coarse, None))));
        assert!(panics(&later, Some(&one(fine, None))));
        assert!(panics(&later, None));
        let wet = |value, enabled| {
            let mut matrices = Matrices::silent(1, 1).with_decorrelators(2);
            matrices.enabled[1] = enabled;
            matrices.objects[0].wet[1] = row(value, false);
            matrices
        };
        assert!(!panics(&wet(-20, true), None));
        assert!(panics(&wet(21, true), None));
        assert!(panics(&wet(1, false), None));
        // A row too few or too many in an object, of either kind.
        let whole = Matrices::silent(2, 2).with_decorrelators(1);
        assert!(!panics(&whole, Some(&whole)));
        for object in 0..2 {
            let mut uneven = [(); 4].map(|()| whole.clone());
            uneven[0].objects[object].rows.pop();
            uneven[1].objects[object].rows.push(None);
            uneven[2].objects[object].wet.pop();
            uneven[3].objects[object].wet.push(None);
            assert!(uneven.iter().all(|uneven| panics(uneven, None)), "{object}");
        }
        // The frame before had other signals or objects.
        for (signals, objects) in [(1, 2), (3, 2), (2, 1), (2, 3)] {
            let other = Matrices::silent(signals, objects).with_decorrelators(1);
            assert!(panics(&whole, Some(&other)), "{signals}, {objects}");
        }
    }

    #[test]
    fn a_ramp_is_reached_a_slot_after_the_frame() {
        assert_eq!(Point::RAMP.reached(0), 0.0);
        assert_eq!(Point::RAMP.reached(SLOTS / 2), 0.5);
        assert!(Point::RAMP.reached(SLOTS - 1) < 1.0);
        let step = Point {
            start: 4,
            length: 2,
        };
        assert_eq!([4, 5, 6, 31].map(|n| step.reached(n)), [0.0, 0.5, 1.0, 1.0]);
    }

    #[test]
    fn a_routing_is_one_flag_and_one_codeword_per_object() {
        let mut out = BitWriter::new();
        write_routing(3, &[2, 0], &mut out);
        let length = out.bit_position();
        out.align_to(8);
        let written: String = out.bytes().iter().map(|b| format!("{b:08b}")).collect();
        let expected = "000 11 01 00000 000000 111 1 1 001 111 1 1 100 1 1111 1111";
        let expected = expected.replace(' ', "");
        assert_eq!(written[..length], expected);
    }
}
