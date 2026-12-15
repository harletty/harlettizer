/* Adapted from opus1 0.3.0, src/analysis/tonality.rs.
Copyright 2026 restsend.com
Copyright 2026 gaojiangjie <gaojiangjie@live.com>

Copyright 2001-2023 Xiph.Org, Skype Limited, Octasic,
                    Jean-Marc Valin, Timothy B. Terriberry,
                    CSIRO, Gregory Maxwell, Mark Borgerding,
                    Erik de Castro Lopo, Mozilla, Amazon
Copyright 2013 Koen Vos
Copyright 2014-2020 Cisco Systems, Inc.
Copyright 2014-2015 Vidyo
Copyright 2017, 2021 Google Inc.
Copyright 2018 David Rowe
Copyright 2024 Arm Limited

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

- Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

- Neither the name of Internet Society, IETF or IETF Trust, nor the
names of specific contributors, may be used to endorse or promote
products derived from this software without specific prior written
permission.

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

use super::super::transform::{self, Complex as KissCpx};
use super::mlp::{self, LAYER0, LAYER1, LAYER2, MAX_NEURONS};
use super::tables::{ANALYSIS_WINDOW, DCT_TABLE, STD_FEATURE_BIAS, TBANDS};
use super::{AnalysisInfo, AnalysisPcm, LEAK_BANDS, is_digital_silence};

use crate::celt::mathops::{float2int, mac};

#[cfg(hz_avx512)]
#[path = "wide.rs"]
#[allow(unsafe_code)]
mod wide;

const STREAMS: usize = 7;

/// Shared 48 kHz tonality analysis for a 7.1.4 bed (five pairs, two singles).
/// Each lane keeps its own resampler, overlap and phase history.
pub struct BedAnalysis {
    #[cfg(hz_avx512)]
    state: Box<wide::History>,
    frame: usize,
}

/// The analysis for one substream of one IAMF unit.
#[derive(Clone, Copy, Default)]
pub struct Prepared {
    pub(crate) frame: usize,
    pub(crate) channels: usize,
    windows: [Window; 3],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Status {
    #[default]
    Partial,
    Silent,
    Invalid,
    Active,
}

#[derive(Clone, Copy, Default)]
struct Window {
    status: Status,
    hp: f32,
    stats: Stats,
}

impl BedAnalysis {
    /// Returns None when the build, CPU, OS or frame size lacks support.
    pub fn new(frame: usize) -> Option<Self> {
        #[cfg(hz_avx512)]
        if matches!(frame, 480 | 960 | 1920 | 2880) {
            return Some(Self {
                frame,
                state: Box::new(wide::History::new()?),
            });
        }
        let _ = frame;
        None
    }

    /// Analyse one unit in substream order. Each slice holds one complete
    /// interleaved Opus frame. Pass each result to [crate::Encoder::encode_prepared].
    pub fn analyse(&mut self, pcm: [&[f32]; STREAMS]) -> [Prepared; STREAMS] {
        #[cfg_attr(not(hz_avx512), allow(unused_mut))]
        let mut results = std::array::from_fn(|i| {
            let channels = if i < 5 { 2 } else { 1 };
            assert_eq!(pcm[i].len(), self.frame * channels);
            Prepared {
                frame: self.frame,
                channels,
                ..Default::default()
            }
        });
        #[cfg(hz_avx512)]
        self.state.run(pcm, &mut results, self.frame);
        results
    }
}

#[derive(Clone, Copy, Default)]
struct Stats {
    dc: f32,
    // Energy, tonal energy, noise and bandwidth energy. The last sum
    // scales after addition, the first scales each bin before addition.
    bands: [[f32; 4]; NB_TBANDS],
}
pub const NB_FRAMES: usize = 8;

pub const NB_TBANDS: usize = 18;

pub const ANALYSIS_BUF_SIZE: usize = 720;

pub const ANALYSIS_COUNT_MAX: i32 = 10000;

pub const DETECT_SIZE: usize = 100;

const TRANSITION_PENALTY: f32 = 10.0;

const NB_TONAL_SKIP_BANDS: usize = 9;

const LEAKAGE_OFFSET: f32 = 2.5;

const LEAKAGE_SLOPE: f32 = 2.0;

const SCALE_ENER: f32 = 1.0 / 32768.0 / 32768.0;

#[allow(clippy::approx_constant)]
const HALF_LOG2_E: f32 = 0.5 * 1.442695;

pub(super) const INV_TWO_PI: f32 = (0.5f64 / core::f64::consts::PI) as f32;

const PI4: f32 =
    (core::f64::consts::PI * core::f64::consts::PI * core::f64::consts::PI * core::f64::consts::PI)
        as f32;

pub(super) const TONALITY_SCALE: f32 = 40.0 * 16.0 * PI4;

pub(super) const N: usize = 480;

pub(super) const N2: usize = 240;

const MAX_DOWNMIX: usize = 960;

#[inline(always)]
fn min(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[allow(clippy::excessive_precision)]
pub(super) const ATAN_A: f32 = 0.43157974;
#[allow(clippy::excessive_precision)]
pub(super) const ATAN_B: f32 = 0.67848403;
#[allow(clippy::excessive_precision)]
pub(super) const ATAN_C: f32 = 0.08595542;

pub(super) const ATAN_E: f32 = core::f32::consts::PI / 2.0;

#[inline]
pub fn fast_atan2f(y: f32, x: f32) -> f32 {
    let x2 = x * x;
    let y2 = y * y;
    if x2 + y2 < 1e-18 {
        return 0.0;
    }
    let c1 = if y < 0.0 { -ATAN_E } else { ATAN_E };
    if x2 < y2 {
        let den = mac(y2, ATAN_B, x2) * mac(y2, ATAN_C, x2);
        // -x*y*(...)/den + c1: the negation is exact, so this is
        // c1 - x*y*(...)/den, as the libopus build computes it.
        c1 - (x * y) * mac(y2, ATAN_A, x2) / den
    } else {
        let den = mac(x2, ATAN_B, y2) * mac(x2, ATAN_C, y2);
        let xy = x * y;
        let c2 = if xy < 0.0 { -ATAN_E } else { ATAN_E };
        xy * mac(x2, ATAN_A, y2) / den + c1 - c2
    }
}

#[derive(Clone)]
pub struct TonalityAnalysisState {
    pub fs: i32,
    pub angle: [f32; 240],
    pub d_angle: [f32; 240],
    pub d2_angle: [f32; 240],
    pub inmem: [f32; ANALYSIS_BUF_SIZE],
    pub mem_fill: usize,
    pub prev_band_tonality: [f32; NB_TBANDS],
    pub prev_tonality: f32,
    pub prev_bandwidth: i32,
    pub e: [[f32; NB_TBANDS]; NB_FRAMES],
    pub log_e: [[f32; NB_TBANDS]; NB_FRAMES],
    pub low_e: [f32; NB_TBANDS],
    pub high_e: [f32; NB_TBANDS],
    pub mean_e: [f32; NB_TBANDS + 1],
    pub mem: [f32; 32],
    pub cmean: [f32; 8],
    pub std: [f32; 9],
    pub e_tracker: f32,
    pub low_e_count: f32,
    pub e_count: usize,
    pub count: i32,
    pub analysis_offset: i32,
    pub write_pos: usize,
    pub read_pos: usize,
    pub read_subframe: i32,
    pub hp_ener_accum: f32,
    pub initialized: bool,
    pub rnn_state: [f32; MAX_NEURONS],
    pub downmix_state: [f32; 3],
    pub info: [AnalysisInfo; DETECT_SIZE],
    cache: Cache,
    scratch: Scratch,
}

#[derive(Clone)]
struct Cache {
    e_sqrt: [[f32; NB_TBANDS]; NB_FRAMES],
    dist: [[f32; NB_FRAMES]; NB_FRAMES],
}

impl Cache {
    fn new() -> Self {
        Self {
            e_sqrt: [[0.0; NB_TBANDS]; NB_FRAMES],
            dist: [[0.0; NB_FRAMES]; NB_FRAMES],
        }
    }
}
#[derive(Clone)]
struct Scratch {
    fft: [KissCpx; N],
    bins: BinScratch,
    downmix: [f32; MAX_DOWNMIX],
}

impl TonalityAnalysisState {
    pub fn new(fs: i32) -> Self {
        Self {
            fs,
            angle: [0.; 240],
            d_angle: [0.; 240],
            d2_angle: [0.; 240],
            inmem: [0.; ANALYSIS_BUF_SIZE],
            mem_fill: 0,
            prev_band_tonality: [0.0; NB_TBANDS],
            prev_tonality: 0.0,
            prev_bandwidth: 0,
            e: [[0.; NB_TBANDS]; NB_FRAMES],
            log_e: [[0.; NB_TBANDS]; NB_FRAMES],
            low_e: [0.0; NB_TBANDS],
            high_e: [0.0; NB_TBANDS],
            mean_e: [0.0; NB_TBANDS + 1],
            mem: [0.0; 32],
            cmean: [0.0; 8],
            std: [0.0; 9],
            e_tracker: 0.0,
            low_e_count: 0.0,
            e_count: 0,
            count: 0,
            analysis_offset: 0,
            write_pos: 0,
            read_pos: 0,
            read_subframe: 0,
            hp_ener_accum: 0.0,
            initialized: false,
            rnn_state: [0.; MAX_NEURONS],
            downmix_state: [0.0; 3],
            info: [AnalysisInfo::default(); DETECT_SIZE],
            cache: Cache::new(),
            scratch: Scratch {
                fft: [KissCpx::default(); N],
                bins: BinScratch::new(),
                downmix: [0.; MAX_DOWNMIX],
            },
        }
    }

    pub fn read_cursor(&self) -> (usize, i32) {
        (self.read_pos, self.read_subframe)
    }

    pub fn set_read_cursor(&mut self, cursor: (usize, i32)) {
        self.read_pos = cursor.0;
        self.read_subframe = cursor.1;
    }

    pub fn run(
        &mut self,
        pcm: AnalysisPcm<'_>,
        frame_size: usize,
        lsb_depth: i32,
        prepared: Option<&Prepared>,
    ) -> AnalysisInfo {
        debug_assert!((8..=24).contains(&lsb_depth), "lsb_depth {lsb_depth}");
        let fs = self.fs;
        let block = fs / 50;
        let mut analysis_frame_size = pcm.frame_size as i32;
        analysis_frame_size -= analysis_frame_size & 1;
        // Avoid overflow/wrap-around of the analysis buffer (C 966).
        analysis_frame_size = analysis_frame_size.min((DETECT_SIZE as i32 - 5) * fs / 50);
        let mut pcm_len = analysis_frame_size - self.analysis_offset;
        let mut offset = self.analysis_offset;
        while pcm_len > 0 {
            let window = prepared.map(|p| &p.windows[(offset / block) as usize]);
            self.tonality_analysis(&pcm, block.min(pcm_len), offset, lsb_depth, window);
            offset += block;
            pcm_len -= block;
        }
        // A coded frame longer than the caller's buffer is a caller error
        // that C does not check (the next call would read before the
        // buffer). Here the offset then stays at 0.
        self.analysis_offset = (analysis_frame_size - frame_size as i32).max(0);
        self.get_info(frame_size)
    }

    pub fn get_info(&mut self, len: usize) -> AnalysisInfo {
        const D: i32 = DETECT_SIZE as i32;
        let write_pos = self.write_pos as i32;
        let len = len as i32;
        let mut pos = self.read_pos as i32;
        let mut curr_lookahead = write_pos - pos;
        if curr_lookahead < 0 {
            curr_lookahead += D;
        }

        self.read_subframe += len / (self.fs / 400);
        let mut read_pos = self.read_pos as i32;
        while self.read_subframe >= 8 {
            self.read_subframe -= 8;
            read_pos += 1;
        }
        if read_pos >= D {
            read_pos -= D;
        }
        self.read_pos = read_pos as usize;

        // On long frames, look at the second analysis window rather than
        // the first.
        if len > self.fs / 50 && pos != write_pos {
            pos += 1;
            if pos == D {
                pos = 0;
            }
        }
        if pos == write_pos {
            pos -= 1;
        }
        if pos < 0 {
            pos = D - 1;
        }
        let pos0 = pos;
        let mut out = self.info[pos as usize];
        if !out.valid {
            return out;
        }
        let mut tonality_max = out.tonality;
        let mut tonality_avg = out.tonality;
        let mut tonality_count = 1;
        // Look at the neighbouring frames and pick the largest bandwidth
        // found (to be safe).
        let mut bandwidth_span = 6;
        // If possible, look ahead for a tone to compensate for the delay in
        // the tone detector.
        for _ in 0..3 {
            pos += 1;
            if pos == D {
                pos = 0;
            }
            if pos == write_pos {
                break;
            }
            let slot = &self.info[pos as usize];
            tonality_max = max(tonality_max, slot.tonality);
            tonality_avg += slot.tonality;
            tonality_count += 1;
            out.bandwidth = out.bandwidth.max(slot.bandwidth);
            bandwidth_span -= 1;
        }
        pos = pos0;
        // Look back in time to see if any has a wider bandwidth than the
        // current frame.
        for _ in 0..bandwidth_span {
            pos -= 1;
            if pos < 0 {
                pos = D - 1;
            }
            if pos == write_pos {
                break;
            }
            out.bandwidth = out.bandwidth.max(self.info[pos as usize].bandwidth);
        }
        out.tonality = max(tonality_avg / tonality_count as f32, tonality_max - 0.2);

        let mut mpos = pos0;
        let mut vpos = pos0;
        // With enough look-ahead, compensate for the delay of about 5
        // frames of the music probability and of 1 frame of the activity
        // probability.
        if curr_lookahead > 15 {
            mpos += 5;
            if mpos >= D {
                mpos -= D;
            }
            vpos += 1;
            if vpos >= D {
                vpos -= D;
            }
        }

        // The thresholds of a switch between speech and music: see the long
        // comment at analysis.c:327-359.
        let mut prob_min = 1.0f32;
        let mut prob_max = 0.0f32;
        let vad_prob = self.info[vpos as usize].activity_probability;
        let mut prob_count = max(0.1, vad_prob);
        let mut prob_avg = max(0.1, vad_prob) * self.info[mpos as usize].music_prob;
        loop {
            mpos += 1;
            if mpos == D {
                mpos = 0;
            }
            if mpos == write_pos {
                break;
            }
            vpos += 1;
            if vpos == D {
                vpos = 0;
            }
            if vpos == write_pos {
                break;
            }
            let pos_vad = self.info[vpos as usize].activity_probability;
            prob_min = min(
                mac(prob_avg, -TRANSITION_PENALTY, vad_prob - pos_vad) / prob_count,
                prob_min,
            );
            prob_max = max(
                mac(prob_avg, TRANSITION_PENALTY, vad_prob - pos_vad) / prob_count,
                prob_max,
            );
            prob_count += max(0.1, pos_vad);
            prob_avg = mac(
                prob_avg,
                max(0.1, pos_vad),
                self.info[mpos as usize].music_prob,
            );
        }
        out.music_prob = prob_avg / prob_count;
        prob_min = min(prob_avg / prob_count, prob_min);
        prob_max = max(prob_avg / prob_count, prob_max);
        prob_min = max(prob_min, 0.0);
        prob_max = min(prob_max, 1.0);

        // Without enough look-ahead, do the best to make a decent decision.
        if curr_lookahead < 10 {
            let mut pmin = prob_min;
            let mut pmax = prob_max;
            pos = pos0;
            // Look for the minimum and maximum in the past.
            for _ in 0..(self.count - 1).min(15) {
                pos -= 1;
                if pos < 0 {
                    pos = D - 1;
                }
                pmin = min(pmin, self.info[pos as usize].music_prob);
                pmax = max(pmax, self.info[pos as usize].music_prob);
            }
            // Bias against switching on active audio.
            pmin = max(0.0, mac(pmin, -0.1, vad_prob));
            pmax = min(1.0, mac(pmax, 0.1, vad_prob));
            let weight = mac(1.0, -0.1, curr_lookahead as f32);
            prob_min = mac(prob_min, weight, pmin - prob_min);
            prob_max = mac(prob_max, weight, pmax - prob_max);
        }
        out.music_prob_min = prob_min;
        out.music_prob_max = prob_max;
        out
    }

    fn analyse_window(
        &mut self,
        pcm: &AnalysisPcm<'_>,
        len: i32,
        offset: i32,
        lsb_depth: i32,
    ) -> Window {
        let fs = self.fs;
        // len and offset are now at 24 kHz.
        let (len, offset) = match fs {
            48000 => (len / 2, offset / 2),
            16000 => (3 * len / 2, 3 * offset / 2),
            _ => (len, offset),
        };

        let mem_fill = self.mem_fill as i32;
        let buf = ANALYSIS_BUF_SIZE as i32;
        self.hp_ener_accum += downmix_and_resample(
            pcm,
            &mut self.inmem[mem_fill as usize..],
            &mut self.downmix_state,
            &mut self.scratch.downmix,
            len.min(buf - mem_fill),
            offset,
            fs,
        );
        if mem_fill + len < buf {
            self.mem_fill = (mem_fill + len) as usize;
            // Not enough samples for a block yet.
            return Window::default();
        }
        let hp = self.hp_ener_accum;

        // C 529, is_digital_silence32, which is is_digital_silence in the
        // float build.
        let is_silence = is_digital_silence(&self.inmem, lsb_depth);

        let sc = &mut self.scratch;

        window_for_fft_scalar(&self.inmem, &mut sc.fft);
        self.inmem.copy_within(ANALYSIS_BUF_SIZE - 240.., 0);
        let remaining = len - (buf - mem_fill);
        self.hp_ener_accum = downmix_and_resample(
            pcm,
            &mut self.inmem[240..],
            &mut self.downmix_state,
            &mut sc.downmix,
            remaining,
            offset + buf - mem_fill,
            fs,
        );
        self.mem_fill = (240 + remaining) as usize;
        if is_silence {
            return Window {
                status: Status::Silent,
                hp,
                ..Window::default()
            };
        }
        transform::forward(&mut sc.fft);
        // A NaN in the input makes the whole output NaN, so one value is
        // enough to check (C 562).
        if sc.fft[0].0.is_nan() {
            return Window {
                status: Status::Invalid,
                hp,
                ..Window::default()
            };
        }
        let out = &sc.fft;
        // Phase-based tonality of each bin (C 570-608), and the energy of
        // each bin.
        let mut phase = Phase {
            angle: &mut self.angle,
            d_angle: &mut self.d_angle,
            d2_angle: &mut self.d2_angle,
        };

        let first_scalar_bin = 1;
        tonality_bins_scalar(out, first_scalar_bin, &mut phase, &mut sc.bins);
        let BinScratch {
            tonality,
            tonality2,
            noisiness,
            energy: bin_energy,
        } = &mut sc.bins;
        for i in 2..N2 - 1 {
            let tt = min(tonality2[i], max(tonality2[i - 1], tonality2[i + 1]));
            tonality[i] = 0.9 * max(tonality[i], tt - 0.1);
        }

        let mut stats = Stats::default();
        // The energy of the very first band is special because of DC.
        {
            let x1r = 2.0 * out[0].0;
            let x2r = 2.0 * out[0].1;
            let mut e = mac(x2r * x2r, x1r, x1r);
            for &energy in &bin_energy[1..4] {
                e += energy;
            }
            e *= SCALE_ENER;
            stats.dc = e;
        }
        for b in 0..NB_TBANDS {
            let mut e = 0.0f32;
            let mut t_e = 0.0f32;
            let mut n_e = 0.0f32;
            let mut unscaled = 0.;
            for i in TBANDS[b]..TBANDS[b + 1] {
                let bin_e = SCALE_ENER * bin_energy[i];
                e += bin_e;
                t_e = mac(t_e, bin_e, max(0.0, tonality[i]));
                n_e = mac(n_e, bin_e + bin_e, 0.5 - noisiness[i]);
                unscaled += bin_energy[i];
            }
            stats.bands[b] = [e, t_e, n_e, unscaled * SCALE_ENER];
        }
        Window {
            status: Status::Active,
            hp,
            stats,
        }
    }

    fn tonality_analysis(
        &mut self,
        pcm: &AnalysisPcm<'_>,
        len: i32,
        offset: i32,
        lsb_depth: i32,
        window: Option<&Window>,
    ) {
        if !self.initialized {
            self.mem_fill = 240;
            self.initialized = true;
        }
        let local;
        let row = if let Some(row) = window {
            row
        } else {
            local = self.analyse_window(pcm, len, offset, lsb_depth);
            &local
        };
        if row.status == Status::Partial {
            return;
        }
        let slot = self.write_pos;
        self.write_pos = (slot + 1) % DETECT_SIZE;
        if row.status == Status::Silent {
            // On silence, copy the previous analysis (C 549-558).
            self.info[slot] = self.info[(slot + DETECT_SIZE - 1) % DETECT_SIZE];
            return;
        }
        if row.status == Status::Invalid {
            self.info[slot].valid = false;
            return;
        }
        let hp_ener = row.hp;
        let stats = &row.stats;
        let count = self.count;
        let alpha = 1.0 / (10.min(1 + count)) as f32;
        let alpha_e = 1.0 / (25.min(1 + count)) as f32;
        // Noise floor related decay for bandwidth detection: -2.2 dB/second.
        let mut alpha_e2 = 1.0 / (100.min(1 + count)) as f32;
        if count <= 1 {
            alpha_e2 = 1.0;
        }

        let mut frame_tonality = 0.0f32;
        let mut max_frame_tonality = 0.0f32;
        self.info[slot].activity = 0.0;
        let mut frame_noisiness = 0.0f32;
        let mut frame_stationarity = 0.0f32;
        if self.count == 0 {
            self.low_e = [1e10; NB_TBANDS];
            self.high_e = [-1e10; NB_TBANDS];
        }
        let mut relative_e = 0.0f32;
        let mut frame_loudness = 0.0f32;
        let mut band_log2 = [0.0f32; NB_TBANDS + 1];
        let mut log_e = [0.0f32; NB_TBANDS];
        let mut band_tonality = [0.0f32; NB_TBANDS];
        band_log2[0] = HALF_LOG2_E * ((stats.dc + 1e-10) as f64).ln() as f32;
        let mut slope = 0.0f32;
        let e_count = self.e_count;
        for b in 0..NB_TBANDS {
            let [e, t_e, n_e, _] = stats.bands[b];
            // Check for extreme band energies that could cause NaNs later.
            // (C: `!(E<1e9f) || celt_isnan(E)`.)
            if e >= 1e9 || e.is_nan() {
                self.info[slot].valid = false;
                return;
            }

            self.e[e_count][b] = e;
            self.cache.e_sqrt[e_count][b] = e.sqrt();
            frame_noisiness += n_e / (1e-15 + e);

            frame_loudness += (e + 1e-10).sqrt();
            let ln = ((e + 1e-10) as f64).ln() as f32;
            log_e[b] = ln;
            band_log2[b + 1] = HALF_LOG2_E * ln;
            self.log_e[e_count][b] = log_e[b];
            if self.count == 0 {
                self.low_e[b] = log_e[b];
                self.high_e[b] = log_e[b];
            }
            if self.high_e[b] as f64 > self.low_e[b] as f64 + 7.5 {
                if self.high_e[b] - log_e[b] > log_e[b] - self.low_e[b] {
                    self.high_e[b] -= 0.01;
                } else {
                    self.low_e[b] += 0.01;
                }
            }
            if log_e[b] > self.high_e[b] {
                self.high_e[b] = log_e[b];
                self.low_e[b] = max(self.high_e[b] - 15.0, self.low_e[b]);
            } else if log_e[b] < self.low_e[b] {
                self.low_e[b] = log_e[b];
                self.high_e[b] = min(self.low_e[b] + 15.0, self.high_e[b]);
            }
            relative_e += (log_e[b] - self.low_e[b]) / (1e-5 + (self.high_e[b] - self.low_e[b]));

            let mut l1 = 0.0f32;
            let mut l2 = 0.0f32;
            for i in 0..NB_FRAMES {
                l1 += self.cache.e_sqrt[i][b];
                l2 += self.e[i][b];
            }

            let mut stationarity = min(
                0.99,
                l1 / (1e-15 + (NB_FRAMES as f32 * l2) as f64).sqrt() as f32,
            );
            stationarity *= stationarity;
            stationarity *= stationarity;
            frame_stationarity += stationarity;
            band_tonality[b] = max(t_e / (1e-15 + e), stationarity * self.prev_band_tonality[b]);
            frame_tonality += band_tonality[b];
            if b >= NB_TBANDS - NB_TONAL_SKIP_BANDS {
                frame_tonality -= band_tonality[b + NB_TONAL_SKIP_BANDS - NB_TBANDS];
            }
            max_frame_tonality = max(
                max_frame_tonality,
                mac(1.0, 0.03, (b as i32 - NB_TBANDS as i32) as f32) * frame_tonality,
            );
            slope = mac(slope, band_tonality[b], (b as i32 - 8) as f32);
            self.prev_band_tonality[b] = band_tonality[b];
        }

        // Leakage between bands (C 726-754).
        let mut leakage_from = [0.0f32; NB_TBANDS + 1];
        let mut leakage_to = [0.0f32; NB_TBANDS + 1];
        leakage_from[0] = band_log2[0];
        leakage_to[0] = band_log2[0] - LEAKAGE_OFFSET;
        for b in 1..NB_TBANDS + 1 {
            let leak_slope = LEAKAGE_SLOPE * (TBANDS[b] - TBANDS[b - 1]) as f32 / 4.0;
            leakage_from[b] = min(leakage_from[b - 1] + leak_slope, band_log2[b]);
            leakage_to[b] = max(
                leakage_to[b - 1] - leak_slope,
                band_log2[b] - LEAKAGE_OFFSET,
            );
        }
        for b in (0..NB_TBANDS - 1).rev() {
            let leak_slope = LEAKAGE_SLOPE * (TBANDS[b + 1] - TBANDS[b]) as f32 / 4.0;
            leakage_from[b] = min(leakage_from[b + 1] + leak_slope, leakage_from[b]);
            leakage_to[b] = max(leakage_to[b + 1] - leak_slope, leakage_to[b]);
        }
        // C 742 then clears the bands from NB_TBANDS + 1 to LEAK_BANDS; there
        // are none.
        const _: () = assert!(NB_TBANDS + 1 == LEAK_BANDS);
        for b in 0..NB_TBANDS + 1 {
            // Two terms. The first, from leakage_to, is the boost a weak
            // band needs against the analysis leakage of louder neighbours.
            // The second, from leakage_from, applies to a loud band whose
            // quantization noise leaks into weaker neighbours.
            let boost = max(0.0, leakage_to[b] - band_log2[b])
                + max(0.0, band_log2[b] - (leakage_from[b] + LEAKAGE_OFFSET));
            // `as i32` saturates, like the conversion of C on 64-bit ARM.
            let q6 = (0.5 + (64.0 * boost) as f64).floor() as i32;
            self.info[slot].leak_boost[b] = q6.min(255) as u8;
        }

        // Spectral variability (C 756-775). Only the distances to the row
        // written in this block are new (see `Cache::dist`). The sums run
        // over the bands in order, as in C; the rows are independent sums.
        let row = &self.log_e[e_count];
        let mut new_dist = [0.0f32; NB_FRAMES];
        for k in 0..NB_TBANDS {
            for (d, other) in new_dist.iter_mut().zip(&self.log_e) {
                let tmp = row[k] - other[k];
                *d = mac(*d, tmp, tmp);
            }
        }
        for (j, &d) in new_dist.iter().enumerate() {
            self.cache.dist[e_count][j] = d;
            self.cache.dist[j][e_count] = d;
        }
        let mut spec_variability = 0.0f32;
        for i in 0..NB_FRAMES {
            let mut mindist = 1e15f32;
            for j in 0..NB_FRAMES {
                if j != i {
                    mindist = min(mindist, self.cache.dist[i][j]);
                }
            }
            spec_variability += mindist;
        }
        // C computes the root in double precision. The root of an `f32`
        // rounded to `f32` gives the same bits.
        spec_variability = (spec_variability / NB_FRAMES as f32 / NB_TBANDS as f32).sqrt();

        // Bandwidth (C 776-850).
        let mut bandwidth_mask = 0.0f32;
        let mut bandwidth = 0i32;
        let mut max_e = 0.0f32;
        let mut noise_floor = 5.7e-4f32 / (1i32 << 0.max(lsb_depth - 8)) as f32;
        noise_floor *= noise_floor;
        let mut below_max_pitch = 0.0f32;
        let mut above_max_pitch = 0.0f32;
        let mut is_masked = [false; NB_TBANDS + 1];
        for b in 0..NB_TBANDS {
            let band_start = TBANDS[b];
            let band_end = TBANDS[b + 1];
            let width = (band_end - band_start) as f32;
            let e = stats.bands[b][3];
            max_e = max(max_e, e);
            if band_start < 64 {
                below_max_pitch += e;
            } else {
                above_max_pitch += e;
            }
            self.mean_e[b] = max((1.0 - alpha_e2) * self.mean_e[b], e);
            let em = max(e, self.mean_e[b]);
            // The band is active only if it is
            // 1) less than 90 dB below the peak band (the most masking
            //    possible from the threshold of hearing and the
            //    loudness-dependent slope of the spreading function), and
            // 2) above the noise floor of the PCM quantization.
            // b+1, because the first CELT band is not part of the bands here.
            if e * 1e9 > max_e && (em > 3.0 * noise_floor * width || e > noise_floor * width) {
                bandwidth = b as i32 + 1;
            }
            // Whether the band is masked (see below).
            // C: `prev_bandwidth >= b+1`.
            let mask_ratio = if self.prev_bandwidth > b as i32 {
                0.01
            } else {
                0.05
            };
            is_masked[b] = e < mask_ratio * bandwidth_mask;
            // A follower with a slope of 13 dB per Bark for the spreading.
            bandwidth_mask = max(0.05 * bandwidth_mask, e);
        }
        // The last two bands have no spectrum, only the energy above 12 kHz.
        // The high-pass filter leaks some energy of low frequencies, so the
        // threshold is higher, without cutting off the band by accident.
        if self.fs == 48000 {
            let e = hp_ener * (1.0 / 3600.0);
            let noise_ratio = if self.prev_bandwidth == 20 {
                10.0
            } else {
                30.0
            };
            above_max_pitch += e;
            self.mean_e[NB_TBANDS] = max((1.0 - alpha_e2) * self.mean_e[NB_TBANDS], e);
            let em = max(e, self.mean_e[NB_TBANDS]);
            if em > 3.0 * noise_ratio * noise_floor * 160.0 || e > noise_ratio * noise_floor * 160.0
            {
                bandwidth = 20;
            }
            let mask_ratio = if self.prev_bandwidth == 20 {
                0.01
            } else {
                0.05
            };
            is_masked[NB_TBANDS] = e < mask_ratio * bandwidth_mask;
        }
        self.info[slot].max_pitch_ratio = if above_max_pitch > below_max_pitch {
            below_max_pitch / above_max_pitch
        } else {
            1.0
        };
        // Aliasing of the resampling can put a little energy into the first
        // band that is cut. So a masked last band does not count.
        if bandwidth == 20 && is_masked[NB_TBANDS] {
            bandwidth -= 2;
        } else if bandwidth > 0
            && bandwidth <= NB_TBANDS as i32
            && is_masked[bandwidth as usize - 1]
        {
            bandwidth -= 1;
        }
        if self.count <= 2 {
            bandwidth = 20;
        }
        frame_loudness = 20.0 * (frame_loudness as f64).log10() as f32;
        self.e_tracker = max(self.e_tracker - 0.003, frame_loudness);
        self.low_e_count *= 1.0 - alpha_e;
        if frame_loudness < self.e_tracker - 30.0 {
            self.low_e_count += alpha_e;
        }

        // Cepstral values of the log energies and of the middle of the
        // trackers. The products are rounded: clang computes them as
        // vectors and adds them one by one (C 860-873).
        let mut bfcc = [0.0f32; 8];
        let mut mid_e = [0.0f32; 8];
        for i in 0..8 {
            let mut sum = 0.0f32;
            for b in 0..16 {
                sum += DCT_TABLE[i * 16 + b] * log_e[b];
            }
            bfcc[i] = sum;
        }
        for i in 0..8 {
            let mut sum = 0.0f32;
            for b in 0..16 {
                sum += DCT_TABLE[i * 16 + b] * 0.5 * (self.high_e[b] + self.low_e[b]);
            }
            mid_e[i] = sum;
        }

        frame_stationarity /= NB_TBANDS as f32;
        relative_e /= NB_TBANDS as f32;
        if self.count < 10 {
            relative_e = 0.5;
        }
        frame_noisiness /= NB_TBANDS as f32;
        let activity = mac(frame_noisiness, 1.0 - frame_noisiness, relative_e);
        self.info[slot].activity = activity;
        frame_tonality = max_frame_tonality / (NB_TBANDS - NB_TONAL_SKIP_BANDS) as f32;
        frame_tonality = max(frame_tonality, self.prev_tonality * 0.8);
        self.prev_tonality = frame_tonality;

        slope /= (8 * 8) as f32;
        self.info[slot].tonality_slope = slope;

        self.e_count = (self.e_count + 1) % NB_FRAMES;
        self.count = (self.count + 1).min(ANALYSIS_COUNT_MAX);
        self.info[slot].tonality = frame_tonality;

        let mem = &mut self.mem;
        let mut features = [0.0f32; 25];
        for i in 0..4 {
            features[i] = mac(
                mac(
                    mac(
                        0.49195 * (mem[i] + mem[i + 16]),
                        -0.12299,
                        bfcc[i] + mem[i + 24],
                    ),
                    0.69693,
                    mem[i + 8],
                ),
                -1.4349,
                self.cmean[i],
            );
        }
        for (mean, &coef) in self.cmean[..4].iter_mut().zip(&bfcc) {
            *mean = mac(alpha * coef, 1.0 - alpha, *mean);
        }
        for i in 0..4 {
            features[4 + i] = mac(
                0.31623 * (mem[i] - mem[i + 16]),
                0.63246,
                bfcc[i] - mem[i + 24],
            );
        }
        for i in 0..3 {
            features[8 + i] = mac(
                mac(
                    -0.26726 * (mem[i] + mem[i + 16]),
                    0.53452,
                    bfcc[i] + mem[i + 24],
                ),
                -0.53452,
                mem[i + 8],
            );
        }
        if self.count > 5 {
            for (std, &v) in self.std[..9].iter_mut().zip(&features) {
                *std = mac(alpha * v * v, 1.0 - alpha, *std);
            }
        }
        for i in 0..4 {
            features[i] = bfcc[i] - mid_e[i];
        }
        for i in 0..8 {
            mem[i + 24] = mem[i + 16];
            mem[i + 16] = mem[i + 8];
            mem[i + 8] = mem[i];
            mem[i] = bfcc[i];
        }
        for i in 0..9 {
            features[11 + i] = self.std[i].sqrt() - STD_FEATURE_BIAS[i];
        }
        // This overwrites the deviation of feature 7 written just above, as
        // in C.
        features[18] = spec_variability - 0.78;
        features[20] = frame_tonality - 0.154723;
        features[21] = activity - 0.724643;
        features[22] = frame_stationarity - 0.743717;
        features[23] = slope + 0.069216;
        features[24] = self.low_e_count - 0.067930;

        let mut layer_out = [0.0f32; MAX_NEURONS];
        let mut frame_probs = [0.0f32; 2];
        mlp::compute_dense(&LAYER0, &mut layer_out, &features);
        mlp::compute_gru(&LAYER1, &mut self.rnn_state, &layer_out);
        mlp::compute_dense(&LAYER2, &mut frame_probs, &self.rnn_state);

        let info = &mut self.info[slot];
        // Probability of speech or music rather than noise.
        info.activity_probability = frame_probs[1];
        info.music_prob = frame_probs[0];
        info.bandwidth = bandwidth;
        self.prev_bandwidth = bandwidth;
        info.noisiness = frame_noisiness;
        info.valid = true;
    }
}

pub(super) fn window_for_fft_scalar(inmem: &[f32; ANALYSIS_BUF_SIZE], fout: &mut [KissCpx; N]) {
    let scale = 1. / 480.;
    let order = transform::order(N);
    let bitrev = |i: usize| usize::from(order[i]);
    for i in 0..N2 {
        let w = ANALYSIS_WINDOW[i];
        fout[bitrev(i)] = KissCpx(w * inmem[i] * scale, w * inmem[N2 + i] * scale);
        fout[bitrev(N - i - 1)] = KissCpx(
            w * inmem[N - i - 1] * scale,
            w * inmem[N + N2 - i - 1] * scale,
        );
    }
}

pub(super) struct Phase<'a> {
    pub angle: &'a mut [f32; N2],
    pub d_angle: &'a mut [f32; N2],
    pub d2_angle: &'a mut [f32; N2],
}

#[derive(Clone)]
pub(super) struct BinScratch {
    pub tonality: [f32; N2],
    pub tonality2: [f32; N2],
    pub noisiness: [f32; N2],
    pub energy: [f32; N2],
}

impl BinScratch {
    pub(super) fn new() -> Self {
        Self {
            tonality: [0.0; N2],
            tonality2: [0.0; N2],
            noisiness: [0.0; N2],
            energy: [0.0; N2],
        }
    }
}
pub(super) fn tonality_bins_scalar(
    out: &[KissCpx; N],
    first: usize,
    phase: &mut Phase<'_>,
    r: &mut BinScratch,
) {
    for i in first..N2 {
        let x1r = out[i].0 + out[N - i].0;
        let x1i = out[i].1 - out[N - i].1;
        let x2r = out[i].1 + out[N - i].1;
        let x2i = out[N - i].0 - out[i].0;

        let angle = INV_TWO_PI * fast_atan2f(x1i, x1r);
        let d_angle = angle - phase.angle[i];
        let d2_angle = d_angle - phase.d_angle[i];

        let angle2 = INV_TWO_PI * fast_atan2f(x2i, x2r);
        let d_angle2 = angle2 - angle;
        let d2_angle2 = d_angle2 - d_angle;

        let mut mod1 = d2_angle - float2int(d2_angle) as f32;
        r.noisiness[i] = mod1.abs();
        mod1 *= mod1;
        mod1 *= mod1;

        let mut mod2 = d2_angle2 - float2int(d2_angle2) as f32;
        r.noisiness[i] += mod2.abs();
        mod2 *= mod2;
        mod2 *= mod2;

        let avg_mod = 0.25 * (phase.d2_angle[i] + mod1 + 2.0 * mod2);
        // This introduces an extra delay of 2 frames in the detection.
        r.tonality[i] = 1.0 / mac(1.0, TONALITY_SCALE, avg_mod) - 0.015;
        // No delay on this detection, but it is less reliable.
        r.tonality2[i] = 1.0 / mac(1.0, TONALITY_SCALE, mod2) - 0.015;

        phase.angle[i] = angle2;
        phase.d_angle[i] = d_angle2;
        phase.d2_angle[i] = mod2;

        let (a, b, c, d) = (out[i].0, out[N - i].0, out[i].1, out[N - i].1);
        r.energy[i] = mac(mac(mac(b * b, a, a), c, c), d, d);
    }
}

#[inline(always)]
fn down2_hp_step(s: &mut [f32; 3], hp_ener: &mut f32, even: f32, odd: f32) -> f32 {
    let [s0, s1, s2] = *s;
    // The all-pass section of the even input sample, and the two of the
    // odd input sample (the second one, of -odd, gives the high band).
    let x0 = 0.6074371 * (even - s0);
    let x1 = 0.15063 * (odd - s1);
    let x2 = 0.15063 * (-odd - s2);
    *s = [even + x0, odd + x1, -odd + x2];
    // The low band is the sum of the two sections, the high band their
    // difference, each added from the left as in C.
    let first = s0 + x0;
    let out32 = first + s1 + x1;
    let out32_hp = first + s2 + x2;
    *hp_ener = mac(*hp_ener, out32_hp, out32_hp);
    0.5 * out32
}

#[inline]
fn down2_hp(s: &mut [f32; 3], out: &mut [f32], input: &[f32]) -> f32 {
    let mut st = *s;
    let mut hp_ener = 0.0f32;
    for (o, pair) in out.iter_mut().zip(input.chunks_exact(2)) {
        *o = down2_hp_step(&mut st, &mut hp_ener, pair[0], pair[1]);
    }
    *s = st;
    hp_ener
}

fn downmix_and_resample(
    pcm: &AnalysisPcm<'_>,
    y: &mut [f32],
    s: &mut [f32; 3],
    tmp: &mut [f32; MAX_DOWNMIX],
    subframe: i32,
    offset: i32,
    fs: i32,
) -> f32 {
    if subframe == 0 {
        return 0.0;
    }
    debug_assert_eq!(fs, 48_000);
    let tmp = &mut tmp[..2 * subframe as usize];
    let ch = pcm.channels;
    let input = &pcm.pcm[2 * offset as usize * ch..];
    downmix(tmp, input, ch);
    down2_hp(s, y, tmp) * SCALE_ENER
}

fn downmix(tmp: &mut [f32], input: &[f32], ch: usize) {
    for (sample, channels) in tmp.iter_mut().zip(input.chunks_exact(ch)) {
        let mut v = channels[0] * 32768.;
        if ch == 2 {
            v = (v + channels[1] * 32768.).clamp(-65536., 65536.) * 0.5;
        }
        *sample = v;
    }
}

#[cfg(test)]
#[test]
fn shared_windows_match_independent_analysis_bit_for_bit() {
    assert!(BedAnalysis::new(240).is_none());
    for frame in [480, 960, 1920, 2880] {
        let Some(mut bed) = BedAnalysis::new(frame) else {
            #[cfg(hz_avx512)]
            assert!(!is_x86_feature_detected!("avx512f"));
            continue;
        };
        let mut states: Vec<_> = (0..STREAMS)
            .map(|_| {
                let mut state = TonalityAnalysisState::new(48_000);
                state.mem_fill = 240;
                state
            })
            .collect();
        let mut rng = 417123u32;
        // Start in silence, then stagger stops and restarts across lanes.
        for n in 0..28 {
            let pcm: [Vec<f32>; STREAMS] = std::array::from_fn(|lane| {
                let quiet = n == 0 || (n + 3 * lane) % 17 < 6;
                let width = if lane < 5 { 2 } else { 1 };
                (0..frame * width)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 17;
                        rng ^= rng << 5;
                        if quiet {
                            0.
                        } else {
                            (rng as i32) as f32 / 2147483648.
                        }
                    })
                    .collect()
            });
            let prepared = bed.analyse(pcm.each_ref().map(Vec::as_slice));
            for (lane, state) in states.iter_mut().enumerate() {
                let input = AnalysisPcm {
                    pcm: &pcm[lane],
                    channels: pcm[lane].len() / frame,
                    frame_size: frame,
                };
                for (j, offset) in (0..frame).step_by(960).enumerate() {
                    let row = &prepared[lane].windows[j];
                    let result =
                        state.analyse_window(&input, frame.min(960) as i32, offset as i32, 24);
                    assert_eq!(row.status, result.status);
                    if row.status != Status::Partial {
                        assert_eq!(row.hp.to_bits(), result.hp.to_bits());
                    }
                    if row.status == Status::Active {
                        assert_eq!(row.stats.dc.to_bits(), result.stats.dc.to_bits());
                        for (a, b) in row.stats.bands.iter().zip(result.stats.bands) {
                            assert_eq!(
                                a.map(f32::to_bits),
                                b.map(f32::to_bits),
                                "frame {frame}, unit {n}, lane {lane}, window {j}"
                            );
                        }
                    }
                }
            }
        }
    }
}
