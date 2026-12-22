// SPDX-License-Identifier: GPL-3.0-or-later
//
// Carries material ported from FFmpeg, which is licensed under the GNU Lesser
// General Public License, version 2.1 or later, and is used here under the
// GPL-3.0-or-later of this project as that licence permits:
//   libavcodec/mlp.c — Copyright (c) 2007-2008 Ian Caulfield
//   libavcodec/mlpdec.c — Copyright (c) 2007-2008 Ian Caulfield
// What was taken and what was changed is recorded in docs/provenance.md.

#include "../gpu/runtime.hpp"
namespace {
struct Fit {
  double r[9];
  unsigned order[8], plain;
};
static_assert(sizeof(Fit) == 112);
// Full mode: five 44-block trials followed by one tail of at most
// 84 blocks. Single mode stores a single contiguous plane per channel.
constexpr int train = 44, capacity_per_channel = 5 * train + (128 - train);
__device__ inline int fit_index(int ch, int k, int channels, int units,
                                int mode, bool full) {
  if (!full)
    return ch * units + k;
  return k < train ? (mode * channels + ch) * train + k
                   : 5 * train * channels + ch * (units - train) + k - train;
}
struct Plan {
  int q[8], shift, p, o;
};
// Keep the natural and the capped shift hypotheses in VRAM. All
// quantised FIR coefficients fit in signed 15 bits. A negative shift
// still requests CPU fallback.
struct Cached {
  short q[8];
  int shift, p, o;
  __device__ void save(const Plan &value) {
#pragma unroll
    for (int j = 0; j < 8; j++)
      q[j] = short(value.q[j]);
    shift = value.shift;
    p = value.p;
    o = value.o;
  }
  __device__ Plan load() const {
    Plan v{};
#pragma unroll
    for (int j = 0; j < 8; j++)
      v.q[j] = q[j];
    v.shift = shift;
    v.p = p;
    v.o = o;
    return v;
  }
};
// A winner's shift caps the next block's orders. Twelve and thirteen are
// the caps the walk meets most, so both designs wait beside the natural one.
struct Forecast {
  Cached natural, limited, capped;
  unsigned bits, capped_bits;
};
static_assert(sizeof(Forecast) == 92);
// Exact per-block decision. Only the winning plane crosses PCIe.
struct Pick {
  short q[8];
  int prev, older;
  unsigned token;
};
static_assert(sizeof(Pick) == 28);
constexpr unsigned capacity_words = 48;
struct Layout {
  int channels, streams, ends[4];
};
struct Lpc {
  Pick *picks{}, *steps{};
  Forecast *plans{};
  unsigned *codes{}, *books{}, *mapped{};
  Layout layout{};
  size_t packet_bytes{};
  hipEvent_t done{};
  Fit *seed{};
  unsigned *costs{};
  Transfer io;
  Replay fast, full, whole;

  int *data{}, channels{}, capacity{};
  double *win{};
  Fit *dest{};
};
// Full tries modes 0..4, fast tries only plain and the fourth design.
__device__ inline int design_mode(int m, int count) {
  return count == 2 ? m * 4 : m;
}
// One independent sliding fit per thread. Keep all nine sums and the last
// eight windowed samples in registers. Feedback starts from rest per fit.
template <bool restart, int taps>
__device__ __forceinline__ void correlate(const int *base, const double *win,
                                          int k, int start, double a, double b,
                                          double *r) {
  double prev = 0, older = 0, h[8] = {};
  // At stream start, the prefix is storage padding only. The CPU
  // fits a shorter Welch window over the real context.
  int skip = (*base & 8) ? max(0, 512 - 40 * (k + start)) : 0;
  int weights = skip ? 1104 + 552 * (restart ? 0 : k + 1) : (restart ? 560 : 0);
  for (int i = skip; i < (restart ? 544 : 552); i++) {
    double y = base[1 + (k + start) * 40 + i + (restart && i >= 512 ? 8 : 0)];
    if (taps)
      y -= prev * a;
    if (taps > 1)
      y -= older * b;
    older = prev;
    prev = y;
    double v = y * win[weights + i - skip];
    r[0] += v * v;
#pragma unroll
    for (int j = 7 - taps; j >= 0; j--) {
      r[j + 1] += v * h[j];
      h[j] = j ? h[j - 1] : v;
    }
  }
}
// A fast follower inherits its leader's mode. Prepare its entire
// interval only after choose(), using the same launch as the leaders'
// tails. Zero width means no paired intervals.
__device__ inline bool pending_fit(int ch, int k, int &start, int length,
                                   int pair_width) {
  if (pair_width && (ch / pair_width) % 2) {
    if (!start)
      return false;
    length += start;
    start = 0;
  }
  return k < length;
}
template <bool restart>
__device__ inline void fit_lags(const int *data, const double *win, Fit *dest,
                                int units, int start, int k, int ch,
                                int channels, bool full) {
  const int *base = data + ch * (513 + units * 40);
  int mode = gridDim.z == 1 ? (*base & 7) : design_mode(blockIdx.z, gridDim.z);
  double a = mode ? win[552 + 2 * (mode - 1)] : 0,
         b = mode ? win[553 + 2 * (mode - 1)] : 0;
  double r[9] = {};
  // FIR order plus IIR taps cannot exceed eight. Specialise the
  // recurrence so the unused high lags do not consume FP64 operations.
  if (mode > 1)
    correlate<restart, 2>(base, win, k, start, a, b, r);
  else if (mode)
    correlate<restart, 1>(base, win, k, start, a, b, r);
  else
    correlate<restart, 0>(base, win, k, start, 0, 0, r);
  // Keep the autocorrelations on device. Return only the reflection
  // coefficients, not the triangular set of predictors. The leading word
  // records silence (-1) or the number of completed recursions.
  auto &entry =
      dest[restart ? ch
                   : fit_index(ch, start + k, channels, units, mode, full)];
  double *out = entry.r;

  double error = r[0], cur[8] = {};
  int n = mode == 0 ? 8 : mode == 1 ? 7 : 6;
  int valid = error > 0 ? 0 : -1;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    double a = r[i + 1];
#pragma unroll
    for (int j = 0; j < i; j++)
      a -= cur[j] * r[i - j];
    bool active = i < n && valid == i && fabs(error) >= 0x1p-52;
    double reflection = active ? a / error : 0;
    valid += active;
    out[i + 1] = reflection;
    double prev[8];
#pragma unroll
    for (int j = 0; j < i; j++)
      prev[j] = cur[j];
#pragma unroll
    for (int j = 0; j < i; j++)
      cur[j] = prev[j] - reflection * prev[i - 1 - j];
    cur[i] = reflection;
    error *= 1.0 - reflection * reflection;
  }
  out[0] = valid;
}
__global__ void lags(const int *data, const double *win, Fit *dest, int units,
                     int start, int length, int pair_width, int channels,
                     Fit *seed) {
  // The chosen mode is available at the start of the final pass.
  // Compute its restart fit alongside the remaining regular windows.
  // A separate block keeps the shorter recurrence out of other waves.
  if (gridDim.z == 1 && blockIdx.x + 1 == gridDim.x) {
    if (!threadIdx.x)
      fit_lags<true>(data, win, seed, units, 0, 0, blockIdx.y, channels, false);
    return;
  }
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int ch = blockIdx.y;
  const bool full = start != 0 || gridDim.z > 1;
  // Each training mode has 44 windows per channel. Distribute them
  // consecutively so a wave can finish one channel and start the next.
  if (gridDim.z > 1) {
    ch = k / train;
    k %= train;
    if (ch >= channels)
      return;
  }
  if (pending_fit(ch, k, start, length, pair_width))
    fit_lags<false>(data, win, dest, units, start, k, ch, channels, full);
}
// The same price and tie order as filter::best_entropy_within. No codebook
// can cost more than the valid 24-bit raw encoding. Width 25 is rejected.
// Encoding: [9:0] bits, [14:10] low bits, [16:15] book, [20:17] FIR shift,
// [24:21] installed history bits. Zero shift means no usable speculation.
constexpr unsigned rejected = 1023;
__device__ inline unsigned nbits(unsigned v) { return v ? 32 - __clz(v) : 0; }
__device__ inline unsigned fold(int v) { return unsigned(v ^ (v >> 31)); }
// A strict improvement over raw requires w + shortest < width.
// For k=nbits(span), the first admissible w is at least k-4,
// k-3 and k-3 respectively, so 2, 2 and 3 trials suffice.
// A single walk over the residuals preserves the CPU tie order.
__device__ inline void consider(unsigned &best, unsigned cost, unsigned w,
                                unsigned book) {
  if (cost < (best & 1023))
    best = cost | (w << 10) | (book << 15);
}
// The first two books start at widths a and b, the third at c.
// Relative to b = nbits(span / 8), a is b or b-1 and c is b or b+1.
// Index the four width combinations by the four high residual bits.
// At b=0 the lowest bit is the sign, needed for abs(x) at c=0.
struct PriceTable {
  unsigned long long sums[64]{};
  constexpr PriceTable() {
    for (unsigned i = 0; i < 64; ++i) {
      unsigned top = i & 15, z = top >> 1;
      unsigned u = (i & 32) ? top : z;
      unsigned twice = (i & 16) ? z : top;
      unsigned h = twice >> 1;
      unsigned m = (twice + 1) >> 1, n = (h + 1) >> 1, p = (h + 2) >> 2;
      // Subtract the fixed three bits for book 1. For valid inputs
      // u <= 8 and z, m <= 7. The seven fields sum to at most
      // 240, 80, 280, 120, 320, 200 and 120 over 40 samples.
      unsigned a0 = u > 2 ? u - 2 : 0;
      unsigned a1 = (u >> 1) > 2 ? (u >> 1) - 2 : 0;
      unsigned low = a0 | (a1 << 8) | (z << 15) | ((z >> 1) << 24);
      unsigned high =
          (m + (m != 0)) | ((n + (n != 0)) << 9) | ((p + (p != 0)) << 17);
      sums[i] = low | (static_cast<unsigned long long>(high) << 32);
    }
  }
};
__device__ const PriceTable prices{};
template <int N = 40, int stride = 64>
__device__ inline unsigned price(const int *row, int lo, int hi) {
  unsigned span = max(-lo, hi + 1) - 1;
  unsigned width = (lo == 0 && hi == 0) ? 0 : nbits(span) + 1;
  unsigned best = width * N | (width << 10);
  if (width <= 1)
    return best;
  // For book 3, w=0 uses abs(x). For positive w, round the folded
  // value to nearest by adding half a unit before the shift.
  unsigned a = nbits(span / 9), b = nbits(span >> 3);
  unsigned c = lo >= -7 && hi <= 7 ? 0 : nbits((2 * span + 1) / 15);
  static_assert(N <= 40);
  unsigned offset = ((b - a) << 5) | ((c - b) << 4);
  unsigned long long total = 0;
#pragma unroll 4
  for (int k = 0; k < N; k++) {
    int x = row[k * stride];
    unsigned v = fold(x);
    unsigned top = (2 * v + unsigned(x < 0)) >> b;
    total += prices.sums[offset + top];
  }
  unsigned a0 = (total & 255) + 3 * N, a1 = ((total >> 8) & 127) + 3 * N;
  unsigned b0 = (total >> 15) & 511, b1 = (total >> 24) & 127;
  unsigned c0 = (total >> 32) & 511, c1 = (total >> 41) & 255;
  unsigned c2 = (total >> 49) & 127;
  consider(best, a0 + a * N, a, 1);
  consider(best, a1 + (a + 1) * N, a + 1, 1);
  consider(best, b0 + (b + 2) * N, b, 2);
  consider(best, b1 + (b + 3) * N, b + 1, 2);
  consider(best, c0 + (c + 1) * N, c, 3);
  consider(best, c1 + (c + 2) * N, c + 1, 3);
  consider(best, c2 + (c + 3) * N, c + 2, 3);
  return best;
}
// rate::SPEAKING: what the final walk charges a block for stating anything.
constexpr unsigned speaking = 7;
// filter::cost_as_held: these residuals at the coding in force (low bits in
// [4:0], book in [6:5]), or all ones where it cannot carry them. A coding
// that does can cost more than the ten bits a price is packed in, `rejected`
// included, so the sum is compared before it is packed.
template <int N, int stride>
__device__ inline unsigned price_as_held(const int *row, unsigned coding) {
  unsigned w = coding & 31, book = (coding >> 5) & 3;
  int lo = 0, hi = 0;
#pragma unroll 4
  for (int k = 0; k < N; k++) {
    lo = min(lo, row[k * stride]);
    hi = max(hi, row[k * stride]);
  }
  unsigned span = max(-lo, hi + 1) - 1;
  unsigned need = book == 0   ? (lo == 0 && hi == 0 ? 0 : nbits(span) + 1)
                  : book == 1 ? nbits(span / 9)
                  : book == 2 ? nbits(span >> 3)
                  : lo >= -7 && hi <= 7 ? 0
                                        : nbits((2 * span + 1) / 15);
  if (need > w)
    return ~0u;
  unsigned total = N * w;
  if (!book)
    return total;
  unsigned half = (1u << w) >> 1;
#pragma unroll 4
  for (int k = 0; k < N; k++) {
    int x = row[k * stride];
    if (book == 3) {
      unsigned m = w ? (fold(x) + half) >> w : unsigned(abs(x));
      total += 1 + m + (m != 0);
    } else {
      unsigned d = fold(x) >> w;
      total += book == 1 ? max(d + 1, 3u) : d + 2;
    }
  }
  return total;
}
// Settle how a kept filter is written, given the best price of its residuals:
// the coding in force where that saves no more than speaking is charged.
// Returns the charge and leaves the packed price in `coding`.
template <int N, int stride>
__device__ inline unsigned keep(const int *row, unsigned stated,
                                unsigned &coding) {
  unsigned bits = price_as_held<N, stride>(row, stated);
  if (bits > (coding & 1023) + speaking)
    return speaking;
  coding = bits | (stated << 10);
  return 0;
}
// A lane keeps the last eight inputs in registers. Warm-up starts
// with zero history. A price trial sees the actual samples before x.
struct Samples {
  int last[8]{};
  template <int order = 8>
  __device__ inline long long push(int sample, const int *q) {
    long long sum = 0;
#pragma unroll
    for (int j = 0; j < order; ++j)
      sum += (long long)last[j] * q[j];
#pragma unroll
    for (int j = order - 1; j > 0; --j)
      last[j] = last[j - 1];
    last[0] = sample;
    return sum;
  }
};
template <int N = 40, int stride = 64, int order = 8>
__device__ inline unsigned run(const int *x, const int *q, int shift, int a,
                               int b, int &prev, int &older, int *row) {
  Samples samples;
#pragma unroll
  for (int j = 0; j < order; ++j)
    samples.last[j] = x[-1 - j];
  int lo = 8388607, hi = -8388608;
  bool bad = false;
#pragma unroll 4
  for (int i = 0; i < N; i++) {
    long long sum = samples.push<order>(x[i], q);
    long long y = (long long)x[i] -
                  ((sum + (long long)b * older + (long long)a * prev) >> shift);
    bad |= y < -8388608LL || y > 8388607LL;
    older = prev;
    prev = int(y);
    lo = min(lo, prev);
    hi = max(hi, prev);
    row[i * stride] = prev;
  }
  unsigned bits = bad ? rejected : price<N, stride>(row, lo, hi);
  return bits;
}
template <int order = 8>
__device__ inline void warm_history(const int *warm, const int *q, int shift,
                                    int a, int b, int &prev, int &older) {
  Samples samples;
  prev = older = 0;
// Reset at the start of the 64-sample warm-up, then saturate as in
// history_after. Real PCM preceding the warm-up is not filter state.
#pragma unroll 4
  for (int i = -64; i < 0; i++) {
    long long sum = samples.push<order>(warm[i], q);
    long long y = (long long)warm[i] -
                  ((sum + (long long)b * older + (long long)a * prev) >> shift);
    older = prev;
    prev = int(max(-2147483648LL, min(2147483647LL, y)));
  }
}
template <int N = 40, int stride = 64>
__device__ inline unsigned design(const Fit &fit, int mode, int taps, int id,
                                  const double *win, const int *x, int cap,
                                  Plan *plan, int *row) {
  if (plan)
    plan->shift = 0;
  // Rebuild this order from the original double precision reflections.
  double c[8] = {};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    if (i <= id && i < int(fit.r[0])) {
      double previous[8];
#pragma unroll
      for (int j = 0; j < i; j++)
        previous[j] = c[j];
      double v = fit.r[i + 1];
#pragma unroll
      for (int j = 0; j < i; j++)
        c[j] = previous[j] - v * previous[i - 1 - j];
      c[i] = v;
    }
  }
  double peak = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    if (!isfinite(c[j])) {
      if (plan)
        plan->shift = -1;
      return 0;
    }
    peak = fmax(peak, fabs(c[j]));
  }
  if (!(peak > 0))
    return 0;
  int shift = cap;
  while (shift >= 8 && peak * double(1u << shift) >= 16384.0)
    --shift;
  // Near a power of two the CPU log2 implementation can round up.
  // Leave this path to the host, whose quantisation is authoritative.
  if (plan && peak * double(1u << shift) > 16383.999999999) {
    plan->shift = -1;
    return 0;
  }
  if (shift < 8)
    return 0;
  double scale = double(1u << shift), carry = 0;
  int q[8] = {};
#pragma unroll
  for (int j = 0; j < 8; j++)
    if (j <= id) {
      double want = c[j] * scale + carry, nearest = round(want);
      carry = want - nearest;
      q[j] = max(-16384, min(16383, int(nearest)));
    }
  int a = mode ? int(round(win[552 + 2 * (mode - 1)] * scale)) : 0;
  int b = taps == 2 ? int(round(win[553 + 2 * (mode - 1)] * scale)) : 0;
  int prev = 0, older = 0;
  // Two feedback taps leave room for at most six FIR coefficients.
  if (taps == 2)
    warm_history<6>(x - (40 - N), q, shift, a, b, prev, older);
  else if (mode)
    warm_history<8>(x - (40 - N), q, shift, a, b, prev, older);
  unsigned width = 1 + nbits(fold(prev) | (taps == 2 ? fold(older) : 0u));
  unsigned state_bits = min(15u, width), skip = width - state_bits;
  prev = int(unsigned(prev >> skip) << skip);
  older = int(unsigned(older >> skip) << skip);
  unsigned bits = taps == 2
                      ? run<N, stride, 6>(x, q, shift, a, b, prev, older, row)
                      : run<N, stride>(x, q, shift, a, b, prev, older, row);
  if (plan) {
    int mask = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      plan->q[j] = q[j];
      mask |= q[j];
    }
    plan->shift = mask ? shift : 0;
    plan->p = prev;
    plan->o = older;
  }
  return bits | (unsigned(shift) << 17) | (state_bits << 21);
}
// One thread per order. A block has 8 groups with one shared row of 40
// samples per lane. Only the price and the required precision leave VRAM.
__global__ void score(Forecast *plans, const int *data, const double *win,
                      Fit *fits, int units, int start, int length,
                      int pair_width) {
  __shared__ int rows[40 * 64];
  int lane = threadIdx.x, k = blockIdx.x * 8 + (lane >> 3);
  int ch = blockIdx.y;
  const bool full = start != 0 || gridDim.z > 1;
  if (!pending_fit(ch, k, start, length, pair_width))
    return;

  const int *base = data + ch * (513 + units * 40);
  int mode = gridDim.z == 1 ? (*base & 7) : design_mode(blockIdx.z, gridDim.z);
  const int *x = base + 1 + 512 + (start + k) * 40;
  Fit &fit = fits[fit_index(ch, start + k, gridDim.y, units, mode, full)];
  int *row = rows + lane;
  int id = lane & 7;
  // Store every raw price in the mode-zero slot, even if a single
  // inherited mode was fitted. The other planes only write orders.
  if (id == 0 && blockIdx.z == 0) {
    int lo = x[0], hi = x[0];
#pragma unroll 8
    for (int i = 0; i < 40; i++) {
      int v = x[i];
      row[i * 64] = v;
      lo = min(lo, v);
      hi = max(hi, v);
    }
    Fit &unfiltered = fits[fit_index(ch, start + k, gridDim.y, units, 0, full)];
    unfiltered.plain =
        (lo < -8388608 || hi > 8388607) ? rejected : price(row, lo, hi);
  }
  fit.order[id] = 0;
  auto &cache = plans[(&fit - fits) * 8 + id];
  cache.natural = {};
  int taps = mode == 0 ? 0 : mode == 1 ? 1 : 2;
  if (id + taps >= 8 || fit.r[0] < 0)
    return;
  Plan natural{};
  fit.order[id] = design(fit, mode, taps, id, win, x,
                         mode == 0   ? 15
                         : mode == 1 ? 14
                                     : 13,
                         &natural, row);
  cache.natural.save(natural);
  // A winner often constrains subsequent orders to 12 fractional bits.
  // Compute this case before the serial walk. All other caps stay exact.
  if (taps && natural.shift > 12) {
    Plan limited{};
    cache.bits = design(fit, mode, taps, id, win, x, 12, &limited, row);
    cache.limited.save(limited);
  }
  // Only a one-tap design reaches fourteen bits, and what follows one of
  // those is most often capped at thirteen.
  if (taps && natural.shift > 13) {
    Plan capped{};
    cache.capped_bits = design(fit, mode, taps, id, win, x, 13, &capped, row);
    cache.capped.save(capped);
  }
}
// Compare the five possible paths before the encoder knows which one wins.
// Each 16-lane group propagates one exact history; no CPU decision between
// the 44 blocks. Lanes 0..7 test new orders, lane 8 keeps the current
// predictor and lane 9 supplies the raw alternative. Lower keys win ties.
__device__ inline unsigned description(unsigned mask, unsigned order) {
  unsigned common = mask ? min(7, __ffs(mask) - 1) : 0;
  return 17 + order * (1 + nbits(mask) - common);
}
__device__ inline unsigned key(unsigned bits, unsigned rank) {
  return bits * 32 + rank;
}
__device__ inline unsigned least(unsigned value) {
#pragma unroll
  for (int d = 8; d; d >>= 1)
    value = min(value, lane_xor(value, d));
  return value;
}
template <bool trial, bool full>
__global__ void histories(const int *data, const double *win, Fit *fits,
                          const Forecast *plans, int units, const Fit *seed,
                          unsigned *costs, Pick *picks, int width) {
  __shared__ int rows[40 * 16];
  const int lane = threadIdx.x, id = lane & 15;
  const int ch = blockIdx.x;

  // The second restart in a fast pair inherits the preceding choice.
  if (trial && gridDim.y == 2 && (ch / width) % 2)
    return;
  if (!trial && (data[ch * (513 + units * 40)] & 16))
    return;
  const int mode = gridDim.y == 1 ? (data[ch * (513 + units * 40)] & 7)
                                  : design_mode(blockIdx.y, gridDim.y);
  const int stream = blockIdx.y * gridDim.x + ch;
  int *row = rows + lane;
  const int taps = mode == 0 ? 0 : mode == 1 ? 1 : 2;

  const int *pcm = data + ch * (513 + units * 40) + 513;
  int prev = 0, older = 0;
  __shared__ Plan retained;
  bool held = false;
  int cap = 0;
  // The codebook and width the last block left in force. The trials compare
  // residuals and descriptions alone, as filter::trial does.
  unsigned stated = 0;
  constexpr unsigned charge = trial ? 0 : speaking;

  // A failed path leaves its counter zero. Never read partially written
  // results.

  const int end = trial ? 44 : units;
  unsigned total = 0;
  for (int k = 0; k < end; ++k) {
    const bool restart = !trial && k == 0;
    int idx = fit_index(ch, k, gridDim.x, units, mode, full);
    Fit &f = fits[idx];
    const int *x = pcm + 40 * k + (restart ? 8 : 0);
    unsigned raw = fits[fit_index(ch, k, gridDim.x, units, 0, full)].plain;
    if (raw == rejected)
      return;
    if (restart) {
      prev = x[-1];
      older = x[-2];
    }
    unsigned choice = ~0u, coding = 0;
    Plan plan{};
    int p = prev, o = older, shift = 0;
    bool miss = false;
    if (id == 9) {
      unsigned plain = raw;
      if (restart) {
        int lo = x[0], hi = x[0];
        for (int i = 0; i < 32; ++i) {
          row[i * 16] = x[i];
          lo = min(lo, x[i]);
          hi = max(hi, x[i]);
        }
        plain = price<32, 16>(row, lo, hi);
        // The restart's own eight samples state the first coding.
        lo = hi = x[-8];
        for (int i = 1; i < 8; ++i) {
          lo = min(lo, x[i - 8]);
          hi = max(hi, x[i - 8]);
        }
        stated = price<8, 1>(x - 8, lo, hi) >> 10;
      }
      // With no filter in force, this is the filter kept.
      unsigned said = charge;
      if (!trial && !held)
        said = restart ? keep<32, 1>(x, stated, plain)
                       : keep<40, 1>(x, stated, plain);
      choice = key((plain & 1023) + 8 + said, 0);
      coding = plain;
      p = pcm[40 * k + 39];
      o = pcm[40 * k + 38];
    } else if (id < 8 - taps || (id == 8 && held)) {
      unsigned fresh = 0;
      if (id == 8)
        plan = retained;
      else if (restart) {
        const Fit &entry = seed[ch];
        if (entry.r[0] >= 0)
          fresh = design<32, 16>(entry, mode, taps, id, win, x,
                                 mode == 0   ? 15
                                 : mode == 1 ? 14
                                             : 13,
                                 &plan, row);
      } else {
        auto &cache = plans[idx * 8 + id];
        plan = cache.natural.load();
        fresh = f.order[id];
        if (cap == 12 && plan.shift > 12) {
          plan = cache.limited.load();
          fresh = cache.bits;
        } else if (cap == 13 && plan.shift > 13) {
          plan = cache.capped.load();
          fresh = cache.capped_bits;
        } else if (cap && plan.shift > cap)
          fresh = design<40, 16>(f, mode, taps, id, win, x, cap, &plan, row);
      }
      shift = plan.shift;
      if (shift < 0)
        miss = true;
      else if (shift) {
        const int a =
            mode ? int(round(win[552 + 2 * (mode - 1)] * double(1u << shift)))
                 : 0;
        const int b =
            taps == 2
                ? int(round(win[553 + 2 * (mode - 1)] * double(1u << shift)))
                : 0;
        unsigned mask = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          mask |= unsigned(abs(plan.q[j]));
        const unsigned fir = description(mask, id + 1) / 4 + charge;
        const unsigned iir =
            taps ? description(unsigned(abs(a) | abs(b)), taps) : 0;

        if (id == 8 || taps) {
          unsigned bits;
          if (restart)
            bits = run<32, 16>(x, plan.q, shift, a, b, p, o, row);
          else if (taps == 2)
            bits = run<40, 16, 6>(x, plan.q, shift, a, b, p, o, row);
          else
            bits = run<40, 16>(x, plan.q, shift, a, b, p, o, row);
          if (bits != rejected) {
            unsigned desc = fir + (shift == cap ? 0 : iir / 4);
            if (id == 8)
              desc = trial     ? 0
                     : restart ? keep<32, 16>(row, stated, bits)
                               : keep<40, 16>(row, stated, bits);
            choice = key((bits & 1023) + desc, id == 8 ? 1 : 2 + id * 2);
            coding = bits;
          }
        }
        if (id < 8 && (fresh & 1023) != rejected) {
          unsigned desc =
              fir + (taps ? (iir + 8 + taps * (fresh >> 21)) / 4 : 0);
          unsigned candidate = key((fresh & 1023) + desc, 3 + id * 2);
          if (candidate < choice) {
            choice = candidate;
            coding = fresh;
            p = plan.p;
            o = plan.o;
          }
        }
      }
    }
    if (lane_any(miss))
      return;
    unsigned best = least(choice);
    int rank = best & 31;
    int winner = rank == 0 ? 9 : rank == 1 ? 8 : (rank - 2) / 2;
    if (!trial && id == winner) {
      Pick &out = picks[ch * units + k];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        out.q[j] = short(plan.q[j]);
      out.prev = prev;
      out.older = older;
      out.token = (best >> 5) | (unsigned(rank) << 10) |
                  (((coding >> 10) & 127) << 15) | (unsigned(shift) << 22) |
                  (unsigned(mode) << 26) | (1u << 29);
    }
    prev = lane_read(p, winner);
    older = lane_read(o, winner);
    held = rank != 0;
    if (!trial)
      stated = lane_read((coding >> 10) & 127, winner);
    __syncthreads();
    if (id == winner && id < 8)
      retained = plan;
    __syncthreads();
    cap = taps ? lane_read(shift, winner) : 0;
    total += best >> 5;
  }
  if (!id)
    costs[trial ? 2 * stream : 2 * ch + 1] = trial ? total + 1 : end;
}

// paths::Search on the device: the cheapest sixteen ways of having coded the
// interval so far, one for each filter in force, and the one that spent least
// at its end. One group walks one channel. Lane 8p+i continues path p by
// order i+1 of the block's fit, and its last lane by no filter and by the
// filter the path holds.
//
// The CPU offers candidates one after another to a sorted list, where the
// first of equals stays. Whatever the order, that keeps the best sixteen by
// rank and then by arrival, once each filter has kept only its best: so each
// candidate carries its place in that order in the low bits of its key, and
// the group takes minima instead.
constexpr int path_width = 16, path_lanes = 128;
constexpr int fresh_blocks = 40, per_bit = 4 * fresh_blocks;
constexpr unsigned restated = 11, unchanged = 1;
// No filter, the filter of each path, then every order at every shift.
constexpr int new_classes = 1 + path_width, classes = new_classes + 64;
struct Way {
  short q[8];
  int shift, order; // Both zero with no filter.
  int prev, older;
  unsigned stated; // Low bits in [4:0], book in [6:5].
  int spent, described, age;
};
struct Offer {
  unsigned long long key;
  int cls, spent, described, age, prev, older;
  unsigned coding, rank;
};
constexpr unsigned long long no_offer = ~0ull;
// `bits` for the residuals and `written` for the filters: what a path costs
// once it has been continued by them, and where that ranks it.
__device__ inline void price_offer(Offer &out, const Way &way, unsigned bits,
                                   unsigned coding, int written, int arrival) {
  bool says = written || coding != way.stated;
  out.spent = way.spent + int(bits + (says ? restated : unchanged)) + written;
  out.described = written ? written : way.described;
  out.age = written ? 0 : min(way.age + 1, fresh_blocks);
  out.coding = coding;
  long long rank = (long long)out.spent * per_bit -
                   (long long)out.described * 3 * (fresh_blocks - out.age);
  out.key = (unsigned long long)rank << 9 | unsigned(arrival);
}
template <bool full>
__global__ void search_paths(const int *data, const double *win,
                             const Fit *fits, const Forecast *plans, int units,
                             const Fit *seed, unsigned *costs, Pick *picks,
                             Pick *steps) {
  __shared__ int rows[40 * path_lanes];
  __shared__ Way ways[2][path_width];
  __shared__ unsigned long long table[classes];
  __shared__ int merged[64], count[2], bad;
  __shared__ unsigned char trail[128];
  const int lane = threadIdx.x, id = lane & 7, path = lane >> 3;
  const int ch = blockIdx.x;
  const int *base = data + ch * (513 + units * 40);
  if (*base & 16)
    return;
  const int mode = *base & 7;
  const int taps = mode == 0 ? 0 : mode == 1 ? 1 : 2;
  const int *pcm = base + 513;
  int *row = rows + lane;
  steps += ch * units * path_width;
  if (!lane) {
    // The restart's own eight samples are coded as they are.
    int lo = pcm[0], hi = pcm[0];
    for (int i = 1; i < 8; ++i) {
      lo = min(lo, pcm[i]);
      hi = max(hi, pcm[i]);
    }
    Way &way = ways[0][0];
    way = Way{};
    way.prev = pcm[7];
    way.older = pcm[6];
    way.stated = price<8, 1>(pcm, lo, hi) >> 10;
    way.age = fresh_blocks;
    count[0] = 1;
    bad = 0;
  }
  for (int k = 0; k < units; ++k) {
    const int now = k & 1;
    const bool restart = k == 0;
    if (lane < classes)
      table[lane] = no_offer;
    if (lane < 64)
      merged[lane] = 0;
    if (!lane)
      count[!now] = 0;
    __syncthreads();

    const unsigned raw =
        fits[fit_index(ch, k, gridDim.x, units, 0, full)].plain;
    // The same on every lane.
    if (raw == rejected)
      return;
    const int *x = pcm + 40 * k + (restart ? 8 : 0);
    const bool active = path < count[now];
    const Way way = active ? ways[now][path] : Way{};
    // Nothing to predict, so nothing a filter described here could save.
    bool silent = raw == 0;
    if (restart) {
      int any = 0;
      for (int i = 0; i < 32; ++i)
        any |= x[i];
      silent = !any;
    }
    Offer offers[3];
#pragma unroll
    for (int i = 0; i < 3; ++i)
      offers[i].key = no_offer;

    Plan plan{};
    unsigned fresh = 0;
    if (active && !silent && id < 8 - taps) {
      const int most = mode == 0 ? 15 : mode == 1 ? 14 : 13;
      // A path that holds the design keeps its shift, so that the taps need
      // not be stated again.
      const int cap = taps && way.order ? way.shift : most;
      if (restart) {
        if (seed[ch].r[0] >= 0)
          fresh = design<32, path_lanes>(seed[ch], mode, taps, id, win, x, cap,
                                         &plan, row);
      } else {
        const int idx = fit_index(ch, k, gridDim.x, units, mode, full);
        const Forecast &cache = plans[idx * 8 + id];
        plan = cache.natural.load();
        fresh = fits[idx].order[id];
        if (plan.shift > cap) {
          if (cap == 12) {
            plan = cache.limited.load();
            fresh = cache.bits;
          } else if (cap == 13) {
            plan = cache.capped.load();
            fresh = cache.capped_bits;
          } else
            fresh = design<40, path_lanes>(fits[idx], mode, taps, id, win, x,
                                           cap, &plan, row);
        }
      }
      if (plan.shift < 0)
        atomicExch(&bad, 1);
    }
    const bool fitted = plan.shift > 0;
    unsigned mask = 0;
    bool same = fitted && way.order == id + 1 && way.shift == plan.shift;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      mask |= unsigned(abs(plan.q[j]));
      same &= way.q[j] == plan.q[j];
    }
    if (same)
      merged[id * 8 + plan.shift - 8] = 1 + path;

    // One run a lane: the filter held on the last, and on the others the new
    // pair over the residuals this path left.
    const bool holds = active && id == 7;
    if (holds || (fitted && taps)) {
      int q[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        q[j] = holds ? way.q[j] : plan.q[j];
      const int shift = holds ? way.shift : plan.shift;
      const bool second = taps && (!holds || way.order);
      const double scale = double(1u << shift);
      const int a = second ? int(round(win[552 + 2 * (mode - 1)] * scale)) : 0;
      const int b = second && taps == 2
                        ? int(round(win[553 + 2 * (mode - 1)] * scale))
                        : 0;
      int prev = way.prev, older = way.older;
      unsigned bits =
          restart ? run<32, path_lanes>(x, q, shift, a, b, prev, older, row)
          : taps == 2
              ? run<40, path_lanes, 6>(x, q, shift, a, b, prev, older, row)
              : run<40, path_lanes>(x, q, shift, a, b, prev, older, row);
      if (holds) {
        const int written = way.order ? 8 : 0;
        const unsigned plain = restart ? bits : raw;
        Offer &none = offers[0];
        price_offer(none, way, plain & 1023, (plain >> 10) & 127, written,
                    path * 3);
        none.cls = 0;
        none.rank = 0;
        none.prev = pcm[40 * k + 39];
        none.older = pcm[40 * k + 38];
        if (bits != rejected) {
          // As the path is coded already, which says nothing at all, and as
          // these residuals would best be.
          Offer &kept = offers[1];
          unsigned held = restart ? price_as_held<32, path_lanes>(row, way.stated)
                                  : price_as_held<40, path_lanes>(row, way.stated);
          price_offer(kept, way, bits & 1023, (bits >> 10) & 127, 0,
                      path * 3 + 2);
          if (held != ~0u) {
            Offer stay;
            price_offer(stay, way, held, way.stated, 0, path * 3 + 1);
            if (stay.key < kept.key)
              kept = stay;
          }
          kept.cls = way.order ? 1 + path : 0;
          kept.rank = way.order ? 1 : 0;
          kept.prev = prev;
          kept.older = older;
        }
      } else if (bits != rejected) {
        Offer &own = offers[0];
        int written = same ? 0 : description(mask, id + 1);
        if (plan.shift != way.shift)
          written += description(unsigned(abs(a) | abs(b)), taps);
        price_offer(own, way, bits & 1023, (bits >> 10) & 127, written,
                    48 + path * 14 + 7 + id);
        own.rank = 2 + id * 2;
        own.prev = prev;
        own.older = older;
      }
    }
    // Residuals no path's history enters into: with no second filter, or with
    // one that brings its own.
    if (fitted && (fresh & 1023) != rejected) {
      Offer &brought = offers[2];
      int written = same ? 0 : description(mask, id + 1);
      if (taps) {
        const double scale = double(1u << plan.shift);
        const int a = int(round(win[552 + 2 * (mode - 1)] * scale));
        const int b =
            taps == 2 ? int(round(win[553 + 2 * (mode - 1)] * scale)) : 0;
        written += description(unsigned(abs(a) | abs(b)), taps) + 8 +
                   taps * ((fresh >> 21) & 15);
      } else if (plan.shift != way.shift)
        written += 4;
      price_offer(brought, way, fresh & 1023, (fresh >> 10) & 127, written,
                  taps ? 48 + path * 14 + id : 48 + id * path_width + path);
      brought.rank = 3 + id * 2;
      brought.prev = plan.p;
      brought.older = plan.o;
    }
    __syncthreads();
    if (bad)
      return;
    if (fitted) {
      // A fit may land on a filter some path already holds.
      const int at = id * 8 + plan.shift - 8;
      const int cls = merged[at] ? merged[at] : new_classes + at;
      if (id != 7)
        offers[0].cls = cls;
      offers[2].cls = cls;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (offers[i].key != no_offer)
        atomicMin(&table[offers[i].cls], offers[i].key);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const Offer &won = offers[i];
      if (won.key == no_offer || table[won.cls] != won.key)
        continue;
      int place = 0;
      for (int c = 0; c < classes; ++c)
        place += table[c] < won.key;
      if (place >= path_width)
        continue;
      atomicAdd(&count[!now], 1);
      Way next{};
      if (won.rank) {
        const bool held = won.rank == 1;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          next.q[j] = held ? way.q[j] : short(plan.q[j]);
        next.shift = held ? way.shift : plan.shift;
        next.order = held ? way.order : id + 1;
      }
      next.prev = won.prev;
      next.older = won.older;
      next.stated = won.coding;
      next.spent = won.spent;
      next.described = won.described;
      next.age = won.age;
      ways[!now][place] = next;
      Pick &out = steps[k * path_width + place];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        out.q[j] = next.q[j];
      out.prev = way.prev;
      out.older = way.older;
      out.token = unsigned(path) | (won.rank << 10) | (won.coding << 15) |
                  (unsigned(next.shift) << 22) | (unsigned(mode) << 26) |
                  (1u << 29);
    }
    __syncthreads();
  }
  if (!lane) {
    const Way *last = ways[units & 1];
    int best = 0;
    for (int i = 1; i < count[units & 1]; ++i)
      if (last[i].spent < last[best].spent)
        best = i;
    for (int k = units - 1; k >= 0; --k) {
      trail[k] = best;
      best = steps[k * path_width + best].token & (path_width - 1);
    }
    costs[2 * ch + 1] = units;
  }
  __syncthreads();
  for (int k = lane; k < units; k += path_lanes)
    picks[ch * units + k] = steps[k * path_width + trail[k]];
}

// The original training margin is zero. Strict comparison preserves
// the raw mode and then the first design in a tie. Missing training
// scores invalidate the whole channel so the CPU can redo the search.
__global__ void choose(int *data, const unsigned *costs, int units,
                       int channels, int modes, int width) {
  int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= channels)
    return;
  int source = modes == 2 && (ch / width) % 2 ? ch - width : ch;
  unsigned low = ~0u;
  int chosen = 0;
#pragma unroll
  for (int m = 0; m < modes; ++m) {
    unsigned v = costs[2 * (m * channels + source)];
    if (v < low) {
      low = v;
      chosen = v ? design_mode(m, modes) : 16;
    }
  }
  data[ch * (513 + units * 40)] = chosen;
}
static bool prepare(Lpc *c, int units, int start, int length, int modes,
                    int paired = 0) {
  int span = length + (paired ? start : 0);
  int groups = (span + 31) / 32 + (modes == 1);
  dim3 grid(groups, c->channels, modes);
  if (modes > 1)
    grid = dim3((c->channels * train + 31) / 32, 1, modes);
  lags<<<grid, 32, 0, c->io.stream>>>(c->data, c->win, c->dest, units, start,
                                      length, paired, c->channels, c->seed);
  CHECK(hipGetLastError());
  if (!length)
    return true;
  score<<<dim3((span + 7) / 8, c->channels, modes), 64, 0, c->io.stream>>>(
      c->plans, c->data, c->win, c->dest, units, start, length, paired);
  CHECK(hipGetLastError());
  return true;
}
// Each symbol carries an implicit leading one to preserve its length,
// including the empty (zero-width raw) symbol. The actual codebooks come
// from Rust. For winning widths up to 22, at most 31 bits follow the one.
__device__ unsigned symbol(int r, unsigned desc, const unsigned *books) {
  unsigned w = desc & 31, book = (desc >> 5) & 3;
  if (w > 24)
    return 0;
  unsigned one = 1u << w;
  int bias = book ? 7 * one + ((one << 2) >> book) : one >> 1;
  unsigned val = unsigned(r + bias), sym = val >> w;
  if (!book)
    return sym ? 0 : one | val;
  if (sym >= 18 || w > 22)
    return 0;
  unsigned code = books[(book - 1) * 18 + sym];
  return code ? (code << w) | (val & (one - 1)) : 0;
}

// A winning block can be replayed independently because histories saved
// both incoming residues. An installed history instead starts at rest 64
// samples back. Check the reconstructed boundary against the next winner.
__global__ void encode_winners(const int *data, const double *win, Pick *picks,
                               unsigned *codes, const unsigned *books,
                               int units, int count, const unsigned *costs) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count)
    return;
  int k = idx % units, ch = idx / units;
  const int *x = data + ch * (513 + units * 40) + 513 + 40 * k;
  // A trial that failed to finish leaves a zero cost. Never read a
  // stale winner on that path, including the neighbour's IIR history.
  bool valid = costs[2 * ch + 1] == units;

  const Pick p = valid ? picks[idx] : Pick{};
  unsigned t = p.token;
  unsigned rank = (t >> 10) & 31, mode = (t >> 26) & 7, shift = (t >> 22) & 15;
  if (!(t & (1u << 29))) {
    for (int i = 0; i < 40; i++)
      codes[i * count + idx] = 0;
    return;
  }
  int a = mode && rank
              ? int(round(win[552 + 2 * (mode - 1)] * double(1u << shift)))
              : 0;
  int b = mode > 1 && rank
              ? int(round(win[553 + 2 * (mode - 1)] * double(1u << shift)))
              : 0;
  int prev = p.prev, older = p.older;
  int q[8];
#pragma unroll
  for (int j = 0; j < 8; j++)
    q[j] = p.q[j];
  if (rank > 1 && (rank & 1) && mode) {
    warm_history(x, q, shift, a, b, prev, older);
    // Side information for the writer, disjoint from the incoming
    // histories read by neighbouring blocks.
    codes[41 * count + idx] = unsigned(prev);
    codes[42 * count + idx] = unsigned(older);
    unsigned width = 1 + nbits(fold(prev) | (mode > 1 ? fold(older) : 0u));
    unsigned skip = width - min(15u, width);
    prev = int(unsigned(prev >> skip) << skip);
    older = int(unsigned(older >> skip) << skip);
  }
  unsigned first = 0;
  if (!k) {
    int lo = x[0], hi = x[0];
    for (int i = 1; i < 8; i++) {
      lo = min(lo, x[i]);
      hi = max(hi, x[i]);
    }
    first = price<8, 1>(x, lo, hi) >> 10;
    codes[40 * count + idx] = first;
  }
  bool ok = true;
#pragma unroll 4
  for (int i = 0; i < 40; i++) {
    bool start = !k && i < 8;
    long long sum = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
      sum += (long long)x[i - j - 1] * q[j];
    int r = x[i];
    if (rank && !start)
      r -= int((sum + (long long)a * prev + (long long)b * older) >> shift);
    // The restart's eight raw samples must not overwrite an installed
    // history for the remaining 32 samples.
    if (!start) {
      older = prev;
      prev = r;
    }
    unsigned s = symbol(r, start ? first : t >> 15, books);
    codes[i * count + idx] = s;
    ok &= s != 0;
  }
  if (k + 1 < units && picks[idx + 1].token && mode) {
    ok &= prev == picks[idx + 1].prev &&
          (mode == 1 || older == picks[idx + 1].older);
  }
  if (!ok)
    codes[idx] = 0;
}

// One group emits one substream of an access unit. Reserve a fixed address
// in mapped host memory, but write only the occupied words. No host read
// of the size and no second queue submission are needed.

__global__ void pack_stream(const Pick *picks, const unsigned *codes,
                            unsigned *out, int units, int count, Layout layout,
                            int modes, const unsigned *costs) {
  int i = threadIdx.x, k = blockIdx.x, s = blockIdx.y;
  int first = s ? layout.ends[s - 1] : 0, n = layout.ends[s] - first;
  int ch = blockIdx.z * layout.channels + first;
  int base = ch * units + k;
  // Channel ranges partition [0,channels). Each packet occupies n slots.
  unsigned *dst = out + capacity_words * (ch * units + n * k);
  extern __shared__ unsigned buf[];
  __shared__ unsigned scan[2], bad, meta;
  if (i == 0)
    bad = 0;
  for (int j = i; j < capacity_words * n; j += 64)
    buf[j] = 0;
  __syncthreads();
  unsigned len = 0;
  if (i < 40) {
    for (int c = 0; c < n; c++) {
      unsigned v = codes[i * count + base + c * units];
      if (!v)
        atomicOr(&bad, 1u);
      len += nbits(v ? v : 1) - 1;
    }
  }

  __syncthreads();
  if (bad) {
    if (!i)
      dst[0] = 0;
    return;
  }
  // Inclusive scan of the lengths of 40 frames. The first eight frames
  // of a restart are separated by a parameter header on the wire.
  // Partition both HIP wave sizes and CUDA warps into groups of 32.
  // Share the first group's total and both segment endpoints.
  unsigned prefix = len;
  for (int step = 1; step < 32; step *= 2) {
#ifdef HZ_CUDA
    unsigned d = __shfl_up_sync(0xffffffffu, prefix, step, 32);
#else
    unsigned d = __shfl_up(prefix, step, 32);
#endif
    if ((i & 31) >= step)
      prefix += d;
  }
  if (i == 7)
    scan[0] = prefix;
  if (i == 31)
    scan[1] = prefix;
  __syncthreads();
  if (i >= 32)
    prefix += scan[1];
  __shared__ unsigned total;
  if (i == 39)
    total = prefix;
  __syncthreads();
  unsigned head = k ? 0 : scan[0], tail = total - head;
  unsigned gap = (-head) & 31;
  if (i == 0) {
    // 16-bit packet length and 16-bit bit count, followed at restart
    // by the first block length. Two 16-bit filter descriptors per word.
    unsigned tokens = k ? 1 : 2;
    unsigned pos = tokens + (n + 1) / 2;
    for (int c = 0; c < n; c++) {
      int j = base + c * units;
      Pick p = picks[j];
      unsigned t = p.token, rank = (t >> 10) & 31;
      buf[tokens + c / 2] |= ((t >> 10) & 65535) << (16 * (c & 1));
      if (!k)
        buf[pos++] = codes[40 * count + j] | (((t >> 26) & 7) << 8);
      if (rank >= 2) {
        for (unsigned r = 0; r < rank / 2; r += 2)
          buf[pos++] = unsigned((unsigned short)p.q[r]) |
                       (unsigned((unsigned short)p.q[r + 1]) << 16);
        if ((rank & 1) && ((t >> 26) & 7)) {
          buf[pos++] = codes[41 * count + j];
          buf[pos++] = codes[42 * count + j];
        }
      }
      if (!k && modes == 5) {
        for (int m = 0; m < 5; m++)
          buf[pos++] = costs[2 * (m * (count / units) + ch + c)];
      }
    }
    meta = pos;
    buf[0] = (pos + (head + gap + tail + 31) / 32) | (tail << 16);
    if (!k)
      buf[1] = head;
  }
  __syncthreads();
  if ((buf[0] & 65535) > capacity_words * n) {
    if (!i)
      dst[0] = 0;
    return;
  }
  if (i < 40) {
    unsigned bit = prefix - len + (i >= 8 ? gap : 0);
    for (int c = 0; c < n; c++) {
      unsigned v = codes[i * count + base + c * units], bits = nbits(v) - 1;
      if (bits) {
        v ^= 1u << bits;
        unsigned at = meta + (bit >> 5), off = bit & 31;
        unsigned left = v << (32 - bits);
        atomicOr(buf + at, left >> off);
        if (off + bits > 32)
          atomicOr(buf + at + 1, left << (32 - off));
        bit += bits;
      }
    }
  }
  __syncthreads();
  for (unsigned j = i; j < (buf[0] & 65535); j += 64)
    dst[j] = buf[j];
}

// The first interval has full headers and histories. Later planes
// reuse the last 512 samples of the previous interval on the same lane.
// The plan workspace is idle until score() runs on this stream.
static_assert(capacity_per_channel * 8 * sizeof(Forecast) >=
              (513 + 128 * 40) * sizeof(int));
__global__ void expand_planes(const int *src, int *dst, int width) {
  constexpr int samples = 128 * 40, stride = samples + 513;
  int ch = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= stride)
    return;
  int j = ch * stride + i;
  if (ch < width) {
    dst[j] = src[j];
    return;
  }
  int pcm = width * 513 + ch * samples;
  int end =
      ch < 2 * width ? (ch - width + 1) * stride : pcm - (width - 1) * samples;
  dst[j] = i == 0 ? 0 : i < 513 ? src[end - 513 + i] : src[pcm + i - 513];
}
static bool kernels(Lpc *c, int units, int modes, bool whole) {
  int n = c->channels;
  auto stream = c->io.stream;
  if (n > c->layout.channels) {
    expand_planes<<<dim3((5633 + 255) / 256, n), 256, 0, stream>>>(
        reinterpret_cast<const int *>(c->plans), c->data, c->layout.channels);
    CHECK(hipGetLastError());
  }
  CHECK(hipMemsetAsync(c->costs, 0, n * modes * 2 * sizeof(unsigned), stream));
  if (modes > 1) {
    int paired = modes == 2 && n > c->layout.channels ? c->layout.channels : 0;
    if (!prepare(c, units, 0, 44, modes, paired))
      return false;
    histories<true, true><<<dim3(n, modes), 16, 0, stream>>>(
        c->data, c->win, c->dest, c->plans, units, c->seed, c->costs, c->picks,
        c->layout.channels);
    CHECK(hipGetLastError());
    choose<<<(n + 63) / 64, 64, 0, stream>>>(c->data, c->costs, units, n, modes,
                                             c->layout.channels);
    CHECK(hipGetLastError());
    if (!prepare(c, units, 44, units - 44, 1, paired))
      return false;
  } else if (!prepare(c, units, 0, units, 1))
    return false;
  if (whole) {
    auto search = modes > 1 ? search_paths<true> : search_paths<false>;
    search<<<n, path_lanes, 0, stream>>>(c->data, c->win, c->dest, c->plans,
                                         units, c->seed, c->costs, c->picks,
                                         c->steps);
  } else if (modes > 1)
    histories<false, true>
        <<<n, 16, 0, stream>>>(c->data, c->win, c->dest, c->plans, units,
                               c->seed, c->costs, c->picks, c->layout.channels);
  else
    histories<false, false>
        <<<n, 16, 0, stream>>>(c->data, c->win, c->dest, c->plans, units,
                               c->seed, c->costs, c->picks, c->layout.channels);
  CHECK(hipGetLastError());
  int count = n * units;
  encode_winners<<<(count + 63) / 64, 64, 0, stream>>>(
      c->data, c->win, c->picks, c->codes, c->books, units, count, c->costs);
  CHECK(hipGetLastError());
  pack_stream<<<dim3(units, c->layout.streams, n / c->layout.channels), 64,
                c->packet_bytes, stream>>>(c->picks, c->codes, c->mapped, units,
                                           count, c->layout, modes, c->costs);
  CHECK(hipGetLastError());
  return true;
}
static bool launch(Lpc *c, int units, int modes, bool whole) {
  auto stream = c->io.stream;
  auto work = [&] { return kernels(c, units, modes, whole); };
#ifdef HZ_GPU_GRAPHS
  const bool regular = units == 128 && modes > 1 && c->channels == c->capacity;
  Replay &cache = whole ? c->whole : modes == 5 ? c->full : c->fast;
  if (!(regular ? cache.run(stream, work) : work()))
    return false;
#else
  if (!work())
    return false;
#endif
  // Request visibility to the host before it first polls the batch.
  CHECK(hipEventRecord(c->done, stream));
  return true;
}
} // namespace
extern "C" bool lpc_new(Lpc **ptr, int channels, const double *w,
                        const int *layout, const unsigned *books) {
  auto c = new (std::nothrow) Lpc;
  *ptr = c;
  if (!c || channels < 1 || channels > 1024)
    return false;
  c->capacity = channels;
  int a = channels * (513 + 128 * 40) * 4,
      b = channels * capacity_per_channel * sizeof(Fit);
  if (!layout || !books || layout[0] <= 0 || channels % layout[0] ||
      layout[1] < 1 || layout[1] > 4 ||
      !c->io.init(a, channels * 128 * capacity_words * sizeof(unsigned), true))
    return false;
  // Rust borrows this initialized storage while the slot is idle.
  memset(c->io.host_in, 0, a);
  // A read lease spans padding too, even though no consumer emits it.
  memset(c->io.host_out, 0, channels * 128 * capacity_words * sizeof(unsigned));
  CHECK(hipEventCreateWithFlags(&c->done, completion_flags));
  c->layout.channels = layout[0];
  c->layout.streams = layout[1];
  // A block packs one substream. Size its shared buffer once from
  // the widest range in the channel partition.
  int first = 0, widest = 0;
  for (int i = 0; i < c->layout.streams; ++i) {
    int end = layout[2 + i];
    if (end <= first || end > c->layout.channels)
      return false;
    c->layout.ends[i] = end;
    widest = std::max(widest, end - first);
    first = end;
  }
  if (first != c->layout.channels)
    return false;
  c->packet_bytes = capacity_words * widest * sizeof(unsigned);
  CHECK(hipHostGetDevicePointer((void **)&c->mapped, c->io.host_out, 0));
  CHECK(hipMalloc(&c->codes, channels * 128 * 43 * sizeof(unsigned)));
  CHECK(hipMalloc(&c->books, 54 * sizeof(unsigned)));
  if (!upload_table(c->books, books, 54 * sizeof(unsigned), c->io.stream))
    return false;
  CHECK(hipMalloc(&c->data, a));
  CHECK(hipMalloc(&c->dest, b));
  CHECK(hipMalloc(&c->picks, channels * 128 * sizeof(Pick)));
  CHECK(hipMalloc(&c->plans,
                  channels * capacity_per_channel * 8 * sizeof(Forecast)));
  CHECK(hipMalloc(&c->seed, channels * sizeof(Fit)));
  CHECK(hipMalloc(&c->costs, channels * 5 * 2 * sizeof(unsigned)));
  CHECK(hipMalloc(&c->win, (1104 + 14 * 552) * sizeof(double)));
  if (!upload_table(c->win, w, (1104 + 14 * 552) * sizeof(double),
                    c->io.stream))
    return false;
  return true;
}
extern "C" int *lpc_input(Lpc *c) { return static_cast<int *>(c->io.host_in); }

// Sixteen steps a block, which only the search over a whole interval needs.
// Asked for before a slot is filled: without them the CPU takes the interval.
extern "C" bool lpc_reserve(Lpc *c, size_t blocks) {
  if (!c->steps)
    CHECK(hipMalloc(&c->steps,
                    size_t(c->capacity) * blocks * path_width * sizeof(Pick)));
  return true;
}
extern "C" bool lpc_start(Lpc *c, int units, int channels, int modes,
                          bool whole) {
  if (channels < 1 || channels > c->capacity || channels % c->layout.channels ||
      (modes != 1 && modes != 2 && modes != 5) ||
      units < (modes == 1 ? 1 : 44) || units > 128)
    return false;
  c->channels = channels;
  const bool compact = channels > c->layout.channels;
  if (compact && (units != 128 || modes == 1))
    return false;
  int *upload = compact ? reinterpret_cast<int *>(c->plans) : c->data;
  CHECK(hipMemcpyAsync(upload, c->io.host_in,
                       (c->layout.channels * 513 + channels * units * 40) *
                           sizeof(int),
                       hipMemcpyHostToDevice, c->io.stream));
  if (whole && !c->steps)
    return false;
  return launch(c, units, modes, whole);
}
extern "C" void lpc_free(Lpc *c) {
  if (!c)
    return;
  c->io.close();
  c->fast.close();
  c->full.close();
  c->whole.close();
  if (c->done)
    (void)hipEventDestroy(c->done);

  if (c->codes)
    (void)hipFree(c->codes);
  if (c->books)
    (void)hipFree(c->books);
  if (c->data)
    (void)hipFree(c->data);
  if (c->seed)
    (void)hipFree(c->seed);
  if (c->costs)
    (void)hipFree(c->costs);
  if (c->plans)
    (void)hipFree(c->plans);
  if (c->steps)
    (void)hipFree(c->steps);
  if (c->picks)
    (void)hipFree(c->picks);
  if (c->dest)
    (void)hipFree(c->dest);
  if (c->win)
    (void)hipFree(c->win);
  delete c;
}

extern "C" bool lpc_view(Lpc *c, const unsigned **ptr, bool *blocked,
                         bool wait) {
  auto state = hipEventQuery(c->done);
  *blocked = state == hipErrorNotReady;
  if (*blocked && !wait)
    return true;
  if (*blocked) {
    CHECK(hipEventSynchronize(c->done));
  } else {
    CHECK(state);
  }
  *ptr = static_cast<const unsigned *>(c->io.host_out);
  return true;
}
