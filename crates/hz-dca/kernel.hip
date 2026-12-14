// SPDX-License-Identifier: GPL-3.0-or-later
//
// Carries material ported from FFmpeg, which is licensed under the GNU Lesser
// General Public License, version 2.1 or later, and is used here under the
// GPL-3.0-or-later of this project as that licence permits:
//   libavutil/tx_template.c, tx.c, tx_priv.h — Copyright (c) Lynne;
//     power-of-two FFT (c) 2008 Loren Merritt, (c) 2002 Fabrice Bellard,
//     partly based on libdjbfft by D. J. Bernstein
// What was taken and what was changed is recorded in docs/provenance.md.

//
// Carries material ported from FFmpeg, which is licensed under the GNU Lesser
// General Public License, version 2.1 or later, and is used here under the
// GPL-3.0-or-later of this project as that licence permits:
//   libavcodec/dcaenc.c — Copyright (C) 2008-2012 Alexander E. Patrakov,
//     2010 Benjamin Larsson, 2011 Xiang Wang
//   libavcodec/dcaenc.h — Copyright (C) 2008-2012 Alexander E. Patrakov
// What was taken and what was changed is recorded in docs/provenance.md.

// 48 kHz 5.1 core. See State::jnd_from_power and calc_masking.
// One lane owns a chain: changing the order of the integer adds changes the
// stream.
#include "../gpu/runtime.hpp"
namespace {
struct Tables {
  int auf[25][256], add[256], spectrum[8], window[512], levels[2048],
      plan[1728], order[5];
};
struct Context {
  Tables *t{};
  int *power{}, *den{}, *u{}, *out{};
  int cap{}, *pcm{};
  Transfer io;
};
// Port of hz-dca/src/mdct.rs (see that file for the FFmpeg attribution).
// Fixed-point rounding and the original split-radix evaluation order.
__device__ int2 cm(int2 a, int r, int i) {
  return make_int2(
      int(((long long)a.x * r - (long long)a.y * i + 0x40000000) >> 31),
      int(((long long)a.x * i + (long long)a.y * r + 0x40000000) >> 31));
}
__device__ int windowed(int x, int c) {
  return int((((long long)x * c + 0x80000000LL) >> 32) + 8) >> 4;
}
__device__ int power(int c, const Tables *t) {
  int x = c < 0 ? -c : c, idx = 0;
#pragma unroll
  for (int i = 1024; i; i >>= 1)
    idx += t->levels[idx + i] >= x ? i : 0;
  if (x <= 0)
    idx = 2047;
  return t->add[0] - idx;
}
__global__ void mdct(const Tables *t, const int *pcm, int *p) {
  __shared__ int2 z[128];
  __shared__ int data[512];
  int j = blockIdx.x, i = threadIdx.x;
  int ch = t->order[j % 5], first = (j / 10) * 512 + 128 + 256 * ((j / 5) % 2);
  for (int k = i; k < 512; k += 128)
    data[k] = windowed(pcm[(first + k) * 6 + ch], t->window[k]);
  __syncthreads();
  int k = i * 2;
  int re =
      (-data[128 + k] + (k < 128 ? data[127 - k] : -data[639 - k]) + 32) >> 6;
  int im =
      ((k < 128 ? -data[384 + k] : data[k - 128]) - data[383 - k] + 32) >> 6;
  const int *w = t->plan + 128 + 2 * i;
  int2 b = cm(make_int2(re, im), w[0], w[1]);
  z[t->plan[i]] = make_int2(b.y, b.x);
  __syncthreads();
#pragma unroll
  for (int s = 0; s < 7; s++) {
    if (i < 64) {
      const int *op = t->plan + 384 + (64 * s + i) * 3;
      int a = op[0];
      if (a >= 0) {
        int2 x = z[a];
        if (s == 0) {
          int2 y = z[a + 1];
          z[a] = make_int2(x.x + y.x, x.y + y.y);
          z[a + 1] = make_int2(x.x - y.x, x.y - y.y);
        } else {
          int q = (2 << s) / 4;
          int2 y = z[a + q], v = z[a + 2 * q], u = z[a + 3 * q];
          if (op[1] != 0 || op[2] != 0) {
            v = cm(v, op[1], -op[2]);
            u = cm(u, op[1], op[2]);
          }
          int r = u.x + v.x, h = u.y + v.y, l = v.y - u.y, m = u.x - v.x;
          z[a] = make_int2(x.x + r, x.y + h);
          z[a + q] = make_int2(y.x + l, y.y + m);
          z[a + 2 * q] = make_int2(x.x - r, x.y - h);
          z[a + 3 * q] = make_int2(y.x - l, y.y - m);
        }
      }
    }
    __syncthreads();
  }
  int2 out = cm(z[i], w[1], w[0]);
  p[256 * j + 2 * i] = power(out.y, t);
  p[256 * j + 255 - 2 * i] = power(out.x, t);
}
__device__ __forceinline__ int sumcb(int a, int b, const int *lut) {
  return max(a, b) + lut[min(abs(a - b), 255)];
}
// Each block processes four windows. Each wave computes 25 denominators.
__global__ void denominators(const Tables *t, const int *p, int *den,
                             int count) {
  __shared__ int lut[256], signal[4][256];
  int i = threadIdx.x, w = i / 32, f = i % 32, j = blockIdx.x * 4 + w;
  lut[i] = t->add[i];
  lut[i + 128] = t->add[i + 128];
  if (j < count) {
#pragma unroll
    for (int k = f; k < 256; k += 32)
      signal[w][k] = p[j * 256 + k];
  }
  __syncthreads();
  if (j >= count || f >= 25)
    return;
  int d = -1114;
#pragma unroll 8
  for (int k = 0; k < 256; k++)
    d = sumcb(d, signal[w][k] + t->auf[f][k], lut);
  den[j * 25 + f] = d;
}
__global__ void curves(const Tables *t, const int *den, int *u) {
  __shared__ int lut[256], d[25];
  int i = threadIdx.x, j = blockIdx.x;
  lut[i] = t->add[i];
  if (i < 25)
    d[i] = den[j * 25 + i];
  __syncthreads();
  int z = -2047;
#pragma unroll
  for (int f = 0; f < 25; f++)
    z = sumcb(z, t->auf[f][i] - d[f], lut);
  u[j * 256 + i] = -z + 1114 - 928;
}
__global__ void bands(const Tables *t, const int *u, int *out) {
  __shared__ int lut[256], curve[256];
  int i = threadIdx.x, j = blockIdx.x;
  lut[i] = t->add[i];
  __syncthreads();
  int a = -2047, b = -2047;
#pragma unroll
  for (int c = 0; c < 5; c++) {
    a = sumcb(a, u[(10 * j + c) * 256 + i], lut);
    b = sumcb(b, u[(10 * j + 5 + c) * 256 + i], lut);
  }
  curve[i] = min(2048, min(a, b));
  __syncthreads();
  if (i >= 32)
    return;
  int m = 2048;
  for (int k = 0; k < 8; k++) {
    if (i > 0)
      m = min(m, curve[8 * i - 4 + k] - t->spectrum[7 - k]);
    else if (k < 4)
      m = min(m, curve[k]);
    if (i < 31)
      m = min(m, curve[8 * i + 4 + k] - t->spectrum[k]);
    else if (k < 4)
      m = min(m, curve[252 + k]);
  }
  out[j * 32 + i] = m;
}
} // namespace
extern "C" void hz_free(Context *c) {
  if (!c)
    return;
  c->io.close();
  if (c->pcm)
    (void)hipFree(c->pcm);
  for (void *p : {(void *)c->t, (void *)c->power, (void *)c->den, (void *)c->u,
                  (void *)c->out})
    if (p)
      (void)hipFree(p);
  delete c;
}
extern "C" bool hz_new(Context **ptr, const int *auf, const int *add,
                       const int *spectrum, const int *win, const int *lev,
                       const int *plan, const int *order, int cap) {
  Context *c = new (std::nothrow) Context;
  *ptr = c;
  if (!c || cap < 1 || cap > 8192 || add[255] != 0)
    return false;
  c->cap = cap;
  Tables tables;
  memcpy(tables.auf, auf, sizeof tables.auf);
  memcpy(tables.add, add, sizeof tables.add);
  memcpy(tables.spectrum, spectrum, sizeof tables.spectrum);
  memcpy(tables.window, win, sizeof tables.window);
  memcpy(tables.levels, lev, sizeof tables.levels);
  memcpy(tables.plan, plan, sizeof tables.plan);
  memcpy(tables.order, order, sizeof tables.order);
  if (!c->io.init(cap * 12288, cap * 128))
    return false;
  CHECK(hipMalloc(&c->pcm, (1 + cap) * 12288));
  CHECK(hipMemsetAsync(c->pcm, 0, 12288, c->io.stream));
  CHECK(hipMalloc(&c->t, sizeof tables));
  if (!upload_table(c->t, &tables, sizeof tables, c->io.stream))
    return false;
  CHECK(hipMalloc(&c->power, cap * 10240));
  CHECK(hipMalloc(&c->den, cap * 1000));
  CHECK(hipMalloc(&c->u, cap * 10240));
  CHECK(hipMalloc(&c->out, cap * 128));
  return true;
}
extern "C" bool hz_start(Context *c, const int *p, int n) {
  if (n < 1 || n > c->cap)
    return false;
  auto stream = c->io.stream;
  if (!c->io.send(c->pcm + 3072, p, n * 12288))
    return false;
  mdct<<<10 * n, 128, 0, stream>>>(c->t, c->pcm, c->power);
  CHECK(hipGetLastError());
  denominators<<<(10 * n + 3) / 4, 128, 0, stream>>>(c->t, c->power, c->den,
                                                     10 * n);
  CHECK(hipGetLastError());
  curves<<<10 * n, 256, 0, stream>>>(c->t, c->den, c->u);
  CHECK(hipGetLastError());
  bands<<<n, 256, 0, stream>>>(c->t, c->u, c->out);
  CHECK(hipGetLastError());
  CHECK(hipMemcpyAsync(c->pcm, c->pcm + n * 3072, 12288,
                       hipMemcpyDeviceToDevice, stream));
  return c->io.receive(c->out, n * 128);
}
extern "C" bool hz_wait(Context *c, int *o, int n) {
  return n > 0 && n <= c->cap && c->io.finish(o, n * 128);
}

// Port of src/adpcm.rs, libavcodec/dcaadpcm.c, dcaadpcm.h
// Copyright (C) 2017 Daniil Cherednik, LGPL-2.1-or-later.
// Applied under GPL-3.0-or-later, see docs/provenance.md.
namespace {
struct PredictorSearch {
  Transfer io;
  int *coeff{}, *input{}, *index{};
};
// One block per band. The 15 distinct autocorrelations are shared by all
// 4096 candidates. The 12 low bits preserve the first index on a tie.
__global__ void predictors(const int *coeff, const int *input, int *index) {
  const int b = blockIdx.x, id = threadIdx.x;
  __shared__ long long corr[15];
  __shared__ int x[20], shift;
  __shared__ unsigned long long scores[256];
  input += 20 * b;
  if (!id) {
    unsigned used = 1;
    for (int i = 0; i < 20; i++)
      used |= input[i] < 0 ? 0u - unsigned(input[i]) : unsigned(input[i]);
    shift = max(0, 20 - __clz(used));
  }
  __syncthreads();
  if (id < 20)
    x[id] = shift ? int(((long long)input[id] + (1LL << (shift - 1))) >> shift)
                  : input[id];
  __syncthreads();
  if (id < 15) {
    int i = 0, j = id;
    while (j >= 5 - i) {
      j -= 5 - i;
      i++;
    }
    j += i;
    long long v = 0;
#pragma unroll
    for (int n = 0; n < 16; n++)
      v += (long long)x[4 + n - i] * x[4 + n - j];
    corr[id] = v;
  }
  __syncthreads();
  unsigned long long best = ~0ULL;
  for (int k = id; k < 4096; k += 256) {
    long long p = 0, q = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
      p += corr[1 + i] * coeff[i * 4096 + k];
#pragma unroll
    for (int i = 0; i < 10; i++)
      q += corr[5 + i] * coeff[(i + 4) * 4096 + k];
    long long e =
        corr[0] - 2LL * int((p + 4096) >> 13) + int((q + (1LL << 25)) >> 26);
    unsigned long long key = ((unsigned long long)(e < 0 ? -e : e) << 12) | k;
    best = best < key ? best : key;
  }
  scores[id] = best;
  for (int w = 128; w; w >>= 1) {
    __syncthreads();
    if (id < w && scores[id + w] < scores[id])
      scores[id] = scores[id + w];
  }
  if (!id)
    index[b] = scores[0] & 4095;
}
} // namespace
extern "C" bool pred_new(PredictorSearch **out, const int *coeff) {
  auto p = new (std::nothrow) PredictorSearch;
  *out = p;
  if (!p || !p->io.init(160 * 20 * 4, 160 * 4))
    return false;
  CHECK(hipMalloc(&p->input, 160 * 20 * 4));
  CHECK(hipMalloc(&p->index, 160 * 4));
  CHECK(hipMalloc(&p->coeff, 14 * 4096 * 4));
  return upload_table(p->coeff, coeff, 14 * 4096 * 4, p->io.stream);
}
extern "C" bool pred_run(PredictorSearch *p, const int *x, int *index) {
  if (!p->io.send(p->input, x, 160 * 20 * 4))
    return false;
  predictors<<<160, 256, 0, p->io.stream>>>(p->coeff, p->input, p->index);
  CHECK(hipGetLastError());
  return p->io.receive(p->index, 160 * 4) && p->io.finish(index, 160 * 4);
}
extern "C" void pred_free(PredictorSearch *p) {
  if (!p)
    return;
  p->io.close();
  if (p->input)
    (void)hipFree(p->input);
  if (p->index)
    (void)hipFree(p->index);
  if (p->coeff)
    (void)hipFree(p->coeff);
  delete p;
}
