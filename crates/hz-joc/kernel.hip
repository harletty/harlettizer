// SPDX-License-Identifier: GPL-3.0-or-later
//
// Carries material ported from the `eac3` crate of harletty-bridge
// (https://github.com/harletty/harletty-bridge, tag v0.9.0) — Copyright (c)
// its authors — under the Apache License, Version 2.0, whose text is
// reproduced in LICENSES/Apache-2.0.txt.
// What was taken and what was changed is recorded in docs/provenance.md.

// QMF synthesis in the arithmetic order of src/qmf.rs. Each FFT takes a
// wave of 32 work items. Two frames of history remain device-resident.
#include "../gpu/runtime.hpp"
namespace {
struct Tables {
  float2 a[64], b[64], u[64], w[32];
  float h[640];
  float2 pack[64], alpha[64], beta[64];
  int band[64];
  double root[1536];
};
struct Slot {
  hipEvent_t ready{};
  bool cached{};
  double *targets{};
  float *raw{}, *prefetch{};
  double *weights{}, *out{};
  float *in{};
  int m{}, count{};
};
struct Joc {
  bool reuse{};
  hipStream_t stream{};
  Tables *t{};
  float *slots{}, *ring{};
  double *out{}, *suffix{};
  float *objects{};
  int count{};
  int m{}, stride{}, phase{};
};
// Full analysis for the core and objects. PCM and subband slots use the
// same two-frame circular layout. No subbands cross the host boundary.
__global__ void analyse(const Tables *t, const float *pcm, float *slots,
                        int phase, int channels) {
  __shared__ float2 z[64];
  int ch = blockIdx.x / 24, k = blockIdx.x % 24, i = threadIdx.x;
  for (int m = i; m < 64; m += 32) {
    float a = -0.0f, b = -0.0f;
#pragma unroll
    for (int q = 0; q < 5; q++) {
      int n = 128 * q + 2 * m;
      int at = (phase + k + 1) * 64 - 1 - n;
      auto in = pcm + ((at < 0 ? 1 : at / 1536) * channels + ch) * 1536;
      int idx = (at + 1536) % 1536;
      a += in[idx] * t->h[n];
      b += in[idx - 1] * t->h[n + 1];
    }
    float2 w = t->pack[m];
    z[__brev((unsigned)m) >> 26] =
        make_float2(a * w.x - b * w.y, a * w.y + b * w.x);
  }
  __syncthreads();
#pragma unroll
  for (int h = 1; h <= 32; h *= 2) {
    int a = i / h * (2 * h) + i % h, b = a + h;
    float2 l = z[a], v = z[b], w = t->w[(i % h) * (32 / h)];
    float re = v.x * w.x - v.y * w.y, im = v.x * w.y + v.y * w.x;
    z[a] = make_float2(l.x + re, l.y + im);
    z[b] = make_float2(l.x - re, l.y - im);
    __syncthreads();
  }

  auto dst = slots + ((phase / 24 * channels + ch) * 24 + k) * 128;
  for (int j = i; j < 64; j += 32) {
    float2 v = z[j], u = z[63 - j], a = t->alpha[j], b = t->beta[j];
    dst[j] = a.x * v.x - a.y * v.y + b.x * u.x - b.y * (-u.y);
    dst[j + 64] = a.x * v.y + a.y * v.x + b.x * (-u.y) + b.y * u.x;
  }
}
// Compute the span over the two most recent subband frames. The first 15
// entries per cell are triangular, followed by five products and one energy per
// object.
__global__ void products(const float *slots, double *stats, int channels,
                         int phase, bool reuse) {
  int t = blockIdx.x, b = blockIdx.y, j = blockIdx.z * 32 + threadIdx.x;
  int width = 15 + (channels - 5) * 6;
  if (j >= width)
    return;
  // The next window starts 24 slots later. Its first 12 slots were
  // copied from the preceding lookahead on this stream.
  if (reuse && t < 12)
    return;
  int a = 0, c = j;
  if (j < 15) {
    while (c > a) {
      c -= ++a;
    }
  } else {
    a = 5 + (j - 15) / 6;
    c = (j - 15) % 6;
    if (c == 5)
      c = a;
  }
  const int start[] = {0, 1, 2, 3, 4, 6, 8, 11, 14, 18, 23, 35, 64};
  int at = (phase + 24 + t) % 48;
  const float *x = slots + ((at / 24 * channels + a) * 24 + at % 24) * 128;
  const float *y = slots + ((at / 24 * channels + c) * 24 + at % 24) * 128;
  double v = 0;
  for (int k = start[b]; k < start[b + 1]; k++)
    v += double(x[k]) * y[k] + double(x[k + 64]) * y[k + 64];
  stats[(t * 12 + b) * width + j] = v;
}
// Accumulate the common 12-slot lookahead once, then append each
// earlier slot in reverse order exactly as in SteepBand::lay.
__global__ void suffixes(const double *cells, int width, double *dst) {
  int band = blockIdx.y, j = 32 * blockIdx.x + threadIdx.x;
  if (j >= width)
    return;
  double sum = 0.;
  for (int t = 24; t < 36; t++)
    sum += cells[(12 * t + band) * width + j];
  for (int t = 24; t >= 1; t--) {
    if (t < 24)
      sum += cells[(12 * t + band) * width + j];
    dst[(24 * band + t - 1) * width + j] = sum;
  }
}
template <class T> __device__ inline T column(T v, int i) {
#if defined(HZ_CUDA) || defined(__HIP_PLATFORM_NVIDIA__)
  return __shfl_sync(0xffffffffu, v, i, 32);
#else
  return __shfl(v, i, 32);
#endif
}
__global__ void score_steps(const double *suffix, int width, double *scores) {
  const int band = blockIdx.y, split = blockIdx.x + 1, lane = threadIdx.x;
  const double *sums = suffix + (band * 24 + split - 1) * width;
  // Lanes 0..4 hold the five matrix columns. The next lanes hold
  // one RHS each. All lanes participate through back substitution.
  int obj = lane - 5;
  bool active = obj >= 0 && 15 + 6 * obj < width;
  const double *g = sums + 15 + 6 * (active ? obj : 0);
  double v[5], trace = -0., x[5] = {};
#pragma unroll
  for (int i = 0; i < 5; i++) {
    trace += sums[i * (i + 1) / 2 + i];
    int k = i >= lane ? i * (i + 1) / 2 + lane : lane * (lane + 1) / 2 + i;
    v[i] = lane < 5 ? sums[k] : g[i];
  }
  double ridge = double(1e-5f) * trace / 5. + 1e-12;
#pragma unroll
  for (int i = 0; i < 5; i++)
    if (i == lane)
      v[i] += ridge;
#pragma unroll
  for (int i = 0; i < 5; i++) {
    // The pivot column breaks ties in favour of the last row, as on CPU.
    int p = i;
    double largest = fabs(v[i]);
#pragma unroll
    for (int j = i + 1; j < 5; j++)
      if (fabs(v[j]) >= largest) {
        p = j;
        largest = fabs(v[j]);
      }
    p = column(p, i);
#pragma unroll
    for (int j = i + 1; j < 5; j++)
      if (p == j) {
        double tmp = v[i];
        v[i] = v[j];
        v[j] = tmp;
      }
    double d = column(v[i], i);
    if (fabs(d) < 1e-30)
      continue;
#pragma unroll
    for (int j = i + 1; j < 5; j++) {
      double f = 0.;
      if (lane == i)
        f = v[j] / d;
      f = column(f, i);
      v[j] -= f * v[i];
    }
  }
#pragma unroll
  for (int i = 4; i >= 0; i--) {
    double d = column(v[i], i);
    if (fabs(d) < 1e-30)
      continue;
    double dot = -0.;
#pragma unroll
    for (int j = i + 1; j < 5; j++)
      dot += column(v[i], j) * x[j];
    x[i] = (v[i] - dot) / d;
  }
  if (!active)
    return;
  double linear = -0., quadratic = 0;
#pragma unroll
  for (int i = 0; i < 5; i++) {
    double row = -0.;
#pragma unroll
    for (int j = 0; j < 5; j++) {
      int k = i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i;
      row += sums[k] * x[j];
    }
    linear += x[i] * g[i];
    quadratic += x[i] * row;
  }
  double err = g[5] - 2. * linear + quadratic;
  scores[(obj * 12 + band) * 24 + split - 1] = err >= 0. ? err : 0.;
}

__global__ void inverse(const Tables *t, const float *slots, float *ring,
                        int phase) {
  __shared__ float2 z[64];
  int i = threadIdx.x, col = blockIdx.x / 24, k = blockIdx.x % 24;
  const float *x = slots + ((col / 12) * 24 + k) * 128;
#pragma unroll
  for (int r = 0; r < 2; r++) {
    int j = i + 32 * r, mirror = 63 - j;
    float vr = 0, vi = 0, mr = 0, mi = 0;
    if (t->band[j] == col % 12) {
      vr = x[j];
      vi = x[j + 64];
    }
    if (t->band[mirror] == col % 12) {
      mr = x[mirror];
      mi = x[mirror + 64];
    }
    float2 a = t->a[j], b = t->b[mirror];
    float pr = b.x * mr - b.y * mi, pi = b.x * mi + b.y * mr;
    z[__brev((unsigned)j) >> 26] =
        make_float2(a.x * vr - a.y * vi + pr, a.x * vi + a.y * vr - pi);
  }
  __syncthreads();
#pragma unroll
  for (int h = 1; h <= 32; h *= 2) {
    int a = i / h * (2 * h) + i % h, b = a + h;
    float2 l = z[a], v = z[b], w = t->w[(i % h) * (32 / h)];
    float re = v.x * w.x - v.y * w.y, im = v.x * w.y + v.y * w.x;
    z[a] = make_float2(l.x + re, l.y + im);
    z[b] = make_float2(l.x - re, l.y - im);
    __syncthreads();
  }
  float *y = ring + (col * 48 + phase + k) * 128;
#pragma unroll
  for (int j = i; j < 64; j += 32) {
    float2 u = t->u[j], v = z[j];
    y[2 * j] = v.x * u.x - v.y * u.y;
    y[2 * j + 1] = -(v.x * u.y + v.y * u.x);
  }
}
// Only the 1536 samples under the Hann window are ever needed. Even
// the earliest of their ten taps fits inside the two resident frames.
__global__ void weigh(const Tables *t, const float *ring, double *out,
                      float *raw, int phase, int stride) {
  int col = blockIdx.y, n = blockIdx.x * 128 + threadIdx.x;
  int at = (phase + 24) * 64 + 1056 + n, k = at / 64, s = at % 64;
  const float *v = ring + col * 48 * 128;
  float sum = 0;
#pragma unroll
  for (int g = 0; g < 5; g++) {
    int t0 = (k - 2 * g) % 48, t1 = (k - 2 * g - 1) % 48;
    float a = v[t0 * 128 + s] * t->h[g * 128 + s] +
              v[t1 * 128 + s + 64] * t->h[g * 128 + 64 + s];
    sum = g == 0 ? a : sum + a;
  }
  raw[n * 60 + col] = sum;
  out[n * stride + col] = t->root[n] * (double)sum;
  // Each fit writes the entire padded row on the consuming stream.
  // Never clear a slot concurrently on the default stream.
  if (col < 4)
    out[n * stride + 60 + col] = 0.0;
}

__global__ void targets(const Tables *t, const float *objects, double *dest,
                        int phase, int count) {
  int o = blockIdx.y, i = 128 * blockIdx.x + threadIdx.x;
  // 1056 samples into the two-frame span, less the 577 sample synthesis delay.
  int at = (i + 479 + (phase ? 0 : 1536)) % 3072;
  dest[o * 1536 + i] =
      t->root[i] *
      (double)objects[(at / 1536 * (count + 5) + 5 + o) * 1536 + at % 1536];
}
__global__ void gram(const double *v, int m, int stride, double *dst,
                     const double *target, int from) {
  int a = blockIdx.y, b = blockIdx.x * 32 + threadIdx.x;
  if (b >= m || (a < m && b < a))
    return;
  double z = -0.0;
#pragma unroll 16
  for (int k = from; k < 1536; k++)
    z += (a < m ? v[k * stride + a] : target[(a - m) * 1536 + k]) *
         v[k * stride + b];
  dst[a * m + b] = z;
  if (a < m)
    dst[b * m + a] = z;
}
} // namespace
extern "C" bool joc_new(Joc **ptr, int m, int count, const float *tables,
                        const int *band, const double *roots) {
  Joc *c = new (std::nothrow) Joc;
  *ptr = c;
  if (!c || count < 1 || count > 15 || m != 60)
    return false;
  c->m = m;
  c->stride = (m + 7) & ~7;
  Tables t;
  static_assert(offsetof(Tables, band) == 1472 * 4);
  memcpy(&t, tables, 1472 * 4);
  memcpy(t.band, band, 256);
  memcpy(t.root, roots, 1536 * 8);
  c->count = count;
  size_t in = (5 + count) * 1536 * 4,
         out =
             (m * (m + count) + 36 * 12 * (15 + count * 6) + count * 12 * 24) *
             8;

  CHECK(hipMalloc(&c->objects, 2 * in));
  CHECK(hipStreamCreateWithFlags(&c->stream, hipStreamNonBlocking));
  CHECK(hipMemsetAsync(c->objects, 0, 2 * in, c->stream));
  CHECK(hipMalloc(&c->t, sizeof t));
  if (!upload_table(c->t, &t, sizeof t, c->stream))
    return false;
  CHECK(hipMalloc(&c->slots, 4 * in));
  CHECK(hipMalloc(&c->ring, m * 48 * 128 * 4));
  CHECK(hipMemsetAsync(c->ring, 0, m * 48 * 128 * 4, c->stream));
  CHECK(hipMalloc(&c->out, out));
  CHECK(hipMalloc(&c->suffix, 12 * 24 * (15 + 6 * count) * sizeof(double)));

  return true;
}
extern "C" float *joc_input(Slot *p) { return p->in; }
extern "C" bool joc_start(Joc *c, bool fit, Slot *slot, bool prefetch) {
  if (c->m != slot->m || c->count != slot->count)
    return false;
  auto s = c->stream;
  auto weights = slot->weights;
  int m = c->m, d = c->stride;
  int ch = 5 + c->count, size = ch * 1536;

  CHECK(hipMemcpyAsync(c->objects + (c->phase ? size : 0), slot->in, size * 4,
                       hipMemcpyHostToDevice, s));
  analyse<<<ch * 24, 32, 0, s>>>(c->t, c->objects, c->slots, c->phase, ch);
  CHECK(hipGetLastError());
  int w = 15 + 6 * c->count;
  inverse<<<24 * m, 32, 0, s>>>(c->t, c->slots + (c->phase ? 2 * size : 0),
                                c->ring, c->phase);
  CHECK(hipGetLastError());
  if (fit) {
    auto cells = c->out + (m + c->count) * m;
    if (c->reuse) {
      CHECK(hipMemcpyAsync(cells, cells + 24 * 12 * w,
                           12 * 12 * w * sizeof(double),
                           hipMemcpyDeviceToDevice, s));
    }
    products<<<dim3(36, 12, (w + 31) / 32), 32, 0, s>>>(c->slots, cells, ch,
                                                        c->phase, c->reuse);
    CHECK(hipGetLastError());

    suffixes<<<dim3((w + 31) / 32, 12), 32, 0, s>>>(cells, w, c->suffix);
    CHECK(hipGetLastError());
    score_steps<<<dim3(24, 12), 32, 0, s>>>(c->suffix, w, cells + 36 * 12 * w);
    CHECK(hipGetLastError());
    weigh<<<dim3(12, m), 128, 0, s>>>(c->t, c->ring, weights, slot->raw,
                                      c->phase, d);
    CHECK(hipGetLastError());
    targets<<<dim3(12, c->count), 128, 0, s>>>(c->t, c->objects, slot->targets,
                                               c->phase, c->count);
    CHECK(hipGetLastError());
    gram<<<dim3((m + 31) / 32, m + c->count), 32, 0, s>>>(weights, m, d, c->out,
                                                          slot->targets, 0);
    CHECK(hipGetLastError());
    CHECK(hipMemcpyAsync(
        slot->out, c->out,
        ((m + c->count) * m + 36 * 12 * w + c->count * 12 * 24) * 8,
        hipMemcpyDeviceToHost, s));
  }
  slot->cached = fit && prefetch && slot->prefetch;
  if (slot->cached)
    CHECK(hipMemcpyAsync(slot->prefetch, slot->raw, 1536 * 60 * 4,
                         hipMemcpyDeviceToHost, s));
  CHECK(hipEventRecord(slot->ready, s));
  c->reuse = fit;
  c->phase = 24 - c->phase;
  return true;
}
extern "C" bool joc_wait(Slot *c, double *weights, double *g, double *cells,
                         double *scores, bool *blocked) {
  auto state = hipEventQuery(c->ready);
  if (blocked)
    *blocked = state == hipErrorNotReady;
  if (state == hipErrorNotReady) {
    CHECK(hipEventSynchronize(c->ready));
  } else {
    CHECK(state);
  }
  if (weights) {
    memcpy(weights, (double *)c->out + c->m * c->m, c->count * c->m * 8);
    memcpy(cells, c->out + (c->m + c->count) * c->m,
           36 * 12 * (15 + c->count * 6) * 8);
    memcpy(scores,
           c->out + (c->m + c->count) * c->m + 36 * 12 * (15 + 6 * c->count),
           c->count * 12 * 24 * 8);
    memcpy(g, c->out, c->m * c->m * 8);
  }
  return true;
}
extern "C" void joc_free(Joc *c) {
  if (!c)
    return;
  if (c->stream) {
    (void)hipStreamSynchronize(c->stream);
    (void)hipStreamDestroy(c->stream);
  }
  if (c->t)
    (void)hipFree(c->t);
  if (c->slots)
    (void)hipFree(c->slots);
  if (c->ring)
    (void)hipFree(c->ring);

  if (c->objects)
    (void)hipFree(c->objects);
  if (c->suffix)
    (void)hipFree(c->suffix);
  if (c->out)
    (void)hipFree(c->out);
  delete c;
}

extern "C" bool joc_store(Slot **p, int m, int count) {
  auto c = new (std::nothrow) Slot;
  *p = c;
  if (!c || m != 60 || count < 1 || count > 15)
    return false;
  c->m = m;
  c->count = count;
  CHECK(hipHostMalloc(&c->prefetch, 1536 * 60 * 4));
  CHECK(hipMalloc(&c->targets, count * 1536 * 8));
  CHECK(hipEventCreateWithFlags(&c->ready, hipEventDisableTiming));
  CHECK(hipHostMalloc(&c->in, ((5 + count) * 1536) * 4));
  CHECK(hipHostMalloc(
      &c->out,
      ((m + count) * m + 36 * 12 * (15 + 6 * count) + count * 12 * 24) * 8));
  memset(c->in, 0, (5 + count) * 1536 * 4);
  CHECK(hipMalloc(&c->raw, 1536 * 60 * 4));
  CHECK(hipMalloc(&c->weights, 1536 * 64 * 8));

  return true;
}
extern "C" void joc_release(Slot *p) {
  if (!p)
    return;
  if (p->ready) {
    (void)hipEventSynchronize(p->ready);
    (void)hipEventDestroy(p->ready);
  }
  if (p->prefetch)
    (void)hipHostFree(p->prefetch);
  if (p->targets)
    (void)hipFree(p->targets);
  if (p->raw)
    (void)hipFree(p->raw);
  if (p->weights)
    (void)hipFree(p->weights);
  if (p->in)
    (void)hipHostFree(p->in);
  if (p->out)
    (void)hipHostFree(p->out);
  delete p;
}
// Copy the actual float result of synthesis, never a rounded double.
// Reapply the same Hann weights only if the host requests a refit.
extern "C" bool joc_fetch(Slot *p, double *out, int n, const double *roots) {
  if (n != 1536 * 64)
    return false;
  if (!p->cached) {
    CHECK(hipMemcpy(p->prefetch, p->raw, 1536 * 60 * 4, hipMemcpyDeviceToHost));
  }
  for (int i = 0; i < 1536; i++) {
    for (int j = 0; j < 60; j++)
      out[i * 64 + j] = roots[i] * (double)p->prefetch[i * 60 + j];
    for (int j = 60; j < 64; j++)
      out[i * 64 + j] = 0.;
  }
  return true;
}
