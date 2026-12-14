// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <new>
#define CHECK(x)                                                               \
  do {                                                                         \
    hipError_t e = (x);                                                        \
    if (e != hipSuccess) {                                                     \
      fprintf(stderr, "HIP %s:%d: %s\n", __FILE__, __LINE__,                   \
              hipGetErrorString(e));                                           \
      return false;                                                            \
    }                                                                          \
  } while (0)
namespace {
// The history walker is one block of 16 lanes. Every lane participates.
// The NVIDIA intrinsics take the active half-warp mask explicitly.
#ifdef __HIP_PLATFORM_NVIDIA__
constexpr unsigned completion_flags = hipEventDisableTiming;
__device__ inline int lane_read(int v, int i) {
  return __shfl_sync(0xffffu, v, i, 16);
}
__device__ inline unsigned lane_xor(unsigned v, int i) {
  return __shfl_xor_sync(0xffffu, v, i, 16);
}
__device__ inline bool lane_any(bool v) { return __any_sync(0xffffu, v); }
#else
constexpr unsigned completion_flags =
    hipEventDisableTiming | hipEventReleaseToSystem;
__device__ inline int lane_read(int v, int i) { return __shfl(v, i, 16); }
__device__ inline unsigned lane_xor(unsigned v, int i) {
  return __shfl_xor(v, i, 16);
}
__device__ inline bool lane_any(bool v) { return __any(v); }
#endif

struct Transfer {
  hipStream_t stream{};
  void *host_in{}, *host_out{};
  bool init(size_t in, size_t out) {
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    CHECK(hipHostMalloc(&host_in, in));
    CHECK(hipHostMalloc(&host_out, out));
    return true;
  }
  bool send(void *d, const void *src, size_t n) {
    memcpy(host_in, src, n);
    CHECK(hipMemcpyAsync(d, host_in, n, hipMemcpyHostToDevice, stream));
    return true;
  }
  bool receive(const void *src, size_t n) {
    CHECK(hipMemcpyAsync(host_out, src, n, hipMemcpyDeviceToHost, stream));
    return true;
  }
  bool finish(void *dst, size_t n) {
    CHECK(hipStreamSynchronize(stream));
    memcpy(dst, host_out, n);
    return true;
  }
  void close() {
    if (stream) {
      (void)hipStreamSynchronize(stream);
      (void)hipStreamDestroy(stream);
    }
    if (host_in)
      (void)hipHostFree(host_in);
    if (host_out)
      (void)hipHostFree(host_out);
  }
};
} // namespace
