// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#if defined(HZ_CUDA)
#include "cuda.hpp"
#define HZ_BACKEND "CUDA"
#else
#include <hip/hip_runtime.h>
#define HZ_BACKEND "HIP"
#endif
#include <new>
// A failed call is consumed here: a runtime that keeps the last error would
// otherwise hand it to the next hipGetLastError, after the caller fell back.
#define CHECK(x)                                                               \
  do {                                                                         \
    hipError_t e = (x);                                                        \
    if (e != hipSuccess) {                                                     \
      fprintf(stderr, HZ_BACKEND " %s:%d: %s\n", __FILE__, __LINE__,           \
              hipGetErrorString(e));                                           \
      (void)hipGetLastError();                                                 \
      return false;                                                            \
    }                                                                          \
  } while (0)
namespace {
// The history walker is one block of 16 lanes. Every lane participates.
// The NVIDIA intrinsics take the active half-warp mask explicitly.
#if defined(HZ_CUDA) || defined(__HIP_PLATFORM_NVIDIA__)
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

// Enqueue initial tables on the consuming stream. CUDA can return from
// a pageable host-to-device copy before the DMA completes and a nonblocking
// stream does not wait on the default stream. Fence once at initialisation
// while the caller still owns the source table.
inline bool upload_table(void *dst, const void *src, size_t bytes,
                         hipStream_t stream) {
  CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream));
  CHECK(hipStreamSynchronize(stream));
  return true;
}

// Cache one fixed-shape command list per stream. The stream and every
// pointer in the captured commands belong to the same slot. Transfers into
// pinned input and the host-visible completion event stay outside capture.
struct Replay {
  hipGraphExec_t exec{};
  bool disabled{};
  template <class Submit> bool run(hipStream_t stream, Submit submit) {
    if (disabled)
      return submit();
    if (!exec) {
      auto rc = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
      if (rc != hipSuccess) {
        (void)hipGetLastError();
        disabled = true;
        return submit();
      }
      hipGraph_t graph{};
      bool ok = submit();
      rc = hipStreamEndCapture(stream, &graph);
      if (ok && rc == hipSuccess && graph)
        rc = hipGraphInstantiateWithFlags(&exec, graph, 0);
      if (graph)
        (void)hipGraphDestroy(graph);
      if (!ok || rc != hipSuccess || !exec) {
        (void)hipGetLastError();
        disabled = true;
        return submit();
      }
    }
    CHECK(hipGraphLaunch(exec, stream));
    return true;
  }
  void close() {
    if (exec)
      (void)hipGraphExecDestroy(exec);
  }
};

struct Transfer {
  hipStream_t stream{};
  void *host_in{}, *host_out{};
  bool init(size_t in, size_t out, bool mapped = false) {
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    CHECK(hipHostMalloc(&host_in, in));
#if defined(HZ_CUDA)
    CHECK(cudaHostAlloc(&host_out, out,
                        mapped ? cudaHostAllocMapped : cudaHostAllocDefault));
#else
    (void)mapped;
    CHECK(hipHostMalloc(&host_out, out));
#endif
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
