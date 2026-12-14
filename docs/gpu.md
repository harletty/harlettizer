# Optional GPU acceleration for offline encoding

The default build runs on CPU and has no GPU dependencies. The Linux HIP
backend is experimental. It requires an AMD GPU, ROCm with clang++, and the
ROCm runtime. Even CPU commands in a HIP-enabled binary require the dynamic
loader to find libamdhip64. Keep the standard binary for machines without it.

## Build and run

```sh
cargo build --locked --release -p hz-cli --features hip
./target/release/harlettizer encode --gpu hip --cluster 16 input.atmos --out audio.thd
./target/release/harlettizer dts --gpu hip input.atmos --out audio.dtshd
./target/release/harlettizer ac3 --eac3 --joc --bitrate 768 --gpu hip input.atmos --out audio.ec3
```

The build uses `ROCM_PATH=/opt/rocm` and `HZ_ARCH=native` unless overridden.
For example, set `HZ_ARCH=gfx1201` when targeting a Radeon RX 9070 XT.
Use `--features opus,hip` to also include the optional Opus encoder.

Each invocation must select `--gpu hip`. There is no automatic device
selection based on detection, a config file or a saved experiment setting.
Existing library constructors keep their CPU behaviour. The opt-in library
entry points are `Encoder::new_accelerated` for MLP, `with_accelerated_threads`
for DTS and `estimate::Ahead` for JOC. Each codec crate has its own `hip`
feature. The CLI enables all three together.

## Scope and correctness

* TrueHD uses 40-sample blocks. The device evaluates speculative IIR
  histories, selects filters, reconstructs the winning residuals and packs
  the entropy payload. Results are published in mapped host buffers after
  a completion event. The CPU schedules intervals and writes the stream.
  Full search can queue 36 extra intervals (3.84 s at 48 kHz), in batches
  of up to 12. This trades memory and first-output latency for throughput.
  Fast effort limits the extra queue to two. An unusable packet causes
  the whole interval to be recomputed on CPU.
* DTS batches core masking calculations. The CPU still encodes frames.
* JOC overlaps QMF and fitting calculations with the CPU. Stepped fits
  can fetch the synthesis basis on demand. Plain AC-3 and E-AC-3 without
  JOC do not accept this option.

An explicit request with a missing backend or unsupported initial
configuration fails. A device or allocation failure during encoding can
terminate the job. Discard partial output on error and rerun on CPU.

Add `--gpu-verify` to an accelerated command to check intermediate results
against CPU computations. It adds substantial work. For a hardware check
of complete streams, including both normal and verification modes, run

```sh
cargo test --locked --release -p hz-cli --features hip --test acceleration -- --ignored --test-threads=1
```

When qualifying a device or compiler, encode identical inputs with identical
options on the reference CPU binary and with the backend enabled. Compare
the elementary streams byte for byte, including the last partial interval.
Decoded PCM equality alone cannot detect a change of codebook or filter.

## Backend boundary

Rust scheduling and bitstream assembly use `cfg(hz_gpu)`. Each codec calls a
small C ABI in its own `kernel.hip`. The shared build script in `crates/gpu`
selects the native compiler and libraries. Its `runtime.hpp` centralises
common transfers, completion flags and lane intrinsics. No other backend
is selectable yet.

For NVIDIA, first try compiling the same HIP sources with hipcc targeting
NVCC. Add a separate build selection and link configuration. Keep the
16-lane history exchange within the active half warp, test visibility of
mapped host writes after events and preserve integer shifts, the order of
floating-point reductions, ties and rounding. Disable FP contraction and
fast math. Qualify against the same CPU byte comparisons before enabling
that backend. OpenCL or Vulkan can reuse the host ABI and tests but need
their own kernels, buffer management and synchronisation.
