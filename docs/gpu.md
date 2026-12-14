# Optional GPU acceleration for offline encoding

The default build runs on CPU and has no GPU dependencies. Choose one
experimental Linux backend per binary. The dynamic loader must find its runtime
even for CPU commands. Keep the standard binary on machines without a runtime.

## Build and run

### AMD HIP

Use an AMD GPU, ROCm with clang++ and libamdhip64. The build uses
`ROCM_PATH=/opt/rocm` and `HZ_ARCH=native` unless overridden. For example,
set `HZ_ARCH=gfx1201` for a Radeon RX 9070 XT.

```sh
cargo build --locked --release -p hz-cli --features hip
./target/release/harlettizer encode --gpu hip --cluster 16 input.atmos --out audio.thd
./target/release/harlettizer dts --gpu hip input.atmos --out audio.dtshd
./target/release/harlettizer ac3 --eac3 --joc --bitrate 768 --gpu hip input.atmos --out audio.ec3
```

### NVIDIA CUDA (awaiting hardware validation)

Use a CUDA toolkit with NVCC, a compatible C++ host compiler, ar and
libcudart. The toolkit root defaults to `CUDA_PATH=/usr/local/cuda`.
No ROCm installation is needed. The default `HZ_CUDA_ARCH=sm_75`
builds a native image with embedded PTX for driver JIT. Set the architecture
explicitly for the target device when possible. A driver and device are
only needed for hardware tests and accelerated encoding.

```sh
export HZ_CUDA_ARCH=sm_86
cargo build --locked --release -p hz-cli --features cuda
cargo test --locked --release -p hz-cli --features cuda --test acceleration -- --include-ignored --test-threads=1
./target/release/harlettizer encode --gpu cuda --gpu-verify --cluster 16 input.atmos --out checked.thd
```

Use `--gpu cuda` for DTS and JOC in the same way.
Validate the hardware test and compare your own streams before relying on
this backend. The test that hides all devices exercises failure handling
and preservation of an existing output file.

### Optional TrueHD graph replay

Build with `--features hip,gpu-graphs` or `--features cuda,gpu-graphs` to
experiment with graph replay. This requires graph capture and instantiation
support in the selected toolkit. It remains off in ordinary backend builds.
The device kernels of a complete 12-interval batch can be recorded once
per slot and effort. Transfers into the slot and the completion event stay
outside capture. Short or irregular batches use direct submission, as
does a slot where capture or instantiation failed. Replay can add overhead,
especially on short files. Measure both builds on the target GPU.

### Selection

Use `--features opus,hip` or `--features opus,cuda` to include Opus.

Each accelerated invocation must select the compiled backend. Device
detection, config files and old experiment settings never enable it.
Existing library constructors keep their CPU behaviour. The opt-in library
entry points are `Encoder::new_accelerated` for MLP, `with_accelerated_threads`
for DTS and `estimate::Ahead` for JOC. Each codec crate has its own backend
features. The CLI enables the selected backend for all three together.

## Scope and correctness

* TrueHD uses 40-sample blocks. The device evaluates speculative IIR
  histories, selects filters, reconstructs the winning residuals and packs
  the entropy payload. Results are published in mapped host buffers after
  a completion event. The CPU schedules intervals and writes the stream.
  Both efforts can queue 36 extra restart intervals (3.84 s of audio at
  48 kHz), in batches of up to 12. This trades memory and first-output
  latency for throughput. Each slot holds its own pinned input, device
  workspace and mapped results. Slots are reused only after all readers
  have finished.
* Full search compares five choices per eligible interval. With
  `encode --fast`, an even restart compares the unfiltered mode with the
  fourth design. Its odd neighbour inherits that choice on the device.
  Both possible fits can be prepared for the neighbour before the choice
  is known. A short tail or effort change can split a pair. The CPU can
  reconstruct the choice from the saved training samples in that case.
  An unusable packet causes the whole interval to be recomputed on CPU.
  Matrix decisions, framing, checksums and output remain on CPU.
* DTS batches core masking calculations. With `dts --adpcm` the device also
  evaluates 4096 predictors per band on a separate stream and returns 160
  indices per 5.1 core frame (640 bytes). Equal scores favour the lower
  index. The CPU tests the prediction gain, allocates bits and reconstructs
  the history for the next frame. That dependency requires one completion
  per frame on the ADPCM path. XLL stays on the CPU.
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
cargo test --locked --release -p hz-mlp --features hip --lib gpu_effort_changes -- --ignored --test-threads=1
```

When qualifying a device or compiler, encode identical inputs with identical
options on the reference CPU binary and with the backend enabled. Compare
the elementary streams byte for byte, including the last partial interval.
Decoded PCM equality alone cannot detect a change of codebook or filter.

## Backend boundary

Rust scheduling and bitstream assembly use `cfg(hz_gpu)`. Each codec calls a
small C ABI in its own `kernel.hip`. The shared build script in `crates/gpu`
selects the native compiler and libraries. Its `runtime.hpp` centralises
common transfers, completion flags and lane intrinsics.

NVCC compiles the same kernel sources as CUDA C++ with the private adapter
in `cuda.hpp`. The 16-lane history exchange uses an explicit half-warp
mask. TrueHD maps the result buffer and waits for the completion event
before reading it. Both builds disable floating-point contraction. CUDA
also disables flush-to-zero and requests precise division and square root.
Keep the order of reductions, rounding and tie breaking unchanged when
modifying kernels.
