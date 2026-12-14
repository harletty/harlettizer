# Native Opus encoder

`hz-opus` encodes 48 kHz CELT packets entirely in Rust with no Cargo
dependencies. The CLI still uses libopus. The Rust encoder is available
to the differential tests through a development dependency of `hz-iamf`.

## Supported profiles

Create one `hz_opus::Encoder` per substream and pass successive interleaved
`f32` buffers to `encode`. The returned packet borrows the encoder until
the next call. Use `lookahead()` for the pre-skip (312 samples per channel).
A full-scale sample has magnitude 1. The input check rejects non-finite
values and magnitudes above 2 before advancing state.

| Profile | Channels | Bitrate | Bandwidth |
| --- | ---: | ---: | --- |
| Mono | 1 | 96 kbit/s | Fullband |
| Stereo | 2 | 192 kbit/s | Fullband |
| Lfe | 1 | 24 kbit/s | Narrowband |

These are the IAMF defaults for the audio application, music signal,
complexity 10, constrained VBR and 24-bit input precision. Each call accepts
120, 240, 480, 960, 1920 or 2880 samples per channel. The last two sizes
pack two or three CELT frames into one packet. The encoder retains its
analysis, filter memories, energy prediction and VBR state across calls.

The implementation adapts the analysis and CELT encoder from
[opus1 0.3.0](https://github.com/RealEffect/opus1/tree/13eee3ecfd9fc9b6932a4d10a72f1d24d0140627)
to the local FFT, MDCT, pulse ranking and Rust packet writer. See the
[provenance ledger](provenance.md) and [BSD notice](../LICENSES/opus1.txt).
Two x86-64 SSE intrinsics reproduce libopus reciprocal estimates. The
`scalar` feature selects portable arithmetic on all targets.

## Reproduce the packet comparison

Run from the workspace root. The first command uses fixed fingerprints
and needs no C library. The second requires Linux, GCC, Make and the
[official 1.6.1 archive](https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz).
It checks the archive SHA-256, builds temporary shared libraries under
the Cargo target directory and runs the live tests against each build.

```sh
cargo test --locked -p hz-opus
bash scripts/opus-packets.sh /path/to/opus-1.6.1.tar.gz
```

The reference is floating-point libopus 1.6.1 with implicit floating-point
contraction disabled. One build disables intrinsics and runtime dispatch.
On x86-64 the second enables the usual CPU dispatch, including explicit
fused operations in AVX2 correlation. The Rust and C encoders use the same
CPU for each comparison. Other builds can produce different bytes even at
the same version. In particular, the CachyOS znver4 package differs on this
corpus. The live audio test is opt-in so an arbitrary system library cannot
be mistaken for either reference. To check a local library explicitly, run

```sh
cargo test --release --locked -p hz-iamf --features opus --lib native_audio_matches_libopus -- --ignored
```

The comparison checks the lookahead, CELT mode, complete packet and
`OPUS_GET_FINAL_RANGE` after every call. Each build covers

- 20,160 packets from three profiles, six fixed durations plus one changing
  duration sequence, twelve signals and 80 successive calls per stream.
  Signals include tones, impulses, deterministic noise, ramps, square
  waves, a sweep with attacks, stereo phase inversion, one silent channel,
  low levels around the silence threshold and transitions through silence.
- 144 additional packets of digital zero, eight per profile and duration.

The result applies to those streams and configurations. Arbitrary bitrates,
SILK, hybrid mode and a full IAMF file comparison on real programmes remain
outside this test. Keep the production encoder in place until those cases
needed by the CLI have been checked.

## Component checks

- A separate scalar test exercises the stages that handle nonzero audio.
  It compares floating-point bit patterns after pre-emphasis, forward MDCT,
  band energy analysis and normalisation on 128 synthetic inputs across all
  four transform sizes, including long and interleaved short blocks.
- The entropy test checks the range and the whole and fractional bit counts
  after each of 96 operations in 256 sequences. It checks clipped Laplace
  residuals and the final bytes after patching initial flags and shrinking
  the buffer. A further 384 vectors exercise pulse search, signed pulse
  indexing and the encoded bytes, including silence and tied scores.

The scalar tests use fixed fingerprints of the reference output in the
ordinary test suite. For a direct comparison, the optional Linux driver
below emits every value from the upstream functions and the Rust test
checks them in order. The C driver is only test glue. Cargo never builds it.
The test uses the same filter memory across cases to exercise continuity.

For a direct component comparison, unpack the same archive on a
little-endian Linux host with a C compiler and GNU-compatible linker.

```sh
bash scripts/opus-reference.sh /path/to/opus-1.6.1
```
