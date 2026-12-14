# Native Opus encoder

`hz-opus` is a dependency-free Rust port in progress. The CLI continues to
use libopus for all Opus packets. Only tests in `hz-iamf` depend on the new
crate. The reference is the floating-point version of libopus 1.6.1.

## What is checked

- The packet API accepts streams consisting entirely of digital zero.
  It rejects other input before changing state. The live test uses the
  same libopus wrapper as the CLI at 48 kHz, music, complexity 10, VBR,
  24-bit input, mono at 96 kbit/s, stereo at 192 kbit/s and narrowband
  LFE at 24 kbit/s. It checks lookahead, packet bytes and final range for
  eight consecutive packets at each of 120, 240, 480, 960, 1920 and
  2880 samples per channel, for a total of 144 packets.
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
These are component tests. They do not measure quality or establish
packet parity for nonzero audio.

## Reproduction

Run from the workspace root. Only the second command needs the installed
libopus development package. Use version 1.6.1 to reproduce the baseline.

```sh
cargo test --locked -p hz-opus
cargo test --locked -p hz-iamf --features opus native_zero_streams_match_libopus
```

For direct scalar checks, unpack the
[1.6.1 release](https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz)
on a little-endian Linux host with a C compiler and GNU-compatible linker.
The archive SHA-256 is
`6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1`.
The driver compiles the original sources outside Cargo with floating-point
contraction disabled and no architecture-specific dispatch.

```sh
bash scripts/opus-reference.sh /path/to/opus-1.6.1
```

## Remaining work before optimisation

First target the default 960-sample music frame. Port delay compensation,
input filtering, pitch and transient decisions, psychoacoustic analysis,
VBR and bit allocation, energy quantisation, band partitioning and stereo
coupling. Connect the stages to the packet writer. Cover alternate frame
sizes and rates, mode transitions, SILK and hybrid coding where selected.

Compare every packet and final range for continuous streams of impulses,
tones, noise, stereo pairs, LFE, silence transitions, transients and real
programmes, including start and end trimming. Check complete IAMF output
for beds and objects. Keep the current encoder available for differential
tests. Investigate differences between scalar and CPU-dispatched libopus
separately. Require byte equality at the same settings before optimising
or switching the CLI.
