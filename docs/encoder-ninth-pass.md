# Encoder performance, ninth pass

Against the [corrected eighth pass](encoder-eighth-regression.md),
`5b9b7d5` improved throughput by **2.52%** and **1.90%** across 14
CLI modes in two uninterrupted runs. CPU time fell by **3.31%** and
**3.30%**. TrueHD and JOC showed the most repeatable improvements.
All 556 final comparisons matched byte for byte.

## Results

Wall times in seconds are sums of the input medians in the first
run. Speed is the change in throughput for a fixed workload. CPU
saved is the fraction of total process CPU time saved across threads.
The total weights longer jobs more heavily. The last column reports
the interrupted run separately.

| Mode | Wall (s) | Speed | CPU saved | Repeat speed | Repeat CPU saved | 2 cores speed | Interrupted speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ac3` | 0.2153 → 0.2121 | 1.52% | 1.07% | 1.17% | 0.81% | 4.33% | 0.61% |
| `stereo` | 0.1089 → 0.1082 | 0.63% | 0.39% | 1.40% | 0.64% | 3.25% | -0.20% |
| `eac3` | 0.2146 → 0.2139 | 0.36% | 0.21% | 1.02% | 0.95% | 1.86% | 2.23% |
| `joc` | 1.3446 → 1.3074 | 2.84% | 3.30% | 2.19% | 3.86% | 6.88% | 2.90% |
| `lpcm` | 0.1857 → 0.1827 | 1.64% | 1.45% | -11.89% | 0.05% | -1.77% | 0.57% |
| `flac` | 0.2373 → 0.2176 | 9.06% | 2.27% | 1.18% | 2.40% | 6.90% | -1.26% |
| `opus` | 0.5163 → 0.5225 | -1.18% | 0.90% | 1.52% | 0.85% | 4.66% | -3.28% |
| `objects` | 0.2470 → 0.2448 | 0.91% | 1.14% | 5.86% | 2.43% | -0.02% | -1.67% |
| `obj-pcm` | 0.2305 → 0.2246 | 2.60% | -0.09% | 8.17% | 0.04% | -1.27% | -13.90% |
| `obj-opus` | 0.6090 → 0.5926 | 2.77% | 0.91% | 2.32% | 0.99% | -0.15% | -3.69% |
| `ma51` | 0.4784 → 0.4827 | -0.88% | 2.08% | -1.21% | 1.84% | -0.77% | 0.50% |
| `ma71` | 0.5293 → 0.5339 | -0.86% | 1.98% | 0.33% | 1.34% | 3.44% | -2.06% |
| `dca` | 0.6092 → 0.5971 | 2.03% | 2.02% | 0.59% | 1.86% | 5.84% | -0.32% |
| `mlp` | 2.1156 → 2.0137 | 5.06% | 5.78% | 4.61% | 5.54% | 7.61% | 4.38% |
| **Total** | 7.6418 → 7.4538 | 2.52% | 3.31% | 1.90% | 3.30% | 4.72% | 0.41% |

CPU totals were 31.1527 → 30.1219 s and 31.3703 → 30.3338 s. The
repeat took 7.7523 → 7.6081 s wall. On two cores the shorter workload
took 3.0539 → 2.9162 s wall and 4.4978 → 4.3406 s CPU (3.50% saved).

A separate repeat was interrupted twice on A. The completed case pairs
gave 7.9246 → 7.8922 s wall and 31.9272 → 31.0547 s CPU (2.73% saved).
The largest swing was object LPCM at -13.90% throughput. The same
mode gained 2.60% and 8.17% in the continuous runs. Opus bed throughput
also varied, despite saving about 0.9% CPU in both continuous runs.

### Native immersive sources and clustering

Each row uses four alternating pairs per input. The first three rows
sum C and D. The last includes clustering and 20-bit rounding.

| Input | Mode | Wall (s) | Speed | CPU (s) | CPU saved |
|---|---|---:|---:|---:|---:|
| C + D | Direct | 1.5913 → 1.5244 | +4.39% | 8.9190 → 8.4342 | 5.44% |
| C + D | With presentations | 2.1422 → 2.1432 | -0.05% | 11.2033 → 10.7491 | 4.05% |
| D + C | With presentations, repeat | 2.1379 → 2.1255 | +0.59% | 11.1787 → 10.7623 | 3.73% |
| A | 12 elements with presentations | 1.5092 → 1.4405 | +4.77% | 7.8472 → 7.4426 | 5.16% |

### Additional controls

In 12 more pairs per input on A then B, DTS 5.1 gained 0.11% throughput
with 1.49% CPU saved. LPCM lost 4.40% throughput despite 2.18% CPU
saved. This follows +1.64% and -11.89% throughput in the complete runs.
The final branch leaves LPCM packing unchanged. The elapsed time loss
on this workload remains unexplained.

## Changes and intermediate measurements

Each experiment used the corrected eighth pass plus the changes above
it in this list. Screening pairs compared against the preceding build.
These prototype checks are separate from the final comparisons.

- **TrueHD** (`0cea027`). Warm three neighbouring FIR orders together
  on the same zero-padded input. Each keeps its own two feedback samples.
  Overflow replays only the affected order with saturation. Both histories
  are tested in the original order. Two simultaneous orders gained
  4.28% on A and B in eight pairs. Three gained 5.51% in ten pairs.
  Specialising entropy pricing for forty-sample blocks lost all eight
  pairs and was dropped.
- **DTS lossless** (`82eff18`). Pairing reuses the cost of the best
  fixed predictor from the winning core comparison, excluding the two
  order bits. It computes the symmetric cross product once per pair in
  sample order. The reverse direction retains its own energy, rounding
  and clipping. The cost reuse alone saved 0.86% CPU in 24 pairs.
  Both changes together saved 2.83% CPU across 60 pairs, with a 0.15%
  throughput loss in that comparison.
- **E-AC-3 JOC** (`2aa41b2`). Price the zero path exactly. A competing
  path takes its first nonzero step now or took it earlier. The cheaper
  of the two transitions plus the least error in the current band gives
  a lower bound. Additions follow the original order so that rounding
  preserves the bound. Only a strict win can bypass the full search.
  This gained 2.71% throughput and saved 4.02% CPU in twelve pairs.
- **CRC-16** (`ea0ae22`). On x86-64 with PCLMULQDQ and SSSE3, fold
  inputs of at least 512 bytes in four independent 128-bit pieces.
  Each complete block advances those pieces by 512 bits modulo the
  generator. Finish with the existing byte tables, also used throughout
  for short inputs and other CPUs. The four-piece version saved 1.00%
  CPU and gained 2.39% throughput across 64 pairs on two FLAC and two
  A/52 modes. We dropped a slower single-accumulator version.
- **IAMF Opus** (`5b9b7d5`). Convert a mono frame or interleave a pair
  using an iterator of known length. Preserve the double-precision scale,
  float conversion, scratch storage and encoder settings. Against the
  fourth change, this saved 1.38% CPU for the bed and 1.30% for objects
  in 16 pairs each. We dropped the LPCM variant because elapsed time on
  A rose from 121 to 227 ms on eight cores over 16 pairs.

### Opus investigation

Before the last change, 513 comparisons matched but Opus bed CPU time
rose 0.35%, 0.52% and 0.44% across three runs. With six additional pairs
per input per step, the reference against itself varied by 0.08% CPU.
The first change coincided with a 0.39% increase, then the remaining
three steps each moved CPU time by at most 0.15%. Opus never invokes
the TrueHD predictor. In four encodes of A per build, the share of
cycles sampled in `hz_iamf::stream::code` went from 1.16% to 1.55%.
This identified an optimisation opportunity without establishing the
cause of the change in timing.

## Verification and reproduction

All 556 final comparisons matched byte for byte. They include 140 and
112 pairs in the continuous runs, 168 in the interrupted repeat, 56
on two cores, 20 immersive and clustering pairs, eight additional
presentation pairs, 48 extra LPCM and DTS 5.1 pairs and four native
encodes repeated for decoding.
Decoding presentation 3 on both native sources, with and without
additional presentations, reproduced the source PCM exactly. For
lossy formats, the check establishes equality with the reference
bitstream on the selected inputs.

The release workspace suite passed 868 tests with Opus. Targeted
debug runs passed 323 tests across the first four libraries and 39 in
IAMF. A separate release run of the first four without parallel features
passed 322 tests. Formatting and the diff check passed. Clippy reported
existing warnings in `hz-mlp` outside the changed lines. Rust 1.87
checked `hz-core`, `hz-joc`, `hz-dca` and `hz-iamf`. Rust 1.88 checked
the CLI with Opus.

Use the [fifth-pass protocol](encoder-fifth-pass.md#protocol) with
reference `23aa7ea` (same tree as merge `5821465`) and candidate
`5b9b7d5`, both built at the same path. Use the same four inputs and
an empty configuration. The first run used six pairs on A and four on
B. The two-core run used the first 480,137 samples per channel of B
and four pairs per case. The interrupted run used six pairs on B then
six on A, resuming only at complete case boundaries. For the last
continuous comparison and additional presentation checks run

```sh
compare_encoders 8-15 "$B" --pairs 4
compare_encoders 8-15 "$A" --pairs 4
compare_encoders 8-15 "$D" --cases presentations --pairs 4
compare_encoders 8-15 "$C" --cases presentations --pairs 4
compare_encoders 8-15 "$A" --cases lpcm ma51 --pairs 12
compare_encoders 8-15 "$B" --cases lpcm ma51 --pairs 12
```

These whole-process timings cover one Ryzen 9 9950X on Linux with
Rust 1.99, six Rayon workers, fixed affinity and low CPU and I/O
priorities on a desktop in use. The portable CRC implementation was
tested against the accelerated version on the same CPU. Other processors
and toolchains may give different results.
