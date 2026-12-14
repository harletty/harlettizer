# Encoder performance, fifteenth pass

Compared with the [fourteenth pass](encoder-fourteenth-pass.md), AC-3 5.1
throughput increased **24.88–28.52%** with files and E-AC-3 5.1 gained
**21.81–23.70%**. The candidate finished first in 55 of 56 paired 5.1
file runs across the two dedicated series. AC-3 stereo used about 10%
less CPU with little change in elapsed time. All **174** file pairs
for the final candidate matched byte for byte.

## Full inputs

Each percentage cell shows **throughput change / CPU time saved**.
Wall times in the first column are for the first file series. Each
time is the sum of the two input medians. Throughput change is reference
wall time divided by candidate wall time minus one. CPU saved is one
minus candidate CPU time divided by reference CPU time, including user
and system time across threads. The combined row uses sums of times.

| Mode | Wall (ms), files | Files | File repeat | Discard | Discard repeat | Two cores |
|---|---:|---:|---:|---:|---:|---:|
| AC-3 5.1 | 204.98 → 159.49 | 28.52% / 15.02% | 24.88% / 14.99% | 29.90% / 15.58% | 27.81% / 14.60% | 29.16% / 14.97% |
| E-AC-3 5.1 | 204.37 → 165.21 | 23.70% / 12.94% | 21.81% / 12.50% | 24.36% / 13.07% | 24.62% / 13.29% | 24.54% / 12.86% |
| AC-3 stereo | 105.22 → 104.09 | 1.08% / 10.04% | 1.41% / 9.82% | 1.63% / 10.52% | 0.90% / 10.28% | 0.03% / 10.14% |
| **Three modes** | 514.56 → 428.80 | 20.00% / 13.12% | 18.16% / 12.89% | 20.83% / 13.49% | 20.04% / 13.14% | 20.16% / 13.09% |

AC-3 used 448 kb/s for 5.1 and 192 kb/s for stereo. E-AC-3 used
768 kb/s. The file runs used six pairs per input, then eight with the
input order reversed. Discard runs used ten pairs and then eight with
both input and mode order reversed. The two-core run used six discard
pairs per input. The candidate won all 96 dedicated 5.1 discard pairs
including the two-core run. On two cores stereo wall time was flat.

## JOC and controls

The 768 kb/s JOC discard runs (six and ten pairs per input) gained
1.12% and 1.65% throughput and saved 1.12% and 1.50% CPU. With files,
throughput swung from +43.35% to −26.83% across four and five pairs
per input. On A, elapsed times ranged from 0.79 to 11.76 seconds.
Both builds saw multi-second delays. The file runs establish byte
identity but cannot establish a JOC speed change.

Across all 14 modes, four discard pairs per input gave 1.63% higher
throughput and 0.71% less CPU overall. The largest movements outside
the changed codec were IAMF objects (+4.41%, then +0.89% on a ten-pair
repeat) and IAMF Opus (−3.10%, then −3.90%). Opus CPU time changed
by at most 0.20% in these runs. The slowdown appeared on A only.

Comparing the reference executable with itself over 14 Opus pairs per
input gave −4.80% on A and −2.51% overall. Swapping the two executable
arguments for 16 pairs per input gave the candidate +1.33% overall.
On two cores the candidate gained 0.67% over eight pairs per input.
The measurements do not establish a repeatable Opus regression.

## Implementation and selection

The baseline AC-3 profile on A attributed 10.41% of sampled user cycles
to bit allocation and 32.07% to the encoder entry point including
inlined code. Both changes are local to `hz-ac3`.

* Count direct bits and three classes of grouped mantissas in four
  16-bit fields of one word while writing allocation pointers. A 512-byte
  table derives each contribution from the existing allocation tables.
  Reused exponents keep the channel's previous counts. Group rounding
  happens once per block across channels. A compile-time bound prevents
  carries between fields.
* Extract the exponent from an exactly representable 24-bit magnitude
  in `f32`. Mapping zero to 0.5 gives the required exponent of 24.
  On x86-64 with AVX2, scale eight coefficients at once, clear NaNs,
  clip to the fixed-point range and round ties to even. Other CPUs keep
  the portable scaling path.

The following exploratory comparisons used the three main modes with
output discarded. Each row compares a prototype with the indicated
previous stage. The first three used seven pairs per input and mode,
the last eight. Code layout can change between builds. The final
measurements above compare the combined changes directly.

| Step | Compared with | Throughput | CPU saved |
|---|---|---:|---:|
| Packed counts in a separate scan | Reference | 4.68% | 3.27% |
| Count while writing pointers | Separate scan | 1.14% | 0.99% |
| Exact exponent extraction | Combined loop | 6.93% | 4.75% |
| Explicit eight-lane scaling | Auto-vectorized AVX2 scaling | 3.37% | 2.82% |

The allocation change alone saved 4.17% CPU and gained 6.00% throughput
in 18 additional matching file pairs. Remembering failed allocation
trials reduced throughput by 4.56%. A separate AVX2 dispatch for exponent
extraction gained only 0.08%. Neither experiment is included.

## Protocol and correctness

The reference build used `8e61fa2` with the same tree as merge
`3fb5f68`. The candidate source matches `850c67d`. Both builds used
`cargo build --release --locked -p hz-cli --features opus` in the same
worktree. The [fifth-pass inputs A and B](encoder-fifth-pass.md#protocol)
run for 49.344 and 20.003 seconds at 48 kHz. Measurements cover complete
CLI processes on one Ryzen 9 9950X under Linux with Rust 1.99. The
desktop was in use. Runs used low CPU and I/O priorities, affinity to
CPUs 8–15 (8–9 for two cores), six Rayon threads and one OpenMP thread.
Performance on other processors remains unmeasured.

A local copy of [the comparison script](../scripts/compare-encoders.py)
printed six decimal places and raw pairs, alternating which executable
ran first. File runs checked nonempty output and compared bytes after
timing. Discard runs wrote to `/dev/null` and checked exit status only.

The 174 pairs comprise 84 dedicated file comparisons for the main modes,
18 for JOC, 28 across all 14 modes and 44 additional checks on the first
480,137 samples per channel. The last group used two pairs per input
for each of the following settings (bitrates in kb/s).

* AC-3 5.1 at 256 and 640, stereo at 128 and 320, and both layouts
  at their defaults with coupling disabled.
* E-AC-3 5.1 at 448 without coupling and at 1024 with default settings,
  stereo at 192, and JOC at 448 and 1024.

Every additional setting saved CPU across the two prefixes. Stereo
throughput varied from −1.40% to +1.51% on these short inputs.

All 877 release workspace tests passed with Opus. The 20 `hz-ac3`
tests also passed in debug and release on Rust 1.99 and in release on
Rust 1.87. Tests compare every allocation trial with the histogram
calculation and check all 64 addresses at lengths 1 through 1,792.
They compare exponents over all 33,554,431 signed coefficients in range
and exercise AVX2 against portable scaling on 196,608 values including
ties, clipping limits, infinities and NaNs.
