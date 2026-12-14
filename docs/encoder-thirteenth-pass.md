# Encoder performance, thirteenth pass

In the targeted DTS comparison with output discarded, throughput
rose **10.91%** and CPU time fell **5.60%** against the
[twelfth pass](encoder-twelfth-pass.md). The candidate finished
first in 40 of 42 pairs. With files, the three modes together gained
**4.87%** throughput and saved **6.09%** CPU. File writes and other
work on this machine made wall times variable, particularly for 7.1.4.

## Baselines

We rebuilt the [eleventh pass](encoder-eleventh-pass.md), added the
entropy change alone and then added the JOC change. Five discard
pairs per input across the three DTS modes reproduced the earlier
increase in CPU time, this time **0.53%** with throughput up 0.09%.
In four separate discard pairs per input on 7.1.4 the first change
saved 0.09% CPU and the second cost 0.75%. The DTS source was
unchanged across those builds. The cause of the variation is still
uncertain.

In a direct comparison to the eleventh pass the new code saved
**4.59%** CPU and gained **10.33%** throughput, finishing first in
all 30 pairs. The earlier CPU loss is more than recovered on these
inputs.

## Changes and screening

1. **Residual coding and Rice costs** (`664d4c6`). Produce unsigned
   zigzag codes as the adaptive predictor computes the residual.
   Keep the winning codes in input order until the permutation is
   known, then swap buffers into coded order. Each original channel
   occurs once. The first prototype saved 2.63% CPU across the three
   modes with a 0.30% throughput gain.
2. When the initial Rice parameter and its two predecessors are
   legal and the sums fit in 32 bits, accumulate all three quotient
   sums in one pass. At the smallest of the three the mean quotient
   exceeds one, so another step down costs more than it saves.
   Compare in ascending order to retain the smallest parameter on a
   tie. The other cases keep the original search. On 5.1 and 7.1.4
   this saved another 1.29% CPU with a 0.02% throughput change.
3. **Masking** (`aa7de91`). Tabulate the increment from the running
   level, including the positive part of the signed gap. A level far
   below the running value adds zero. The largest positive gap is
   4,280 cB in the final fold. The new table uses 9,076 bytes in
   place of 2,052 bytes per encoder state. This changes neither
   accumulation order nor the correction values.

Using the increment table for the unnormalised curve gained 8.78%
in 5.1 and 7.1.4 combined. Using it for the denominator added 0.45%.
One shared table with an extra zero entry added 1.01% over the
two-table prototype. We discarded a version that clamped the lower
index and checked the upper bound on every access. Each screening
step used five discard pairs per input against the preceding
retained build. These measurements do not add up to a final estimate.

## Targeted comparisons

Times in milliseconds sum the two input medians in the main discard
run. Each percentage pair shows throughput change and CPU time saved,
using `reference wall / candidate wall - 1` and `1 - candidate CPU / reference CPU`.
CPU time sums user and system time across threads. Positive values
indicate improvements. Longer jobs contribute more to the total.

| Mode | Wall (ms) | Discard | Two cores | Files | Against eleventh |
|---|---:|---:|---:|---:|---:|
| 5.1 | 474.57 → 426.83 | 11.18% / 5.20% | 11.29% / 5.69% | 4.81% / 5.83% | 11.09% / 4.65% |
| 7.1 | 494.59 → 444.95 | 11.16% / 5.95% | 4.41% / 6.24% | 11.59% / 6.99% | 10.66% / 4.86% |
| 7.1.4 | 529.10 → 479.15 | 10.42% / 5.59% | 3.42% / 6.05% | 0.25% / 5.53% | 9.35% / 4.34% |
| **Three modes** | 1498.26 → 1350.93 | 10.91% / 5.60% | 6.01% / 6.01% | 4.87% / 6.09% | 10.33% / 4.59% |

File timings have wide scatter. For example, the 5.1 reference took
8.970, 0.374 and 0.367 s on A. The median kept that stall from
dominating the total. The candidate won only two of six 7.1.4 file
pairs. Treat its file throughput as inconclusive despite the CPU saving.

## Cross-codec checks

| Input order | Pairs | Throughput, all 14 modes | CPU saved | 5.1 throughput | 7.1 throughput | 7.1.4 throughput |
|---|---:|---:|---:|---:|---:|---:|
| B then A | 112 | −3.35% | 1.23% | +10.52% | +7.67% | +3.93% |
| A then B | 140 | +2.21% | 1.27% | +11.12% | +10.72% | +9.49% |

The three DTS modes improved in both runs. Across the other modes,
wall times varied too much to draw a conclusion about total throughput.
For example, object Opus went from −28.61% in the first run to +0.10%
in the second, while its CPU cost rose 0.64% and 0.05% respectively.
FLAC went from −15.45% to +1.53%. JOC used about 0.6% more CPU in
both runs. All source changes are confined to the DTS encoder.

## Protocol and checks

Use the [fifth-pass inputs A and B](encoder-fifth-pass.md#protocol),
49.344 s and 20.003 s at 48 kHz. Build the eleventh pass `79b16f6`,
its successor `b93ccda`, the twelfth pass `e2a6389` (same tree as
merge `bbfaa9a`) and the candidate `aa7de91` in the same checkout with
`cargo build --release --locked -p hz-cli --features opus`. Save each
executable separately. Use Linux with Rust 1.99 on a Ryzen 9 9950X,
CPUs 8–15, six Rayon workers, one OpenMP thread, nice 19 and idle I/O
priority. No other hardware was timed.

Use `scripts/compare-encoders.py` with `--raw` and six decimal places
for the wall and CPU medians. Each pair alternates which executable
runs first. Counts below are per mode per input. For discard runs use
a copy of the script passing `/dev/null` to `--out` and checking exit
status only. File comparisons require nonempty, byte-identical output.

- Target `--cases ma51 ma71 dca` for 5.1 at 16 bits, 7.1 at 24 bits
  and 7.1.4 at 24 bits. Use seven discard pairs on A then B, five
  against the eleventh pass on B then A and four on A then B with
  affinity reduced to CPUs 8–9. Use the full inputs in each case.
- Use three file pairs per targeted mode and one per mode for all
  14 modes, each on A then B. These 18 and 28 pairs are separate.
- Compare the first 192,137 samples per channel of A and B at every
  supported layout and depth, with and without ADPCM, raw and in
  Matroska. This includes a partial final frame.
- Run all 14 modes with output discarded, four pairs per mode on
  B then A, followed by five on A then B.

All 86 file pairs matched byte for byte, including the 40 additional
layout, depth, ADPCM and container comparisons. The release workspace
suite with Opus passed 874 tests. The DTS crate passed 99 tests in
debug and 99 in release on Rust 1.87. Formatting, diff checks and
Clippy for all DTS targets without dependencies passed.

New checks compare adaptive coding at both signed limits, compare Rice
choices to exhaustive search at 65,535 and 65,536 samples, and check
the level increment for every gap from −6,000 through +4,280 cB
against the original calculation.
