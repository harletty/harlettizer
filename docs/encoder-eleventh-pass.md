# Encoder performance, eleventh pass

On two 48 kHz inputs, DTS 7.1.4 throughput rose **9.88%** with files
and CPU time fell **4.38%** over the [tenth pass](encoder-tenth-pass.md).
The candidate finished first in all 12 pairs. DTS 7.1 gained **3.21%**
and finished first in 9 of 12. The 5.1 control lost **0.62%** with
nearly unchanged CPU time. These are end-to-end CLI results on one host.

## The earlier regression

We first rebuilt the ninth and tenth passes at the same path. With
eight alternating pairs per input and output discarded, the sum of
the 7.1.4 medians rose from 560.38 to 569.19 ms. The **1.55%**
throughput loss reproduces the direction and size of the earlier
result even without file writes.

In six 7.1.4 runs of A per build, the core analysis thread accounted
for 38,141 and 38,855 samples in the two profiles. Within that thread,
`lossless::Encoder::core_input` alone rose from 3,615 to 4,455 samples.
The DTS source had not changed. The profile pointed to work that could
be removed. It does not explain why the same source slowed down.

## What changed

- The standard matrix sends each of the four heights to one bed channel.
  Read those four destinations and gains at construction. Compute eight
  bed values together, adding each height once. The rounded products
  still use 64 bits. With Q15 gains at most unity, even five full-scale
  24-bit terms fit in a signed 32-bit sum. Check the original channel
  order for overflow and clip only when preparing the core.
- Each downmix row has at most one active rear. Keep its index and
  signed coefficient in the row, preserving the decoder's rounding
  order. Select the loop once per row when preparing the 5.1 core.
  The lossless fold uses the same coefficient for the same rear.

In exploratory discard runs, the height change alone gained 4.99%
in 7.1.4 (eight pairs per input). Selecting the active rear once per
row added 4.11% in 7.1.4 and 3.94% in 7.1 (six pairs). Moving this
selection to setup removed the per-row coefficient vectors and was
within 0.3% in throughput of the per-frame version. These sequential
experiments used separate builds and do not add up to a final estimate.

Writing the core directly without the intermediate composite lost
2.81% in 7.1.4 against the buffered prototype. Four- and sixteen-bin
masking loops both lost about 3% against eight bins. AVX2 gathers
lost 12–14%. None of those variants is in the candidate.

## Final comparisons

Times in milliseconds sum the two input medians. Each percentage pair
shows throughput change and CPU time saved, respectively. They use
`reference wall / candidate wall - 1` and `1 - candidate CPU / reference CPU`.
CPU time sums user and system time across threads. Positive values
indicate improvements. Longer jobs contribute more to the total.

| Mode | Wall with files (ms) | Files | Discard | Two cores |
|---|---:|---:|---:|---:|
| 5.1 | 481.32 → 484.33 | -0.62% / 0.10% | -0.31% / 0.34% | -0.24% / 0.79% |
| 7.1 | 529.48 → 513.00 | 3.21% / 1.34% | 3.39% / 0.93% | 1.46% / 1.79% |
| 7.1.4 | 599.71 → 545.80 | 9.88% / 4.38% | 9.78% / 4.48% | 8.82% / 4.83% |
| **Three modes** | 1610.52 → 1543.14 | 4.37% / 2.24% | 4.45% / 2.21% | 3.71% / 2.75% |

The 7.1.4 candidate finished first in all 16 discard pairs and
all eight two-core pairs. The 5.1 path copies its input without
either fold. Its small wall loss recurred across these runs despite
slightly lower CPU times.

A separate file run against the **ninth pass** gained **7.45%**
in 7.1.4 (588.30 → 547.51 ms, 5.11% less CPU, faster in 10 of 10
pairs) and **2.69%** in 7.1 (523.54 → 509.82 ms, 2.21% less CPU).
On these inputs the 7.1.4 gain more than recovered the earlier loss.

The separate 14-mode run took 7.4193 → 7.3452 s wall and
29.4867 → 29.3297 s CPU (**1.01%** more throughput, **0.53%**
less CPU). The three DTS modes gave +0.23%, +3.73% and +7.36%
in ascending channel count. The other modes are controls. For
example, object LPCM varied from 0.126 to 0.321 s on A. The 10.94%
aggregate gain for that mode came with just 0.83% less CPU.
File timings on this shared machine vary enough that the overall
gain and small 5.1 differences should be treated cautiously.

The final profile counted 34,985 samples on the core analysis
thread. The sum for `core_input`, `make_core_input` and the new
`Heights::combine` was 3,119, down from 7,023 for the two input
functions in the tenth pass. The analysis routine
`analyse_here` was nearly unchanged at 23,925 versus 24,031.

## Protocol and verification

Build `2c6fec0` (ninth), `2d26b75` (tenth, same tree as `5bb9f97`)
and `34a7b08` in the same checkout with
`cargo build --release --locked -p hz-cli --features opus`. Save each
executable separately. Use the [fifth-pass inputs A and B](encoder-fifth-pass.md#protocol),
49.344 s with three objects and 20.003 s with six moving objects.
Run on Linux with Rust 1.99 on a Ryzen 9 9950X, CPUs 8–15, nice 19,
idle I/O, six Rayon workers and one OpenMP thread.

Use `scripts/compare-encoders.py` with six decimal places for the median
times and `--raw` for the individual wall times. Each pair alternates
which binary runs first. The three cases are `ma51` (5.1 at 16 bits),
`ma71` (7.1 at 24 bits) and `dca` (7.1.4 at 24 bits). Counts below
are per case per input. Profiling used `perf record -e cycles:u -c 310019`
and flat sample counts by thread and symbol from `perf report` with
a 0.1% reporting threshold.

- Files used six pairs on A then B. Two cores used four on A then B
  with affinity reduced to CPUs 8–9. Both used the full inputs.
- Discard used eight on B then A. Use a copy of the script passing
  `/dev/null` to `--out`, keeping the exit check and omitting file
  checks. These runs contribute timing only.
- The direct comparison with the ninth pass used five file pairs
  on B then A for 7.1 and 7.1.4. The 14-mode comparison with the
  tenth used four on A then B.

All **232 file pairs** matched byte for byte. Of these, 36 came
from the main run, 24 from the two-core run, 20 from the ninth-pass
comparison and 112 from all 14 modes. The remaining 40 covered both inputs
cut to 192,137 samples per channel, all five layout and depth
combinations, ADPCM on and off, and raw and Matroska output. This
also exercises a partial final frame.

The release workspace suite with Opus passed 872 tests. The 97
`hz-dca` tests passed in debug on Rust 1.99 and in release on Rust 1.87.
New coverage checks opposite saturation limits, zero and signed
rear coefficients, and which of two simultaneous overflows is
reported. Formatting, diff checks and Clippy on the changed crate
passed. Other processors and operating systems were not measured.
