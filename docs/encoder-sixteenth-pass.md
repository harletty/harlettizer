# Encoder performance, sixteenth pass

The native Rust Opus encoder gained **10.53–11.24% throughput** for
channels and **9.07–14.83%** for objects. On two native TrueHD Atmos
inputs, the CPU encoder gained **0.80–2.61%** in direct mode and
**4.24–4.62%** with additional presentations on eight cores. All
88 file pairs matched byte for byte.

## Paired measurements without output writes

Each percentage cell shows **throughput change / CPU time saved**.
Times are sums of the two input medians in the first series. Throughput
change is reference wall time divided by candidate wall time minus one.
CPU saved is one minus candidate CPU time divided by reference CPU time,
including user and system time across threads. The last column counts
faster candidate runs in the first two series, using wall times reported
to 0.1 ms.

| Mode | Wall (ms) | CPU (ms) | First series | Repeat | Two cores | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| IAMF Opus channels | 719.63 → 651.10 | 2336.90 → 2096.57 | 10.53% / 10.28% | 11.24% / 10.19% | 9.45% / 9.62% | 31/36 |
| IAMF Opus objects | 824.55 → 755.98 | 2821.41 → 2475.64 | 9.07% / 12.26% | 14.83% / 13.63% | 9.99% / 10.54% | 33/36 |
| TrueHD Atmos | 1186.08 → 1155.92 | 6233.55 → 6171.95 | 2.61% / 0.99% | 0.80% / 1.30% | 0.17% / 1.51% | 13/18 |
| TrueHD Atmos with presentations | 1606.26 → 1535.32 | 8159.88 → 8092.04 | 4.62% / 0.83% | 4.24% / 0.79% | -0.36% / -1.24% | 17/18 |

The Opus series used eight and ten pairs per input and mode. TrueHD
used five and four. Each repeat reversed both input and mode order.
The first Opus attempt overlapped the live reference build and tests.
It is excluded from the table. That attempt gave +3.72% for channels
and +13.74% for objects.

The shorter Opus checks across additional rates and frame sizes saved
6.72–11.07% CPU per configuration. File timings varied sharply. One
Opus objects run on A ranged from 0.50 to 9.71 seconds, and a single
TrueHD run with presentations took over 16 seconds. On the 30-second
Atmos prefixes with file output, direct throughput changed by +194.66%
and CPU time rose by 5.57%. With presentations throughput changed by
−35.83% and CPU time fell by 0.67%. These swings make the file series
unsuitable for estimating speed.

The shorter two-core test with presentations was inconclusive. The
first series lost 0.36% throughput overall, with +12.21% on the
12-element input and −11.45% on the 16-element input. Six pairs per
input in reverse input order then gained 9.64% overall. The 16-element
case alone was nearly flat on that repeat (+0.25%). In a separate
three-pair run on the full A and B inputs with clustering to 16 elements,
throughput rose 5.08% and CPU time fell 2.38% overall. The individual
throughput changes were +9.55% on A and −4.49% on B.

On the complete 120.591-second excerpt, five discard pairs in direct
mode gained 2.77% throughput with 0.10% less CPU. With presentations
the same run lost 29.76% throughput and used 14.54% more CPU.
Elapsed times for the candidate ranged from 3.69 to 17.46 seconds.
The one-minute system load average reached 45.89 on this shared host.
Reversing the executable arguments for six pairs on the same cores
gave the candidate +3.76% throughput and 0.42% less CPU. Four further
pairs on CPUs 10–15 gave +5.09% throughput and 1.73% less CPU.
The candidate finished first in all ten follow-up pairs. The large
slowdown did not recur. The spread across runs limits confidence in
the size of the gain on long inputs.

## How the changes were selected

All timings use the CPU encoder. A sampling profile on input A attributed
about 13.5% of user cycles to x86 pulse search in IAMF Opus. The FFT and
MDCT also appeared across the worker threads. In a separate TrueHD
16-element run, predictor selection accounted for 24.9% of user cycles,
the entropy sweep for 16.9% and the rounding function for 2.3%.

* `7c81af9` computes the four CELT permutations at compile time. Both
  the MDCT and tonality analysis use them. Specialising each butterfly
  stage fixes its radix and twiddle stride without changing arithmetic
  order. This step saved 8.87% CPU for channel-based Opus and 10.19%
  for objects in five discard pairs per input.
* `d3e4b4e` limits the two pulse-search scratch arrays to 32 entries
  each on short bands, down from 176. Four-lane chunks preserve the
  previous accumulation order, including incomplete groups. This
  saved a further 2.75% and 2.31% CPU respectively against the first
  step in five pairs per input.
* `a1cfeab` dispatches the existing predictor quantisation loop to
  an SSE4.1 build on supported x86-64 CPUs. This lets the compiler
  inline rounding in the carried-error loop. The release binary contains
  `roundsd` in the SSE4.1 routine. The portable path is unchanged. CPU time fell by 1.58% in an exploratory run
  of three pairs per case covering native Atmos with and without
  presentations on 720,137-sample prefixes and a full clustered input.

The following TrueHD experiments were dropped. Specialising entropy
pricing for a 40-sample frame saved 0.03% CPU. Forcing a separate
function for the frame cost 0.26%. Moving the input into the scaled
predictor sum cost 0.50%. Enabling AVX2 across filter selection cost
2.41% over the SSE4.1 step and reducing the signed range to one folded
peak cost 0.31%. Each was measured separately on the same short set.
The headline measurements compare the complete candidate with the
original baseline.

## Protocol

The local reference includes the [fifteenth pass](encoder-fifteenth-pass.md)
and the native Rust Opus implementation. It was built from `121bf41`.
After merging `main` at `897c816` and the updated packet encoder at
`1026d86`, the only difference from that reference at `6fe6d36` was
README wording. The candidate is `a1cfeab`. Both release binaries
used the same directory and `cargo build --release --locked -p hz-cli --features opus`. Neither uses the optional system Opus encoder or GPU.

The host was a Ryzen 9 9950X running Linux and Rust 1.99. The desktop
was in use. Each complete CLI process ran at low CPU and I/O priorities
on CPUs 8–15 with six Rayon threads and one OpenMP thread. The two-core
check used CPUs 8–9. No other hardware was timed.

* Opus used the complete [inputs A and B](encoder-fifth-pass.md#protocol),
  49.344 and 20.003 seconds at 48 kHz, with the default 96 kb/s per
  channel and 960 samples per frame. The cases were `opus` and
  `obj-opus`.
* TrueHD used **two new native Atmos excerpts**, decoded before timing.
  The first has 11 objects plus LFE and lasts 30.088 seconds. The
  second has 15 objects plus LFE and lasts 120.591 seconds. Both
  are 48 kHz. The timed comparison used 1,440,137 samples per channel
  from each, with `immersive` and `presentations` at full effort.
* The two-core run used four pairs per input and mode on the first
  480,137 samples per channel. The extra Opus checks used 240,137
  samples per channel, two pairs per input and mode. They covered
  (frame size, kb/s per channel) of (480, 52), (480, 192), (960, 45),
  (1920, 96) and (2880, 192) with and without objects.

A local copy of [the comparison script](../scripts/compare-encoders.py)
printed six decimal places and raw pairs. Each successive pair alternated
which binary ran first. Timed runs wrote to `/dev/null` and checked
exit status. File runs checked that both streams were nonempty and
compared them byte for byte outside the timed interval.

## Correctness

All 896 release workspace tests passed with native Opus, and the
portable Opus suite also passed with the `scalar` feature. The new
tests check all 900 impulse positions across the four FFT sizes, short
pulse searches against full scratch capacity and 16,384 predictor
quantisations with ties and adjacent representable values.

The [packet checks](opus.md#reproduce-the-packet-comparison) ran
against the pinned libopus 1.6.1 source with scalar and x86 dispatch
on this host. All four live tests passed in each build, including
99,840 audio packets and 14,112 bitrate-sweep packets per build,
silence and the IAMF stream test.

All 88 reference/candidate file pairs matched byte for byte.

| File comparisons | Pairs |
|---|---:|
| Opus default, both layouts on A and B | 20 |
| Opus additional rates and frame sizes | 40 |
| Native Atmos, two modes on both 30-second prefixes | 12 |
| Native Atmos, two modes on both complete excerpts | 4 |
| Native Atmos, both modes with `--fast`, 480,137 samples per channel | 8 |
| TrueHD, `--cluster 16` on A and B | 4 |

Equality here concerns the outputs of the two encoders with the same
settings. It gives no independent measure of perceptual quality or
receiver compatibility.

The [workspace](../Cargo.toml) specifies Rust 1.87. All 14 Opus tests
passed on 1.87. On that toolchain the lossless crate fails to compile
at seven existing let-chains in `arrange.rs`, `encoder.rs`, `filter.rs`
and `frame.rs`. All four files are unchanged from the baseline.
All 151 tests in that crate passed with Rust 1.88. Clippy completed
with seven warnings in untouched files. Formatting and diff checks
passed.
