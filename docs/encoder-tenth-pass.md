# Encoder performance, tenth pass

Across 14 CLI modes, writing complete files gained **0.72% throughput**
and saved **0.90% CPU** over the [ninth pass](encoder-ninth-pass.md).
Discarding output gave -0.14% throughput and saved 1.04% CPU.
The most consistent gains were in bed LPCM, bed FLAC, AC-3 and E-AC-3.
DTS 7.1.4 throughput fell in both runs. All 152 final output pairs
matched byte for byte.

## Measurements

Each percentage cell shows **throughput change / CPU saved**. Positive
values are improvements. For fixed work the two calculations are
`reference wall / candidate wall - 1` and `1 - candidate CPU / reference CPU`.
Times are sums of per-input medians in seconds. CPU includes user and
system time across all threads. The subtotals weight longer jobs more.

| Mode | Wall with files (s) | Files | Discard | Repeat | Two cores |
|---|---:|---:|---:|---:|---:|
| `ac3` | 0.2139 → 0.2070 | 3.31% / 1.55% | 2.90% / 1.64% | 3.09% / 1.49% | 2.02% / 1.36% |
| `stereo` | 0.1086 → 0.1071 | 1.38% / 0.20% | 0.64% / 0.55% | 0.33% / 0.69% | 1.64% / 1.16% |
| `eac3` | 0.2110 → 0.2056 | 2.60% / 0.84% | 2.77% / 1.42% | 2.55% / 1.09% | 2.19% / 1.40% |
| `joc` | 1.2936 → 1.2939 | -0.03% / 0.17% | 0.08% / 0.32% | -0.23% / 0.10% | -0.69% / 0.59% |
| `lpcm` | 0.1748 → 0.1623 | 7.75% / 17.97% | 8.94% / 18.18% | 9.17% / 18.26% | 7.83% / 12.89% |
| `obj-pcm` | 0.2729 → 0.2521 | 8.25% / 17.18% | 0.02% / 19.04% | -1.17% / 18.34% | 11.60% / 11.34% |
| `flac` | 0.2011 → 0.1933 | 4.00% / 1.65% | 4.02% / 1.78% | 3.03% / 2.23% | 5.69% / 2.00% |
| `objects` | 0.2887 → 0.2819 | 2.43% / 0.92% | -0.11% / 0.46% | 2.97% / 0.93% | -2.19% / 0.86% |
| `opus` | 0.5195 → 0.5235 | -0.76% / 0.79% | -0.82% / 0.90% | 0.87% / 0.78% | 6.31% / 0.54% |
| `obj-opus` | 0.5951 → 0.5938 | 0.22% / 0.53% | -5.52% / 1.03% | -0.39% / 0.64% | -0.66% / 0.75% |
| **First ten** | 3.8792 → 3.8205 | 1.53% / 1.49% | -0.11% / 1.68% | 0.90% / 1.50% | 1.91% / 1.72% |
| `ma51` | 0.4802 → 0.4743 | 1.23% / 0.91% | 0.03% / 0.78% | — | — |
| `ma71` | 0.5336 → 0.5346 | -0.17% / 1.04% | 0.35% / 1.03% | — | — |
| `dca` | 0.5814 → 0.5931 | -1.96% / 0.49% | -1.44% / 0.78% | — | — |
| `mlp` | 1.9712 → 1.9700 | 0.06% / 0.14% | 0.01% / 0.26% | — | — |
| **All 14** | 7.4456 → 7.3925 | 0.72% / 0.90% | -0.14% / 1.04% | — | — |

With files, CPU time fell from 29.7175 to 29.4491 s. The discard run
took 7.0761 → 7.0862 s wall and 29.5641 → 29.2568 s CPU. For the ten
affected modes, the repeat took 3.6558 → 3.6232 s wall and the shorter
two-core run took 1.5186 → 1.4901 s.

Object LPCM consistently saved CPU, though the time to finish depended
on writes and available cores. Its 8.25% gain with files did not repeat
with discarded output on eight cores. Object Opus varied especially on
A. The 5.52% loss in the first discard run shrank to 0.39% on the repeat.
JOC was close to flat. No speedup is established for those modes.

### DTS 7.1.4 control

DTS code was unchanged. In a separate discard run with eight pairs per
input, throughput fell 1.52% (564.13 → 572.83 ms) with 0.51% less CPU.
Checking each step against the preceding build with six pairs per input
gave -0.58% after stereo measurement, -0.19% after packing and -0.59%
after the AC-3 transform. A six-pair self-comparison on B gave +0.45%.
With affinity restricted to two cores, six pairs on the first 480,137
samples of B gained 3.56%. Repeating on both full inputs with six pairs
each on two cores lost 1.20% (1.2679 → 1.2833 s) with 0.64% less CPU.
The cause of the full-input loss remains open. These data do not
establish a performance benefit for DTS.

## Rebuild and isolated changes

The [ninth pass](encoder-ninth-pass.md) left an unexplained LPCM wall
time loss. We rebuilt both `5821465` and `0ffc42c` in the same checkout.
Eight pairs of the eighth pass against itself on A differed by 3.42%
in throughput. Across A and B, ten pairs per input comparing the ninth
to the eighth gave +0.35% for bed LPCM and -4.23% for object LPCM.
CPU time changed by less than 0.3% in either mode. With output sent to
`/dev/null`, ten pairs gave +0.13% and -0.23% respectively. One
subsequent file trial stalled for 7.58 s with 0.24 s of process CPU.
We stopped that trial and report file and discard runs separately.
Storage stalls make the previous wall loss difficult to attribute.

1. **Stereo measurement** (`24fe04a`). For finite input the CLI derives
   six coefficients per side from the layout at compile time. Accumulation
   stays in layout order. Absolute finite samples have the same ordering
   as their unsigned bit patterns. A nonfinite maximum selects the full
   matrix so even zero gains propagate nonfinite products. In six discard
   pairs per input, bed LPCM gained 7.83% throughput and bed FLAC gained
   5.17%. Object LPCM saved 4.00% CPU with -0.19% throughput.
2. **LPCM packing** (`b857c7f`). Dispatch once per substream frame on
   depth and channel count, then append interleaved little-endian bytes.
   Against the measurement change alone, ten discard pairs per input
   saved 15.93% CPU on beds and 15.18% on objects. Throughput changed
   by +1.50% and -0.93%. Two alternative loudness implementations and
   an extra true-peak scan gave inconsistent results and were dropped.
3. **AC-3 transform** (`3575568`). After the first two changes, AC-3
   throughput fell by 1.21% in 14 discard pairs per input and by 1.59%
   in 12 with the order reversed. Ten self-comparisons on A differed
   by 0.11%. Checking the steps separately showed -1.24% after the
   stereo change and -0.03% more after packing. AC-3 source was unchanged.
   Sampling user cycles every 310,019 events over 16 encodes of A per
   build found 6,104 versus 6,535 samples in the DCT-IV. This points
   to a hot function without establishing why its cost changed.

   The final change lets the compiler vectorize the same rotations and
   radix-2 stages with AVX2 on supporting x86-64 CPUs. Other targets use
   the portable calculation. In eight discard pairs per input the full
   candidate gained 2.36% AC-3 throughput over the ninth pass. Rearranging
   the twiddle factors or joining the first stage to the rotation gave
   smaller gains or losses. The release AVX2 transform contained wide
   vector operations and no fused multiply-add or multiply-subtract.

## Protocol and correctness

Use inputs A and B from the [fifth-pass protocol](encoder-fifth-pass.md#protocol).
Both are 48 kHz beds with objects, lasting 49.344 s and 20.003 s. The
`mlp` control clusters to 16 elements. This experiment makes no change
to the TrueHD encoder. No pre-clustered native input was timed.

Build `0ffc42c` (same tree as merge `2c6fec0`) and `3575568` at the
same path with `cargo build --release --locked -p hz-cli --features opus`.
Save the executables separately. Use the same Linux host and affinity
for both, with Rust 1.99, CPUs 8–15 on a Ryzen 9 9950X, six Rayon
workers, one OpenMP thread, nice 19 and idle I/O priority. Run
`scripts/compare-encoders.py` with six decimal places for the wall and
CPU medians. Each pair alternates which executable runs first.

- **Files** used B then A, four pairs per mode per input. The comparison
  script requires nonempty files and compares the complete encoded bytes,
  including the metadata written at the end of each run.
- **Discard** used A then B, four pairs each. In a separate local copy
  of the script, pass `os.devnull` to `--out`, check the process exit
  status and omit the file size and comparison steps. These timings
  include encoding and CLI overhead. They provide no output validation.
- **Repeat** used six discard pairs on B then A for the ten affected
  CLI modes. **Two cores** used four discard pairs for the same modes
  on CPUs 8–9 with B limited to 480,137 samples per channel.

For the final candidate all 112 full comparisons across 14 modes matched.
A further 36 LPCM comparisons matched on B with 49,153 samples per
channel. These cross 16, 24 and 32 bits, 256 and 1,024 samples per frame,
standalone and Matroska output, and three presentations (bed, objects,
objects with two voices rendered to a dialogue element).

Four additional full outputs matched with presentations enabled, using
two pairs of `cluster12` on A and two of `cluster16` on B.

The release workspace suite with Opus passed 871 tests. New tests
compare the stereo signal and both peaks to the full layout matrix,
check every LPCM depth for mono and coupled channels, and compare the
portable and AVX2 DCT-IV bit for bit over 64 blocks and two scales.
Rust 1.87 passed the AC-3 release tests and checked IAMF with Opus.
Rust 1.88 checked the CLI with Opus. The three changed crates passed
142 debug tests without Opus. Formatting and diff checks passed. Clippy
reported warnings in unchanged files in the AC-3 and CLI crates.
Performance on other architectures and the speed of the portable
fallback in isolation remain unmeasured.
