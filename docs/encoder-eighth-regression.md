# AC-3 stereo throughput after the eighth pass

The [initial eighth pass](encoder-eighth-pass.md) lost 5.7% of stereo
throughput against the seventh pass. On this machine, changing the
placement of a single mixer function reproduced that loss. With the
mixer change in `639090d`, stereo throughput exceeded the seventh pass
by 7.9% in the focused comparison and by at least 7.3% in each of four
controlled placements. All four codec changes remain enabled.

## Rebuild and cumulative checks

The reference was the seventh pass at `1a4a885`, whose tree matches
`4ce90de`. The first run compared the rebuilt executable against itself
for ten pairs per input on A and B. Stereo took 114.88 and 114.75 ms
with 188.05 and 188.13 ms of CPU time. That reproduces the previous
115–118 ms wall and 188–191 ms CPU measurements. The two 5.1 controls
also returned to about 211 ms each.

We then advanced the same checkout one commit at a time, rebuilding
and comparing each step against its immediate predecessor before
advancing. Each row uses 12 alternating pairs per input. The final row
is a separate direct comparison using ten pairs per input.

| Change | Stereo wall (ms) | Throughput | CPU (ms) | Faster |
|---|---:|---:|---:|---:|
| Add DTS `0ffb94d` | 116.18 → 122.52 | -5.2% | 189.83 → 196.17 | 1/24 |
| Add TrueHD `52804c2` | 122.27 → 121.78 | +0.4% | 195.79 → 195.26 | 10/24 |
| Add JOC `29c7991` | 122.31 → 114.41 | +6.9% | 195.91 → 187.37 | 24/24 |
| Add FLAC `dc1fc0d` | 115.60 → 123.57 | -6.4% | 188.69 → 196.80 | 2/24 |
| Seventh to original eighth | 116.18 → 123.20 | -5.7% | 189.79 → 196.72 | 0/20 |

At each step we also checked two pairs of the affected codec on B
against the seventh pass, using `ma71`, `mlp`, `joc` and `flac`
respectively. Every complete output matched. The alternating gains
and losses in stereo appeared with unchanged AC-3 and render sources.

## Isolating the cause

Sampling user-space cycles every 310,019 events on 16 encodes of A
per build showed the extra work in `Mixdown::render`. The two slower
builds recorded 10,129 and 10,425 samples there, versus 8,884 and
9,084 for the two faster builds. The AC-3 encoder itself stayed between
7,403 and 7,524 samples. The mixer's entry address modulo 64 was 0, 16,
16, 48 and 16 bytes across the five successive builds.

We captured the link inputs for `dc1fc0d` with LLD's `--reproduce`.
Replaying the link without changes reproduced the original executable
byte for byte. We then isolated the mixer's text section and varied its
offset, keeping the total padding constant. The sorted symbol address
and size lists from `nm -Sn` matched across the four links after excluding
only that function. The following table compares the resulting placements
on A, using ten pairs against the original eighth pass for each.

| Offset modulo 64 | Original wall (ms) | Relinked wall (ms) | Relinked CPU (ms) |
|---:|---:|---:|---:|
| 0 | 66.38 | 61.12 | 114.43 |
| 16 | 66.68 | 66.46 | 120.58 |
| 32 | 66.24 | 60.72 | 113.67 |
| 48 | 66.10 | 60.12 | 113.38 |

Moving this one function was sufficient to reproduce the loss. These
measurements do not identify a particular processor mechanism or imply
that the same offset is costly on another machine.

## Correction

The renderer now keeps an object's gains and increments in fixed-size
local arrays for the common eight- and twelve-channel beds and writes the
resulting gains back once per span. It shares the arithmetic with the
dynamic-width path. It still processes the sources in order, advances
each gain after using it and lands exactly on the target at the end of
the ramp. It uses no heap allocation, linker directives or CPU-specific
instructions in the source.

We repeated the four placements with the correction. Each row below
compares against the seventh pass on both inputs, eight pairs per input.

| Offset modulo 64 | Stereo wall (ms) | Throughput | CPU saved | Faster |
|---:|---:|---:|---:|---:|
| 0 | 115.93 → 107.14 | +8.2% | 6.2% | 16/16 |
| 16 | 115.54 → 107.54 | +7.4% | 5.6% | 16/16 |
| 32 | 115.55 → 106.67 | +8.3% | 5.9% | 15/16 |
| 48 | 114.66 → 106.85 | +7.3% | 5.6% | 15/16 |

## Normal release build after the fix

Each row compares the indicated reference to `639090d` with the normal
linker settings using 12 alternating pairs per input on A and B. Speed
is the relative change in throughput for a fixed workload.

| Reference | Case | Wall (ms) | Speed | CPU (ms) | CPU saved | Faster |
|---|---|---:|---:|---:|---:|---:|
| Seventh | AC-3 stereo | 115.28 → 106.87 | +7.86% | 188.88 → 177.17 | 6.20% | 22/24 |
| Seventh | AC-3 5.1 | 213.32 → 213.29 | +0.01% | 332.32 → 322.60 | 2.93% | 14/24 |
| Seventh | E-AC-3 5.1 | 214.46 → 215.16 | -0.32% | 333.90 → 323.08 | 3.24% | 10/24 |
| Original eighth | AC-3 stereo | 122.79 → 107.07 | +14.68% | 196.15 → 177.82 | 9.35% | 24/24 |

On two cores, four pairs per mode on the first 480,137 samples per
channel of B gave 40.49 → 37.93 ms for stereo (+6.7% against the seventh
pass). The 5.1 cases changed by -0.6% for AC-3 and +1.1% for E-AC-3.

### Cross-codec check

We compared the corrected release build with the seventh pass on eight
cores using six pairs per mode on A and four on B. Total throughput
rose 1.98% and CPU time fell 3.84%. The totals use the sum of timings
across modes, giving longer encodes more weight.

| Case | Wall (s) | Speed | CPU (s) | CPU saved |
|---|---:|---:|---:|---:|
| `ac3` | 0.2138 → 0.2136 | 0.12% | 0.3323 → 0.3216 | 3.20% |
| `stereo` | 0.1159 → 0.1086 | 6.78% | 0.1897 → 0.1786 | 5.85% |
| `eac3` | 0.2129 → 0.2135 | -0.31% | 0.3317 → 0.3216 | 3.02% |
| `joc` | 1.3659 → 1.3488 | 1.26% | 6.7018 → 6.6072 | 1.41% |
| `lpcm` | 0.2777 → 0.2642 | 5.11% | 0.3612 → 0.3537 | 2.07% |
| `flac` | 0.1920 → 0.1993 | -3.70% | 0.6786 → 0.6589 | 2.90% |
| `opus` | 0.4853 → 0.4852 | 0.03% | 2.1616 → 2.1462 | 0.71% |
| `objects` | 0.2443 → 0.2346 | 4.15% | 0.8384 → 0.8150 | 2.79% |
| `obj-pcm` | 0.2463 → 0.2403 | 2.51% | 0.4780 → 0.4742 | 0.80% |
| `obj-opus` | 0.5322 → 0.5243 | 1.51% | 2.5827 → 2.5623 | 0.79% |
| `ma51` | 0.4919 → 0.4852 | 1.38% | 1.8477 → 1.6862 | 8.74% |
| `ma71` | 0.5360 → 0.5245 | 2.20% | 2.2082 → 2.0003 | 9.42% |
| `dca` | 0.6008 → 0.5999 | 0.16% | 2.7498 → 2.5106 | 8.70% |
| `mlp` | 2.1693 → 2.0934 | 3.62% | 10.9637 → 10.5451 | 3.82% |
| **Total** | 7.6843 → 7.5353 | 1.98% | 32.4252 → 31.1815 | 3.84% |

The FLAC bed slowdown did not repeat in 16 further pairs per input
starting with B. Wall time went from 193.31 to 191.07 ms (+1.17%
throughput, faster in 18/32 pairs) and CPU time from 665.64 to
646.89 ms (2.82% saved). Only the CPU savings were consistent.

## Verification and reproduction

The corrected build passed 864 release workspace tests with Opus and
152 debug tests across `hz-render`, `hz-programme` and `hz-cli` with
Opus. The new sample-by-sample reference checks the generic stereo
layout and both common bed widths, including interrupted ramps, silence,
zero frames, exact target arrival, additive mixing and unused output
beyond the requested span. Formatting passed, Clippy was clean for
`hz-render` and Rust 1.87 checked that crate.

All 284 comparisons in the final checks matched byte for byte. They
include the 96 focused comparisons above, the 140 cross-codec pairs,
32 extra FLAC pairs, 12 short two-core pairs and four native Atmos
comparisons on C and D with and without extra presentations.
Decoding presentation 3 from each of those four encodes reproduced the
source PCM exactly. The diagnostic placements are excluded from this count.

Use the [original protocol](encoder-eighth-pass.md#reproduction),
including the same inputs, release options and CPU mask. We kept the
checkout path, system linker and Rust 1.99 toolchain fixed on Linux
on a Ryzen 9 9950X. The first run used A then B. Each table reports
the sum of per-input medians unless a single input is named. CPU time
combines user and system time across threads. Faster counts use the
raw time pairs rounded to 0.1 ms.

For the placement experiment, capture the final link separately for
each revision. Set `TMPDIR` to an absolute scratch directory under the
checkout and `LLD` to the same LLD executable used by the toolchain.
Save the normal binary as `REFERENCE` for the replay check.

```sh
nice -n 19 ionice -c3 cargo rustc --release --locked -p hz-cli --features opus \
  --bin harlettizer -- -Clink-arg="-Wl,--reproduce=$TMPDIR/link.tar"
cd "$TMPDIR"
tar xf link.tar
cd link
nice -n 19 ionice -c3 "$LLD" @response.txt -o ../replayed
cmp ../replayed "$REFERENCE" || exit 1
symbol=$(nm ../replayed | awk '/_9hz_render7mixdown.*Mixdown6render$/{print $3}')
test -n "$symbol" || exit 1
for offset in 0 16 32 48; do
    printf 'SECTIONS { .probe : ALIGN(64) { . += %d; *(.text.%s) . += %d; } } INSERT BEFORE .text;\n' \
        "$offset" "$symbol" "$((48-offset))" >align.ld
    nice -n 19 ionice -c3 "$LLD" @response.txt -T align.ld -o "../pos$offset"
    nm -Sn "../pos$offset" | grep -v 'Mixdown6render$' >"other-$offset"
    cmp other-0 "other-$offset" || exit 1
done
```

Check the actual entry offsets with `nm -SC` before comparing the
four binaries. The section spelling depends on the Rust toolchain.
Only the diagnostic runs use this script.
