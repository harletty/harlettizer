# Encoder performance, fourteenth pass

The E-AC-3 JOC encoder used **1.30–1.65% less CPU** at 448, 768 and
1024 kb/s in full-input comparisons with output discarded. Throughput
rose **1.12–2.85%** across those runs against the
[thirteenth pass](encoder-thirteenth-pass.md). The 14-mode comparison
was close to flat overall. All 62 file pairs matched byte for byte.

## E-AC-3 JOC results

Times in milliseconds are the sums of the two input medians.
Throughput change is reference wall time divided by candidate wall
time minus one. CPU saved is one minus candidate CPU time divided
by reference CPU time, including user and system time on all threads.
Positive percentages indicate improvements.

| Bitrate (kb/s) | Run | Wall (ms) | Throughput | CPU (ms) | CPU saved |
|---:|---|---:|---:|---:|---:|
| 768 | Discard | 1459.55 → 1419.09 | 2.85% | 6257.12 → 6174.62 | 1.32% |
| 768 | Discard repeat | 1343.25 → 1328.39 | 1.12% | 6312.43 → 6219.69 | 1.47% |
| 768 | Files | 1929.81 → 1839.06 | 4.93% | 6257.01 → 6078.18 | 2.86% |
| 768 | File repeat | 7012.33 → 5767.93 | 21.57% | 6834.51 → 6566.42 | 3.92% |
| 448 | Files | 1804.51 → 1661.88 | 8.58% | 6269.30 → 6181.03 | 1.41% |
| 448 | Discard | 1304.56 → 1272.43 | 2.52% | 6300.18 → 6195.97 | 1.65% |
| 1024 | Files | 1580.27 → 1584.39 | -0.26% | 6295.43 → 6267.53 | 0.44% |
| 1024 | Discard | 1290.07 → 1267.56 | 1.78% | 6230.50 → 6149.24 | 1.30% |
| 768 | Two cores, prefix | 885.05 → 877.67 | 0.84% | 1326.51 → 1296.09 | 2.29% |
| 768 | 14-mode discard run | 1296.90 → 1271.83 | 1.97% | 6252.57 → 6158.31 | 1.51% |

The 768 kb/s candidate finished first in 18 of 28 dedicated full-input
discard pairs. On two cores CPU time fell on both prefixes but B took
1.43% longer. The 448 kb/s and 1024 kb/s discard runs favoured the
candidate in ten and nine of ten pairs respectively.

File timings were more variable. For instance, at 1024 kb/s on A the
candidate took 4.163, 1.092 and 1.019 s. At 448 kb/s on B it took
0.486, 0.482 and 1.294 s. The large 448 kb/s file gain should be
treated with caution. The 768 kb/s candidate won 20 of 22 file
pairs. In the repeat on A, the reference ranged from 0.832 to
9.740 s and the candidate from 0.798 to 9.602 s under heavy I/O
pressure. We exclude that 21.57% gain from the speed estimate.

## Other modes

Across all 14 modes in 84 discard pairs, total wall time fell from
6967.60 to 6962.35 ms (+0.08% throughput) and CPU time fell 0.18%.
Unchanged modes ranged from −3.34% to +2.97% in throughput. This
spread is larger than the aggregate change. The 14-mode file run
served only to check outputs. On A, one unchanged AC-3 encode took
2.389 s on the reference versus 0.123 s on the candidate.

Stereo AC-3 lost 3.34% throughput and DTS 5.1 used 1.26% more CPU
in the cross-codec run. In a separate ten-pair discard check per
input (B then A) stereo lost 0.50% throughput and used 0.25% more
CPU. DTS 5.1 gained 0.12% throughput and saved 0.01% CPU. The larger
changes did not reproduce.

## What changed

For each object and band, the encoder compares a gradual change of
gains with a step at each possible slot. The fit of the gradual
change needs the product of the slot matrix with the held gains.
The cost of holding the previous gains up to a split uses the same
product. Share it during the first 24 slots. This saves 24 matrix
products per band per object each time the encoder weighs the steps.

The slot matrices are symmetric by construction. Sums of those
matrices accumulate both halves in the same slot order. Accumulating
the columns together therefore produces each row's dot product in
the original order, with the same initial value as a Rust floating
point sum. The helper uses a fixed seven-element array with no heap
allocation. The candidate retains all split positions, the same
quantisation trials and the same payload budget.

The test that compares each object's ramp and steps now computes
its reference errors using the old scalar dot products, independently
of both changes. It compares all split costs bit for bit for five
and seven channels, two ridge values and two starting histories.

## Screening

On input A, a user-cycle profile of JOC attributed 12.27% to the
object fitting closure and 4.03% to the error calculation. We
compared changes separately with output discarded. The first change
alone gained 1.20% throughput and saved 1.04% CPU in five pairs per
input. Column accumulation on top of it saved another 0.52% CPU
in six pairs per input. The apparent 3.58% throughput gain in this
second comparison was sensitive to stalls on A. The final comparisons
above use the original reference directly.

- Grouping the subbands by band saved 0.33% CPU and gained 0.31%
  throughput. A compile-time band index saved 0.33% CPU but lost
  0.23% throughput. We left both out.
- Fixed-size loops for the first four transform stages lost 0.93%
  throughput. With AVX2 they still lost 0.66% relative to the build
  without either transform change. Doubling the minimum Rayon job
  size increased CPU time by 0.23%. Specialising the product by
  channel count gave essentially unchanged throughput.
- The TrueHD profile put 24.96% of cycles in filter choice and 17.43%
  in the entropy sweep. Keeping wide feedback values saved 0.49%
  CPU and gained 0.45% throughput with mixed results by input.
  Moving the subtraction off the feedback chain then lost 3.50%
  throughput and used 0.39% more CPU. We kept the original TrueHD
  code. The trials used four pairs per input with 16 elements.

## Protocol and checks

Use the [fifth-pass inputs A and B](encoder-fifth-pass.md#protocol),
49.344 s and 20.003 s at 48 kHz. Build `4b48da1` (same tree as merge
`c1e155d`) and `0ad82a2` at the same path with
`cargo build --release --locked -p hz-cli --features opus` and save
the executables separately. Use the same Linux machine with a Ryzen
9 9950X, Rust 1.99, CPUs 8–15, six Rayon workers, one OpenMP thread,
nice 19 and idle I/O priority. The desktop remained in use. No other
architecture was timed.

Run `scripts/compare-encoders.py` with `--raw` and six decimal places
for printed medians. Each pair alternates which executable runs first.
For timings without writes, use a copy that passes `/dev/null` as the
output and checks the exit code only. All other runs compare nonempty
files byte for byte. Pair counts below apply to each input and mode.

- At 768 kb/s use `--cases joc` with eight discard pairs on A then B,
  five file pairs on B then A and six more discard pairs on B then A.
- For 448 and 1024 kb/s copy the JOC case and change only the bitrate.
  Run three file pairs per bitrate on A then B.
- For all 14 default modes run one file pair and three discard pairs
  on A then B. Use full inputs throughout these comparisons.
- Restrict the two-core run to CPUs 8–9 with five JOC discard pairs
  on the first 480,137 samples per channel of A and B at 768 kb/s.
- Back on CPUs 8–15, use five discard pairs at 1024 then 448 kb/s
  on B then A. Repeat the 768 kb/s file run with six pairs on A
  then B.

The 62 file comparisons cover 22 dedicated pairs at 768 kb/s,
six each at 448 and 1024 kb/s, and 28 across all modes.

The workspace release suite with Opus passed 874 tests. The JOC crate
passed 37 serial release tests, 38 parallel tests each in release and
debug and 38 parallel release tests on Rust 1.87. None were ignored.
Formatting, diff checks and Clippy with warnings denied on all JOC
targets with parallelism and no dependencies passed.
