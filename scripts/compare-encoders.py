#!/usr/bin/env python3
"""Compare release encoders on the same master. Run inside a CPU affinity mask."""
import argparse
import filecmp
import os
from pathlib import Path
import resource
import statistics
import subprocess
import tempfile
import time

CASES = {
    "ac3": "ac3",
    "stereo": "ac3 --layout 2.0",
    "eac3": "ac3 --eac3 --bitrate 768",
    "joc": "ac3 --eac3 --joc --bitrate 768",
    "lpcm": "iamf --codec lpcm",
    "flac": "iamf --codec flac",
    "opus": "iamf --codec opus",
    "objects": "iamf --objects",
    "obj-pcm": "iamf --objects --codec lpcm",
    "obj-opus": "iamf --objects --codec opus",
    "ma51": "dts --layout 5.1 --bits 16",
    "ma71": "dts --layout 7.1",
    "dca": "dts",
    "mlp": "encode --cluster 16",
}

# Additional immersive modes require a pre-clustered master or a specific
# target width. Keep the default cross-codec comparison usable on either bed.
EXTRA_CASES = {
    "immersive": "encode",
    "presentations": "encode --presentations",
    "cluster12": "encode --cluster 12 --presentations",
    "cluster16": "encode --cluster 16 --presentations",
}


def run(binary, args, case, out):
    mode = CASES.get(case) or EXTRA_CASES[case]
    command = [binary, *mode.split(), "--config", os.devnull, args.master, "--out", out]
    if args.frames is not None:
        command.extend(["--frames", str(args.frames)])
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    result = subprocess.run(command, capture_output=True)
    wall = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if result.returncode or not out.stat().st_size:
        raise SystemExit(f"{case}: {result.stderr.decode()}")
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    return wall, cpu


def compare(args, case, scratch):
    outputs = [scratch / "a.bin", scratch / "b.bin"]
    binaries = [args.reference, args.candidate]
    times = [[], []]
    for cycle in range(args.pairs):
        for i in (cycle % 2, 1 - cycle % 2):
            outputs[i].unlink(missing_ok=True)
            times[i].append(run(binaries[i], args, case, outputs[i]))
            if i or cycle:
                filecmp.clear_cache()
                if not filecmp.cmp(*outputs, shallow=False):
                    raise SystemExit(f"{case} pair {cycle + 1}: streams differ")
    if args.raw:
        print(case, "wall pairs", [(round(x[0], 4), round(y[0], 4)) for x, y in zip(*times)])
    (a, ca), (b, cb) = [map(statistics.median, zip(*runs)) for runs in times]
    print(f"{case:8} {a:7.3f} {b:7.3f} {a/b:6.3f} {ca:7.3f} {cb:7.3f} identical", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=lambda p: Path(p).resolve())
    parser.add_argument("candidate", type=lambda p: Path(p).resolve())
    parser.add_argument("master", type=Path)
    parser.add_argument(
        "--cases", nargs="+", choices=[*CASES, *EXTRA_CASES], default=list(CASES)
    )
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--frames", type=int)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("need at least one pair")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be a positive integer")
    Path("target").mkdir(exist_ok=True)
    print("case      wall A  wall B  speed   CPU A   CPU B  output")
    with tempfile.TemporaryDirectory(dir="target") as temp:
        for case in args.cases:
            compare(args, case, Path(temp))


if __name__ == "__main__":
    main()
