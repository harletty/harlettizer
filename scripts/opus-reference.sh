#!/bin/bash
# Usage: bash scripts/opus-reference.sh /path/to/opus-1.6.1
set -eu
src=${1:?pass the path to the unpacked libopus 1.6.1 release}
src=$(realpath "$src")
grep -Fxq 'PACKAGE_VERSION="1.6.1"' "$src/package_version" || {
    echo 'Expected the libopus 1.6.1 release' >&2
    exit 1
}
cd "$(dirname "$0")/.."
mkdir -p "${CARGO_TARGET_DIR:-target}"
scratch=$(mktemp -d "${CARGO_TARGET_DIR:-target}/opus-reference.XXXXXX")
trap 'rm -f "$scratch/probe" "$scratch/results"; rmdir "$scratch"' EXIT
export TMPDIR="$scratch"
"${CC:-cc}" -std=c99 -O2 -ffp-contract=off -ffunction-sections -fdata-sections \
    -DOPUS_BUILD -DVAR_ARRAYS -I"$src" -I"$src/include" -I"$src/celt" -I"$src/silk" \
    scripts/opus-reference.c "$src"/celt/{modes,kiss_fft,mdct,bands,celt_encoder,entenc,entcode,laplace,cwrs,vq}.c \
    -Wl,--gc-sections -lm -o "$scratch/probe"
"$scratch/probe" > "$scratch/results"
HZ_OPUS_REFERENCE="$(realpath "$scratch/results")" cargo test --locked --release -p hz-opus --test stages
