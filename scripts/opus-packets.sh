#!/bin/bash
# Compare the Rust encoder to two precisely defined libopus builds on Linux.
set -euo pipefail
archive=$(realpath "${1:?pass the path to opus-1.6.1.tar.gz}")
printf '%s  %s\n' 6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1 "$archive" | sha256sum -c -
cd "$(dirname "$0")/.."
mkdir -p "${CARGO_TARGET_DIR:-target}"
scratch=$(mktemp -d "$(realpath "${CARGO_TARGET_DIR:-target}")/opus-packets.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch"
unset OPUS_STATIC
mkdir "$scratch/src"
tar -xzf "$archive" -C "$scratch/src" --strip-components=1
for mode in scalar x86; do
    flags=()
    packages=(-p hz-iamf --features hz-iamf/opus)
    if [[ $mode == scalar ]]; then
        flags+=(--disable-intrinsics --disable-rtcd)
        packages+=(-p hz-opus --features hz-opus/scalar)
    elif [[ $(uname -m) != x86_64 ]]; then
        continue
    fi
    echo "libopus 1.6.1 ($mode)"
    mkdir "$scratch/$mode"
    (
        cd "$scratch/$mode"
        export CFLAGS="-O2 -ffp-contract=off -fno-tree-vectorize -fPIC"
        "$scratch/src/configure" --quiet --disable-extra-programs --disable-doc --disable-static "${flags[@]}"
        make -s -j4
    )
    export OPUS_LIB_DIR="$scratch/$mode/.libs"
    LD_LIBRARY_PATH="$OPUS_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        cargo test --release --locked "${packages[@]}" --lib opus::tests::native_ -- --include-ignored
done
