#!/usr/bin/env bash
# Install the harlettizer you use every day, out of cargo's target/.
#
# Whatever names the installed copy keeps working when a checkout is cleaned or
# rebuilt. A build under target/ (cargo build, cargo run) is a dev copy.
#
#   scripts/install-local.sh               build main and install it
#   scripts/install-local.sh --any-branch  install the current branch anyway
#   scripts/install-local.sh --gpu hip     with a GPU backend, hip or cuda
#
# Builds native Opus in release. The GPU backends read their own settings from
# the environment (ROCM_PATH, HZ_ARCH, CUDA_PATH...): see docs/gpu.md.
# python3 reads Cargo's build messages, to find where it put the program.
#
# Installs into $PREFIX (default ~/.local):
#   bin/harlettizer
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
# A relative PREFIX is read from where the script was started, not from the
# checkout it moves to.
case "$PREFIX" in
  /*) ;;
  *) PREFIX="$PWD/$PREFIX" ;;
esac

any_branch=0
gpu=""
while [ $# -gt 0 ]; do
  case "$1" in
    --any-branch) any_branch=1 ;;
    --gpu)
      case "${2:-}" in
        hip|cuda) gpu="$2"; shift ;;
        *) echo "--gpu takes hip or cuda (see --help)" >&2; exit 2 ;;
      esac
      ;;
    -h|--help) awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
features="opus${gpu:+,$gpu}"

cd "$REPO"
branch="$(git symbolic-ref --short -q HEAD || echo '(detached HEAD)')"
if [ "$any_branch" = 0 ]; then
  if [ "$branch" != main ]; then
    echo "on $branch, not main: the installed copy is the one you rely on." >&2
    echo "Switch to main, or pass --any-branch to install this branch anyway." >&2
    exit 1
  fi
  if [ -n "$(git status --porcelain)" ]; then
    echo "the checkout has uncommitted changes; commit or stash them first," >&2
    echo "or pass --any-branch to install them anyway." >&2
    exit 1
  fi
fi
version="$(git describe --always --dirty)"

bin="$PREFIX/bin/harlettizer"
# Said before the build, while there is still time to stop it.
if [ -z "$gpu" ] && [ -x "$bin" ] && command -v ldd >/dev/null; then
  case "$(ldd "$bin" 2>/dev/null || true)" in
    *libamdhip64*) had=hip ;;
    *libcudart*) had=cuda ;;
    *) had="" ;;
  esac
  if [ -n "$had" ]; then
    echo "note: the installed copy has the $had GPU backend and this one will not;" \
      "pass --gpu $had to keep it." >&2
  fi
fi

# The program is where Cargo says it put it: a target-dir or a build target in
# a Cargo configuration moves it out of target/release. Its messages are JSON,
# read by a JSON parser, since that directory may be named with any character
# a file name can hold.
command -v python3 >/dev/null || {
  echo "python3 is needed to read Cargo's build messages" >&2
  exit 1
}
messages="$(cargo build --release --locked -p hz-cli --features "$features" \
  --message-format=json-render-diagnostics)"
built=""
IFS= read -r -d '' built < <(
  printf '%s\n' "$messages" | python3 -I -c '
import json, sys
built = ""
for line in sys.stdin:
    if not line.startswith("{"):
        continue
    m = json.loads(line)
    if m.get("reason") == "compiler-artifact" and m.get("executable") \
            and "bin" in m["target"]["kind"] and m["target"]["name"] == "harlettizer":
        built = m["executable"]
sys.stdout.write(built + "\0")
') || true
if [ -z "$built" ] || [ ! -f "$built" ]; then
  echo "cargo did not report a harlettizer it built; nothing installed" >&2
  exit 1
fi

install -d "$PREFIX/bin"
# Copied beside the old one and renamed over it: a run in progress keeps its
# file. Run once first, so a copy that cannot start never replaces one that can.
install -m 755 "$built" "$bin.new"
if ! "$bin.new" --version >/dev/null; then
  rm -f "$bin.new"
  echo "the new build does not start; $bin is left as it was" >&2
  exit 1
fi
mv -f "$bin.new" "$bin"

echo "installed harlettizer $version ($branch, $features) as $bin, built in $(dirname "$built")"
found="$(command -v harlettizer || true)"
if [ "$found" != "$bin" ]; then
  echo "note: harlettizer on PATH is ${found:-nothing}, not $bin;" \
    "name the installed copy by its full path where it matters." >&2
fi
