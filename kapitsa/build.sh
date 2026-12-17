#!/bin/bash
# Builds the Kapitsa that runs LittleBit-NL packs: the official source at the commit the patch was made for, plus
# kapitsa-littlebit.patch. Safe to run again: an existing source folder is rebuilt as it is, never reset.
#
#   kapitsa/build.sh              build in runs/kapitsa-src
#   kapitsa/build.sh --install    ... and copy it to ~/.local/bin/kapitsa-littlebit (what Argus starts)
#   kapitsa/build.sh --save       write the changes made in the source folder back to kapitsa-littlebit.patch
#
# KAPITSA_SRC: another source folder. KAPITSA_REPO: another repository (a local clone works offline).
# Needs an Apple-silicon Mac, Xcode's command line tools and cmake 3.24 or later.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="${KAPITSA_SRC:-$here/../runs/kapitsa-src}"
repo="${KAPITSA_REPO:-https://github.com/nace-ai/kapitsa.git}"
base=528f2a0d20e38fd55c8e792f6f53ab259e0550ef   # v0.2.45 + 9 commits

case "${1:-}" in ""|--install|--save) ;; *) echo "usage: kapitsa/build.sh [--install | --save]" >&2; exit 2;; esac

if [ "${1:-}" = "--save" ]; then
  [ -e "$src/src/kernels/lbnlmoe.metal" ] || { echo "no patched source at $src" >&2; exit 1; }
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
  git -C "$src" add -A -N
  git -C "$src" diff --binary "$base" > "$tmp/new.patch"
  [ -s "$tmp/new.patch" ] || { echo "nothing to save" >&2; exit 1; }
  GIT_INDEX_FILE="$tmp/index" git -C "$src" read-tree "$base"
  GIT_INDEX_FILE="$tmp/index" git -C "$src" apply --cached --whitespace=nowarn "$tmp/new.patch"   # it must apply cleanly
  if cmp -s "$tmp/new.patch" "$here/kapitsa-littlebit.patch"; then echo "already saved"; exit 0; fi
  cp "$here/kapitsa-littlebit.patch" "$here/kapitsa-littlebit.patch.previous"
  cp "$tmp/new.patch" "$here/kapitsa-littlebit.patch"
  echo "saved: $here/kapitsa-littlebit.patch (the one before: kapitsa-littlebit.patch.previous)"
  exit 0
fi

[ "$(uname -sm)" = "Darwin arm64" ] || { echo "Kapitsa runs on Apple-silicon Macs only" >&2; exit 1; }
command -v cmake >/dev/null || { echo "cmake is missing (brew install cmake)" >&2; exit 1; }
xcrun --find clang++ >/dev/null 2>&1 || { echo "Xcode's command line tools are missing (xcode-select --install)" >&2; exit 1; }

if [ ! -e "$src" ]; then
  echo "source: $repo at ${base:0:8} -> $src"
  mkdir -p "$src"
  git -C "$src" init -q
  git -C "$src" remote add origin "$repo"
  git -C "$src" fetch -q --depth 1 origin "$base"
  git -C "$src" checkout -q -b snug-littlebit FETCH_HEAD
  git -C "$src" apply --whitespace=nowarn "$here/kapitsa-littlebit.patch"
elif [ ! -e "$src/src/kernels/lbnlmoe.metal" ]; then
  echo "$src is there without the patch applied; move it away or apply kapitsa-littlebit.patch yourself" >&2
  exit 1
fi
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$src/build" -j "$(sysctl -n hw.ncpu)" --target kapitsa lbnl_check fn_eval
echo "built: $src/build/kapitsa"
if [ "${1:-}" = "--install" ]; then
  mkdir -p "$HOME/.local/bin"
  cp "$src/build/kapitsa" "$HOME/.local/bin/kapitsa-littlebit"
  echo "installed: $HOME/.local/bin/kapitsa-littlebit"
fi
