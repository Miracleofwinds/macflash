#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
ll="$PWD/third_party/llama.cpp"
bin="$ll/build/bin"
work="$(mktemp -d "${TMPDIR:-/tmp}/macflash-cram.XXXXXX")"
trap 'rm -rf "$work"' EXIT
clang++ -std=c++17 -I"$ll/tools/server" -I"$ll/build/tools/server" \
  -I"$ll/tools/mtmd" -I"$ll/common" -I"$ll/include" -I"$ll/ggml/include" \
  -I"$ll/vendor" -I"$ll" tests/test_patch13_prompt_cache.cpp \
  -L"$bin" "-Wl,-rpath,$bin" -lllama-server-impl -lllama-common -lmtmd \
  -lllama -lggml -lggml-base -o "$work/check_prompt_cache"
TMPDIR="$work" "$work/check_prompt_cache"
