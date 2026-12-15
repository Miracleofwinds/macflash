#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${MACFLASH_BIN_DIR:-$ROOT_DIR/third_party/llama.cpp/build/bin}"
MODEL="${MACFLASH_MODEL:?Set MACFLASH_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
HARNESS="$ROOT_DIR/scripts/bench_real_qwen4.py"
LOG_DIR="${MACFLASH_LOG_DIR:-$ROOT_DIR/var/repro_logs}"
mkdir -p "$LOG_DIR"

PROMPT="Write a concise Python function to merge two sorted linked lists and briefly explain its time and space complexity."
COMMON_ARGS=(-m "$MODEL" -fit off -ngl 99 -lm mmap -lzm on -ot per_layer_token_embd=CPU -cmoe -fa on -ctk q4_0 -ctv q4_0 --seed 42 --temp 0)

unset LLAMA_MOE_CACHE_DIRECT_IO || true

python3 "$HARNESS" --label "Patch5_P1_10GiB_n128" --save-log "$LOG_DIR/p5_verify_p1.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 -c 8192 -n 128 -no-cnv -lv 4 -p "$PROMPT"

python3 "$HARNESS" --label "Patch5_P5_32K_10GiB" --save-log "$LOG_DIR/p5_verify_32k.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 -c 32768 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/long_prompt.txt"
