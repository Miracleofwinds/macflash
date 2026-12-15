#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${MACFLASH_BIN_DIR:-$ROOT_DIR/third_party/llama.cpp/build/bin}"
MODEL="${MACFLASH_MODEL:?Set MACFLASH_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
HARNESS="$ROOT_DIR/scripts/bench_real_qwen4.py"
LOG_DIR="${MACFLASH_LOG_DIR:-$ROOT_DIR/var/repro_logs}"
mkdir -p "$LOG_DIR"

PROMPT="Write a concise Python function to merge two sorted linked lists and briefly explain its time and space complexity."
COMMON_256K=(-m "$MODEL" -fit off -ngl 99 -lm mmap -lzm on -ot per_layer_token_embd=CPU -cmoe --moe-cache-mib 9216 -fa on -ctk q4_0 -ctv q4_0 -c 262144 -ub 256 --seed 42 --temp 0)

unset LLAMA_MOE_CACHE_DIRECT_IO || true

# Test 1: Patch 6a alone + 40-layer miss profile (admission=0)
MACFLASH_MOE_ADMISSION=0 MACFLASH_MOE_LAYER_STATS=1 python3 "$HARNESS" \
  --label "P6a_256K_12GiB_n512" --save-log "$LOG_DIR/p6a_256k_n512.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_256K[@]}" -n 512 -no-cnv -lv 4 -p "$PROMPT"

MACFLASH_MOE_ADMISSION=0 python3 "$HARNESS" \
  --label "P6a_256K_12GiB_MTP3" --save-log "$LOG_DIR/p6a_256k_mtp3.log" -- \
  "$BIN_DIR/llama-cli" "${COMMON_256K[@]}" -n 512 -st --spec-type draft-mtp --spec-draft-n-max 3 -p "$PROMPT"

# Test 2: Patch 6a + 6c (admission=1)
MACFLASH_MOE_ADMISSION=1 python3 "$HARNESS" \
  --label "P6ac_256K_12GiB_n512" --save-log "$LOG_DIR/p6ac_256k_n512.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_256K[@]}" -n 512 -no-cnv -lv 4 -p "$PROMPT"

MACFLASH_MOE_ADMISSION=1 python3 "$HARNESS" \
  --label "P6ac_256K_12GiB_MTP3" --save-log "$LOG_DIR/p6ac_256k_mtp3.log" -- \
  "$BIN_DIR/llama-cli" "${COMMON_256K[@]}" -n 512 -st --spec-type draft-mtp --spec-draft-n-max 3 -p "$PROMPT"
