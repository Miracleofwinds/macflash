#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${MACFLASH_BIN_DIR:-$ROOT_DIR/third_party/llama.cpp/build/bin}"
MODEL="${MACFLASH_MODEL:?Set MACFLASH_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
HARNESS="$ROOT_DIR/scripts/bench_real_qwen4.py"
LOG_DIR="${MACFLASH_LOG_DIR:-$ROOT_DIR/var/repro_logs}"
mkdir -p "$LOG_DIR"

PROMPT="Write a concise Python function to merge two sorted linked lists and briefly explain its time and space complexity."
# Notice: NO -nr and NO LLAMA_MOE_CACHE_DIRECT_IO=1 — MacFlash sets Apple Silicon defaults automatically!
COMMON_ARGS=(-m "$MODEL" -fit off -ngl 99 -lm mmap -lzm on -ot per_layer_token_embd=CPU -cmoe -fa on -ctk q4_0 -ctv q4_0 --seed 42 --temp 0)

unset LLAMA_MOE_CACHE_DIRECT_IO || true

# P1: 10 GiB balanced (n=128) — exact A/B match for B1 + zero-flag test
python3 "$HARNESS" --label "P1_MacFlash_10GiB_n128" --save-log "$LOG_DIR/p1_10g.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 -c 8192 -n 128 -no-cnv -lv 4 -p "$PROMPT"

# P3: 8 GiB eco (n=128) — exact A/B match for B3
python3 "$HARNESS" --label "P3_MacFlash_8GiB_Eco_n128" --save-log "$LOG_DIR/p3_8g.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 5120 -c 8192 -n 128 -no-cnv -p "$PROMPT"

# P4a: 10 GiB warm steady-state (n=512) — exact A/B match for B4a
python3 "$HARNESS" --label "P4a_MacFlash_10GiB_Warm_n512" --save-log "$LOG_DIR/p4a_10g_512.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 -c 8192 -n 512 -no-cnv -lv 4 -p "$PROMPT"

# P4c: 10 GiB with native MTP-3 speculative decoding — exact A/B match for B4c
python3 "$HARNESS" --label "P4c_MacFlash_10GiB_MTP3_n512" --save-log "$LOG_DIR/p4c_10g_mtp3.log" -- \
  "$BIN_DIR/llama-cli" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 -c 8192 -n 512 -st --spec-type draft-mtp --spec-draft-n-max 3 -p "$PROMPT"

# P5: 32K context window with ~4K token prompt — exact A/B match for B5
python3 "$HARNESS" --label "P5_MacFlash_32K_Ctx_10GiB" --save-log "$LOG_DIR/p5_32k.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 -c 32768 -n 128 -no-cnv -f "$LOG_DIR/long_prompt.txt"
