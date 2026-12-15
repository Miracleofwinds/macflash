#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${MACFLASH_BIN_DIR:-$ROOT_DIR/third_party/llama.cpp/build/bin}"
MODEL="${MACFLASH_MODEL:?Set MACFLASH_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
HARNESS="$ROOT_DIR/scripts/bench_real_qwen4.py"
LOG_DIR="${MACFLASH_LOG_DIR:-$ROOT_DIR/var/repro_logs}"
mkdir -p "$LOG_DIR"

PROMPT="Write a concise Python function to merge two sorted linked lists and briefly explain its time and space complexity."
PIN8='blk\.(39|13|9|1|22|23|2|5)\.ffn_(gate|up|down)_exps\.weight=MTL0'
BASE_256K=(-m "$MODEL" -fit off -ngl 99 -lm mmap -lzm on -ot "per_layer_token_embd=CPU,$PIN8" -cmoe --moe-cache-mib 5888 -fa on -ctk q4_0 -ctv q4_0 -c 262144 --seed 42 --temp 0)

unset LLAMA_MOE_CACHE_DIRECT_IO || true

# Build ~2K-token slice from prompt_18k_mixed.txt for exact multi-ubatch Layer-First OFF vs ON parity check
python3 -c "
from pathlib import Path
src = Path('$LOG_DIR/prompt_18k_mixed.txt').read_text(encoding='utf-8')
head = src[:6500]
out = head + '\n\n# Audit Footer. END_TOKEN = P8-PARITY-9021.\n\nQuestion: State the exact START_TOKEN and END_TOKEN from this audit and name the main project in one sentence.\n'
Path('$LOG_DIR/prompt_2k_parity.txt').write_text(out, encoding='utf-8')
print(f'Wrote prompt_2k_parity.txt ({len(out)} chars)')
"

# 1. Short-prompt decode parity gate (M=1 ubatch, must stay 100% byte-for-byte identical to m2_256k_12g.log)
python3 "$HARNESS" --label "P8_ShortParity_n512" --save-log "$LOG_DIR/p8_short_parity_n512.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -b 2048 -ub 256 -n 512 -no-cnv -lv 4 -p "$PROMPT"

# 2. Multi-ubatch exact A/B parity (M=~8 ubatches, -b 2048 -ub 256): OFF vs ON
MACFLASH_LAYER_FIRST=0 python3 "$HARNESS" --label "P8_MultiUb_OFF" --save-log "$LOG_DIR/p8_multiub_off.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -b 2048 -ub 256 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_2k_parity.txt"

MACFLASH_LAYER_FIRST=1 python3 "$HARNESS" --label "P8_MultiUb_ON" --save-log "$LOG_DIR/p8_multiub_on.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -b 2048 -ub 256 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_2k_parity.txt"

# 3. Real 26,252-token codebase audit: -b 16384 -ub 1024 (2 super-chunks) and -b 32768 -ub 1024 (1 super-chunk!)
MACFLASH_LAYER_FIRST=1 python3 "$HARNESS" --label "P8_Mixed26K_b16k_ub1024" --save-log "$LOG_DIR/p8_mixed26k_b16k_ub1024.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -b 16384 -ub 1024 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_18k_mixed.txt"

MACFLASH_LAYER_FIRST=1 python3 "$HARNESS" --label "P8_Mixed26K_b32k_ub1024" --save-log "$LOG_DIR/p8_mixed26k_b32k_ub1024.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -b 32768 -ub 1024 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_18k_mixed.txt"

# 4. Direct A/B vs M6 (45,435-token prompt_32k.txt: was 474.9s / 95.68 tok/s / 1,191.9 GiB in Patch 1-5, 211.3s / 215.1 tok/s / 279.9 GiB in Patch 7!)
MACFLASH_LAYER_FIRST=1 python3 "$HARNESS" --label "P8_M6_45K_b32k_ub1024" --save-log "$LOG_DIR/p8_m6_45k_b32k_ub1024.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -b 32768 -ub 1024 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_32k.txt"
