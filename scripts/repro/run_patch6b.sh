#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${MACFLASH_BIN_DIR:-$ROOT_DIR/third_party/llama.cpp/build/bin}"
MODEL="${MACFLASH_MODEL:?Set MACFLASH_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
HARNESS="$ROOT_DIR/scripts/bench_real_qwen4.py"
LOG_DIR="${MACFLASH_LOG_DIR:-$ROOT_DIR/var/repro_logs}"
mkdir -p "$LOG_DIR"

PROMPT="Write a concise Python function to merge two sorted linked lists and briefly explain its time and space complexity."
BASE_ARGS=(-m "$MODEL" -fit off -ngl 99 -lm mmap -lzm on -ot per_layer_token_embd=CPU -fa on -ctk q4_0 -ctv q4_0 -c 262144 -ub 256 --seed 42 --temp 0)

export MACFLASH_MOE_ADMISSION=0
unset LLAMA_MOE_CACHE_DIRECT_IO || true

# K=8 highest-miss layers pinned 100% on MTL0 (3,328 MiB) + 5,888 MiB MoE cache for remaining 32 layers (iso 9,216 MiB)
PIN8='blk\.(39|13|9|1|22|23|2|5)\.ffn_(gate|up|down)_exps\.weight=MTL0'
python3 "$HARNESS" --label "P6b_K8_256K_n512" --save-log "$LOG_DIR/p6b_k8_n512.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_ARGS[@]}" -ot "$PIN8" -cmoe --moe-cache-mib 5888 -n 512 -no-cnv -lv 4 -p "$PROMPT"

python3 "$HARNESS" --label "P6b_K8_256K_MTP3" --save-log "$LOG_DIR/p6b_k8_mtp3.log" -- \
  "$BIN_DIR/llama-cli" "${BASE_ARGS[@]}" -ot "$PIN8" -cmoe --moe-cache-mib 5888 -n 512 -st --spec-type draft-mtp --spec-draft-n-max 3 -p "$PROMPT"

# K=12 highest-miss layers pinned 100% on MTL0 (4,992 MiB) + 4,224 MiB MoE cache for remaining 28 layers (iso 9,216 MiB)
PIN12='blk\.(39|13|9|1|22|23|2|5|12|18|14|11)\.ffn_(gate|up|down)_exps\.weight=MTL0'
python3 "$HARNESS" --label "P6b_K12_256K_n512" --save-log "$LOG_DIR/p6b_k12_n512.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_ARGS[@]}" -ot "$PIN12" -cmoe --moe-cache-mib 4224 -n 512 -no-cnv -lv 4 -p "$PROMPT"

python3 "$HARNESS" --label "P6b_K12_256K_MTP3" --save-log "$LOG_DIR/p6b_k12_mtp3.log" -- \
  "$BIN_DIR/llama-cli" "${BASE_ARGS[@]}" -ot "$PIN12" -cmoe --moe-cache-mib 4224 -n 512 -st --spec-type draft-mtp --spec-draft-n-max 3 -p "$PROMPT"
