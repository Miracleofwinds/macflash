#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${MACFLASH_BIN_DIR:-$ROOT_DIR/third_party/llama.cpp/build/bin}"
MODEL="${MACFLASH_MODEL:?Set MACFLASH_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
HARNESS="$ROOT_DIR/scripts/bench_real_qwen4.py"
LOG_DIR="${MACFLASH_LOG_DIR:-$ROOT_DIR/var/repro_logs}"
mkdir -p "$LOG_DIR"

PROMPT="Write a concise Python function to merge two sorted linked lists and briefly explain its time and space complexity."
# Zero extra flags needed: MacFlash sets Apple Silicon defaults automatically!
COMMON_256K=(-m "$MODEL" -fit off -ngl 99 -lm mmap -lzm on -ot per_layer_token_embd=CPU -cmoe -fa on -ctk q4_0 -ctv q4_0 -c 262144 -ub 256 --seed 42 --temp 0)

unset LLAMA_MOE_CACHE_DIRECT_IO || true

# M1: 256K context + 7 GiB MoE cache (~10 GiB phys)
python3 "$HARNESS" --label "M1_256K_10GiB_n512" --save-log "$LOG_DIR/m1_256k_10g.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_256K[@]}" --moe-cache-mib 7168 -n 512 -no-cnv -lv 4 -p "$PROMPT"

# M2: 256K context + 9 GiB MoE cache (~12 GiB phys)
python3 "$HARNESS" --label "M2_256K_12GiB_n512" --save-log "$LOG_DIR/m2_256k_12g.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_256K[@]}" --moe-cache-mib 9216 -n 512 -no-cnv -lv 4 -p "$PROMPT"

# M3: 256K context + 11 GiB MoE cache (~14 GiB phys)
python3 "$HARNESS" --label "M3_256K_14GiB_n512" --save-log "$LOG_DIR/m3_256k_14g.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_256K[@]}" --moe-cache-mib 11264 -n 512 -no-cnv -lv 4 -p "$PROMPT"

# M4: 256K context + 13 GiB MoE cache (~16 GiB phys)
python3 "$HARNESS" --label "M4_256K_16GiB_n512" --save-log "$LOG_DIR/m4_256k_16g.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_256K[@]}" --moe-cache-mib 13312 -n 512 -no-cnv -lv 4 -p "$PROMPT"

# M5a: 256K context + 11 GiB MoE cache (~14 GiB phys) + Native MTP-3
python3 "$HARNESS" --label "M5a_256K_14GiB_MTP3" --save-log "$LOG_DIR/m5a_256k_14g_mtp3.log" -- \
  "$BIN_DIR/llama-cli" "${COMMON_256K[@]}" --moe-cache-mib 11264 -n 512 -st --spec-type draft-mtp --spec-draft-n-max 3 -p "$PROMPT"

# M5b: 256K context + 13 GiB MoE cache (~16 GiB phys) + Native MTP-3
python3 "$HARNESS" --label "M5b_256K_16GiB_MTP3" --save-log "$LOG_DIR/m5b_256k_16g_mtp3.log" -- \
  "$BIN_DIR/llama-cli" "${COMMON_256K[@]}" --moe-cache-mib 13312 -n 512 -st --spec-type draft-mtp --spec-draft-n-max 3 -p "$PROMPT"

# M6: Real ~32K-token structured codebase prompt inside 256K context with needle-in-a-haystack verification
python3 -c "
block = '''def partition_and_sort(items, key_fn=None):
    if len(items) <= 1:
        return items
    pivot = items[len(items) // 2]
    p_val = key_fn(pivot) if key_fn else pivot
    lo = [x for x in items if (key_fn(x) if key_fn else x) < p_val]
    eq = [x for x in items if (key_fn(x) if key_fn else x) == p_val]
    hi = [x for x in items if (key_fn(x) if key_fn else x) > p_val]
    return partition_and_sort(lo, key_fn) + eq + partition_and_sort(hi, key_fn)
'''
with open('$LOG_DIR/prompt_32k.txt', 'w') as f:
    f.write('# Repository audit log. Early deployment secret code: MACFLASH-ALPHA-7492.\n\n')
    for i in range(360):
        f.write(f'# File module_{i:03d}.py\n' + block + '\n')
    f.write('# Final deployment checksum code: MACFLASH-OMEGA-9183.\n\n')
    f.write('Question: What are the two exact MACFLASH codes mentioned near the beginning and end of this log, and what sorting algorithm is implemented in the modules? Answer concisely.\n')
"

python3 "$HARNESS" --label "M6_256K_Real32KPrompt_14GiB" --save-log "$LOG_DIR/m6_256k_32kprompt.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_256K[@]}" --moe-cache-mib 11264 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_32k.txt"
