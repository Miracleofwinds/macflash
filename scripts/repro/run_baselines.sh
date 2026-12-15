#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${MACFLASH_BIN_DIR:-$ROOT_DIR/third_party/llama.cpp/build/bin}"
MODEL="${MACFLASH_MODEL:?Set MACFLASH_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
HARNESS="$ROOT_DIR/scripts/bench_real_qwen4.py"
LOG_DIR="${MACFLASH_LOG_DIR:-$ROOT_DIR/var/repro_logs}"
mkdir -p "$LOG_DIR"

PROMPT="Write a concise Python function to merge two sorted linked lists and briefly explain its time and space complexity."
COMMON_ARGS=(-m "$MODEL" -fit off -ngl 99 -nr -lm mmap -lzm on -ot per_layer_token_embd=CPU -cmoe -fa on -ctk q4_0 -ctv q4_0 --seed 42 --temp 0)

export LLAMA_MOE_CACHE_DIRECT_IO=1

# B2: 12 GiB comfort (n=128)
python3 "$HARNESS" --label "B2_12GiB_n128" --save-log "$LOG_DIR/b2_12g.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 9216 --moe-cache-cpu-share 0 -c 8192 -n 128 -no-cnv -p "$PROMPT"

# B3: 8 GiB eco (n=128)
python3 "$HARNESS" --label "B3_8GiB_Eco_n128" --save-log "$LOG_DIR/b3_8g.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 5120 --moe-cache-cpu-share 0 -c 8192 -n 128 -no-cnv -p "$PROMPT"

# B4a: 10 GiB warm steady-state (n=512, with info logs for MoE cache stats)
python3 "$HARNESS" --label "B4a_10GiB_Warm_n512" --save-log "$LOG_DIR/b4a_10g_512.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 --moe-cache-cpu-share 0 -c 8192 -n 512 -no-cnv -lv 4 -p "$PROMPT"

# B4b: 10 GiB with cpu-share=0.25 (M4 Pro SME miss compute vs GPU upload)
python3 "$HARNESS" --label "B4b_10GiB_CPUShare25_n512" --save-log "$LOG_DIR/b4b_10g_cs25.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 --moe-cache-cpu-share 0.25 -c 8192 -n 512 -no-cnv -p "$PROMPT"

# B4c: 10 GiB with native MTP-3 speculative decoding via llama-cli -st
python3 "$HARNESS" --label "B4c_10GiB_MTP3_n512" --save-log "$LOG_DIR/b4c_10g_mtp3.log" -- \
  "$BIN_DIR/llama-cli" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 --moe-cache-cpu-share 0 -c 8192 -n 512 -st --spec-type draft-mtp --spec-draft-n-max 3 -p "$PROMPT"

# B5: 32K context window with ~4K token prompt (verifies long-context RAM + zero swap)
python3 -c "
code = '''def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)
'''
with open('$LOG_DIR/long_prompt.txt', 'w') as f:
    for i in range(60):
        f.write(f'# Module section {i}\n' + code + '\n')
    f.write('\nSummarize the algorithm repeated above in 3 bullet points.\n')
"
python3 "$HARNESS" --label "B5_32K_Ctx_10GiB" --save-log "$LOG_DIR/b5_32k.log" -- \
  "$BIN_DIR/llama-completion" "${COMMON_ARGS[@]}" --moe-cache-mib 7168 --moe-cache-cpu-share 0 -c 32768 -n 128 -no-cnv -f "$LOG_DIR/long_prompt.txt"
