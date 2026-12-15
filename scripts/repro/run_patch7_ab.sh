#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${MACFLASH_BIN_DIR:-$ROOT_DIR/third_party/llama.cpp/build/bin}"
MODEL="${MACFLASH_MODEL:?Set MACFLASH_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
HARNESS="$ROOT_DIR/scripts/bench_real_qwen4.py"
LOG_DIR="${MACFLASH_LOG_DIR:-$ROOT_DIR/var/repro_logs}"
mkdir -p "$LOG_DIR"
PROJ_DIR="$ROOT_DIR"

PROMPT="Write a concise Python function to merge two sorted linked lists and briefly explain its time and space complexity."
PIN8='blk\.(39|13|9|1|22|23|2|5)\.ffn_(gate|up|down)_exps\.weight=MTL0'
BASE_256K=(-m "$MODEL" -fit off -ngl 99 -lm mmap -lzm on -ot per_layer_token_embd=CPU -ot "$PIN8" -cmoe --moe-cache-mib 5888 -fa on -ctk q4_0 -ctv q4_0 -c 262144 --seed 42 --temp 0)

unset LLAMA_MOE_CACHE_DIRECT_IO || true

# Build realistic NON-REPETITIVE ~18K-token mixed codebase prompt from real project C++/Metal/Python/Markdown files
python3 -c "
from pathlib import Path
proj = Path('$PROJ_DIR')
files = sorted(list((proj / 'src').glob('*')) + list((proj / 'shaders').glob('*')) + list((proj / 'include/macflash').glob('*')) + [proj / 'README.md', proj / 'docs/ARCHITECTURE.md', proj / 'patches/macflash-llama-cpp.patch'])
parts = ['# Real Codebase Audit. START_TOKEN = P7-ALPHA-5104.\n\n']
total_chars = 0
for f in files:
    if f.is_file():
        txt = f.read_text(errors='replace')
        if total_chars + len(txt) > 72000:
            txt = txt[:max(0, 72000 - total_chars)]
        if txt:
            parts.append(f'=== FILE: {f.relative_to(proj)} ===\n{txt}\n\n')
            total_chars += len(txt)
        if total_chars >= 72000:
            break
parts.append('# Audit Footer. END_TOKEN = P7-OMEGA-8372.\n\nQuestion: State the exact START_TOKEN and END_TOKEN from this codebase audit and name the main project in one short paragraph.\n')
Path('$LOG_DIR/prompt_18k_mixed.txt').write_text(''.join(parts), encoding='utf-8')
print(f'Wrote prompt_18k_mixed.txt ({total_chars} chars)')
"

# 1. Parity & decode sanity check
python3 "$HARNESS" --label "P7_Parity_n512_ub256" --save-log "$LOG_DIR/p7_parity_n512.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -ub 256 -n 512 -no-cnv -lv 4 -p "$PROMPT"

# 2. Real non-repetitive ~18K mixed codebase prompt: -ub 256 vs 512 vs 1024
python3 "$HARNESS" --label "P7_Mixed18K_ub256" --save-log "$LOG_DIR/p7_mixed18k_ub256.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -ub 256 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_18k_mixed.txt"

python3 "$HARNESS" --label "P7_Mixed18K_ub512" --save-log "$LOG_DIR/p7_mixed18k_ub512.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -ub 512 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_18k_mixed.txt"

python3 "$HARNESS" --label "P7_Mixed18K_ub1024" --save-log "$LOG_DIR/p7_mixed18k_ub1024.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -ub 1024 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_18k_mixed.txt" || true

# 3. Direct apples-to-apples vs M6 (exact 45,435-token prompt_32k.txt that took 474.9s / 95.68 tok/s / 1.19 TiB!)
python3 "$HARNESS" --label "P7_M6_45K_ub512" --save-log "$LOG_DIR/p7_m6_45k_ub512.log" -- \
  "$BIN_DIR/llama-completion" "${BASE_256K[@]}" -ub 512 -n 128 -no-cnv -lv 4 -f "$LOG_DIR/prompt_32k.txt"
