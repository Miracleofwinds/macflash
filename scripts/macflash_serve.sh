#!/usr/bin/env bash
set -euo pipefail

# MacFlash local llama-server launcher for Qwen4-35B-A3B-UD-IQ4_XS on Apple Silicon
# (Tip: for hardware-adaptive planning across any Mac RAM size or GGUF MoE model, use `./macflash serve <model.gguf>`!)
# Profiles:
#   256k        (default): 256K ctx, 8 high-entropy layers pinned on MTL0 + 5888 MiB MoE cache + Layer-First (-b 16384 -ub 1024)
#                          (~8.2-9.8 GiB phys, 0 swap, ~301-360 tok/s prefill, ~27.3 tok/s raw / ~33.4 t/s MTP-3)
#   256k-global          : 256K ctx, 9216 MiB global MoE cache + -b 16384 -ub 1024 (~11.2-12.1 GiB phys)
#   eco                  : 256K ctx, 7168 MiB global MoE cache + -b 16384 -ub 1024 (~9.2 GiB phys, 0 swap)
#   8k-eco               : 8K ctx,   5120 MiB global MoE cache + -b 4096  -ub 512  (~5.4 GiB phys, 0 swap, fits 16 GB Macs)

PROFILE="${1:-256k}"
PORT="${MACFLASH_PORT:-8000}"
HOST="${MACFLASH_HOST:-127.0.0.1}"
MTP="${MACFLASH_MTP:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${MACFLASH_SERVER_BIN:-$ROOT_DIR/third_party/llama.cpp/build/bin/llama-server}"
MODEL="${2:-${MACFLASH_MODEL:-}}"
SLOT_DIR="${MACFLASH_SLOT_DIR:-$ROOT_DIR/var/slots}"

if [[ -z "$MODEL" ]]; then
  echo "Usage: MACFLASH_MODEL=/path/to/model.gguf $0 [256k|256k-global|eco|8k-eco]" >&2
  echo "   or: $0 [profile] /path/to/model.gguf" >&2
  exit 2
fi

OT_SPEC="per_layer_token_embd=CPU"
case "$PROFILE" in
  256k)
    # Patch 6b + Patch 7 + Patch 8: pin top-8 highest-miss layers on zero-copy MTL0_Mapped
    # + Layer-First super-chunk prefill (-b 16384 -ub 1024 -> ~352 tok/s pp, ~19.6 GiB SSD read, 0 swap)
    OT_SPEC='per_layer_token_embd=CPU,blk\.(39|13|9|1|22|23|2|5)\.ffn_(gate|up|down)_exps\.weight=MTL0'
    MOE_CACHE_MIB=5888
    CTX_SIZE=262144
    BATCH="${MACFLASH_BATCH:-16384}"
    UBATCH="${MACFLASH_UBATCH:-1024}"
    ;;
  256k-global)
    MOE_CACHE_MIB=9216
    CTX_SIZE=262144
    BATCH="${MACFLASH_BATCH:-16384}"
    UBATCH="${MACFLASH_UBATCH:-1024}"
    ;;
  eco)
    MOE_CACHE_MIB=7168
    CTX_SIZE=262144
    BATCH="${MACFLASH_BATCH:-16384}"
    UBATCH="${MACFLASH_UBATCH:-1024}"
    ;;
  8k-eco)
    MOE_CACHE_MIB=5120
    CTX_SIZE=8192
    BATCH="${MACFLASH_BATCH:-4096}"
    UBATCH="${MACFLASH_UBATCH:-512}"
    ;;
  *)
    echo "Unknown profile: $PROFILE (expected: 256k | 256k-global | eco | 8k-eco)" >&2
    exit 2
    ;;
esac

mkdir -p "$SLOT_DIR"

MTP_ARGS=()
if [[ "$MTP" != "0" ]]; then
  MTP_ARGS=(--spec-type draft-mtp --spec-draft-n-max 3)
fi

echo "[macflash_serve] profile=$PROFILE ctx=$CTX_SIZE b=$BATCH ub=$UBATCH moe_cache=${MOE_CACHE_MIB}MiB mtp=$MTP listen=http://${HOST}:${PORT}" >&2

exec "$BIN" \
  -m "$MODEL" \
  -fit off -ngl 99 -lm mmap -lzm on -ot "$OT_SPEC" \
  -cmoe --moe-cache-mib "$MOE_CACHE_MIB" -fa on -ctk q4_0 -ctv q4_0 \
  -c "$CTX_SIZE" -b "$BATCH" -ub "$UBATCH" -np 1 \
  "${MTP_ARGS[@]}" \
  --jinja --reasoning-format deepseek \
  --cache-reuse 256 --slot-save-path "$SLOT_DIR" \
  --host "$HOST" --port "$PORT" \
  --alias qwen4-35b-a3b
