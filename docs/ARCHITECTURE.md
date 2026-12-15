# MacFlash Architecture

## 0. Production Engine Overview (`patches/macflash-llama-cpp.patch`, Patch 1–10)

MacFlash ships as a self-contained `llama.cpp` patchset (pinned to base commit `fdbe493884ea993bd5caf510827fc8acf5d29b3c`) paired with a zero-dependency hardware-adaptive CLI (`./macflash`) that automatically inspects your Mac's unified memory, Metal `recommendedMaxWorkingSetSize`, and target GGUF tensor layout.

### Patch 1–10 Summary & Compatibility Matrix

| Patch | Component | Scope | Core Mechanism |
| --- | --- | :---: | --- |
| **Patch 1** | Zero-Trap Apple Silicon MoE Defaults | All GGUF MoE | Auto-sets `no_extra_bufts=true` when `--moe-cache-mib > 0` (prevents `CPU_REPACK` from disabling GPU MoE cache) and defaults `direct_io=true` (`F_NOCACHE` + `F_RDAHEAD=0`) on macOS. |
| **Patch 2** | Zero Startup Page-Cache Thrashing | All GGUF MoE | Skips `POSIX_MADV_WILLNEED` on host-mapped `_exps.` tensors, slashing load time `10–13.6 s → 0.84–1.49 s`. |
| **Patch 3** | Zero-Blit Unified-Memory MoE Streaming | All GGUF MoE | 8 parallel `F_NOCACHE` `pread` threads write directly into `MTLStorageModeShared` cache banks (zero `newBufferWithBytes`, zero GPU blits, `64 MiB → 16 MiB` staging). |
| **Patch 4** | Zero-Page-Cache Engram Reader | Engram Models | Replaces `mmap` on `per_layer_token_embd` (11.52 GB) with 8-thread `F_NOCACHE` `pread` + bounded 40 MiB 4-way Zipf LRU (`-6 GiB` RSS bloat). |
| **Patch 5** | Metal `ggml_internal_top_k_rows` Kernel | QSA Sparse Models | Enables `Flash Attention over K/V rows` on Metal (`O(2048)` sparse 256K attention inside `851–1435 MiB` compute buffer). |
| **Patch 6** | Zero-Blit Router Read + Entropy Layer Pinning | All GGUF MoE | Eliminates 40 per-layer GPU Blit syncs/token + adds `MACFLASH_MOE_LAYER_STATS=1` (`./macflash calibrate`) to pin highest-miss layers on `MTL0_Mapped`. |
| **Patch 7** | Empty-Slot Pre-Fill + Unified Direct Copy | All GGUF MoE | Warms empty cache slots during prefill and replaces double-`MTLCommandBuffer` blits with direct unified-memory `memcpy`. |
| **Patch 8 & 8b** | Layer-First Super-Chunk Prefill + Cold Warmup | `qwen4exp` *(auto-fallback elsewhere)* | Inverts prefill to `for layer: stage 256 experts once → run all ubatches`, with atomic GPU recurrent-state rollback on abort and zero-SSD-read cold cache warmup (**48.7× less SSD I/O**, **3.67× faster pp**). |
| **Patch 9** | Cross-Layer Async Look-Ahead Expert Prefetch | `qwen4exp` *(auto-fallback elsewhere)* | Speculative next-layer router inside existing graph split overlaps 8-thread `pread` into a disjoint 28 MiB host pool (**+21–33% decode**, zero LRU pollution). |
| **Patch 10** | Metal Inline 0-Miss Indirect-Dispatch Chaining | All GGUF MoE | 40 KiB GPU cache-map mirror + `kernel_moe_inline_probe` chains up to 4 splits with hardware indirect-dispatch no-op traps on miss (`-47.7%` Metal syncs, `+6.6–9.2%` TPS, MTP-3 prefetch cap `max_pf=3`). |

---

## 1. Standalone Metal Prototype Design Goal (`src/`, `shaders/`, `benchmarks/`)

Run **high-precision Q4 `Qwen4-35B-A3B` (35B MoE backbone + 20B Engram + 2B MTP) with 128K+ context** on a **24 GB Apple Silicon Mac** *without* pushing up against the 24 GB RAM wall:
1. Strict **Memory-First RAM Ceiling**: default **`10.0 GiB`** (`balanced` profile, leaving **14 GB completely free** for macOS, browser, and IDE) and **`8.0 GiB`** (`eco` profile, unlocking 16 GB Macs!).
2. System swap delta strictly **0 MiB** (avoiding both OS swap writes and macOS UBC `mmap` page-cache bloat).
3. High token generation speed (TPS) by overlapping NVMe reads via a **4-slot 2-layer look-ahead `MTLIOCommandQueue`** ring behind fused Apple Silicon Metal kernels.

### Verified `Qwen4-35B-A3B` Dimensions & Memory-First Footprint
- `num_hidden_layers = 40` (`10 × (3 × Gated DeltaNet + 1 × QSA Sparse Attention)`)
- `hidden_size = 2048`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`
- `num_experts = 256`, `num_experts_per_tok = 8` (+ 1 shared expert = `9` active experts/layer)
- Gated DeltaNet (30 layers): `Hk = 16`, `Hv = 32`, `DK = 128`, `DV = 128` — **FP16 stored state / FP32 register compute = `30 MiB` total** (`-50%` RAM, **2.37×–4.56× faster**!)
- QSA Sparse Attention (10 layers): `Hq = 16`, `Hkv = 2`, `head_dim = 256` — **4KB-aligned `KVBlockQ4` = `36 KiB` (`9 × 4KB`) per 64-tok 2-KV-head block** (`5.625 MiB`/step across all 10 layers, `-50%` IO!)
- `per_layer_token_embd.weight` (20B Engram) + `token_embd.weight`: `11.00 GiB` @ Q4_0 on NVMe SSD (`0` OS page cache, bounded **64 MiB** Zipf LRU)
- Combined Tier-1 Pinned GPU (`0.87 GiB`) + Lean Runtime Buffers (`286 MiB`) = **`1.15 GiB`**, leaving `6.85 / 8.85 / 10.85 GiB` for the Aged-LFU GPU MoE Expert Pool under `8 / 10 / 12 GiB` caps!

---

## 2. Three-Tier Storage & Compute Overlap Pipeline

MacFlash exploits Qwen4's repeating `3 × Gated DeltaNet → 1 × QSA` topology and layer-to-layer MoE execution to run **two concurrent `MTLIOCommandQueue` double-buffered rings** synchronized purely on the GPU via `MTLSharedEvent`:

```mermaid
flowchart LR
    subgraph NVMe["Tier 2: NVMe SSD (Zero Swap / F_NOCACHE)"]
        E["20B Engram Table\n(8 KiB aligned rows)"]
        C["Cold MoE Experts\n(1.6875 MiB = 432x4KB Q4_0)"]
        K["10x QSA Sparse KV Store\n(72 KiB = 18x4KB KVBlockQ8)"]
    end

    subgraph IOQ["Metal 3 MTLIOCommandQueue (Concurrent, High Priority)"]
        LKV["Async QSA KV + Engram\nkv_ring[m mod 2]"]
        LEXP["Async Cold Experts (Look-ahead)\ncold_exp_ring[slot mod 2]"]
    end

    subgraph GPUQ["Metal Compute Command Queue (Apple M4 Pro GPU)"]
        D1["3x Fused Gated DeltaNet\n(Hk=16, Hv=32, reg-S, simd_sum)"]
        M1["4x Fused Q4_0 Top-8+Shared MoE\n(2 dispatches/L, zero-copy hot+cold)"]
        Q1["Fused Q8_0 QSA FlashDecoding\n(Hq=16, Hkv=2, reg dequant)"]
    end

    E --> LKV
    K --> LKV
    C --> LEXP
    LKV -. "MTLSharedEvent kv_io_ev" .-> Q1
    LEXP -. "MTLSharedEvent exp_io_ev" .-> M1
    D1 --> M1 --> Q1
```

### Why Not System Swap or Plain `mmap`?
- **System Swap (`vm.swapusage`)** is designed for dirty anonymous pages. Putting read-only 20B Engram weights into RAM and hoping macOS swaps them out writes the weights a *second* time to `/private/var/vm/swapfile*`, burns SSD TBW, invokes CPU-heavy XNU Memory Compressor, and risks evicting hot GPU MoE experts. Furthermore, macOS marks `MADV_PAGEOUT` as `internal only` in `<sys/mman.h>`.
- **Plain `mmap`** populates macOS's unified buffer cache (measured at **+374.75 MiB** resident bloat on a 512 MiB test file in `bench_pipeline`), suffers **3.9×–7.4×** higher cold random-read latency, and cannot synchronize directly with a GPU command stream without CPU stalls.

---

## 3. Data Layouts & Kernel Engineering

### 3.1 GGUF-Compatible `Q4_0` Top-8 + Shared MoE (`shaders/moe_q4.metal`)
Uses the exact `GGML_TYPE_Q4_0` 18-byte block format (`half d; uchar qs[16];`, low nibbles `0..15`, high nibbles `16..31`, bias `-8`):
- 1 `Qwen4-35B-A3B` expert (`gate [512,2048]` + `up [512,2048]` + `down [2048,512]`): `98,304` blocks = **1,769,472 B = 1.6875 MiB = exact `432 × 4096 B` pages** (zero-padding alignment for `MTLIOCommandQueue`!).
- **Zero-Copy Hot + Cold Indexing (`ExpertLoc`)**: each active expert descriptor specifies `{is_cold, slot_index, weight}` so the Metal kernel reads hot experts directly from the Aged-LFU GPU pool and cold experts directly from `cold_exp_ring` with zero intermediate copy.
- **2 Dispatches per Layer** (vs. 40 dispatches/token/layer unfused):
  1. `moe_q4_fused_gate_up_swiglu`: streams 1 `uchar4` at a time into `float4` registers (zero stack-array spilling), specialized for `T=1` and `T=4` MTP verify (reusing weights across 4 tokens).
  2. `moe_q4_fused_down_reduce`: `K_dim = 512 = 16` blocks mapped across 32 SIMD lanes (`0..15` low nibbles, `16..31` high nibbles → **100% lane utilization**), reducing all `active_k` experts with router weights in one pass.

### 3.2 4KB-Aligned Q8_0 Sparse KV Block (`include/macflash/qsa_flash_kv.h`)
Each single-KV-head 64-token block (`KVBlockQ8`, `head_dim=256`, `group_size=32`) is **36,864 B = exact `9 × 4096 B` pages**. Across Qwen4's 2 KV heads, one logical sparse block is **72 KiB = exact `18 × 4096 B` pages**. `qsa_flash_kv_q8_decode` streams blocks across 4 SIMD groups per head with coalesced `int8` loads, uniform scale broadcast, and online softmax.

### 3.3 Fused Register-Resident Multi-Token Gated DeltaNet (`shaders/deltanet.metal`)
State `S` has layout `[Hv, DV=128, DK=128]` viewed as `float4[Hv, 128, 32]`. Each SIMD group holds `4` `v`-columns × `4` `k`-elements = 16 floats per lane in registers, runs all `T=1..4` steps purely in registers with `simd_sum` (zero barriers), and writes `S` back once.

---

## 4. Repository Map

```text
macflash/
├── LICENSE
├── Makefile
├── README.md
├── docs/
│   └── ARCHITECTURE.md
├── include/macflash/
│   ├── telemetry.h        # Mach task_vm_info, vm.swapusage, Metal working set, percentiles
│   ├── io_engine.h        # Cold file generator, FixedLRUCache, Mmap / DirectPread / MetalIO
│   ├── gguf_loader.h      # GGUF v3 parser + Qwen4-35B-A3B 24GB 3-tier placement planner
│   ├── expert_cache.h     # AgedLFUExpertCache + 16-byte Metal ExpertLoc
│   ├── deltanet_metal.h   # Gated DeltaNet Metal runner + CPU FP64 reference
│   ├── qsa_flash_kv.h     # 4KB-aligned KVBlockQ8 layout + QSA FlashDecoding + CPU FP64 ref
│   └── moe_metal.h        # GGUF-compatible Q4_0 MoE Metal runner + CPU FP64 reference
├── shaders/
│   ├── deltanet.metal     # Unfused baseline + Fused register-resident MTP Gated DeltaNet
│   ├── qsa_flash_kv.metal # Fused Q8_0 on-the-fly dequant + online-softmax FlashDecoding
│   └── moe_q4.metal       # Unfused baseline + Fused 2-dispatch Top-8+Shared Q4_0 MoE
├── src/
│   ├── telemetry.mm
│   ├── io_engine.mm
│   ├── gguf_loader.mm
│   ├── expert_cache.mm
│   ├── deltanet_metal.mm
│   ├── qsa_flash_kv.mm
│   └── moe_metal.mm
├── tools/
│   └── macflash_inspect.mm # CLI to inspect any Qwen4 GGUF and emit its 24GB Zero-Swap plan
└── benchmarks/
    ├── bench_io.mm         # 1 GiB cold SSD Engram / Cold-MoE / Sparse-KV storage benchmark
    ├── bench_deltanet.mm   # 30-layer Gated DeltaNet T=1 / T=4 accuracy + speed benchmark
    ├── bench_pipeline.mm   # 40-layer overlapped MTLIO + DeltaNet + QSA benchmark
    ├── bench_moe.mm        # 40-layer Q4_0 Top-8 MoE accuracy + speed + Aged-LFU benchmark
    └── bench_qwen4_35b.mm  # Full 40-layer exact Qwen4-35B-A3B end-to-end TPS benchmark
```
