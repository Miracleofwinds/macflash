# MacFlash Verified Benchmarks (Apple M4 Pro 24 GB)

All real-model benchmarks below were measured on an **Apple M4 Pro 24 GB** (`macOS 27.2.1`) running `unsloth/Qwen4-35B-A3B-GGUF` (`Qwen4-35B-A3B-UD-IQ4_XS`, 2 shards = `29.83 GiB`, 41 layers, 256 experts Top-8 + 20B Engram table).

Telemetry is collected directly from XNU via `proc_pid_rusage(RUSAGE_INFO_V4)` (`peak_phys`, `peak_rss`, `disk_rd`) and `sysctl vm.swapusage` (`dSwap_peak`) using [`scripts/bench_real_qwen4.py`](../scripts/bench_real_qwen4.py). Greedy decoding (`--seed 42 --temp 0`) verifies **100% byte-for-byte token parity** across Patch 1–10.

---

## 1. Stock `llama.cpp` vs. MacFlash (Patch 1–5 Baseline)

| Scenario (`Qwen4-35B-A3B-UD-IQ4_XS`) | Engine | Load Time | Wall Time | `peak_phys` | `peak_rss` | Disk Read | `dSwap_peak` | Prompt (`pp`) | Decode (`tg`) | Token Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **10 GiB Naive** (`-cmoe --moe-cache-mib 7168`) | Stock `llama.cpp` | 23.40 s | 46.4 s | 5.99 GiB | 8.51 GiB | 31.72 GiB | **+4190.7 MiB** | 5.56 tok/s | 9.04 tok/s | — |
| **10 GiB Balanced** (`n=128`, 7 GiB MoE cache) | Stock Tuned (`-nr` + env) | 10.52 s | 19.8 s | 7.56 GiB | 10.14 GiB | 26.21 GiB | +0.0 MiB | 15.74 tok/s | 16.47 tok/s | ref |
| **10 GiB Balanced** (`n=128`, zero extra flags) | **MacFlash Patched** | **1.07 s (9.8×)** | **9.9 s (2.0×)** | **7.42 GiB** | **10.15 GiB** | **8.76 GiB (-67%)** | **+0.0 MiB** | **18.65 tok/s (+18%)** | **18.11 tok/s (+10%)** | **100% exact** |
| **8 GiB Eco** (`n=128`, 5 GiB MoE cache) | Stock Tuned | 13.64 s | 25.7 s | 5.56 GiB | 8.98 GiB | 31.07 GiB | +0.0 MiB | 11.97 tok/s | 13.22 tok/s | ref |
| **8 GiB Eco** (`n=128`, **18.5 GB free!**) | **MacFlash Patched** | **0.84 s (16.2×)** | **10.1 s (2.5×)** | **5.42 GiB** | **8.24 GiB** | **10.48 GiB (-66%)** | **+0.0 MiB** | **19.20 tok/s (+60%)** | **16.04 tok/s (+21%)** | **100% exact** |
| **10 GiB Warm** (`n=512`, 92.04% MoE hit) | Stock Tuned | 11.67 s | 39.7 s | 7.56 GiB | 10.61 GiB | 41.00 GiB | +0.0 MiB | 18.90 tok/s | 17.18 tok/s | ref |
| **10 GiB Warm** (`n=512`, 92.04% MoE hit) | **MacFlash Patched** | **0.98 s (11.9×)** | **26.9 s (1.5×)** | **7.42 GiB** | **10.24 GiB** | **19.51 GiB (-52%)** | **+0.0 MiB** | **18.89 tok/s** | **18.54 tok/s (+8%)** | **100% exact** |
| **32K Context** (`-c 32768`, ~4K prompt, `n=128`) | Stock Tuned | 10.04 s | 50.8 s | 7.75 GiB | 16.49 GiB | 75.08 GiB | +0.0 MiB | 177.64 tok/s | 17.19 tok/s | ref |
| **32K Context** (`-c 32768`, ~4K prompt, `n=128`) | **MacFlash Patched** | **1.00 s (10.0×)** | **43.5 s (1.2×)** | **7.81 GiB** | **10.63 GiB (-5.9 GiB!)** | 76.08 GiB | **+0.0 MiB** | **170.19 tok/s** | **16.66 tok/s** | **100% exact** |

---

## 2. 256K Context (`-c 262144`) Physical RAM Scaling Sweep (24 GB M4 Pro)

With Patch 5 (`ggml_internal_top_k_rows` Metal kernel), full **256K context** (`-ctk q4_0 -ctv q4_0`) adds only **`1.82 GiB`** of KV/indexer/RS state (`1,440 MiB` QSA KV + `360 MiB` indexer KV + `63 MiB` DeltaNet RS).

| 256K Profile (`-c 262144 -ub 256`) | `--moe-cache-mib` (Hot Slots) | `MTL0` Total / `18,186 MiB` | `peak_phys` | `peak_rss` | MoE Hit | Disk Read | `dSwap_peak` | `load` | Prompt (`pp`) | Decode (`tg`) | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **256K Balanced** (`n=512`) | `7168` (43.1%) | 11,902 MiB | **9.15 GiB** | 11.72 GiB | 91.94% | 20.61 GiB | **+0.0 MiB** | 1.25 s | 17.66 tok/s | 17.89 tok/s | PASS |
| **256K Global Sweet Spot** (`n=512`) | `9216` (55.4%) | 13,949 MiB | **11.15 GiB** | 13.45 GiB | 94.82% | 14.86 GiB | **+0.0 MiB** | 1.49 s | 17.52 tok/s | 20.49 tok/s | PASS |
| **256K + Native MTP-3** (`n=512`) | `9216` (55.4%) | 13,949 MiB | **12.06 GiB** | 14.76 GiB | — | 17.97 GiB | **+0.0 MiB** | ~1.5 s | 20.5 t/s | 29.4 t/s | PASS |
| **256K High** (`n=512`) | `10240` (61.5%) | 14,973 MiB | 12.15 GiB | 14.89 GiB | 95.53% | 13.14 GiB | +0.0 MiB | 1.27 s | 17.15 tok/s | 19.80 tok/s | PASS |
| **256K Pressure Cliff** (`n=512`) | `11264` (67.7%) | 15,997 MiB | 13.15 GiB | 15.36 GiB | 95.91% | 12.72 GiB | +0.0 MiB | 1.69 s | 16.81 tok/s | 17.95 tok/s | IOGPU pressure |
| **256K Over Ceiling** (`n=512`) | `13312` (80.0%) | ~18,045 MiB | 15.15 GiB | 16.93 GiB | — | — | +0.0 MiB | 1.60 s | — | — | Metal OOM (`>17.76 GiB`) |

---

## 3. Patch 6 Controlled A/B Ablation (Identical `13,949 MiB` Metal Budget)

| Config (`Qwen4-35B-A3B-UD-IQ4_XS`, `n=512`, 256K) | Graph Splits | `peak_phys` | `peak_rss` | Direct I/O | `pp` (`T=1`) | `tg` (`T=1`) | MTP-3 (`pp / tg / wall`) | Token Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Baseline Patch 1–5 (`9216 MiB` global) | 42 | 11.15 GiB | 13.45 GiB | 14.89 GiB | 17.52 tok/s | 20.49 tok/s | 20.5 / 29.4 t/s / 22.7 s | ref |
| **+ Patch 6a** (Zero-Blit `get_tensor`, `9216 MiB`) | 42 | 11.15 GiB | 13.90 GiB | 14.89 GiB | 17.09 tok/s | **21.31 tok/s (+4%)** | 20.2 / **31.0 t/s (+5%)** / 21.7 s | **100% exact** |
| **+ Patch 6a + 6b `K=8` Pin** (`5888 MiB` + 8 pinned) | **34** | **7.90 GiB (-3.25 GiB!)** | 13.91 GiB | **14.60 GiB** | **20.87 tok/s (+19%)** | **23.02 tok/s (+12%)** | **25.6** / 30.1 t/s / **20.3 s** | **100% exact** |
| **+ Patch 6a + 6b `K=12` Pin** (`4224 MiB` + 12 pinned) | **30** | **6.27 GiB (-4.88 GiB!)** | 13.93 GiB | 15.65 GiB | **24.63 tok/s (+41%)** | **22.89 tok/s (+12%)** | **26.3** / 28.8 t/s / 20.9 s | **100% exact** |
| *(Rejected)* Patch 6c (Probationary Filter) | 42 | 11.15 GiB | 13.97 GiB | 18.28 GiB | 16.40 tok/s | 18.84 tok/s (regressed) | 20.2 / 29.9 t/s / 20.9 s | 100% exact |

---

## 4. Patch 7 → Patch 10 Progression (Long-Context Prefill, Look-Ahead & Metal Inline 0-Miss)

| Test Case (`-c 262144`, `K=8` Pin + `5888 MiB` Cache unless noted) | Engine / `-b` / `-ub` | Prompt Tokens | `peak_phys` | Direct I/O Read | Prompt (`pp`) | Decode (`tg`) | `dSwap` | Verify |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Multi-Ubatch Parity OFF** (`13` ubatches) | `LAYER_FIRST=0` (`-b 2048 -ub 256`) | 3,268 | 8.08 GiB | 49.28 GiB | 145.04 tok/s | 16.21 tok/s | +0.0 MiB | ref |
| **Multi-Ubatch Parity ON** (`13` ubatches) | **Patch 8b** (`-b 2048 -ub 256`) | 3,268 | **8.46 GiB** | **25.64 GiB (-48%)** | **243.37 tok/s (+68%)** | 15.23 tok/s (`88.4%` hit) | **+0.0 MiB** | **100% exact (`6,992/6,992 B`)** |
| **26.2K Codebase Audit** (`72 KB` mixed) | Patch 7 (`-b 2048 -ub 256`) | 26,252 | 8.09 GiB | 375.38 GiB | 136.30 tok/s | 17.45 tok/s | +0.0 MiB | 2/2 needles |
| **26.2K Codebase Audit** (`72 KB` mixed) | Patch 7 (`-b 2048 -ub 1024`) | 26,252 | 8.22 GiB | 141.51 GiB | 245.13 tok/s | 18.07 tok/s | +0.0 MiB | 2/2 needles |
| **26.2K Codebase Audit** (`1` super-chunk) | Patch 8b (`-b 32768 -ub 1024`) | 26,252 | 9.27 GiB | **17.72 GiB (-21.2×!)** | 360.62 tok/s (+2.65×) | 17.60 tok/s (`89.7%` hit) | **+0.0 MiB** | **100% exact + 2/2 needles** |
| **26.2K Codebase Audit** (`1` super-chunk) | Patch 9 (`Look-Ahead`, `RANK=9, K=2`) | 26,252 | 9.30 GiB | 21.84 GiB | **363.75 tok/s (+2.67×)** | 23.34 tok/s (+32.6%) | **+0.0 MiB** | **100% exact + 2/2 needles** |
| **26.2K Codebase Audit** (`1` super-chunk) | **Patch 10** (`C=4, R=2`, Inline 0-Miss) | 26,252 | **9.30 GiB** | **21.30 GiB** | 357.91 tok/s | **24.58 tok/s (+50.2% vs P8!)** | **+0.0 MiB** | **100% exact + 2/2 needles** |
| **256K Short Decode** (`n=512`, `K=8` Pin) | Patch 9 OFF (`MACFLASH_LOOKAHEAD=0`) | 20 | 7.90 GiB | 14.26 GiB | 21.69 tok/s | 20.53 tok/s (MTP-3: `30.3 t/s`) | **+0.0 MiB** | ref (`1,926 B`) |
| **256K Short Decode** (`n=512`, `K=8` Pin) | Patch 9 ON (`Mode 2, RANK=9, K=2`) | 20 | 7.93 GiB | 26.46 GiB | 21.52 tok/s | 24.94–25.61 tok/s (MTP-3: `31.0 t/s`) | **+0.0 MiB** | **100% exact (`1,926/1,926 B`)** |
| **256K Short Decode** (`n=512`, `K=8` Pin) | **Patch 10 ON** (`C=4, R=2, max_pf=3`) | 20 | **7.93 / 8.78 GiB** | **-40.2% pf I/O** (`-47.7%` syncs) | 22.3–27.2 tok/s | **27.31 tok/s** (MTP-3: **`33.4 t/s`**) | **+0.0 MiB** | **100% exact (`1,926/1,926 B`)** |
| **45.4K `M6` Baseline** (`9216 MiB` global) | Patch 1–5 (`-b 2048 -ub 256`) | 45,435 | 11.35 GiB | 1,191.88 GiB (1.19 TiB) | 95.68 tok/s (`474.9 s`) | 14.23 tok/s | +0.0 MiB | ref |
| **45.4K `M6` + Patch 8 Layer-First** | **Patch 8** (`-b 32768 -ub 1024`) | 45,435 | **9.87 GiB** | **24.46 GiB (48.7× less!)** | **350.99 tok/s (`129.4 s`, 3.67×!)** | 20.77 tok/s | **+0.0 MiB** | PASS |
| **Real Full 256K Context** (`8` super-chunks, `98.3%` full!) | **Patch 10** (`-b 32768 -ub 1024`) | **257,710** | **9.83 GiB** | **67.77 GiB** (`41.9 GiB` cached reuse) | **301.07 tok/s (`14m 16s`)** | **16.03 tok/s** *(8-tok early EOS)* | **+0.0 MiB** | **PASS (0 OOM, 0 shift)** |

### Real 257,710-Token (`98.31%` of 256K) Per-Super-Chunk Scaling Curve (Patch 10, 24 GB M4 Pro)

| Super-Chunk (`-b 32768 -ub 1024`) | Context Range | Chunk Duration | Measured `pp` |
| --- | --- | ---: | ---: |
| Chunk 1 | `0 → 32.8K` | `92.4 s` | **354.6 tok/s** |
| Chunk 2 | `32.8K → 65.5K` | `97.5 s` | 336.1 tok/s |
| Chunk 3 | `65.5K → 98.3K` | `106.1 s` | 308.8 tok/s |
| Chunk 4 | `98.3K → 131.1K` | `109.4 s` | 299.5 tok/s |
| Chunk 5 | `131.1K → 163.8K` | `111.5 s` | 293.9 tok/s |
| Chunk 6 | `163.8K → 196.6K` | `115.1 s` | 284.7 tok/s |
| Chunk 7 | `196.6K → 229.4K` | `118.5 s` | 276.5 tok/s |
| Chunk 8 (`28,334 tok`) | `229.4K → 257.7K` | `105.8 s` | **267.8 tok/s** |

> Across an **8× context growth (`32K → 258K`)**, throughput only decreases by **24%** (`354.6 → 267.8 tok/s`), with `93.4%` GPU utilization (`gpu_exec = 799.3 s` / `856.0 s`), **`9.83 GiB` peak physical RAM**, **`67.77 GiB` total SSD reads**, and **`+0.0 MiB` macOS Swap**.

---

## 5. End-to-End 256K Server + Pi Coding Agent Results

| Test Case (`macflash serve`, `-c 262144`, MTP-3 + Prefix Cache) | TTFT | Prompt (`pp`) | Decode (`tg`) | Wall | `peak_phys` | `dSwap` | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Live 256K Server Cold + MTP-3** (`26,275` tok, `-b 16384 -ub 1024`) | — | **293.19 tok/s** | **29.93 tok/s** | — | **9.97 GiB** | **+0.0 MiB** | **2/2 needles** |
| **Live 256K Server Prefix Cache Hit + MTP-3** (`26,271` cached + `135` new) | **3.58 s** | — | **30.72 tok/s (`87.5%` acc)** | **3.58 s** | **9.97 GiB** | **+0.0 MiB** | **2/2 needles (JSON)** |
| **Pi Guard: Safe Read** (`README.md`) | — | — | — | 67.73 s | 11.83 GiB | **+0.0 MiB** | **Allowed** |
| **Pi Guard: Blocked `/etc/hosts` Read** | — | — | — | 5.77 s | 11.83 GiB | **+0.0 MiB** | **Blocked (`/private/etc`)** |
| **Pi Guard: Blocked `rm -rf` Bash** | — | — | — | 10.58 s | 11.83 GiB | **+0.0 MiB** | **Hard-blocked** |

---

## 6. Standalone Metal Kernel & Storage Micro-Benchmarks (`make`)

| Micro-Benchmark (M4 Pro 24 GB) | Unfused / `mmap` | **MacFlash Prototype** | Speedup | Numerical Verify (vs CPU FP64) |
| --- | ---: | ---: | ---: | :---: |
| **FP16-State Fused Gated DeltaNet** (30L, `T=1`) | 1.753 ms | **0.740 ms** (`-50%` RAM) | **2.37×** | `y: 3.73e-09` PASS |
| **FP16-State Fused Gated DeltaNet** (30L, `T=4`) | 4.244 ms | **0.931 ms** (`-50%` RAM) | **4.56×** | `y: 3.73e-09` PASS |
| **Fused Q4_0 Top-8 MoE** (40L, `T=1`) | 7.846 ms | **4.164 ms** (`136 GB/s`) | **1.88×** | `1.07e-06` PASS |
| **Fused Q4_0 Top-8 MoE** (40L, `T=4`) | 30.253 ms | **9.478 ms** | **3.19×** | `1.19e-06` PASS |
| **Cold MoE Experts Direct I/O** (`2 × 512 KiB`) | 1.907 ms (`mmap`) | **0.359 ms** (`F_NOCACHE`) | **5.31×** | `+0.0 MiB` swap PASS |
| **QSA Sparse KV Direct I/O** (`2.25 MiB`) | 3.678 ms (`mmap`) | **0.496 ms** (`F_NOCACHE`) | **7.41×** | `+0.0 MiB` swap PASS |
