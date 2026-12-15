# MacFlash

**Memory-First MoE Inference Engine for Apple Silicon (`llama.cpp` Patchset + Hardware-Adaptive Auto-Tuner)**

> Run **35B+ MoE models with real 256K context**, **`+0.0 MiB` macOS Swap**, and **`~8–10 GiB` physical RAM** on a **24 GB Mac** — leaving **14+ GB free** for Chrome, Cursor, and Docker (and scaling smoothly from **16 GB MacBooks** up to **64–128 GB Mac Studios**).

---

## Headline Results (`Qwen4-35B-A3B-UD-IQ4_XS` on 24 GB Apple M4 Pro)

Verified end-to-end on real `29.83 GiB` Q4 weights (41 layers, 256 experts Top-8 + 20B Engram table, `macOS 27.2.1`, XNU `proc_pid_rusage(RUSAGE_INFO_V4)` + `sysctl vm.swapusage`, **100% byte-for-byte greedy parity**):

| Workload (`-c 262144`, `K=8` Pin + `5888 MiB` Cache) | Engine | Prompt (`pp`) | Decode (`tg`) | `peak_phys` | Disk Read | `dSwap` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Cold Start 10 GiB Naive** (`n=128`) | Stock `llama.cpp` | 5.56 tok/s (`23.4 s` load) | 9.04 tok/s | 5.99 GiB | 31.72 GiB | **+4,191 MiB** |
| **256K Short Decode** (`n=512`, raw `T=1`) | **MacFlash Patch 10** | 22.3 tok/s (`1.0 s` load) | **27.31 tok/s** | **7.93 GiB** | 21.5 GiB | **+0.0 MiB** |
| **256K Short Decode + Native MTP-3** (`n=512`) | **MacFlash Patch 10** | 27.2 t/s (`1.3 s` load) | **33.4 t/s** | **8.78 GiB** | 28.2 GiB | **+0.0 MiB** |
| **26.2K Codebase Audit** (`26,252 tok`, 2/2 needles) | **MacFlash Patch 10** | **357.91 tok/s** | **24.58 tok/s** | **9.30 GiB** | **21.30 GiB** | **+0.0 MiB** |
| **45.4K Long Context** (`45,435 tok`) | Stock/P1–5 → **MacFlash** | 95.7 → **350.99 tok/s (3.67×)** | 14.2 → **20.77 tok/s** | **9.87 GiB** | 1.19 TiB → **24.46 GiB (48.7× less!)** | **+0.0 MiB** |
| **Real Full 256K Context** (`257,710 tok`, **98.3% full**) | **MacFlash Patch 10** | **301.07 tok/s** (`354.6→267.8`) | 16.03 tok/s* | **9.83 GiB** | **67.77 GiB** | **+0.0 MiB** |

*\*257.7K raw-completion run emitted early EOS after 8 tokens (zero OOM, zero context shift, 93.4% GPU utilization over 8×32K Layer-First super-chunks).*  
Full Patch 1–10 ablations, memory sweeps, and 8-chunk 256K scaling tables: [**docs/BENCHMARKS.md**](docs/BENCHMARKS.md).

---

## 3-Command Quick Start

Requires macOS 14+ on Apple Silicon with Xcode Command Line Tools (`git`, `cmake`, `clang++`) and Python 3 (zero `pip` dependencies).

```bash
# 1. Clone pinned llama.cpp (fdbe493), apply MacFlash Patch 1-10, and build Metal binaries
./macflash install

# 2. Auto-detect your Mac RAM, Metal ceiling & GGUF layout, and launch an OpenAI-compatible server
./macflash serve /path/to/your-moe-model.gguf

# 3. (Optional) Calibrate per-layer MoE routing entropy for ANY new MoE model (~15s)
./macflash calibrate /path/to/your-moe-model.gguf
```

### Useful `./macflash` CLI Commands

```bash
./macflash doctor                                      # Check Apple Silicon chip, RAM, Metal ceiling & binaries
./macflash plan /path/to/model.gguf                    # Preview auto-computed memory budget & exact flags
./macflash plan /path/to/model.gguf --ram-gib 16       # Simulate plan for a 16 GB / 36 GB / 64 GB Mac
./macflash run /path/to/model.gguf                     # Interactive CLI chat with auto-tuned plan
./macflash bench /path/to/model.gguf -n 256            # Measure XNU peak_phys, dSwap, disk_rd, pp & tg
./macflash setup-pi                                    # Configure Pi coding agent + fail-closed security guard
```

---

## Hardware & Model Generalization

### Automatic Hardware Adaptation (`./macflash plan` on `Qwen4-35B-A3B-UD-IQ4_XS`)

`./macflash` scans any single-file or multi-shard GGUF header in `<100 ms`, probes `hw.memsize` + Metal `recommendedMaxWorkingSetSize`, and picks the optimal memory layout automatically (`--profile eco | balanced | max`):

| Mac Unified Memory | Auto Context | Auto Batch (`-b/-ub`) | Auto MoE Strategy | Auto MTP-3 | Est. Physical RAM | Swap |
| --- | ---: | --- | --- | :---: | ---: | :---: |
| **16 GB Mac** | `65,536` | `8192 / 512` | `K=5` pinned + `3,648 MiB` cache (`-cmoe`) | OFF | `~5.0 GiB` | **0 MiB** |
| **24 GB Mac** *(verified)* | **`262,144`** | `16384 / 1024` | **`K=8` pinned + `5,888 MiB` cache (`-cmoe`)** | **ON** | **`~8.8–9.8 GiB`** | **0 MiB** |
| **36–64+ GB Mac** | `262,144` | `16384 / 1024` | **100% GPU resident** (auto-disables `-cmoe`) | ON | `~14.7 GiB` | **0 MiB** |

### Model Architecture Compatibility

- **Works out-of-the-box on ALL GGUF MoE models** (Qwen3-MoE, Qwen4, DeepSeek-V3/R1, GLM-4.5-Air, Mixtral, GPT-OSS, etc.):
  - **Patch 1–3**: Zero-trap Apple Silicon defaults, skip startup `_exps.` page-cache thrashing (`10–16×` faster load), 8-thread zero-blit `F_NOCACHE` unified-memory MoE streaming.
  - **Patch 6 & 7**: Zero-blit router reads, per-layer entropy calibration (`./macflash calibrate`), empty-slot cache pre-fill, direct unified-memory copies.
  - **Patch 10**: Metal inline 0-miss indirect-dispatch multi-split chaining (`-47.7%` Metal syncs).
- **Auto-enabled when model supports it** (graceful fallback on other architectures):
  - **Patch 4 & 5**: Zero-page-cache `F_NOCACHE` Engram reader (`per_layer_token_embd`) & Metal `ggml_internal_top_k_rows` kernel for 256K Sparse QSA.
  - **Patch 8 & 9**: Layer-First super-chunk prefill (`48.7×` less prefill SSD I/O) & cross-layer async look-ahead expert prefetch (currently wired for `qwen4exp`; extending to standard Transformer MoE architectures is on the v0.2 roadmap).

---

## Agent & API Integration

`./macflash serve` exposes a standard OpenAI-compatible API at `http://127.0.0.1:8080/v1` with KV prefix-cache reuse (`--cache-reuse 256` → **56.8× faster multi-turn TTFT**):

- **OpenAI Python SDK / Cursor / Claude Code / OpenCode**: point `base_url` to `http://127.0.0.1:8080/v1` with any API key (`"local"`).
- **Pi Coding Agent (`@earendil-works/pi-coding-agent`) + Fail-Closed Permission Guard**:
  Run `./macflash setup-pi` to install [`harness/pi/models.json`](harness/pi/models.json), [`harness/pi/settings.json`](harness/pi/settings.json), and [`harness/pi/macflash-permission-guard.ts`](harness/pi/macflash-permission-guard.ts) (hard-denies `~/.ssh`, `~/.aws`, `.env*`, `/etc`, `/System`, `rm -rf`, `sudo`; enforces workspace confinement and interactive confirmation for writes/non-read-only bash).

---

## Repository Layout

- [`macflash`](macflash) — Zero-dependency Python 3 CLI (`install`, `doctor`, `plan`, `serve`, `run`, `calibrate`, `bench`, `setup-pi`)
- [`patches/macflash-llama-cpp.patch`](patches/macflash-llama-cpp.patch) — Complete Patch 1–10 diff against `llama.cpp` `fdbe493884ea993bd5caf510827fc8acf5d29b3c`
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Patch 1–10 systems architecture & standalone Metal kernel design
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Complete verified benchmark tables & 256K scaling curves
- [`harness/pi/`](harness/pi/) — Turnkey Pi agent config + fail-closed permission guard
- [`scripts/bench_real_qwen4.py`](scripts/bench_real_qwen4.py) & [`scripts/repro/`](scripts/repro/) — XNU telemetry harness & A/B reproduction scripts
- [`tests/test_patch8_abort_rollback.cpp`](tests/test_patch8_abort_rollback.cpp) — Atomic Layer-First abort/rollback regression test
- `src/`, `include/`, `shaders/`, `benchmarks/`, `tools/` — Standalone Metal micro-benchmark prototypes (`make`)

## License & Contributing

MIT License — see [LICENSE](LICENSE) and [CONTRIBUTING.md](CONTRIBUTING.md).
