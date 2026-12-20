# Contributing to MacFlash

Contributions are welcome — especially Apple Silicon hardware benchmarks for **Qwen4-35B-A3B** across 16–128 GB Macs (M1–M6), Patch 14–15 elastic memory & reservation telemetry, and long-context speed or Metal kernel improvements.

## Local Development Workflow

1. **Install & build the patched engine**:
   ```bash
   ./macflash install
   ```
   This checks out `llama.cpp` at pinned commit `fdbe493884ea993bd5caf510827fc8acf5d29b3c`, applies `patches/macflash-llama-cpp.patch` (Patch 1–15), and builds relocatable `llama-cli`, `llama-completion`, `llama-server`, and `llama-tokenize` binaries.

2. **Re-export the unified patch after modifying `third_party/llama.cpp`**:
   ```bash
   git -C third_party/llama.cpp diff --binary --no-ext-diff --no-textconv --no-color --no-renames --src-prefix=a/ --dst-prefix=b/ --diff-algorithm=myers fdbe493884ea993bd5caf510827fc8acf5d29b3c > patches/macflash-llama-cpp.patch
   ```

3. **Verify before opening a PR**:
   - Run `python3 -B -m unittest discover -s tests -v` for planning, Pareto auto-quant, Patch 13 cache namespacing, Patch 14–15 `ElasticMemoryGuard`, and CLI coverage.
   - After building on macOS, run `./macflash doctor --strict`, `bash tests/check_prompt_cache.sh`, and `python3 -B tests/smoke_release.py ./macflash`.
   - Confirm zero hardcoded user paths (`grep -rn "/Users/" macflash macflash_pkg/ tests/ scripts/ README.md README.zh-CN.md docs/`).
   - Run `./macflash plan /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` across `--ram-gib 16`, `24`, `32`, `36`, `64`.
   - Run `make clean && make` (0 warnings under `-Wall -Wextra`).
   - Run `./macflash bench /path/to/model.gguf -n 256` and include exact `peak_phys`, `dSwap_peak`, `disk_rd`, `pp`, and `tg` numbers in your PR description.

## Profiling Per-Layer MoE Miss Entropy

Run:
```bash
./macflash calibrate /path/to/model.gguf --tokens 256
```
Inspect the generated `~/.cache/macflash/pins/<fingerprint>.json` and share the layer ranking along with your before/after `./macflash bench` telemetry.
