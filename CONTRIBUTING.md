# Contributing to MacFlash

Contributions are welcome — especially new MoE model calibrations, hardware telemetry cards across 16–128 GB Macs (including Patch 14 elastic memory shrinking), and extending Patch 12 (Generic Layer-First Prefill, already covering `qwen4exp`, `qwen3moe`, `openai-moe`, `qwen35moe`, and `deepseek2`) to additional `llama.cpp` MoE architectures (`glm4moe`, `mixtral`). Patch 11 cross-layer look-ahead prefetch already applies generically across 40+ MoE architectures.

## Local Development Workflow

1. **Install & build the patched engine**:
   ```bash
   ./macflash install
   ```
   This checks out `llama.cpp` at pinned commit `fdbe493884ea993bd5caf510827fc8acf5d29b3c`, applies `patches/macflash-llama-cpp.patch`, and builds `llama-cli`, `llama-completion`, `llama-server`, and `llama-tokenize`.

2. **Re-export the unified patch after modifying `third_party/llama.cpp`**:
   ```bash
   git -C third_party/llama.cpp diff fdbe493884ea993bd5caf510827fc8acf5d29b3c > patches/macflash-llama-cpp.patch
   ```

3. **Verify before opening a PR**:
   - Run `python3 -B -m unittest discover -s tests -v` for planning, downloads, scheduling, daemon lifecycle and CLI coverage.
   - After building on macOS, run `bash tests/check_prompt_cache.sh`. Test an extracted release with `python3 -B tests/smoke_release.py /path/to/extracted/macflash`. This uses a temporary home and loopback ports without loading weights.
   - Confirm zero hardcoded user paths (`grep -rn "/Users/" . --exclude-dir=third_party --exclude-dir=build --exclude-dir=var`).
   - Run `./macflash doctor` and `./macflash plan /path/to/model.gguf` across `--ram-gib 16`, `24`, `36`, `64`.
   - Run `make clean && make` (0 warnings under `-Wall -Wextra`).
   - Run `./macflash bench /path/to/model.gguf -n 256` and include exact `peak_phys`, `dSwap_peak`, `disk_rd`, `pp`, and `tg` numbers in your PR description.

## Adding Built-In High-Entropy Pin Orders for New MoE Models

Run:
```bash
./macflash calibrate /path/to/your-moe-model.gguf --tokens 256
```
Inspect the generated `~/.cache/macflash/pins/<fingerprint>.json` and share the top-12 layer ranking along with your before/after `./macflash bench` telemetry.
