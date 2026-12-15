# MacFlash · Qwen4 on Apple Silicon

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md) · [Build status](https://github.com/Miracleofwinds/macflash/actions/workflows/ci.yml)

**Run Qwen4-35B-A3B locally on a 24 GB Mac.** The tested GGUF is 32 GB on disk. MacFlash extends [llama.cpp](https://github.com/ggml-org/llama.cpp) with SSD offloading for mixture-of-experts (MoE) models. It keeps frequently used experts in a Metal cache and reads the rest from your SSD on demand. You can chat in Terminal or use an OpenAI-compatible API.

On a **24 GB M4 Pro**, a 26,252-token code prompt reached **358 tokens/s prefill** and **24.6 tokens/s decode** without speculative decoding. Peak process footprint was **9.30 GiB**. A separate **257,710-token** input fit in the 256K window. [See the measurements and limits](#measured-performance).

## Quick start

Use an Apple Silicon Mac with macOS 14+, Xcode Command Line Tools, Python 3 and CMake. The example needs about **32 GB of disk space for the weights**, plus space for the build. Use a fast local SSD. The CLI uses the Python standard library.

### 1. Build the Metal engine

Install missing command line tools with `xcode-select --install`. Homebrew users can install CMake with `brew install cmake`.

```bash
git clone --depth 1 https://github.com/Miracleofwinds/macflash.git
cd macflash
./macflash doctor
./macflash install --jobs 4
```

`NOT BUILT` is expected on the first `doctor` run. The installer fetches [a pinned llama.cpp revision](https://github.com/ggml-org/llama.cpp/commit/fdbe493884ea993bd5caf510827fc8acf5d29b3c), applies [the MacFlash patch](patches/macflash-llama-cpp.patch) and compiles the binaries. Model weights are a separate download.

### 2. Get the tested GGUF

Already have both [Unsloth UD-IQ4_XS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)? Keep them together and set `MODEL` below to the first file. Otherwise, download both with the built-in `curl`.

```bash
mkdir -p "$HOME/Models"
base=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS
for part in 00001 00002; do
  file="Qwen4-35B-A3B-UD-IQ4_XS-${part}-of-00002.gguf"
  curl -fL --retry 3 -C - "$base/$file" -o "$HOME/Models/$file" || break
done
```

```bash
MODEL="$HOME/Models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
./macflash plan "$MODEL"
```

Check that `plan` reports **2 shards** and about **29.84 GiB** on disk. It reads the headers and previews the default settings. Keep using this terminal so `$MODEL` stays set.

### 3. Chat in Terminal

For a first conversation, try the smaller `eco` cache with a 32K context. For an API server, skip to [the server instructions](#openai-compatible-api).

```bash
./macflash run --profile eco --ctx 32768 "$MODEL"
```

Type a question at the prompt. Exit with `/exit` before starting another copy of the model. To use the automatic settings instead, run `./macflash run "$MODEL"`.

## OpenAI-compatible API

For a coding agent or chat client, start the server and leave this terminal open.

```bash
./macflash serve --profile eco --ctx 32768 --alias qwen4-35b-a3b "$MODEL"
```

After `model loaded` appears, try this in a **second terminal**.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"reasoning_effort":"off","max_tokens":64}'
```

| Client setting | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8080/v1` |
| Model ID | `qwen4-35b-a3b` |
| API key | Leave blank or use `local` if required by the client |

The example listens on localhost without authentication. **Ctrl+C** stops the server.

**Browser chat** is available at `http://127.0.0.1:8080/` when the build includes the llama.cpp web UI. If that page returns 404, check `curl http://127.0.0.1:8080/health` for `{"status":"ok"}` and use the API.

## Memory and context

The default `balanced` profile uses the GGUF metadata, unified memory and Metal's recommended working set to choose a context size, an expert cache and whether to enable native MTP-3 speculative decoding. These are **planner outputs** for the two shards above. Only the 24 GB configuration has been benchmarked here.

| Unified memory | Auto context | Expert placement | MTP-3 |
| --- | ---: | --- | :---: |
| 16 GB | 64K | 5 layers pinned + 3,648 MiB cache | Off |
| 24 GB | 256K | 8 layers pinned + 5,888 MiB cache | On |
| 36 or 64 GB | 256K | All routed experts on GPU | On |

For the automatic 256K plan on the tested Mac, omit `--profile eco --ctx 32768`. If memory pressure rises, try `--mtp off --batch 4096`. Place MacFlash options **before** the model path for `run` and `serve`.

```bash
./macflash serve --dry-run --alias qwen4-35b-a3b "$MODEL"
./macflash plan --ram-gib 16 "$MODEL"
./macflash bench --mtp off -n 256 "$MODEL"
```

The first two commands preview settings without loading weights. The benchmark loads the model, so stop any running server first.

### Other models

The planner can inspect other GGUF files. Qwen4-35B-A3B UD-IQ4_XS is the tested configuration. Layer-first prefill and cross-layer expert prefetch currently target `qwen4exp`. For other MoE models, `./macflash calibrate "$MODEL"` can profile which layers to keep resident. [Share a hardware or model result](CONTRIBUTING.md).

## Measured performance

Apple M4 Pro, 24 GB unified memory, Qwen4-35B-A3B UD-IQ4_XS, Q4_0 main KV cache. These runs used a 262,144-token window. **Input length** is the actual prompt size. Prefill measures prompt processing and decode measures generation.

| Workload | Input length | MTP-3 | Prefill (tok/s) | Decode (tok/s) | Peak process footprint |
| --- | ---: | :---: | ---: | ---: | ---: |
| Short completion | 20 | Off | 21.94 | 27.31 | 7.93 GiB |
| Code prompt, both markers recovered | 26,252 | Off | 357.91 | 24.58 | 9.30 GiB |
| Server, cold prompt | 26,275 | On | 293.19 | 29.93 | 9.97 GiB |
| Capacity test | 257,710 | Off | 301.07 | — | 9.83 GiB |

These are separate runs with different batches and prompts. The capacity test finished prefill in 14 min 16 s without a context shift or out-of-memory error. Generation ended after eight decode steps and returned none of the three requested markers. This run establishes input capacity only.

**The trade-off is SSD traffic.** The 26K and 257K completion runs read 20.45 and 64.73 GiB respectively through the MoE reader. Peak process footprint, RSS and Metal allocations measure different things. Swap depends on system load. [Benchmark methodology and historical runs](docs/BENCHMARKS.md) · [How the cache works](docs/ARCHITECTURE.md)

## Development

The [Python launcher](macflash) builds the patched inference engine through `./macflash install`. Running `make` builds standalone Metal experiments. See the [contribution guide](CONTRIBUTING.md), [benchmark scripts](scripts/repro/) and [MIT license](LICENSE).
