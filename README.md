<a name="zh"></a>

# MacFlash · Apple Silicon 本地多模型推理服务

**在 24 GB 内存的 Mac 上本地运行 32 GB 级 MoE 大模型与多模型服务。** MacFlash 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)，将高频 MoE 专家留在 Metal 缓存中、冷门专家经 `F_NOCACHE` 直接从 SSD 按需读取，支持两级 SSD 前缀缓存，并可在系统内存吃紧时**不重启、不断流地弹性热缩 MoE 缓存**。

[快速上手](#zh-quick-start) · [本地 API](#zh-api) · [内存与上下文](#zh-memory) · [性能实测](#zh-performance) · [English](#english)

在 **24 GB M4 Pro** 上实测 Qwen4-35B-A3B（UD-IQ4_XS，磁盘约 32 GB）：关闭推测解码输入 26,252 token 代码时，预填充 **358 token/s**、生成 **24.6 token/s**（开启 MTP-3 达 **30–35 token/s**），进程峰值占用 **9.30 GiB**；256K 窗口容量测试处理了 **257,710 token** 输入；运行中通过 Patch 14 热缩缓存可在 **98.77 ms** 内归还 **3.93 GiB** 物理内存，贪心输出 **100% 一致**。

<a name="zh-quick-start"></a>

## 快速上手

MacFlash 可管理多个 GGUF 模型，提供 OpenAI 兼容接口、Anthropic `/v1/messages`、向量和重排服务。可用功能取决于所选模型。启动器使用 Python 3.9 或更高版本的标准库。

### 安装或升级

**使用预编译包**时，解压 [Releases](https://github.com/Miracleofwinds/macflash/releases) 中与你的 Apple Silicon Mac 兼容的 `darwin-arm64.tar.gz`，进入解压目录，运行 `./macflash doctor --strict`。升级时请先停止旧服务，再解压到新目录。保存在 `~/.macflash/models` 的模型可以继续使用。

**从源码安装**需要 macOS 14 或更高版本、Xcode 命令行工具和 CMake。缺少工具时可运行 `xcode-select --install`，使用 Homebrew 的用户可运行 `brew install cmake`。

```bash
git clone --depth 1 https://github.com/Miracleofwinds/macflash.git
cd macflash
./macflash install --jobs 4
./macflash doctor --strict
```

**已有源码安装**时，先停止原服务，在仓库目录执行 `git pull --ff-only`，再运行上面最后两条命令。安装器可自动迁移 `1245a26` 对应的原版补丁。若检测到冲突，会保留原文件。可用 `./macflash install --llama-dir third_party/llama-next` 单独编译，再用 `./macflash up --llama-dir third_party/llama-next` 启动。

### 1. 启动多模型服务

先用 `./macflash ls` 查看已有模型。MacFlash 会扫描自己的模型目录和常见的 LM Studio、Hugging Face 缓存目录。已有模型可跳过下载。把其他目录的模型加入服务时，可用 `./macflash up --model-dir "$HOME/Models"`。

```bash
./macflash pull qwen4-35b          # 根据硬件自动选择量化版本，下载前请预留足够的 SSD 空间
./macflash up
./macflash status
```

打开[控制台](http://127.0.0.1:8000/ui)查看模型、加载状态和内存。客户端使用 `./macflash ls` 列出的模型 ID。OpenAI 兼容客户端设置 `OPENAI_BASE_URL=http://127.0.0.1:8000/v1`，Anthropic 客户端设置 `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`。

用 `./macflash down` 停止后台服务。下方是直接指定 GGUF 的单模型用法，使用前请先关闭占用同一端口的服务。

### 2. 准备模型

已有 [Unsloth UD-IQ4_XS 的两个分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)？把它们放在同一目录，跳过下载，将下方的 `MODEL` 指向第一个文件。否则，用 macOS 自带的 `curl` 下载两个分片。

```bash
mkdir -p "$HOME/Models"
base=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS
for part in 00001 00002; do
  file="Qwen4-35B-A3B-UD-IQ4_XS-${part}-of-00002.gguf"
  curl -fL --retry 3 -C - "$base/$file" -o "$HOME/Models/$file" || break
done
```

设置模型路径并预览默认配置。后续命令请在同一终端运行，以便继续使用 `$MODEL`。

```bash
MODEL="$HOME/Models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
./macflash plan "$MODEL"
```

确认 `plan` 显示 **2 个分片**，总计约 **29.84 GiB**。

### 3. 终端聊天

第一次使用建议选择 `eco` 和 32K 上下文。想接入编程助手或浏览器，可以直接跳到[本地 API](#zh-api)。

```bash
./macflash run --profile eco --ctx 32768 "$MODEL"
```

看到提示符后就可以提问。输入 `/exit` 退出后再启动其他模式，避免重复加载模型。要使用自动配置，运行 `./macflash run "$MODEL"`。

<a name="zh-api"></a>

## 本地服务（OpenAI 兼容 API）

启动服务后保持终端运行。

```bash
./macflash serve --profile eco --ctx 32768 --alias qwen4-35b-a3b "$MODEL"
```

看到 `model loaded` 后，**另开一个终端**发送测试消息。

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"reasoning_effort":"off","max_tokens":64}'
```

| 客户端设置 | 填写内容 |
| --- | --- |
| API 地址 | `http://127.0.0.1:8000/v1` |
| 模型名 | `qwen4-35b-a3b` |
| 密钥 | 留空，必填时用 `local`。 |

服务默认只监听本机，未开启身份验证。在服务终端按 **Ctrl+C** 停止。

如果编译时包含了 llama.cpp 的网页资源，打开 `http://127.0.0.1:8000/` 就能在**浏览器里聊天**。如果首页返回 404，运行 `curl http://127.0.0.1:8000/health`，看到 `{"status":"ok"}` 就可以继续用 API。

<a name="zh-memory"></a>

## 内存与上下文

加载新模型前，MacFlash 会为 macOS 预留内存。24 GB 机型的预留量为 4 GiB。使用 SSD 专家缓存时，如果降到模型的最低缓存预算后仍放不下，启动器会拒绝这次加载。可释放内存后重试，或在单模型模式下缩短 `--ctx`。这些预算基于估算，系统仍可能使用交换空间。

默认的 `balanced` 配置根据模型元数据、统一内存和 Metal 建议工作集大小，选择专家分配方式、上下文长度和原生 MTP-3 推测解码设置。下表是上述 GGUF 的**自动配置方案**，其中只有 24 GB 机型做过实机测试。

| 统一内存 | 上下文 | 专家分配 | MTP-3 |
| --- | ---: | --- | :---: |
| 16 GB | 64K | 5 层常驻 + 3,648 MiB 缓存 | 关 |
| 24 GB | 256K | 8 层常驻 + 5,888 MiB 缓存 | 开 |
| 36 / 64 GB | 256K | 所有路由专家常驻 GPU | 开 |

在测试用的 24 GB Mac 上，去掉 `--profile eco --ctx 32768` 即可使用自动选择的 256K 方案。内存压力偏高时可以试试 `--mtp off --batch 4096`。`run` 和 `serve` 的 MacFlash 参数要放在**模型路径之前**。

前两条命令预览服务配置并模拟 16 GB 机型。最后一条会加载模型测速，请先停止其他推理服务。

```bash
./macflash serve --dry-run --alias qwen4-35b-a3b "$MODEL"
./macflash plan --ram-gib 16 "$MODEL"
./macflash bench --mtp off -n 256 "$MODEL"
```

<a name="zh-other-models"></a>

### 其他模型

目前实测的是 Qwen4-35B-A3B UD-IQ4_XS。配置工具也能读取其他 GGUF。Patch 11 已将跨层专家预取（含在线命中率自动门控）泛化到 40+ 种 MoE 架构；Patch 12 已将按层预填充（含 `phys_footprint` 内存余量门控）扩展到 `qwen4exp`、`qwen3moe`、`openai-moe`、`qwen35moe` 和 `deepseek2`。通过 `macflash up` 运行时会自动从 `/metrics` 在线学习各层常驻权重分数；也可以继续使用 `./macflash calibrate "$MODEL"` 做离线测量。

<a name="zh-performance"></a>

## 性能实测

测试平台为 24 GB M4 Pro，模型为 Qwen4-35B-A3B UD-IQ4_XS，主模型 KV 缓存使用 Q4_0。各次测试都设置了 262,144 token 的窗口，实际输入长度和批次不同。

| 场景 | 输入 (Tokens) | MTP-3 | 预填充 (tok/s) | 生成 (tok/s) | 进程峰值占用 |
| --- | ---: | :---: | ---: | ---: | ---: |
| 短文本补全 | 20 | 关 | 21.94 | 27.31 | 7.93 GiB |
| 代码检索，命中 2/2 | 26,252 | 关 | 357.91 | 24.58 | 9.30 GiB |
| 服务端首次请求 | 26,275 | 开 | 293.19 | 29.93 | 9.97 GiB |
| 窗口容量测试 | 257,710 | 关 | 301.07 | — | 9.83 GiB |

**256K 容量测试**用 14 分 16 秒完成预填充，没有内存溢出或窗口移动。生成在 8 个解码步后结束，未返回要求的 3 个标记。这次结果只能验证输入容量。

**弹性内存热缩（Patch 14）**：系统可用内存下降或出现内存压力时，MacFlash 通过 `madvise(MADV_FREE_REUSABLE)` 回收 MoE 尾部缓存页，并在回收前按 CRF 热度自动将高频专家搬移至头部槽位、将内存前缀缓存溢写到 SSD。在 24 GB M4 Pro 实测中，不重启服务即可在 **98.77 ms** 内将进程 `phys_footprint` 从 **8,441.73 MiB** 降至 **4,412.45 MiB**（净释放 **3.93 GiB**），压力解除后 **0.51 ms** 弹性恢复，全程贪心输出 **100% 一致**。

**SSD 读取量**也值得关注。26K 和 257K 补全测试中，MoE 模块分别读取了 20.45 GiB 和 64.73 GiB。进程物理占用、RSS 和 Metal 分配量的统计口径不同。系统 Swap 还受其他应用影响。

[完整数据](docs/BENCHMARKS.md) · [技术原理](docs/ARCHITECTURE.md)

<a name="zh-development"></a>

## 参与开发

通过 [Python 启动程序](macflash)运行 `./macflash install` 编译推理引擎。`make` 用于编译独立的 Metal 实验工具。欢迎分享其他机型或模型的测试结果。

[贡献指南](CONTRIBUTING.md) · [测试脚本](scripts/repro/) · [构建状态](https://github.com/Miracleofwinds/macflash/actions/workflows/ci.yml) · [LINUX DO 社区](https://linux.do) · [MIT 许可证](LICENSE)

本项目在 [LINUX DO](https://linux.do) 社区分享并接受社区交流与反馈。

---

<a name="english"></a>

# MacFlash · Local multi-model inference on Apple Silicon

**Run 32 GB-class MoE models and multi-model serving locally on a 24 GB Mac.** MacFlash extends [llama.cpp](https://github.com/ggml-org/llama.cpp) to keep hot mixture-of-experts (MoE) weights in Metal, stream cold experts directly from SSD via `F_NOCACHE`, persist two-tier SSD prompt caches, and **elastically shrink MoE cache memory live without restarting** when macOS memory tightens.

[Quick start](#quick-start) · [Local API](#openai-compatible-api) · [Memory and context](#memory-and-context) · [Results](#measured-performance) · [中文](#zh)

On a **24 GB M4 Pro** with Qwen4-35B-A3B (`UD-IQ4_XS`, ~32 GB on disk), a 26,252-token code prompt reached **358 tokens/s prefill** and **24.6 tokens/s decode** without speculative decoding (**30–35 tokens/s** with MTP-3), with **9.30 GiB** peak footprint. A separate capacity test processed **257,710 input tokens** in a 256K window, and Patch 14 live cache shrinking reclaimed **3.93 GiB** of `phys_footprint` in **98.77 ms** with **100% greedy output parity**.

<a name="quick-start"></a>

## Quick start

MacFlash manages multiple GGUF models and serves OpenAI-compatible requests, Anthropic `/v1/messages`, embeddings and reranking. Available endpoints depend on model capabilities. The launcher uses the Python 3.9+ standard library.

### Install or upgrade

**Prebuilt package.** Choose a compatible `darwin-arm64.tar.gz` from [Releases](https://github.com/Miracleofwinds/macflash/releases), extract it and run `./macflash doctor --strict` inside the extracted directory. To upgrade, stop the old service and extract the new package into a fresh directory. Models in `~/.macflash/models` remain available.

**Source install.** Use an Apple Silicon Mac with macOS 14+, Xcode Command Line Tools and CMake. Install missing tools with `xcode-select --install` and, if you use Homebrew, `brew install cmake`.

```bash
git clone --depth 1 https://github.com/Miracleofwinds/macflash.git
cd macflash
./macflash install --jobs 4
./macflash doctor --strict
```

**Existing source checkout.** Stop the previous service and run `git pull --ff-only` from your MacFlash checkout. Repeat the last two commands above. The installer can migrate the original patch shipped at `1245a26`. If local edits conflict, it leaves them in place. To keep a separate build, run `./macflash install --llama-dir third_party/llama-next` and `./macflash up --llama-dir third_party/llama-next`.

### 1. Start the multi-model service

Use `./macflash ls` to find GGUFs in the managed directory and common LM Studio and Hugging Face caches. Skip the download if you already have a model. For a custom directory, start the daemon with `./macflash up --model-dir "$HOME/Models"`.

```bash
./macflash pull qwen4-35b          # Select a quantization based on your hardware
./macflash up
./macflash status
```

Open the [dashboard](http://127.0.0.1:8000/ui) to check model and memory usage. Use a model ID from `./macflash ls`. Set `OPENAI_BASE_URL=http://127.0.0.1:8000/v1` for OpenAI-compatible clients or `ANTHROPIC_BASE_URL=http://127.0.0.1:8000` for Anthropic clients.

Stop the daemon with `./macflash down`. The single-model examples below use an explicit GGUF path. Stop any other service using the same port first.

### 2. Get the GGUF

Already have both [Unsloth UD-IQ4_XS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)? Keep them in the same folder, skip the download and set `MODEL` below to the first file. Otherwise, download both with the built-in `curl`.

```bash
mkdir -p "$HOME/Models"
base=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS
for part in 00001 00002; do
  file="Qwen4-35B-A3B-UD-IQ4_XS-${part}-of-00002.gguf"
  curl -fL --retry 3 -C - "$base/$file" -o "$HOME/Models/$file" || break
done
```

Set the model path and preview the default settings. Keep using this terminal so `$MODEL` stays set.

```bash
MODEL="$HOME/Models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
./macflash plan "$MODEL"
```

Check that `plan` reports **2 shards** and about **29.84 GiB** on disk.

### 3. Chat in Terminal

Start with the smaller `eco` cache and a 32K context. For a coding agent or browser, skip to the [local API](#openai-compatible-api).

```bash
./macflash run --profile eco --ctx 32768 "$MODEL"
```

Type a question at the prompt. Use `/exit` before starting another instance. To use the automatic settings, run `./macflash run "$MODEL"`.

<a name="openai-compatible-api"></a>

## OpenAI-compatible API

Start the server and leave this terminal open.

```bash
./macflash serve --profile eco --ctx 32768 --alias qwen4-35b-a3b "$MODEL"
```

When `model loaded` appears, send a test message from a **second terminal**.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"reasoning_effort":"off","max_tokens":64}'
```

| Client setting | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8000/v1` |
| Model ID | `qwen4-35b-a3b` |
| API key | Leave blank or use `local` if required. |

The server listens on localhost without authentication. Press **Ctrl+C** in the server terminal to stop it.

**Browser chat** is available at `http://127.0.0.1:8000/` when the build includes the llama.cpp web UI. If that page returns 404, check `curl http://127.0.0.1:8000/health` for `{"status":"ok"}` and use the API.

<a name="memory-and-context"></a>

## Memory and context

Before a cold load, MacFlash reserves memory for macOS (4 GiB on a 24 GB Mac). If the model still cannot fit with its minimum expert cache, the load is declined. Free memory or use a shorter `--ctx` in single-model mode. These are estimates and macOS may still swap.

The default `balanced` profile uses GGUF metadata, unified memory and Metal’s recommended working set to plan expert placement, context size and native MTP-3 speculative decoding. These are **planner outputs** for the model above. Only the 24 GB Mac was benchmarked.

| Memory | Context | Expert placement | MTP-3 |
| --- | ---: | --- | :---: |
| 16 GB | 64K | 5 layers pinned + 3,648 MiB cache | Off |
| 24 GB | 256K | 8 layers pinned + 5,888 MiB cache | On |
| 36 / 64 GB | 256K | All routed experts on GPU | On |

Omit `--profile eco --ctx 32768` for the automatic 256K plan on the tested Mac. If memory pressure rises, try `--mtp off --batch 4096`. Place MacFlash options **before the model path** for `run` and `serve`.

The first two commands preview the server settings and simulate a 16 GB Mac. Stop other model instances before running the last command, which loads the model for a benchmark.

```bash
./macflash serve --dry-run --alias qwen4-35b-a3b "$MODEL"
./macflash plan --ram-gib 16 "$MODEL"
./macflash bench --mtp off -n 256 "$MODEL"
```

<a name="other-models"></a>

### Other models

The planner can inspect other GGUF files. Qwen4-35B-A3B UD-IQ4_XS is the tested configuration. Patch 11 generalizes cross-layer look-ahead prefetch (with an online hit-rate auto-gate) across 40+ MoE architectures, and Patch 12 generalizes Layer-First prefill (with a `phys_footprint` headroom gate) to `qwen4exp`, `qwen3moe`, `openai-moe`, `qwen35moe`, and `deepseek2`. Running via `macflash up` automatically learns per-layer pin scores online from `/metrics`, while `./macflash calibrate "$MODEL"` remains available for offline profiling.

<a name="measured-performance"></a>

## Measured performance

These runs used a 24 GB M4 Pro, Qwen4-35B-A3B UD-IQ4_XS and a Q4_0 main KV cache. All used a 262,144-token window with different prompt lengths and batches.

| Workload | Tokens | MTP-3 | Prefill (tok/s) | Decode (tok/s) | Peak footprint |
| --- | ---: | :---: | ---: | ---: | ---: |
| Short completion | 20 | Off | 21.94 | 27.31 | 7.93 GiB |
| Code retrieval, 2/2 markers | 26,252 | Off | 357.91 | 24.58 | 9.30 GiB |
| Cold server request | 26,275 | On | 293.19 | 29.93 | 9.97 GiB |
| Capacity test | 257,710 | Off | 301.07 | — | 9.83 GiB |

**The 256K capacity test** finished prefill in 14 min 16 s without a context shift or out-of-memory error. Generation stopped after eight decode steps and returned none of the three requested markers. This run establishes input capacity only.

**Live elastic memory shrinking (Patch 14).** Under host memory pressure, MacFlash compacts highest-CRF hot experts into head slots, spills RAM prefix caches to SSD, and releases parked MoE cache pages via `madvise(MADV_FREE_REUSABLE)`. Measured live on a 24 GB M4 Pro without restarting the worker, `phys_footprint` dropped from **8,441.73 MiB** to **4,412.45 MiB** (**-3.93 GiB**) in **98.77 ms** and grew back in **0.51 ms** with **100% exact greedy output parity**.

**SSD traffic** depends on the workload. MoE reads totaled 20.45 GiB for the 26K completion and 64.73 GiB for the 257K run. Process footprint, RSS and Metal allocations measure different things. Swap depends on system load.

[Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md)

<a name="development"></a>

## Development

Use the [Python launcher](macflash) (`./macflash install`) to build the patched inference engine. Running `make` builds standalone Metal experiments. Contributions with measurements from other Macs or models are welcome.

[Contributing](CONTRIBUTING.md) · [Scripts](scripts/repro/) · [CI](https://github.com/Miracleofwinds/macflash/actions/workflows/ci.yml) · [LINUX DO](https://linux.do) · [MIT License](LICENSE)

Shared with and supported by the [LINUX DO](https://linux.do) community.
