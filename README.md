<a name="zh"></a>

# MacFlash · 专为 Apple Silicon 打造的 Qwen4-35B-A3B 推理引擎

**在 24 GB 内存的 Mac 上本地流畅运行 32 GB 级 Qwen4-35B-A3B，支持 256K 上下文与不重启弹性缩扩。** MacFlash 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)，将高频 MoE 专家常驻 Metal 显存、冷门专家经 `F_NOCACHE` 直接从 SSD 按需读取，内置两级 SSD 前缀缓存（Patch 13），并支持运行时**不重启热缩与预留上限无感满血扩容**（Patch 14–15）。

[快速上手](#zh-quick-start) · [本地 API](#zh-api) · [内存与上下文](#zh-memory) · [性能实测](#zh-performance) · [English](#english)

在 **24 GB M4 Pro** 上实测 Qwen4-35B-A3B（`UD-IQ4_XS`，磁盘 29.84 GiB）：关闭推测解码输入 26,252 token 代码时，预填充 **358 token/s**、生成 **24.6 token/s**（开启 MTP-3 达 **30–35 token/s**），进程峰值占用 **9.30 GiB**；256K 窗口容量测试处理了 **257,710 token** 输入；运行中通过 Patch 14 热缩缓存可在 **98.77 ms** 内归还 **3.93 GiB** 物理内存，贪心输出 **100% 一致**。

<a name="zh-quick-start"></a>

## 快速上手

MacFlash 当前专注于把 **Qwen4-35B-A3B** 在 Apple Silicon（16 GB – 128 GB）上的显存占用与生成速度做到极致。启动器仅依赖 Python 3.9+ 标准库，直接暴露 OpenAI 兼容接口（`/v1/chat/completions`）、Anthropic `/v1/messages`（直连 Claude Code）以及浏览器聊天界面。

### 安装或升级

**使用预编译包**时，解压 [Releases](https://github.com/Miracleofwinds/macflash/releases) 中与你的 Apple Silicon Mac 兼容的 `darwin-arm64.tar.gz`，进入解压目录，运行 `./macflash doctor --strict`。升级时先停止旧服务，再解压到新目录；保存在 `~/.macflash/models` 的权重可继续复用。

**从源码安装**需要 macOS 14 或更高版本、Xcode 命令行工具和 CMake。缺少工具时可运行 `xcode-select --install`，使用 Homebrew 的用户可运行 `brew install cmake`。

```bash
git clone --depth 1 https://github.com/Miracleofwinds/macflash.git
cd macflash
./macflash install --jobs 4
./macflash doctor --strict
```

**已有源码安装**时，先停止原服务，在仓库目录执行 `git pull --ff-only`，再运行上面最后两条命令。安装器可自动迁移 `1245a26` 对应的原版补丁；若检测到冲突，会保留原文件。

### 1. 一键下载并启动 Qwen4-35B-A3B

`./macflash pull` 全系列默认直接选择帕累托甜点量化 `UD-IQ4_XS`（29.84 GiB，也可通过 `qwen4-35b:UD-Q4_K_XL` 等手动指定其他精度），支持断点续传：

```bash
./macflash pull          # 自动下载本机最优 Qwen4-35B-A3B 量化到 ~/.macflash/models
./macflash serve         # 自动规划并启动本地服务（内置 Patch 13 SSD 缓存 + Patch 14–15 弹性内存守护）
```

如需在终端直接对话，运行：

```bash
./macflash run
```

### 2. 使用本地已有 GGUF

如果已手动下载 [Unsloth UD-IQ4_XS 的两个分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)，可直接传入第一个分片路径，无需重新下载：

```bash
MODEL="$HOME/Models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
./macflash plan "$MODEL"
./macflash serve "$MODEL"
```

首次试跑如希望更省内存，可加 `--profile eco --ctx 32768`（注意 MacFlash 参数要放在**模型路径之前**）：

```bash
./macflash serve --profile eco --ctx 32768 "$MODEL"
```

<a name="zh-api"></a>

## 本地服务（OpenAI & Anthropic API）

`./macflash serve` 直接启动经过 Patch 1–15 优化的 `llama-server`，并在后台挂载轻量级 Patch 14–15 弹性内存守护线程（可用 `--no-elastic` 关闭），零跳转发、低延迟。看到 `model loaded` 后，**另开一个终端**测试：

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"reasoning_effort":"off","max_tokens":64}'
```

| 客户端设置 | 填写内容 |
| --- | --- |
| OpenAI Base URL | `http://127.0.0.1:8000/v1` |
| Anthropic Base URL (Claude Code) | `http://127.0.0.1:8000`（支持 `POST /v1/messages`） |
| 模型名 | `qwen4-35b-a3b` |
| API Key | 留空，必填时填 `local` |

服务默认只监听本机 `127.0.0.1:8000`。按 **Ctrl+C** 可优雅退出。浏览器打开 `http://127.0.0.1:8000/` 即可使用内置 Web 聊天界面。

<a name="zh-memory"></a>

## 内存与上下文（Qwen4-35B-A3B 跨内存规划）

加载前 MacFlash 会按本机统一内存为 macOS 预留系统安全余量（16 GB 预留 3.25 GiB，24 GB 预留 4.0 GiB，32 GB 预留 4.5 GiB）。后台应用较多时通过 Patch 15（`--moe-cache-initial-mib`）按低内存启动而不触发启动峰值，待系统内存释放后无重启扩回完整预留上限；运行期内存吃紧时 Patch 14 弹性守护自动将内存前缀缓存溢写到 SSD，并将 MoE 缓存热缩至**保底流畅下限（Basic Floor，24 GB 实测 20+ tok/s）**。

下表是 `Qwen4-35B-A3B` 在默认 `balanced` 档位下的**自动规划方案**（24 GB 机型已完成完整实机验证）：

| 统一内存 | 自动选型 | 自动上下文 | 专家分配 | 弹性保底下限 | MTP-3 |
| --- | --- | ---: | --- | ---: | :---: |
| 16 GB | `UD-IQ4_XS` | 64K | 5 层常驻 + 3,648 MiB 缓存 | 2,496 MiB | 关 |
| 24 GB | `UD-IQ4_XS` | 256K | 8 层常驻 + 5,888 MiB 缓存 | 3,584 MiB | 开 |
| 32 GB | `UD-IQ4_XS` | 256K | 12 层常驻 + 9,408 MiB 缓存 | 3,136 MiB | 开 |
| 36 GB+ | `UD-IQ4_XS` | 256K | 100% 路由专家常驻 GPU | — | 开 |

预览规划或跑一次实测基准（运行前请先停止占用端口的服务）：

```bash
./macflash plan --ram-gib 32 "$MODEL"
./macflash serve --dry-run "$MODEL"
./macflash bench --mtp off -n 256 "$MODEL"
```

<a name="zh-other-models"></a>

### 关于其他模型

MacFlash 当前专注于把 **Qwen4-35B-A3B（`qwen4exp`）** 做到极致，暂不面向其他模型提供官方支持与调优承诺。如果你手动传入其他 GGUF 路径或仓库名，启动器会打印实验性提示但不会硬拦截；你也可以使用 `./macflash calibrate <model.gguf>` 测量 MoE 层热度分布。

<a name="zh-performance"></a>

## 性能实测

测试平台为 24 GB M4 Pro，模型为 Qwen4-35B-A3B `UD-IQ4_XS`（29.84 GiB），主模型 KV 缓存使用 `Q4_0`。各次测试均设置 262,144 token 窗口。

| 场景 | 输入 (Tokens) | MTP-3 | 预填充 (tok/s) | 生成 (tok/s) | 进程峰值占用 |
| --- | ---: | :---: | ---: | ---: | ---: |
| 短文本补全 | 20 | 关 | 21.94 | 27.31 | 7.93 GiB |
| 代码检索，命中 2/2 | 26,252 | 关 | 357.91 | 24.58 | 9.30 GiB |
| 服务端热请求（OpenAI SSE） | 40 | 开 | 37.64 | 34.88 | 9.19 GiB |
| 服务端首次请求 | 26,275 | 开 | 293.19 | 29.93 | 9.97 GiB |
| 窗口容量测试 | 257,710 | 关 | 301.07 | — | 9.83 GiB |

**256K 容量测试**用 14 分 16 秒完成预填充，无 OOM 或上下文移位。生成在 8 个解码步后结束，未返回要求的 3 个标记，该次结果仅验证输入容量。

**弹性内存热缩与预留扩容（Patch 14–15）**：系统内存吃紧时，MacFlash 先按 CRF 热度将高频专家迁移到缓存头部、将内存前缀缓存溢写到 SSD，再通过 `madvise(MADV_FREE_REUSABLE)` 回收尾部物理页。在 24 GB M4 Pro 实测中，不重启服务即可在 **98.77 ms** 内将进程 `phys_footprint` 从 **8,441.73 MiB** 降至 **4,412.45 MiB**（净释放 **3.93 GiB**），压力解除后 **0.51 ms** 弹性恢复；通过 Patch 15 预留模式（`--moe-cache-mib 5888 --moe-cache-initial-mib 4416`）低内存冷启峰值仅 **3.12 GiB**，空闲后 **0.35 ms** 无重启扩回完整 **5,885 MiB** 上限（`31.72 tok/s`），全程贪心输出 **100% 一致**。

**SSD 读取量**：26K 与 257K 补全测试中，MoE 模块分别读取了 20.45 GiB 和 64.73 GiB。进程物理占用、RSS 与 Metal 分配统计口径不同，系统 Swap 亦受其他应用影响。

[完整数据](docs/BENCHMARKS.md) · [技术原理](docs/ARCHITECTURE.md)

<a name="zh-development"></a>

## 参与开发

通过 [Python 启动程序](macflash) 运行 `./macflash install` 编译推理引擎。`make` 用于编译独立的 Metal 实验工具。欢迎提交不同 Apple Silicon 机型（16–128 GB、M1–M6）上的 Qwen4-35B 实测数据。

[贡献指南](CONTRIBUTING.md) · [测试脚本](scripts/repro/) · [构建状态](https://github.com/Miracleofwinds/macflash/actions/workflows/ci.yml) · [LINUX DO 社区](https://linux.do) · [MIT 许可证](LICENSE)

本项目在 [LINUX DO](https://linux.do) 社区分享并接受社区交流与反馈。

---

<a name="english"></a>

# MacFlash · Dedicated Apple Silicon Inference Engine for Qwen4-35B-A3B

**Run 32 GB-class Qwen4-35B-A3B locally on a 24 GB Mac with a 256K context window and live elastic memory shrinking & reservation.** MacFlash extends [llama.cpp](https://github.com/ggml-org/llama.cpp) to keep hot MoE experts in Metal, stream cold experts directly from SSD via `F_NOCACHE`, persist two-tier SSD prompt caches (Patch 13), and **elastically shrink or grow MoE cache memory live without restarting** as host RAM changes (Patch 14–15).

[Quick start](#quick-start) · [Local API](#openai-compatible-api) · [Memory and context](#memory-and-context) · [Results](#measured-performance) · [中文](#zh)

On a **24 GB M4 Pro** with Qwen4-35B-A3B (`UD-IQ4_XS`, 29.84 GiB on disk), a 26,252-token code prompt reached **358 tokens/s prefill** and **24.6 tokens/s decode** without speculative decoding (**30–35 tokens/s** with MTP-3), with **9.30 GiB** peak footprint. A separate capacity test processed **257,710 input tokens** in a 256K window, and Patch 14 live cache shrinking reclaimed **3.93 GiB** of `phys_footprint` in **98.77 ms** with **100% greedy output parity**.

<a name="quick-start"></a>

## Quick start

MacFlash focuses exclusively on optimizing **Qwen4-35B-A3B** for Apple Silicon (16–128 GB unified memory). The launcher uses only the Python 3.9+ standard library and serves OpenAI-compatible (`/v1/chat/completions`), Anthropic (`/v1/messages` for Claude Code), and built-in browser chat directly from `llama-server`.

### Install or upgrade

**Prebuilt package.** Choose a compatible `darwin-arm64.tar.gz` from [Releases](https://github.com/Miracleofwinds/macflash/releases), extract it and run `./macflash doctor --strict` inside the extracted directory. Models in `~/.macflash/models` remain available across upgrades.

**Source install.** Use an Apple Silicon Mac with macOS 14+, Xcode Command Line Tools and CMake (`xcode-select --install`, `brew install cmake`).

```bash
git clone --depth 1 https://github.com/Miracleofwinds/macflash.git
cd macflash
./macflash install --jobs 4
./macflash doctor --strict
```

**Existing source checkout.** Stop any running server, run `git pull --ff-only`, and re-run the last two commands above. The installer can migrate the legacy patch shipped at `1245a26` while preserving local edits on conflict.

### 1. Pull and serve Qwen4-35B-A3B

`./macflash pull` defaults across all Mac RAM tiers (16–128 GB) to the Pareto sweet-spot `UD-IQ4_XS` quantization (29.84 GiB; override any precision with `qwen4-35b:UD-Q4_K_XL`) with resumable downloads:

```bash
./macflash pull          # Download optimal Qwen4-35B-A3B quant to ~/.macflash/models
./macflash serve         # Auto-plan + launch API server with Patch 13 SSD cache & Patch 14–15 elastic guard
```

Or chat directly in your terminal:

```bash
./macflash run
```

### 2. Use an existing local GGUF

If you already downloaded both [Unsloth UD-IQ4_XS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS), pass the first shard directly:

```bash
MODEL="$HOME/Models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
./macflash plan "$MODEL"
./macflash serve "$MODEL"
```

For a smaller memory footprint on first run, pass `--profile eco --ctx 32768` **before the model path**:

```bash
./macflash serve --profile eco --ctx 32768 "$MODEL"
```

<a name="openai-compatible-api"></a>

## Local API (OpenAI & Anthropic)

`./macflash serve` launches the patched `llama-server` (Patch 1–15) directly with zero proxy hops alongside the lightweight live elastic memory guard (disable with `--no-elastic`). Once `model loaded` appears, test from a **second terminal**:

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"reasoning_effort":"off","max_tokens":64}'
```

| Client setting | Value |
| --- | --- |
| OpenAI Base URL | `http://127.0.0.1:8000/v1` |
| Anthropic Base URL (Claude Code) | `http://127.0.0.1:8000` (`POST /v1/messages`) |
| Model ID | `qwen4-35b-a3b` |
| API key | Leave blank or use `local` if required |

The server listens on `127.0.0.1:8000` by default. Press **Ctrl+C** to stop cleanly. Open `http://127.0.0.1:8000/` for built-in browser chat.

<a name="memory-and-context"></a>

## Memory and context (Qwen4-35B-A3B)

Before loading, MacFlash reserves host memory for macOS (`3.25 GiB` on 16 GB, `4.0 GiB` on 24 GB, `4.5 GiB` on 32 GB). Under tight host memory at startup, Patch 15 (`--moe-cache-initial-mib`) reserves the full ideal ceiling virtually while activating a smaller initial footprint with zero boot spike, then hot-grows to full capacity as RAM frees up. At runtime, Patch 14 spills RAM prefix states to SSD and shrinks down to the **Basic Floor** (`3,584 MiB` on 24 GB, preserving `20+ tok/s` decode).

Default `balanced` **planner outputs** for `Qwen4-35B-A3B` (only the 24 GB Mac has been hardware-benchmarked):

| Memory | Auto-Quant | Context | Expert placement | Basic Floor | MTP-3 |
| --- | --- | ---: | --- | ---: | :---: |
| 16 GB | `UD-IQ4_XS` | 64K | 5 layers pinned + 3,648 MiB cache | 2,496 MiB | Off |
| 24 GB | `UD-IQ4_XS` | 256K | 8 layers pinned + 5,888 MiB cache | 3,584 MiB | On |
| 32 GB | `UD-IQ4_XS` | 256K | 12 layers pinned + 9,408 MiB cache | 3,136 MiB | On |
| 36 GB+ | `UD-IQ4_XS` | 256K | 100% routed experts on GPU | — | On |

Preview plans or run a benchmark:

```bash
./macflash plan --ram-gib 32 "$MODEL"
./macflash serve --dry-run "$MODEL"
./macflash bench --mtp off -n 256 "$MODEL"
```

<a name="other-models"></a>

### Other models

MacFlash currently focuses exclusively on **Qwen4-35B-A3B (`qwen4exp`)** and does not officially support other models. Passing another GGUF path or repo prints an experimental notice and remains usable at your own risk (`./macflash calibrate <model.gguf>` is available for profiling MoE layer miss rates).

<a name="measured-performance"></a>

## Measured performance

These runs used a 24 GB M4 Pro, Qwen4-35B-A3B `UD-IQ4_XS` (29.84 GiB) and a `Q4_0` main KV cache with a 262,144-token window.

| Workload | Tokens | MTP-3 | Prefill (tok/s) | Decode (tok/s) | Peak footprint |
| --- | ---: | :---: | ---: | ---: | ---: |
| Short completion | 20 | Off | 21.94 | 27.31 | 7.93 GiB |
| Code retrieval, 2/2 markers | 26,252 | Off | 357.91 | 24.58 | 9.30 GiB |
| Warm server request (OpenAI SSE) | 40 | On | 37.64 | 34.88 | 9.19 GiB |
| Cold server request | 26,275 | On | 293.19 | 29.93 | 9.97 GiB |
| Capacity test | 257,710 | Off | 301.07 | — | 9.83 GiB |

**The 256K capacity test** finished prefill in 14 min 16 s without a context shift or OOM. Generation stopped after eight decode steps and returned none of the three requested markers; this run establishes input capacity only.

**Live elastic memory shrinking & reservation (Patch 14–15).** Under host memory pressure, MacFlash compacts highest-CRF hot experts into head slots, spills RAM prefix caches to SSD, and releases parked MoE cache pages via `madvise(MADV_FREE_REUSABLE)`. Measured live on a 24 GB M4 Pro without restarting, `phys_footprint` dropped from **8,441.73 MiB** to **4,412.45 MiB** (**-3.93 GiB**) in **98.77 ms** and grew back in **0.51 ms**. With Patch 15 reservation (`--moe-cache-mib 5888 --moe-cache-initial-mib 4416`), tightened cold boot peaked at just **3.12 GiB** and hot-grew in **0.35 ms** to the full **5,885 MiB** ceiling (`31.72 tok/s`) with **100% exact greedy output parity**.

**SSD traffic** totaled 20.45 GiB for the 26K completion and 64.73 GiB for the 257K run. Process footprint, RSS and Metal allocations measure different things, and system swap depends on other apps.

[Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md)

<a name="development"></a>

## Development

Use the [Python launcher](macflash) (`./macflash install`) to build the patched inference engine. Running `make` builds standalone Metal experiments. Benchmarks of Qwen4-35B-A3B on other Macs (16–128 GB, M1–M6) are welcome.

[Contributing](CONTRIBUTING.md) · [Scripts](scripts/repro/) · [CI](https://github.com/Miracleofwinds/macflash/actions/workflows/ci.yml) · [LINUX DO](https://linux.do) · [MIT License](LICENSE)

Shared with and supported by the [LINUX DO](https://linux.do) community.
