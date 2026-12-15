# MacFlash · Qwen4 on Apple Silicon

**在 24 GB 内存的 Mac 上本地运行千问 Qwen4-35B-A3B。** 实测的 GGUF 模型约占 32 GB 磁盘空间。MacFlash 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)，把常用的 MoE 专家留在 Metal 缓存里，其余专家的权重按需从 SSD 读取。

**Run Qwen4-35B-A3B locally on a 24 GB Mac.** The tested GGUF takes 32 GB on disk. MacFlash extends llama.cpp to cache frequently used mixture-of-experts (MoE) weights in Metal and stream the remaining experts from SSD on demand.

[快速上手 · Quick start](#quick-start) · [本地 API · Local API](#openai-compatible-api) · [性能实测 · Results](#measured-performance) · [纯中文版](README.zh-CN.md)

在 **24 GB M4 Pro** 上关闭推测解码，输入 26,252 token 的代码，预填充速度约为 **358 token/s**，生成速度约为 **24.6 token/s**，进程峰值占用 **9.30 GiB**。另一次 256K 窗口容量测试处理了 **257,710 token** 的输入。

On a **24 GB M4 Pro**, a 26,252-token code prompt reached **358 tokens/s prefill** and **24.6 tokens/s decode** without speculative decoding. Peak process footprint was **9.30 GiB**. A separate capacity test processed **257,710 input tokens** in a 256K window.

<a name="quick-start"></a>

## 快速上手 · Quick start

需要 Apple Silicon Mac、macOS 14 或更高版本、Xcode 命令行工具、Python 3 和 CMake。建议在本地高速 SSD 上为模型预留约 **32 GB**，并另留编译空间。启动程序只用 Python 标准库。

Use an Apple Silicon Mac with macOS 14+, Xcode Command Line Tools, Python 3 and CMake. Allow about **32 GB** on a fast local SSD for the weights, plus space for the build. The launcher uses only the Python standard library.

### 1. 编译引擎 · Build the Metal engine

缺少命令行工具时运行 `xcode-select --install`。使用 Homebrew 的用户可以运行 `brew install cmake` 安装 CMake。

Install missing command line tools with `xcode-select --install`. Homebrew users can install CMake with `brew install cmake`.

```bash
git clone --depth 1 https://github.com/Miracleofwinds/macflash.git
cd macflash
./macflash doctor
./macflash install --jobs 4
```

首次运行 `doctor` 时看到 `NOT BUILT` 属于正常现象。安装程序会下载[指定版本的 llama.cpp](https://github.com/ggml-org/llama.cpp/commit/fdbe493884ea993bd5caf510827fc8acf5d29b3c)，应用 [MacFlash 补丁](patches/macflash-llama-cpp.patch)并编译。模型权重需要单独下载。

`NOT BUILT` is expected on the first `doctor` run. The installer fetches the pinned llama.cpp revision, applies the MacFlash patch and builds the binaries. Download the model separately.

### 2. 准备模型 · Get the GGUF

已有 [Unsloth UD-IQ4_XS 的两个分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)？把它们放在同一目录，跳过下载，将下方的 `MODEL` 指向第一个文件。否则，用 macOS 自带的 `curl` 下载两个分片。

Already have both Unsloth UD-IQ4_XS shards? Keep them in the same folder, skip the download and set `MODEL` below to the first file. Otherwise, download both with the built-in `curl`.

```bash
mkdir -p "$HOME/Models"
base=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS
for part in 00001 00002; do
  file="Qwen4-35B-A3B-UD-IQ4_XS-${part}-of-00002.gguf"
  curl -fL --retry 3 -C - "$base/$file" -o "$HOME/Models/$file" || break
done
```

设置模型路径并预览默认配置。后续命令请在同一终端运行，以便继续使用 `$MODEL`。

Set the model path and preview the default settings. Keep using this terminal so `$MODEL` stays set.

```bash
MODEL="$HOME/Models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
./macflash plan "$MODEL"
```

确认 `plan` 显示 **2 个分片**，总计约 **29.84 GiB**。<br>
Check that `plan` reports **2 shards** and about **29.84 GiB** on disk.

### 3. 终端聊天 · Chat in Terminal

第一次使用建议选择 `eco` 和 32K 上下文。想接入编程助手或浏览器，可以直接跳到[本地 API](#openai-compatible-api)。

Start with the smaller `eco` cache and a 32K context. For a coding agent or browser, skip to the [local API](#openai-compatible-api).

```bash
./macflash run --profile eco --ctx 32768 "$MODEL"
```

看到提示符后就可以提问。输入 `/exit` 退出后再启动其他模式，避免重复加载模型。要使用自动配置，运行 `./macflash run "$MODEL"`。

Type a question at the prompt. Use `/exit` before starting another instance. To use the automatic settings, run `./macflash run "$MODEL"`.

<a name="openai-compatible-api"></a>

## 本地服务 · OpenAI-compatible API

启动服务后保持终端运行。<br>
Start the server and leave this terminal open.

```bash
./macflash serve --profile eco --ctx 32768 --alias qwen4-35b-a3b "$MODEL"
```

看到 `model loaded` 后，**另开一个终端**发送测试消息。<br>
When `model loaded` appears, send a test message from a **second terminal**.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"reasoning_effort":"off","max_tokens":64}'
```

| 客户端设置 · Client setting | 填写内容 · Value |
| --- | --- |
| API 地址 · Base URL | `http://127.0.0.1:8080/v1` |
| 模型名 · Model ID | `qwen4-35b-a3b` |
| 密钥 · API key | 留空，必填时用 `local`。<br>Leave blank or use `local` if required. |

服务默认只监听本机，未开启身份验证。在服务终端按 **Ctrl+C** 停止。<br>
The server listens on localhost without authentication. Press **Ctrl+C** in the server terminal to stop it.

如果编译时包含了 llama.cpp 的网页资源，打开 `http://127.0.0.1:8080/` 就能在**浏览器里聊天**。如果首页返回 404，运行 `curl http://127.0.0.1:8080/health`，看到 `{"status":"ok"}` 就可以继续用 API。

**Browser chat** is available at `http://127.0.0.1:8080/` when the build includes the llama.cpp web UI. If that page returns 404, check `curl http://127.0.0.1:8080/health` for `{"status":"ok"}` and use the API.

<a name="memory-and-context"></a>

## 内存与上下文 · Memory and context

默认的 `balanced` 配置根据模型元数据、统一内存和 Metal 建议工作集大小，选择专家分配方式、上下文长度和原生 MTP-3 推测解码设置。下表是上述 GGUF 的**自动配置方案**，其中只有 24 GB 机型做过实机测试。

The default `balanced` profile uses GGUF metadata, unified memory and Metal’s recommended working set to plan expert placement, context size and native MTP-3 speculative decoding. These are **planner outputs** for the model above. Only the 24 GB Mac was benchmarked.

| 统一内存<br>Memory | 上下文<br>Context | 专家分配<br>Expert placement | MTP-3 |
| --- | ---: | --- | :---: |
| 16 GB | 64K | 5 层常驻 + 3,648 MiB 缓存<br>5 layers pinned + 3,648 MiB cache | 关 · Off |
| 24 GB | 256K | 8 层常驻 + 5,888 MiB 缓存<br>8 layers pinned + 5,888 MiB cache | 开 · On |
| 36 / 64 GB | 256K | 所有路由专家常驻 GPU<br>All routed experts on GPU | 开 · On |

在测试用的 24 GB Mac 上，去掉 `--profile eco --ctx 32768` 即可使用自动选择的 256K 方案。内存压力偏高时可以试试 `--mtp off --batch 4096`。`run` 和 `serve` 的 MacFlash 参数要放在**模型路径之前**。

Omit `--profile eco --ctx 32768` for the automatic 256K plan on the tested Mac. If memory pressure rises, try `--mtp off --batch 4096`. Place MacFlash options **before the model path** for `run` and `serve`.

前两条命令预览服务配置并模拟 16 GB 机型。最后一条会加载模型测速，请先停止其他推理服务。

The first two commands preview the server settings and simulate a 16 GB Mac. Stop other model instances before running the last command, which loads the model for a benchmark.

```bash
./macflash serve --dry-run --alias qwen4-35b-a3b "$MODEL"
./macflash plan --ram-gib 16 "$MODEL"
./macflash bench --mtp off -n 256 "$MODEL"
```

<a name="other-models"></a>

### 其他模型 · Other models

目前实测的是 Qwen4-35B-A3B UD-IQ4_XS。配置工具也能读取其他 GGUF。按层预填充和跨层专家预取目前针对 `qwen4exp`。使用其他 MoE 模型时，可运行 `./macflash calibrate "$MODEL"` 测量哪些层适合常驻。

The planner can inspect other GGUF files. Qwen4-35B-A3B UD-IQ4_XS is the tested configuration. Layer-first prefill and cross-layer expert prefetch currently target `qwen4exp`. For other MoE models, run `./macflash calibrate "$MODEL"` to profile which layers to keep resident.

<a name="measured-performance"></a>

## 性能实测 · Measured performance

测试平台为 24 GB M4 Pro，模型为 Qwen4-35B-A3B UD-IQ4_XS，主模型 KV 缓存使用 Q4_0。各次测试都设置了 262,144 token 的窗口，实际输入长度和批次不同。

These runs used a 24 GB M4 Pro, Qwen4-35B-A3B UD-IQ4_XS and a Q4_0 main KV cache. All used a 262,144-token window with different prompt lengths and batches.

| 场景<br>Workload | 输入<br>Tokens | MTP-3 | 预填充<br>Prefill (tok/s) | 生成<br>Decode (tok/s) | 进程峰值<br>Peak footprint |
| --- | ---: | :---: | ---: | ---: | ---: |
| 短文本补全<br>Short completion | 20 | 关 · Off | 21.94 | 27.31 | 7.93 GiB |
| 代码检索，命中 2/2<br>Code retrieval, 2/2 markers | 26,252 | 关 · Off | 357.91 | 24.58 | 9.30 GiB |
| 服务端首次请求<br>Cold server request | 26,275 | 开 · On | 293.19 | 29.93 | 9.97 GiB |
| 窗口容量测试<br>Capacity test | 257,710 | 关 · Off | 301.07 | — | 9.83 GiB |

**256K 容量测试**用 14 分 16 秒完成预填充，没有内存溢出或窗口移动。生成在 8 个解码步后结束，未返回要求的 3 个标记。这次结果只能验证输入容量。

**The 256K capacity test** finished prefill in 14 min 16 s without a context shift or out-of-memory error. Generation stopped after eight decode steps and returned none of the three requested markers. This run establishes input capacity only.

**SSD 读取量**也值得关注。26K 和 257K 补全测试中，MoE 模块分别读取了 20.45 GiB 和 64.73 GiB。进程物理占用、RSS 和 Metal 分配量的统计口径不同。系统 Swap 还受其他应用影响。

**SSD traffic** depends on the workload. MoE reads totaled 20.45 GiB for the 26K completion and 64.73 GiB for the 257K run. Process footprint, RSS and Metal allocations measure different things. Swap depends on system load.

[完整数据 · Benchmarks](docs/BENCHMARKS.md) · [技术原理 · Architecture](docs/ARCHITECTURE.md)

<a name="development"></a>

## 参与开发 · Development

通过 [Python 启动程序](macflash)运行 `./macflash install` 编译推理引擎。`make` 用于编译独立的 Metal 实验工具。欢迎分享其他机型或模型的测试结果。

Use `./macflash install` to build the patched inference engine. Running `make` builds standalone Metal experiments. Contributions with measurements from other Macs or models are welcome.

[贡献指南 · Contributing](CONTRIBUTING.md) · [测试脚本 · Scripts](scripts/repro/) · [构建状态 · CI](https://github.com/Miracleofwinds/macflash/actions/workflows/ci.yml) · [社区 · LINUX DO](https://linux.do) · [许可证 · MIT](LICENSE)

本项目在 [LINUX DO](https://linux.do) 社区分享并接受社区交流与反馈。<br>
Shared with and supported by the [LINUX DO](https://linux.do) community.
