# MacFlash · 专为 Apple Silicon 打造的 Qwen4-35B-A3B 推理引擎

[English](README.md) · [快速上手](#快速上手) · [性能数据](docs/BENCHMARKS.md) · [技术原理](docs/ARCHITECTURE.md) · [构建状态](https://github.com/Miracleofwinds/macflash/actions/workflows/ci.yml)

**在 24 GB 内存的 Mac 上本地流畅运行 32 GB 级 Qwen4-35B-A3B，支持 256K 上下文与不重启弹性缩扩。** MacFlash 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)，将高频 MoE 专家常驻 Metal 显存、冷门专家经 `F_NOCACHE` 直接从 SSD 按需读取，内置两级 SSD 前缀缓存（Patch 13），并支持运行时**不重启热缩与预留上限无感满血扩容**（Patch 14–15）。

在 **24 GB M4 Pro** 上实测 Qwen4-35B-A3B（`UD-IQ4_XS`，磁盘 29.84 GiB）：处理 26,252 token 代码输入时，预填充 **358 token/s**、关闭推测解码生成 **24.6 token/s**（开启 MTP-3 达 **30–35 token/s**），进程峰值占用 **9.30 GiB**；256K 窗口容量测试处理了 **257,710 token** 输入；Patch 14 动态弹性缓存可在 **98.77 ms** 内不重启释放 **3.93 GiB** 物理内存，贪心输出 **100% 一致**。[查看实测数据和限制](#实测表现)

## 快速上手

MacFlash 当前专注于把 **Qwen4-35B-A3B** 在 Apple Silicon（16 GB – 128 GB）上的显存占用与生成速度做到极致。启动器仅依赖 Python 3.9+ 标准库，直接暴露 OpenAI 兼容接口（`/v1/chat/completions`）、Anthropic `/v1/messages`（直连 Claude Code）以及内置浏览器聊天界面。

### 安装或升级

**使用预编译包**时，解压 [Releases](https://github.com/Miracleofwinds/macflash/releases) 中与你的 Apple Silicon Mac 兼容的 `darwin-arm64.tar.gz`，进入解压目录，运行 `./macflash doctor --strict`。保存在 `~/.macflash/models` 的模型可以继续复用。

**从源码安装**需要 macOS 14 或更高版本、Xcode 命令行工具和 CMake（`xcode-select --install`，`brew install cmake`）。

```bash
git clone --depth 1 https://github.com/Miracleofwinds/macflash.git
cd macflash
./macflash install --jobs 4
./macflash doctor --strict
```

**已有源码安装**时，先停止原服务，在仓库目录执行 `git pull --ff-only`，再运行上面最后两条命令。安装器可自动迁移 `1245a26` 对应的原版补丁；若检测到冲突，会保留原文件。

### 1. 一键下载并启动 Qwen4-35B-A3B

`./macflash pull` 全系列默认直接选择帕累托甜点量化 `UD-IQ4_XS`（29.84 GiB，也可用 `qwen4-35b:UD-Q4_K_XL` 等手动指定其他精度），支持断点续传：

```bash
./macflash pull          # 自动下载本机最优 Qwen4-35B-A3B 量化到 ~/.macflash/models
./macflash serve         # 自动规划并启动本地服务（内置 Patch 13 SSD 缓存 + Patch 14–15 弹性内存守护）
```

如需在终端直接聊天：

```bash
./macflash run
```

### 2. 使用本地已有 GGUF

如果已有 [Unsloth UD-IQ4_XS 的两个分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)，直接传入第一个文件路径即可：

```bash
MODEL="$HOME/Models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
./macflash plan "$MODEL"
./macflash serve --profile eco --ctx 32768 "$MODEL"
```

## 接入编程助手和聊天客户端

`./macflash serve` 直接启动经过 Patch 1–15 优化的 `llama-server`，并在后台挂载 Patch 14–15 弹性内存守护线程（可用 `--no-elastic` 关闭）。看到 `model loaded` 后，**另开一个终端**测试：

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"请用一句话打个招呼。"}],"reasoning_effort":"off","max_tokens":64}'
```

| 客户端设置 | 填写内容 |
| --- | --- |
| OpenAI Base URL | `http://127.0.0.1:8000/v1` |
| Anthropic Base URL (Claude Code) | `http://127.0.0.1:8000`（支持 `POST /v1/messages`） |
| 模型名（Model ID） | `qwen4-35b-a3b` |
| API Key | 留空，必填时填 `local` |

默认仅监听本机 `127.0.0.1:8000`。按 **Ctrl+C** 优雅退出。打开 `http://127.0.0.1:8000/` 即可在浏览器里聊天。

## 内存和上下文怎么选

加载前 MacFlash 会为 macOS 预留系统余量（16 GB 预留 3.25 GiB，24 GB 预留 4.0 GiB，32 GB 预留 4.5 GiB）。后台应用较多时通过 Patch 15（`--moe-cache-initial-mib`）低内存启动且无启动尖峰，空闲后无重启扩回完整预留上限；系统压力升高时 Patch 14 弹性守护自动溢写 RAM 前缀缓存至 SSD，并将 MoE 缓存缩容至流畅保底下限。

下表是 `Qwen4-35B-A3B` 在 `balanced` 档位下的**自动配置方案**（其中 24 GB 机型做过完整实机测试）：

| 统一内存 | 自动选型 | 自动上下文 | 专家分配 | 弹性保底下限 | MTP-3 |
| --- | --- | ---: | --- | ---: | :---: |
| 16 GB | `UD-IQ4_XS` | 64K | 5 层常驻 + 3,648 MiB 缓存 | 2,496 MiB | 关 |
| 24 GB | `UD-IQ4_XS` | 256K | 8 层常驻 + 5,888 MiB 缓存 | 3,584 MiB | 开 |
| 32 GB | `UD-IQ4_XS` | 256K | 12 层常驻 + 9,408 MiB 缓存 | 3,136 MiB | 开 |
| 36 GB+ | `UD-IQ4_XS` | 256K | 100% 路由专家常驻 GPU | — | 开 |

```bash
./macflash plan --ram-gib 32 "$MODEL"
./macflash serve --dry-run "$MODEL"
./macflash bench --mtp off -n 256 "$MODEL"
```

### 关于其他模型

MacFlash 当前专注于把 **Qwen4-35B-A3B（`qwen4exp`）** 做到极致，暂不面向其他模型提供官方支持。手动传入其他 GGUF 时会打印实验性提示，仍可按实验模式运行（也可用 `./macflash calibrate <model.gguf>` 离线测量 MoE 层热度）。

## 实测表现

测试机为 24 GB M4 Pro，模型为 Qwen4-35B-A3B `UD-IQ4_XS`，主模型 KV 缓存使用 `Q4_0`，窗口均为 262,144 token。

| 场景 | 实际输入（token） | MTP-3 | 预填充（token/s） | 生成（token/s） | 进程峰值占用 |
| --- | ---: | :---: | ---: | ---: | ---: |
| 短文本补全 | 20 | 关 | 21.94 | 27.31 | 7.93 GiB |
| 代码检索，找回 2 个标记 | 26,252 | 关 | 357.91 | 24.58 | 9.30 GiB |
| 服务端热请求（OpenAI SSE） | 40 | 开 | 37.64 | 34.88 | 9.19 GiB |
| 服务端首次请求 | 26,275 | 开 | 293.19 | 29.93 | 9.97 GiB |
| 窗口容量测试 | 257,710 | 关 | 301.07 | — | 9.83 GiB |

**弹性内存热缩与预留扩容（Patch 14–15）：** 24 GB M4 Pro 实测中，无需重启服务即可在 **98.77 ms** 内将进程 `phys_footprint` 从 **8,441.73 MiB** 压降到 **4,412.45 MiB**（释放 **3.93 GiB**），压力缓解后 **0.51 ms** 恢复；通过 Patch 15 预留模式（`--moe-cache-mib 5888 --moe-cache-initial-mib 4416`）低内存冷启峰值仅 **3.12 GiB**，空闲后 **0.35 ms** 无重启扩回完整 **5,885 MiB** 上限（`31.72 tok/s`），全程贪心输出 **100% 一致**。

**SSD 读取量：** 26K 与 257K 测试中 MoE 模块分别直接读取 20.45 GiB 与 64.73 GiB。[测量方法和历史数据](docs/BENCHMARKS.md) · [专家缓存原理](docs/ARCHITECTURE.md)

## 参与开发

[启动程序](macflash)通过 `./macflash install` 编译推理引擎，`make` 编译独立 Metal 实验工具。参见[贡献指南](CONTRIBUTING.md)、[基准测试脚本](scripts/repro/)和 [MIT 许可证](LICENSE)。
