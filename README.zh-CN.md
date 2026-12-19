# MacFlash · Apple Silicon 本地多模型推理服务

[English](README.md) · [快速上手](#快速上手) · [性能数据](docs/BENCHMARKS.md) · [技术原理](docs/ARCHITECTURE.md) · [构建状态](https://github.com/Miracleofwinds/macflash/actions/workflows/ci.yml)

**在 24 GB 内存的 Mac 上本地运行 32 GB 级 MoE 大模型与多模型服务。** MacFlash 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)，将高频 MoE 专家留在 Metal 缓存中、冷门专家经 `F_NOCACHE` 直接从 SSD 按需读取，支持两级 SSD 前缀缓存，并可在系统内存吃紧时**不重启、不断流地弹性热缩 MoE 缓存**。

在 **24 GB M4 Pro** 上实测 Qwen4-35B-A3B（UD-IQ4_XS，磁盘约 32 GB）：处理 26,252 token 代码输入时，预填充 **358 token/s**、关闭推测解码生成 **24.6 token/s**（开启 MTP-3 达 **30–35 token/s**），进程峰值占用 **9.30 GiB**；256K 窗口容量测试处理了 **257,710 token** 输入；Patch 14 动态弹性缓存可在 **98.77 ms** 内不重启释放 **3.93 GiB** 物理内存，贪心输出 **100% 一致**。[查看实测数据和限制](#实测表现)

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

### 2. 准备 GGUF 模型

如果已有 [Unsloth UD-IQ4_XS 的两个分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)，请放在同一目录，直接把下方的 `MODEL` 改成第一个文件的路径。还没有模型的话，用 macOS 自带的 `curl` 下载。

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

确认 `plan` 识别到 **2 个分片**，总计约 **29.84 GiB**。这一步读取文件头并预览默认配置。请在同一个终端继续操作，这样后面的命令就能用到 `$MODEL`。

### 3. 在终端聊天

第一次使用建议选择 `eco` 配置和 32K 上下文。如果想启动 API 服务，可以直接跳到[客户端接入](#接入编程助手和聊天客户端)。

```bash
./macflash run --profile eco --ctx 32768 "$MODEL"
```

等到提示符出现就可以输入问题。输入 `/exit` 退出后再启动其他模式，避免同时加载两份模型。想直接用自动配置，可以运行 `./macflash run "$MODEL"`。

## 接入编程助手和聊天客户端

启动兼容 OpenAI 的本地 API，保持这个终端运行。

```bash
./macflash serve --profile eco --ctx 32768 --alias qwen4-35b-a3b "$MODEL"
```

看到 `model loaded` 后，**另开一个终端**，发一条消息试试。

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"请用一句话打个招呼。"}],"reasoning_effort":"off","max_tokens":64}'
```

| 客户端设置 | 填写内容 |
| --- | --- |
| API 地址（Base URL） | `http://127.0.0.1:8000/v1` |
| 模型名（Model ID） | `qwen4-35b-a3b` |
| API Key | 可以留空。客户端要求必填时用 `local` |

这个示例只监听本机，默认没有身份验证。在启动服务的终端按 **Ctrl+C** 停止。

**浏览器聊天**需要编译时包含 llama.cpp 的网页资源。可以在浏览器打开 `http://127.0.0.1:8000/`。如果首页返回 404，运行 `curl http://127.0.0.1:8000/health`，看到 `{"status":"ok"}` 就可以继续用 API。

## 内存和上下文怎么选

加载新模型前，MacFlash 会为 macOS 预留内存。24 GB 机型的预留量为 4 GiB。使用 SSD 专家缓存时，如果降到模型的最低缓存预算后仍放不下，启动器会拒绝这次加载。可释放内存后重试，或在单模型模式下缩短 `--ctx`。这些预算基于估算，系统仍可能使用交换空间。

默认的 `balanced` 配置会根据 GGUF 元数据、统一内存容量和 Metal 建议工作集大小，选择上下文长度、专家缓存和原生 MTP-3 推测解码设置。下表是使用上述两份权重生成的**配置方案**，其中只有 24 GB 机型做过实机性能测试。

| 统一内存 | 自动上下文 | 专家分配 | MTP-3 |
| --- | ---: | --- | :---: |
| 16 GB | 64K | 5 层专家常驻 + 3,648 MiB 缓存 | 关 |
| 24 GB | 256K | 8 层专家常驻 + 5,888 MiB 缓存 | 开 |
| 36 或 64 GB | 256K | 所有路由专家放在 GPU 上 | 开 |

在测试用的 24 GB Mac 上，去掉 `--profile eco --ctx 32768` 就会使用自动选择的 256K 方案。如果内存压力偏高，可以加 `--mtp off --batch 4096`。`run` 和 `serve` 的 MacFlash 参数要放在**模型路径之前**。

```bash
./macflash serve --dry-run --alias qwen4-35b-a3b "$MODEL"
./macflash plan --ram-gib 16 "$MODEL"
./macflash bench --mtp off -n 256 "$MODEL"
```

前两条命令分别预览服务配置和模拟 16 GB 机型，无需加载模型。第三条会加载模型测量生成速度，运行前请先关闭已启动的服务。

### 其他模型

目前实测的是 Qwen4-35B-A3B UD-IQ4_XS。配置工具也能读取其他 GGUF。Patch 11 已将跨层专家预取（含在线命中率自动门控）泛化到 40+ 种 MoE 架构；Patch 12 已将按层预填充（含 `phys_footprint` 内存余量门控）扩展到 `qwen4exp`、`qwen3moe`、`openai-moe`、`qwen35moe` 和 `deepseek2`。通过 `macflash up` 运行时会自动从 `/metrics` 在线学习各层常驻权重分数；也可以继续使用 `./macflash calibrate "$MODEL"` 做离线测量。[欢迎分享你在其他机型或模型上的结果](CONTRIBUTING.md)。

## 实测表现

测试机为 24 GB M4 Pro，模型为 Qwen4-35B-A3B UD-IQ4_XS，主模型 KV 缓存使用 Q4_0。下列测试的窗口都是 262,144 token。**实际输入**是每次送入模型的提示词长度。

| 场景 | 实际输入（token） | MTP-3 | 预填充（token/s） | 生成（token/s） | 进程峰值占用 |
| --- | ---: | :---: | ---: | ---: | ---: |
| 短文本补全 | 20 | 关 | 21.94 | 27.31 | 7.93 GiB |
| 代码检索，找回 2 个标记 | 26,252 | 关 | 357.91 | 24.58 | 9.30 GiB |
| 服务端首次请求 | 26,275 | 开 | 293.19 | 29.93 | 9.97 GiB |
| 窗口容量测试 | 257,710 | 关 | 301.07 | — | 9.83 GiB |

各项测试的提示词和批次设置不同。容量测试用了 14 分 16 秒完成预填充，没有内存溢出，也没有移动上下文窗口。模型在 8 个解码步后就结束了生成，未返回要求的 3 个标记。这次结果只能验证输入容量。

**弹性内存热缩（Patch 14）：** 系统内存吃紧时，MacFlash 会先按 CRF 热度将高频专家迁移到缓存头部、将内存前缀缓存溢写到 SSD，再通过 `madvise(MADV_FREE_REUSABLE)` 归还尾部物理页。24 GB M4 Pro 实测中，无需重启服务即可在 **98.77 ms** 内将进程 `phys_footprint` 从 **8,441.73 MiB** 压降到 **4,412.45 MiB**（释放 **3.93 GiB**），压力缓解后 **0.51 ms** 恢复，全程贪心输出 **100% 一致**。

**需要权衡的是 SSD 读取量。** 在 26K 和 257K 的两次补全测试中，MoE 模块分别直接读取了 20.45 GiB 和 64.73 GiB。进程物理占用、RSS 和 Metal 分配量的口径不同。系统 Swap 还受其他应用的影响。[测量方法和历史数据](docs/BENCHMARKS.md) · [专家缓存原理](docs/ARCHITECTURE.md)

## 参与开发

[启动程序](macflash)通过 `./macflash install` 编译推理引擎。`make` 编译的是独立 Metal 实验工具。参见[贡献指南](CONTRIBUTING.md)、[基准测试脚本](scripts/repro/)和 [MIT 许可证](LICENSE)。
