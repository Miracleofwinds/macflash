# MacFlash · 在 Apple Silicon 上运行 Qwen4

[English](README.md) · [快速上手](#快速上手) · [性能数据](docs/BENCHMARKS.md) · [技术原理](docs/ARCHITECTURE.md) · [构建状态](https://github.com/Miracleofwinds/macflash/actions/workflows/ci.yml)

**在 24 GB 内存的 Mac 上本地运行千问 Qwen4-35B-A3B。** 实测的 GGUF 模型文件约有 32 GB。MacFlash 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)，从 SSD 按需加载混合专家模型（MoE）的权重。常用专家留在 Metal 缓存里，其余专家用到时再从硬盘读取。你可以在终端聊天，也可以通过兼容 OpenAI 的 API 接入编程助手。

在 **24 GB M4 Pro** 上，处理 26,252 token 的代码输入时，预填充速度约为 **358 token/s**，关闭推测解码时生成速度为 **24.6 token/s**，进程峰值占用 **9.30 GiB**。另一次容量测试在 256K 窗口内处理了 **257,710 token** 的输入。[查看实测数据和限制](#实测表现)

## 快速上手

需要 Apple Silicon Mac、macOS 14 或更高版本、Xcode 命令行工具、Python 3 和 CMake。建议使用本地高速 SSD。示例中的模型权重约占 **32 GB 磁盘空间**，编译还需要额外空间。启动程序只用 Python 标准库。

### 1. 编译 Metal 推理引擎

如果缺少 Xcode 命令行工具，运行 `xcode-select --install`。用 Homebrew 管理软件的用户可以运行 `brew install cmake` 安装 CMake。

```bash
git clone --depth 1 https://github.com/Miracleofwinds/macflash.git
cd macflash
./macflash doctor
./macflash install --jobs 4
```

首次执行 `doctor` 时，看到 `NOT BUILT` 属于正常现象。安装程序会拉取[指定版本的 llama.cpp](https://github.com/ggml-org/llama.cpp/commit/fdbe493884ea993bd5caf510827fc8acf5d29b3c)，应用 [MacFlash 补丁](patches/macflash-llama-cpp.patch)并编译。模型权重需要单独下载。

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
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"请用一句话打个招呼。"}],"reasoning_effort":"off","max_tokens":64}'
```

| 客户端设置 | 填写内容 |
| --- | --- |
| API 地址（Base URL） | `http://127.0.0.1:8080/v1` |
| 模型名（Model ID） | `qwen4-35b-a3b` |
| API Key | 可以留空。客户端要求必填时用 `local` |

这个示例只监听本机，默认没有身份验证。在启动服务的终端按 **Ctrl+C** 停止。

**浏览器聊天**需要编译时包含 llama.cpp 的网页资源。可以在浏览器打开 `http://127.0.0.1:8080/`。如果首页返回 404，运行 `curl http://127.0.0.1:8080/health`，看到 `{"status":"ok"}` 就可以继续用 API。

## 内存和上下文怎么选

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

目前实测的是 Qwen4-35B-A3B UD-IQ4_XS。配置工具也能读取其他 GGUF，按层预填充和跨层专家预取目前针对 `qwen4exp`。使用其他 MoE 模型时，可通过 `./macflash calibrate "$MODEL"` 测量哪些层适合常驻。[欢迎分享你在其他机型或模型上的结果](CONTRIBUTING.md)。

## 实测表现

测试机为 24 GB M4 Pro，模型为 Qwen4-35B-A3B UD-IQ4_XS，主模型 KV 缓存使用 Q4_0。下列测试的窗口都是 262,144 token。**实际输入**是每次送入模型的提示词长度。

| 场景 | 实际输入（token） | MTP-3 | 预填充（token/s） | 生成（token/s） | 进程峰值占用 |
| --- | ---: | :---: | ---: | ---: | ---: |
| 短文本补全 | 20 | 关 | 21.94 | 27.31 | 7.93 GiB |
| 代码检索，找回 2 个标记 | 26,252 | 关 | 357.91 | 24.58 | 9.30 GiB |
| 服务端首次请求 | 26,275 | 开 | 293.19 | 29.93 | 9.97 GiB |
| 窗口容量测试 | 257,710 | 关 | 301.07 | — | 9.83 GiB |

各项测试的提示词和批次设置不同。容量测试用了 14 分 16 秒完成预填充，没有内存溢出，也没有移动上下文窗口。模型在 8 个解码步后就结束了生成，未返回要求的 3 个标记。这次结果只能验证输入容量。

**需要权衡的是 SSD 读取量。** 在 26K 和 257K 的两次补全测试中，MoE 模块分别直接读取了 20.45 GiB 和 64.73 GiB。进程物理占用、RSS 和 Metal 分配量的口径不同。系统 Swap 还受其他应用的影响。[测量方法和历史数据](docs/BENCHMARKS.md) · [专家缓存原理](docs/ARCHITECTURE.md)

## 参与开发

[启动程序](macflash)通过 `./macflash install` 编译推理引擎。`make` 编译的是独立 Metal 实验工具。参见[贡献指南](CONTRIBUTING.md)、[基准测试脚本](scripts/repro/)和 [MIT 许可证](LICENSE)。
