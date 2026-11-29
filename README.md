# Qwenox

![Strix Halo — Qwen3.8-Flash-Next](media/strix_banner_21x9_v2.png)

*English: [README_EN.md](README_EN.md)*

> [原上游](https://github.com/IIIIIllllIIIIIlllll/Qwenox)已宣布停止维护。后续开发、PR 和发版在 [DdogezD/Qwenox](https://github.com/DdogezD/Qwenox) 进行。

Qwenox 是 Qwen3.8-Flash-Next（177B MoE，`qwen4_exp`）的本地推理引擎。它面向 AMD Strix Halo（Ryzen AI Max+ 395，`gfx1151`）这类 128 GB 统一内存的 APU，支持 Linux 和 Windows。

引擎可以加载 HGN 和 GGUF 权重，支持投机解码和共享分页 KV 缓存。服务提供网页控制台、OpenAI 兼容 API 和 Anthropic Messages API，支持流式输出、工具调用和图片输入。

## 快速开始

1. 按[模型权重](docs/MODELS.md#weights)下载文件，再[填写 `service.conf` 中的路径](docs/MODELS.md#weight-paths)。首次使用推荐 hgn v2。权重不随发行包分发。
2. 从项目或发行包根目录启动：
   - **Linux：**`bash start_hgn.sh` 或 `bash start_gguf.sh`，按权重格式二选一。从源码运行时先执行 `bash build.sh`。见 [Linux 上手说明](docs/QUICKSTART.md#linux)。
   - **Windows：**双击 `start_win.exe`，在 `http://127.0.0.1:8729` 的网页启动器选择权重、保存并启动。源码编译和 BIOS 显存设置见 [Windows 上手说明](docs/QUICKSTART.md#windows)。
3. 服务就绪后，在 `http://127.0.0.1:8731/` 打开控制台。OpenAI 客户端的 Base URL 是 `http://127.0.0.1:8731/v1`，Anthropic 客户端用 `http://127.0.0.1:8731`。见 [API 用法](docs/QUICKSTART.md#api)。

## 文档

### 使用与配置

- [快速上手](docs/QUICKSTART.md)、[编译与排错](docs/BUILD.md)、[终端设置工具](docs/SETTINGS-TUI.md)
- [模型下载与路径](docs/MODELS.md)、[GGUF 加载](docs/GGUF.md)、[HGN 格式](docs/HGN-FORMAT.md)与[权重转换](docs/CONVERT.md)
- [并发调度与缓存](docs/CONCURRENCY.md)、[YaRN 512K 配置](docs/YARN-512K.md)与[实测](docs/YARN-512K-RESULTS.md)
- [MTP](docs/MTP.md)、[n-gram 起草](docs/NGRAM.md)和[控制向量](docs/CVEC.md)

### 实测与诊断

- [性能实测与复测命令](docs/BENCHMARK.md)：两端的 prefill、decode、`MOE_A4` 和 API 并发数据
- [KLD 精度测试](docs/KLD.md)与[任务级评测（源码仓库）](https://github.com/DdogezD/Qwenox/blob/main/bench/README.md)
- [Windows 移植与显存实测](docs/PORTING-WINDOWS.md#vram)、[功耗与温度读数](docs/POWER.md)、[崩溃诊断](docs/CRASHDIAG.md)

## 致谢

感谢 halogen-flash-server、gufo、hipfire、llama.cpp 及其 Strix Halo 分支的作者和贡献者，也感谢 Cudecnik 分享控制向量。
移植的代码、参考实现和随包分发的文件见[第三方清单](docs/THIRD-PARTY.md)。

## 许可证

[AGPL-3.0](LICENSE)

第三方代码、运行库和资产各有自己的许可。CI 发行包里的 Qwen 词表和 Cudecnik 控制向量见 [Qwen Community License 1.0](refusal/LICENSE)。其他许可、来源和还没查清的项目都列在[第三方清单](docs/THIRD-PARTY.md)里。
