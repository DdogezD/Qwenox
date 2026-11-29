# Qwenox

![Strix Halo — Qwen3.8-Flash-Next](media/strix_banner_21x9_v2.png)

*中文：[README.md](README.md)*

> The [original upstream](https://github.com/IIIIIllllIIIIIlllll/Qwenox) announced that it would stop maintaining Qwenox. Development, pull requests and releases continue at [DdogezD/Qwenox](https://github.com/DdogezD/Qwenox).

Qwenox is a local inference engine for Qwen3.8-Flash-Next (177B MoE, `qwen4_exp`). It runs on Linux and Windows and targets AMD Strix Halo (Ryzen AI Max+ 395, `gfx1151`) and similar 128 GB unified-memory APUs.

It loads HGN and GGUF weights and supports speculative decoding and a shared paged KV cache. The service has a web console, an OpenAI-compatible API and the Anthropic Messages API, with streaming, tool calls and image input.

## Quick start

1. [Download the weights](docs/MODELS_EN.md#weights) and [set their paths in `service.conf`](docs/MODELS_EN.md#weight-paths). Start with hgn v2 if you do not already have weights. Release packages do not include them.
2. Start from the source or extracted release directory:
   - **Linux:** Run `bash start_hgn.sh` or `bash start_gguf.sh`, depending on the weight format. If building from source, run `bash build.sh` first. See [Linux setup](docs/QUICKSTART_EN.md#linux).
   - **Windows:** Double-click `start_win.exe`. Select the weights, save and start the service in the web launcher at `http://127.0.0.1:8729`. See [Windows setup](docs/QUICKSTART_EN.md#windows) for source builds and BIOS VRAM settings.
3. Once the service is ready, open the console at `http://127.0.0.1:8731/`. Use `http://127.0.0.1:8731/v1` as the OpenAI client base URL and `http://127.0.0.1:8731` for Anthropic clients. See [API usage](docs/QUICKSTART_EN.md#api).

## Documentation

### Setup and configuration

- [Quick start](docs/QUICKSTART_EN.md), [building and troubleshooting](docs/BUILD_EN.md), [terminal settings tool](docs/SETTINGS-TUI.md)
- [Model downloads and paths](docs/MODELS_EN.md), [GGUF loading](docs/GGUF.md), [HGN format](docs/HGN-FORMAT_EN.md) and [weight conversion](docs/CONVERT_EN.md)
- [Concurrent scheduling and caching](docs/CONCURRENCY.md), [YaRN 512K setup](docs/YARN-512K.md) and [results](docs/YARN-512K-RESULTS.md)
- [MTP](docs/MTP_EN.md), [n-gram drafting](docs/NGRAM_EN.md) and [control vectors](docs/CVEC.md)

### Measurements and diagnostics

- [Benchmarks and how to reproduce them](docs/BENCHMARK_EN.md): prefill, decode, `MOE_A4` and API concurrency on both platforms
- [KLD quality tests](docs/KLD.md) and [task-level evaluation (source repository)](https://github.com/DdogezD/Qwenox/blob/main/bench/README.md)
- [Windows port and VRAM measurements](docs/PORTING-WINDOWS_EN.md#vram), [power and temperature readings](docs/POWER_EN.md), [crash diagnostics](docs/CRASHDIAG.md)

## Acknowledgements

Thanks to the authors and contributors of halogen-flash-server, gufo, hipfire, llama.cpp and its Strix Halo branch, and to Cudecnik for sharing the control vector.
The [third-party inventory](docs/THIRD-PARTY.md) lists ported code, implementation references and files shipped in release packages.

## License

[AGPL-3.0](LICENSE)

Third-party code, runtimes and assets retain their own licenses. See [Qwen Community License 1.0](refusal/LICENSE) for the Qwen tokenizer shipped by CI and the Cudecnik control vector. The [third-party inventory](docs/THIRD-PARTY.md) lists the other notices and sources, including items still to check.
