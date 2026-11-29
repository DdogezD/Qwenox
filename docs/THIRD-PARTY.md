# 第三方来源、发行内容与许可 / Third-party sources, distribution and licenses

Qwenox 使用 [AGPL-3.0](../LICENSE)。第三方代码、运行库和资产仍按各自的许可和声明处理。下文分别列出纳入了哪些代码、参考了哪些实现，以及发行包实际带了哪些文件。标为「待核」的项目尚未确认授权。

Qwenox is licensed under [AGPL-3.0](../LICENSE). Third-party code, runtimes and assets keep their own terms and notices. The sections below show what Qwenox incorporates, what it uses as a reference and what ships in the release archives. If an entry is marked “unverified”, permission has not been confirmed.

- [纳入的代码和数据 / Incorporated code and data](#incorporated)
- [实现参考 / Implementation references](#references)
- [发行包内容 / Binary distribution](#distribution)
- [模型与其他资产 / Models and other assets](#assets)
- [发行前待核项 / Open release checks](#open-checks)

<a id="incorporated"></a>
## 纳入的代码和数据 / Incorporated code and data

源码路径按仓库根目录计；未特别注明时，移植部分不是整库链接。 / Paths are relative to the source repository. A port does not imply linking or bundling the entire upstream library.

| 项目 / Component | 复用范围 / Use in Qwenox | 来源与许可 / Source and notice |
| --- | --- | --- |
| nlohmann/json 3.12.0 | `third_party/nlohmann/json.hpp` 是原样头文件，编入 API、tokenizer 工具和设置程序。 / Unmodified single header compiled into the API, tokenizer tools and settings programs. | [v3.12.0](https://github.com/nlohmann/json/tree/55f93686c01528224f448c19128836e7df245f72), [MIT](third-party-licenses/nlohmann-json-MIT.txt). See the embedded notices below. |
| miniz 2.2.0 | `third_party/miniz/` 的 C 对象编入双平台 API，为请求归档和诊断包生成 ZIP。`miniz_export.h` 是本地 shim。 / C objects linked into both APIs for request and diagnostic ZIP archives. `miniz_export.h` is local. | [2.2.0](https://github.com/richgel999/miniz/tree/cb97387d20909c0a4728972fd0f19bfacd083c42), [MIT](third-party-licenses/miniz-MIT.txt), [ZIP 源文件声明 / ZIP source notice](third-party-licenses/miniz-zip-notice.txt), [miniz.c 尾部声明 / miniz.c end notice](third-party-licenses/miniz-Unlicense.txt). |
| stb_image 2.30 | `src/api/vendor/stb_image.h` 原样纳入；编入 Windows API 解码 PNG/JPEG。 / Unmodified header compiled into the Windows API for PNG/JPEG decoding. | [013ac3b](https://github.com/nothings/stb/blob/013ac3beddff3dbffafd5177e7972067cd2b5083/stb_image.h), [MIT 或公有领域声明 / MIT or public-domain alternative](third-party-licenses/stb_image.txt). |
| llama.cpp / ggml | `src/gguf_iq*_grid.h` 的 IQ2/IQ3 码表和符号表编入引擎；`tools/gguf_dequant_ref_check.cpp` 复制了部分参考反量化函数；`src/gpu/parts/48_kld.inc` 移植 `tools/perplexity` 的 KLD/`_logits_` 路径。 / IQ2/IQ3 tables and sign table in the engine, copied dequantization functions in a reference test, and a port of KLD/`_logits_` handling from `tools/perplexity`. | [85c5522](https://github.com/ggml-org/llama.cpp/tree/85c55223caf0a2ad0d1d88e5a73ab3fe36107867) 已对照 IQ2/IQ3 和反量化；KLD 的确切移植版本及散布的 IQ4 值表来源仍待核。 / Matched IQ2/IQ3 and reference dequantization; exact KLD revision and provenance of embedded IQ4 value tables remain to be confirmed. [MIT](third-party-licenses/ggml-MIT.txt). |
| Piotr Wilkin 的 llama.cpp `strix-halo` | `src/gpu/parts/22_kernels_prefill.inc` 的 QSA union 适配自 `qsa.cu` 的 `qsa3_rows/merge/attn`，调整了布局，不是直接链接 CUDA 库。 / QSA union ports the `qsa3_rows/merge/attn` kernels with layout changes; no CUDA library is linked for this port. | [首次加入 / introduction `df8ad5b`](https://github.com/pwilkin/llama.cpp/commit/df8ad5b10a03099b7b257af903697b7e80e06f5d), [匹配的实现 / matching implementation `d67d588`](https://github.com/pwilkin/llama.cpp/blob/d67d58836b4987fa9dbc03b3d87c95eae6ceaddf/ggml/src/ggml-cuda/qsa.cu#L20-L394), [MIT](third-party-licenses/ggml-MIT.txt). 原移植时的 checkout 不明。 / Original porting checkout not known. |
| gufo | `src/gpu/parts/26_kernels_moe_gguf.inc` 移植 `RoutedF16GEMMKernel`，适配路由和张量布局。 / Port of `RoutedF16GEMMKernel` adapted to Qwenox routing and layouts. | [匹配的实现 / matching implementation `4aa8501`](https://github.com/gufo-org/gufo/blob/4aa850145dec71fbe36efd24e9ab963684f8f206/src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp#L3634-L4167), [Gufo contributors, MIT](third-party-licenses/gufo-MIT.txt). |
| Unicode UCD 15.1.0 | `tools/gen_unicode_tables.py` 从 Python `unicodedata` 等生成分类、空白和规范化表，`src/api/unicode_tables.inc` 编入 tokenizer。 / Classification, whitespace and normalization data generated from Python `unicodedata` and Unicode properties; compiled into the tokenizer. | [UCD 15.1.0](https://www.unicode.org/Public/15.1.0/ucd/ReadMe.txt), [同期数据仓库许可 / corresponding data-repository license](third-party-licenses/unicode-15.1.0.txt). |
| Qwen 聊天模板 / Qwen chat template | `src/api/chat_template.{h,cpp}` 是模型 Jinja 模板的 C++ 移植，含后续工具调用等改动；API 编译这个移植，不随包复制 Jinja 文件。 / C++ port of the model template with subsequent tool-call and related changes; the API compiles the port, not the original Jinja file. | [Qwen 3.8 官方模板对照版 / matching official template `de4b8e4`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/chat_template.jinja) 仓库使用 [Qwen Community License 1.0](../refusal/LICENSE)。[froggeric v22.5 对照版 / comparison](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates/blob/4ea21db90694e60d002500dae85ebff26e4b23ad/README.md) 署名 Frédéric Guigand 等、自述 Apache-2.0；这并不能为官方 3.8 基底确认 Apache-2.0。 / The Qwen repository uses its community license; froggeric credits Frédéric Guigand and others and states Apache-2.0, which does not establish Apache-2.0 for the official 3.8 base. Exact porting revisions and applicable terms for the combined port are open. |
| Qwen / Transformers 视觉路径 / vision paths | `src/gpu/vit.cpp`、`src/gpu/parts/31_vision.inc` 的位置/RoPE 实现注明复刻 `vision_utils`；`src/api/vision.cpp` 参考 Qwen2-VL 预处理并实现 Pillow 兼容缩放。 / The position/RoPE code cites a reproduction of `vision_utils`; API preprocessing follows Qwen2-VL and implements Pillow-compatible resizing. | [Transformers 5.16.1](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd), [Apache-2.0](third-party-licenses/transformers-Apache-2.0.txt)；视觉片段的原始文件和版本仍需单独定位。 / Exact source files and revisions for the vision ports remain open. |
| halogen 0.20.7 标定数据 / calibration data | `src/gpu/parts/40_model.inc` 明确记载默认 MTP 表来自对 `flash_serve` 的逆向，并记载了观察到的门控公式。表编入引擎，不只是互操作说明。 / Engine embeds MTP defaults recovered from `flash_serve`, with the observed gate formula documented in code. | [调查记录 / Investigation](SPEC-INVESTIGATION-20261109.md)；精确镜像 digest、数据来源条款和分发权待核。 / Exact image digest, data terms and redistribution basis are unverified. |
| gufo-npu / XRT | `src/gpu/parts/29_npu.inc` 和 `attic/npu-offload/` 保留可选路径及移植记录。自供 `.xclbin` / 指令可被编入特制引擎，不属于标准 CI 包。 / Optional port and archived work; custom builds may embed user-supplied `.xclbin` and instructions. Standard CI does not provide those inputs. | 见仓库 `attic/npu-offload/README.md`；源码、XRT 和设备载荷须分别核对。 / See the attic README; source, XRT and device payload terms need separate review. |

### nlohmann/json 内嵌声明 / Embedded notices

- **Hedley v15** — Copyright (c) 2016–2021 Evan Nemerson. [上游 CC0-1.0 / Upstream CC0-1.0](third-party-licenses/hedley-CC0-1.0.txt); JSON 单头保留其自己的 MIT SPDX 注记。 / The amalgamated JSON header also carries its own MIT SPDX tag for the incorporated block.
- **Abseil** — `absl/utility/utility.h` at [10cb35e](https://github.com/abseil/abseil-cpp/blob/10cb35e459f5ecca5b2ff107635da0bfa41011b4/absl/utility/utility.h), Copyright 2017 The Abseil Authors; JSON's adapted block says 2018. [Apache-2.0](third-party-licenses/abseil-Apache-2.0.txt). 存于源码单头的旧 C++ 回退路径，不是 C++17 产物中的独立库。 / A legacy C++ fallback in the source header, not a separate library in the C++17 build.
- **Grisu2** — Copyright (c) 2009 Florian Loitsch. JSON [保留修改说明和 MIT 声明 / retains its modification and MIT notice](https://github.com/nlohmann/json/blob/55f93686c01528224f448c19128836e7df245f72/include/nlohmann/detail/conversions/to_chars.hpp#L6-L43); see the [MIT terms](third-party-licenses/nlohmann-json-MIT.txt).
- **UTF-8 DFA** — [Björn Hoehrmann, MIT](third-party-licenses/hoehrmann-utf8-dfa-MIT.txt). [作者发布页 / Author's original notice](https://bjoern.hoehrmann.de/utf-8/decoder/dfa/).
- **range-v3** — `priority_tag` / `static_const` 来源见单头注释；[Eric Niebler, Boost Software License 1.0](third-party-licenses/range-v3-BSL-1.0.txt)（[对照版本 / reference revision](https://github.com/ericniebler/range-v3/blob/a81477931a8aa2ad025c6bda0609f38e09e4d7ec/include/range/v3/utility/static_const.hpp)，不代表确切纳入版本 / not the exact incorporation revision）。

<a id="references"></a>
## 实现参考 / Implementation references

这些条目是对应部分的参考，不表示整个上游项目随包分发。 / These entries describe specific references; they do not imply redistribution of the upstream project.

| 来源 / Reference | 范围 / Scope |
| --- | --- |
| [halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server) | [HGN 容器互操作 / HGN container interoperability](HGN-FORMAT.md)、v2 量化布局和性能对照；另有上表的逆向标定数据。未见 halogen 服务二进制或其 GPU kernel 对象复制进标准发行包。 / v2 quantization layout and performance comparisons, plus the calibration data listed above. No halogen server binary or GPU kernel object was found in the standard packages. |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | [ngram 起草 / drafting](NGRAM.md)、两级 prompt 缓存、采样惩罚及 GGUF 互操作；与上表实际纳入的代码另计。 / Two-level prompt cache, sampling penalties and GGUF interoperability, separate from the incorporated code above. |
| [gufo](https://github.com/gufo-org/gufo) / [hipfire](https://github.com/warpfront/hipfire) | Gufo 的 GGUF 张量变换、LUT 流水线、门控融合等（[GUFO-GAP](GUFO-GAP.md)）；hipfire 的 IU4 和 packed epilogue 思路，`MOE_A4` 按 HGN v2 i4r 重实现。 / Gufo tensor transformations, LUT pipeline and gate fusion; hipfire's IU4 and packed epilogue approach, reimplemented for HGN v2 i4r. |
| [Cudila/llama.cpp](https://github.com/Cudila/llama.cpp) | `cvec-hooks` 的 project/add 语义和层映射；与 Cudecnik 的 GGUF 资产分开。 / Project/add semantics and layer mapping, separate from Cudecnik's GGUF asset. |
| Transformers、Jinja2、Python、Pillow | 模型前向、BPE、模板渲染、字面量/JSON 或图像处理的对照；不是整库随包。部分 Python 工具需用户另装 NumPy、tokenizers 等。 / Behavior references for model forward passes, BPE, template rendering, literals/JSON or image processing; not libraries bundled wholesale. Some Python tools require separate installations such as NumPy or tokenizers. |
| 其他 / Other | DFlash2 (`upstream/model.py@07ebd93d`，见 `41_dflash2.inc`)、SGLang 的 `MambaRadixCache`、vLLM 的 KV 容量语义、YaRN、Easy-GPU-Tools 的 Windows 功耗路径。DFlash2 模型另取；OpenAI/Anthropic 是协议兼容，不表示嵌入 SDK。 / DFlash2, SGLang cache, vLLM KV capacity semantics, YaRN and the Easy-GPU-Tools power-reading reference. DFlash2 weights are obtained separately; OpenAI/Anthropic compatibility does not imply bundled SDKs. |

<a id="distribution"></a>
## 发行包内容 / Binary distribution

当前怎么打包，以 `release_win.sh`、`build_win.sh`、`build.sh` 和 `.github/workflows/build.yml` 为准。下文列出的实包来自原上游 [v0.1.5-preview-perf](https://github.com/IIIIIllllIIIIIlllll/Qwenox/releases/tag/v0.1.5-preview-perf)（`b86924101be21160d5d4f9b4026862a52cceb1c2`）。两个归档都用发布页的 `SHA256SUMS` 校验过。这些包不是 `DdogezD/Qwenox` 构建的，后续发行包仍要单独检查。

The scripts and workflow above define how packages are built today. The files listed below were checked in the original upstream release at `b869241`; both archives matched the published `SHA256SUMS`. They weren't built from this fork, so check future packages separately.

| 平台 / Platform | 当前组包规则 / Current assembly | 历史归档 SHA-256 / Historical archive SHA-256 |
| --- | --- | --- |
| Windows ZIP | 7 个 Qwenox EXE：`start_win.exe`、`launcher_settings.exe`、`settings_win.exe`、`qwenox-settings.exe` 和 `build/` 下的引擎、API、bench；默认可含 PDB。复制固定 DLL 清单和架构专用 kernel DB。 / Seven Qwenox EXEs for startup, launch/settings, engine, API and bench; PDBs may be included by default. Copies a DLL allowlist and architecture-specific kernel DBs. | `c690c2f6d3a7a984b73e584515393f5ee1795190d5eacd474a1d1e0f63a40c34` |
| Linux tar.gz | `build.sh --bundle` 仅暂存库及 DB；CI 组装归档，带引擎、API、bench、设置程序、启动脚本及 `build/` 中的部分测试/生成器。用 `ldd` 收集非基础系统的依赖闭包，不是固定 `.so` 清单。 / `--bundle` stages libraries and DBs; CI assembles the archive, including the engine, API, bench, settings, launch scripts and some tests/generators. Non-base dependencies are gathered from `ldd`, not a fixed `.so` list. | `de1c52dbad2cb133f321b55066deb540cd70f81094b677677a3fa76799b10821` |

### Windows 动态库与静链 / Windows runtime and static linking

- **AMD TheRock：** `amdhip64_7.dll`、`amd_comgr.dll`、`libhipblaslt.dll`、`rocblas.dll`、`origami.dll`、`rocm_kpack.dll`；六个均在历史 ZIP 中。`build/{rocblas,hipblaslt}/library/gfx1151/` 另带 kernel DB，不是模型权重。两平台 CI 固定 TheRock 10.0.0 gfx1151，手工构建仍取决于本机 TheRock。 / These six DLLs and architecture-specific kernel DBs were present. CI pins TheRock 10.0.0 gfx1151; manual builds depend on the local SDK.
- **Microsoft CRT：** `msvcp140.dll`、`vcruntime140.dll`、`vcruntime140_1.dll`（历史包均为 `14.52.37029.0`）。当前构建可从 `System32` 暂存同名文件，不能据此确认该副本可再分发。 / A same-named copy from `System32` is not proof of redistributability. See [Microsoft REDIST list](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution#visual-c-runtime-files) and [app-local instructions](https://learn.microsoft.com/en-us/cpp/windows/walkthrough-deploying-a-visual-cpp-application-to-an-application-local-folder?view=msvc-170).
- **libwebp 1.6.0：** Windows API 静链官方 `webpdecoder`，不是 WebP DLL；源码包 SHA-256 `e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564`。`COPYING`、`PATENTS`、`AUTHORS` 和 `SOURCE.txt` 均随包置于 `build/third-party-licenses/libwebp/`；源码构建后生成同一路径。PNG/JPEG 由编入的 stb_image 解码。 / The Windows API statically links the official decoder and ships those four notices; stb_image handles PNG/JPEG. [Official source archive](https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz).

### Linux 动态依赖 / Linux shared objects

历史 tar.gz 的 `build/lib/` 里有下列 24 个 ELF，共享库文件名与 `DT_SONAME` 一致。 / The historical archive contained these 24 ELF shared objects under `build/lib/`, with matching `DT_SONAME` names.

```text
libLLVM.so.23.0git               libamd_comgr.so.3
libamdhip64.so.7                 libclang-cpp.so.23.0git
libhipblaslt.so.1                libhsa-runtime64.so.1
libjpeg.so.8                     liborigami.so.1
libpng16.so.16                   librocblas.so.5
librocm_kpack.so.0               librocm_sysdeps_bz2.so
librocm_sysdeps_drm.so.2          librocm_sysdeps_drm_amdgpu.so.1
librocm_sysdeps_elf.so.1          librocm_sysdeps_liblzma.so.5
librocm_sysdeps_numa.so.1         librocm_sysdeps_z.so.1
librocm_sysdeps_zstd.so.1         librocprofiler-register.so.0
librocroller.so.1                libroctx64.so.4
libwebp.so.7                     libz.so.1
```

`build/lib/{rocblas,hipblaslt}/library/gfx1151/` 另有 DB。glibc、`libgcc_s` 和 `libstdc++` 不随包；历史实包扫描所得最高版本化符号是 `GLIBC_2.34`、`GLIBCXX_3.4.30` 和 `CXXABI_1.3.13`，不是运行验收。Linux 的 `libwebp.so.7` 不能用 Windows 静链版本的 notice 证明来源。

The gfx1151 DBs are separate payloads. glibc, `libgcc_s` and `libstdc++` are not bundled. The highest versioned symbols found were `GLIBC_2.34`, `GLIBCXX_3.4.30` and `CXXABI_1.3.13`; this was not a runtime test. The Windows decoder notice does not identify Linux's `libwebp.so.7` build.

### 已确认的 AMD 组件文本 / Verified AMD component texts

[TheRock 10.0 官方入口 / official release](https://github.com/ROCm/TheRock/releases/tag/therock-10.0) · [AMD 构建清单所在运行 / AMD manifest build](https://github.com/ROCm/rockrel/actions/runs/32424980240)。以下是该线组件的已核上游文本，不是整个安装包或运行库闭包的许可总表。 / These are verified upstream component texts, not a blanket notice for the SDK or the entire dependency closure.

| 组件 / Component | 文本 / Notice | 上游固定来源 / Pinned source |
| --- | --- | --- |
| rocBLAS | [License](third-party-licenses/rocm-rocblas.txt) | [rocm-libraries `8d1ae90`](https://github.com/ROCm/rocm-libraries/blob/8d1ae90eff7d022f26019ec55b2ec6a7674b3112/projects/rocblas/LICENSE.md) |
| hipBLASLt / Origami | [License](third-party-licenses/rocm-hipblaslt-origami.txt) | [hipBLASLt](https://github.com/ROCm/rocm-libraries/blob/8d1ae90eff7d022f26019ec55b2ec6a7674b3112/projects/hipblaslt/LICENSE.md) / [Origami](https://github.com/ROCm/rocm-libraries/blob/8d1ae90eff7d022f26019ec55b2ec6a7674b3112/shared/origami/LICENSE.md), identical texts |
| COMGR | [License](third-party-licenses/rocm-comgr.txt) | [ROCm LLVM `8f497e0`](https://github.com/ROCm/llvm-project/blob/8f497e0992fb7513f7f78a6f6b6f1056c375e961/amd/comgr/LICENSE.txt) |
| KPack | [MIT source license](third-party-licenses/rocm-kpack-MIT.txt) | [rocm-systems `6b0e43f`](https://github.com/ROCm/rocm-systems/blob/6b0e43f341195e203754e08f850e437ff2fc09f9/shared/kpack/LICENSE) |

<a id="assets"></a>
## 模型与其他资产 / Models and other assets

| 资产 / Asset | 当前发行规则与来源 / Current packaging and provenance |
| --- | --- |
| `data/tokenizer/tokenizer.json` | 不入 Git；双端 CI 下载 [Qwen/Qwen3.8-Flash-Next@812d96e](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa)，SHA-256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`；官方资产见 [Qwen Community License 1.0](../refusal/LICENSE)。手工 Windows 可使用自供词表，须分别核对来源与许可。 / Not tracked in Git. Both CI builds fetch the pinned file. A manually supplied Windows tokenizer must be checked separately. |
| `refusal/qwen38-flash-next-refusal.gguf` | 双端随包，一份 483,520 字节原样副本，`project` 和 `add` 共用。Qwen 基模 → Unsloth 标定权重 → [Cudecnik 控制向量 `1886570`](https://huggingface.co/Cudecnik/Qwen3.8-Flash-Next-refusal-projection/tree/1886570b24da230aa04c67e657b78caa72be8b5b)；SHA-256 `ef0724c5b79297e481017be85769832bc26eb220c984ecba2b0e1b0c8426312b`，与两份上游 LFS 对象相同。模型卡指向 [Qwen Community License 1.0](../refusal/LICENSE)；其 MIT 声明只指补丁。 / One byte-identical copy in both packages for both modes. The model card points to Qwen's community license; its MIT statement concerns the patches only. |
| `data/qsa-oracle/` | Windows 复制 7 份 `.tokens`；Linux 另带 oracle JSON、性能/健康样本和日志。已见部分 prompt 含 Qwen Team 署名报告文本；原文版本和最长 token 流的完整来源、适用条款未核。 / Windows copies seven token streams; Linux also packages oracle JSON, performance/health samples and logs. Some prompts contain report text credited to Qwen Team; original revision and full provenance/terms for the longest streams are unverified. |
| `media/` 与内嵌美术 / Embedded artwork | 两端随包复制 `media/`；网页图片及若干图标编入程序。记录能确认部分裁剪/转换关系，不能证明原画作者或授权。 / Both packages copy `media/`; certain web images and icons are embedded. Some transformations are traceable, but original authorship or rights remain unverified. |
| 推理权重 / Inference weights | 标准包 `models/` 只有说明。主模型、PLE、独立 MTP/DFlash2 草稿头和视觉塔由用户另取，包括 peonist-ai 的 HGN、Unsloth 的 GGUF/mmproj；能被 llama.cpp 加载不表示 llama.cpp 发布或许可这些模型。 / Standard packages ship only instructions under `models/`. Operators separately obtain the model, PLE, draft heads and vision weights from their publishers; llama.cpp compatibility does not establish model ownership or terms. |

<a id="open-checks"></a>
## 发行前待核项 / Open release checks

- 对照最终包里的文件，逐项确认 AMD/LLVM、kernel DB、Linux 图像库及其依赖的发布来源、版本、许可证、NOTICE 和对应源码。ROCgdb 的 `NOTICES.txt`、单个 ROCm 组件的许可、Windows libwebp 的声明都不能代替整套依赖的许可文件。Windows CRT 也要确认可再分发的来源，否则就换一种方式提供。 / Check the exact releases, licenses, notices and corresponding source for the AMD/LLVM files, kernel DBs, Linux image libraries and their dependencies in the final packages. No single SDK component or Windows libwebp notice covers all of them. Confirm that the Windows CRT comes from a source that permits redistribution, or provide it another way.
- 查清 halogen 表、Qwen 模板各部分、oracle、界面素材和可选 NPU 载荷的来源和条款。查不清的继续标为「待核」，不能按项目的 AGPL 推定这些资产的许可。 / Check the sources and terms for the halogen tables, each part of the Qwen template, oracle data, artwork and any optional NPU payload. Keep unresolved items marked “unverified”; don't assume they fall under the project's AGPL.
- 核对最终归档、源码提交和 `BUILD-INFO.txt` 是否一致，并确认公开分发时怎么提供对应源码及声明。历史发行包有根 `LICENSE`，Windows 包另有 libwebp 声明；两包均未找到 ROCm、Linux 图像库或 MSVC 的独立许可文件。 / Check that the final archives, source commit and `BUILD-INFO.txt` agree, and verify how the release provides corresponding source and notices. The historical packages included the root `LICENSE`, and the Windows package also included libwebp notices. Neither package contained standalone ROCm, Linux image-library or MSVC license files.
