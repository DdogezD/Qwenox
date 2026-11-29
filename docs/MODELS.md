# 模型权重

*English: [MODELS_EN.md](MODELS_EN.md)*

<a id="weights"></a>

## 支持的权重与下载

Qwenox 加载 Qwen3.8-Flash-Next 的以下权重。没有现成权重时，优先选 hgn v2。

| 权重 | 已验证的平台 | KLD（相对 BF16，越低越好） | 主要下载体积 / 权重常驻内存 | 怎么选 |
| --- | --- | --- | --- | --- |
| hgn v2 | Linux、Windows | 0.107 | 约 111 GiB / 62.1 GiB | 默认选择，两端都推荐 |
| GGUF UD-Q4_K_XL | Linux | 0.051 | 103.7 GiB 主模型 / 约 77 GiB | KLD 更低，解码较慢 |
| GGUF UD-IQ4_XS | Windows（Linux 未实测） | 0.100 | 87.2 GiB 主模型 / 60.4 GiB（带 MTP 为 63.0 GiB） | 只在不用 MTP 时比 v2 省显存 |
| hgn w4b（v1） | Linux、Windows | 0.163 | 约 118 GiB / 68.0 GiB | 兼容已有权重，不建议新下载 |

- 常驻内存只算权重，不算 KV 缓存等运行开销。PLE n-gram 表留在磁盘按需读（hgn v2 为 47.7 GiB，GGUF 为 26.8 GiB）。v2 的 8-bit MTP 草稿头已计入主体；GGUF 的 MTP 草稿头要另下、另算内存。
- UD-Q4_K_XL 的注意力、GDN、共享专家和输出头等 dense 权重是 8-bit，hgn v2 是 4-bit。前者 KLD 更低，但解码时读取的 dense 权重更多。
- UD-IQ4_XS 的路由专家 gate/up 多为 IQ3_S。它与 v2 的精度接近：top-1 一致率为 89.7% 对 88.8%，PPL 为 3.44 对 3.42，最差 0.1% 位置的 KLD 为 3.11 对 2.91。10-13 的 Windows 对照中，UD-IQ4_XS 不投机的 decode 慢约 12%，加权 prefill 慢约 6%；另一次并发代码测试中，合计吞吐低约 15%。具体条件见 [GGUF 实测](GGUF.md)和 [API 并发实测](BENCHMARK.md#api-concurrency)。
- KLD 用 wikitext-2 的 64 段 × 512 token 测量，见 [KLD.md](KLD.md)。Unsloth 的其他主模型量化档位（如 IQ1、IQ3_XXS、Q2、Q3、Q5、Q6）未适配。

先安装 Hugging Face CLI：`pip install -U huggingface_hub`。在源码或解压后的发行包根目录执行下载命令，文件放到 `./models/`。选一种权重即可。

### hgn v2

来源：[peonist-ai/halogen-qwen3.8-flash-next](https://huggingface.co/peonist-ai/halogen-qwen3.8-flash-next)。引擎直接加载这份权重，不需要转换。

| 文件（相对 `models/`） | 大小 | 用途 |
| --- | --- | --- |
| `qwen38-flash-next-v2.hgn` | 62.1 GiB | 主模型，内嵌 8-bit MTP 草稿头 |
| `qwen38-flash-next-ngram.hgn` | 47.7 GiB | PLE n-gram 表，必需 |
| `qwen38-flash-next-vision.hgn` | 0.84 GiB | 视觉塔，纯文本可省略 |
| `tokenizer/tokenizer.json` | 约 12 MiB | API 词表 |

```bash
hf download peonist-ai/halogen-qwen3.8-flash-next \
  qwen38-flash-next-v2.hgn qwen38-flash-next-ngram.hgn tokenizer/tokenizer.json \
  --local-dir ./models
# 需要图片输入时才下载视觉塔
hf download peonist-ai/halogen-qwen3.8-flash-next \
  qwen38-flash-next-vision.hgn --local-dir ./models
```

v2 不用下载 `qwen38-flash-next-mtp.hgn`、w4b、overlay 或 ht43 文件。用源码转换旧版 hgn 权重，见[权重转换](CONVERT.md)。

### GGUF

来源：[unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)。与 llama.cpp 用的是同一份文件，已有对应版本可链接到 `models/`，不必重复下载。

下面固定到[旧分片布局的版本](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/efc50b7c3195a10eebd8d3e32f83b27b2aeb239d)，与上表的实测布局一致。上游 `main` 后来改了分片和 PLE 布局，UD-IQ4_XS 也由 3 片变成 4 片；新版未实测，不要混用不同版本的分片。

| 文件（相对 `models/`） | 大小 | 用途 |
| --- | --- | --- |
| `UD-Q4_K_XL/…-00001-of-00004.gguf` 至 `…-00004-of-00004.gguf` | 103.7 GiB | Linux 主模型，4 片都要 |
| `UD-IQ4_XS/…-00001-of-00003.gguf` 至 `…-00003-of-00003.gguf` | 87.2 GiB | Windows 主模型，3 片都要 |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2.6 GiB | MTP 草稿头，Linux 示例使用 |
| `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | 3.9 GiB | MTP 草稿头，Windows 示例使用 |
| `MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` | 2.6 GiB | 另一种 MTP 草稿头；Q5_0 HC-up 加载时转为 q8g32 |
| `mmproj-BF16.gguf` | 0.85 GiB | 视觉塔；Windows 示例用已实测的 hgn 视觉塔 |

任选一组主模型命令。三个 MTP 草稿头最多选一个；改用 Q4_K_M 时，把命令里草稿头的 `--include` 改成 `--include 'MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf'`。不用 MTP 或视觉塔时，跳过对应的下载，并在[配置](#weight-paths)中把路径留空。

```bash
# Linux：UD-Q4_K_XL，含 MTP 和视觉塔
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision efc50b7c3195a10eebd8d3e32f83b27b2aeb239d --local-dir ./models \
  --include 'UD-Q4_K_XL/*.gguf' --include 'MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf' \
  --include 'mmproj-BF16.gguf'
```

```bash
# Windows：UD-IQ4_XS，含 MTP
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision efc50b7c3195a10eebd8d3e32f83b27b2aeb239d --local-dir ./models \
  --include 'UD-IQ4_XS/*.gguf' --include 'MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf'
# Windows 的视觉塔，纯文本可跳过
hf download peonist-ai/halogen-qwen3.8-flash-next \
  qwen38-flash-next-vision.hgn --local-dir ./models
```

GGUF 内嵌词表，但 Unsloth 仓库不单独提供 `tokenizer.json`。为了让各启动方式都能找到词表，建议下载[原模型](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)的这份文件。它与 hgn 下载命令取到的文件相同，不必下载两遍。发行包里如果已有 `data/tokenizer/tokenizer.json`，可直接把 `TOKENIZER_DIR` 指向 `./data/tokenizer`。

```bash
hf download Qwen/Qwen3.8-Flash-Next tokenizer.json --local-dir ./models/tokenizer
```

<a id="weight-paths"></a>

## 在 `service.conf` 中填写路径

相对路径从 `service.conf` 所在的项目或发行包根目录算起。Linux 两个启动脚本各用对应格式的权重配置；Windows 可在 `http://127.0.0.1:8729` 的网页启动器选 v2、v1 或 GGUF，保存时写回同一份配置。

手改配置时保留 `${变量:-默认值}` 写法，让同名非空环境变量优先；可留空的文件项用 `${变量-默认值}`，空环境变量也能覆盖。`MODEL_DIR` 默认是 `./models`。只改 `MODEL_DIR` 不会改掉写死的路径；迁移目录时也要检查 `TOKENIZER_DIR` 和对应权重路径。`TOKENIZER_DIR` 默认 `./models/tokenizer`，只需 `tokenizer.json`。

### hgn v2

保留 v2 主体和独立 PLE 表路径，把 `OVERLAY_FILE` 和 `MTP_FILE` 留空。仓库的 `service.conf` 可能仍填着旧 `MTP_FILE` 路径；用脚本启动 v2 时要清空它，否则脚本会检查这个文件。网页启动器保存 v2 时会自动清空 `MTP_FILE`。

```bash
MODEL_FILE="${MODEL_FILE:-./models/qwen38-flash-next-v2.hgn}"
NGRAM_FILE="${NGRAM_FILE:-./models/qwen38-flash-next-ngram.hgn}"
OVERLAY_FILE="${OVERLAY_FILE-}"
MTP_FILE="${MTP_FILE-}"
VISION_FILE="${VISION_FILE-./models/qwen38-flash-next-vision.hgn}"
```

- 纯文本：把 `VISION_FILE` 留空，例如用 `VISION_FILE="${VISION_FILE-}"`，或启动时传 `VISION_FILE=""`。
- v1/w4b：`MODEL_FILE` 用原主模型，`NGRAM_FILE` 指向同一个文件。`OVERLAY_FILE` 可以指向旧 overlay，也可留空。`MTP_FILE` 选填旧的 8-bit sidecar；留空时使用基座内置的 4-bit 草稿头。
- 对 v1 和 v2，清空 `MTP_FILE` 都不等于关闭 MTP。Linux 脚本和 Windows 网页启动器可设 `MTP=0` 关闭，见[投机解码](QUICKSTART.md#speculative-decoding)。

### GGUF

把 `GGUF_FILE` 指向第 1 个分片，其他分片保留原文件名并放在同一目录。仓库默认是平铺路径，按上面的下载命令会保留上游子目录，请用以下一组替换相应配置。

```bash
# Linux：UD-Q4_K_XL
GGUF_FILE="${GGUF_FILE:-$MODEL_DIR/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}"
GGUF_MTP_FILE="${GGUF_MTP_FILE-$MODEL_DIR/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf}"
GGUF_VISION_FILE="${GGUF_VISION_FILE-$MODEL_DIR/mmproj-BF16.gguf}"
```

```bash
# Windows：UD-IQ4_XS
GGUF_FILE="${GGUF_FILE:-$MODEL_DIR/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf}"
GGUF_MTP_FILE="${GGUF_MTP_FILE-$MODEL_DIR/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf}"
GGUF_VISION_FILE="${GGUF_VISION_FILE-$MODEL_DIR/qwen38-flash-next-vision.hgn}"
```

不用 MTP 就把 `GGUF_MTP_FILE` 留空；纯文本则把 `GGUF_VISION_FILE` 留空。需要换独立 PLE 表时，Linux GGUF 脚本和 Windows 网页启动方式可设 `GGUF_PLE_FILE`，留空用分片自带的表。加载和转换规则见 [GGUF.md](GGUF.md)。

路径配好后按[快速上手](QUICKSTART.md)启动。要统计每权重位数（bpw），可在源码目录运行 `python3 tools/bpw.py <权重路径>`；GGUF 传首分片。
