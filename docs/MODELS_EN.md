# Model Weights

*中文版：[MODELS.md](MODELS.md)*

<a id="weights"></a>

## Supported Weights and Downloads

Qwenox loads the Qwen3.8-Flash-Next weights below. If you do not already have weights, start with hgn v2.

| Weights | Tested platforms | KLD (vs BF16, lower is better) | Main download / resident weights | When to use |
| --- | --- | --- | --- | --- |
| hgn v2 | Linux, Windows | 0.107 | ~111 GiB / 62.1 GiB | Recommended default on both platforms |
| GGUF UD-Q4_K_XL | Linux | 0.051 | 103.7 GiB base model / ~77 GiB | Lower KLD, slower decoding |
| GGUF UD-IQ4_XS | Windows (untested on Linux) | 0.100 | 87.2 GiB base model / 60.4 GiB (63.0 GiB with MTP) | Saves VRAM over v2 only without MTP |
| hgn w4b (v1) | Linux, Windows | 0.163 | ~118 GiB / 68.0 GiB | For existing copies; not recommended for new downloads |

- Resident weight figures exclude runtime overhead such as the KV cache. The PLE n-gram table stays on disk and is read on demand (47.7 GiB for hgn v2, 26.8 GiB for GGUF). The v2 base model includes its 8-bit MTP draft head. GGUF uses a separate draft head that adds to both download size and memory use.
- UD-Q4_K_XL uses 8-bit dense weights for attention, GDN, the shared expert and the output head, where hgn v2 uses 4-bit weights. This lowers KLD but means reading more dense weight data during decoding.
- UD-IQ4_XS uses IQ3_S for most routed-expert gate/up weights. Its quality is close to v2: top-1 agreement is 89.7% vs 88.8%, PPL is 3.44 vs 3.42, and KLD on the worst 0.1% of positions is 3.11 vs 2.91. In the October 13 Windows comparison, UD-IQ4_XS was about 12% slower at non-speculative decode and 6% slower on weighted prefill. In a separate concurrent coding test, aggregate throughput was about 15% lower. See the [GGUF measurements](GGUF.md) and [API concurrency results](BENCHMARK_EN.md#api-concurrency) for the test settings.
- KLD is measured on wikitext-2, 64 chunks × 512 tokens; see [KLD.md](KLD.md). Other Unsloth base-model quantizations (such as IQ1, IQ3_XXS, Q2, Q3, Q5 and Q6) are not supported.

Install the Hugging Face CLI with `pip install -U huggingface_hub`. Run the download commands from the root of the source checkout or extracted release package. Files go into `./models/`; choose one weight format.

### hgn v2

Source: [peonist-ai/halogen-qwen3.8-flash-next](https://huggingface.co/peonist-ai/halogen-qwen3.8-flash-next). The engine loads these files directly; no conversion is needed.

| File (under `models/`) | Size | Purpose |
| --- | --- | --- |
| `qwen38-flash-next-v2.hgn` | 62.1 GiB | Base model with a built-in 8-bit MTP draft head |
| `qwen38-flash-next-ngram.hgn` | 47.7 GiB | Required PLE n-gram table |
| `qwen38-flash-next-vision.hgn` | 0.84 GiB | Vision tower; omit for text-only serving |
| `tokenizer/tokenizer.json` | ~12 MiB | API tokenizer |

```bash
hf download peonist-ai/halogen-qwen3.8-flash-next \
  qwen38-flash-next-v2.hgn qwen38-flash-next-ngram.hgn tokenizer/tokenizer.json \
  --local-dir ./models
# Vision tower for image input; skip this command for text-only use
hf download peonist-ai/halogen-qwen3.8-flash-next \
  qwen38-flash-next-vision.hgn --local-dir ./models
```

v2 does not need `qwen38-flash-next-mtp.hgn`, w4b, overlay or ht43 files. For the source checkout's tools for converting upstream weights to legacy hgn, see [Model Conversion](CONVERT_EN.md).

### GGUF

Source: [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF). These are the same files llama.cpp uses. If you have the matching revision, you can link the files into `models/` instead of downloading them again.

The commands below pin the [older shard layout](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/efc50b7c3195a10eebd8d3e32f83b27b2aeb239d) that matches the measurements above. Upstream `main` later changed the shard and PLE layout, including moving UD-IQ4_XS from three shards to four. The newer layout has not been tested here; do not mix shards from different revisions.

| File (under `models/`) | Size | Purpose |
| --- | --- | --- |
| `UD-Q4_K_XL/…-00001-of-00004.gguf` through `…-00004-of-00004.gguf` | 103.7 GiB | Linux base model; all four shards are required |
| `UD-IQ4_XS/…-00001-of-00003.gguf` through `…-00003-of-00003.gguf` | 87.2 GiB | Windows base model; all three shards are required |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2.6 GiB | MTP draft head used in the Linux example |
| `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | 3.9 GiB | MTP draft head used in the Windows example |
| `MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` | 2.6 GiB | Alternative MTP head; Q5_0 HC-up tensors are converted to q8g32 on load |
| `mmproj-BF16.gguf` | 0.85 GiB | Vision tower; the Windows example uses the tested hgn vision tower instead |

Choose one base model and at most one MTP head. To use Q4_K_M, replace the draft head's `--include` option with `--include 'MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf'`. If you do not need MTP or the vision tower, skip that download and [leave its path empty](#weight-paths).

```bash
# Linux: UD-Q4_K_XL, with MTP and the vision tower
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision efc50b7c3195a10eebd8d3e32f83b27b2aeb239d --local-dir ./models \
  --include 'UD-Q4_K_XL/*.gguf' --include 'MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf' \
  --include 'mmproj-BF16.gguf'
```

```bash
# Windows: UD-IQ4_XS, with MTP
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision efc50b7c3195a10eebd8d3e32f83b27b2aeb239d --local-dir ./models \
  --include 'UD-IQ4_XS/*.gguf' --include 'MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf'
# Windows vision tower; skip for text-only use
hf download peonist-ai/halogen-qwen3.8-flash-next \
  qwen38-flash-next-vision.hgn --local-dir ./models
```

GGUF has an embedded tokenizer, but Unsloth does not ship a separate `tokenizer.json`. Download it from the [original model](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) so it works with every launch method. It is identical to the file in the hgn download, so you only need one copy. If your release package has `data/tokenizer/tokenizer.json`, you can point `TOKENIZER_DIR` to `./data/tokenizer` instead.

```bash
hf download Qwen/Qwen3.8-Flash-Next tokenizer.json --local-dir ./models/tokenizer
```

<a id="weight-paths"></a>

## Set Weight Paths in `service.conf`

Relative paths start at the source or release root, where `service.conf` lives. The two Linux scripts use the weight settings for their own format. On Windows, select v2, v1 or GGUF in the web launcher at `http://127.0.0.1:8729`; saving there writes back to the same file.

When editing the file, keep the `${KEY:-default}` form so a nonempty environment variable of the same name takes precedence. Optional paths use `${KEY-default}`, so an empty environment variable can override them too. `MODEL_DIR` defaults to `./models`. Changing it does not move hard-coded paths; check `TOKENIZER_DIR` and the weight paths when moving the files. `TOKENIZER_DIR` defaults to `./models/tokenizer` and only needs `tokenizer.json`.

### hgn v2

Keep the v2 base model and separate PLE table paths. Leave `OVERLAY_FILE` and `MTP_FILE` empty. The checked-in `service.conf` may still point to the old MTP sidecar; clear it for v2 script launches, or the script will check for that file. The web launcher clears `MTP_FILE` when saving v2 settings.

```bash
MODEL_FILE="${MODEL_FILE:-./models/qwen38-flash-next-v2.hgn}"
NGRAM_FILE="${NGRAM_FILE:-./models/qwen38-flash-next-ngram.hgn}"
OVERLAY_FILE="${OVERLAY_FILE-}"
MTP_FILE="${MTP_FILE-}"
VISION_FILE="${VISION_FILE-./models/qwen38-flash-next-vision.hgn}"
```

- For text-only serving, leave `VISION_FILE` empty, e.g. `VISION_FILE="${VISION_FILE-}"` in the file or `VISION_FILE=""` in the launch environment.
- For v1/w4b, set `MODEL_FILE` to the old base model and point `NGRAM_FILE` to the same file. `OVERLAY_FILE` can point to the old overlay or be left empty. `MTP_FILE` optionally selects the old 8-bit sidecar; leaving it empty uses the base model’s built-in 4-bit draft head.
- Clearing `MTP_FILE` does not turn off MTP for v1 or v2. Set `MTP=0` with the Linux scripts or Windows web launcher to disable MTP; see [Speculative Decoding](QUICKSTART_EN.md#speculative-decoding).

### GGUF

Set `GGUF_FILE` to the first shard. Keep the remaining shards in the same directory with their original names. The checked-in defaults assume a flat layout; the download commands above keep upstream subdirectories, so replace the corresponding settings with one of these examples.

```bash
# Linux: UD-Q4_K_XL
GGUF_FILE="${GGUF_FILE:-$MODEL_DIR/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}"
GGUF_MTP_FILE="${GGUF_MTP_FILE-$MODEL_DIR/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf}"
GGUF_VISION_FILE="${GGUF_VISION_FILE-$MODEL_DIR/mmproj-BF16.gguf}"
```

```bash
# Windows: UD-IQ4_XS
GGUF_FILE="${GGUF_FILE:-$MODEL_DIR/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf}"
GGUF_MTP_FILE="${GGUF_MTP_FILE-$MODEL_DIR/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf}"
GGUF_VISION_FILE="${GGUF_VISION_FILE-$MODEL_DIR/qwen38-flash-next-vision.hgn}"
```

Leave `GGUF_MTP_FILE` empty to disable MTP and leave `GGUF_VISION_FILE` empty for text-only serving. To use a separate PLE table, set `GGUF_PLE_FILE` with the Linux GGUF script or Windows web launcher; an empty value uses the table embedded in the shards. See [GGUF.md](GGUF.md) for loading and conversion rules.

Once the paths are set, see [Quick Start](QUICKSTART_EN.md) to launch the service. To measure bits per weight (bpw), run `python3 tools/bpw.py <weight-path>` from the source checkout. For GGUF, pass the first shard.
