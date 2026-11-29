# Performance Benchmark

[中文](BENCHMARK.md) · [Offline benchmark tool](#build) · [Measured performance](#measured-performance) · [4-bit prefill](#moe-a4) · [API concurrency](#api-concurrency)

`qwenox-bench` is the standalone command-line benchmark for this engine. It
does not start the HTTP service and it does not accept model paths on the
command line. This keeps a result tied to the model configuration in
`service.conf` instead of to a temporary shell command.

## Build

Check out the source and run the build commands from the repository root.

Linux (the default build also produces the engine and API artifacts):

```bash
bash build.sh
```

The executable is `build/qwenox-bench`.

Windows (the default build also produces the engine, API, and launcher artifacts):

```bash
bash build_win.sh
```

The executable is `build/qwenox-bench.exe`.

The `bench` target remains available when only the benchmark needs to be
rebuilt.

Opening the executable without arguments exits immediately. Run the benchmark
explicitly with `run`:

```bash
build/qwenox-bench run       # Linux
build/qwenox-bench.exe run   # Windows
```

Other arguments are rejected; edit `service.conf` or use the documented
environment overrides instead.

## What it measures

1. **Model loading** — selects one format only. By default it uses the
   configured HGN model when `MODEL_FILE` exists, otherwise the configured
   GGUF shard. Set `QWENOX_BENCH_FORMAT=hgn` or `QWENOX_BENCH_FORMAT=gguf` to make
   the choice explicit. HGN overlays and MTP weights, or the GGUF MTP sidecar,
   are loaded exactly from `service.conf`. The test stops on file, mapping,
   HIP, arena, graph, or allocation failures.
2. **Prefill** — benchmarks every `data/qsa-oracle/*.tokens` file. Each file
   is measured from a reset state after a non-measured engine warm-up. The
   report includes one row per prompt and a weighted average over all prompts.
3. **Increment prefill (KV continuation)** — establishes a deep base context
   once from the largest token file (32768 tokens by default, not timed), then
   times chained incremental prefill calls (101/301/501/1001/2501 tokens by
   default) so the depth grows like an agent-style conversation. Disable with
   `BENCH_INCREMENT=0`.
4. **TG / MTP decode** — loads the tokenizer configured by `TOKENIZER_DIR` and
   runs three fixed English workloads: Python code generation, creative
   writing, and common-sense question answering. Each row reports decode
   tokens/second and the weighted MTP draft acceptance rate. The benchmark
   uses greedy MTP with the configured `MTP_GAMMA`; `MTP_GAMMA=0` uses the
   stable benchmark default of gamma 4.

All benchmark-generated messages are in English. The existing engine may
still print its own diagnostic lines while kernels are being initialized.

## Optional environment overrides

These do not change which model files are selected:

| Variable | Default | Meaning |
| --- | ---: | --- |
| `QWENOX_BENCH_FORMAT` | auto | `hgn` or `gguf` |
| `BENCH_PREFILL_REPEATS` | `2` | Samples per prefill prompt |
| `BENCH_INCREMENT` | `1` | Run the increment prefill stage (`0` disables) |
| `BENCH_INCREMENT_REPEATS` | `2` | Ladder repetitions in the increment stage |
| `BENCH_INCREMENT_BASE` | `32768` | Base context depth for the increment stage |
| `BENCH_INCREMENT_SIZES` | `101,301,501,1001,2501` | Comma-separated increment batch sizes |
| `BENCH_DECODE_REPEATS` | `2` | Samples per decode workload |
| `BENCH_DECODE_TOKENS` | `128` | Generated tokens per decode sample |
| `PREFILL_CHUNK` | `0` | Prefill chunk size; `0` uses the platform default |

The benchmark reads paths relative to the project root containing
`service.conf`, so it can be launched from the project root or from the
`build` directory.

<a id="measured-performance"></a>

## Historical measured performance

These are upstream measurements from 2026 on a **GMK EVO-X2 (AMD Ryzen AI Max+ 395, Strix Halo / gfx1151)** with 122 GiB RAM. They cover offline prefill, single-stream decode and related metrics, not [API concurrency throughput](#api-concurrency). The tests used `MOE_A4=3` and `PREFILL_CHUNK=16384`; by default A4 is off and `PREFILL_CHUNK=0` selects the platform's chunk size.

### Linux

ROCm 10.1, production configuration. The prefill test configuration used `MOE_A4=3` and `PREFILL_CHUNK=16384`; older comparisons are dated in the table. ROCm 7.14 and 10.1 gave the same measured performance on Linux.

| Metric | hgn v2 |
| --- | --- |
| Prefill (2K) | ~1610–1651 tok/s (measured 10-18) |
| Prefill (8K) | 1902.7 tok/s (measured 10-18) |
| Prefill (16K) | over 2000 tok/s (peak, measured 11-28) |
| Prefill (32K) | 1938.5 tok/s (measured 10-18) |
| Prefill (64K) | 1936.4 tok/s (measured 10-18) |
| Prefill (128K) | 1840.8 tok/s (measured 10-18) |
| Prefill weighted average | 1874.5 tok/s (7 files, 2 samples each, measured 10-18) |
| Prefill (256K context) | ~1590 tok/s native, ~1580 tok/s with YaRN factor 2 (~0.5% overhead, measured 10-07) |
| Decode (speculative, greedy, γ=4) | ~51 tok/s at 8K, ~50 tok/s at 64K (real text, 10-07) |
| Decode (no speculation) | 43 tok/s at short context, decreasing with context length (measured 11-28) |
| Average power draw | ~120 W |
| Peak (instantaneous) power draw | ~130 W (for a few seconds, then back to ~120 W) |

The 2000+ tok/s at 16K is a peak for one prompt length, not the offline `qwenox-bench` weighted average of 1874.5 tok/s across files. See also [YaRN long contexts](YARN-512K.md) and [power and temperature readings](POWER.md) ([English power notes](POWER_EN.md)).

### Windows

Same machine, with 96 GiB of GPU memory set in the BIOS. The hgn v2 prefill measurements on 11-25 used the production configuration with `MOE_A4=3` and `PREFILL_CHUNK=16384`; other dates are marked in the table.

| Metric | hgn v2 | GGUF UD-IQ4_XS + MTP |
| --- | --- | --- |
| Prefill (2K) | 1705.1 tok/s | — |
| Prefill (8K) | 1963.5 tok/s | — |
| Prefill (16K) | over 2000 tok/s (peak, measured 11-28) | — |
| Prefill (32K) | 1964.5 tok/s | ~1440 tok/s (10-13) |
| Decode (speculative, 2K prompt) | 58.5 tok/s (10-13) | 46.8 tok/s (10-13) |
| Decode (no speculation) | 43 tok/s (short context, decreasing with context length, 11-28) | 27.7 tok/s (10-13) |
| Cold start (whole weight file read into VRAM) | ~35 s | ~50–60 s |

The 11-25 changes fixed four long-standing Windows prefill bottlenecks:

1. `FILE_FLAG_NO_BUFFERING` was purging the standby page cache for the PLE file.
2. Lazy loading of the BLAS kernel database stalled the first request under `NOWARMUP`.
3. The offline benchmark's `quiet` setting accidentally disabled two-in-flight PLE prefetching.
4. Kernel overhead from one `ReadFile` call per 160-byte PLE row capped warm-cache reads at ~250K rows/s. Switching to a file mapping and `memcpy` sped up warm-cache reads by about two orders of magnitude.

After the fixes, Windows prefill matched or slightly exceeded Linux. The old Windows numbers for 32K were ~1200–1600 tok/s, falling to 500–1000 tok/s on cache-cold text. See [the GGUF measurements](GGUF.md) for more on the comparison.

The speculative decode figures use real-text prompts. Speed depends heavily on repetition: code and templates have higher draft hit rates and can exceed 60 tok/s with the same configuration. Sampling (adaptive γ) is slightly slower than greedy.

<a id="moe-a4"></a>

## 4-bit prefill speedup (MOE_A4)

`MOE_A4` is optional and off by default. With hgn v2, it quantizes routed experts' input activations to int4 (one scale per 128 elements) during prefill. Expert GEMMs use INT4 WMMA (`v_wmma_i32_16x16x16_iu4`, twice the F16 WMMA rate on gfx1151). Set `MOE_A4=3` in `service.conf` or tick “4-bit prefill speedup” on the V2 weights page of the Windows settings panel. It is a bit mask: `1` quantizes gate/up only, `2` down only, and `3` both. GGUF and w4b weights ignore it.

It affects prefill input processed more than 16 tokens at a time: prompts, new messages in a multi-turn chat, and tool-call results. Generated tokens go through decode; MTP verify and concurrent batching also bypass this path. The computation used for generation itself is unchanged. The trade-off is lower input precision, which matters more for longer inputs and tasks that depend on reading them accurately.

| Metric | Off | `=1` | `=2` | `=3` |
| --- | --- | --- | --- | --- |
| 64K prefill (Windows, tok/s) | 1609 | 1719 | 1615 | 1752 (+8.9%) |
| KLD vs BF16 | 0.1075 | 0.1280 | 0.1226 | 0.1427 |

All validation runs used hgn v2 on Windows:

- **KLD**: wikitext-2, 64 chunks × 512, using the same method as the [KLD tests](KLD.md). Every position is scored through prefill, so A4 error affects all scored tokens. This measures the loss of input precision, not of generation quality.
- **Correctness**: with A4 off, output matched the pre-A4 engine token for token. With `=3`, two long multi-chunk prompts ran concurrently with short requests cutting in mid-chunk; their greedy output matched the same requests run alone, token for token (`tools/a4_verify_win.sh`).
- **Long-context retrieval**: `bench/codeneedle` shuffled source excerpts from this project into 16K / 32K / 64K haystacks and asked 144 questions with unique answers: which file reads an environment variable, its default value, which file defines a function, or a constant's value. Off and `=3` both scored 99.3% with greedy decoding. The outputs for 143 questions were byte-identical, and no answer flipped from right to wrong or vice versa. The log probability of the same answer changed by no more than 0.01 on average, with no increase at longer lengths. Haystack prefill rose from 1580 to 1726 tok/s.

The validation scripts require a source checkout and are not in the binary package. Run them from the checkout root in Git Bash with the service stopped. For the correctness check, point `BIN_OLD` at a pre-A4 engine:

```bash
BIN_OLD=/path/to/old-engine.exe bash tools/a4_verify_win.sh
bash bench/codeneedle/ab_win.sh
```

See [bench/README.md in the source repository](https://github.com/DdogezD/Qwenox/blob/main/bench/README.md) for the retrieval methodology and run options. That file is not shipped in the binary package.

Test limits:

- The retrieval baseline was near the ceiling. The test can rule out an obvious regression, but cannot detect a small loss.
- No inputs longer than 64K were tested, and no questions required combining information from several places in the input.
- No end-to-end tasks such as code generation or tool calling were tested. The hipfire author compared both settings on their model using HumanEval, GSM8K and MMLU-Pro and found differences within noise. That is not a measurement on this project.

Turn it on for heavy long-input workloads where time to first token matters. Leave it off when precision matters or when unsure.

<a id="api-concurrency"></a>

## API concurrency

### Same coding prompts

On October 13, 2026, both models ran the same coding prompts on gfx1151 Windows with greedy decoding, MTP on and 2 × 1200 tokens per request. The figures are total throughput across requests in tok/s, not per-request rates. See the [GGUF measurements](GGUF.md) for the full test settings.

| Weights | 1 request | 4 requests | 8 requests |
| --- | --- | --- | --- |
| hgn v2 | 55.3 | 83.2 | 97.0 |
| GGUF UD-IQ4_XS | 47.0 | 70.7 | 82.4 |

### Different workloads

These are Qwenox API measurements over HTTP, not offline `qwenox-bench` results. The runs were on 2026-10-23 on gfx1151 Windows, using greedy, MTP on and prompt cache off. All requests started together and streamed output. Total throughput covers the window when all requests were active; it is not the sum of per-request speeds.

| Workload | Concurrent requests | MTP acceptance | Per-request steady rate | Total throughput |
| --- | --- | --- | --- | --- |
| Synthetic text (256 prompt / 512 output) | 2 | 47.4% | 30.0 tok/s | 58.4 tok/s |
| HTML code (Tetris + Breakout, full generation) | 2 | 77–83% | 43.5 tok/s | 83.5 tok/s |
| Creative writing (eight ~800-character stories) | 8 | 49.1% | 10.7 tok/s | 85.9 tok/s |
| HTML code (eight pages, 1024-token cap each) | 8 | 69.4% | 13.7 tok/s | 109.7 tok/s |

- Total throughput rises with concurrency, but with diminishing returns. The two code runs went from 83.5 tok/s at 2 requests to 109.7 tok/s at 8 (about 1.3×), while per-request speed fell from 43.5 to 13.7 tok/s. Eight slots suit throughput-oriented background work; 2–4 are a better fit for interactive use.
- Concurrent requests share the cost of reading weights, and higher MTP acceptance advances more tokens per verify round. At 8 requests, creative writing reached 85.9 tok/s at 49.1% acceptance, while HTML code reached 109.7 tok/s at 69.4%.
- With 8 requests arriving together, time to first token (TTFT) rose roughly linearly from 0.34 s to 2.47 s, about 300 ms per additional request. Prefill was time-sliced, not run 8-way in parallel. Mean per-request inter-token latency (ITL) rose from about 22–24 ms on 2-way code to 62–97 ms, with a standard deviation of 82–145 ms, making the output less smooth.
- Token counts came from server `usage`; acceptance came from the chain drafter in `/reqstat` (accepted/proposed). Two-way creative writing at 43–50% acceptance reached about 57 tok/s over the overlap window and 28.5 tok/s per request, consistent with the synthetic run.

The 97.0 tok/s in the same-prompt comparison and the 109.7 tok/s on HTML pages come from different runs. The prompts, output lengths and acceptance rates differ, so subtracting the figures does not measure a performance gain. See [CONCURRENCY.md](CONCURRENCY.md) for configuration, scheduling and verification.
