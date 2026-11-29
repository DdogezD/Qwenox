# Quick Start

*中文版：[QUICKSTART.md](QUICKSTART.md)*

[Download the weights](MODELS_EN.md#weights), then [set the paths in `service.conf`](MODELS_EN.md#weight-paths). Run the commands from the source checkout or extracted release root. Skip compilation if you have a prebuilt release.

<a id="linux"></a>

## Linux

The target GPU is `gfx1151`. Building from source requires ROCm (HIP 7.x or newer); see the [build environment](#build-environment) for dependencies. With the checked-in settings, the Linux launch scripts require at least 110 GiB of available memory and a working systemd user session.

```bash
bash build.sh        # source only: build engine, API, benchmark and settings tools
bash start_hgn.sh    # start with hgn weights
bash start_gguf.sh   # or start with GGUF weights; run only one launch command
```

The scripts load the engine first and start the API once it is ready. They run in the foreground. Ctrl+C stops the API and engine from that launch; over SSH, use tmux if you want to disconnect. The old `start.sh` only tells you which script to use.

If startup fails, check `engine.log` and `api.log` under `logs/<date-time>-<PID>/`. The Linux scripts check files, ports and memory. If files are missing, they report them together and exit with code 1. For example:

```text
错误：start_gguf.sh（GGUF 权重）缺少以下文件：
  分片 3/4：./models/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf
```

`tools/run_capped.sh` caps engine memory at 110 GiB by default. The scripts refuse to launch if a service or launch task from the same project is already running. Loading stops after 360 seconds, or after 60 seconds with no progress in logs, engine I/O or GPU GTT allocation. Exit only cleans up the processes from that launch.

```bash
bash start_hgn.sh --check    # check without starting
bash start_gguf.sh --check   # same check for GGUF
bash build.sh engine        # source only: build the engine only
bash build.sh api           # source only: build the API only
bash build.sh test          # source only: build and run kernel unit tests without loading a model
bash build.sh settings      # source only: build the terminal settings tool only
```

Use `start_hgn.sh` for `.hgn` and `start_gguf.sh` for `.gguf`. Override settings for a single launch with environment variables, for example to start a text-only service:

```bash
MTP_FILE="" VISION_FILE="" bash start_hgn.sh   # hgn v2
GGUF_VISION_FILE="" bash start_gguf.sh
```

To change `service.conf` without editing it by hand, run `./qwenox-settings`. Page 6 switches between English and Chinese. See the [terminal settings guide](SETTINGS-TUI.md) for keys and checks, and the [build guide](BUILD_EN.md) for build troubleshooting.

<a id="windows"></a>

## Windows

On a gfx1151 machine, the release package needs only the AMD graphics driver, not ROCm, Git or TheRock. The recommended BIOS allocation is 96 GiB of GPU memory; the context you can run depends on available VRAM and your settings.

1. Double-click `start_win.exe` in the root and open the web launcher at [http://127.0.0.1:8729](http://127.0.0.1:8729). If the browser does not open automatically, enter the address yourself or double-click the tray icon. No model or API is running yet.
2. In the launcher, select the weights, check the paths, save the settings and click **Start**. The API port defaults to `8731`, not `8729`. Once ready, use the [API and console](#api). The internal engine port defaults to `8730`.

The tray menu can also start and stop the service, copy the API URL and open the `logs/` directory. The launcher listens on all interfaces by default and has no authentication. For local-only use, set `LAUNCHER_HOST` to `127.0.0.1` in `service.conf` and restart the launcher.

Building from source needs Git for Windows (Git Bash) and the TheRock Windows package. The default path is `C:\therock-dist-windows-gfx1151-10.1.0`; override it with `THEROCK`. Run `bash build_win.sh` in Git Bash or double-click `build_win.bat`. See the [build guide](BUILD_EN.md) and [Windows porting notes](PORTING-WINDOWS_EN.md).

For foreground operation in Git Bash, run `bash start_win.sh`; use `bash start_win.sh --check` to check without starting. This script starts the service directly without the web launcher. To edit only `service.conf` without starting the service, run `qwenox-settings.exe` in Windows Terminal, PowerShell or CMD. To move to another machine, use the complete release package or keep the root launcher executables, `service.conf`, the entire `build/` directory and the configured weights and tokenizer together.

## Common Settings

Settings live in `service.conf`; environment variables of the same name take precedence. Restart the service after editing. Changes to the launcher listen address or port require a launcher restart.

| Setting | Checked-in default | Meaning |
| --- | --- | --- |
| `MAX_CONTEXT` | `262144` | Combined input and output limit for one request |
| `KV_POOL_TOKENS` | `1048576` | KV pool shared by concurrent requests; `0` means the same as `MAX_CONTEXT` |
| `PARALLEL` | `4` | Simultaneous requests, from 1 to 8 |
| `PREFILL_CHUNK` | `0` | Maximum tokens per prefill chunk; `0` uses 16384 on Linux or 8192 on Windows. On Linux `CONC_PREFILL_CHUNK` can lower this for concurrent serving |
| `ROPE_FACTOR` | `1` | Native 256K, no YaRN; for 512K, set `2` and use `MAX_CONTEXT=524288` |
| `MOE_A4` | `0` | hgn v2 4-bit prefill speedup; `0` is off, `3` enables gate/up and down |

YaRN changes positional encoding for the entire instance and slightly changes the output distribution even for short text (KLD 0.023 vs native). Enable it only if a single request needs more than 256K; see [YaRN 512K](YARN-512K.md).

<a id="speculative-decoding"></a>

## Speculative Decoding

With the checked-in settings, the Linux scripts and Windows web launcher use MTP alone (`MTP=1`, `NGRAM=0`). Set `NGRAM=1` to allow chain drafting (n-gram first, MTP as fallback), or `MTP=0` to disable MTP. These switches do not affect loading the PLE n-gram table. The Windows `start_win.sh` script does not apply these two switches; use engine environment variables to choose the drafter there.

`QWENOX_DRAFTER=mtp` selects MTP alone, `=chain` selects chain, and `=serial` selects serial decoding. `=ngram` uses n-gram only for greedy requests; sampled requests use MTP, or serial decoding if MTP is unavailable. When launched directly with this variable unset, the engine defaults to chain. The HTTP API does not offer per-request drafter selection; it ignores `drafter` in the request body.

`MTP_GAMMA` defaults to `0` (automatic): greedy uses 4, and sampling uses a confidence gate to plan draft length. Values from `1` to `8` set the draft length limit. For example, `MTP_GAMMA=1 bash start_hgn.sh` (or `start_gguf.sh`) caps the draft length at 1. Restart the service after changing it; no rebuild is needed. See [MTP_EN.md](MTP_EN.md).

<a id="api"></a>

## API and Console

| Use | Default local address |
| --- | --- |
| Web console | `http://127.0.0.1:8731/` |
| OpenAI-compatible client base URL | `http://127.0.0.1:8731/v1` |
| Anthropic client base URL | `http://127.0.0.1:8731` |

OpenAI-compatible endpoints include `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` and `POST /v1/responses`. Generation endpoints support streaming. Anthropic requests go to `/v1/messages`; do not include that path in the client base URL. For remote clients, replace `127.0.0.1` with the server's address.

The API listens on `0.0.0.0:8731` by default and is accessible from the LAN. For local-only access, set `API_HOST="127.0.0.1"`.

The internal engine defaults to `127.0.0.1:8730` and does not accept remote connections. Configure its IPv4 listen address with `ENGINE_HOST` and port with `ENGINE_PORT`. Normally, expose only the API. Set `ENGINE_HOST` to a local interface IP or `0.0.0.0` only if you need direct remote engine access, and restrict network access yourself. When running the engine directly, use `--serve --host 127.0.0.1 --port 8730`; omitting `--host` also binds only to loopback.

Query live memory accounting with `curl http://127.0.0.1:8731/memory`. It reports HIP device allocations, expert weights backed by `mmap + hipHostRegister`, pinned host memory and process RSS separately. `gpu_accessible_committed_bytes` is the engine-accounted total, excluding unregistered, reclaimable file-mmap page cache.

### Repeat penalties (llama.cpp semantics)

Chat, completions, responses and Anthropic Messages requests accept `repeat_last_n`
(integer, default 64) and `repeat_penalty` (finite number, default 1.0, must be > 0).
If only one is present, the other uses its default. Both are also available as server
overrides.

llama.cpp penalties mode is selected only when the request body **explicitly contains**
at least one of these fields; injection by an override counts too. Repeat, presence and
frequency penalties then share one window containing the **prompt plus accepted generated
tokens**. With neither repeat field present, existing `presence_penalty` /
`frequency_penalty` behavior is unchanged.

- `repeat_last_n=0` disables the request's entire penalties path (including
  presence/frequency); `-1` uses the request's full history. Other valid values are
  `1..2147483647`.
- Explicit `repeat_penalty=1.0` is neutral but still selects the shared-window mode.
- Sampled decoding uses dense correction. Explicit repeat also works with greedy decoding
  (`temperature=0`): the engine falls back to serial decoding when needed, and the API does
  not reject it for being greedy. An explicit repeat request to an older engine without the
  capability returns 502; legacy requests without repeat fields are unaffected.

### Console and server-side overrides

The console shows health and memory accounting and lets you set sampling and thinking parameters. The chat test streams from `/v1/chat/completions` and displays reasoning separately.

The override table accepts `enable_thinking`, `preserve_thinking`, `preserve_reasoning`, `auto_disable_thinking_with_tools`, `reasoning_effort`, `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_last_n`, `repeat_penalty` and `max_tokens`. Each field has three modes:

- Follow the client: leave the field out of the table.
- Default: fill in the value only if the client left it out.
- Force: replace the client's value. For `max_tokens`, the forced value is a cap. If an override changes `temperature` to `0`, it removes `logprobs` from the request.

Overrides apply before parsing to `/v1/chat/completions`, `/v1/responses` and `/v1/completions`. On `/v1/responses`, `reasoning_effort` sets `reasoning.effort`, and `max_tokens` can cap `max_output_tokens`. Thinking fields do not apply to `/v1/completions`. Anthropic `/v1/messages` uses the same overrides after translation to a chat request.

`X-Qwenox-Overrides` lists the fields changed, including on streaming responses. `/health` reports the active table as `server_overrides`. `GET /admin/overrides` reads the table; `POST /admin/overrides` replaces it, and `{}` clears it. For example:

```bash
curl -X POST http://127.0.0.1:8731/admin/overrides -H 'Content-Type: application/json' \
  -d '{"enable_thinking":{"mode":"force","value":true},
       "reasoning_effort":{"mode":"default","value":"medium"},
       "temperature":{"mode":"force","value":0.6}}'
```

The table is saved to `data/api-overrides.json` relative to the launch directory and reloaded on startup. `qwenox-api --overrides FILE` changes the path; `--overrides ''` keeps the table in memory only. By default, anyone who can access the API can edit the table. Set `QWENOX_API_ADMIN_KEY` in the API environment to require `X-Admin-Key` or `Authorization: Bearer <key>` on POST. The console then shows a key field. On a Linux source checkout, `bash tools/api_override_verify.sh` tests overrides on ports 8732/8733; stop the production service first.

### Custom web pages (no rebuild)

The console and visualization pages are embedded into the API at build time. The
files are in `src/api/static/` in the source checkout: `index.html`, `dashboard.html`,
`app.js`, `skin-cassette.css`, `skin-punch.css`, `skin-constructivist.css`, `skin-aero.css`,
`aero-landscape.svg`, `skin-faded.css`, `qwen-faded.png`, `viz-live.html`,
`viz-model.html`, `favicon.ico`, `apple-touch-icon.png`. When
`web/` in the project root (the directory holding `service.conf`) contains a file
with the same name, the API serves that file instead. It is read on every request,
so an edit takes effect on browser refresh, with no rebuild or restart.

1. Create `web/`, copy the file you want to change from `src/api/static/` into it, and edit it.
   Only the file names above are recognized; other files are not served.
2. Refresh the browser. The response header `X-Qwenox-Static: disk` means the file on disk was used.
3. To go back to the built-in version, delete the file from `web/`.

`web/` is git-ignored, so `git pull` never conflicts with your edits. The trade-off:
after an upgrade, old files in `web/` still replace the new built-in pages, and new
features may be missing or broken on those pages. When `web/` exists, the API startup
log lists the overridden files (`qwenox-api: web: ...`); after upgrading, merge them
with the new `src/api/static/` or delete them.

`WEB_DIR` in `service.conf` selects another directory (relative paths are based on
the project root). For development, `WEB_DIR=src/api/static` makes source edits live.

### Anthropic Messages API

Besides the OpenAI endpoints, the API serves the Anthropic protocol:
`POST /v1/messages` and `POST /v1/messages/count_tokens`. Point Anthropic
clients such as Claude Code at `http://<host>:8731` (for example
`ANTHROPIC_BASE_URL=http://<host>:8731`). The `x-api-key`,
`anthropic-version` and `anthropic-beta` headers are accepted but not checked,
and the `model` field does not select a model.

The request is translated into a chat body and runs through the same template,
tool parser and server overrides as `/v1/chat/completions` (override entries
apply by their chat field names). Field mapping:

| Anthropic | This server |
|---|---|
| `system` (string or text blocks) | system message |
| `text` / `image` (base64) / plain-text `document` blocks | user content; URL images are not fetched (400) |
| `tool_use` / `tool_result` blocks | assistant `tool_calls` / tool messages |
| `thinking` blocks in history | `reasoning_content` (`redacted_thinking` ignored) |
| trailing assistant message | prefill: the reply continues from it, the prefill is not echoed, no thinking is produced |
| `thinking.type` enabled/adaptive/disabled | `enable_thinking`; `budget_tokens` ignored |
| `output_config.effort` | `reasoning_effort` |
| `tools[].input_schema` | function parameters; server tools without `input_schema` (web_search etc.) are ignored |
| `tool_choice` auto/any/tool/none | auto/required/named function/none |
| `stop_sequences` | `stop`; a match gives `stop_reason=stop_sequence` and fills `stop_sequence` |

`temperature`, `top_p`, `top_k` and `max_tokens` pass through unchanged; this
server's chat extensions (`min_p`, `seed`, `repeat_last_n`, `repeat_penalty`,
`enable_thinking`, `tool_call_format`, ...) are accepted in the request as well.

Responses carry Anthropic `thinking` (empty `signature`), `text` and `tool_use`
content blocks; `stop_reason` is `end_turn` / `max_tokens` / `stop_sequence` /
`tool_use`; `usage.cache_read_input_tokens` is the KV prefix-cache hit and
`input_tokens` the remainder. Streaming emits `message_start`,
`content_block_start` / `content_block_delta` (`thinking_delta`, `text_delta`,
`input_json_delta`) / `content_block_stop`, `message_delta` and `message_stop`,
with `ping` events while queued or prefilling. Errors use
`{"type":"error","error":{"type":...,"message":...}}`, sent as an `error` event
once the stream has started. `count_tokens` renders the same template and
returns `input_tokens`.

<a id="build-environment"></a>

## Build Environment

These commands apply only when building from source on Linux. Verified environment: Ubuntu, `gfx1151` GPU, ROCm HIP 7.x / AMD clang.
GPU builds always use `-O3 -Werror`, link rocBLAS and hipBLASLt, and also require
the rocPRIM headers. The API uses C++17 / `-O2 -Werror`; nlohmann/json is vendored,
and it depends on libpng, libjpeg, libwebp, and pthread. Ubuntu install command:

```bash
sudo apt install build-essential libpng-dev libjpeg-dev libwebp-dev
```

The scripts first look for `hipcc` in PATH, otherwise they use `/opt/rocm/bin/hipcc`.
Other ROCm locations or GPUs can be specified explicitly:

```bash
HIPCC=/opt/rocm/bin/hipcc GPU_ARCH=gfx1151 bash build.sh
```

Compilation runs under an 8 GiB memory limit and timeout protection (600 seconds for the engine,
120 seconds per API target). On slower machines, a timeout does not mean a source error; confirm the compiler is still making progress,
then adjust the `build.sh` timeouts to suit your machine. See the [build guide](BUILD_EN.md) for details.
