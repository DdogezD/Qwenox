# 快速上手

*English: [QUICKSTART_EN.md](QUICKSTART_EN.md)*

先[下载权重](MODELS.md#weights)，再[填写 `service.conf` 的路径](MODELS.md#weight-paths)。命令从源码或解压后的发行包根目录运行。预编译发行包不需要执行编译命令。

<a id="linux"></a>

## Linux

目标 GPU 为 `gfx1151`。从源码编译需要 ROCm（HIP 7.x 或更新版本），依赖见[编译环境](#build-environment)。用仓库默认配置启动时，Linux 脚本要求至少 110 GiB 可用内存，并需要可用的 systemd 用户会话。

```bash
bash build.sh        # 仅源码：编译引擎、API、benchmark 和设置工具
bash start_hgn.sh    # 用 hgn 启动
bash start_gguf.sh   # 或用 GGUF 启动；两条启动命令二选一
```

脚本先加载引擎，就绪后再启动 API，在前台运行。按 Ctrl+C 停止本次启动的 API 和引擎；通过 SSH 登录时可以放在 tmux 里运行。旧的 `start.sh` 只提示选用哪个脚本，不启动服务。

启动失败先看 `logs/<日期时间>-<PID>/` 下的 `engine.log` 和 `api.log`。Linux 脚本检查文件、端口和内存，缺文件会一次列出并以退出码 1 退出。例如：

```text
错误：start_gguf.sh（GGUF 权重）缺少以下文件：
  分片 3/4：./models/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf
```

默认用 `tools/run_capped.sh` 将引擎内存上限设为 110 GiB；已有同一项目的服务或启动任务时会拒绝重复启动。加载超过 360 秒，或日志、引擎 I/O、GPU GTT 分配连续 60 秒无进展，会停止启动。退出只清理本次启动的进程。

```bash
bash start_hgn.sh --check    # 只检查，不启动
bash start_gguf.sh --check   # GGUF 对应检查
bash build.sh engine        # 仅源码：只编译引擎
bash build.sh api           # 仅源码：只编译 API
bash build.sh test          # 仅源码：编译并运行 kernel 单测，不加载模型
bash build.sh settings      # 仅源码：只编译终端设置工具
```

`start_hgn.sh` 用 `.hgn`，`start_gguf.sh` 用 `.gguf`。可用环境变量临时覆盖配置，例如以纯文本模式启动：

```bash
MTP_FILE="" VISION_FILE="" bash start_hgn.sh   # hgn v2
GGUF_VISION_FILE="" bash start_gguf.sh
```

不想手改 `service.conf` 可以运行 `./qwenox-settings`，第 6 页可切换中英文。按键和检查范围见[终端设置工具](SETTINGS-TUI.md)，编译排错见[编译说明](BUILD.md)。

<a id="windows"></a>

## Windows

gfx1151 机器运行发行包只需要 AMD 显卡驱动，不需要安装 ROCm、Git 或 TheRock。建议在 BIOS 中为 GPU 划分 96 GiB 显存，实际可用的上下文取决于显存和配置。

1. 双击根目录的 `start_win.exe`，然后打开 [http://127.0.0.1:8729](http://127.0.0.1:8729) 的网页启动器。浏览器没有自动打开时，可手动打开或双击托盘图标。此时还没有加载模型，也没有启动 API。
2. 在启动器选择权重，核对路径，保存配置并点「启动」。API 端口默认是 `8731`，不是 `8729`；等服务就绪后访问 [API 和控制台](#api)。内部引擎端口默认是 `8730`。

托盘右键菜单也可启停服务、复制 API 地址和打开日志目录 `logs/`。网页启动器默认监听所有网卡且无认证；只在本机使用时，建议在 `service.conf` 中把 `LAUNCHER_HOST` 改为 `127.0.0.1`，再重启启动器。

从源码编译时，需要 Git for Windows（Git Bash）和 TheRock Windows 包。默认路径是 `C:\therock-dist-windows-gfx1151-10.1.0`，可用 `THEROCK` 覆盖。在 Git Bash 运行 `bash build_win.sh`，或双击 `build_win.bat`；详见[编译说明](BUILD.md)和 [Windows 移植说明](PORTING-WINDOWS.md)。

如果要在 Git Bash 前台运行，用 `bash start_win.sh`；只检查不启动，用 `bash start_win.sh --check`。这个脚本直接启动服务，不经过网页启动器。命令行设置工具 `qwenox-settings.exe` 可在 Windows Terminal、PowerShell 或 CMD 中运行，只编辑 `service.conf`，不启动服务。搬到另一台机器时优先用完整发行包；手动复制也要保留根目录的启动器程序、`service.conf`、整个 `build/` 和配置指向的模型及词表。

## 常用配置

配置见 `service.conf`，同名环境变量优先。修改后重启服务；只改启动器的监听设置时需重启启动器。

| 参数 | 仓库配置默认值 | 含义 |
| --- | --- | --- |
| `MAX_CONTEXT` | `262144` | 单条请求的输入与输出总上限 |
| `KV_POOL_TOKENS` | `1048576` | 并发请求共享的 KV 池；`0` 表示与 `MAX_CONTEXT` 相同 |
| `PARALLEL` | `4` | 同时运行的请求数，范围 1–8 |
| `PREFILL_CHUNK` | `0` | 单段 prefill 的 token 上限；`0` 取 Linux 16384、Windows 8192，Linux 并发时还可由 `CONC_PREFILL_CHUNK` 限小 |
| `ROPE_FACTOR` | `1` | 原生 256K，不启用 YaRN；要开 512K，设 `2` 并把 `MAX_CONTEXT` 改为 `524288` |
| `MOE_A4` | `0` | hgn v2 的 prefill 4-bit 加速，`0` 关闭，`3` 同时启用 gate/up 和 down |

YaRN 会改变整个实例的位置编码，短文本的输出分布也会略有变化（相对原生 KLD 0.023）。只在单条请求确实需要超过 256K 时开启，见 [YaRN 512K](YARN-512K.md)。

<a id="speculative-decoding"></a>

## 投机解码

按仓库配置，Linux 脚本和 Windows 网页启动器默认开 MTP（`MTP=1`）、关 n-gram 起草（`NGRAM=0`），即只用 MTP 起草。要用 chain（n-gram 优先、MTP 兜底），可设 `NGRAM=1`；要关闭 MTP，可设 `MTP=0`。这两个开关不影响 PLE n-gram 表的加载。Windows 的 `start_win.sh` 不处理这两个开关；需要指定 drafter 时用引擎环境变量。

`QWENOX_DRAFTER=mtp` 只用 MTP，`=chain` 选 chain，`=serial` 走串行基线。`=ngram` 的纯 n-gram 模式只用于贪心请求，采样请求走 MTP（无 MTP 时串行）。直接运行引擎且不设此变量时，引擎默认用 chain。HTTP API 不接受按请求选择 drafter，请求体里的 `drafter` 字段会被忽略。

`MTP_GAMMA` 默认 `0`，表示自动：贪心用 4，采样由置信门决定草稿长度。`1`–`8` 指定草稿长度上限。例如 `MTP_GAMMA=1 bash start_hgn.sh`（或 `start_gguf.sh`）把上限设为 1。修改后重启，不用重编。详见 [MTP.md](MTP.md)。

<a id="api"></a>

## API 与控制台

| 用途 | 默认地址（本机） |
| --- | --- |
| 网页控制台 | `http://127.0.0.1:8731/` |
| OpenAI 兼容客户端 Base URL | `http://127.0.0.1:8731/v1` |
| Anthropic 客户端 Base URL | `http://127.0.0.1:8731` |

OpenAI 兼容接口有 `GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/completions` 和 `POST /v1/responses`，生成接口支持流式。Anthropic 的请求路径是 `/v1/messages`，不要把它填成客户端的 Base URL。从其他机器访问时，把 `127.0.0.1` 换成服务主机地址。

API 默认监听 `0.0.0.0:8731`，局域网可访问。只需本机访问时设 `API_HOST="127.0.0.1"`。

引擎内部端口默认只监听 `127.0.0.1:8730`，不接受外机直连；监听 IPv4 地址由 `ENGINE_HOST` 配置，端口由 `ENGINE_PORT` 配置。通常只对外开放 API 即可。仅确需直接连接引擎时，才将 `ENGINE_HOST` 改为本机网卡 IP 或 `0.0.0.0`，并自行限制网络访问。直接运行引擎时使用 `--serve --host 127.0.0.1 --port 8730`；省略 `--host` 也只监听本机。

运行时内存可通过 `curl http://127.0.0.1:8731/memory` 查询。返回值区分 HIP 设备分配、`mmap + hipHostRegister` 的专家权重、pinned host 内存和进程 RSS；`gpu_accessible_committed_bytes` 是引擎可记账的合计，不含未注册、可回收的文件 mmap 页缓存。

### Repeat penalties（llama.cpp 语义）

chat / completions / responses / Anthropic Messages 请求都可使用 `repeat_last_n`
（整数，默认 64）和 `repeat_penalty`（有限数值，默认 1.0，必须 > 0）。只给其中一个
字段时，另一个取默认值。两个字段也都支持下文的服务端覆盖。

只有请求体**显式包含**其中任一字段时才进入 llama.cpp penalties 模式；由覆盖表注入
也算显式包含。此时 repeat、presence、frequency penalties 使用同一个由 **prompt +
已接受生成 token** 组成的窗口。两个 repeat 字段都没出现时，旧请求的
`presence_penalty` / `frequency_penalty` 行为保持不变。

- `repeat_last_n=0` 禁用本请求的整个 penalties 路径（包括 presence/frequency）；
  `-1` 使用本请求的全部历史；其余有效范围是 `1..2147483647`。
- `repeat_penalty=1.0` 虽是中性值，显式写出仍会进入上述共享窗口模式。
- sampled 解码使用 dense correction。显式 repeat 在 greedy（`temperature=0`）下也会
  生效，引擎需要时回退到串行解码，API 不会因为是 greedy 而拒绝。连接不支持该能力的
  旧引擎时，显式 repeat 请求返回 502；未显式 repeat 的旧请求不受影响。

### 控制台与服务端参数覆盖

控制台可查看健康状态和内存，设置采样与思考参数。对话测试流式调用 `/v1/chat/completions`，单独显示思考内容。

覆盖表支持 `enable_thinking`、`preserve_thinking`、`preserve_reasoning`、`auto_disable_thinking_with_tools`、`reasoning_effort`、`temperature`、`top_p`、`top_k`、`min_p`、`presence_penalty`、`frequency_penalty`、`repeat_last_n`、`repeat_penalty` 和 `max_tokens`。每个字段可选三种模式：

- 跟随客户端：不干预，表里没有该字段。
- 默认值：只在客户端没传该字段时填入。
- 强制：覆盖客户端值。`max_tokens` 例外，强制值是上限。覆盖把 `temperature` 改成 `0` 时，会去掉 `logprobs` 请求字段。

覆盖在解析请求前生效，适用于 `/v1/chat/completions`、`/v1/responses` 和 `/v1/completions`。对 `/v1/responses`，`reasoning_effort` 写入 `reasoning.effort`，`max_tokens` 也能限制 `max_output_tokens`。`/v1/completions` 不应用思考字段。Anthropic `/v1/messages` 转成 chat 请求后使用同一套覆盖规则。

改写项列在响应头 `X-Qwenox-Overrides`，流式响应也一样。`/health` 的 `server_overrides` 显示当前表。`GET /admin/overrides` 读取，`POST /admin/overrides` 整表替换，传 `{}` 清空。示例：

```bash
curl -X POST http://127.0.0.1:8731/admin/overrides -H 'Content-Type: application/json' \
  -d '{"enable_thinking":{"mode":"force","value":true},
       "reasoning_effort":{"mode":"default","value":"medium"},
       "temperature":{"mode":"force","value":0.6}}'
```

覆盖表保存在启动目录下的 `data/api-overrides.json`，重启后自动加载。`qwenox-api --overrides FILE` 可改路径，`--overrides ''` 表示只存内存。默认任何能访问 API 的人都能改表。设置 `QWENOX_API_ADMIN_KEY` 后，POST 请求必须带 `X-Admin-Key: <密钥>` 或 `Authorization: Bearer <密钥>`，控制台会显示密钥输入框。Linux 源码目录可运行 `bash tools/api_override_verify.sh` 验证，使用端口 8732/8733，需先停掉生产服务。

### 自定义网页（不用重编）

控制台和可视化页面编译时嵌入 API，文件可从源码的 `src/api/static/` 取得：`index.html`、
`dashboard.html`、`app.js`、`skin-cassette.css`、`skin-punch.css`、`skin-constructivist.css`、
`skin-aero.css`、`aero-landscape.svg`、`skin-faded.css`、`qwen-faded.png`、`viz-live.html`、
`viz-model.html`、`favicon.ico`、`apple-touch-icon.png`。项目根（`service.conf` 所在目录）的 `web/` 里有同名文件时，API
返回这份文件。每次请求都现读，改完刷新浏览器就生效，不用重编，也不用重启。

1. 新建 `web/`，把要改的文件从 `src/api/static/` 拷进去再改。只认上面这几个文件名，
   放别的文件不会被提供。
2. 刷新浏览器。响应头带 `X-Qwenox-Static: disk` 说明用的是磁盘上的文件。
3. 想恢复内置版本，删掉 `web/` 里对应的文件即可。

`web/` 不入库，`git pull` 不会和自己的修改冲突。代价是升级后 `web/` 里的旧文件
仍会顶替新版内置页面，新功能可能在页面上看不到或出错。API 启动时如果 `web/` 存在，
日志会列出当前被覆盖的文件（`qwenox-api: web: ... 当前覆盖: ...`），升级后对照新版
`src/api/static/` 合并或删掉。

`service.conf` 的 `WEB_DIR` 可以换目录，相对路径以项目根为基准。开发时设
`WEB_DIR=src/api/static`，改源码即生效。

### Anthropic Messages 接口

除 OpenAI 接口外,API 还提供 Anthropic 协议:`POST /v1/messages` 和
`POST /v1/messages/count_tokens`。Claude Code 等 Anthropic 客户端把基址设为
`http://<主机>:8731` 即可(例如 `ANTHROPIC_BASE_URL=http://<主机>:8731`),
`x-api-key` / `anthropic-version` / `anthropic-beta` 请求头接受但不校验,
`model` 字段不参与选模型。

请求转成 chat 请求体后走与 `/v1/chat/completions` 相同的模板、工具解析和
服务端覆盖(覆盖表按 chat 字段生效)。字段对应:

| Anthropic | 本服务 |
|---|---|
| `system`(字符串或 text 块) | system 消息 |
| `text` / `image`(base64)/ 纯文本 `document` 块 | 用户内容;URL 图片不拉取,返回 400 |
| `tool_use` / `tool_result` 块 | assistant `tool_calls` / tool 消息 |
| 历史中的 `thinking` 块 | `reasoning_content`(`redacted_thinking` 忽略) |
| 末条 assistant 消息 | 预填:回复从它续写,不回显预填内容,不输出思考 |
| `thinking.type` enabled/adaptive/disabled | `enable_thinking`;`budget_tokens` 忽略 |
| `output_config.effort` | `reasoning_effort` |
| `tools[].input_schema` | 函数参数;无 `input_schema` 的服务端工具(web_search 等)忽略 |
| `tool_choice` auto/any/tool/none | auto/required/指定函数/none |
| `stop_sequences` | `stop`;命中时 `stop_reason=stop_sequence` 并回填 `stop_sequence` |

`temperature`、`top_p`、`top_k`、`max_tokens` 同名透传;本服务的 chat 扩展字段
(`min_p`、`seed`、`repeat_last_n`、`repeat_penalty`、`enable_thinking`、
`tool_call_format` 等)也可直接写在请求里。

响应按 Anthropic 格式返回 `thinking`(`signature` 为空串)、`text`、`tool_use`
内容块;`stop_reason` 为 `end_turn` / `max_tokens` / `stop_sequence` / `tool_use`;
`usage.cache_read_input_tokens` 是 KV 前缀缓存命中的 token 数,
`input_tokens` 为其余部分。流式按 `message_start`、`content_block_start` /
`content_block_delta`(`thinking_delta`、`text_delta`、`input_json_delta`)/
`content_block_stop`、`message_delta`、`message_stop` 输出,排队和 prefill 期间发
`ping`。错误使用 `{"type":"error","error":{"type":...,"message":...}}`,流已开始后
以 `error` 事件发出。`count_tokens` 按同一模板渲染后返回 `input_tokens`。

<a id="build-environment"></a>

## 编译环境

以下命令只用于 Linux 源码编译。验证环境为 Ubuntu、`gfx1151` GPU、ROCm HIP 7.x / AMD clang。
GPU 编译使用 `-O3 -Werror`，链接 rocBLAS 和 hipBLASLt，还需 rocPRIM 头文件。API 使用 C++17 和 `-O2 -Werror`，仓库自带 nlohmann/json，另依赖 libpng、libjpeg、libwebp 和 pthread。Ubuntu 安装命令：

```bash
sudo apt install build-essential libpng-dev libjpeg-dev libwebp-dev
```

脚本优先查找 PATH 中的 `hipcc`，否则使用 `/opt/rocm/bin/hipcc`。也可以显式指定 ROCm 编译器路径和 GPU 目标：

```bash
HIPCC=/opt/rocm/bin/hipcc GPU_ARCH=gfx1151 bash build.sh
```

编译受 8 GiB 内存上限和超时保护约束：引擎 600 秒，API 各目标 120 秒。慢机器上超时不代表源码有错。确认编译器仍有进展后，再按机器能力调整 `build.sh` 的超时。详见[编译说明](BUILD.md)。
