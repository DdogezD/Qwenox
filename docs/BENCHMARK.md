# 性能测试工具与实测数据

[English](BENCHMARK_EN.md) · [离线测试工具](#编译) · [历史性能](#measured-performance) · [4-bit prefill](#moe-a4) · [API 并发](#api-concurrency)

`qwenox-bench` 是独立的命令行性能测试程序，不启动 HTTP 服务，也不接受
命令行模型路径。模型和 tokenizer 路径统一从项目根目录的
`service.conf` 读取，避免测试命令和正式配置不一致。

## 编译

检出源码后，在项目根目录运行以下编译命令。无参数执行编译脚本会构建引擎、API
前端和性能测试工具；Windows 还会编译原生启动器：

```bash
# Linux
bash build.sh

# Windows（在 Git Bash 中，或双击 build_win.bat）
bash build_win.sh
```

如果只需要重新编译性能测试工具，仍可以使用单目标入口：

```bash
bash build.sh bench
bash build_win.sh bench
```

生成文件：

- Linux：`build/qwenox-bench`
- Windows：`build/qwenox-bench.exe`

## 运行

不带参数直接打开程序会立即退出。显式传入 `run` 才会执行测试：

```bash
# Linux
build/qwenox-bench run

# Windows
build/qwenox-bench.exe run
```

测试程序自身的状态、错误和汇总输出全部使用英语；引擎初始化阶段可能
额外输出引擎已有的诊断信息。

## 测试内容

测试按以下顺序执行，前一步失败时不会继续：

1. **加载模型权重**：只加载 `service.conf` 中当前选定的 HGN 或 GGUF
   配置，包括 overlay 和 MTP 权重。文件不存在、映射失败、HIP 初始化、
   arena、graph 或内存分配等任意异常都会终止测试。
2. **Prefill 性能**：读取 `data/qsa-oracle/*.tokens` 中的 token 文件，
   每个文件单独测量，最后输出每个 prompt 和整体加权平均值。
3. **增量 prefill（KV 延续）**：先用最大的 token 文件建立一个深上下文
   基座（默认 32768 token，不计时），然后链式地追加测量若干小批量
   增量（默认 101/301/501/1001/2501 token），深度随阶梯递增，模拟
   agent 式多轮对话的增量 prefill 路径。可用 `BENCH_INCREMENT=0` 关闭。
4. **TG / MTP 解码性能**：使用三类固定的英语测试场景：Python 代码生成、
   创意写作、常识问答。每个场景输出 TG 速度和 MTP 草稿 token 接受率。

## 配置覆盖

这些环境变量只调整测试行为，不改变模型文件的选择：

| 变量 | 默认值 | 说明 |
|---|---:|---|
| `QWENOX_BENCH_FORMAT` | 自动 | 强制选择 `hgn` 或 `gguf` |
| `BENCH_PREFILL_REPEATS` | `2` | 每个 prefill prompt 的采样次数 |
| `BENCH_INCREMENT` | `1` | 是否运行增量 prefill 段（`0` 关闭） |
| `BENCH_INCREMENT_REPEATS` | `2` | 增量阶梯的重复轮数 |
| `BENCH_INCREMENT_BASE` | `32768` | 增量段的基座上下文深度（token） |
| `BENCH_INCREMENT_SIZES` | `101,301,501,1001,2501` | 增量批量大小阶梯（逗号分隔） |
| `BENCH_DECODE_REPEATS` | `2` | 每个解码场景的采样次数 |
| `BENCH_DECODE_TOKENS` | `128` | 每次解码生成的 token 数 |
| `PREFILL_CHUNK` | `0` | prefill 分段大小；`0` 使用平台默认值 |

`PREFILL_CHUNK` 是 `service.conf` 的正式配置字段，不要使用单独的
`BENCH_PREFILL_CHUNK`。例如：

```bash
PREFILL_CHUNK=4096 build/qwenox-bench run
```

<a id="measured-performance"></a>

## 历史性能实测

以下是上游在 **GMK EVO-X2（AMD Ryzen AI Max+ 395，Strix Halo / gfx1151）**、122 GiB 内存的机器上记录的历史数据，日期均为 2026 年。表中是离线 prefill、单路 decode 等指标，不是 [API 并发吞吐](#api-concurrency)。`MOE_A4=3` 和 `PREFILL_CHUNK=16384` 是实测设置；默认关闭 A4，`PREFILL_CHUNK=0` 时按平台选择分段大小。

### Linux

ROCm 10.1，生产配置；prefill 实测配置为 `MOE_A4=3`、`PREFILL_CHUNK=16384`，较早的对照按行注明日期。Linux 上 ROCm 7.14 与 10.1 实测无差异。

| 指标 | hgn v2 |
| --- | --- |
| Prefill（2K） | 约 1610–1651 tok/s（10-18 实测） |
| Prefill（8K） | 1902.7 tok/s（10-18 实测） |
| Prefill（16K） | 超过 2000 tok/s（峰值，11-28 实测） |
| Prefill（32K） | 1938.5 tok/s（10-18 实测） |
| Prefill（64K） | 1936.4 tok/s（10-18 实测） |
| Prefill（128K） | 1840.8 tok/s（10-18 实测） |
| Prefill 加权平均 | 1874.5 tok/s（7 个文件，每个 2 次采样，10-18 实测） |
| Prefill（256K 上下文） | 原生约 1590 tok/s、YaRN factor 2 约 1580 tok/s，开销约 0.5%（10-07 实测） |
| Decode（投机，greedy，γ=4） | 8K 约 51 tok/s、64K 约 50 tok/s（10-07，真实文本） |
| Decode（不投机） | 短上下文 43 tok/s，随上下文长度增加而下降（11-28 实测） |
| 平均功耗 | 约 120 W |
| 瞬时最大功耗 | 约 130 W（持续几秒后回落至约 120 W） |

16K 的 2000+ tok/s 是单项峰值，不是离线 `qwenox-bench` 跨文件的 1874.5 tok/s 加权平均。另见 [YaRN 长上下文](YARN-512K.md)和[功耗读数说明](POWER.md)。

### Windows

同一台机器，BIOS 划分 96 GiB 显存。11-25 的 hgn v2 prefill 采用生产配置，`MOE_A4=3`、`PREFILL_CHUNK=16384`；其它日期按行标注。

| 指标 | hgn v2 | GGUF UD-IQ4_XS + MTP |
| --- | --- | --- |
| Prefill（2K） | 1705.1 tok/s | — |
| Prefill（8K） | 1963.5 tok/s | — |
| Prefill（16K） | 超过 2000 tok/s（峰值，11-28 实测） | — |
| Prefill（32K） | 1964.5 tok/s | 约 1440 tok/s（10-13） |
| Decode（投机，2K prompt） | 58.5 tok/s（10-13） | 46.8 tok/s（10-13） |
| Decode（不投机） | 43 tok/s（短上下文，随上下文长度增加而下降，11-28） | 27.7 tok/s（10-13） |
| 冷启动（整份权重读入显存） | 约 35 s | 约 50–60 s |

11-25 修复了四个长期拖慢 Windows prefill 的问题：

1. `FILE_FLAG_NO_BUFFERING` 冲掉了 PLE 文件的备用页缓存。
2. `NOWARMUP` 下，BLAS kernel db 的延迟加载卡住首个请求。
3. 离线 bench 的 `quiet` 设置误关了可同时挂起两个读取的 PLE 预取（2-flight）。
4. PLE 热读每次用 `ReadFile` 读 160 B，内核调用开销将吞吐限制在约 25 万行/秒；改用文件映射加 `memcpy` 后，热读提速约两个数量级。

修复后，Windows prefill 追平甚至略超 Linux；此前 32K 约为 1200–1600 tok/s，冷读未缓存的文本时会跌到 500–1000 tok/s。GGUF 对照的更多条件见 [GGUF 实测](GGUF.md)。

表中的投机 decode 使用真实文本 prompt。速度随文本重复度变化很大：代码、模板等高重复内容的草稿命中率高，同配置可达 60 tok/s 以上；采样（自适应 γ）比 greedy 略慢。

<a id="moe-a4"></a>

## Prefill 4-bit 加速（MOE_A4）

`MOE_A4` 可选，默认关闭。打开后，hgn v2 在 prefill 时将路由专家的输入激活按每 128 个元素共用一个 scale 量化为 int4。专家 GEMM 改用 INT4 WMMA（`v_wmma_i32_16x16x16_iu4`，在 gfx1151 上的算力是 F16 WMMA 的 2 倍）。在 `service.conf` 中设 `MOE_A4=3`，或在 Windows 设置面板的 V2 权重页勾选“prefill 4-bit 加速”。取值是位掩码：`1` 只量化 gate/up，`2` 只量化 down，`3` 两者都量化。GGUF 和 w4b 权重忽略此开关。

它只作用于一次处理超过 16 个 token 的 prefill 输入，如 prompt、多轮对话中新增的消息和工具调用返回的结果。生成的 token 走 decode；MTP verify 和并发合批也不走这条路径，生成阶段的计算方式不变。代价是读入精度降低：输入越长、任务越依赖准确理解输入，越要留意这一影响。

| 指标 | 关 | `=1` | `=2` | `=3` |
| --- | --- | --- | --- | --- |
| 64K prefill（Windows，tok/s） | 1609 | 1719 | 1615 | 1752（+8.9%） |
| KLD vs BF16 | 0.1075 | 0.1280 | 0.1226 | 0.1427 |

验证均使用 Windows 上的 hgn v2：

- **KLD**：wikitext-2，64 chunk × 512，与 [KLD 测试](KLD.md)同口径。每个位置都通过 prefill 打分，A4 误差覆盖所有被测 token；这个指标反映读入精度的损失，而不是生成质量的损失。
- **正确性**：关闭时，输出与引入 A4 前的引擎逐 token 相同。`=3` 时，两条分多段的长 prompt 并发运行，并在段内插入短请求；greedy 输出与单独运行逐 token 相同（`tools/a4_verify_win.sh`）。
- **长上下文检索**：`bench/codeneedle` 用乱序的项目源码段落拼成 16K / 32K / 64K 长文，问 144 道答案唯一的题：在哪个文件读取环境变量、环境变量的默认值、在哪个文件定义函数、常量的值。关闭和 `=3` 的 greedy 准确率均为 99.3%，143 道题的输出逐字相同，没有题目在两轮间由对变错或由错变对。同一答案的对数概率平均变化不超过 0.01，且不随长度增加；长文 prefill 从 1580 提升到 1726 tok/s。

复测脚本需要源码，不随二进制包分发。检出源码后，在项目根目录用 Git Bash 运行；先停服务，正确性验证还需用 `BIN_OLD` 指向引入 A4 前的引擎：

```bash
BIN_OLD=/path/to/old-engine.exe bash tools/a4_verify_win.sh
bash bench/codeneedle/ab_win.sh
```

检索测试的具体方法和运行选项见[源码仓库的 bench/README.md](https://github.com/DdogezD/Qwenox/blob/main/bench/README.md)，该文件不随二进制包分发。

测试边界：

- 检索基线已接近满分，只能排除明显退化，测不出小幅损失。
- 未测 64K 以上的输入，也未测需要串联多处信息的推理题。
- 未测代码生成、工具调用等端到端任务。hipfire 作者曾在他们的模型上对比开关两种设置，HumanEval、GSM8K 和 MMLU-Pro 的差异在噪声范围内；这不是本项目的实测。

需要处理大量长输入且更在意首 token 延迟时，可以开启；对精度敏感或不确定时，保持关闭。

<a id="api-concurrency"></a>

## API 并发实测

### 同题代码对比

2026-10-13 在 gfx1151 Windows 上跑同一组代码题，使用 greedy，开启 MTP，每路 2 × 1200 token。下表是所有请求的合计吞吐（tok/s），不是单路速度。完整条件见 [GGUF 实测](GGUF.md)。

| 权重 | 1 路 | 4 路 | 8 路 |
| --- | --- | --- | --- |
| hgn v2 | 55.3 | 83.2 | 97.0 |
| GGUF UD-IQ4_XS | 47.0 | 70.7 | 82.4 |

### 不同负载

这组测试通过 Qwenox API 发送真实 HTTP 请求，不使用离线 `qwenox-bench`。测试日期为 2026-10-23，平台为 gfx1151 Windows；使用 greedy，开启 MTP，关闭 prompt cache，所有请求同时发起并流式输出。合计吞吐按所有请求同时活跃的窗口计算，不是各路速度相加。

| 负载 | 并发 | MTP 接受率 | 单路稳态 | 合计吞吐 |
| --- | --- | --- | --- | --- |
| 合成文本（256 prompt / 512 output） | 2 | 47.4% | 30.0 tok/s | 58.4 tok/s |
| HTML 代码（俄罗斯方块 + 打砖块，完整生成） | 2 | 77–83% | 43.5 tok/s | 83.5 tok/s |
| 创意写作（8 个约 800 字故事） | 8 | 49.1% | 10.7 tok/s | 85.9 tok/s |
| HTML 代码（8 个页面，每路 1024 token 上限） | 8 | 69.4% | 13.7 tok/s | 109.7 tok/s |

- 合计吞吐随路数上升，但边际收益递减。两次代码实测中，2 路合计 83.5 tok/s，8 路合计 109.7 tok/s（约 1.3 倍），单路则从 43.5 降到 13.7 tok/s。8 路适合吞吐优先的后台任务，交互式使用更适合 2–4 路。
- 多路请求分摊权重读取开销，MTP 接受率越高，每轮 verify 推进的 token 越多。同为 8 路，创意写作在 49.1% 接受率下为 85.9 tok/s，HTML 代码在 69.4% 下为 109.7 tok/s。
- 8 路同时到达时，首 token 延迟（TTFT）从约 0.34 s 线性升到约 2.47 s，每多一路约增加 300 ms；prefill 分时执行，不是 8 路并行。单路平均 token 间延迟（ITL）也从 2 路代码的约 22–24 ms 升到 62–97 ms，标准差为 82–145 ms，输出更不平稳。
- token 数取自服务端 `usage`，接受率取自 `/reqstat` 的 chain drafter（accepted/proposed）。2 路创意写作的接受率为 43–50%，重叠期合计约 57 tok/s、单路约 28.5 tok/s，与合成文本一致。

同题代码的 97.0 tok/s 和 HTML 页面的 109.7 tok/s 来自不同实验，题目、输出长度和接受率都不同，不能直接相减。配置、调度和验证方法见 [CONCURRENCY.md](CONCURRENCY.md)。
