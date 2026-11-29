# 并发请求（PARALLEL）

多条请求可以同时推进，不用等前一条生成完。普通逐 token decode 按请求轮转；开启 MTP 时，
同一轮会合的多路请求可以合批做主干验证（trunk verify），分摊权重读取。这不是把整条请求
（包括 prefill）合在一起跑。合计吞吐和单路速度受负载及草稿接受率影响，API 实测见
[并发基准](BENCHMARK.md#api-concurrency)。

## 配置

仓库随附的 `service.conf` 默认值：

| 项 | 默认 | 说明 |
|---|---|---|
| `PARALLEL` | 4 | 并发槽位数，1–8；1 为单路 |
| `MAX_CONTEXT` | 262144（256K） | 单条请求的输入加输出上限，不是所有并发请求的合计 |
| `KV_PAGED` | 1 | `PARALLEL>1` 时必须开启 |
| `KV_TYPE` | `q8` | KV 存储类型，影响页池的内存用量 |
| `KV_POOL_TOKENS` | 1048576（1M） | 共享页池容量，取 `max(KV_POOL_TOKENS, MAX_CONTEXT)` 并按页向上取整；设为 0 时跟随 `MAX_CONTEXT` |

随附配置以 v2、q8、1M 页池、4 路为生产样例，Linux/gfx1151 实测总占用约 96 GiB。
1M 是共享池，不是单条上限，也不会按路数硬切成四份。Windows 上同配置已接近 95 GiB arena 的预算，
显存吃紧时可把页池降到 512K，详见 [Windows 显存容量](PORTING-WINDOWS.md#vram)。

引擎读 `QWENOX_PARALLEL`，API 启动时从引擎 `INFO` 的 `kv_slots` 字段得知路数并开同样
多的引擎连接。每多一路约多占 0.27 GiB 显存（Windows 实测：512K 页池下 2 路 → 8 路多 1.6 GiB，v2 与
UD-IQ4_XS 相同），主要是 GDN 状态（113 MB）、会合 verify 的行窗口备份（48.4 MB）和 MTP 流状态。
MTP 层的 KV/indexer keys 是共享页池里的一层（B0），和主干 KV 一样按页取用，不再每路按
MAX_CONTEXT 预分配（旧版每路多 0.5 GiB（BF16）/ 1 GiB（FP32）；PARALLEL=4 实测省 1.63 GiB）。
rckpt 检查点连同 MTP 层的页一起钉住，恢复后继续 MTP 投机（`tools/b0_verify.sh` 验证）。

## 语义

- **共享上下文**：所有槽位从同一个 KV 页池（256 token 一页）按需取页，类似 llama.cpp
  默认的 unified KV。例如 256K 池可以是 4 条 64K，也可以是 1 条 200K 加 3 条短的。
- **调度**：每个连接一个读线程（`PING/INFO/X` 随时响应），每个 `GEN` 一个工作线程；
  GPU 由 FIFO 票据锁管理，在投机轮、prefill 分段和普通 decode 的 token 边界交接；长 prompt
  的让出条件见下文。
- **MTP 会合验证**：完成草稿的请求先让出 GPU，在有界时间内会合；执行者把同轮收到的多段
  草稿交给主干做一次验证。各请求拿回 GPU 后分别决定接受、提交或回滚。普通逐 token decode
  和 n-gram 验证不参加这批；超出批次行预算或无法合批时可回退串行验证。`QWENOX_NO_VR=1`
  可关闭会合验证。草稿长度 γ 通常按实时会合路数调整（OccGamma）；显式带 seed 的采样请求
  默认按配置的槽位数而不是实时路数选 γ。
- **与单跑是否一致**：同一引擎配置下，v2 hgn 的 greedy 输出与单独运行逐位一致；带 seed
  的采样请求（API 显式传 `seed`，引擎协议 `SEEDED`）同样一致。没给 seed 的采样请求本来就
  随机，不保证。GGUF 上 greedy 在近似平局处偶尔会不同（Windows UD-IQ4_XS 实测：10 个请求里
  有 1 个，在第 27 个 token 上“are:”与“are G…”的差别，大约一半的并发运行出现），因为
  GGUF 路径的输出对 γ 不严格不变。需要严格对拍时设 `QWENOX_OCC_FORCE=4`，将 greedy 的 γ
  固定为 4（仍受行数和剩余 token 预算约束，吞吐可能下降）。
- **投机验证的确定性/性能开关**：`QWENOX_SPEC_ROW_INVARIANT` 默认开启，投机验证与拒绝后的
  前缀重放固定使用逐行等价的 FP32 indexer 评分，并禁用该路径上的提前 BF16 gate、MoE LUT
  和 QSA union，避免动态 γ 或并发调度改变 greedy / fixed-seed 输出。设为 `0` 可恢复这些
  快速路径和更高吞吐，但近似平局处可能重新出现输出分叉；普通 prefill 不受此开关影响。
- **会合 verify 的行窗口备份**：多条序列的 MTP verify 合成一批跑完后，GPU 会先交出去，
  各序列再依次回来提交 / 回滚，期间别的请求（prefill、ngram verify、单段 verify）可能已经
  改写了共享缓冲里它们那几行。引擎在交出前按槽备份这些行，回来时先拷回（每槽 48.4 MB，
  `QWENOX_VR_RESTORE=0` 可关，关掉后并发输出会与单跑分叉）。`QWENOX_VR_CHECK=1` 调试用：
  两边算哈希，被改写时日志打 `[vr-check] ... CLOBBERED`。
- **并发时的 prefill 分段**：`PARALLEL>1` 时若设置 `QWENOX_CONC_PREFILL_CHUNK`，用它和单路分段
  的较小者。Linux 启动脚本从 `CONC_PREFILL_CHUNK` 传入，默认 8192（单路默认 16384）；Windows
  启动器不传这项，单路默认已是 8192。`PREFILL_CHUNK` 管工作区显存和单条 prompt 的 PP，
  `CONC_PREFILL_CHUNK` 管并发响应：
  分段越小，长 prompt prefill 期间别的会话卡得越短（32K prompt 实测最长卡顿 16384 时 830 ms、
  8192 时 624 ms），代价是这条 prompt 的首 token 约晚 8%。它在启动时一次定死，只有一个请求时也按它分段。
  分段不逐位一致，对 BF16 真值的 KLD 相同（`tools/d1a_kld.sh`）。0 = 并发时也用单路分段。
- **多条长 prompt 同时 prefill**（10-13）：prefill 只在两种情况下把 GPU 让出来：
  - 有 decode/verify 小轮次在等：层间每 300 ms 出让一次，每次给它一轮；
  - 有另一条剩余更少的 prompt 在等：在分段边界让出。剩余一样多时先来的先跑完。

  所以两条同长的 64K prompt 不再逐段轮流，而是一条跑完再跑另一条：总耗时约等于两条单跑之和，
  先到的那条首 token 约提前一半。短 prompt 插进长 prompt 时，最多等一个分段。
  回退开关：`QWENOX_CONC_LEND_LIGHT_ONLY=0` 恢复"有人排队就出让"，`QWENOX_PREFILL_SRPT=0`
  恢复逐段轮流。同一版修了 PLE 下一段预取跨槽误用的问题：两路同时起步时，分段起点相同，
  先进来的那路会读到另一路的 PLE 行。验证脚本是 `tools/prefill_sched_win.sh`（`SMOKE=1` 只跑约 2 分钟冒烟）。
- **超出路数**：第 N+1 个请求在引擎（和 API）里排队，直到有槽位空出；排队中可以取消。
- **视觉临时显存不足**：带图片的请求在认领槽位前，按最大图片 patch 数、累计图像 embedding、共享 ViT
  和候选槽位已有的高水位计算新增分配峰值，并保留 512 MiB 安全余量。余量不足且还有其他活动请求时，
  请求保留 FIFO 位置但释放 GPU turn，等余量恢复后自动继续；排队中可以取消。已经没有其他活动请求仍不足时，
  只拒绝当前图片请求。ViT 或图像 embedding 分配中途失败也会清理部分分配、返回请求级错误，不再终止整个引擎。
  注意 ViT 工作区和每槽位 embedding 都是高水位常驻，排队本身不会把它们缩回去；持续不足仍需降低 KV 池、
  上下文或图片规格。
- **槽位复用**：新请求优先选 hist 是其严格前缀的空闲槽位（多轮对话免 prefill），其次
  空槽，再次连接已断开的最久未用槽，最后最久未用槽。
- **池不够时**（按顺序）：先淘汰 RAM 检查点；再丢空闲槽位的 KV（最久未用优先）；
  还不够就**中断后来的请求**（在它下一次拿 GPU 时失败）；如果申请者本身就是最后来的，
  则它自己失败。先来的请求永远不会因为后来的请求被牺牲。
- **API 表现**：被中断的请求如果已经流出 token，返回 503
  （`aborted by the engine ... shared KV context full`）；还没出 token 就失败则返回 400。
  池恢复后同样的请求单独重试即可成功。

日志关键字：`[kvpage] pool dry: dropped idle slot`、`aborting the later request`、
`serve: req N failed:`。

## 两级 prompt 缓存

- **RAM 检查点（rckpt）**：API 用 `SNAPS` 提示消息边界。只选能对齐 token 的切点，最多取最后 8 个，
  且不跨过第一张图；引擎只在尚待 prefill 的区间保存切点，默认要求前缀至少 4096 token。编辑重发或多轮
  重渲染时，即使消息尾部重新分词，也能从仍匹配的较早切点恢复，只重算后缀，不用读 SSD。每份约 118 MB
  主机内存，保存 GDN 等状态、不复制整份 KV；分页模式下通过引用钉住所需 KV 页，池满时按 LRU 逐出。
  仅在当前引擎进程内有效，默认最多 8 份（`RCKPT_MAX`），设为 0 或设 `QWENOX_RCKPT=0` 可关闭。
- **SSD 快照（kvsnap）**：把状态和 KV 页写到磁盘，同前缀可共享页文件；重启后仍可恢复。快照的 token
  必须是新 prompt 的严格前缀，指纹也须兼容（如模型、KV 格式、RoPE/YaRN；含图前缀还需匹配图像）。
  快照不是整条请求的备份。
  默认不保存短于 4096 token 的状态（`QWENOX_KVSNAP_MIN`）；未命中或文件损坏时可以重算 prefill。
- **SSD 开关与目录**：随附 `service.conf` 默认 `KVSNAP_MAX_GB=0`，关闭 SSD 快照，不影响 RAM 检查点。
  需要时设正数（如 20 GiB），超出配额按 LRU 逐出。`KVSNAP_DIR` 留空用 `data/kvsnap`；填父目录后实际
  写到其 `qwenox-kvsnap` 子目录，旧目录不会自动清理。直接启动引擎时，可用 `QWENOX_KVSNAP=0` 禁用，
  或用 `QWENOX_KVSNAP_DIR` 指定实际缓存目录。默认走直通 I/O，不支持时退回普通 I/O，也可用
  `QWENOX_KVSNAP_DIRECT=0` 强制普通 I/O。快照读写仍会占用资源，有可能干扰解码测量。

## 确定性修复（与并发一起提交）

验证时发现，单 token decode 的 MoE down 投影（`moe()` / `mtp_moe()`）用 float
`atomicAdd` 累加 10 个专家，累加顺序取决于 wave 调度。空闲 GPU 上通常可复现，但时序
一变（另一条序列插在中间、调试同步）就会在最后一位上不同，几千 token 后翻转近似平局
的 token。同一配置单路连跑 3 次就出现过一次在第 2441 个 token 分叉。

现在单 token 路径与小批量 verify 一样走 `k_q4cp_gemv_gd_topk_h16<10>`（专家部分和留在
寄存器里按专家顺序求和，无原子操作）。速度不变；输出与旧二进制在长生成中会有差异
（累加顺序不同），但同一二进制下 unpaged / 分页 / 乱序分页 / 调试同步 / 并发全部逐位一致。
`QWENOX_MOE_DOWN_ATOMIC=1` 可切回旧路径做对比。

## 验证

验证命令需源码，请在源码仓库根目录运行，并先停掉生产服务。一键脚本，最后一行 PASS/FAIL：

```bash
bash build.sh
bash tools/conc_verify.sh
```

三段依次起测试引擎（端口 8732）：

1. **单路**：一组请求（drafter 0/1/3/4、采样、3K 长 prompt、三轮对话）串行跑。
2. **4 路**：同一组请求由 4 个客户端线程并发发送，必须与单路逐位一致（token、结束原因、
   spec 统计）；再测 `INFO kv_slots`、负载下 `PING` 延迟 < 0.5 s、排队中取消、运行中取消、
   同连接重复 `GEN` 被拒、客户端断连释放槽位。
3. **池溢出**：2 路 + `--maxctx 16384`（池只够一条 16K 序列）。A（7K prompt + 3000 token）
   先跑，B 后来：B 在 decode 中被中断，A 与单独运行逐位一致；A2（12K）运行时 B2 连 prefill
   都放不下，B2 直接失败；之后 B2 单独重试成功。

可选：`OLD_BIN=build/qwenox.old` 额外对拍旧二进制的单路结果（注意上面的确定性修复会让
旧/新在长输出上合法地不同）；`STAGES="ovf"` 只跑某几段；`CONC_ENV="..."` 附加引擎环境。

Windows（Git Bash）：

```bash
bash build_win.sh engine
bash tools/conc_fix_regress_win.sh     # 约 70 分钟，结尾 CONC_FIX PASS/FAIL
bash tools/conc_diverge_win.sh         # 排查用：单跑参考 + 若干并发配置，只比 token，打表
```

`conc_fix_regress_win.sh` 跑 v2 4 路 / 8 路多次、带 seed 的采样、GGUF 4 路 / 8 路、
`d2_s2_ids.sh`、vseg 自检和 API 吞吐（`QWENOX_VR_RESTORE` 开 / 关对照）。GGUF 按上面“与单跑
是否一致”一节，用 `QWENOX_OCC_FORCE=4` 判定，按人数选 γ 的那次只报告。
`conc_diverge_win.sh` 的用法见文件头（`CONFIGS="base|QWENOX_OCC_FORCE=4"`、`CONC_SEEDED=1`、
GGUF 用 `MODEL_ARGS=<gguf> GGUF_MTP=<sidecar>`）。

视觉显存恢复测试不需要主模型：`python tools/kv_admission_test.py` 覆盖分配前排队、恢复、取消和持续不足；
`python tools/vision_oom_test.py --engine build/qwenox-engine-win.exe` 用真实视觉塔逐一注入 16 个 ViT
分配失败，检查正常基线与请求级错误。测试注入变量 `QWENOX_VISION_OOM_AT=1..16`（工作区第 N 次分配）
和 `QWENOX_VISION_EMBED_OOM=1`（图像 embedding）默认关闭，且每进程最多触发一次。
`QWENOX_VISION_TEST_LOW_ONCE=1` 则只让第一次 admission 显存检查失败，用于验证排队后按真实余量自动恢复。
