# SARIA 式 DRAM 缓存与 GDS 直读

通过 vLLM 的 `OffloadingConnector` 加载 [SariaSpec](saria_vllm.py)。
调度器决定每块 KV 从哪读、往哪写，[SariaWorker](saria_worker.py) 在各张卡上执行搬运。
无需给 vLLM 或 Mooncake 打补丁。

## 两种写盘配置

两份配置仅 `eviction_threshold` 不同。它们都保留显存前缀缓存、DRAM 缓存、部分回升和双路回读。

| 配置 | 阈值 | 写入 SSD 的条件 |
| --- | ---: | --- |
| [SARIA](../../../benchmarks/saria/configs/saria.json) | 2 | 块从 DRAM 淘汰过至少一次，或观察到至少 8 次复用，再次提交保存时预写 |
| [FD](../../../benchmarks/saria/configs/fd.json) | 1 | 首次提交保存就写盘，已有或正在写入的副本跳过 |

- **写入**。新块尽量写 DRAM。参考 [SARIA §4.2](https://arxiv.org/html/2610.31169v1#S4.SS2)，
  用已淘汰次数加一与阈值比较。同一请求对同一块的复用最多计一次。
  选择性写盘可能导致只有 DRAM 副本的块在淘汰后需要重算。FD 全量写盘只覆盖 vLLM 提交的合格块。
- **回读**。vLLM 先复用显存前缀。其余连续前缀逐块优先读 DRAM，缺的块经 GDS 从 SSD 直读显存。
  两路读取不同的块，全部完成后才报告成功。回读失败时按配置重算。
- **部分回升**。参考 [SARIA §4.4](https://arxiv.org/html/2610.31169v1#S4.SS4)，
  设 DRAM 和 SSD 分别命中 D 和 S 块，输入算完后最多将
  `max(0, floor(0.4 × (D + S)) − D)` 个 SSD 命中块从显存复制到 DRAM。
  回升时保护最近 60 秒复用过的块。普通新块按 LRU 淘汰，正在读写的槽位不会被覆盖。
  同一次 `prepare_store` 的回升候选共用一次按 LRU 顺序的查找，跳过已淘汰或刚复用的块。
  后续新块仍按原策略保存到 DRAM 和 SSD。下一次调用会重新检查可用槽位。
- **配速**。参考 [SARIA §4.5](https://arxiv.org/html/2610.31169v1#S4.SS5)，
  GDS 读盘期间，单卡 DRAM 回读每批最多 4 块，目标速率上限为
  `min(dram_gbps, ingress_gbps − disk_gbps)`。默认参数为 12、12、1，单位为十进制 GB/s。
  这些是配速参数，迁移机器后应按实测带宽调整。

## 环境与限制

- 使用 Linux、CUDA 和 vLLM 0.35.0。要求单机张量并行、全注意力、单个 KV 组、每块一个文件。
  代码使用这一版 vLLM 的 CPU 传输处理器和 GDS 完成事件。升级后需重新验证。
- 运行 GPU 检查或启动服务前，用 `gdscheck -p` 确认目标文件系统和显卡支持 GDS。
  vLLM 会禁用兼容模式并在指定目录试读写。Python 缺少 `os.memfd_create` 时，
  DRAM 使用 vLLM 的每卡独立张量分配方式。
- SSD 预算按逻辑 KV 字节数计算。配额用完后停止接收新键，暂未实现 SSD 淘汰或重启后恢复索引。
  重置外部缓存也会保留已经预留的盘上空间。每个引擎、每轮对照都应使用独立空目录。
- 默认没有额外日志。可将 `SARIA_TRACE_DIR` 指向事先建好的目录，按进程记录分层读写、回升和传输结果。

## 启动服务

以下命令均从仓库根目录执行。先在独立的 vLLM 0.35.0 环境中安装本项目。

```bash
python -m pip install -e '.[dev]'
```

设置 `MODEL` 为模型名或本地路径，`SSD_DIR` 为 GDS 可用的父目录。
示例使用 Qwen3-Coder-30B-A3B-Instruct-FP8，TP 为 2，每卡 12 GiB 显存 KV。
两份 JSON 均为整机 24 GiB DRAM、256 GiB SSD。显存预算通过 vLLM 参数单独指定。

```bash
: "${MODEL:?Set MODEL}" "${SSD_DIR:?Set SSD_DIR}"
MODE=saria  # 改成 fd 即可全量写盘
mkdir -p "$SSD_DIR"
CACHE_DIR="$(mktemp -d "$SSD_DIR/$MODE.XXXXXXXX")"
KV_CONFIG="$(python - "$MODE" "$CACHE_DIR" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads((Path("benchmarks/saria/configs") / f"{sys.argv[1]}.json").read_text())
config["kv_connector_extra_config"]["root_dir"] = str(Path(sys.argv[2]).resolve())
print(json.dumps(config))
PY
)"
python -m vllm.entrypoints.cli.main serve "$MODEL" \
  --tensor-parallel-size 2 --kv-cache-memory-bytes 12884901888 \
  --block-size 64 --max-model-len 118784 --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --async-scheduling --enable-prefix-caching \
  --prefix-caching-hash-algo sha256 --no-enable-extensible-kv-cache \
  --enable-request-id-headers --enable-prompt-tokens-details \
  --kv-transfer-config "$KV_CONFIG"
```

JSON 的默认 `root_dir` 为相对路径 `./kv-cache`。上面的命令会覆盖它，退出服务后保留本轮目录。

## 验证

单元测试使用 vLLM 0.35.0 的配置工厂和调度器接口，不加载模型、不分配 GPU 缓存。

```bash
python -m pytest -q tests/agentcache/test_saria.py
```

GPU 检查各自创建临时目录并在退出时清理。单卡逐字节检查不需要模型。
双卡检查使用上述模型，要求 `gds_stats` 在 PATH 中或通过 `--gds-stats` 指定。
如已设置 `CUFILE_ENV_PATH_JSON`，该配置应开启 `profile.cufile_stats=3` 并禁用兼容模式。

```bash
python -m benchmarks.saria.bytecheck --ssd-dir "$SSD_DIR"
benchmarks/saria/smoke.sh --model "$MODEL" --ssd-dir "$SSD_DIR" --mode saria
benchmarks/saria/smoke.sh --model "$MODEL" --ssd-dir "$SSD_DIR" --mode fd
```

- [逐字节检查](../../../benchmarks/saria/bytecheck.py) 将 8 层随机数据写入两层，再清零显存并倒序读回。
  覆盖纯 DRAM、纯 GDS 和两种交错读取，四组的 `mismatches` 都应为零。
- [双卡检查](../../../benchmarks/saria/smoke.py) 通过私有 Unix 套接字启动临时服务。
  仅在检查中将 DRAM 缩至 768 MiB、SSD 缩至 4 GiB。每块 64 token，两卡合计 6 MiB。
  依次发送 A、B、A、C、A、A，每条生成 1 个 token 并读到 `[DONE]`，请求间只清显存前缀。
  第三条在 SARIA 下重算并预写，在 FD 下直接读盘。最后两条的 DRAM / SSD 命中应为
  32 / 96 块和 51 / 77 块。脚本核对首个 token、回升数量、每卡 cuFile 读写量和 POSIX 回退计数。

## Phase 2 实验配置

[fd_phase2.json](../../../benchmarks/saria/configs/fd_phase2.json) 在 FD 上增加
`kv_connector_extra_config.gds_scheduler`。上面的服务示例设置 `MODE=fd_phase2` 即可使用。
删除整个 `gds_scheduler` 或使用 `fd.json` 即可回到原生共享池。

- 每个 TP rank 的 `gds_max_io_threads` 为读线程数，默认 32。
  `gds_scheduler.write_threads` 为独立写池大小，实验取 32。
- 每张卡从读文件提交到所有读文件完成，写入按 `writes_during_reads` 限制并发，实验取 2。
  该值必须是 1 到写线程数之间的整数。设为写线程数可单独观察拆池的效果。
  已进入文件操作的写入会自然完成，因此读任务刚到达时可能短暂超过限制。
- 写线程等待 CUDA ready 后按取号顺序申请许可。持续有读时仍保留写入进度，
  队列和在途读取均清空后恢复全部写并发。每个文件沿用原生 cuFile 调用和 Future，
  整批文件结束后再与 DRAM 路径汇合，保留 vLLM 对显存块复用的同步约束。
  `saria-h2d` 和 DRAM 配速参数不变。
- 实验配置沿用 vLLM 的默认值 `sync_load_budget_bytes=0`。若显式开启同步回填，
  vLLM 标为 `expedited` 的任务使用单独的 DRAM 传输处理器、CUDA 流及 GDS 读线程，
  跳过普通 DRAM 配速等待。紧急读取仍计入在途读取，并等待所有通道完成。
  未配置 `gds_scheduler` 时，普通读写仍共用原来的文件线程池。

设置 `SARIA_TRACE_DIR` 后，拆池模式每个磁盘任务在每张卡输出一条 `file_batch`，
携带 `req`、`job`、`rank`、`load`。每个文件的 `rows` 数组按顺序记录提交、线程开始、
CUDA ready 等待结束、文件函数开始、文件函数结束、字节数、写许可状态。
前五项使用 `time.monotonic_ns()`，写许可状态为 [已放行写数, 未完成读数]，读操作为 null。
失败时结合 `channel_done.success` 检查，异常文件的时间点可能不完整。
文件函数耗时含打开文件、注册、cuFile 调用和关闭等开销。
各卡及文件间存在并行，按时间区间并集统计忙碌时长，排队和执行也可能重叠。

[phase2_hooks.py](../../../benchmarks/saria/phase2_hooks.py) 提供可选的单引擎调度打点。
实验的进程级导入钩子在 `TARGETS` 中的模块完成加载时调用 `install(module, wrap, emit)`。
`wrap` 负责把原函数作为首参数传给钩子，`emit` 记录事件名、请求 ID、时间及附加字段。
等待原因按调度步观察，连续相同的原因合并为 `wait_span`。
`hbm` 表示本请求申请失败，`behind_hbm` 表示本轮调度在其他请求申请失败时中止。
`prefill_execute` 记录主机侧的模型执行调用，异步执行下不等同于 GPU 内核运行时间。

```bash
python -m pytest -q tests/agentcache/test_saria.py tests/agentcache/test_saria_gds.py
python -m benchmarks.saria.bytecheck --split --ssd-dir "$SSD_DIR"
benchmarks/saria/smoke.sh --model "$MODEL" --ssd-dir "$SSD_DIR" --mode fd_phase2
```

从仓库根目录启动单引擎服务时，可按下面的方式开启这些钩子。
只把 `profiling` 目录加到当前服务进程的搜索路径，并在服务命令中增加
`--middleware recv_trace.ReplayArrival`。客户端传入 `X-Request-Id: agentx-replay-<UUID>`
以关联前端到调度器的时间线。进程启动后检查 `events-*.jsonl` 中的
`hook_installed` 和 `hook_error`，并用 `worker_ready` 核对实际后端与模块路径。

```bash
TRACE_DIR="$(mktemp -d)"
KV_TRACE_DIR="$TRACE_DIR" SARIA_TRACE_DIR="$TRACE_DIR" \
  PYTHONPATH="$PWD/benchmarks/saria/profiling:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  python -m vllm.entrypoints.cli.main serve "$MODEL" \
  --middleware recv_trace.ReplayArrival --enable-request-id-headers \
  --tensor-parallel-size 2 --kv-cache-memory-bytes 12884901888 \
  --block-size 64 --max-model-len 118784 --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --async-scheduling --enable-prefix-caching \
  --prefix-caching-hash-algo sha256 --no-enable-extensible-kv-cache \
  --enable-prompt-tokens-details --kv-transfer-config "$KV_CONFIG"
```

## 复用 DRAM 副本异步写盘

[fd_dram.json](../../../benchmarks/saria/configs/fd_dram.json) 在 Phase 2 的基础上设置
`gds_scheduler.write_from_dram=true`。省略该字段或设为 `false` 可恢复原来的双路保存。
新路径仍用 GDS 回读 SSD，保留同一套全量写入策略、读优先写入限流和 DRAM 回填配速。

1. 每张卡先将 KV 复制到本次计划分配的 DRAM 槽位。原生 D2H 完成事件确认后，
   Worker 的 `wait()` 即可放行显存复用。同步回填任务仍须全部完成才能使用显存。
2. 写线程直接从这些槽位按层调用 `O_DIRECT` 和 `pwrite`，写到临时文件并原子重命名。
   不额外分配整块缓冲。仅支持单块文件、各层页大小相同、行地址和页大小按 4 KiB 对齐的布局。
3. 两卡写入成功后，调度器通过 `get_finished()` 的汇总结果提交缓存。
   在此之前 DRAM 槽位不进 LRU，新副本不可命中。失败时不发布该批副本。
   缓存重置须等旧任务完成，关闭时先排空写池再释放 DRAM。
4. 当一个任务中有需要写盘的块未分配到本次复制的 DRAM 槽位时，
   整个任务沿用原 GDS 写入并等待完整传输，记录 `gds_store_fallback`。
   这可避免占用额外 DRAM 或漏写。测量中须单独核对该计数及 cuFile 写入增量。

`channel_done` 的 `host` 表示复制完成，`disk` 表示文件任务完成。
DRAM 写盘的 `io_submit` 在复制完成后才发出，文件行中无需再次等待 CUDA。
cuFile 只统计 GDS 调用，DRAM 写入量可由成功的写文件事件、最终文件大小交叉校验。
双卡测试按每卡独立的 cuFile 快照差值检查，初始化探测不计入回放。

```bash
python -m pytest -q tests/agentcache/test_saria{,_gds,_profile,_dram}.py
python -m benchmarks.saria.bytecheck --dram-write --ssd-dir "$SSD_DIR"
benchmarks/saria/smoke.sh --model "$MODEL" --ssd-dir "$SSD_DIR" --mode fd_dram
```

逐字节测试会暂停 SSD 写入，在显存可复用后立刻覆盖原数据，再允许写盘并检查四种回填路径。

## 两卡复制完成后即可读取 DRAM

[fd_dram_early.json](../../../benchmarks/saria/configs/fd_dram_early.json)
在 `fd_dram.json` 上仅改用 [EarlyDramConnector](early_connector.py)。
原来的 `fd_dram.json` 仍会等写盘结束才开放 DRAM 读取。两个配置共用 `SariaSpec`，
读写线程数、全量写入、保护时间、回升目标、DRAM 配速以及无槽位时的 GDS 直写策略相同。

- Worker 在本卡 D2H 成功后，通过 vLLM 已有的 Worker 元数据附带任务 ID 和卡号。
  调度器按任务合并跨调度步的卡号，不把重复报告当成新的卡。全部 TP 卡就绪后，
  该任务的 DRAM 副本可读。复制失败或只完成了一部分卡时不会开放。
- 此时槽位仍由保存任务占用。并发回填增加读者计数，保存和所有读者均结束才重新加入 LRU。
  即使读者先结束也不能覆盖写盘源数据。磁盘文件仍须等待所有卡的最终成功确认才能命中。
  如果只有写盘失败，已在所有卡验证复制成功的 DRAM 数据仍然有效。
- 重置时清空未完成的复制通知。沿用原生重置屏障，在在途读写全部结束前不重用旧槽位。
  新增元数据不代替原生的任务完成、失败统计或显存复用检查。
- `dram_ready` 表示调度器收到所有卡的成功通知，`load_plan.early_jobs` 按尚未最终确认的
  保存任务 ID 记录本次命中的块数。最终确认可能晚于物理写入结束，精确判断读写重叠时
  还应与两卡的 `file_batch` 时间戳比对。

```bash
python -m pytest -q tests/agentcache/test_saria{,_gds,_profile,_dram,_early}.py
python -m benchmarks.saria.bytecheck --dram-write --ssd-dir "$SSD_DIR"
benchmarks/saria/smoke.sh --model "$MODEL" --ssd-dir "$SSD_DIR" --mode fd_dram_early
```

逐字节校验在故意阻塞写盘的阶段额外从同一 DRAM 槽位回填已经清零的显存，再放行写盘并校验各条回填路径。

## GPU 回归测试

在具备两张 L20 和 NVMe GDS 的环境中，将 `gdscheck` 和 `gds_stats` 加入 `PATH`。
`SSD_DIR` 指向已存在、可写且支持 GDS 的临时目录，`MODEL` 使用上面的模型路径。

```bash
SARIA_GDS_SSD_DIR="$SSD_DIR" SARIA_GDS_MODEL="$MODEL" \
  python -m pytest -sv -rs tests/e2e/function/test_saria_gds_e2e.py
```

该套件分别校验读写分离、DRAM 写盘和同步回填的传输内容，并运行三种配置的双卡冒烟测试。
Buildkite 的 nightly 流水线仅在设置 `SARIA_GDS_SSD_DIR` 时申请双卡，路径须在测试容器内可用。
未配置 `SARIA_GDS_MODEL` 时只做逐字节校验。设备或工具缺失会显示跳过原因，
实际目录的 GDS 直传探测失败、传输异常或内容不一致均会导致测试失败。
