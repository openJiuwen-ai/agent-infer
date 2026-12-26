# 运行 Trace Replay

Replay 从请求 trace 恢复会话、Agent、请求依赖、间隔和 token 目标，向后端发送请求并记录性能证据。
它不启动原始 Agent，不执行工具或 SWE-bench 正确性测试。合成提示词回放不代表原始文本或性能完全等价。

## 准备后端

安装项目后，启动支持目标模型的 vLLM 服务。回放需要配置的推理端点；使用远程 tokenizer 时还需要
`/tokenize` 和 `/detokenize`。`/metrics` 用于采集 vLLM 前后快照，无法获取时对应证据会标记为不可用，
不会单独导致 Replay 失败。
通过 Router 访问时，在 YAML 中设置 `backend.tokenizer_base_url` 为分词服务地址，
`backend.metrics_url` 为完整的 vLLM 指标 URL。使用 `/v1/messages` 时，启动 vLLM 时加载
`agentinfer.agentcache.core.api_adapter.AgentCacheIdentityMiddleware`，以传递身份和采样参数。
具体服务参数见[接入 vLLM](integrate-vllm.md)。

如需在 Replay 期间采集 Router 工作流预测指标，请参阅 [Router 工作流预测](../reference/benchmark-config.md#router-工作流预测)。

Inferact 转换会从 `/v1/models` 和可选的 `/tokenizer_info` 发现后端 tokenizer。若同机存在对应
tokenizer 文件，并且本地与后端的原始文本和聊天模板 token ID 探针完全一致，转换和回放校准会使用
本地 tokenizer；仅在加性探测通过且消息数为已探测的 1、3、5、9 时采用增量计数，其他长度及
运行期校准始终计算完整聊天模板。无法发现或验证
本地 tokenizer 时自动回退到 `/tokenize`。vLLM 需使用 `--enable-tokenizer-info-endpoint` 才会提供
`/tokenizer_info`；服务端覆盖 chat template 时建议启用该端点。

## 回放内置样例

在仓库根目录执行，使用实际后端模型名替换 `MODEL_NAME`：

```bash
vllm bench serve --agentinfer replay \
  --config agentinfer/agentbench/configs/replay_agentinfer.yaml \
  --base-url http://127.0.0.1:8000 \
  --model MODEL_NAME --task-num 8 --max-concurrency 4 \
  --result-dir results/replay-smoke
```

结果目录必须不存在。CLI 路径相对于当前目录，YAML 路径相对于配置文件目录。
默认配置包含用于样例的合成前缀预算；换用其他录制源时需重新标定，后端上下文长度须容纳请求目标。

AgentInfer 模板使用 token-ID 提示词：配置端点为 `/v1/chat/completions`，实际请求发送到
`/v1/completions`。后端须支持流式返回输出 token IDs 和 usage。

## 回放 TraceLab

最快的运行方式是省略 `--config`，让 Replay 选择内置 TraceLab 模板并自动准备数据集：

```bash
vllm bench serve --agentinfer replay \
  --trace-type tracelab \
  --base-url http://127.0.0.1:8000 --model MODEL_NAME \
  --task-num 8 --max-concurrency 4 \
  --result-dir results/replay-tracelab-8x4
```

未提供 `--config` 时，必须显式提供 `--trace-type`、`--task-num`、`--base-url` 和 `--model`；
`--max-concurrency` 未提供时默认为 `1`，`--result-dir` 未提供时使用模板值 `replay-results`。
`task_num` 是所有 Replay 类型的必填正整数，省略、设为 `null`、`0` 或负数都会在下载或运行前报错。

除尚未实现的 `agentX` 外，`trace_path: null` 会按 `trace_type` 使用默认数据集：

- `agentinfer` 使用随 Python 包发布的 `agentinfer/agentbench/data/agentinfer_trace_requests.jsonl`；该文件包含
  8 个完整 Session，运行时由 Planner 按 `task_num` 选择或循环复用 Session。
- `inferact_codex_swebenchpro` 流式读取固定版本的 `Inferact/codex_swebenchpro_traces`，取前
  `min(task_num, 数据集记录数)` 个完整顶层 JSON 对象生成本地 JSON 数组。
- `tracelab` 下载固定版本的 TraceLab，并取前 `min(task_num, 数据集 Session 数)` 个完整 Session 及其全部 round。

Inferact 读取满 `task_num` 条完整记录后立即关闭远端响应；网络分块可能少量预读，但不会主动下载整个
源文件。子集以 JSON 数组原子写入
`~/.cache/agentinfer/datasets/inferact_codex_swebenchpro/<revision>/first-<task_num>-records.json`
（支持 `XDG_CACHE_HOME`）。已有子集直接复用；Hugging Face 已缓存的完整源文件也可离线复用。
设置 `HF_HUB_OFFLINE=1` 且没有可用缓存时明确报错。未读取的源文件后缀不参与 JSON 校验。

显式 `trace_path` 始终优先，路径无效时不会退回默认数据集。`agentX` 仍为预留入口，执行时抛出
`NotImplementedError`。

### 自动下载和选择 Session

当 `trace_type: tracelab` 且 `trace_path: null` 时，`run_replay()` 在创建结果目录之前执行以下操作：

1. 通过 Hugging Face Hub 下载 `UW-SyFI/TraceLab` 的固定版本 `v0.0.2`，源文件为
   `data/v0.0.2/syfi_coding_trace.jsonl.gz`。
2. 以 `(provider, session_id)` 作为 Session 身份，按它们在源文件中首次出现的顺序选择前
   `task_num` 个 Session。
3. 扫描完整压缩文件，把这些 Session 的全部 round 原样写入一个未压缩 JSONL。即使同一 Session 的
   round 在源文件中不连续，也不会被截断。
4. 使用临时文件和原子替换生成缓存；JSON、Provider/Session 身份无效或数据集不含 Session 时删除临时文件
   并终止。若源 Session 少于 `task_num`，保留全部源 Session，Planner 再循环取样到目标数量。

生成的 JSONL 缓存于
`~/.cache/agentinfer/datasets/tracelab/v0.0.2/first-<task_num>-sessions.jsonl`（设置
`XDG_CACHE_HOME` 时改用该缓存根目录）。非空缓存文件会被直接复用。Hugging Face 自身还会保留原始
`.jsonl.gz` 下载缓存。下载或解压失败发生在结果目录创建之前，
因此不会留下一个伪装成运行结果的目录。

显式设置 `trace_path` 时始终使用用户文件，不触发自动下载。TraceLab Converter 只接受存在的、未压缩的
`.jsonl` 文件；每行必须表示一次 LLM round，并包含 `provider`、`session_id`、`round_index`、
`input_tokens_total`、`prefix_tokens`、`newly_append_tokens`、`output_tokens`、`timing_events` 和 `tools`。

提供 `--config` 时，CLI 覆盖参数均为可选，显式参数优先于 YAML。YAML 中的相对路径以配置文件目录为
基准；CLI 路径以当前工作目录为基准。

| `--trace-type` | 内置模板 |
| --- | --- |
| `agentinfer` | `replay_agentinfer.yaml` |
| `inferact_codex_swebenchpro` | `replay_inferact.yaml` |
| `tracelab` | `replay_tracelab.yaml` |
| `agentX` | `replay_agentX.yaml` |

### 从源数据到执行计划

TraceLab 的处理顺序如下：

1. Converter 严格校验每一行，以 Provider 和 Session 分组，再按 `round_index` 排序。重复的
   `(provider, session_id, round_index)`、`round_index` 未从 0 连续递增、非法 token 数、工具结构、
   时间戳或事件结构都会使转换失败；
   缺少可用的输入/输出时间事件则记录为 timing 不可用。
2. Converter 把每个 round 写成 token 配方 IR。首轮的 `context_after` 和 `send_after` 为空；后续轮次
   两者都指向前一 round。转换时取文件中所有 Session 的 `round_index=0` 请求的最大 `prefix_tokens`，
   加 1 后写入 `convert_result/manifest.json` 的 `summary.warmup_input_tokens`。
   转换产物还包括 `convert_result/requests.jsonl`；TraceLab 不生成文本 sidecar。
3. Planner 使用 `sample_seed` 对可回放 Session 做确定性的哈希乱序，并生成 Runtime Session、请求 ID、
   后端采样 seed、依赖和发送间隔。相同源数据和配置产生相同计划身份。
4. Executor 最多并行运行 `max_concurrency` 个 Runtime Session；同一 Session 内的节点按
   `send_after` 和 `context_after` 依赖释放。

`task_num` 是最终 Runtime Session 数：

- 自动下载时先截取前 `task_num` 个源 Session，再由 Planner 对这些 Session 做确定性乱序；正常情况下
  每个源 Session 恰好回放一次。
- 数据源的可用 Session 少于 `task_num` 时，Sampler 按新的确定性乱序周期重复取样。重复实例拥有
  不同的 Runtime Session ID、请求 ID 和私有合成文本。

### 时间间隔

TraceLab 从 `timing_events` 推导每轮的输入就绪时间和输出结束时间。`interval_mode: trace` 使用前一轮
输出结束到下一轮输入就绪之间的间隔，再应用
`max(0, source_gap * trace_same_agent_gap_scale + trace_same_agent_gap_offset_seconds)`。
注意 `trace_same_agent_gap_scale` 仅缩放同 Agent（`dependency_kind == "same_agent"`）的历史间隔，不覆
盖跨 Agent 间隔；如需按统一比例缩放所有历史 trace 间隔（含跨 Agent 与延迟根请求），请设置
`trace_gap_scale`（对同 Agent trace 间隔会与 `trace_same_agent_gap_scale` 相乘后再叠加偏移）。此外，
可设置 `max_replay_idle_seconds` 对任意单条计划节点开始前的等待间隔（`effective_interval_seconds`）
施加秒级上限（同时适用于 `trace` 与 `lognormal` 模式）。该上限不约束 `timing_dependency` 计时占位
节点（缺少可回放 token 计数的历史请求）的模拟耗时（`effective_duration_seconds`）。规划阶段会分别
汇总输出超过 300 秒的计划节点前等待（区分历史 trace 间隔与 `lognormal` 抽样同 Agent 间隔，并提示对应
有效参数）以及超过 300 秒的 `timing_dependency` 模拟耗时告警（仅含总数、最大值与代表性
`runtime_request_id`，完整细节可在 `replay-plan.json` 中查询）。如果需要间隔的后续
round 无法得到有效 gap（包括缺少可用时间事件或出现负的源间隔），规划会失败。

`trace_gap_scale` 与 `max_replay_idle_seconds` 为非空时会进入 `plan_namespace`，从而改变 Runtime
Session ID、`lognormal` 间隔抽样、AgentX 输入 token 块以及后端采样 `seed`（两者均为 `null` 时生成
的计划与默认行为逐字节一致）。对比不同后端性能时，请保持这两个时间参数完全一致。

`interval_mode: lognormal` 不使用历史间隔，而是根据配置的 `p50_seconds`、`p95_seconds` 和
`p99_seconds` 拟合一个 Lognormal 分布，并按 `sample_seed`、Runtime Session 和请求身份确定性采样。
三个锚点必须满足 `p50 < p95 <= p99`，且能够在允许误差内由同一个 Lognormal 分布拟合。

### Prompt 构造、请求和失败传播

回放直接使用源 trace 的 `input_tokens_total` 和 `output_tokens` 作为每轮目标。
TraceLab 转换和计划保留 `output_tokens: 0`。当前后端不能精确执行零生成长度，执行准备阶段会明确失败，
不会将目标改成 1。AgentX 保留下文单独说明的零输出规划规则。
`prefix_tokens` 决定要复用的输入前缀；工具数量和错误数量仍只作为来源审计信息，源工具不会执行。
`newly_append_tokens` 保留为源字段；如果上一轮 token 不足，本轮实际新增长度可能大于它。

正式回放前先发送一条共享预热请求：其输入 token 数等于转换文件中所有 Session 首轮请求的最大
`prefix_tokens` 加 1，与本次抽样选中的 Session 无关。
所有 Session 首轮从这条预热输入截取指定长度的前缀，再补齐至 `input_tokens_total`。
后续轮从同 Session 上一轮的完整输入 token 和后端实际生成的输出 token 拼接后截取：

```text
实际复用长度 = min(prefix_tokens, 上一轮输入 token 数 + 上一轮输出 token 数)
实际新增长度 = input_tokens_total - 实际复用长度
```

新增 token 从指定位置分叉。预热请求单独写入 `evidence/tracelab_warmup.json`，不进入正式请求、
token、延迟和吞吐统计；服务端缓存会继续保留。TraceLab 用 `/v1/completions` 发送预先构造的
token ID 数组，以避免 Chat Template 再编码改变前缀或长度。因此 `chat_template_kwargs` 不作用于
TraceLab 的正式请求。后端必须支持 Completions 的 token ID 输入以及 `return_token_ids` 流式输出。
后端上下文窗口必须容纳预热请求以及每个请求的输入与输出目标；该上限取自 `/v1/models` 中配置模型的
`max_model_len`。若回放目标是 gRPC Router，其模型列表不含 `max_model_len`，则改从
`backend.tokenizer_base_url` 读取，前提是该地址已设置且提供同一模型；否则 Replay 会在发送预热和正式
补全请求前直接失败（预热 token ID 本身仍需经该 tokenizer 构造，因此 `/tokenize` 请求在此之前已经发出）。

Router worker 池的上限可能不一致：`tokenizer_base_url` 指向的 worker 报出的上限只对那一台成立，而
Router 可能把请求分发给上限更小的同模型 worker，那里仍会失败。请把 `tokenizer_base_url` 指向池内
**上限最小**的 worker，或确保池内所有同模型 worker 的上限相同 —— Replay 无法自行取池内最小值。

Replay 同时设置 `max_tokens` 和 `min_tokens` 为源 trace 的输出目标长度，
设置 `ignore_eos: true`，
启用流式 usage，并传递确定性的采样 seed。请求只有在 HTTP 成功、收到 SSE `[DONE]`，
且后端 usage 与实际输出 token ID 都匹配发送目标长度时才算成功。`prompt_calibration_tolerance_tokens`
对 TraceLab 必须为 `0`，`context_adjustment_mode` 不参与上述 token 级前缀构造。

`send_after` 只要求前驱结束，因此时间依赖的后继即使在前驱失败后仍可继续；`context_after` 必须获得
成功的实时回答。上下文前驱失败、请求失败或 Prompt 构造失败时，依赖该上下文的后续节点标记为
`skipped_dependency_failed`，同一 Session 中不相关的节点仍可运行。单 Session 受
`task_timeout_seconds` 限制；设为 `null` 可关闭单 Session 总超时，以便完整回放长间隔 Session。
整个运行可选地受 `run_timeout_seconds` 限制，每个 HTTP 请求受
`request_timeout_seconds` 限制。

缓存 usage 缺失不会单独终止运行，但对应缓存指标记为不可用。首轮和续接轮的缓存统计按
`context_after` 分组。保留实时回答后，实际前缀可能不同于源 trace，因此不同运行的比较不能把源
`prefix_tokens` 当作实际缓存命中目标。运行结果另记录原始前缀、实际构造的复用前缀和不足量；
若任务或请求未全部成功，运行状态标记为失败，不能把部分请求统计当作完整 Trace 回放。

## 输入与配置

提示词形态由 `replay.trace_type` 自动确定，配置模型拒绝未知字段。旧配置中的 `replay.prompt_shape` 和
命令中的 `--prompt-shape` 已不再支持。自动下载完成后，Runner 使用包含实际本地 `trace_path` 的配置副本，
因此 `manifest.json` 和 `replay-plan.json` 记录的是最终缓存路径；调用方传入的原配置对象不会被修改。

| 配置 | 含义 |
| --- | --- |
| `replay.trace_type: agentinfer` | 输入为 AgentInfer `requests.jsonl`；`trace_path: null` 时使用包内 8-Session 数据集。自动选择 `agentinfer_synthetic`。 |
| `replay.trace_type: inferact_codex_swebenchpro` | 输入为 Inferact 原始 JSON；`trace_path: null` 时下载固定版本并缓存前 `task_num` 条完整记录。自动选择 `inferact_synthetic`，要求 `interval_mode: lognormal`、零校准容差和 `/v1/chat/completions`。 |
| `replay.trace_type: tracelab` | 归一化、未压缩的 JSONL；`trace_path: null` 时自动下载并提取前 `task_num` 个完整 Session。自动选择 `tracelab_synthetic`，要求零校准容差。配置中的 Backend endpoint 为 `/v1/chat/completions`，实际 token 请求使用同一服务的 `/v1/completions`。 |
| `replay.trace_type: agentX` | 输入为嵌套 Session JSONL；使用完整 hash 块配方和 `/v1/completions` token ID 请求。源请求的 `out=0` 在回放执行时生成 1 个 token。 |
| `replay.interval_mode` | `trace` 保留历史间隔，`lognormal` 按配置的分布生成间隔。 |
| `replay.trace_same_agent_gap_scale` | 仅缩放同 Agent（`same_agent`）历史完成到下次开始的间隔（`>= 0`，默认 `1.0`），不覆盖跨 Agent 间隔。 |
| `replay.trace_gap_scale` | 可选全局历史间隔缩放系数（`>= 0`，默认 `null`），对所有 `dependency_kind` 的历史 trace 间隔生效；同 Agent trace 间隔上与 `trace_same_agent_gap_scale` 相乘。非空时会改变 `plan_namespace` 与回放输入，性能对比须固定。 |
| `replay.max_replay_idle_seconds` | 可选的单条计划节点前等待上限（秒，`>= 0`，默认 `null`），仅约束 `effective_interval_seconds`（适用于 `trace` 与 `lognormal` 模式），不截断 `timing_dependency` 模拟耗时（`effective_duration_seconds`）。非空时会改变 `plan_namespace` 与回放输入，性能对比须固定。 |
| `replay.sample_seed` | 可重复的会话抽样、间隔抽样和后端采样 seed。 |
| `replay.context_adjustment_mode` | 非 TraceLab 合成 Prompt 的上下文校准策略；TraceLab 使用上述 token 前缀规则。 |
| `experiment.task_num` | 必填正整数；Runtime Session 数，也是默认数据源最多截取的完整源 Session/记录数。 |
| `experiment.max_concurrency` | 同时运行的 Runtime Session 上限，默认 `1`。 |
| `experiment.task_timeout_seconds` | 单个 Runtime Session 的超时；`null` 表示不设置，TraceLab 示例配置默认如此。 |
| `experiment.run_timeout_seconds` | 整次 Replay 的可选超时；`null` 表示不设置。 |
| `replay.request_timeout_seconds` | 单请求超时。 |

完整字段、默认值和约束见[Replay 配置模型](../../../agentinfer/agentbench/replay/config.py)与
[AgentInfer 模板](../../../agentinfer/agentbench/configs/replay_agentinfer.yaml)。运行
`vllm bench serve --agentinfer replay --help` 查看支持的 CLI 覆盖参数。

### 回放 AgentX Hash 快照

设置 `replay.trace_type: agentX`、本地 `replay.trace_path` 和
`backend.endpoint: /v1/completions`。源文件每行是一个 Session；转换器展开主请求与子 agent 组内的请求，
保留它们共享的会话时间轴。每条请求的 `hash_ids` 表示完整输入。实时输出只用于本轮测量，不追加到下一轮。
所有 token ID 使用配置的 Backend 模型；来源模型名称保留在分析产物中，并用于隔离同一 Runtime Session
内的块。重复采样会生成独立的 Runtime Session 和块内容。
AgentX 要求 `prompt_calibration_tolerance_tokens=0`。默认值已是 `0`，AgentX YAML 无需填写；
序列化配置再次加载时，显式的 `0` 仍然有效。

转换器用 `t`、`api_time` 推断开始前最近完成的调度前驱。该关系只是时间推断，不代表已恢复父子因果；
子 agent 身份仍会传递，`blocks_parent` 设为 false。由于 AgentX 在主 agent 与子 agent 之间交替执行，
跨 agent 边界的边属于 `dependency_kind != "same_agent"`，仅设置 `replay.trace_same_agent_gap_scale`
不会缩放这类间隔。可通过 `replay.trace_gap_scale`（例如 `0.0`）缩放所有 `dependency_kind` 的历史
trace 间隔，或通过 `replay.max_replay_idle_seconds` 限制节点开始前的单条计划等待时长
（`effective_interval_seconds`），避免单条长停顿阻塞整个会话数小时；规划阶段对超过 300 秒的计划等待
会按类型汇总告警（以 `runtime_request_id` 标识代表节点，完整明细见 `replay-plan.json`）。注意修改
这两个时间参数会改变 `plan_namespace`，进而改变 AgentX 生成的输入 token 块和后端 `seed`，横向对比
后端性能时应固定这两项配置。转换结果保留零输出请求；规划时将其执行输出目标
映射为 1 个 token，发送请求和响应校验均使用该目标，分析产物中的来源输出数量仍为 0。
后端上下文窗口必须容纳选中请求的输入与规划输出目标。
`replay.max_inflight_requests` 限制每个 Runtime Session 同时在途的 AgentX 请求数。
请求到达计划释放时间并取得会话内信号量后，才读取 hash 配方和构建 token 快照，以限制同时持有的
大输入数量；完成后不保留输入快照或实时回答作为后续上下文。`scheduler_lag_seconds` 包括信号量等待
和快照构建耗时，因此实际发送时间可能晚于计划释放时间。该指标不是纯 HTTP 或后端推理耗时。

### 保留实时回答并对齐输入长度

Inferact `inferact_synthetic` 模式默认冻结已发送的历史消息（包括旧 filler），并原样保留实时 assistant
正文和独立的 `reasoning_content`。最新 user 消息不足目标长度时追加确定性 filler；超出目标时仅
裁剪该条源文本的尾部，再重新分词修正边界误差。裁剪按字符边界进行，不删除历史消息。
`context_adjustment_mode` 的历史裁剪和重置规则不适用于这一校准路径。

Inferact 默认且始终要求每个成功请求的输入 token 数精确匹配计划，无需增加模式或容差配置。
非零 `prompt_calibration_tolerance_tokens` 会在 Inferact 配置加载时报错。请删除旧配置中的非零设置，
或显式设为零；合成提示词仍支持配置容差。

若最新 user 没有任何前缀能满足目标上限、有限次后缀修复无法精确命中目标，或 token ID 校验发现校准改变了
原始/空 user 两种模板共有的前缀，请求会在发送前失败。推理响应缺少 `usage.prompt_tokens` 或
实际输入与目标不一致时，该请求也标记失败，依赖它的后续请求跳过。不会通过缩减历史来强行对齐。

`replay-execution.json` 中每轮校准记录包含 `trimmed_current_user_tokens`、
`trimmed_current_user_characters`、`preserved_prefix_tokens` 和 `backend_input_residual_tokens`。
当前源文本的裁剪不会计入 `trimmed_filler_tokens`。
`trace-record-validation.json` 的 `input_length_comparable` 只有在全部计划请求成功且后端 usage
均精确匹配计划时才为真；这是输入长度检查，不能保证 Prefix Cache 命中一致或真实任务语义不受裁剪影响。

## 检查和比较结果

检查 `manifest.json` 的状态和 `summary.json`，并保留 `requests.jsonl`、`replay-source-analysis.json`、
`replay-plan.json`、`replay-execution.json` 和 `evidence/`。单个请求或 Session 失败会记录在
`replay-execution.json` 和请求 trace 中，Runner 仍会汇总其他任务的可用结果。任一计划任务或请求
失败、缺失，都会将运行标记为 `failed` 并保留错误证据。转换失败、全局超时或资源关闭失败等
运行级异常也会导致运行失败，此时部分后续产物可能不存在。

TraceLab 和 Inferact 的转换产物都保存在结果目录的 `convert_result/` 下；Inferact 路径还会生成
`trace-record-validation.json`。

```bash
vllm bench serve --agentinfer compare \
  --baseline results/replay-baseline --candidate results/replay-candidate
```

同一条比较命令也支持已结束但失败的运行，无需额外参数。报告会自动展示失败状态、请求覆盖
情况、可用的节点错误和描述性指标。失败运行仍然是不完整的
性能样本。添加 `--json` 可查看全部运行的诊断信息；只要包含失败运行，置信区间和显著性字段
就为 `null`。产物要求见 [CLI 参考](../reference/benchmark-cli.md#compare)。

公平比较要求使用相同 trace、抽样种子、时间间隔参数（含 `trace_gap_scale` 与
`max_replay_idle_seconds`）、前缀预算、并发和部署参数。每次冷启动比较前重启服务，
并检查起始 Prefix Cache 指标。Replay 不提供任务正确性结论，详见[基准方法](../explanation/benchmark-methodology.md)。

## 调度和缓存性能回放：token-ID 模式

AgentInfer 合成负载建议使用下面的配置。内置模板保持文本接口兼容；使用自定义 YAML 时合并以下字段：

```yaml
backend:
  endpoint: /v1/chat/completions
replay:
  prompt_transport: completion_token_ids
  tokenizer_max_concurrency: 16
  prompt_calibration_tolerance_tokens: 0
  context_adjustment_mode: strict
```

也可在原命令中添加 `--endpoint /v1/chat/completions --prompt-transport completion_token_ids`。

token-ID 模式要求 `prompt_calibration_tolerance_tokens=0`。TraceLab 和 AgentX 在
`prompt_transport: auto` 下也遵循此规则；非零值会触发包含 trace 类型的错误提示。
AgentInfer 文本模式仍支持配置输入容差，Inferact 文本模式仍要求零容差。

实际推理发送到同一服务的 `/v1/completions`；后端及 Router 必须支持 token-ID 输入、
`return_token_ids` 流式输出和身份元数据。这个模式保留前缀作用域和 token 预算，不保留文本 Chat 模板语义。
`auto` 默认保留 AgentInfer/Inferact 文本路径和 TraceLab/AgentX token-ID 路径；`chat_text` 显式选择文本路径。
Inferact 不允许切换到 token-ID 模式，TraceLab 和 AgentX 不允许切换到文本模式。
AgentX 也可显式设置 `completion_token_ids`，继续使用其已有的 `/v1/completions` 配置。

AgentInfer 首轮按全局共享段、Session 段和请求私有段构造；同 Session 的不同 Subagent 共用 Session 段，
不同 Session 分别生成。续轮使用上一轮输入 IDs、实际输出 IDs 和所需填充，不对完整历史重新分词。
`strict` 的目标无法容纳历史和实际输出时失败。`adaptive` 由计划选择 `trim` 或 `reset`：
`trim` 从最近的历史请求私有填充末尾开始裁剪，保留全局/Session/工具/额外 system 段和所有实际输出，
记录 `trimmed_filler_tokens` 与 `preserved_prefix_tokens`；可裁剪内容不足时失败。
`reset` 重建根 Prompt 并明确记录。TraceLab 继续使用其源 `prefix_tokens` 规则。

全局准备阶段校验实际计划，只预加载并去重全局共享片段；零长度和不消费的片段不预加载。
其他 Prompt 数据在任务取得 `experiment.max_concurrency` 名额后准备，根 Prompt 构造完成后开始该会话的发送计时。
任务完成、失败或取消后释放私有 tokenizer 缓存及源文本缓存，完整 Prompt 由活动任务的依赖图持有。
这是按任务数限制的准备窗口，并非字节上限；单个大 Session 仍可能持有较大的历史上下文。
AgentX 保留按需快照构造：到达释放时间并取得会话内信号量后才构造。
同一缓存键的并发请求合并，tokenize、detokenize 和 count 共用 `tokenizer_max_concurrency` 上限。
共享请求不因单个等待者取消而取消；任务结束会取消剩余私有准备操作，运行结束会清理所有剩余操作。
全局准备受 `run_timeout_seconds`（未配置时使用 `request_timeout_seconds`）约束。
任务内准备受任务超时和正式执行的运行超时约束。

文本路径优先使用经后端验证的本地 tokenizer，并保留完整模板校准；不可用时使用后端计数。
没有把固定轮次开销估算视为精确计数，也没有放宽已有容差。所有模式都验证响应结束证据和实际输入/输出 usage；
文本路径仅允许配置中原有的输入容差，输出长度始终精确匹配。Messages 输入验证计入 cache creation/read tokens。
AgentInfer 和 TraceLab 的 token-ID 续轮还要求输出 IDs 类型、数量正确。
AgentX 的输入是完整源快照，只校验 usage 和流结束证据，不要求返回输出 IDs。
所需证据缺失或不匹配时请求失败。

`evidence/replay_preparation.json` 单独记录全局初始化耗时及活动任务准备策略。
吞吐测量从全局准备和起始指标采集完成后开始，到执行结束为止，包括活动任务的 Prompt 准备，不包括收尾采集。
因此分词较慢仍可能降低测得的整体吞吐；准备可能与其他任务推理重叠，不能从总耗时中直接扣除准备耗时之和。
`replay-execution.json` 的每个请求记录准备起止偏移、
`prompt_prepare_seconds`、`prompt_prepare_mode`、计划/实际发送偏移和 `scheduler_lag_seconds`。
准备计时不包含等待上下文依赖；根 Prompt 相对会话发送时钟的偏移可以为负，但准备仍在整体测量窗口内。
校准记录分别保留 `source_output_tokens`、`effective_output_tokens` 和 `backend_output_tokens`：
AgentX 原始输出为零、执行目标为一时，原始值仍记录为零。`backend_target_met` 比较后端实际用量与执行目标。

所有数据集均按任务、节点和请求事实的身份检查完整覆盖。漏请求、重复请求、失败和依赖跳过都会使顶层状态为
`failed`，命令行返回失败，并保留已生成的执行与错误证据。不完整运行不能作为成功的性能比较样本。
