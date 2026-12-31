# 基准命令行参考

AgentInfer 安装的 `vllm` 入口仅在参数中出现 `bench serve --agentinfer` 时调用 BenchKit。以下命令均使用前缀：

```text
vllm bench serve --agentinfer
```

未列出的 `vllm` 命令会原样委托给上游 vLLM CLI。

AgentInfer 同时安装 `agentinfer-bench` 作为同一组 BenchKit 子命令的补充入口。当 `vllm` 脚本不可靠时使用它：
上游 vLLM 也声明了名为 `vllm` 的 console script，两个包中后安装的一方会覆盖先安装的脚本。以下示例保留默认的
`vllm bench serve --agentinfer` 前缀；补充入口只需把该前缀替换为 `agentinfer-bench`：

```text
# 默认入口
vllm bench serve --agentinfer compare --baseline DIR [DIR ...] --candidate DIR [DIR ...] [OPTIONS]
# 补充入口
agentinfer-bench compare --baseline DIR [DIR ...] --candidate DIR [DIR ...] [OPTIONS]
```

只有隐式 `run` 不同。经 `agentinfer-bench` 时参数不会被改写，因此必须显式给出 `run`；
`vllm bench serve --agentinfer` 在 `--agentinfer` 后没有 BenchKit 命令时仍会补上 `run`。其他子命令两个入口行为一致。

运行后的精度评测使用 `evaluate --result-path RUN_DIR [--config YAML] [--output-dir DIR]`；
逐题回归比较使用 `compare-correctness --baseline JSON --candidate JSON`，不允许任务退化。
省略 `--output-dir` 时，在源运行的 `evaluations/` 下创建唯一目录；已有目标目录不覆盖。
配置文件可选，默认使用当前 Python 环境；该环境需要安装 `swebench==4.1.0`。
配置、产物和退出码见[验证 SWE-bench 精度](../how-to/run-benchmark.md#验证-swe-bench-verified-任务精度)。

## `prepare`

准备基准数据集输入。

```text
vllm bench serve --agentinfer prepare swebench [--output-dir PATH]
```

| 参数 | 必需 | 说明 |
| --- | --- | --- |
| `dataset` | 是 | 填写插件 ID，例如 `terminalbench` 或 `workspacebench`。别名 `swebench` 对应 `swebench_verified`。 |
| `--config PATH` | 否 | Workspace-Bench 或标准插件的运行配置。命令行 `--output-dir` 优先于 `dataset.output_dir`。 |
| `--output-dir PATH` | 否 | SWE-bench 默认使用当前目录下的 `data/swebench`，Terminal-Bench 和 Workspace-Bench 默认使用仓库根目录下的 `agentinfer/agentbench/data/<dataset>`。标准插件默认使用 `.cache/agentbench/<dataset>`。显式传入的相对路径按当前工作目录解析。 |
| `--with-images` | 否 | 仅 Terminal-Bench：准备解题和评分镜像，支持在完整且版本匹配的数据目录上追加。 |
| `--task-nums INT` | 否 | 仅 Terminal-Bench：累计准备 `all.txt` 中前 N 题的镜像，N ≥ 1，须搭配 `--with-images`。省略时准备全部，不裁剪索引。 |

Terminal-Bench 可在原目录续传本工具标记的中断导出。加 `--with-images` 时可复用同版本的完整任务
数据。首次导出使用空目录。新索引的任务路径相对索引文件解析，同时兼容已有绝对路径。
运行时配置和结果说明见 [运行 Terminal-Bench](../how-to/run-benchmark.md#运行-terminal-bench-410)。

## 评测基准插件

在运行配置中将 `dataset.name` 设为插件 ID，或通过 `run --dataset-name ID` 覆盖。
使用外部插件时，将 `AGENTBENCH_PLUGIN_ROOT` 设为包含 `ID/plugin.yaml` 的绝对目录。
插件代码拥有运行评测的用户权限，请只使用可信目录。

在声明文件中填写 `api_version: 1`、版本、支持的环境、Agent 与 Profile 组合、交付要求和评分模式。
标准插件可在声明文件中映射 JSONL 字段。需要自定义数据准备、选题或交付规则时，
在 `benchmark.py` 中继承 `BenchmarkPlugin`。具体方法见[插件接口说明](../../../skills/agentbench-add-benchmark/references/contract.md)。

```bash
export AGENTBENCH_PLUGIN_ROOT="$PWD/plugins"
agentinfer-bench prepare notes_demo --config plugins/notes_demo/configs/run.yaml
agentinfer-bench run --config plugins/notes_demo/configs/run.yaml --task-num 1 --result-dir ./run-notes
```

文件交付任务可以向 Claude Code 和 ZCode 传入插件提示词，并关闭 Git 补丁导出。这两个运行时拒绝自定义 `sandbox_python` 目录。
缺失的交付物记录在 `tasks/<id>/delivery.json`。选择 `none` 时只检查交付情况，选择 `inline` 时在运行命令中加入
`--with-correctness`。选择 `post_run` 时可使用 `agentinfer-bench evaluate --result-path ./run-notes --config EVAL_YAML` 进行后评测。

## `run`

加载严格校验的 YAML 配置并运行一次基准。

```text
vllm bench serve --agentinfer run --config PATH [OVERRIDES]
```

| 参数 | 类型或取值 | 映射字段 |
| --- | --- | --- |
| `--config PATH` | 文件路径，可选 | 配置文件 |
| `--with-correctness` | 默认关闭 | 启用对应数据集的官方评分 |
| `--evaluation-config PATH` | 文件路径，可选 | SWE-bench 评测配置或 Workspace-Bench 裁判配置，需同时指定 `--with-correctness` |
| `--task-num INT` | `>= 1` | `experiment.task_num` |
| `--result-dir PATH` | 目录路径 | `experiment.result_dir` |
| `--max-concurrency INT` | `>= 1` | `experiment.max_concurrency` |
| `--timeout INT` | 秒，`>= 1` | `experiment.task_timeout_seconds` |
| `--dataset-name NAME` | 数据集名称 | `dataset.name` |
| `--index-path PATH` | 文件路径 | `dataset.index_path` |
| `--output-dir PATH` | 目录路径 | `dataset.output_dir`，Workspace-Bench 准备好的数据目录。 |
| `--selection-path PATH` | 文件路径 | `dataset.selection_path`。Workspace-Bench 始终使用 `task-lists/all.txt`，用 `--task-num N` 取前 N 个实例。 |
| `--agent-type {claude,jiuwenswarm,dsh}` | 枚举 | `agent.type` |
| `--agent-profile PROFILE` | 枚举 | `agent.profile` |
| `--agent-executable PATH` | 路径或命令名 | `agent.executable` |
| `--context-window INT` | `>= 1` | `agent.context_window` |
| `--max-tokens INT` | `>= 1` | `agent.max_tokens` |
| `--base-url URL` | HTTP URL | `backend.base_url` |
| `--model NAME` | 字符串 | `backend.model` |
| `--endpoint PATH` | API 路径 | `backend.endpoint` |

配置优先级为内置默认值、YAML、显式 CLI 覆盖。Workspace-Bench 的 `dataset.output_dir` 若为自定义相对路径，
在代码仓内以仓库根目录为基准，在仓库外以当前工作目录为基准。
其他 YAML 相对路径以 YAML 文件目录为基准，CLI 相对路径以当前工作目录为基准。未知 YAML 字段会被拒绝。
Router 使用 `--base-url` 指向透明转发端点，`--metrics-url` 指向 vLLM 指标端点。

DSH 和 ZCode 会使用这些 Agent token 预算。`--context-window` 应与模型服务的上下文上限一致。
未传入参数时沿用 YAML 值或内置默认值。Claude Code 通过自身环境变量配置 token 预算。

Terminal-Bench 的 `run` 默认跳过评分，加 `--with-correctness` 时启用 Harbor 逐题评分。
批次执行结束后，如果请求了评分却没有任何有效奖励，命令返回 1。有效奖励可以为 0。
返回 0 时仍可能只有部分题目获评，具体比例见 `correctness.json` 的 `evaluation_coverage`。
比较 Terminal-Bench 运行时，若两侧评分模式不同或无法确认，`compare` 仅以诊断数据展示任务耗时、整轮耗时和吞吐量。

SWE-bench 开启 `--with-correctness` 后，评测配置在运行前校验，默认使用当前 Python 环境和标准评测参数。
运行配置与评测配置独立；运行正常结束后，将实际产物目录交给评测器，结果写入 `evaluations/` 下的唯一目录。
运行异常或中断时跳过自动评测并保留原始失败；正常评分返回 0（含 unresolved），评测错误返回 1，
配置错误返回 2，评测中断返回 130。部分任务失败不会阻止其余 completed 任务入评；无 completed 任务时返回 1。
用法和环境要求见[验证 SWE-bench 精度](../how-to/run-benchmark.md#验证-swe-bench-verified-任务精度)。

## Workspace-Bench 的 `evaluate`

`evaluate --result-path RUN_DIR [--config YAML] [--output-dir DIR]` 根据 `manifest.json` 中的
`config.dataset.name` 选择裁判。Workspace-Bench 裁判 YAML 支持 `baseUrl`、`model`、`apiKey`，以及可选的
`model_name` 和 `timeout_seconds`（每题默认 3600 秒）。未传 YAML 时可以同时设置 `JUDGE_BASE_URL`、
`JUDGE_MODEL` 和 `JUDGE_API_KEY` 提供连接配置。全部选中任务获评时退出码为 0，评分不完整时为 1。

在其他机器上重新评测时，请将准备好的数据集挂载到运行时记录的绝对路径。只复制结果目录会导致裁判找不到原始任务输入。
构建裁判镜像时可用 `--build-arg UPSTREAM_URL=<镜像仓库地址>` 指定 Workspace-Bench 镜像仓库。
Dockerfile 仍按固定的提交版本拉取源码。

## `summarize`

将一个或多个已完成运行的 `summary.json` 合并为 CSV。

```text
vllm bench serve --agentinfer summarize RUN_DIR [RUN_DIR ...] [--output-csv CSV]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `RUN_DIR` | 无，至少一个 | 已完成的结果目录。 |
| `--output-csv CSV` | `combined-summary.csv` | 输出 CSV 路径。 |

## `compare`

比较一组基线运行和一组候选运行。

```text
vllm bench serve --agentinfer compare --baseline DIR [DIR ...] --candidate DIR [DIR ...] [OPTIONS]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--baseline DIR [DIR ...]` | 无，必需 | 一个或多个已完成的基线目录。 |
| `--candidate DIR [DIR ...]` | 无，必需 | 一个或多个已完成的候选目录。 |
| `--confidence FLOAT` | `0.95` | 统计报告使用的置信水平。 |
| `--json` | `false` | 输出机器可读 JSON，而非文本报告。 |

比较默认支持状态为 `completed` 或 `failed` 的已结束运行，无需额外参数。
仍要求结束时间、有效的 summary 和 manifest 格式，以及一致的运行标识和生命周期状态。
尚在运行或缺少 summary 的目录仍不能比较。

只要包含失败运行，报告就仅供诊断：展示状态、可用的请求覆盖信息、错误和描述性指标。
JSON 中 `metadata.diagnostic_only=true`，每次运行的诊断信息分别位于
`metadata.baseline_runs` 和 `metadata.candidate_runs`。由于实际执行的请求集合可能不同，
置信区间和显著性字段为 `null`；缺失的计划请求数保持未知。Replay 节点错误从
`replay-execution.json` 读取，文本报告每次运行最多展示五条，JSON 保留全部条目。
比较过程不会修改原始产物。

运行步骤见[运行基准测试](../how-to/run-benchmark.md)，配置字段见[基准配置参考](benchmark-config.md)。

## 其他参数与 Replay

`run` 可省略 `--config`，此时使用模型默认值。
`run --metrics-url URL` 指定完整的 vLLM 指标端点。`summarize --output-figs-dir PATH` 输出分布图。

```bash
vllm bench serve --agentinfer replay --config agentinfer/agentbench/configs/replay_agentinfer.yaml --task-num 8
vllm bench serve --agentinfer replay \
  --trace-type tracelab \
  --task-num 8 --max-concurrency 4 \
  --base-url http://127.0.0.1:8000 --model MODEL_NAME
vllm bench serve --agentinfer replay --help
```

`replay` 的 CLI 覆盖参数由配置 schema 派生，与 YAML 字段一一对应：

| 参数 | 类型或取值 | 映射字段 |
| --- | --- | --- |
| `--task-num INT` | `>= 1` | `experiment.task_num` |
| `--result-dir PATH` | 目录路径 | `experiment.result_dir` |
| `--max-concurrency INT` | `>= 1` | `experiment.max_concurrency` |
| `--task-timeout-seconds INT` | 秒，`>= 1` | `experiment.task_timeout_seconds` |
| `--run-timeout-seconds INT` | 秒，`>= 1`；省略表示不设总超时 | `experiment.run_timeout_seconds` |
| `--base-url URL` | HTTP URL | `backend.base_url` |
| `--metrics-url URL` | HTTP URL | `backend.metrics_url` |
| `--tokenizer-base-url URL` | HTTP URL；省略时回退到 `backend.base_url` | `backend.tokenizer_base_url` |
| `--model NAME` | 字符串 | `backend.model` |
| `--endpoint PATH` | `/v1/chat/completions`、`/v1/completions` 或 `/v1/messages` | `backend.endpoint` |
| `--api-key-env NAME` | 环境变量名 | `backend.api_key_env` |
| `--trace-type NAME` | `agentinfer`、`inferact_codex_swebenchpro`、`agentX` 或 `tracelab` | `replay.trace_type` |
| `--trace-path PATH` | 文件路径；省略时使用对应默认数据集 | `replay.trace_path` |
| `--trace-same-agent-gap-scale FLOAT` | `>= 0`（仅同 Agent 间隔） | `replay.trace_same_agent_gap_scale` |
| `--trace-same-agent-gap-offset-seconds FLOAT` | 有符号秒 | `replay.trace_same_agent_gap_offset_seconds` |
| `--trace-gap-scale FLOAT` | `>= 0`（所有历史 trace 间隔） | `replay.trace_gap_scale` |
| `--max-replay-idle-seconds FLOAT` | 秒，`>= 0`（仅节点前等待） | `replay.max_replay_idle_seconds` |
| `--interval-mode NAME` | `trace` 或 `lognormal` | `replay.interval_mode` |
| `--sample-seed INT` | 整数 | `replay.sample_seed` |
| `--prompt-transport NAME` | `auto`、`chat_text` 或 `completion_token_ids` | `replay.prompt_transport` |
| `--context-adjustment-mode NAME` | `strict` 或 `adaptive` | `replay.context_adjustment_mode` |
| `--context-micro-trim-max-tokens INT` | `>= 0` | `replay.context_micro_trim_max_tokens` |
| `--context-micro-trim-max-ratio FLOAT` | `0` 到 `1` | `replay.context_micro_trim_max_ratio` |
| `--prompt-calibration-tolerance-tokens INT` | `0` 到 `8` | `replay.prompt_calibration_tolerance_tokens` |
| `--request-timeout-seconds INT` | 秒，`>= 1` | `replay.request_timeout_seconds` |

`backend.chat_template_kwargs`、`replay.interval_lognormal` 等结构化字段暂不支持 CLI 覆盖，
请在 YAML 中配置。提供 `--config` 时，其他 Replay 覆盖参数均为可选。未提供时，Replay 根据 `--trace-type`
选择内置模板，
并要求显式提供 `--trace-type`、`--task-num`、`--base-url` 和 `--model`；`--max-concurrency` 默认为 `1`。
AgentInfer、Inferact 或 TraceLab 内置模板的 `trace_path` 为 `null` 时会使用对应默认数据集；Inferact 和
TraceLab 下载固定版本，并最多缓存前 `task_num` 个完整记录或 Session。显式 `--trace-path` 会覆盖默认
数据源。详见
[回放指南](../how-to/run-trace-replay.md)。
