# 基准配置参考

BenchKit 使用 Pydantic 严格校验 YAML。所有章节都有默认值，未知章节或字段会导致配置加载失败。配置优先级为
内置默认值、YAML、显式命令行覆盖。

## 完整示例

```yaml
experiment:
  task_num: null
  result_dir: results
  max_concurrency: 1
  task_timeout_seconds: 3600
  run_timeout_seconds: null
  patch_flush_seconds: 15
  cleanup_timeout_seconds: 10.0
  prompt_delivery_timeout_seconds: 30

dataset:
  name: swebench_verified
  index_path: data/swebench/instances.jsonl
  selection_path: data/swebench/task-lists/default.txt
  cache_dir: data/swebench/repo-cache

agent:
  type: claude
  profile: single
  executable: claude
  tmux_startup_seconds: 2.0
  terminal_capture_interval_seconds: 30

backend:
  type: vllm
  base_url: http://127.0.0.1:8000
  model: Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8
  endpoint: /v1/messages
  api_key_env: null

request_proxy:
  listen_url: http://127.0.0.1:0
  request_timeout_seconds: 3600
  startup_timeout_seconds: 120.0
  shutdown_timeout_seconds: 30.0
```

## `experiment`

| 字段 | 默认值 | 约束和含义 |
| --- | --- | --- |
| `task_num` | `null` | 选中列表中的前 N 个任务；整数必须 `>= 1`，`null` 表示全部。 |
| `result_dir` | `results` | 新运行的输出目录；目录不得已存在。 |
| `max_concurrency` | `1` | 并发 Agent 会话数，必须 `>= 1`。 |
| `task_timeout_seconds` | `3600` | 单任务超时，必须 `>= 1`；CLI 参数为 `--timeout`。 |
| `run_timeout_seconds` | `null` | 整次运行超时；整数必须 `>= 1`，`null` 表示不另设总超时。 |
| `patch_flush_seconds` | `15` | 周期性写出补丁的间隔，必须 `>= 0`。 |
| `cleanup_timeout_seconds` | `10.0` | DSH 退出后日志收集、写入等待及补丁导出的总预算，必须为有限正数，仅支持 YAML 配置。 |
| `prompt_delivery_timeout_seconds` | `30` | 等待提示词送达 Agent 的超时，必须 `>= 1`。 |

DSH 将清理预算耗尽记录为 `cleanup_timeout`，保留已有的任务超时或取消原因，并将清理详情写入 `dsh-run-status.json`。日志较大或存储较慢时可增大预算；任务成功仍要求会话证据通过校验。

## `dataset`

| 字段 | 默认值 | 约束和含义 |
| --- | --- | --- |
| `name` | `swebench_verified` | 当前唯一支持的数据集名称。 |
| `index_path` | `data/swebench/instances.jsonl` | SWE-bench JSONL 元数据。 |
| `selection_path` | `data/swebench/task-lists/default.txt` | 按行排列、保持顺序的任务 ID。 |
| `cache_dir` | `data/swebench/repo-cache` | 多任务共享的 Git 仓库缓存目录。 |

## `agent`

| 字段 | 默认值 | 约束和含义 |
| --- | --- | --- |
| `type` | `claude` | `claude`、`jiuwenswarm`、`dsh` 或 `zcode`。 |
| `profile` | `single` | Claude/DSH/ZCode：`single` 或 `plan-subagent`；JiuwenSwarm：`agent.code.normal` 或 `team.code.normal`（兼容 `code.normal`、`code.team`）。 |
| `executable` | `claude` | Agent CLI 命令名或路径。 |
| `tmux_startup_seconds` | `2.0` | tmux 会话启动等待时间，必须 `>= 0`。 |
| `terminal_capture_interval_seconds` | `30` | 终端证据采集间隔，必须 `>= 1`。 |
| `context_window` | `262144` | DSH/ZCode 模型上下文容量；须与实际后端一致，仅支持 YAML 配置。 |
| `max_tokens` | `8192` | DSH/ZCode 输出容量；须与实际后端一致，仅支持 YAML 配置。 |
| `max_subagents` | `1` | ZCode plan-subagent 统计每任务接受的子 Agent 启动次数，失败也计入。JiuwenSwarm 统计每任务成功启动的子 Agent 次数，包含队员和后代。 |
| `max_concurrent_subagents` | `1` | ZCode plan-subagent 和 JiuwenSwarm 每任务子 Agent 并发上限。JiuwenSwarm 只统计正在执行模型或工具工作的子 Agent。不得超过 `max_subagents`。 |
| `plugins` | `[]` | 仅 DSH 支持。在每个任务独立 `DSH_HOME` 初始化阶段自动准备并加载的插件列表。 |

Claude 的 `plan-subagent` 使用 `bypassPermissions`。仅应在非 root 用户或经过批准的 Claude Code 权限环境中启用。

### DSH 任务级插件（`agent.plugins`）

`agent.plugins` 的每项支持字符串简写或结构化对象（严格校验字段 `id`、`path`、`package`、`install`、`config`）：

- `path`：本地 `.mjs`/`.js`/`.cjs` 文件或插件目录（按 `package.json` 的 `exports`/`module`/`main` 或
  `index.{mjs,js,cjs}` 解析入口）。BenchKit 会把插件复制到 `<task_dir>/dsh-home/plugins/<id>/`，
  并通过 `agentbench.patch.yml` 的 Cordis `- insert:` 挂载，保证并发任务互不干扰。
- `package`：可直接引用 DSH 内置包。外部包需配合 `install` 安装到任务的 headless 配置中。
  单独使用 `install` 时，只有在 `dsh.bundle.patch` 中声明入口的包才会自动启用。插件 ID 不得与初始配置重复。
- `install`：初始化阶段在任务独立 `DSH_HOME` 内执行 `dsh plugin --profile headless add <spec>` 安装的插件规格
  （如 `link:./my-plugin`、`file:./pkg.tgz`、`github:owner/repo#ref` 或带版本号的 npm 包规格）。
  本地 `link:` 与 `file:` 目标同样按任务隔离复制后再安装。可与 `package` 组合使用，或在显式提供 `id` 时配合
  `config` 覆盖已安装插件的配置。`install` 模式要求 `PATH` 中存在 `pnpm`：本地运行在 `pnpm` 缺失时会在启动 DSH 前
  快速失败；Harbor/Terminal-Bench 运行会在容器初始化阶段自动部署宿主机 `pnpm`（依次查找 `DSH_PNPM_EXECUTABLE`、
  Node/DSH 同级目录与 `PATH`），若容器内仍缺少 `pnpm` 则立即失败。
- `id`：可选的唯一 Cordis 插件 ID（`[A-Za-z0-9][A-Za-z0-9._-]*`），省略时按来源确定性派生。
  禁止重复 ID 及内部保留 ID（`agentbench-bridge`、`agent-default-model`、`llm-pi-ai`、`session-title-llm`）。
- 字符串简写规则：显式协议前缀（`link:`、`file:`、`github:`、`npm:`、`git+`、`http://`、`https://`）和带版本规格
  （`pkg@ver`）识别为 `install`；路径（`.`/`/`/`~` 开头、含路径分隔符或 `.mjs`/`.js`/`.cjs` 后缀）识别为 `path`；
  其余普通或带作用域包名（`@scope/pkg`、`pkg`）识别为 `package`。

非 DSH 运行时会拒绝非空的 `agent.plugins`。缺失本地路径、入口无效、本地插件目录包含悬空/绝对/越界软链接、
`install` 模式缺少 `pnpm`、安装失败或插件未出现在有效配置中（或被禁用）均会立即失败。

## `backend`

| 字段 | 默认值 | 约束和含义 |
| --- | --- | --- |
| `type` | `vllm` | 当前唯一支持的后端类型。 |
| `base_url` | `http://127.0.0.1:8000` | vLLM API 基础 URL。 |
| `model` | `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` | 请求中发送的服务模型名。 |
| `endpoint` | `/v1/messages` | Claude 使用 `/v1/messages`；JiuwenSwarm/DSH/ZCode 使用 `/v1/chat/completions`。 |
| `api_key_env` | `null` | 可选的 API Key 环境变量名；配置中不得写入密钥值。 |

Claude Code 或 JiuwenSwarm 配置了 `backend.api_key_env` 时，BenchKit 读取指定的环境变量。
模型可用性检查与 Request Proxy 都将该值作为 Bearer 密钥使用，代理向后端发送请求时以此替换客户端的认证请求头。
环境变量缺失或为空时，运行在启动任务前报错。DSH 和 ZCode 不支持此字段。

## `request_proxy`

| 字段 | 默认值 | 约束和含义 |
| --- | --- | --- |
| `listen_url` | `http://127.0.0.1:0` | 必须是 HTTP loopback URL；端口 `0` 表示自动选择。 |
| `request_timeout_seconds` | `3600` | 转发请求超时，必须 `>= 1`。 |
| `startup_timeout_seconds` | `120.0` | 代理启动超时，必须 `>= 0`。 |
| `shutdown_timeout_seconds` | `30.0` | 等待在途请求结束的超时，必须 `> 0`。 |

## 路径解析

YAML 中的 `result_dir`、数据集路径、包含目录的 `agent.executable` 以及 DSH 插件的相对 `path` 和本地
`link:`/`file:` 目标均相对于 YAML 文件所在目录解析。仅包含命令名的 `agent.executable` 由 `PATH` 查找。
CLI 覆盖中的路径相对于调用命令时的当前目录解析。

可覆盖字段及参数名见[基准命令行参考](benchmark-cli.md)。

## 透明 Router 与 Replay

通过 Router 运行时，将 `backend.base_url` 设为 Router URL，将可选的 `backend.metrics_url` 设为完整的 vLLM `/metrics` URL；默认在
`base_url` 后追加 `/metrics`。不再接受旧 `router` 章节或会话注册控制协议。

Replay 使用独立的 `experiment`、`backend`、`replay` 配置，见[回放指南](../how-to/run-trace-replay.md)。

### Router 工作流预测

以下 Replay 可选字段通过 YAML 配置。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `backend.router_metrics_url` | 未设置 | 完整的 Router 指标 URL，独立于 vLLM 指标端点。 |
| `replay.workflow_profile_id` | 未设置 | 随请求的 agentic context 透传的工作流 Profile ID。 |
| `replay.profile_version` | 未设置 | 随请求的 agentic context 透传的工作流 Profile 版本。 |
| `replay.profile_role_source` | `none` | 用于匹配 Profile 的角色来源。`request_purpose` 取原始追踪请求用途，`actor_id` 取执行者 ID，`agent_role` 取执行者角色。 |

配置 `backend.router_metrics_url` 后，Replay 会尝试在测量窗口前后分别采集
`router_metrics_start.prom` 和 `router_metrics_end.prom`。运行摘要中的
`router.applicable: true` 表示已配置 Router 指标采集。聚合结果是否可用请查看
`router.prediction.available`，不可用时可查看 `router.prediction.reason`。

预测指标使用标注为 `target="all"` 的 Router 汇总序列。Router 全局的 `profile_keys` 单独报告。
预留误差按 `p95` 和 `p99` 分开，路径为
`router.prediction.output_length.reservation_error[quantile][direction]`。

Replay 写入的 `request_purpose` 优先使用源 trace 中的请求用途，缺失时回退到 `prompt_kind`。
即使未配置 Router 预测选项，此行为也会生效。
