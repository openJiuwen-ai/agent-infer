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
  forward_request_headers: []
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
| `sandbox` | `local` | `local` 或 `container`。`container` 目前仅支持 `dataset.name: swebench_verified` 且 `type: dsh`。 |
| `profile` | `single` | Claude/DSH/ZCode：`single` 或 `plan-subagent`；JiuwenSwarm：`agent.code.normal` 或 `team.code.normal`（兼容 `code.normal`、`code.team`）。 |
| `executable` | `claude` | Agent CLI 命令名或路径。 |
| `tmux_startup_seconds` | `2.0` | tmux 会话启动等待时间，必须 `>= 0`。 |
| `terminal_capture_interval_seconds` | `30` | 终端证据采集间隔，必须 `>= 1`。 |
| `context_window` | `262144` | DSH/ZCode 模型上下文容量；须与实际后端一致，仅支持 YAML 配置。 |
| `max_tokens` | `8192` | DSH/ZCode 输出容量；须与实际后端一致，仅支持 YAML 配置。 |
| `max_subagents` | `1` | ZCode plan-subagent 统计每任务接受的子 Agent 启动次数，失败也计入。JiuwenSwarm 统计每任务成功启动的子 Agent 次数，包含队员和后代。 |
| `max_concurrent_subagents` | `1` | ZCode plan-subagent 和 JiuwenSwarm 每任务子 Agent 并发上限。JiuwenSwarm 只统计正在执行模型或工具工作的子 Agent。不得超过 `max_subagents`。 |
| `container.arch` | 宿主架构 | `arm64` 或 `x86_64`；须与 `container.node_executable` 架构一致。不做自动回退，arm64 镜像不可用时需同时显式切换两者。 |
| `container.network` | `host` | 必须为 `host`，容器才能访问宿主的 loopback Request Proxy。 |
| `container.node_executable` | 未设置 | `sandbox: container` 时 preflight 前必填；复制到容器内的 Node 二进制。可由命令行提供。 |
| `container.dsh_package` | 未设置 | `sandbox: container` 时 preflight 前必填；DSH 的 npm 安装根（或包目录）。可由命令行提供。 |
| `container.workdir` | `/testbed` | 官方 instance 镜像内的仓库路径。 |
| `container.startup_timeout_seconds` | `120` | 容器启动超时，必须 `> 0`。 |
| `container.registry.mirrors` | `[]` | 在官方镜像名前优先尝试的 registry mirror。 |
| `container.registry.username_env` / `password_env` | `null` | 保存 Docker 凭据的环境变量名；必须同时设置或同时留空。 |
| `plugins` | `[]` | 仅 DSH 支持（本地和 Terminal-Bench Harbor 运行；暂不支持 `sandbox: container`）。在每个任务独立 `DSH_HOME` 初始化阶段自动准备并加载的插件列表。 |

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

在 Linux 上，并发的 JiuwenSwarm 任务应使用同一系统账号并共享 `/tmp`。运行器为每个端口保留字节锁直到任务释放租约。如果共享锁文件不可访问，运行器改为每个端口保留一个抽象套接字，文件描述符用量会增加。
文件描述符耗尽时，本批申请会回滚并报告错误。停止进程被拒绝时，修正权限后可再次调用 `stop()`。

Claude Code 或 JiuwenSwarm 配置了 `backend.api_key_env` 时，BenchKit 读取指定的环境变量。
模型可用性检查与 Request Proxy 都将该值作为 Bearer 密钥使用，代理向后端发送请求时以此替换客户端的认证请求头。
环境变量缺失或为空时，运行在启动任务前报错。DSH 和 ZCode 不支持此字段。

## `request_proxy`

将 `request_proxy.forward_request_headers` 设为 `[X-Job-Label, Traceparent]` 可按名称转发元数据。
在可信评测环境中可设为 `["*"]`，新增业务头无需逐一修改配置。YAML 中的星号需要加引号且只能单独使用。
混用星号和头名、重复名称、部分通配符或显式填写 `Host`、`Cookie`、`Authorization` 等保留头都会导致校验失败。

额外头名可包含英文字母、数字和连字符。代理逐请求读取单个非空的可打印 ASCII 值，
跳过重复字段和逐跳头，包括 `Connection` 指定的字段。通配模式还排除 Cookie、常见凭据头、
代理来源信息和保留的 `Content-*` 字段。HTTP 客户端生成 `Host` 和 `Content-Length`。
协议头、身份头和认证沿用原有逻辑。配置上游密钥后，由该密钥替代客户端凭据。额外头值不会写入请求轨迹。

代理无法识别任意业务字段中的敏感数据。如果自定义头可能包含密钥，请按名称明确放行。

| 字段 | 默认值 | 约束和含义 |
| --- | --- | --- |
| `listen_url` | `http://127.0.0.1:0` | 必须是 HTTP loopback URL；端口 `0` 表示自动选择。 |
| `forward_request_headers` | `[]` | 额外转发的客户端请求头，按名称精确匹配且忽略大小写，或单独使用 `"*"`。 |
| `request_timeout_seconds` | `3600` | 转发请求超时，必须 `>= 1`。 |
| `startup_timeout_seconds` | `120.0` | 代理启动超时，必须 `>= 0`。 |
| `shutdown_timeout_seconds` | `30.0` | 等待在途请求结束的超时，必须 `> 0`。 |
| `record_routing_headers` | `false` | 将上游响应中的路由归因信息写入 `requests.jsonl`。 |

启用 `request_proxy.record_routing_headers` 后，可将请求关联到 vLLM Semantic Router 的回放记录。
可选的 `response_headers` 对象仅保存上游实际返回的 `x-vsr-replay-id`、`x-vsr-config-version` 和
`x-vsr-selected-model`；其中 `x-vsr-config-version` 由 Semantic Router v0.5.0 及以上版本返回。
关闭采集或响应中缺少全部字段时，代理省略该对象。此设置同时适用于流式和非流式响应。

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
