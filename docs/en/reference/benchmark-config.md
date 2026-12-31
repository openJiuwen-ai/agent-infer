# Benchmark Configuration

BenchKit validates YAML strictly with Pydantic. Every section has defaults, and unknown sections or fields cause
configuration loading to fail. Precedence is built-in defaults, YAML, then explicit command-line overrides.

## Complete Example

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

benchmark:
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

| Field | Default | Constraint and meaning |
| --- | --- | --- |
| `task_num` | `null` | First N selected tasks; an integer must be `>= 1`, and `null` means all tasks. |
| `result_dir` | `results` | Output directory for a new run; it must not already exist. |
| `max_concurrency` | `1` | Concurrent agent sessions; must be `>= 1`. |
| `task_timeout_seconds` | `3600` | Per-task timeout; must be `>= 1`; CLI flag is `--timeout`. |
| `run_timeout_seconds` | `null` | Whole-run timeout; an integer must be `>= 1`, and `null` adds no run timeout. |
| `patch_flush_seconds` | `15` | Periodic patch flush interval; must be `>= 0`. |
| `cleanup_timeout_seconds` | `10.0` | DSH post-exit cleanup budget for log collection, flush wait, and patch export; finite and `> 0`. YAML only. |
| `prompt_delivery_timeout_seconds` | `30` | Timeout while waiting for prompt delivery; must be `>= 1`. |

DSH records an exhausted cleanup budget as `cleanup_timeout` and preserves existing timeout/cancellation reasons.
Cleanup details remain in `dsh-run-status.json`. Increase the budget for large session logs or slow storage;
successful completion still requires validated session evidence.

## `benchmark`

Use `benchmark` as the top-level section and `run --benchmark-name` to override its name.
The former `dataset` section and `--dataset-name` are rejected. Prepare a fresh data directory.
Migrate a copy of old run manifests and indexes before evaluation or comparison, or use the original release.
External plugins are discovered under trusted absolute directories in `AGENTBENCH_PLUGIN_ROOT`.
Their default data directory is `.cache/agentbench/<id>`.

| Field | Default | Constraint and meaning |
| --- | --- | --- |
| `name` | `swebench_verified` | A discovered plugin ID. Built-ins include `swebench_verified`, `terminalbench`, `workspacebench`, and `smoke`. |
| `index_path` | `data/swebench/instances.jsonl` | Task metadata in JSONL format. |
| `output_dir` | `agentinfer/agentbench/data/workspacebench/` for Workspace-Bench | Workspace-Bench data directory used by `prepare` and `run`. Supplies `instances.jsonl`, `task-lists/all.txt`, and `upstream/`. Existing configs can use `index_path` to locate the directory. |
| `selection_path` | `data/swebench/task-lists/default.txt` | Ordered task IDs, one per line. |
| `cache_dir` | `data/swebench/repo-cache` | Shared Git repository cache for tasks. |
| `workspacebench_python_packages` | `null` | Replaces the default task Python packages with the supplied list of `name==version` pins. |

Workspace-Bench always reads `task-lists/all.txt` beside the dataset index.
Set `experiment.task_num` to run its first N entries.

## `agent`

| Field | Default | Constraint and meaning |
| --- | --- | --- |
| `type` | `claude` | `claude`, `jiuwenswarm`, `dsh`, or `zcode`. |
| `sandbox` | `local` | `local` or `container`. `container` currently supports only `benchmark.name: swebench_verified` with `type: dsh`. |
| `profile` | `single` | Claude/DSH/ZCode: `single` or `plan-subagent`; JiuwenSwarm: `agent.code.normal` or `team.code.normal` (aliases: `code.normal`, `code.team`). |
| `executable` | `claude` | Agent CLI command name or path. |
| `tmux_startup_seconds` | `2.0` | tmux session startup wait; must be `>= 0`. |
| `terminal_capture_interval_seconds` | `30` | Terminal evidence capture interval; must be `>= 1`. |
| `context_window` | `262144` | DSH/ZCode context capacity. Set `--context-window` to match the model server. |
| `max_tokens` | `8192` | DSH/ZCode output token limit. Override with `--max-tokens`. |
| `max_subagents` | `1` | ZCode plan-subagent counts accepted child launches, including failed launches. JiuwenSwarm counts successful child launches per task, including teammates and descendants. |
| `max_concurrent_subagents` | `1` | Concurrent child limit for ZCode plan-subagent and JiuwenSwarm. JiuwenSwarm counts children executing model or tool work. Must not exceed `max_subagents`. |
| `container.arch` | host | `arm64` or `x86_64`; must match `container.node_executable`. No automatic fallback: switch both explicitly when the arm64 image is unavailable. |
| `container.network` | `host` | Must be `host` so the container reaches the loopback Request Proxy. |
| `container.node_executable` | unset | Required for `sandbox: container` before preflight; Node binary copied into the container. May be supplied by CLI. |
| `container.dsh_package` | unset | Required for `sandbox: container` before preflight; DSH npm install root (or package directory). May be supplied by CLI. |
| `container.workdir` | `/testbed` | Repository path inside the official instance image. |
| `container.startup_timeout_seconds` | `120` | Container startup timeout; must be `> 0`. |
| `container.registry.mirrors` | `[]` | Registry mirrors tried before the official image name. |
| `container.registry.username_env` / `password_env` | `null` | Env vars holding Docker credentials; set both or neither. |

The Claude `plan-subagent` profile uses `bypassPermissions`. Enable it only as a non-root user
or with an approved Claude Code permission setup.

## `backend`

| Field | Default | Constraint and meaning |
| --- | --- | --- |
| `type` | `vllm` | The only currently supported backend type. |
| `base_url` | `http://127.0.0.1:8000` | vLLM API base URL. |
| `model` | `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` | Served model name sent in requests. |
| `endpoint` | `/v1/messages` | Claude uses `/v1/messages`; JiuwenSwarm/DSH/ZCode use `/v1/chat/completions`. |
| `api_key_env` | `null` | Optional API-key environment variable name; never put the secret value in YAML. |

On Linux, run concurrent JiuwenSwarm tasks under the same OS account with a shared `/tmp`.
Each port holds a byte-range lock. If the shared lock is inaccessible, Linux retains an abstract socket
per port until release, which consumes more file descriptors. File descriptor exhaustion rolls back
the batch and raises an error. If the OS denies process termination, correct the permissions and retry `stop()`.

When `backend.api_key_env` is set for Claude Code or JiuwenSwarm, BenchKit reads the named environment variable.
The model availability check and the Request Proxy use that value as a Bearer token. The proxy uses the configured
credential for upstream requests in place of the client's authentication headers. A missing or empty variable fails
the run before any task starts. The field is unsupported for DSH and ZCode.

## `request_proxy`

Set `request_proxy.forward_request_headers` to `[X-Job-Label, Traceparent]` to forward specific
metadata, or to `["*"]` to include newly introduced headers in a trusted evaluation environment.
Quote the wildcard in YAML and use it alone. Mixed lists, duplicate names, partial wildcards and
reserved names such as `Host`, `Cookie` and `Authorization` fail validation.

Extra names use letters, digits and hyphens. The proxy accepts a single nonempty, printable ASCII
value per request and skips hop-by-hop fields, including fields named by `Connection`.
Wildcard mode also excludes cookies, common credential names, forwarding headers and reserved
`Content-*` fields. The HTTP client generates `Host` and `Content-Length`. Existing protocol,
identity and authentication rules still apply. A configured upstream key replaces client credentials.
Extra header values are not added to the request trace.

Use an explicit list if custom headers might contain secrets. The proxy cannot identify sensitive
data hidden in arbitrary business fields.

| Field | Default | Constraint and meaning |
| --- | --- | --- |
| `listen_url` | `http://127.0.0.1:0` | Must be an HTTP loopback URL; port `0` selects a free port. |
| `forward_request_headers` | `[]` | Extra client headers to forward, matched by case-insensitive name or a single `"*"`. |
| `request_timeout_seconds` | `3600` | Forwarded request timeout; must be `>= 1`. |
| `startup_timeout_seconds` | `120.0` | Proxy startup timeout; must be `>= 0`. |
| `shutdown_timeout_seconds` | `30.0` | Bounded in-flight shutdown wait; must be `> 0`. |
| `record_routing_headers` | `false` | Save routing attribution from upstream responses in `requests.jsonl`. |

Enable `request_proxy.record_routing_headers` to join a request to a vLLM Semantic Router replay.
The optional `response_headers` object contains only the returned `x-vsr-replay-id`, `x-vsr-config-version`,
and `x-vsr-selected-model` fields. `x-vsr-config-version` is emitted by Semantic Router v0.5.0 and later.
The proxy omits the object when capture is disabled or none of these headers are present. This setting applies
to streaming and buffered responses.

## Path Resolution

Workspace-Bench resolves relative YAML `benchmark.output_dir` paths from the AgentInfer repository root.
Outside a checkout, the default directory uses the installed package and custom paths use the current working directory.
Other dataset paths, `result_dir`, and an `agent.executable` containing directories resolve relative to the YAML file.
A bare executable name is found through `PATH`. Paths supplied as CLI overrides resolve from the invocation directory.

See [Benchmark CLI](benchmark-cli.md) for override fields and flag names.

## Transparent Router and Replay

For Router runs, set `backend.base_url` to the Router URL and optional `backend.metrics_url` to the complete vLLM
`/metrics` URL. By default, `/metrics` is appended to `base_url`. The legacy `router` section and session
registration control protocol are no longer accepted.

Replay uses separate `experiment`, `backend`, and `replay` sections; see [Trace Replay](../how-to/run-trace-replay.md).

### Router workflow prediction

These optional Replay settings are configured in YAML.

| Field | Default | Meaning |
| --- | --- | --- |
| `backend.router_metrics_url` | unset | Full Router metrics URL, separate from the vLLM metrics endpoint. |
| `replay.workflow_profile_id` | unset | Workflow profile ID forwarded in the request's agentic context. |
| `replay.profile_version` | unset | Workflow profile version forwarded in the request's agentic context. |
| `replay.profile_role_source` | `none` | Role source for profile matching. Use `request_purpose` for the original trace request purpose, `actor_id` for the actor ID, or `agent_role` for the actor role. |

With `backend.router_metrics_url` configured, Replay attempts to capture `router_metrics_start.prom` and
`router_metrics_end.prom` around the measurement window. In the run summary, `router.applicable: true`
indicates that Router metrics collection was configured. Check `router.prediction.available` for the
aggregation result and `router.prediction.reason` when it is unavailable.

Prediction metrics use the aggregate Router series labeled `target="all"`. The Router-wide `profile_keys`
gauge is reported separately. Read reservation error under
`router.prediction.output_length.reservation_error[quantile][direction]`, with quantile `p95` or `p99`.

Replay records the original trace request purpose in `request_purpose` when present and falls back to
`prompt_kind` otherwise. This applies even when Router prediction settings are unset.
