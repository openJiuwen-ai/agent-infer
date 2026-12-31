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

## `dataset`

| Field | Default | Constraint and meaning |
| --- | --- | --- |
| `name` | `swebench_verified` | The only currently supported dataset name. |
| `index_path` | `data/swebench/instances.jsonl` | SWE-bench metadata in JSONL format. |
| `selection_path` | `data/swebench/task-lists/default.txt` | Ordered task IDs, one per line. |
| `cache_dir` | `data/swebench/repo-cache` | Shared Git repository cache for tasks. |

## `agent`

| Field | Default | Constraint and meaning |
| --- | --- | --- |
| `type` | `claude` | `claude`, `jiuwenswarm`, `dsh`, or `zcode`. |
| `sandbox` | `local` | `local` or `container`. `container` currently supports only `dataset.name: swebench_verified` with `type: dsh`. |
| `profile` | `single` | Claude/DSH/ZCode: `single` or `plan-subagent`; JiuwenSwarm: `agent.code.normal` or `team.code.normal` (aliases: `code.normal`, `code.team`). |
| `executable` | `claude` | Agent CLI command name or path. |
| `tmux_startup_seconds` | `2.0` | tmux session startup wait; must be `>= 0`. |
| `terminal_capture_interval_seconds` | `30` | Terminal evidence capture interval; must be `>= 1`. |
| `context_window` | `262144` | DSH/ZCode model context capacity; match the actual backend. YAML only. |
| `max_tokens` | `8192` | DSH/ZCode output capacity; match the actual backend. YAML only. |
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
| `plugins` | `[]` | DSH only (local and Terminal-Bench Harbor runs; not supported with `sandbox: container`). Ordered list of plugins provisioned automatically into each task-local `DSH_HOME` before execution. |

The Claude `plan-subagent` profile uses `bypassPermissions`. Enable it only as a non-root user
or with an approved Claude Code permission setup.

### DSH task plugins (`agent.plugins`)

Each item in `agent.plugins` accepts either a shorthand string or a structured object with strict keys
(`id`, `path`, `package`, `install`, `config`):

- `path`: Local `.mjs`/`.js`/`.cjs` file or plugin directory (`package.json` `exports`/`module`/`main` or
  `index.{mjs,js,cjs}`). BenchKit copies the plugin into `<task_dir>/dsh-home/plugins/<id>/` and mounts it via
  Cordis `- insert:` in `agentbench.patch.yml` so concurrent tasks never share mutable plugin files.
- `package`: Use a built-in DSH package or pair an external package with `install` so the task's headless profile
  can resolve it. Installation alone activates only bundles that declare entries in `dsh.bundle.patch`.
  Choose an ID that is absent from the initial profile.
- `install`: Specifier installed into the task-local headless profile via `dsh plugin --profile headless add <spec>`
  during instance initialization (for example `link:./my-plugin`, `file:./pkg.tgz`, `github:owner/repo#ref`, or a
  versioned npm spec). Local `link:` and `file:` targets are staged per task before installation. Combine `install`
  with `package` to install and explicitly mount/configure the package, or set explicit `id` with `config` to
  override an installed plugin's config. `install`-mode plugins require `pnpm` on `PATH`: local runs fail fast before
  starting DSH if `pnpm` is unavailable, while Harbor/Terminal-Bench runs automatically provision host `pnpm` during
  container setup (checking `DSH_PNPM_EXECUTABLE`, Node/DSH-adjacent binaries, then `PATH`) and fail fast if `pnpm` is
  still unavailable inside the task container.
- `id`: Optional unique Cordis plugin ID (`[A-Za-z0-9][A-Za-z0-9._-]*`). Derived deterministically when omitted.
  Reserved internal IDs (`agentbench-bridge`, `agent-default-model`, `llm-pi-ai`, `session-title-llm`) and duplicate
  IDs are rejected.
- Shorthand strings classify explicit schemes (`link:`, `file:`, `github:`, `npm:`, `git+`, `http://`, `https://`)
  and versioned specs (`pkg@ver`) as `install`, paths (leading `.`/`/`/`~`, path separators, or `.mjs`/`.js`/`.cjs`)
  as `path`, and bare/scoped names (`@scope/pkg`, `pkg`) as `package`.

Non-DSH runtimes reject non-empty `agent.plugins`. Missing local paths, invalid entrypoints, broken/absolute/escaping
symlinks in local plugin directories, missing `pnpm` for `install`-mode plugins, failed plugin installs, or plugins
missing/disabled in `dsh-effective-config.yaml` fail closed during preflight or startup.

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

YAML `result_dir`, dataset paths, an `agent.executable` containing directories, and relative DSH plugin `path` or
local `link:`/`file:` install targets resolve relative to the YAML file. A bare executable name is found through
`PATH`. Paths supplied as CLI overrides resolve from the invocation directory.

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
