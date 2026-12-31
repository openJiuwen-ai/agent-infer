# Run Artifacts

BenchKit writes every run to a new result directory. Raw request facts, service captures, task outcomes, patches, and
environment evidence are authoritative; `summary.json` is their normalized aggregation.

## Directory Layout

```text
<result_dir>/
  manifest.json
  summary.json
  requests.jsonl
  evidence/
    environment.json
    source_control.json
    vllm_metrics_start.prom
    vllm_metrics_end.prom
  tasks/<instance_id>/
    result.json
    model.patch
    transcript.jsonl
    claude-settings.json
    claude-launch-command.txt
    terminal-*.log
  workspaces/<instance_id>/
```

Evidence that cannot be collected is marked unavailable or not applicable in `manifest.json` or `summary.json`. Its
optional file may be absent; missing evidence is never silently converted to numeric zero or success.

When the `vllm` block in `summary.json` is missing a metrics snapshot, `reason` explains why the capture failed
(for example `metrics_capture_failed: <collector error>`, typically a misconfigured `metrics_url` or an unreachable
metrics endpoint). When there is no collector error, `reason` is `missing_metrics_snapshot`.

Model service preflight failures include the request URL in the run artifacts. Connection errors include the exception
type and timeout setting; non-200 responses include the HTTP status code. When a DSH or ZCode version probe command
fails to execute, the error includes the expected version, executable path, and original exception details.

## Top-Level Files

| File | Content |
| --- | --- |
| `manifest.json` | Resolved run configuration, CLI metadata, lifecycle status, and evidence availability. |
| `summary.json` | Normalized task, request, vLLM, correctness, and source-health metrics. |
| `requests.jsonl` | One immutable request-fact row per proxied request. |

`compare` reads only finalized, compatible summaries. It rejects incomplete, incorrectly paired, or incompatible
baseline and candidate summaries.

### First output in streaming requests

The proxy and Replay record `ttft_seconds` in `requests.jsonl`. It measures the time from request start
to the first nonempty text, reasoning, tool name, or tool argument. Replay completions also accept generated token IDs.
OpenAI-compatible chat streams can carry reasoning in either `delta.reasoning` or `delta.reasoning_content`.
Role, call ID, heartbeat, and usage events alone do not trigger the timer. One chunk can contain several tokens.

Analysis derives `tpot_seconds` in seconds per token as
`(latency_seconds - ttft_seconds) / (output_tokens - 1)`, ending at request completion. The denominator uses
the backend's output total, including any tool names, arguments, generated control tokens, and reasoning tokens counted
by that backend. User prompts and tool execution results supplied to the model are inputs. Missing usage or fewer than
two output tokens leave TPOT unavailable.

Request traces, run summaries, and distribution samples use `schema_version: "1"` and store both timing definitions
under their explicit field or metric names. Timing reports require artifacts produced with the dual-timing fields.
`ttft_content_seconds` retains each collector's original rule. The OpenAI proxy waits for text. The Anthropic proxy
records the first content block delta, including an empty text delta or a tool argument delta. An empty delta can make
`ttft_content_seconds` shorter than `ttft_seconds`, and a tool-only stream can have a content timing on Anthropic.
Replay retains its original handling of text, reasoning, and generated token IDs. The plots label these metrics
“legacy content.” `tpot_content_seconds` uses the same formula and token count with `ttft_content_seconds`.
Records without a first effective output observation have no default TTFT or TPOT.

The `requests` block in `summary.json` and the session and agent reports include the mean, P50, P95, and P99.
Use `ttft_valid_requests` and `tpot_valid_requests` with the total `requests` count for coverage.
Failed requests can retain the observed time in the raw trace. Only successful requests enter either timing distribution.

## `evidence/`

| File | Content |
| --- | --- |
| `environment.json` | Host, Python, and runtime environment evidence. |
| `source_control.json` | Branch, commit, and worktree state. |
| `vllm_metrics_start.prom` | Raw vLLM Prometheus metrics captured before the workload. |
| `vllm_metrics_end.prom` | Raw vLLM Prometheus metrics captured after the workload. |

A cold-start claim requires service-start evidence or matching start metrics. When cold state cannot be established,
the comparison reports a warning and the run should not support a release-gate claim.

## `tasks/<instance_id>/`

| File | Content |
| --- | --- |
| `result.json` | Agent outcome, termination reason, topology, and patch status. |
| `model.patch` | Claude, ZCode, and JiuwenSwarm write this file on every successful export. With no changes, the file is empty (`has_patch=false`, `patch_bytes=0`). SWE-bench evaluation classifies this as `empty_patch` for completed tasks. DSH may omit the file and record `patch=no_changes` in `dsh-run-status.json`. |
| `transcript.jsonl` | Normalized agent conversation events. |
| `claude-settings.json` | Non-secret Claude Code settings used for the task. |
| `claude-launch-command.txt` | Redacted launch command. |
| `terminal-*.log` | Periodic terminal captures and final output. |
| `claude-runner-error.log` | Claude execution exception traceback. |
| `claude-evidence-error.log` | Traceback from failed Claude transcript, terminal, or patch collection during finalization. |
| `jiuwenswarm-patch-error.log` | Traceback from failed JiuwenSwarm patch export. |
| `jiuwenswarm-agent-limits.jsonl` | Child launches, quota denials, and model/tool concurrency events. |
| `jiuwenswarm-runtime.json` | Installed WorkSwarm/OpenJiuwen versions, canonical profile, and limits. |
| `jiuwenswarm-worker/` | Resident worker logs retained after shutdown; reached through a short socket path. |
| `jiuwenswarm-worker-stop.log` | Resident worker shutdown and fallback diagnostics, when a worker needs to be stopped. |

These error logs are created only when the corresponding operation fails. A Claude execution timeout is classified as
`timeout` when the task deadline has expired; an individual terminal operation timeout remains `harness_error` before
that deadline. Patch export failure changes a completed task to failed while preserving an existing task failure reason.

A Claude assistant event marked `isApiErrorMessage: true` does not complete the task, even when its stop reason is
`end_turn` or `stop_sequence`. A later successful assistant turn can still complete the task. If the run ends without
recovering, check `transcript.jsonl` for the API error alongside the runner's termination reason.

Credentials enter through the launch environment and must not appear in settings, command, or log artifacts. If a
secret appears, do not share the result directory and rotate the credential immediately.

## Workspaces and Correctness

`workspaces/<instance_id>/` stores the task checkout and agent working directory. `completed` means only that the agent
execution contract completed. To determine whether `model.patch` resolves a SWE-bench task, apply it at the task's
`base_commit` and execute the `FAIL_TO_PASS` and `PASS_TO_PASS` tests.

See [Benchmark methodology](../explanation/benchmark-methodology.md) for evaluation boundaries and fair-comparison
requirements.

## Multiple runtimes and Replay artifacts

The run directory also includes `task_index.json`, mapping tasks to agent sessions and summarizing failures. Claude
settings and terminal files apply to Claude only; JiuwenSwarm and DSH use their own isolated directories and
execution evidence.

Replay additionally writes `replay-source-analysis.json`, `replay-plan.json`, and `replay-execution.json`, or
`replay-error.json` on failure. These describe planning, execution, and audit facts, not task correctness. See
[Trace Replay](../how-to/run-trace-replay.md).

`replay-plan.json` is also a loadable artifact: `ReplayPlan.load(path)` (or `ReplayPlan.from_dict` plus
`validate_loaded_plan`) reconstructs and structurally validates the plan that was written, so it can be used as a
self-contained input for inspection or, in a future runner pass, resuming execution without re-planning. Loading
validates the artifact alone (reference closure, full wait-for graph acyclicity over `send_after` and
`context_after`, target sanity, context-mode pairing) and does not re-derive `workload_fingerprint`/`plan_namespace`,
which embed the build-time workload config. Every key `to_dict()` writes unconditionally must be present, even when its
value is null: a dropped `send_after` or `context_after` would otherwise read as "no dependency" and quietly change the
execution order. `interval_model.mode` must also agree with its parameters (`lognormal` needs `mu` and `sigma`;
`trace` rejects them), so a mode/parameter mismatch fails at load instead of at the first interval sample. The
presence rule stops at `interval_model`: its fit fields (`anchors`, `anchor_predictions`, and the rest) are all optional,
so an artifact that lost them still loads with those values null.

Beyond per-field presence and typing, loading enforces the cross-field facts that hold for every plan a builder can
write: `execution_ready` and `execution_unavailable_reason` are set together, `prompt_calibration.status` names one of the
states the runner writes, `replayable_source_sessions` never exceeds `source_sessions`, and task identity is unique across
the plan (`task_id`, `task_index`, `runtime_session_id`, the `(source_session_id, sample_ordinal)` draw, and every
request's `runtime_request_id`) with both session ids non-empty. A repeated draw in particular adds no coverage while the
task counts and fingerprint claim it does. Request nodes must also carry a real `prompt_kind` and `context_mode`: `"none"`
is the timing node's neutral value, and on a request it renders a different prompt than the plan describes or names a
context predecessor the executor never validates. See [Python API](../reference/python-api.md).

Every field a node serializes is parsed back, so `from_dict(to_dict())` preserves the node. A `timing_dependency`
node carries `prompt_kind` and its actor identity (`actor_id`, `actor_role`, `parent_actor_id`) so a reloaded plan can
still say whose wait a timing node is; the prompt kind must be the neutral `none`, and an artifact that puts a request
kind there is rejected rather than silently reinterpreted. The remaining request-only fields on a timing node
(`prompt_recipe_key`, `prompt_ref`, `context_after`, `context_mode`, the token targets, and the rest) are rejected: a
timing node never issues a request, so it has no place to carry them, and accepting them would load an artifact whose
content disagrees with the plan it produces. `source_status` and `prompt_recipe_key` are build-time inputs for planning
and validation, so they are not carried. Because `workload_fingerprint` is
computed over the serialized tasks, a schema change to node serialization changes the fingerprint of newly built
plans; plans written by an earlier release keep the fingerprint they were built with, and loading never recomputes it.

[`replay-plan.example.json`](replay-plan.example.json) is a minimal, structurally valid artifact: one session with two
dependent requests and one timing node. It loads and re-serializes unchanged, so it can be used as a starting point for
inspection tooling and for tests that corrupt a single field to check the fail-closed contract.

DSH 0.2 also records `evidence/dsh-runtime.json` (versions, capabilities, installation lock hash) and task-local
`dsh-effective-config.yaml`, `dsh-lineage.json`, `dsh-run-status.json`, and `dsh-processes.jsonl`.
`dsh-sessions/raw/index.json` links unchanged raw logs to decoded sessions; `transcript.jsonl` is selected by the
stdout root identity. `dsh-launch-command.json` excludes the stdin prompt. Timeout and cancellation retain available
logs and patches; a cancelled outer result may still have `has_patch=false`, so inspect `dsh-run-status.json`.
Lineage validation never rewrites `requests.jsonl`.

For streaming request facts, an SDK closing HTTP after OpenAI `[DONE]` or Anthropic `message_stop` is recorded as
success. Cancellation before the terminal protocol event remains an error.

### DSH execution-control evidence

`dsh-lineage.json` records at most one plan recovery reminder in `plan_recoveries`.
When a guard stops execution, `failure` contains its `reason`, `session_id`, and `message`.
`dsh-run-status.json` retains the same diagnostic; `result.json.termination_reason` records the final classification.
Execution timeouts and external cancellation keep their own final classification. Existing cleanup still collects
raw session logs and any generated patch.

| Classification | Meaning |
| --- | --- |
| `agent_step_limit` | The lead exceeded its 200-step execution budget. |
| `subagent_step_limit` | A child exceeded its 100-step exploration budget. |
| `subagent_read_loop` | The fourth identical read in the last eight tool calls. |
| `subagent_failed` | A child ended with a reason other than `completed`. |
| `plan_not_approved` | The plan protocol was not fulfilled, including after one recovery reminder. |
| `validation_error_loop` | Four equivalent argument-validation or inactive-plan exit errors within eight tool results. |
| `max_tokens` | The model or DSH turn reported length truncation. |

Session collection reads all sessions in the task-local `DSH_HOME` and validates session IDs and parent links;
directory names and log modification times do not select the lead session.
