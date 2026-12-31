# Benchmark CLI

The `vllm` entry point installed by AgentInfer invokes BenchKit only when the arguments contain
`bench serve --agentinfer`. Every command below uses this prefix:

```text
vllm bench serve --agentinfer
```

Other `vllm` commands are delegated unchanged to the upstream vLLM CLI.

AgentInfer also installs `agentinfer-bench` as a supplemental entry point to the same BenchKit subcommands. Use it
when the `vllm` script cannot be relied on: upstream vLLM declares a `vllm` console script too, and installing either
package last overwrites the other's script. The examples below keep the default `vllm bench serve --agentinfer`
prefix; the standalone form replaces that prefix with `agentinfer-bench`:

```text
# default
vllm bench serve --agentinfer compare --baseline DIR [DIR ...] --candidate DIR [DIR ...] [OPTIONS]
# supplemental
agentinfer-bench compare --baseline DIR [DIR ...] --candidate DIR [DIR ...] [OPTIONS]
```

The implicit `run` command is the one difference. Through `agentinfer-bench`, arguments are never rewritten, so an
explicit `run` is required. `vllm bench serve --agentinfer` keeps inserting `run` when no BenchKit command follows
`--agentinfer`. For every other subcommand the two entry points behave identically.

For post-run correctness, use `evaluate --result-path RUN_DIR [--config YAML] [--output-dir DIR]`
and `compare-correctness --baseline JSON --candidate JSON`.
Omitting `--output-dir` creates a unique directory under the source run's `evaluations/`;
existing output directories are not overwritten.
See [Evaluate SWE-bench](../how-to/run-benchmark.md#evaluate-swe-bench-verified-correctness) for configuration,
artifacts and exit codes.

## `prepare`

Prepare benchmark dataset inputs.

```text
vllm bench serve --agentinfer prepare swebench [--output-dir PATH]
```

| Argument | Required | Description |
| --- | --- | --- |
| `dataset` | Yes | Plugin ID, such as `terminalbench` or `workspacebench`. The `swebench` alias selects `swebench_verified`. |
| `--config PATH` | No | Workspace-Bench or standard plugin run YAML. An explicit `--output-dir` takes precedence over `dataset.output_dir`. |
| `--output-dir PATH` | No | SWE-bench defaults to `data/swebench` under the current directory. Terminal-Bench and Workspace-Bench default to `agentinfer/agentbench/data/<dataset>` under the repository root. Standard plugins default to `.cache/agentbench/<dataset>`. Explicit relative paths resolve from the current directory. |
| `--with-images` | No | Terminal-Bench only. Prepare task and verifier images, including for an existing complete export of the pinned version. |
| `--task-nums INT` | No | Terminal-Bench only. Target the first N tasks in `all.txt`, N ≥ 1, with `--with-images`. Defaults to all tasks and preserves indexes. |

Terminal-Bench can resume its own interrupted export in the same directory. Add `--with-images` to
reuse a complete export of the pinned version. New exports use empty destinations. Newly generated
indexes store paths relative to the index. Existing absolute paths are still accepted.
See [Run Terminal-Bench](../how-to/run-benchmark.md#run-terminal-bench-410) for runtimes and results.

## Benchmark plugins

Set `dataset.name` in the run YAML to the plugin ID or override it with `run --dataset-name ID`.
For an external plugin, set `AGENTBENCH_PLUGIN_ROOT` to an absolute directory containing `ID/plugin.yaml`.
Only use trusted directories. Plugin code runs with the benchmark user's permissions.

The declaration sets `api_version: 1`, the version, supported environments, agent profiles, output and
evaluation mode. A standard plugin can map JSONL fields in the declaration. For custom preparation,
selection or delivery rules, extend `BenchmarkPlugin` in `benchmark.py`.
See the [plugin contract](../../../skills/agentbench-add-benchmark/references/contract.md).

```bash
export AGENTBENCH_PLUGIN_ROOT="$PWD/plugins"
agentinfer-bench prepare notes_demo --config plugins/notes_demo/configs/run.yaml
agentinfer-bench run --config plugins/notes_demo/configs/run.yaml --task-num 1 --result-dir ./run-notes
```

For file delivery, Claude Code and ZCode accept the plugin prompt and can skip Git patch export.
They reject a custom `sandbox_python` directory. Check `tasks/<id>/delivery.json` for missing outputs.
The `none` mode records delivery only. With `inline`, pass `--with-correctness` during the run.
For `post_run`, use `agentinfer-bench evaluate --result-path ./run-notes --config EVAL_YAML`.

## `run`

Load a strictly validated YAML configuration and run one benchmark.

```text
vllm bench serve --agentinfer run --config PATH [OVERRIDES]
```

| Argument | Type or value | Configuration field |
| --- | --- | --- |
| `--config PATH` | Optional file path | Configuration file |
| `--with-correctness` | Disabled by default | Enable official correctness checks for the selected dataset |
| `--evaluation-config PATH` | Optional file path | SWE-bench evaluation or Workspace-Bench judge configuration, requires `--with-correctness` |
| `--task-num INT` | `>= 1` | `experiment.task_num` |
| `--result-dir PATH` | Directory path | `experiment.result_dir` |
| `--max-concurrency INT` | `>= 1` | `experiment.max_concurrency` |
| `--timeout INT` | Seconds, `>= 1` | `experiment.task_timeout_seconds` |
| `--dataset-name NAME` | Dataset name | `dataset.name` |
| `--index-path PATH` | File path | `dataset.index_path` |
| `--output-dir PATH` | Directory path | `dataset.output_dir` (Workspace-Bench prepared data). |
| `--selection-path PATH` | File path | `dataset.selection_path`. Workspace-Bench uses the first N entries of `task-lists/all.txt` as set by `--task-num N`. |
| `--agent-type {claude,jiuwenswarm,dsh}` | Enum | `agent.type` |
| `--agent-profile PROFILE` | Enum | `agent.profile` |
| `--agent-executable PATH` | Path or command name | `agent.executable` |
| `--context-window INT` | `>= 1` | `agent.context_window` |
| `--max-tokens INT` | `>= 1` | `agent.max_tokens` |
| `--base-url URL` | HTTP URL | `backend.base_url` |
| `--model NAME` | String | `backend.model` |
| `--endpoint PATH` | API path | `backend.endpoint` |

Precedence is built-in defaults, YAML, then explicit CLI overrides. Custom relative Workspace-Bench `dataset.output_dir`
paths resolve from the repository root inside a checkout and from the current directory elsewhere.
Other relative YAML paths resolve from the YAML file. CLI paths resolve from the
current directory. Unknown YAML fields are rejected. For Router runs, use `--base-url`
for the transparent upstream and `--metrics-url` for vLLM metrics.

DSH and ZCode use these agent token budgets. Set `--context-window` to the served model's context limit.
Omitting these flags preserves the YAML values or built-in defaults. Claude Code uses its own environment
variables for token budgets.

Terminal-Bench skips scoring by default. Add `--with-correctness` to run Harbor's verifier for each task.
After a completed batch, the command exits with code 1 when scoring was requested and no task has a valid
reward. A recorded reward of zero is valid. Code 0 permits partial scoring, so check `evaluation_coverage`
in `correctness.json` for the fraction of tasks scored.
If the scoring modes differ or are unknown, `compare` reports task duration, run wall time, and throughput as
diagnostic metrics.

For SWE-bench, `--with-correctness` validates the evaluation configuration before the run, defaulting to the current Python
environment and standard evaluation settings. Run and evaluation configurations are separate. After successful
finalization, the actual run directory is evaluated, with results in a unique directory under its `evaluations/`.
Run exceptions or interruption skip evaluation and propagate the original failure. Evaluation returns 0 for normal
scoring (including unresolved), 1 for evaluation errors, 2 for configuration errors, and 130 for evaluation interruption.
Failed tasks do not prevent completed tasks from being evaluated; no completed tasks yields exit 1.
See [Evaluate SWE-bench](../how-to/run-benchmark.md#evaluate-swe-bench-verified-correctness)
for examples and environment requirements.

## `evaluate` for Workspace-Bench

`evaluate --result-path RUN_DIR [--config YAML] [--output-dir DIR]` selects the judge using
`manifest.json` → `config.dataset.name`. Workspace-Bench judge YAML accepts `baseUrl`, `model`, `apiKey`,
optional `model_name` and `timeout_seconds` (default 3600 per task). A complete set of `JUDGE_BASE_URL`,
`JUDGE_MODEL` and `JUDGE_API_KEY` can supply the credentials and model when no YAML is passed.
The exit code is 0 when all selected tasks were scored and 1 for an incomplete evaluation.

When regrading on another host, mount the prepared dataset at the absolute path recorded in the run.
Copying only the result directory leaves the judge without the original task inputs.
For a mirror of the Workspace-Bench repository, pass `--build-arg UPSTREAM_URL=<mirror-url>` when building
the judge image. The Dockerfile still fetches the pinned revision.

## `summarize`

Combine `summary.json` from one or more completed runs into CSV.

```text
vllm bench serve --agentinfer summarize RUN_DIR [RUN_DIR ...] [--output-csv CSV]
```

| Argument | Default | Description |
| --- | --- | --- |
| `RUN_DIR` | None; one or more | Completed result directories. |
| `--output-csv CSV` | `combined-summary.csv` | Output CSV path. |

## `compare`

Compare a set of baseline runs with a set of candidate runs.

```text
vllm bench serve --agentinfer compare --baseline DIR [DIR ...] --candidate DIR [DIR ...] [OPTIONS]
```

| Argument | Default | Description |
| --- | --- | --- |
| `--baseline DIR [DIR ...]` | None; required | One or more finalized baseline directories. |
| `--candidate DIR [DIR ...]` | None; required | One or more finalized candidate directories. |
| `--confidence FLOAT` | `0.95` | Confidence level used by the statistical report. |
| `--json` | `false` | Emit machine-readable JSON instead of the text report. |

Comparison accepts finalized runs with status `completed` or `failed` without additional options. Each run must
have a finish timestamp, valid summary and manifest schemas, and matching run identity and lifecycle status.
Running runs and missing summaries are still rejected.

When any included run failed, the report is diagnostic only: it shows status, available request coverage, errors,
and descriptive metrics. JSON marks `metadata.diagnostic_only=true` and records every run under
`metadata.baseline_runs` and `metadata.candidate_runs`. Confidence intervals and significance are `null` because
the executed request populations may differ. Missing planned counts remain unknown. Available Replay node errors
are read from `replay-execution.json`; the text report shows up to five per run, and JSON retains all of them.
The source artifacts are never modified.

See [Run a benchmark](../how-to/run-benchmark.md) for the procedure and
[Benchmark configuration](benchmark-config.md) for YAML fields.

## Additional options and Replay

`run` accepts an omitted `--config` and uses model defaults.
`run --metrics-url URL` selects the complete vLLM metrics endpoint. `summarize --output-figs-dir PATH` writes
distribution plots.

```bash
vllm bench serve --agentinfer replay --config agentinfer/agentbench/configs/replay_agentinfer.yaml --task-num 8
vllm bench serve --agentinfer replay \
  --trace-type tracelab \
  --task-num 8 --max-concurrency 4 \
  --base-url http://127.0.0.1:8000 --model MODEL_NAME
vllm bench serve --agentinfer replay --help
```

`replay` CLI overrides are derived from the configuration schema and map one-to-one to YAML fields:

| Argument | Type or value | Configuration field |
| --- | --- | --- |
| `--task-num INT` | `>= 1` | `experiment.task_num` |
| `--result-dir PATH` | Directory path | `experiment.result_dir` |
| `--max-concurrency INT` | `>= 1` | `experiment.max_concurrency` |
| `--task-timeout-seconds INT` | Seconds, `>= 1` | `experiment.task_timeout_seconds` |
| `--run-timeout-seconds INT` | Seconds, `>= 1`; omit for no total timeout | `experiment.run_timeout_seconds` |
| `--base-url URL` | HTTP URL | `backend.base_url` |
| `--metrics-url URL` | HTTP URL | `backend.metrics_url` |
| `--tokenizer-base-url URL` | HTTP URL; falls back to `backend.base_url` when omitted | `backend.tokenizer_base_url` |
| `--model NAME` | String | `backend.model` |
| `--endpoint PATH` | `/v1/chat/completions`, `/v1/completions`, or `/v1/messages` | `backend.endpoint` |
| `--api-key-env NAME` | Environment variable name | `backend.api_key_env` |
| `--trace-type NAME` | `agentinfer`, `inferact_codex_swebenchpro`, `agentX`, or `tracelab` | `replay.trace_type` |
| `--trace-path PATH` | File path; omitted uses the default dataset | `replay.trace_path` |
| `--trace-same-agent-gap-scale FLOAT` | `>= 0` (same-agent gaps only) | `replay.trace_same_agent_gap_scale` |
| `--trace-same-agent-gap-offset-seconds FLOAT` | Signed seconds | `replay.trace_same_agent_gap_offset_seconds` |
| `--trace-gap-scale FLOAT` | `>= 0` (all trace gaps) | `replay.trace_gap_scale` |
| `--max-replay-idle-seconds FLOAT` | Seconds, `>= 0` (pre-request wait only) | `replay.max_replay_idle_seconds` |
| `--interval-mode NAME` | `trace` or `lognormal` | `replay.interval_mode` |
| `--sample-seed INT` | Integer | `replay.sample_seed` |
| `--prompt-transport NAME` | `auto`, `chat_text`, or `completion_token_ids` | `replay.prompt_transport` |
| `--context-adjustment-mode NAME` | `strict` or `adaptive` | `replay.context_adjustment_mode` |
| `--context-micro-trim-max-tokens INT` | `>= 0` | `replay.context_micro_trim_max_tokens` |
| `--context-micro-trim-max-ratio FLOAT` | `0` to `1` | `replay.context_micro_trim_max_ratio` |
| `--prompt-calibration-tolerance-tokens INT` | `0` to `8` | `replay.prompt_calibration_tolerance_tokens` |
| `--request-timeout-seconds INT` | Seconds, `>= 1` | `replay.request_timeout_seconds` |

Structured fields such as `backend.chat_template_kwargs` and `replay.interval_lognormal` are not yet
CLI-overridable; set them in YAML. With `--config`, all other Replay overrides are optional. Without it, Replay
selects a packaged template from
`--trace-type` and requires `--trace-type`, `--task-num`, `--base-url`, and `--model`; `--max-concurrency` defaults to
`1`. A null `trace_path` uses the default AgentInfer, Inferact, or TraceLab dataset. Inferact and TraceLab download
pinned revisions and cache up to the first `task_num` complete records or sessions. An explicit `--trace-path`
overrides that source. See
[Trace Replay](../how-to/run-trace-replay.md).
