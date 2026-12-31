# Run a Benchmark

This guide compares a cold upstream vLLM async scheduler with the AgentInfer Progress-TTL agent-aware scheduler using
the same Claude Code workload. BenchKit records both arms through the same Request Proxy to avoid observation-path bias.
It also covers SWE-bench Verified correctness evaluation, including automatic scoring after a run.

For office-file tasks, see [Run and grade Workspace-Bench Full](#workspace-bench-full).

## Prepare the Environment

The workflow requires:

- Linux, Python 3.10 or later, and vLLM 0.31.0.
- CUDA GPUs capable of running the target model; the script defaults to two tensor-parallel workers.
- Claude Code, tmux, and Git, with Claude Code authentication completed.
- A model that supports Anthropic `POST /v1/messages`.

Run Claude's `plan-subagent` profile as a non-root user (`id -u` must not be `0`). This profile uses
`--permission-mode bypassPermissions`; Claude rejects root/sudo execution with
`--dangerously-skip-permissions cannot be used with root/sudo privileges for security reasons`.
Use an account that can read the code and dataset and write the workspace and results. With `--with-correctness`,
the same account also needs Docker access; verify it with `docker info`. Otherwise, run standalone `evaluate`
after generation in an environment with Docker access.

At startup, the framework selects `Yes, I trust this folder` in Claude's workspace trust dialog and confirms only
once that option is highlighted, including when `No, exit` is the default. Unrecognized selections are not confirmed.
While `esc to interrupt` is visible, Claude is treated as busy even if its input prompt is also shown.
Plan approval recognizes wrapped text and case changes, including `Yes, and switch to BYPASS PERMISSIONS`.
If the same approval prompt remains visible for 5 seconds, confirmation is retried once to handle an ignored initial key.
File edits and other highlighted Yes confirmations use the same bounded retry. It resets when the prompt clears;
confirmation is not retried when Yes is no longer selected.

Create an environment and install AgentInfer from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "vllm==0.31.0"
python -m pip install -e .
```

## Prepare SWE-bench Data

```bash
vllm bench serve --agentinfer prepare swebench \
  --output-dir agentinfer/agentbench/data/swebench
```

For missing task-source commits, the shared downloader tries GitHub directly twice, then tries the configured
mirror twice after network failures. Both routes use HTTP/1.1 with a 60-second timeout per fetch.
Buildkite sets `GITHUB_GIT_BASE_URL=https://gh-proxy.com/https://github.com/` as the fallback; the image
does not install a global GitHub URL rewrite. An unset mirror selects two direct attempts only.
HTTP 429 and explicit rate-limit or abuse-detection responses, including secondary-limit HTTP 403, wait
20, 40, then 80 seconds plus up to five seconds of random jitter within that attempt budget.
HTTP 408, HTTP 5xx, and other transport failures wait five seconds. Ordinary HTTP 403 and authentication,
ownership, or missing-ref errors fail immediately. Waiting respects cancellation and the caller's deadline.
The E2E sudo wrapper explicitly forwards `GITHUB_GIT_BASE_URL` to benchmark subprocesses.
Host checkout fallback uses the same proxy; install the
[checkout policy](../../../.buildkite/agent-checkout/README.md) on the agents to update it.

The command creates `instances.jsonl`, `task-lists/default.txt`, and `manifest.json`.

Preparing the same directory again reuses a complete SWE-bench Verified export. Preparation
uses a file lock and publishes the manifest after the index and selection, allowing interrupted
exports to be retried. Repository caches reuse each task's `base_commit`, and each run exports
a separate workspace for agent edits. Cache writes are locked and fetched commits retain Git refs.

The CI accuracy service persists the dataset directory on the Docker host at
`${AGENTINFER_SWEBENCH_CACHE_DIR:-/var/cache/agentinfer/swebench}`. Set this variable before
running Compose to choose another location. Subsequent builds on that host reuse task inputs
and source commits while producing fresh workspaces and evaluation results.

## Run SWE-bench in the Official Instance Container

Set `agent.sandbox: container` to run DSH inside the official per-instance image instead of a host
workspace. The host starts one container per task, injects Node and DSH, runs DSH in `/testbed`, and
collects the staged diff as the model patch. The image already contains the repository and its conda
environment, so the agent does not spend turns bootstrapping Python or dependencies.

```yaml
agent:
  type: dsh
  sandbox: container
  profile: single
  container:
    arch: arm64
    network: host
    node_executable: /opt/agentbench/node/bin/node
    dsh_package: /opt/agentbench/dsh   # npm install root, not only the dsh package
    workdir: /testbed
```

```bash
PYTHONPATH=. vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm_container.yaml
```

Notes:

- Docker must be able to see `swebench/sweb.eval.<arch>.<instance>:latest`. Configure
  `agent.container.registry.mirrors`, `username_env`, and `password_env` to use a mirror or Docker Hub
  credentials; credentials are used from a throwaway Docker config.
- `network: host` is required because DSH reaches the loopback Request Proxy. With host networking,
  code in the task can also reach any other service the host exposes on a loopback address; enable
  container mode only where that boundary is acceptable.
- The image architecture is explicit: when an arm64 image is unavailable, set `container.arch: x86_64`
  and provide a matching x86_64 Node. There is no automatic architecture fallback.
- Container mode fixes the first `task_num` selected IDs (all IDs when unset). Each must occur
  exactly once in the dataset index. An empty selection fails before execution.
- Batch image preparation precedes task execution and counts toward `run_timeout_seconds` when set.
  Each worker shares `task_timeout_seconds` across its image check, launch lock, startup, baseline
  verification, Node/DSH setup and execution. A shorter startup timeout is a setup failure.
  Evidence collection and container removal each have a separate `cleanup_timeout_seconds` budget.
  If the host times out waiting for Docker, the runner signals the process group started by GNU
  `timeout` before collecting the patch. If the group is unavailable, it falls back to matching
  the headless DSH command inside the task container.
- Check `evidence/swebench-cleanup.json` after the workers exit. It records removal errors in
  `errors` and missing or inconsistent task results in `worker_errors` by instance ID. An incomplete
  batch exits with an error and retains the results of other workers.
- Both scoring commands check the dataset base against the verified instance in `container.json`.
  The bytes of `model.patch` must match the length and SHA-256 in both `container.json` and
  `dsh-run-status.json`. Regenerate older container runs that lack this evidence.
- Both commands infer the scoring architecture from the recorded generation settings and image
  evidence for the graded tasks. Resolve conflicting evidence or explicitly set `arch` in the
  evaluation YAML. AgentBench adapts the SWE-bench 4.1.0 entrypoint to use the selected architecture.
- Local workspace mode remains the default (`sandbox: local`).
- Inside the container, DSH runs unconfined (`danger-full-access`): the disposable container is the
  isolation boundary, while the official images usually lack a bubblewrap/Landlock backend and headless
  mode has no approval channel. The image's `testbed` conda environment is prepended to `PATH`, so
  `python` and `pytest` use the preinstalled environment.

## Run Terminal-Bench 4.1.0

Use a Linux host with Docker Compose, a reachable local Docker bridge, and Harbor 0.25.0
installed in a Python 3.12 environment. Agent binaries must match the Docker platform.
Set `HARBOR_EXECUTABLE` to select the Harbor CLI for `prepare` and `run`.
The default data directory is `agentinfer/agentbench/data/terminalbench`.

```bash
vllm bench serve --agentinfer prepare terminalbench
vllm bench serve --agentinfer prepare terminalbench --with-images --task-nums 4
```

An existing complete export of the same version can be reused with `--with-images`. Increasing `--task-nums`
extends the prefix and reuses compatible images. Docker selects the native platform for each pinned image.
The preparation report is `images.json`. Retry an interrupted export with the same `--output-dir`.
For a new export, choose an empty directory and update the dataset paths in the run config.

The example config defaults to JiuwenSwarm 0.2.8 `agent.code.normal`. Build its container runtime once
from an environment with WorkSwarm 0.2.8, OpenJiuwen 0.1.20, and uv. Set `AGENTBENCH_JIUWENSWARM_RUNTIME`
to an existing runtime directory to reuse it.

```bash
python -m agentinfer.agentbench.benchkit.jiuwenswarm_runtime --output-dir "$PWD/.runtime/jiuwen"
export AGENTBENCH_JIUWENSWARM_RUNTIME="$PWD/.runtime/jiuwen"
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/terminalbench_vllm.yaml \
  --task-num 4 --max-concurrency 2 --result-dir results/terminalbench
```

Set the model and URL in the example config. To select Claude `single` or DSH `single`/`plan-subagent`,
use the commented examples with their endpoints. Claude needs a native Linux CLI. DSH needs 0.2.1-rc.2
and Node.js 22.19.0 or later within the 22.x series, or Node.js 24 or later.
Use `DSH_NODE_EXECUTABLE` to select a specific Node binary.

By default, `run` executes the agent, keeps its artifacts and logs, and records requests in `requests.jsonl`.
Image preparation covers only what the agent needs and the summary marks scoring as `skipped`.
Add `--with-correctness` to enable Harbor's official verifier for each task. `correctness.json` then records
rewards and coverage, including available rewards after an incomplete run. Both modes prepare the required
images before timing starts and show per-task progress.

## Workspace-Bench Full

### Prepare the data

Run these commands at the repository root on Linux with Git, `unzip`, and access to GitHub and Hugging Face.
Preparation downloads both Full task trees and
both role filesystem archives (about 38 GB compressed for the archives alone). Reserve space for extraction, the
role snapshots and concurrent task copies.

```bash
vllm bench serve --agentinfer prepare workspacebench --config agentinfer/agentbench/configs/workspacebench_vllm.yaml
```

`prepare` and `run` share the YAML `dataset.output_dir`. Custom relative paths resolve from the repository root
inside a checkout and from the current working directory elsewhere.
To override it for one invocation, pass `--output-dir PATH` to each command. The default is
`agentinfer/agentbench/data/workspacebench/`. In each case, `prepare` puts the official source in
`upstream/` beside `instances.jsonl`. The host worker loads the runner from `upstream/evaluation/src/`.
Retry an interrupted prepare with the same destination. For an existing export of this revision that used an external
checkout, rerun `prepare` on that directory to add the missing `upstream/` and reuse the prepared data.
Workspace-Bench reads `task-lists/all.txt` from the prepared dataset, with English then Chinese for each task ID.
Set `--task-num N` or `experiment.task_num` to run the first N entries. With no limit, all 776 entries run.

### Run JiuwenSwarm or DSH on the host

The example uses JiuwenSwarm `agent.code.normal`. DeepSeek Harness (DSH) supports `single` and `plan-subagent`.
All three profiles use the Linux host and the `/v1/chat/completions` endpoint.

Prepare the inputs once using the same `prepare` command. Each run copies the complete role workspace into a fresh
directory per task, collects deliverables and trace, and cleans up the working copy. The official runner uses
copy-on-write when available and falls back to copying file contents.

For JiuwenSwarm, activate the Python environment with AgentInfer, WorkSwarm 0.2.8 and OpenJiuwen 0.1.20.
Both runtimes require bubblewrap (`bwrap`) and `uv`.
Workspace-Bench uses a system Python under `/usr` to prepare a separate environment with `python-docx`, `pandas`,
`openpyxl`, and `python-pptx`. On the first run, `uv` fetches these packages during preflight. Set
`UV_DEFAULT_INDEX` when using a package mirror.
JiuwenBox mounts the environment read-only and checks it before starting the agent.
Set `dataset.workspacebench_python_packages` to a complete list of `name==version` pins to add or remove packages.
Runs reuse the environment for the same interpreter and package list.
Tools such as LibreOffice, Poppler, and Pandoc depend on the host installation.
JiuwenSwarm calls file and Bash tools within JiuwenBox. DSH uses its native `workspace-write` sandbox and
checks the Office interpreter inside it during preflight.
For Word tasks, the prompt lists workspace-relative paths to Excel files that match the original inputs byte for byte.
If a workbook declares a single-cell range for a sheet with more data, the task copy gets its used range repaired.
If the agent finishes with missing or invalid deliverables, it gets one retry within the remaining task timeout.
After collection, tasks still missing valid files are recorded as `missing_deliverable`.
A worker exit error is recorded as `harness_error` for that task. The remaining tasks continue.

```bash
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/workspacebench_vllm.yaml \
  --task-num 4 \
  --base-url http://127.0.0.1:8000 --model YOUR_MODEL --result-dir results/wsb-jiuwen-host
```

For DSH, use CLI version `0.2.1-rc.2` and put a supported Node version (`^22.19.0 || >=24`) on `PATH`.
The single profile completes the task directly. In plan-subagent mode the lead delegates read-only exploration,
waits for the report, obtains plan approval, and produces the files. Each run records the lead and child tool
calls in the official trace and preserves DSH session logs under `official/<id>/raw/`.

```bash
for profile in single plan-subagent; do
  vllm bench serve --agentinfer run --config agentinfer/agentbench/configs/workspacebench_vllm.yaml \
    --agent-type dsh --agent-profile "$profile" --agent-executable dsh \
    --task-num 4 --max-concurrency 2 --result-dir "results/wsb-dsh-$profile"
done
```

### Official rubric grading

Grading uses upstream revision `3fbd0f1a` to reproduce the judge used in the 32-task run. The adapter validates
rubric indices and Boolean verdicts before this judge converts them into scores. Docker is required for grading.
Build the judge image using the official checkout downloaded by `prepare`. Set
`AGENTBENCH_WORKSPACEBENCH_IMAGE` to use an existing judge image.

```bash
DATA=agentinfer/agentbench/data/workspacebench  # Set to your prepared data directory.
WSB_UPSTREAM="$DATA/upstream"
docker build -t workspace-bench:local -f "$WSB_UPSTREAM/evaluation/docker/Dockerfile" "$WSB_UPSTREAM"
docker build -t agentinfer/workspacebench:3fbd0f1 -f docker/workspacebench.Dockerfile .
```

Run `vllm bench serve --agentinfer evaluate --result-path results/wsb-jiuwen-host` with a trusted Anthropic-compatible judge.
Keep `manifest.json` in the run directory. The standalone `evaluate` command uses its `config.dataset.name`
to select the evaluator.
The first terminal invocation prompts for the judge base URL, model ID, and API key with hidden key input. It saves
the settings to `~/.config/agentinfer/workspacebench-judge.yaml` with owner-only access and loads them on later runs.
The config directory follows `XDG_CONFIG_HOME` when set. A complete `JUDGE_BASE_URL`, `JUDGE_MODEL`, and
`JUDGE_API_KEY` set takes precedence over the saved settings. An explicit config takes highest precedence.

Add `--with-correctness` to score after performance measurement finishes. The judge sees the task inputs,
execution evidence, and candidate deliverables. A judge configuration can also be supplied using `evaluate --config` or
`run --evaluation-config`. Its fields are `baseUrl`, `model`, `apiKey`, optional filename-safe `model_name`, and
optional per-task `timeout_seconds`. Values can reference environment variables using `${VAR}`.

The host relay holds the real API key and must be able to reach the judge service. The judge container calls the
configured model through its task-local relay.

Each run records its selection and execution environment in `workspacebench.json`. Each task's `official/<id>/` contains
`output/`, `agent.json` and native logs under `raw/`. Every evaluation writes a new
`evaluations/<id>/correctness.json`, plus `rubrics_judge--<model_name>.json` and the official dependency graph
for each scored task when available.
Retain
the dataset inputs for regrading. Earlier container runs use the image recorded in their manifest.
The report gives the proportion of passed rubrics among scored rubrics and
the proportion of selected tasks with a complete judgment, separately for each language. Incomplete
evaluations exit nonzero and retain available scores.
[Official evaluation code](https://github.com/OpenDataBox/Workspace-Bench/tree/3fbd0f1a136720fece86786545983e26642c3db2/evaluation)

## Run One Cold Comparison

The repository script starts the baseline, runs the workload, stops the service completely, starts the candidate,
and prints the comparison report:

```bash
REPO=$PWD \
VENV=$PWD/.venv \
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 \
TASK_NUM=1 \
CONCURRENCY=1 \
bash tests/agentbench/run-scheduler-e2e-compare.sh
```

Set `TENSOR_PARALLEL_SIZE=1` when the model fits on one GPU. Set `VLLM_EXTRA_ARGS` to append deployment-specific vLLM
arguments.

The script performs this sequence:

1. Starts the baseline with `vllm.v1.core.sched.async_scheduler.AsyncScheduler` and `--async-scheduling`.
2. Runs BenchKit with requests sent directly to the baseline vLLM server.
3. Stops the baseline process to clear process-local metrics and Prefix Cache state.
4. Starts the candidate with `AgentCacheAsyncSchedulerBridge`, the Progress-TTL controller, and lifecycle middleware.
5. Runs the same tasks, model, concurrency, and configuration, then compares the two finalized result directories.

If the model or virtual environment is elsewhere, set `MODEL` and `VENV` to absolute paths. The script rejects an
existing tmux session or lifecycle socket so an earlier run cannot contaminate the experiment.

## Scale Up the Experiment

After the one-task smoke run succeeds, increase task count and concurrency:

```bash
REPO=$PWD \
VENV=$PWD/.venv \
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 \
TASK_NUM=64 \
CONCURRENCY=32 \
bash tests/agentbench/run-scheduler-e2e-compare.sh
```

Use repeated cold runs for release decisions. Give every run a new result directory and keep the commit, task set and
order, model, agent profile, timeouts, tensor parallelism, vLLM arguments, and hardware identical.

## Compare Again or Summarize

Compare one or more finalized runs:

```bash
vllm bench serve --agentinfer compare \
  --baseline results/vllm/run1 results/vllm/run2 \
  --candidate results/agentinfer/run1 results/agentinfer/run2
```

Reinstalling upstream vLLM can overwrite the `vllm` script. In that case use the standalone
[`agentinfer-bench`](../reference/benchmark-cli.md) entry point, which runs the same BenchKit subcommands: replace
the `vllm bench serve --agentinfer` prefix with `agentinfer-bench`.

```bash
# Supplemental entry point, equivalent to the default command above:
agentinfer-bench compare \
  --baseline results/vllm/run1 results/vllm/run2 \
  --candidate results/agentinfer/run1 results/agentinfer/run2
```

Export run summaries to CSV:

```bash
vllm bench serve --agentinfer summarize \
  results/agentinfer/run1 results/agentinfer/run2 \
  --output-csv combined-summary.csv
```

See [Benchmark CLI](../reference/benchmark-cli.md) for command options,
[Benchmark configuration](../reference/benchmark-config.md) for YAML fields, and
[Run artifacts](../reference/run-artifacts.md) for output files. `completed` means that the agent process completed,
not that its patch is correct; read [Benchmark methodology](../explanation/benchmark-methodology.md) before making a
release claim.

## Evaluate SWE-bench Verified correctness

Evaluate existing AgentBench patches using official SWE-bench **4.1.0**. Only
tasks with outcome=completed are selected; the finalized run may contain failed
tasks. No model requests are made. Version 5 requires a different dataset schema.
The evaluation runner targets Linux and uses POSIX process groups for bounded
shutdown. On Windows, run it inside a Linux environment such as WSL2.

The configuration file is optional. By default, evaluation uses the Python
environment running AgentInfer, which must have swebench==4.1.0 installed:

```bash
vllm bench serve --agentinfer evaluate --result-path results/run-a
```

Defaults are 2 workers, a 1800-second instance timeout and a 7200-second overall
timeout. Use --config only for a separate interpreter or custom settings.

### Setup and evaluation

To use a separate evaluator with Docker access, create evaluation.yaml:

```bash
uv venv --python 3.12 /path/to/swebench-venv
uv pip install --python /path/to/swebench-venv/bin/python 'swebench==4.1.0'
```

```yaml
harness_python: /path/to/swebench-venv/bin/python
expected_harness_version: "4.1.0"
max_workers: 2
timeout_seconds: 1800
overall_timeout_seconds: 7200
cleanup_timeout_seconds: 30
```

```bash
vllm bench serve --agentinfer evaluate \
  --result-path results/run-a \
  --config evaluation.yaml \
  --output-dir results/run-a/evaluations/eval-001
```

The source needs finalized manifest/summary files, a consistent task index,
per-task results/prompts and the local Verified dataset referenced by the manifest.
Task IDs, repository and base commit are checked. With no completed tasks, no
score is produced. Relative interpreter paths resolve against the configuration
file; unknown fields and unsupported harness versions are rejected.
Preflight checks the installed SWE-bench version before importing evaluator modules
and collecting environment details; a version mismatch prevents scoring from starting.

Omit --output-dir to create a unique directory under the run's evaluations/.
Existing directories are not overwritten. Original patches, manifest and
performance summary are preserved. First use downloads official Docker images.
Finalization removes containers left by this evaluation in one batch. Cleanup
failures or timeouts are recorded in the evaluation manifest and mark the evaluation failed.

### Evaluate automatically after a run

Add `--with-correctness` to `run` to generate patches and evaluate them in one command:

```bash
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm.yaml \
  --result-dir results/run-a \
  --with-correctness
```

For a separate evaluator, also pass `--evaluation-config evaluation.yaml`.
`--config` selects the run configuration; `--evaluation-config` selects the evaluation
configuration described above. Omitting the latter uses the current Python environment
and default evaluation settings. Passing it without `--with-correctness` exits with code 2.
Evaluation configuration is loaded and validated before generation. Checks of Docker,
the installed SWE-bench version and other scoring requirements remain in the evaluation phase.

After performance aggregation, artifact writes and resource cleanup finish, completed tasks
in the actual run directory are evaluated. Results go under that directory's `evaluations/`;
the result path and correctness summary are printed. Scoring time is excluded from run timing,
and evaluation uses its own timeout and worker settings. The original performance summary
and patches are preserved.

Without the flag, run behavior is unchanged. Run exceptions or interruption skip automatic
evaluation and propagate the original failure. Valid finalized artifacts can still be scored
later using standalone `evaluate`. If some tasks fail but orchestration finishes normally,
only completed tasks are scored. With no completed tasks, the command exits 1 without a score.
Normal unresolved or empty-patch results exit 0; this does not mean every patch is correct.
Evaluation errors and interruption use the exit codes below.

### Results

Each selected task gets one record in task_results.jsonl. The correctness.json
counts contain exactly total, resolved, unresolved, empty_patch and error.
The only accuracy metric is resolved_rate = resolved / total; errors remain in
the denominator. This describes the completed-task subset, not all Verified tasks.

When `model.patch` is absent, a completed JiuwenSwarm task with `has_patch=false`,
`patch_bytes=0` and no task or patch export error counts as `empty_patch`.
DSH also requires `patch=no_changes` in its export status. A missing file for a
reported nonempty patch counts as an error. Failed source tasks are excluded even when
they have patches. F2P/P2P details stay in official per-task reports under raw/.
Commands, logs, versions, image identities and hashes are retained.

Exit codes: 0 for finalized evaluation without errors (unresolved is valid),
1 for input/execution/evaluation errors, 2 for invalid configuration, and 130
for interruption. Errors still produce summaries once the task set is known.

### Comparison

```bash
vllm bench serve --agentinfer compare-correctness \
  --baseline results/baseline/evaluations/eval-001/correctness.json \
  --candidate results/candidate/evaluations/eval-001/correctness.json
```

Comparison checks hashes, task sets, dataset contents, recorded generation
configuration/prompts, evaluator environment and image identity. Incompatible or
incomplete evidence yields insufficient_evidence; it never silently intersects
task sets. An unrecorded model checkpoint revision cannot be independently verified.

The JSON report lists regressions and improvements even when total accuracy is
unchanged. Any task regression fails the comparison; improvements do not offset
regressions. Exit codes: 0 (passed), 1 (regression detected), 2 (insufficient
evidence). This is a fixed-task check, not a statistical capability claim.

See the [official guide](https://www.swebench.com/SWE-bench/guides/evaluation/)
and [benchmark methodology](../explanation/benchmark-methodology.md).

## Select an agent and transparent Router

The shared `agentinfer/agentbench/configs/swebench_vllm.yaml` runs JiuwenSwarm with `agent.code.normal` by default.
To switch to Claude Code, DSH, or ZCode, comment out the active agent fields and uncomment the chosen block.
For Claude Code, also switch `backend.endpoint` to `/v1/messages`.
Claude Code's `plan-subagent` prompt directs the lead to implement and verify after plan approval, then end the turn
with a text-only summary of the changes and test results. Claude Code also supports `single` and requires the
Claude CLI and tmux.

This command selects WorkSwarm team mode for one task,
with up to eight child launches and four children executing model or tool work at a time.

```bash
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm.yaml \
  --agent-profile team.code.normal --max-subagents 8 --max-concurrent-subagents 4 \
  --task-num 1 --result-dir results/jiuwenswarm-smoke
```

DSH live runs require **0.2.1-rc.2** and Node `^22.19.0 || >=24`.
Put a supported Node on `PATH` first; activating a Python virtual environment does not switch Node.
DSH and runtime preflight look up `node` through `PATH` even when `--agent-executable` is an absolute path.
Install the required DSH version in the external environment and check versions:

```bash
node --version
npm install --global @deepseek-ai/dsh@0.2.1-rc.2
DSH_EXECUTABLE="$(command -v dsh)"
"$DSH_EXECUTABLE" --version
```

Prepare the SWE-bench data and vLLM service described above, then set dataset paths, backend address, and model name
in `swebench_vllm.yaml`. Merge these fields into that YAML, keeping `agent:` as an uncommented top-level section:

```yaml
agent:
  type: dsh
  profile: plan-subagent
  executable: dsh
  context_window: 262144
  max_tokens: 8192
backend:
  endpoint: /v1/chat/completions
```

Adjust the example context and output capacities to the actual backend. Check `max_model_len` from `/v1/models`
for the context limit. Declaring a smaller `context_window` restricts the client's available output budget even when
the model service supports a larger context. See [Benchmark Configuration](../reference/benchmark-config.md).

This example runs two tasks at task concurrency one; subagents may explore in parallel within a task:

```bash
RESULT_DIR="results/dsh-plan-subagent-$(date +%Y%m%d-%H%M%S)"
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm.yaml \
  --base-url http://127.0.0.1:8000 \
  --agent-type dsh --agent-profile plan-subagent --endpoint /v1/chat/completions \
  --agent-executable "$DSH_EXECUTABLE" \
  --task-num 2 --max-concurrency 1 --result-dir "$RESULT_DIR"
```

BenchKit creates the result directory; it must not already exist. For a global installation, replace
`--agent-executable` with the actual DSH path. Use `--agent-profile single` for a single agent.
The `single` profile runs without plan mode and omits `exit_plan_mode` from the model's tool list.
The `plan-subagent` profile enforces initial plan mode, read-only child tools, and plan-review approval.
The lead must wait for every child to complete successfully before submitting a plan for approval.
Only explicit plan-review questions are approved automatically.
After implementation and verification, the lead reports the changes and test results (including any required tests
that failed or were not run) in a text-only final response without calling tools.

The lead may execute at most 200 steps (`agent_step_limit`); Explore subagents may execute at most 100 steps.
A fourth identical read within the last eight tool calls
(same file, offset, and limit) stops the task. These limits produce `subagent_step_limit` and `subagent_read_loop`;
other unsuccessful child endings produce `subagent_failed`.
If the lead tries to finish in plan mode after all children have completed, it receives one recovery reminder
to submit its plan. Finishing again without approval produces `plan_not_approved`. The reminder does not exit
plan mode or approve the plan. Model length truncation is reported as `max_tokens`.
For both roles, four equivalent argument-validation errors or inactive-plan exit errors from the same tool
within the last eight tool results produce `validation_error_loop`. Successful calls age old errors out of the window.
In `plan-subagent`, the lead receives guidance to continue implementation or reply with the final result if it calls
`exit_plan_mode` after plan mode closes.
These controls run on DSH lifecycle events; the overall task timeout still applies.

DSH uses pi-ai Chat Completions through the Request Proxy and receives the prompt on stdin.
Runtime versions and the npm lockfile hash are recorded in `evidence/dsh-runtime.json`.
DSH runs currently reject a nonempty `backend.api_key_env`.

The default DSH cleanup budget is 10 seconds. Configure it through YAML's `experiment.cleanup_timeout_seconds`.
For example, increase it for large logs or slow storage:

```yaml
experiment:
  cleanup_timeout_seconds: 60.0
```

Log collection, patch flush waiting, and patch export share this budget. Flush waiting is limited to the smaller of
`patch_flush_seconds` and half the budget. An exhausted budget is reported as `cleanup_timeout`; existing execution
timeout or cancellation reasons are preserved. Cleanup details are recorded in
`tasks/<instance_id>/dsh-run-status.json`; successful completion still requires validated session evidence.

For Router runs use `swebench_agentinfer.yaml`, with `backend.base_url` pointing to the Router and
`backend.metrics_url` directly to vLLM. The Router forwards transparently without the old registration/cleanup API.

## Historical DSH execution record (2026-10-29)

The run `test-dsh-20261029-102951` exercised 16 SWE-bench Verified Astropy tasks
at task concurrency 8, with a 3600-second per-task timeout and no overall timeout.
It used DSH 0.2.1-rc.2, Node 24.22.1, Python 3.12.13 and
Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 in the plan-subagent profile.

| Observation | Result |
| --- | --- |
| Agent tasks completed / failed | 14 / 2 |
| Tasks with exported patches | 14 |
| Run wall time | 3614.25 seconds |
| Model requests successful / failed | 1971 / 1 |
| Request Proxy TTFT mean / P95 | 1.201 / 2.887 seconds |

Task 13033 timed out after a child repeatedly read the same source; its final
request was cancelled during cleanup. Task 13579 failed because the lead ended
without completing plan approval. These are observations from that dated run,
not outcomes guaranteed by the current runtime safeguards.

No official correctness evaluation was available for this run. The 87.5% agent
completion rate is not a SWE-bench resolved rate, and its long-tail behavior does
not establish normal-workload scaling. The [Chinese run record](../../zh/how-to/run-benchmark.md)
retains the full parameters, task evidence and reproduction example.

For captured traces, see [Trace Replay](run-trace-replay.md).

## Local smoke validation

Run `python -m pytest tests/agentbench/test_benchmark_smoke.py -q` without a model service to validate the
production CLI, configuration, workspace, dispatch, request proxy, and finalization. The local test runtime and
loopback backend do not establish model quality or performance. The scheduler comparison script uses fields
supported by the destination controller factory.

## ZCode

The [RFC #71](https://github.com/openJiuwen-ai/agent-infer/issues/71) adapter supports `single` and
`plan-subagent` on Linux. Build source commit `a9fe401eede6e6e5e01be9048679c206fe6f02d9`
(CLI `0.17.1`) with Node `24.14.0` and pnpm `10.33.2`, following ZCode's build instructions.
Point `agent.executable` at an executable launcher that runs the built `zcode.cjs` with a fixed Node path
and forwards all arguments.
The launcher must preserve `NODE_OPTIONS`. A Node preload module reads `prompt.txt` inside the process,
avoiding the OS limit on a single command argument; preflight verifies this capability.
Native SEA executables are not supported by this launch path.

Only CLI `0.17.1` is currently supported. Preflight requires an exact `--version` match; other versions,
including `0.17.10`, fail with `Expected ZCode CLI 0.17.1, got ...` before any task starts.
Rebuild using the verified source and toolchain above, or validate compatibility before updating the supported
version. Do not bypass the check. Preflight verifies the CLI version and required capabilities, **not the Git
commit that produced the bundle**. `launcher_sha256` hashes the launcher, not `zcode.cjs`; retain the actual
bundle hash and build provenance when reproducing experiments. All CLI probes use a temporary working directory,
private HOME and ZCode state paths, excluding inherited personal configuration and credentials.

```bash
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm.yaml \
  --agent-type zcode --agent-profile single \
  --agent-executable /absolute/path/to/zcode-launcher \
  --endpoint /v1/chat/completions --task-num 1 --result-dir results/zcode-single
```

Set `context_window` and `max_tokens` to the served model's limits. Only unauthenticated local backends
are supported; leave `backend.api_key_env` empty. Each task has independent ZCode state and a local adapter
endpoint that attaches canonical identity before forwarding to the Request Proxy. This endpoint also owns
synchronous Hook decisions, using the official CLI without patching ZCode.

`single` disables delegation. `plan-subagent` defaults to one read-only Explore delegation before plan approval
and lead implementation. Explore exposes and permits only Read, Glob and Grep, returning its report
as final text; task Hooks handle the lead's tool policy and approvals. Background work is disabled.
Permission modes are not OS sandboxes; use an
external sandbox or container for production benchmarks.

Set positive limits under `agent` in YAML, or override them with `--max-subagents` and
`--max-concurrent-subagents`:

```yaml
agent:
  type: zcode
  profile: plan-subagent
  max_subagents: 4
  max_concurrent_subagents: 2
```

This permits up to four accepted exploration launches per task, with at most two running together.
Both limits default to 1; the lead need not use the entire budget. Launch children in parallel in one response,
or in successive batches. Excess calls are rejected before execution, without queuing. Failed launches still
consume the total budget. Once a report is available, the lead may explore further or submit a plan;
approval requires all accepted children to finish without failure. No delegation is allowed after approval.
Non-default limits apply only to ZCode `plan-subagent`; `single` always disables delegation.
`--max-concurrency` controls task concurrency separately. `zcode-lineage.json` records limits, accepted launch
count, peak concurrency and delegation statuses, retaining unfinished calls on timeout or cancellation.

Task artifacts include raw `transcript.jsonl`, `zcode.stderr.log`, `zcode-hooks.jsonl`, `zcode-lineage.json`,
`zcode-config.json` and `zcode-run-status.json`. Patches use the existing `model.patch` format and exclude
only the current session's generated plan file. Execution completion is separate from independent scoring.

Native ZCode `turn.failed` details are preserved as `native_error` in `zcode-run-status.json`;
context capacity/compaction failures use `model_context_exceeded`. The advertised tools follow the
planning phase and constrain delegation to the task-owned read-only profile. Explore has eight tool
rounds, followed by a report without tools. When the child concurrency limit exceeds one, initial exploration
uses `tool_choice: required` and `parallel_tool_calls: true` to permit multiple delegations in one response.
Single-child delegation and approval retain named tool choice. Required choice means at least one call;
it does not force the model to fill all slots. Verify actual overlap and peak concurrency in the artifacts;
conversation messages are preserved. Prepare the task's test dependencies in its execution environment
before starting the agent.
Preflight requires the exact CLI version `0.17.1`. Nonzero exits without a more specific error are classified
as `harness_error` rather than an unapproved plan.
The model SSE stream emits a comment heartbeat every 15 idle seconds to prevent premature HTTP body timeouts.
Heartbeats produce no model content; task deadlines and ZCode's model progress checks remain active.
`zcode-run-status.json` records `prompt_loaded`, `execution_phase`, `model_stream_error_count` and
`last_model_error`, preserving earlier SDK stream errors and their log location even when the task times out.
Malformed auxiliary log records, missing fields and read errors are reported in `model_log_warnings` without
overriding task outcomes or cancellation. Error counts cover successfully parsed records only; a zero count with
parsing warnings does not establish that no model error occurred.

### WorkSwarm 0.2.8 Code modes

Run JiuwenSwarm on Linux with `bwrap`. Install `workswarm==0.2.8` (`openjiuwen==0.1.20`, Python 3.11–3.13)
and AgentInfer in the agent environment.
The executable remains `jiuwenswarm`. The aliases `code.normal` and `code.team` normalize to
`agent.code.normal` and `team.code.normal`. Team members and their descendants use the configured model and workspace.

Both profiles run unattended in normal code mode. AgentBench hides `switch_mode`, `enter_plan_mode` and
`exit_plan_mode` from the model. If the leader, a teammate or a subagent still requests one of these tools,
it receives a tool error and can continue in the original mode. No approval is granted automatically.
A real `chat.ask_user_question` or `plan.approval_required` event still fails the task with
`confirmation_hang`, even if the agent has already produced a patch.

Both profiles accept `--max-subagents N --max-concurrent-subagents C` (defaults 1/1, C ≤ N).
N counts cumulative successful child launches across the entire task, including teammates and descendants,
excluding the main agent/leader. Closing a child does not refund a launch; resuming an instance does not count again.
C limits distinct children executing model/tool work. Idle, queued, and child-waiting operations consume no slot.
Team members reserve a launch when registered. A member that fails to start releases the reservation.
A quota denial is returned to the calling tool so it can choose how to handle the remaining work.

The model request records whether the parent is waiting without doing other work at the time of the child's request.
It also marks teammates and asynchronous subagents as able to receive later work.

In `team.code.normal`, a newly spawned teammate can receive a direct plain-text message before it reports
`ready`. AgentBench waits for that teammate to enter `busy` and finish its first assignment before accepting
completion inferred from the leader's reply or team inactivity. Spawning a teammate alone does not delay
completion. Each teammate gets 30 seconds to start, counted from the first deferred completion signal
or from its first direct assignment if that comes later. Repeated messages do not restart the timer.
Expiry stops the wait for that teammate only. If work resumes, AgentBench discards the old completion
signal and waits for a new one. Task timeouts and cancellation still apply.

Run adapter tests without a model service using `python -m pytest tests/agentbench/agents/jiuwenswarm -q`.
The following command exercises the real runtime with a local simulated model.

```bash
AGENTBENCH_JIUWEN_NATIVE=1 python -m pytest tests/e2e/function/agentbench/jiuwenswarm/test_native_runtime.py -q
```

For the live SWE-bench test, set `AGENTBENCH_VLLM_URL`, `AGENTBENCH_VLLM_MODEL`, and
`AGENTBENCH_JIUWENSWARM_EXECUTABLE`. The test uses `swebench_vllm.yaml` and selects the JiuwenSwarm settings
through CLI flags. Set `AGENTBENCH_JIUWEN_TEST_CONFIG` to use a different YAML file.
Prepare the dataset and official evaluation environment before running `test_live_swebench.py`. Both modes
use the first task of the same selection. Pytest skips the test when the model URL or name is unavailable.

## Accuracy CI configuration

All four accuracy E2E agents use `swebench_vllm.yaml`. Each case selects its agent, profile, executable,
and endpoint through CLI overrides. DSH, ZCode, and JiuwenSwarm cases pass `--context-window` to match their serve limit.
Claude accuracy cases pass the serve context limit and an 8,192-token output budget through the Claude
environment variables. When pytest runs as root, the E2E helper reclaims the repo cache before each case,
hands it to the requested regular user, and returns it to root after the case, including on failure.
The cases use `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` with a 65,536-token server context and
reserve a loopback port per serve group. Ready selects JiuwenSwarm; nightly selects all four agents.
Jiuwen runs as root in CI. Its tracked native sandbox issue can still cause the job to fail.

`docker/Dockerfile` provides `ci`, `accuracy-jiuwen`, and `accuracy` targets with shared dependency stages.
The scorer and Jiuwen SDK are added for ready accuracy; nightly also installs the remaining agent CLIs.
Both accuracy targets use WorkSwarm 0.2.8 and OpenJiuwen 0.1.20, matching the upstream adapter.
The preflight initializes an isolated temporary home before checking the model client and execution hooks.
See the [accuracy E2E guide](../../../tests/e2e/acc/README.md) for triggers, scoring artifacts, and commands.
