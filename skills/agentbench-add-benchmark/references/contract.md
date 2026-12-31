# AgentBench plugin contract v1

Install the checkout with `uv pip install -e ".[dev]"`. The Python scripts import that package.
Only add absolute directories you trust to `AGENTBENCH_PLUGIN_ROOT` (use the OS path separator).
A plugin executes with the benchmark user's privileges. Keep input, model output and run archives outside
trusted code directories. The package also ships its own manifests under `agentinfer/agentbench/plugins/`.

## Selecting a benchmark

Set `dataset.name` in the run YAML to the benchmark plugin ID. Use `run --dataset-name <id>` for a CLI override.
`AgentBenchConfig.dataset` holds a `DatasetConfig`. Import `Task`, `prepare_dataset` and `PreparedDataset`
from `agentinfer.agentbench.benchkit.dataset`. Standard plugin rows carry the same ID in `benchmark`,
which becomes `Task.benchmark`. Existing built-in indexes and archived runs keep their original formats.

## Declaration and task

`plugin.yaml` requires a lowercase directory-matching ID, integer `api_version: 1`, version such as
`"1.0.0"`, environment list and agent-to-canonical-profile mapping. See the
[template](../templates/plugin.yaml.in). The default file adapter maps the source JSONL using
`fields` from standard key to upstream key. Omit the mapping for standard records. Set a reproducible
`revision`. A minimal normalized task looks like this.

```json
{
  "benchmark": "office_notes",
  "instance_id": "memo-01",
  "instruction": "Write a one-page meeting summary.",
  "difficulty": "easy",
  "metadata": {"input_dir": "inputs/memo-01", "output_files": ["memo.txt"]}
}
```

`input_dir` names an optional directory below the prepared data root. Stage selected inputs in `prepare`
when they are needed. Keep answer keys and rubrics out of input directories and instructions.
The agent receives a task without private metadata. Input symlinks, escaping paths and linked deliveries
are rejected. Use a new prepared root when changing the data. Default external data lives under
`.cache/agentbench/<id>` in the checkout or current directory. Explicit YAML paths resolve against the YAML.

## Python extension points

Set `entrypoint: benchmark.Notes` for a subclass of `agentinfer.agentbench.benchkit.plugin.BenchmarkPlugin`
in the same directory. Sibling modules can use relative imports. The constructor receives the validated
manifest and directory. Inherit the default constructor and override only required hooks.

| Method | Contract |
| --- | --- |
| `prepare(config)` | Use `prepare_rows(config, self.manifest.id, rows, source=..., revision=...)` with normalized rows. Stage public inputs under `config.output_dir`. |
| `get_environment(task, config)` | Return an `EnvironmentSpec` for a declared environment. Validate resource identity against trusted list or version. |
| `get_output_spec(task)` | Return `OutputSpec("files", "model_output", ("memo.txt",))` or `OutputSpec("patch")`. Directory and required names are relative. |
| `build_instruction(task, output_spec)` | Return `TaskInstruction(text)` for automatic delivery and agent constraints. Use `verbatim=True` for complete official prompts. |
| `evaluate(context)` | Return `EvaluationResult` from `benchkit.plugin_evaluation` with an official finite score and JSON evidence. |

Standard preparation publishes `instances.jsonl`, `task-lists/all.txt` and `manifest.json`.
Preserve task-list order. Set `dataset.selection_path` for a different list. Keep runtime secrets in environment
variables. The benchmark records plugin and data versions, selected IDs, task plans and proxy requests.

## Execution and environments

Use `file_workspace` for initial files and nonempty regular-file delivery or `git` for
`metadata.repo`, `metadata.base_commit` and `model.patch`. An empty patch means export succeeded with no changes.
The default file checker does not parse document formats. For format constraints override `Environment.collect`.

DSH can use `swebench_container` with `agent.sandbox: container`, patch output and an image compatible with
the existing Git checkout, host networking, Node and DSH setup. Supply a trusted manifest `image` or resolve
it per task in `get_environment`. Follow the existing container config for architecture and registry options.
This path owns its agent process and supports post-run evaluation. Harbor tasks require their own trial adapter.

`execution.entrypoint: runner.execute` names an async function taking `(task, context)`.
Call `await context.run_agent()` and return its result. A bounded retry can pass a replacement prompt.
The workspace, proxy, session and deadline are reused. Repeated invocations write into separate attempt folders.
For a custom `environment_adapter: environment.MyEnvironment`, subclass `benchkit.environment.Environment`.
Implement async hooks as needed. `preflight(config, check_agent)` returns runtime evidence.
`prepare_resources(plans, cache, owner, ensure_cache)` runs once.
Then `setup(context, cache, owner, prepare_workspace)`,
`collect(context, result)` and `cleanup(context)` operate on each task. Collection returns missing artifact names.
Cleanup also runs on setup failure, cancellation and timeout. Keep per-task state on the context.

## Official correctness

Set `evaluation.mode` to `inline`, `post_run` or `none`. Supply a synchronous `evaluation.entrypoint`
such as `evaluation.evaluate` or override the method. Bound subprocess and network waits inside the evaluator.
The inline context has a live workspace. Post-run evaluation uses archived task artifacts and parsed YAML
in `context.config`. Read `context.artifacts / "output"` or `model.patch`.
Record raw evidence per case. A valid zero counts as scored. For skipped or erroneous cases return
`EvaluationResult(None, raw, "skipped", reason)` or the corresponding `"error"` status.
The default summary reports the mean over valid scores and coverage over all selected IDs.
Override `evaluate_run` or `aggregate` if the official batch denominator or metric differs.
Preserve the upstream result and scoring version. A performance-only benchmark uses `none`.
