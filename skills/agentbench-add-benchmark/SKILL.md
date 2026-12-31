---
name: agentbench-add-benchmark
description: Assess, implement or validate a task benchmark for AgentInfer AgentBench run mode using a standalone plugin, existing agents and official evaluation. Use for adding a benchmark, mapping fields, adapting a runner or verifying benchmark onboarding under RFC 172.
---

# Add a benchmark to AgentBench

Work from the AgentInfer checkout with the package installed. For an assessment, trace a single official case
and report gaps before writing anything. For implementation, keep all contributions in `plugins/<id>/`.
Use [the contract](references/contract.md) and [the existing adapters](examples/paths.md) as needed.

1. Pin upstream data and evaluator revisions. Trace one case through instructions, allowed inputs, environment,
   expected output, official score and denominator. Record hidden test data and credentials separately.
2. Choose an existing runtime, profile and endpoint with evidence of compatibility. Distinguish local Git,
   a file workspace, a DSH instance container and a delegated trial. Record any unsupported combination.
3. Pick the smallest sufficient change. A local JSONL mapping needs a manifest. Override differing benchmark methods
   for custom formats. Add local hooks for a new environment, official callback or scorer.
4. Use the scripts below. Replace the greeting fixture, mapping, configuration, revision, README and assertions
   with the pinned upstream case. Keep generated data, secrets and results outside the plugin.
5. Run one case and one failure path. Check proxy session attribution, artifacts, deadline, cleanup and scoring.
   Report the base revision, commands, evidence locations, changed paths, unsupported features and untested matrix.
   Label fixture tests, real model runs and official evaluations separately.

## Example workflow

```bash
skill=skills/agentbench-add-benchmark
id=office_notes
python "$skill/scripts/scaffold.py" "$id" --root plugins --agent dsh
export AGENTBENCH_PLUGIN_ROOT="$PWD/plugins"
plugin="$AGENTBENCH_PLUGIN_ROOT/$id"
config="$plugin/configs/run.yaml"
python -m pytest "$plugin/tests" -q
agentinfer-bench prepare "$id" --config "$config"
python "$skill/scripts/validate.py" "$plugin" --base HEAD
run="$(mktemp -d)/run"
agentinfer-bench run --config "$config" --task-num 1 --result-dir "$run"
python "$skill/scripts/validate.py" "$plugin" --run "$run"
```

Use a clean worktree for `--base`. It checks tracked and untracked changes relative to the named revision.
Use the original base for a committed plugin. Choose a fresh prepared directory for a new revision.
For `inline`, add `--with-correctness` to the run. For `post_run`, follow the official evaluator instructions
and run `agentinfer-bench evaluate --result-path "$run" --config "$evaluation_config"`.
For `none`, report performance and delivery only. Never invent a score from process success or artifact presence.

If a required capability is missing, document the missing contract. Keep unrelated CLI, scheduler, agent
registry and Replay changes out of the benchmark contribution.
