# Existing paths and extension choices

See the [built-in adapters](../../../agentinfer/agentbench/plugins) and
[external lifecycle tests](../../../tests/agentbench/test_benchmark_plugins.py).

| Path | Reuse | Benchmark responsibility |
| --- | --- | --- |
| SWE-bench local | Git cache, checkout, profile prompts and patch export | Instance, repository, pinned commit, official harness |
| SWE-bench container | DSH installation, image cache, architecture checks and teardown | Official image per instance or explicitly trusted compatible image |
| Terminal-Bench | Harbor agent adapters, per-task gateway, Docker lifecycle | Pinned tasks, Compose or build context, inline verifier |
| Workspace-Bench | Dedicated isolated worker, JiuwenSwarm or DSH | Role inputs, official Runner callback, one conditional retry and Judge |

For a new file-based task, start with the JSONL template. For an official callback,
reuse the task context rather than opening another model connection.
For a compatible Harbor derivative, examine the Terminal-Bench delegation and verify task naming,
trial artifacts, gateway identity and the evaluator before advertising support.
Preserve the distinction between pulling a declared image and building from a Dockerfile.
A pull failure does not select a build implicitly.

The built-ins wrap their existing runners so existing selections, time boundaries, sandboxing
and scoring protocols remain available. New standard plugins use the public contract by default.
