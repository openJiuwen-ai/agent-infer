# Ready and Nightly job selection

The `ready` and `nightly-test` labels independently select their PR tests.
One [GPU upload](upload_pipeline.py) on the CPU queue computes the PR diff once
and selects the GPU jobs for both labels. CPU tests and their image keep their
existing triggers, including Nightly unit test coverage.
Scheduled builds and explicit `NIGHTLY=1` runs bypass the diff and run both Nightly accuracy jobs.

The [bootstrap](pipeline.yml) defines the GPU image build and cleanup in `gpu_image_steps`.
The uploader adds these steps once when at least one GPU job remains.
Cleanup depends on the image and each selected test, including failed tests.
A documentation-only PR with just `nightly-test` schedules no GPU work. With `ready`,
the two single-L20 tests still need the image even if all two-L20 tests are skipped.

Each two-L20 job in [test-ready.yml](test-ready.yml) and [test-nightly.yml](test-nightly.yml)
lists all its inputs in `source_file_dependencies`, including shared CI and test files.
Entries match exact repository-relative files or directory prefixes ending in `/`.
Quote entries that start with `!` to exclude a file or directory from that job.
A job runs if any changed path matches an inclusion and no exclusion for that path.
Jobs without this key always run in their selected lane. The uploader strips the key
and removes empty groups before upload.

The native runtime job uses a simulated model. Only the two AgentInfer SWE-bench
jobs use the AgentCache scheduler. Terminal-Bench and the Nightly baseline use
upstream vLLM. Each job tracks its own runtime, benchmark modules and case files.

When adding source files under `agentinfer/`, declare the paths in the jobs that
exercise them. The uploader checks additions against both pipelines, even when
only one label is present. An added path outside all job lists keeps all jobs in
the requested lanes, including in a mixed PR. Markdown and reStructuredText
additions do not activate this fallback. Edits to existing files use only the job rules.

| Example PR changes | `ready` two-L20 jobs | `nightly-test` two-L20 jobs |
| --- | --- | --- |
| Claude, DSH or ZCode under `agentinfer/agentbench/agents/` | None | Both |
| JiuwenSwarm hooks, profiles or runner | All three | Baseline |
| JiuwenSwarm `terminalbench_entry.py`, Terminal-Bench runner or Harbor JiuwenSwarm adapter | Terminal-Bench | None |
| `agentinfer/agentbench/benchkit/swebench.py` or SWE-bench evaluation | JiuwenSwarm SWE-bench | Both |
| `agentinfer/agentbench/configs/swebench_vllm_jiuwenswarm.yaml` | JiuwenSwarm SWE-bench | Baseline |
| Benchmark runner, request proxy or `tests/e2e/helpers/benchmark.py` | Both accuracy jobs | Both |
| `agentinfer/agentcache/core/`, scheduling runtime or progress TTL | JiuwenSwarm SWE-bench | AgentInfer |
| Existing AgentRouter, MORI or replay runner files | None | None |
| Agent contracts, registry, scheduling identity, shared image inputs or unclassified source additions | All three | Both |
| `.buildkite/test-ready.yml` | All three | None |
| `.buildkite/test-nightly.yml` | None | Both |
| `tests/e2e/function/agentbench/jiuwenswarm/test_native_runtime.py` | JiuwenSwarm native runtime | None |
| `tests/e2e/acc/test_correctness.py` | JiuwenSwarm SWE-bench | Both |
| AgentInfer SWE-bench case JSON | JiuwenSwarm SWE-bench | AgentInfer |
| Baseline SWE-bench case JSON | None | Baseline |
| Terminal-Bench accuracy test or its case JSON | JiuwenSwarm Terminal-Bench | None |
| `tests/e2e/acc/conftest.py` or `tests/e2e/acc/output.py` | Both accuracy jobs | Both |
| Only `docs/`, root README, unit tests or the local smoke matrix | None | None |

The uploader fetches the target branch from `origin` and compares its merge base with
`HEAD` to cover the whole PR. Deletions and both paths of a rename count. Non-PR
builds, scheduled builds, `NIGHTLY=1`, empty diffs and Git failures (including a
missing merge base or a 60-second fetch timeout) keep all jobs eligible.

To preview selection for a checked-out PR targeting `main`, run the following from
the repository root with `origin` pointing to the target repository. Selection
messages go to stderr and the rendered YAML goes to stdout.

```bash
BUILDKITE_PULL_REQUEST=156 BUILDKITE_PULL_REQUEST_BASE_BRANCH=main \
  BUILDKITE_PULL_REQUEST_LABELS=ready,nightly-test \
  python .buildkite/upload_pipeline.py --gpu --filter-pr-changes --dry-run
```

Set `BUILDKITE_PULL_REQUEST_LABELS=nightly-test` to preview Nightly alone.
An empty preview prints `steps: []` and the real uploader skips the upload.
Omit `--filter-pr-changes` to preview all jobs without fetching. Run
`python -m pytest -q tests/tools/test_buildkite_pipeline.py` to check the rules locally.
