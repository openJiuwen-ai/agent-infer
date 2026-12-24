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
declares its own `source_file_dependencies`. List source and test directories so new
files in an existing module inherit the same triggers.

- A trailing `/` includes the directory and all subdirectories.
- A trailing `/*` matches only direct children. For example,
  `agentinfer/agentbench/agents/*` covers the registry and shared contracts.
  Each job lists its own adapter subdirectories separately.
- Directory rules ignore Markdown and reStructuredText files. An exact path
  matches one file, such as `pyproject.toml`.
- A quoted `!` prefix excludes a path from that job. Other changed files can
  still select the job.

Jobs without this key always run in their selected lane. The uploader strips the
key and removes empty groups before upload.

The Ready function job runs JiuwenSwarm native checks with a simulated model
and the local coding task with real vLLM. Only the two AgentInfer SWE-bench
jobs use the AgentCache scheduler. Terminal-Bench and the Nightly baseline use
upstream vLLM. A shared directory can select several jobs even if only one
benchmark uses the changed file.

When adding source files under `agentinfer/`, declare the paths in the jobs that
exercise them. The uploader checks additions against both pipelines, even when
only one label is present. An added path outside all job lists keeps all jobs in
the requested lanes, including in a mixed PR. Markdown and reStructuredText
additions do not activate this fallback. Edits to existing files use only the job rules.

| Example PR changes | `ready` two-L20 jobs | `nightly-test` two-L20 jobs |
| --- | --- | --- |
| Claude, DSH or ZCode under `agentinfer/agentbench/agents/` | AgentBench local smoke | Both |
| `agentinfer/agentbench/agents/jiuwenswarm/` | All three | Baseline |
| Files directly in `agentinfer/agentbench/benchkit/` or `agentinfer/scheduling/` | All three | Both |
| `agentinfer/agentbench/benchkit/evaluation/` | AgentBench local smoke and JiuwenSwarm SWE-bench | Both |
| `agentinfer/agentbench/configs/` | Both accuracy jobs | Both |
| Request proxy or files directly in `agentinfer/agentbench/replay/` | All three | Both |
| `agentinfer/agentcache/core/` or `agentinfer/scheduling/progress_ttl/` | JiuwenSwarm SWE-bench | AgentInfer |
| Existing AgentRouter or MORI files | None | None |
| Agent contracts, registry, shared CI and test helpers or unclassified source additions | All three | Both |
| `.buildkite/test-ready.yml` | All three | None |
| `.buildkite/test-nightly.yml` | None | Both |
| `tests/e2e/function/agentbench/` | AgentBench local smoke | None |
| Files directly in `tests/e2e/acc/` | Both accuracy jobs | Both |
| `tests/e2e/acc/cases/` | JiuwenSwarm SWE-bench | Both |
| `tests/e2e/acc/terminalbench/` | JiuwenSwarm Terminal-Bench | None |
| Only `docs/`, README files or unrelated unit tests | None | None |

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
