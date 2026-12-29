# Ready and Nightly job selection

The `ready` and `nightly-test` labels independently select their PR tests.
[pipeline.yml](pipeline.yml) keeps separate Ready and Nightly upload steps.
Each runs [upload_pipeline.py](upload_pipeline.py) for its own YAML file and
checks the PR diff independently. CPU tests and image steps keep their original
triggers. Scheduled builds and explicit `NIGHTLY=1` runs bypass the diff and run
both Nightly accuracy jobs.

GPU image build and cleanup still run even if a documentation-only PR with
`nightly-test` selects no tests. Cleanup waits for both uploads and their tests.
With `ready`, the two single-L20 tests still run.

A hard job failure cancels pending and running image builds, GPU pipeline uploads
and tests across the same build, including both lanes when both labels are set.
Each pytest invocation retains its usual failure reporting. The CPU upload stays
eligible because it registers CPU cleanup. Both image cleanup steps opt out of
fast-fail cancellation, but canceled dependencies can still prevent cleanup.

To verify cancellation, start a manual build on this revision with
`AGENTINFER_TEST_FAIL_FAST=1`, without PR labels or `NIGHTLY=1`. The two CPU
jobs require no images. After ten seconds `fail-fast-trigger` exits with status 1.
Expect a failed build and a canceled `fail-fast-sibling` (queued or running).
Omit the variable on normal builds. Setting it alongside a test lane will
intentionally fail that build too.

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

The [agent checkout wrapper](agent-checkout/README.md) fetches the target branch
alongside the PR head for each upload. The uploader checks both commits in
`FETCH_HEAD` and computes the merge base locally. It never fetches or relies on a
cached tracking branch. Deletions and both paths of a rename count. Non-PR
builds, scheduled builds, `NIGHTLY=1`, missing checkout data, empty diffs and
local Git errors keep all jobs eligible.

To preview a checked-out PR targeting `main`, fetch both refs from the target
repository in one operation. Selection messages go to stderr and the rendered
YAML goes to stdout.

```bash
git fetch origin refs/pull/156/head refs/heads/main
export BUILDKITE_PULL_REQUEST=156 BUILDKITE_PULL_REQUEST_BASE_BRANCH=main
python .buildkite/upload_pipeline.py .buildkite/test-ready.yml --dry-run
python .buildkite/upload_pipeline.py .buildkite/test-nightly.yml --dry-run
```

An empty preview prints `steps: []` and the real uploader skips the upload.
Unset `BUILDKITE_PULL_REQUEST` to preview all jobs without fetching. Run
`python -m pytest -q tests/tools/test_buildkite_pipeline.py` to check the rules locally.
