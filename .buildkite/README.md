# Ready and Nightly job selection

The `ready` and `nightly-test` labels independently select their PR pipelines.
The [uploader](upload_pipeline.py) compares the PR with its target branch and
omits two-L20 jobs whose inputs did not change. Single-L20 tests, image builds
and CPU tests keep their existing triggers, including Nightly unit test coverage.
Scheduled builds and explicit `NIGHTLY=1` runs bypass the diff and run both Nightly accuracy jobs.

[test-ready.yml](test-ready.yml) and [test-nightly.yml](test-nightly.yml)
list shared inputs in `common_source_file_dependencies`
and job-specific inputs in `source_file_dependencies`. Only jobs with the latter key
participate in filtering. Each entry matches an exact repository-relative file or a
directory prefix ending in `/`. A change to any shared or job-specific input selects
the job. The uploader strips both keys and removes groups left empty by filtering.
If neither Nightly job matches, the upload step succeeds without calling the Buildkite agent.

| Example PR changes | `ready` two-L20 jobs | `nightly-test` two-L20 jobs |
| --- | --- | --- |
| `agentinfer/`, Docker inputs, shared CI files or E2E helpers | All three | Both |
| `.buildkite/test-ready.yml` | All three | None |
| `.buildkite/test-nightly.yml` | None | Both |
| `tests/e2e/function/agentbench/jiuwenswarm/test_native_runtime.py` | JiuwenSwarm native runtime | None |
| `tests/e2e/acc/test_correctness.py` | JiuwenSwarm SWE-bench | Both |
| AgentInfer SWE-bench case JSON | JiuwenSwarm SWE-bench | AgentInfer |
| Baseline SWE-bench case JSON | None | Baseline |
| `tests/e2e/acc/terminalbench/` | JiuwenSwarm Terminal-Bench | None |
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
  python .buildkite/upload_pipeline.py --filter-pr-changes --dry-run .buildkite/test-ready.yml
```

Use `.buildkite/test-nightly.yml` to preview the Nightly PR selection. A preview
with no matching jobs prints `steps: []`. Omit `--filter-pr-changes` to preview all jobs without fetching. Run
`python -m pytest -q tests/tools/test_buildkite_pipeline.py` to check the rules locally.
