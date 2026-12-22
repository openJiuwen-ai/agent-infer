# Ready and Nightly job selection

The `ready` and `nightly-test` labels independently select their PR tests.
One [GPU upload](upload_pipeline.py) on the CPU queue computes the PR diff once
and selects the GPU jobs for both labels. CPU tests and their image keep their
existing triggers, including Nightly unit test coverage.
Scheduled builds and explicit `NIGHTLY=1` runs bypass the diff and run both Nightly accuracy jobs.

When at least one GPU job remains, the uploader includes one shared [image build and cleanup](gpu-image.yml).
Cleanup depends on the image and each selected test, including failed tests.
A documentation-only PR with just `nightly-test` schedules no GPU work. With `ready`,
the two single-L20 tests still need the image even if all two-L20 tests are skipped.

[test-ready.yml](test-ready.yml) and [test-nightly.yml](test-nightly.yml)
list shared inputs in `common_source_file_dependencies`
and job-specific inputs in `source_file_dependencies`. Only jobs with the latter key
participate in filtering. Each entry matches an exact repository-relative file or a
directory prefix ending in `/`. A change to any shared or job-specific input selects
the job. The uploader strips both keys and removes groups left empty by filtering.

Only the four adapter directories in `SCOPED_ADAPTERS` are filtered within `agentinfer/`.
The job lists follow the agents exercised by the corresponding test cases.
Changes to shared code or new source directories select every job in the requested lanes.

| Example PR changes | `ready` two-L20 jobs | `nightly-test` two-L20 jobs |
| --- | --- | --- |
| Claude, DSH or ZCode under `agentinfer/agentbench/agents/` | None | Both |
| `agentinfer/agentbench/agents/jiuwenswarm/` | All three | Baseline |
| Other `agentinfer/` paths, Docker inputs, shared CI files or E2E helpers | All three | Both |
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
  BUILDKITE_PULL_REQUEST_LABELS=ready,nightly-test \
  python .buildkite/upload_pipeline.py --gpu --filter-pr-changes --dry-run
```

Set `BUILDKITE_PULL_REQUEST_LABELS=nightly-test` to preview Nightly alone.
An empty preview prints `steps: []` and the real uploader skips the upload.
Omit `--filter-pr-changes` to preview all jobs without fetching. Run
`python -m pytest -q tests/tools/test_buildkite_pipeline.py` to check the rules locally.
