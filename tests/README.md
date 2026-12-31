# AgentInfer Tests

Mirrors [vllm-project/vllm](https://github.com/vllm-project/vllm)
test structure under `tests/agentcache/core/`.

## Test files

### `tests/agentcache/entrypoints/test_serve_profile.py`

Unit tests for the `vllm serve MODEL --agentinfer` takeover in
`agentinfer/agentcache/entrypoints/cli/serve_profile.py` (upstream vLLM modules are stubbed).

| Test | What it verifies |
| ---- | ---------------- |
| `test_bare_flag_pins_async_and_async_bridge` | Bare flag injects async scheduling, async bridge, and middleware |
| `test_explicit_async_choice_is_preserved_with_matching_bridge` | `--async-scheduling`/`--no-async-scheduling` are preserved and select the matching bridge |
| `test_upstream_default_async_mode_uses_async_bridge_without_forcing` | Unset mode is pinned async so the agent-aware scheduler matches the engine |
| `test_explicit_scheduler_cls_conflicts` | `--scheduler-cls` combined with `--agentinfer` is rejected |
| `test_user_middleware_order_is_preserved_and_duplicates_removed` | User middleware runs first; duplicates are removed |
| `test_user_additional_config_merges_with_user_priority` | `--additional-config` deep-merges with user priority |
| `test_invalid_additional_config_json_is_rejected` | Invalid or non-object JSON is rejected |
| `test_run_agentinfer_serve_dispatches_enriched_namespace` | The enriched namespace reaches upstream serve with socket defaulting and the stderr transparency line |
| `test_run_agentinfer_serve_preserves_existing_socket` | An existing `AGENTCACHE_VLLM_LIFECYCLE_SOCKET` is preserved |
| `test_run_agentinfer_serve_requires_the_flag` | Takeover without `--agentinfer` is rejected |
| `test_run_agentinfer_serve_applies_upstream_cli_env_setup` | The takeover invokes the upstream `cli_env_setup()` before parsing |
| `test_lifecycle_socket_env_defaults_to_config_path` | An unset socket env defaults to `agentcache.lifecycle_socket_path` from `--additional-config` |
| `test_lifecycle_socket_env_and_config_conflict_is_rejected` | An env socket conflicting with a config socket is rejected |
| `test_transparency_line_omits_user_config_secrets` | The transparency line reports only injected `agentcache` keys, never arbitrary user config |

### `tests/agentcache/entrypoints/test_serve_flag_e2e.py`

GPU e2e tests for `vllm serve MODEL --agentinfer` through the installed
`vllm` entrypoint (requires a vLLM environment; marked `L20`, `cards_1`, and `ready`).

| Test | What it verifies |
| ---- | ---------------- |
| `test_injection_banner_logged` | Server logs carry the `[agentinfer] --agentinfer injected:` banner with the async agent-aware scheduler and lifecycle middleware |
| `test_lifecycle_socket_bound` | The configured `AGENTCACHE_VLLM_LIFECYCLE_SOCKET` is bound while serving |
| `test_completion` | A `/v1/completions` request round-trips through the serving path |
| `test_chat_completion` | A `/v1/chat/completions` request round-trips through the serving path |
| `test_conflicting_scheduler_cls_exits_before_engine_startup` | `--agentinfer --scheduler-cls ...` exits with code 2 before engine startup |

## How to run

### Prerequisites

- Python 3.10+, CUDA GPU with sufficient memory
- `vllm==0.22.1` installed

```bash
pip install -e ".[dev]"
```

### Run all tests

```bash
pytest tests/agentcache/ tests/agentbench/ -v
```

### Run E2E tests (GPU / NPU, real model)

End-to-end tests live under [`tests/e2e/`](e2e/README.md) (performance benchmarks and functional suites).
They have no ready lane and are not selected by default CPU CI (`-m "cpu and ready"`).

| Suite | Entry doc |
| ----- | --------- |
| Overview | [`tests/e2e/README.md`](e2e/README.md) |
| Performance (baseline vs AgentInfer) | [`tests/e2e/perf/README.md`](e2e/perf/README.md) |
| Functional (trace replay, etc.) | [`tests/e2e/function/README.md`](e2e/function/README.md) |

### Run and Replay CPU smoke tests

Run 模式和 Replay 共用独立进程 Mock Server。
[Replay CI 说明](agentbench/replay/README.md) 包含双轮冷启动矩阵、后端契约、
依赖与故障测试、执行命令和失败产物说明。
CPU CI 沿用现有 Python 3.10/3.12 任务，通过 `cpu and ready` 选择单元测试及 Run / Replay 冒烟用例。
单独运行冒烟用例时，使用下方的具体文件路径加 `-m "cpu and ready"` 筛选，不再使用额外的 smoke 标签。

## Pytest labels

The optional manual `mypy-added` hook checks staged new Python files;
modified existing files are excluded. It does not run automatically on commits. It reuses the manual
`mypy` hook configuration, which CI applies to files added across the PR.
Run `pre-commit run mypy-added --hook-stage manual` to check staged additions locally. For committed
PR additions, pass their paths to `pre-commit run mypy --hook-stage manual --files ...`.

See [RFC #81](https://github.com/openJiuwen-ai/agent-infer/issues/81).
Labels are registered only in `pyproject.toml`. A hardware model is required;
accelerators also require a card count. The CI lane is optional.
Each dimension accepts at most one value:

| Dimension | Values |
| --- | --- |
| Model | `cpu`, `L20`, `A3` |
| Card count | `cards_1`, `cards_2`, `cards_16` |
| CI lane | `ready`, `nightly` (reserved) |

Card counts describe the number of accelerators, not device indices. CPU tests
have no card-count label. Add other positive card counts to the registry when
needed. Scenes are selected through directories (`function/`, `perf/`, and any
future `acc/`), with no scene markers.

Every Python test module outside E2E declares its labels explicitly through
`tests.helpers.marks.test_marks`; no classification labels are injected by default:

```python
from tests.helpers.marks import test_marks

# CPU unit tests (including smoke and real DSH integration tests)
pytestmark = test_marks(hardware="cpu", ci="ready")

# Single-card serve smoke
pytestmark = test_marks(hardware="L20", num_cards=1, ci="ready")
```

Mechanism marks such as `skipif` and `parametrize` remain unchanged;
combine them with `[*test_marks(...), pytest.mark.skipif(...)]` when necessary.
Real-runtime tests retain per-test `timeout` limits through `pytest-timeout`;
the CI job timeout also bounds the full lane. Timeout is a mechanism, not a classification label.
CPU labels describe hardware; real DSH tests still require DSH and its native sandbox.

E2E JSON uses the same fields in one object:

```json
"mark": {
  "hardware": "A3",
  "num_cards": 16,
  "ci": "local"
}
```

Use `"ci": "ready"` or `"ci": "nightly"` to put a case in Buildkite, or `"ci": "local"`
for local runs. JSON and Python use the same converter for hardware, card count, and lane markers.
Each E2E item gets its declaration from its JSON case.

The `check-test-marks` hook checks changed Python tests and case JSON together with their related test suites
without importing them. Changes to the shared marker rules or Buildkite configuration trigger a full scan.
The hook requires an explicit lane and checks `ready` and `nightly` declarations against the pytest paths,
node selectors, `-m` and `-k` filters in Buildkite. Run `pre-commit run check-test-marks --all-files` for a full scan.

Python and JSON declarations both support optional per-case timeouts in seconds:

```python
pytestmark = test_marks(hardware="cpu", ci="ready", timeout=180)
```

JSON cases use the same `timeout` field:

```json
"mark": {
  "hardware": "L20",
  "num_cards": 2,
  "ci": "ready",
  "timeout": 180
}
```

`timeout` must be a finite positive number and requires `pytest-timeout`
(included in `agentinfer[dev]`). It adds `pytest.mark.timeout(180)` to that case;
omitting it adds no timeout marker and preserves pytest-timeout's global defaults.
This limits the whole test, including service startup and evaluation, independently
of the benchmark's per-task `timeout` setting. It is not a classification dimension.

Collection rejects missing model declarations, unknown markers, conflicting
values in one dimension, missing accelerator card counts, CPU card counts,
and invalid hardware names. Hardware model names are registered with
`[hardware]` in the marker descriptions in `pyproject.toml`; this is registry
metadata, not an extra pytest marker. No CUDA/NPU platform field is needed.

```bash
pytest -q -m "cpu and ready" tests
pytest -sv -m "L20 and cards_1 and ready" tests/agentcache/entrypoints/test_serve_flag_e2e.py
pytest --collect-only -q -m "A3 and cards_16" tests/e2e/function/tracereplay/
pytest --collect-only -q -m "A3 and cards_16" tests/e2e/perf/run_benchmark.py
```

The 12 replay and nine perf cases use `ci="local"`.
The two DSH cases from PR #75 declare `L20`, `cards_2`, and `ready`; their
GPU CI step selects `L20 and cards_2 and ready` from `tests/e2e/function/`. No nightly pipeline is introduced.
`inferrsi/tests/` remains outside this marker policy. A single-case override
must name an existing JSON in a suite's cases tree and match a collected suite;
invalid overrides fail instead of silently skipping an empty parameter set.

### Select smoke and real-runtime tests by path

All three groups use `cpu and ready`; their file paths distinguish them.
These commands preserve the previous groups without custom sublabels:

```bash
# Benchmark smoke
pytest -q -m "cpu and ready" tests/agentbench/test_benchmark_smoke.py

# Replay HTTP smoke
pytest -q -m "cpu and ready" \
  tests/agentbench/replay/test_cold_start.py \
  tests/agentbench/replay/test_http_dependencies.py \
  tests/agentbench/replay/test_validation.py

# Real Claude Code and DSH runtimes with Linux user namespaces
pytest -q -m "cpu and ready" \
  tests/agentbench/agents/claude/test_workspace_isolation.py \
  tests/agentbench/agents/dsh/test_dsh_benchmark_integration.py \
  tests/agentbench/agents/dsh/test_dsh_sandbox_integration.py
```

Buildkite excludes the three real CLI modules above and the real Git sandbox regression from Ready `ut`
and Nightly UT coverage.
The [Ready agentbench local smoke job](../.buildkite/test-ready.yml) (`function-agentbench`) runs them
and the serial ZCode regression as `test-user` in a container that permits bubblewrap user namespaces.
The CPU jobs still check sandbox arguments and Git export settings with test doubles.

AgentCache core tests use `test_marks(hardware="cpu", ci="ready")`.
The standard Buildkite CPU suite includes them in the CI image with vLLM installed.
The core tests can also run on their own in a local vLLM environment.

```bash
pytest tests/agentcache/core -sv -m "cpu and ready"
```

MORI tests marked `cpu and ready` run in the standard Ready `ut` job.
The dedicated `MORI` job runs the two CUDA-dependent test functions on one L20 using the shared GPU image
and the existing `L20 and cards_1 and ready` markers. It selects the functions by their pytest node IDs.
The full command is in [test-ready.yml](../.buildkite/test-ready.yml). To run the CPU directory locally:

```bash
pytest tests/agentcache/mori -sv -m "cpu and ready"
```

### Implementation differences from the initial RFC #81 proposal

The implementation uses separate model and card-count labels (`L20` + `cards_2`,
`A3` + `cards_16`) instead of composite names such as `L20_2` or `A3_16`.
Scenes are selected by directory, without `function`, `perf`, or `acc` markers.
Declarations are explicit: Python modules call `test_marks(...)`; JSON cases use
one flat `mark` object with `hardware`, `ci`, and `num_cards` for accelerators.
The earlier nested `res` / `num_cards` schema is not supported.

For example, select ready functional cases with
`pytest -sv -m "L20 and cards_2 and ready" tests/e2e/function`.
Classification does not replace pytest mechanisms such as `timeout`, `skipif`,
or `parametrize`. The optional manual mypy check is a separate developer tool;
it is not part of marker validation or the default commit workflow.
