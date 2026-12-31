# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import asyncio
import json
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from agentinfer.agentbench.benchkit import cli
from agentinfer.agentbench.benchkit.cli import (
    _apply_cli_overrides,
    _apply_replay_cli_overrides,
    _discover_overrides,
    _parser,
    _prepare,
    _resolve_cli_path,
    _resolve_type,
    main,
)
from agentinfer.agentbench.benchkit.config import AgentBenchConfig, load_config
from agentinfer.agentbench.replay.config import ReplayBenchConfig
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def _config(path: Path) -> None:
    path.write_text(
        "experiment:\n  result_dir: relative-results\n",
        encoding="utf-8",
    )


def test_schema_overrides_metrics_url(tmp_path: Path) -> None:
    parser = _parser()
    config = AgentBenchConfig()

    args = parser.parse_args(["run", "--config", "c.yaml", "--metrics-url", "http://vllm:8000/metrics"])
    assert _apply_cli_overrides(args, config).backend.metrics_url == "http://vllm:8000/metrics"


def test_agent_budget_cli_overrides_reach_dsh_provider_without_changing_defaults():
    from agentinfer.agentbench.agents.dsh.instance import build_dsh_settings

    base = AgentBenchConfig.model_validate(
        {
            "agent": {"type": "dsh", "context_window": 24576, "max_tokens": 1024},
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    original = base.model_dump()
    args = _parser().parse_args(["run", "--context-window", "6144", "--max-tokens", "768"])
    effective = _apply_cli_overrides(args, base)
    settings = build_dsh_settings(
        effective.backend.base_url,
        effective.backend.model,
        context_window=effective.agent.context_window,
        max_tokens=effective.agent.max_tokens,
    )
    model = settings["llm-pi-ai"]["providers"]["agentbench-vllm"]["models"][0]
    assert model["contextWindow"] == 6144
    assert model["maxTokens"] == 768
    assert base.model_dump() == original
    assert _apply_cli_overrides(_parser().parse_args(["run"]), base) == base


@pytest.mark.parametrize("flag", ["--context-window", "--max-tokens"])
def test_agent_budget_cli_rejects_nonpositive_values(flag):
    args = _parser().parse_args(["run", flag, "0"])
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        _apply_cli_overrides(args, AgentBenchConfig())


def test_zcode_subagent_limit_cli_overrides():
    args = _parser().parse_args(
        [
            "run",
            "--config",
            "c.yaml",
            "--agent-type",
            "zcode",
            "--agent-profile",
            "plan-subagent",
            "--endpoint",
            "/v1/chat/completions",
            "--max-subagents",
            "4",
            "--max-concurrent-subagents",
            "2",
        ]
    )
    config = _apply_cli_overrides(args, AgentBenchConfig())
    assert config.agent.max_subagents == 4
    assert config.agent.max_concurrent_subagents == 2


def test_shared_swebench_config_keeps_default_dsh_context_window() -> None:
    config = load_config(Path("agentinfer/agentbench/configs/swebench_vllm.yaml"))
    args = _parser().parse_args(
        ["run", "--agent-type", "dsh", "--agent-profile", "plan-subagent", "--agent-executable", "dsh"]
    )
    assert _apply_cli_overrides(args, config).agent.context_window == 262144


@pytest.mark.parametrize("profile", ["agent.code.normal", "team.code.normal"])
def test_shared_swebench_config_selects_jiuwenswarm_with_cli_overrides(profile: str) -> None:
    args = _parser().parse_args(
        [
            "run",
            "--config",
            "agentinfer/agentbench/configs/swebench_vllm.yaml",
            "--agent-type",
            "jiuwenswarm",
            "--agent-profile",
            profile,
            "--agent-executable",
            "jiuwenswarm",
            "--endpoint",
            "/v1/chat/completions",
            "--max-subagents",
            "8",
            "--max-concurrent-subagents",
            "4",
        ]
    )
    default = load_config(args.config)
    assert (default.agent.type, default.agent.profile, default.backend.endpoint) == (
        "jiuwenswarm",
        "agent.code.normal",
        "/v1/chat/completions",
    )

    config = _apply_cli_overrides(args, default)

    assert config.agent.type == "jiuwenswarm"
    assert config.agent.profile == profile
    assert config.agent.executable == Path("jiuwenswarm")
    assert config.backend.endpoint == "/v1/chat/completions"
    assert (config.agent.max_subagents, config.agent.max_concurrent_subagents) == (8, 4)


@pytest.mark.parametrize(
    ("trace_type", "shape"),
    [
        ("inferact_codex_swebenchpro", "inferact_synthetic"),
        ("agentinfer", "agentinfer_synthetic"),
        ("tracelab", "tracelab_synthetic"),
        ("agentX", "agentX_snapshot"),
    ],
)
def test_replay_cli_derives_prompt_shape_after_trace_type_override(trace_type: str, shape: str) -> None:
    config = ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1},
            "replay": {
                "trace_path": "source.json",
                "interval_mode": "lognormal",
                "interval_lognormal": {"p50_seconds": 2, "p95_seconds": 30, "p99_seconds": 90},
            },
        }
    )
    arguments = ["replay", "--config", "replay.yaml", "--trace-type", trace_type]
    if trace_type == "agentX":
        arguments.extend(["--endpoint", "/v1/completions"])
    args = _parser().parse_args(arguments)

    overridden = _apply_replay_cli_overrides(args, config)

    assert overridden.replay.trace_type == trace_type
    assert overridden.replay.prompt_shape == shape
    assert config.replay.prompt_shape == "agentinfer_synthetic"


def test_replay_scalar_cli_overrides_are_discovered_and_applied() -> None:
    """Issue #37: scalar replay fields should be CLI-overridable end to end."""

    base = {
        "experiment": {"task_num": 1, "task_timeout_seconds": 3600, "run_timeout_seconds": None},
        "backend": {
            "tokenizer_base_url": None,
            "api_key_env": None,
        },
        "replay": {
            "trace_same_agent_gap_scale": 1.0,
            "trace_same_agent_gap_offset_seconds": 0.0,
            "sample_seed": 0,
            "context_adjustment_mode": "strict",
            "context_micro_trim_max_tokens": 64,
            "context_micro_trim_max_ratio": 0.005,
            "prompt_calibration_tolerance_tokens": 0,
            "request_timeout_seconds": 3600,
        },
    }
    config = ReplayBenchConfig.model_validate(base)
    args = _parser().parse_args(
        [
            "replay",
            "--config",
            "replay.yaml",
            "--task-timeout-seconds",
            "123",
            "--run-timeout-seconds",
            "456",
            "--tokenizer-base-url",
            "http://tok:9000",
            "--api-key-env",
            "MY_KEY",
            "--trace-same-agent-gap-scale",
            "1.5",
            "--trace-same-agent-gap-offset-seconds",
            "-2.5",
            "--sample-seed",
            "7",
            "--context-adjustment-mode",
            "adaptive",
            "--context-micro-trim-max-tokens",
            "128",
            "--context-micro-trim-max-ratio",
            "0.01",
            "--prompt-calibration-tolerance-tokens",
            "2",
            "--request-timeout-seconds",
            "999",
        ]
    )
    overridden = _apply_replay_cli_overrides(args, config)

    assert overridden.experiment.task_timeout_seconds == 123
    assert overridden.experiment.run_timeout_seconds == 456
    assert overridden.backend.tokenizer_base_url == "http://tok:9000"
    assert overridden.backend.api_key_env == "MY_KEY"
    assert overridden.replay.trace_same_agent_gap_scale == 1.5
    assert overridden.replay.trace_same_agent_gap_offset_seconds == -2.5
    assert overridden.replay.sample_seed == 7
    assert overridden.replay.context_adjustment_mode == "adaptive"
    assert overridden.replay.context_micro_trim_max_tokens == 128
    assert overridden.replay.context_micro_trim_max_ratio == 0.01
    assert overridden.replay.prompt_calibration_tolerance_tokens == 2
    assert overridden.replay.request_timeout_seconds == 999


@pytest.mark.parametrize(
    "field",
    ["chat_template_kwargs", "interval_lognormal"],
)
def test_replay_structured_fields_stay_cli_inert(field: str) -> None:
    """dict/nested-model replay fields are not (yet) exposed as CLI overrides."""

    exposed = {override.field for override in _discover_overrides(ReplayBenchConfig)}
    assert field not in exposed


def test_removed_prompt_shape_cli_flag_is_rejected() -> None:
    with pytest.raises(SystemExit) as exc_info:
        _parser().parse_args(["replay", "--config", "replay.yaml", "--prompt-shape", "agentinfer_synthetic"])

    assert exc_info.value.code == 2


@pytest.mark.parametrize("flag", ["--enabled", "--no-enabled", "--router-url"])
def test_removed_router_cli_flags_are_rejected(flag: str) -> None:
    with pytest.raises(SystemExit):
        _parser().parse_args(["run", flag, "http://router"] if flag == "--router-url" else ["run", flag])


def test_cli_paths_are_cwd_relative_and_bare_executable_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert _resolve_cli_path(Path("results")) == tmp_path / "results"
    assert _resolve_cli_path(Path("claude"), allow_bare=True) == Path("claude")
    assert _resolve_cli_path(Path("bin/claude"), allow_bare=True) == tmp_path / "bin/claude"


def test_yaml_paths_resolve_before_cli_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    _config(config_path)
    invocation = tmp_path / "invocation"
    invocation.mkdir()
    monkeypatch.chdir(invocation)
    args = _parser().parse_args(["run", "--config", str(config_path), "--result-dir", "cli-results"])

    configured = load_config(config_path)
    assert configured.experiment.result_dir == tmp_path / "relative-results"
    assert _apply_cli_overrides(args, configured).experiment.result_dir == invocation / "cli-results"


def test_run_delegates_to_runner_with_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    _config(config_path)
    runner = types.ModuleType("agentinfer.agentbench.benchkit.runner")
    runner.run_benchmark = AsyncMock(return_value=tmp_path / "run")
    monkeypatch.setitem(sys.modules, runner.__name__, runner)

    assert main(["run", "--config", str(config_path), "--task-num", "2"]) == 0
    call = runner.run_benchmark.await_args
    assert call.args[0].experiment.task_num == 2
    assert "config_path" not in call.kwargs
    assert call.kwargs["cli_metadata"]["config_path"] == str(config_path)
    assert call.kwargs["cli_metadata"]["overrides"] == {"task_num": 2}


def test_run_without_config_uses_defaults_and_omits_config_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = types.ModuleType("agentinfer.agentbench.benchkit.runner")
    runner.run_benchmark = AsyncMock(return_value=tmp_path / "run")
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_evaluation_config", lambda *a: pytest.fail("unexpected evaluation config load"))
    monkeypatch.setattr(cli, "_evaluate", lambda *a: pytest.fail("unexpected evaluation"))

    assert main(["run", "--task-num", "2"]) == 0
    call = runner.run_benchmark.await_args
    assert call.args[0].experiment.task_num == 2
    assert call.args[0].benchmark.index_path == tmp_path / "data/swebench/instances.jsonl"
    assert call.args[0].benchmark.selection_path == tmp_path / "data/swebench/task-lists/default.txt"
    assert call.args[0].benchmark.cache_dir == tmp_path / "data/swebench/repo-cache"
    assert "config_path" not in call.kwargs["cli_metadata"]
    assert call.kwargs["cli_metadata"]["overrides"] == {"task_num": 2}


@pytest.fixture
def mock_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    runner = types.ModuleType("agentinfer.agentbench.benchkit.runner")
    runner.run_benchmark = AsyncMock(return_value=tmp_path / "actual-run")
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    return runner.run_benchmark


@pytest.mark.parametrize(
    ("with_correctness", "scored", "code"), [(False, None, 0), (True, 1, 0), (True, 0, 1), (True, None, 1)]
)
def test_terminalbench_run_uses_its_own_correctness_path(monkeypatch, mock_benchmark, with_correctness, scored, code):
    monkeypatch.setattr(cli, "_evaluation_config", lambda *_: pytest.fail("SWE-bench evaluation config loaded"))
    monkeypatch.setattr(cli, "_evaluate", lambda *_: pytest.fail("SWE-bench evaluator started"))
    argv = ["run", "--benchmark-name", "terminalbench"]
    if with_correctness:
        argv.append("--with-correctness")
    if scored is not None:
        mock_benchmark.return_value.mkdir()
        (mock_benchmark.return_value / "correctness.json").write_text(
            json.dumps({"planned_trials": 2, "scored_trials": scored, "trials": [{"rewards": {"reward": 0}}] * scored})
        )
    assert main(argv) == code
    assert mock_benchmark.await_args.kwargs["with_correctness"] is with_correctness


@pytest.mark.parametrize("custom_config", [False, True])
@pytest.mark.parametrize("code", [0, 1, 130])
def test_run_evaluates_after_finalization_with_separate_config(
    tmp_path, monkeypatch, mock_benchmark, capsys, custom_config, code
):
    from agentinfer.agentbench.benchkit.evaluation import runner

    monkeypatch.chdir(tmp_path)
    run_config = tmp_path / "run.yaml"
    _config(run_config)
    evaluation_config = tmp_path / "evaluation.yaml"
    evaluation_config.write_text("harness_python: evaluator/bin/python\nmax_workers: 3\n")
    argv = ["run", "--config", str(run_config), "--task-num", "2", "--with-correctness"]
    if custom_config:
        argv.extend(["--evaluation-config", evaluation_config.name])
    events = []

    async def run(config, *, cli_metadata):
        events.append("run")
        assert config.experiment.result_dir == tmp_path / "relative-results"
        assert cli_metadata["overrides"] == {"task_num": 2}
        # Evaluation must use the configuration loaded before generation.
        evaluation_config.write_text("max_workers: 9\n")
        try:
            return mock_benchmark.return_value
        finally:
            events.append("finalized")

    def evaluate(run_dir, config, output_dir):
        events.append("evaluate")
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        assert run_dir == mock_benchmark.return_value
        assert output_dir is None
        assert config.max_workers == (3 if custom_config else 2)
        assert config.harness_python == (tmp_path / "evaluator/bin/python" if custom_config else Path(sys.executable))
        output = tmp_path / "evaluation"
        output.mkdir()
        (output / "correctness.json").write_text('{"evaluation_id": "eval-unit"}')
        return output, code

    mock_benchmark.side_effect = run
    monkeypatch.setattr(runner, "evaluate", evaluate)
    assert main(argv) == code
    assert events == ["run", "finalized", "evaluate"]
    assert json.loads(capsys.readouterr().out) == {"evaluation_id": "eval-unit"}


@pytest.mark.parametrize("fault", ["without-flag", "missing", "unknown-field", "malformed"])
def test_run_rejects_invalid_evaluation_config_before_generation(tmp_path, mock_benchmark, capsys, fault):
    path = tmp_path / "evaluation.yaml"
    if fault == "unknown-field":
        path.write_text("unknown_setting: true\n")
    elif fault == "malformed":
        path.write_text("max_workers: [\n")
    argv = ["run", "--evaluation-config", str(path)]
    if fault != "without-flag":
        argv.append("--with-correctness")
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    mock_benchmark.assert_not_awaited()
    if fault == "without-flag":
        assert "--evaluation-config requires --with-correctness" in capsys.readouterr().err


@pytest.mark.parametrize("failure", [RuntimeError("run failed"), KeyboardInterrupt()])
def test_run_failure_skips_evaluation(monkeypatch, mock_benchmark, failure):
    mock_benchmark.side_effect = failure
    monkeypatch.setattr(cli, "_evaluate", lambda *a: pytest.fail("evaluation ran after a failed run"))
    with pytest.raises(type(failure)) as exc:
        main(["run", "--with-correctness"])
    assert exc.value is failure
    mock_benchmark.assert_awaited_once()


def test_replay_delegates_to_planner_with_replay_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text("", encoding="utf-8")
    config_path = tmp_path / "replay.yaml"
    config_path.write_text(
        f"""
experiment:
  result_dir: result
replay:
  trace_path: {source.name}
""",
        encoding="utf-8",
    )
    calls = []
    runner = types.ModuleType("agentinfer.agentbench.replay.runner")

    def plan(config, *, cli_metadata):
        calls.append((config, cli_metadata))
        return tmp_path / "result"

    runner.run_replay = plan
    monkeypatch.setitem(sys.modules, runner.__name__, runner)

    assert (
        main(
            [
                "replay",
                "--config",
                str(config_path),
                "--task-num",
                "2",
                "--trace-path",
                str(source),
            ]
        )
        == 0
    )
    config, metadata = calls[0]
    assert config.experiment.task_num == 2
    assert config.replay.trace_path == source
    assert metadata["config_path"] == str(config_path)
    assert metadata["overrides"] == {
        "task_num": 2,
        "trace_path": str(source),
    }


def test_replay_with_config_requires_no_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "replay.yaml"
    config_path.write_text(
        """
experiment:
  task_num: 1
  result_dir: result
  max_concurrency: 1
backend:
  base_url: http://backend:8000
  model: served-model
replay:
  trace_path: source.jsonl
""",
        encoding="utf-8",
    )
    calls = []
    runner = types.ModuleType("agentinfer.agentbench.replay.runner")
    runner.run_replay = lambda config, *, cli_metadata: calls.append((config, cli_metadata)) or tmp_path / "result"
    monkeypatch.setitem(sys.modules, runner.__name__, runner)

    assert main(["replay", "--config", str(config_path)]) == 0

    config, metadata = calls[0]
    assert config.experiment.task_num == 1
    assert config.experiment.max_concurrency == 1
    assert config.backend.base_url == "http://backend:8000"
    assert config.backend.model == "served-model"
    assert config.replay.trace_path == tmp_path / "source.jsonl"
    assert metadata["config_path"] == str(config_path)
    assert metadata["overrides"] == {}


def test_replay_cli_selects_raw_token_transport(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "replay.yaml"
    config_path.write_text("experiment:\n  task_num: 1\nbackend:\n  endpoint: /v1/messages\nreplay: {}\n")
    calls = []
    runner = types.ModuleType("agentinfer.agentbench.replay.runner")
    runner.run_replay = lambda config, **kwargs: calls.append(config) or tmp_path / "result"
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    assert (
        main(
            [
                "replay",
                "--config",
                str(config_path),
                "--endpoint",
                "/v1/chat/completions",
                "--prompt-transport",
                "completion_token_ids",
            ]
        )
        == 0
    )
    assert calls[0].replay.uses_token_ids


@pytest.mark.parametrize(
    ("trace_type", "template", "shape", "endpoint"),
    [
        ("agentinfer", "replay_agentinfer.yaml", "agentinfer_synthetic", "/v1/chat/completions"),
        (
            "inferact_codex_swebenchpro",
            "replay_inferact.yaml",
            "inferact_synthetic",
            "/v1/chat/completions",
        ),
        ("tracelab", "replay_tracelab.yaml", "tracelab_synthetic", "/v1/chat/completions"),
        ("agentX", "replay_agentX.yaml", "agentX_snapshot", "/v1/completions"),
    ],
)
def test_replay_without_config_selects_builtin_template(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trace_type: str,
    template: str,
    shape: str,
    endpoint: str,
) -> None:
    source = tmp_path / "source.jsonl"
    calls = []
    runner = types.ModuleType("agentinfer.agentbench.replay.runner")
    runner.run_replay = lambda config, *, cli_metadata: calls.append((config, cli_metadata)) or tmp_path / "result"
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    monkeypatch.chdir(tmp_path)

    assert (
        main(
            [
                "replay",
                "--trace-type",
                trace_type,
                "--trace-path",
                str(source),
                "--task-num",
                "3",
                "--max-concurrency",
                "2",
                "--base-url",
                "http://backend:8000",
                "--model",
                "served-model",
            ]
        )
        == 0
    )

    config, metadata = calls[0]
    assert config.replay.trace_type == trace_type
    assert config.replay.trace_path == source
    assert config.replay.prompt_shape == shape
    assert config.experiment.task_num == 3
    assert config.experiment.max_concurrency == 2
    assert config.backend.base_url == "http://backend:8000"
    assert config.backend.model == "served-model"
    assert config.backend.endpoint == endpoint
    assert metadata["builtin_config"] == template
    assert "config_path" not in metadata


def test_replay_without_config_requires_selection_arguments(capsys) -> None:
    with pytest.raises(SystemExit, match="2"):
        main(["replay", "--trace-path", "source.jsonl"])

    error = capsys.readouterr().err
    assert "replay without --config requires" in error
    for flag in ("--trace-type", "--task-num", "--base-url", "--model"):
        assert flag in error
    assert "--max-concurrency" not in error


def test_replay_without_config_allows_tracelab_dataset_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    runner = types.ModuleType("agentinfer.agentbench.replay.runner")
    runner.run_replay = lambda config, *, cli_metadata: calls.append(config) or tmp_path / "result"
    monkeypatch.setitem(sys.modules, runner.__name__, runner)

    assert (
        main(
            [
                "replay",
                "--trace-type",
                "tracelab",
                "--task-num",
                "3",
                "--base-url",
                "http://backend:8000",
                "--model",
                "served-model",
            ]
        )
        == 0
    )

    assert calls[0].replay.trace_path is None
    assert calls[0].experiment.max_concurrency == 1


def test_compare_delegates_to_owned_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    run_dir = tmp_path / "run"
    compare_module = types.ModuleType("agentinfer.agentbench.benchkit.compare")
    compare_module.compare = lambda *_args, **_kwargs: "comparison"
    monkeypatch.setitem(sys.modules, compare_module.__name__, compare_module)

    assert main(["compare", "--baseline", str(run_dir), "--candidate", str(run_dir), "--json"]) == 0
    assert capsys.readouterr().out == "comparison\n"


def test_summarize_combines_positional_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    output = tmp_path / "combined.csv"
    summarize_module = types.ModuleType("agentinfer.agentbench.benchkit.summarize")
    calls = []
    summarize_module.combine_summaries = lambda runs, **outputs: calls.append((runs, outputs))
    monkeypatch.setitem(sys.modules, summarize_module.__name__, summarize_module)

    assert main(["summarize", str(run1), str(run2), "--output-csv", str(output)]) == 0
    assert calls == [([run1.resolve(), run2.resolve()], {"output": output.resolve(), "figures_dir": None})]


def test_summarize_accepts_one_run_and_uses_default_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = tmp_path / "run"
    summarize_module = types.ModuleType("agentinfer.agentbench.benchkit.summarize")
    calls = []
    summarize_module.combine_summaries = lambda runs, **outputs: calls.append((runs, outputs))
    monkeypatch.setitem(sys.modules, summarize_module.__name__, summarize_module)
    monkeypatch.chdir(tmp_path)

    assert main(["summarize", str(run_dir)]) == 0
    assert calls == [([run_dir.resolve()], {"output": tmp_path / "combined-summary.csv", "figures_dir": None})]


def test_summarize_passes_figures_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    figures = tmp_path / "figures"
    summarize_module = types.ModuleType("agentinfer.agentbench.benchkit.summarize")
    calls = []
    summarize_module.combine_summaries = lambda runs, **outputs: calls.append((runs, outputs))
    monkeypatch.setitem(sys.modules, summarize_module.__name__, summarize_module)

    assert main(["summarize", str(run1), str(run2), "--output-figs-dir", str(figures)]) == 0
    assert calls == [
        (
            [run1.resolve(), run2.resolve()],
            {"output": (Path.cwd() / "combined-summary.csv").resolve(), "figures_dir": figures.resolve()},
        )
    ]


@pytest.mark.parametrize("benchmark_name", ["swebench", "terminalbench", "workspacebench"])
@pytest.mark.parametrize("custom_dir", [None, "custom-data"])
def test_prepare_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_name: str, custom_dir: str | None
) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["prepare", benchmark_name]
    expected = Path(__file__).resolve().parents[2] / "agentinfer/agentbench/data" / benchmark_name
    if benchmark_name == "swebench":
        expected = tmp_path / "data/swebench"
    if custom_dir is not None:
        args.extend(["--output-dir", custom_dir])
        expected = tmp_path / custom_dir

    prepare = Mock(return_value=types.SimpleNamespace(rows=1, index_path=expected / "instances.jsonl"))
    if benchmark_name == "workspacebench":
        monkeypatch.setattr("agentinfer.agentbench.benchkit.workspacebench.prepare.prepare", prepare)
        expected_args: tuple[object, ...] = (expected,)
    else:
        monkeypatch.setattr("agentinfer.agentbench.benchkit.benchmark.prepare_benchmark", prepare)
        expected_args = (benchmark_name, expected)

    assert main(args) == 0
    prepare.assert_called_once_with(*expected_args)


def test_unsupported_cli_override_type_fails_during_discovery() -> None:
    with pytest.raises(ValueError, match="unsupported CLI override type"):
        _resolve_type(dict[str, object])


@pytest.mark.parametrize("cli_dir", [None, "cli-data"])
@pytest.mark.parametrize("inside_checkout", [True, False])
def test_workspacebench_prepare_and_run_use_same_data_root(
    tmp_path, monkeypatch, mock_benchmark, cli_dir, inside_checkout
):
    checkout = tmp_path / "checkout"
    benchkit = checkout / "agentinfer/agentbench/benchkit"
    benchkit.mkdir(parents=True)
    (benchkit / "config.py").touch()
    configs = tmp_path / "configs"
    configs.mkdir()
    yaml_path = configs / "wsb.yaml"
    yaml_path.write_text("benchmark:\n  name: workspacebench\n  output_dir: custom-data\n")
    cwd = (checkout if inside_checkout else tmp_path) / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    flags = ["--config", str(yaml_path)]
    expected = (checkout if inside_checkout else cwd) / "custom-data"
    if cli_dir:
        flags += ["--output-dir", cli_dir]
        expected = cwd / cli_dir
    prepare = Mock(return_value=types.SimpleNamespace(rows=1, index_path=expected / "instances.jsonl"))
    monkeypatch.setattr("agentinfer.agentbench.benchkit.workspacebench.prepare.prepare", prepare)
    assert main(["prepare", "workspacebench", *flags]) == 0
    prepare.assert_called_once_with(expected)

    assert main(["run", *flags]) == 0
    run = mock_benchmark.await_args.args[0]
    assert run.benchmark.output_dir == expected
    assert run.benchmark.index_path == expected / "instances.jsonl"
    assert run.benchmark.selection_path == expected / "task-lists/all.txt"


def test_workspacebench_run_index_overrides_yaml_directory(tmp_path, mock_benchmark):
    config = tmp_path / "wsb.yaml"
    config.write_text("benchmark:\n  name: workspacebench\n  output_dir: yaml-data\n")
    index = tmp_path / "cli-data" / "instances.jsonl"
    assert main(["run", "--config", str(config), "--index-path", str(index)]) == 0
    benchmark = mock_benchmark.await_args.args[0].benchmark
    assert benchmark.index_path == index
    assert benchmark.selection_path == index.parent / "task-lists/all.txt"


def test_workspacebench_run_without_config_uses_package_data(tmp_path, monkeypatch, mock_benchmark):
    monkeypatch.chdir(tmp_path)
    assert main(["run", "--benchmark-name", "workspacebench"]) == 0
    expected = Path(__file__).resolve().parents[2] / "agentinfer/agentbench/data/workspacebench"
    assert mock_benchmark.await_args.args[0].benchmark.index_path == expected / "instances.jsonl"


def test_prepare_rejects_unsupported_benchmark() -> None:
    with pytest.raises(ValueError, match="unsupported benchmark: other"):
        _prepare(types.SimpleNamespace(benchmark="other", output_dir=Path("unused"), with_images=False, task_nums=None))


@pytest.mark.parametrize(
    ("yaml_text", "flags", "field"),
    [
        ("agent: dsh", [], "agent"),
        ("agent: {container: false}", ["--container-arch", "arm64"], "agent.container"),
        ("agent: {container: {registry: []}}", [], "agent.container.registry"),
        ("[]", [], "AgentBenchConfig"),
    ],
)
def test_run_rejects_malformed_yaml_sections_before_generation(tmp_path, mock_benchmark, yaml_text, flags, field):
    config = tmp_path / "bench.yaml"
    config.write_text(yaml_text, encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        main(["run", "--config", str(config), *flags])
    mock_benchmark.assert_not_awaited()


def test_run_merges_cli_overrides_before_validation_and_keeps_each_path_base(tmp_path, monkeypatch, mock_benchmark):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "bench.yaml"
    # The YAML alone fails cross-field validation: sandbox=container needs agent.type=dsh.
    config_path.write_text(
        "agent:\n  sandbox: container\nexperiment:\n  result_dir: yaml-results\n"
        "backend:\n  endpoint: /v1/chat/completions\n",
        encoding="utf-8",
    )
    invocation = tmp_path / "invocation"
    invocation.mkdir()
    monkeypatch.chdir(invocation)
    node, package = tmp_path / "node", tmp_path / "pkg"
    node.touch()
    package.mkdir()

    assert (
        main(
            [
                "run",
                "--config",
                str(config_path),
                "--agent-type",
                "dsh",
                "--container-arch",
                "arm64",
                "--container-node-executable",
                str(node),
                "--container-dsh-package",
                str(package),
                "--container-mirror",
                "mirror",
                "--result-dir",
                "cli-results",
            ]
        )
        == 0
    )

    config = mock_benchmark.await_args.args[0]
    assert (config.agent.type, config.agent.sandbox, config.agent.container.arch) == ("dsh", "container", "arm64")
    assert (config.agent.container.node_executable, config.agent.container.dsh_package) == (node, package)
    assert config.agent.container.registry.mirrors == ["mirror"]
    assert mock_benchmark.await_args.kwargs["cli_metadata"]["overrides"]["container_arch"] == "arm64"
    # CLI paths resolve against the invocation directory.
    assert config.experiment.result_dir == (invocation / "cli-results").resolve()
    # YAML paths resolve against the configuration file.
    yaml_only = config_dir / "paths.yaml"
    yaml_only.write_text("experiment:\n  result_dir: yaml-results\n", encoding="utf-8")
    assert main(["run", "--config", str(yaml_only)]) == 0
    assert mock_benchmark.await_args.args[0].experiment.result_dir == (config_dir / "yaml-results").resolve()


def test_terminalbench_example_config_matches_prepare_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "agentinfer/agentbench/configs/terminalbench_vllm.yaml")
    captured = []
    benchmark = types.ModuleType("agentinfer.agentbench.benchkit.benchmark")
    benchmark.prepare_benchmark = lambda name, output: (
        captured.append(output) or types.SimpleNamespace(rows=1, index_path=output / "instances.jsonl")
    )
    monkeypatch.setitem(sys.modules, benchmark.__name__, benchmark)
    monkeypatch.chdir(tmp_path)
    assert main(["prepare", "terminalbench"]) == 0
    assert captured == [config.benchmark.index_path.parent]
    assert config.benchmark.selection_path == captured[0] / "task-lists/all.txt"
