# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Validate Terminal-Bench accuracy assertions with bounded agent execution."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agentinfer.agentbench.agents.contracts import AgentPreflightReport
from agentinfer.agentbench.benchkit import terminalbench
from agentinfer.agentbench.benchkit.cli import _apply_cli_overrides, _parser
from agentinfer.agentbench.benchkit.config import load_config
from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.runner import RunContext
from tests.e2e.acc.terminalbench import test_terminalbench_accuracy as accuracy
from tests.e2e.helpers import benchmark
from tests.e2e.helpers.case_loader import E2EConfig, benchmark_params_to_run_args, load_case_file
from tests.helpers.marks import test_marks

from .request_proxy.test_request_trace import fact
from .test_compare import write_run

pytestmark = test_marks(hardware="cpu", ci="ready")
CASE_PATH = Path(__file__).resolve().parents[1] / "e2e/acc/terminalbench/cases/qwen3_coder_fp8_1x1_jiuwenswarm.json"


@pytest.fixture
def terminalbench_config(tmp_path):
    return replace(E2EConfig.from_case(load_case_file(CASE_PATH)), dataset_output_dir=tmp_path / "dataset")


def test_terminalbench_skips_swebench_repo_cache_even_as_root(terminalbench_config, monkeypatch):
    from agentinfer.agentbench.benchkit import config

    monkeypatch.setattr(benchmark, "os", SimpleNamespace(name="posix", geteuid=lambda: 0, getegid=lambda: 0))
    monkeypatch.setattr(benchmark, "prepare_runs_as_root", lambda _: True)
    load_config = Mock(side_effect=AssertionError("Terminal-Bench must not load a SWE-bench repo cache"))
    chown = Mock()
    monkeypatch.setattr(config, "load_config", load_config)
    monkeypatch.setattr(benchmark, "_chown_tree", chown)

    with benchmark._repo_cache_owner(terminalbench_config):
        assert benchmark.ensure_repo_cache_prepared(terminalbench_config) is None

    load_config.assert_not_called()
    chown.assert_not_called()


@pytest.mark.parametrize("missing", [None, "task-lists/all.txt", "instances.jsonl", "manifest.json"])
def test_terminalbench_reuses_complete_export_and_resumes_partial_export(terminalbench_config, monkeypatch, missing):
    output = terminalbench_config.dataset_output_dir
    markers = [output / name for name in ("task-lists/all.txt", "instances.jsonl", "manifest.json")]
    for path in markers:
        path.parent.mkdir(parents=True, exist_ok=True)
        if missing is None or path != output / missing:
            path.write_text("existing metadata\n", encoding="utf-8")
    # A SWE-bench selection must not make an incomplete Terminal-Bench export ready.
    (output / "task-lists/default.txt").write_text("swebench-task\n", encoding="utf-8")
    exported_task = output / "tasks/task/instruction.md"
    exported_task.parent.mkdir(parents=True)
    exported_task.write_text("preserved task\n", encoding="utf-8")

    def prepare(argv, **kwargs):
        assert missing is not None, "complete Terminal-Bench exports must be reused"
        assert argv[:6] == ["vllm", "bench", "serve", "--agentinfer", "prepare", "terminalbench"]
        assert argv[6:] == ["--output-dir", str(output)]
        (output / missing).write_text("resumed metadata\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    run = Mock(side_effect=prepare)
    monkeypatch.setattr(benchmark, "prepare_runs_as_root", lambda _: True)
    monkeypatch.setattr(benchmark.subprocess, "run", run)
    assert benchmark.ensure_dataset_prepared(terminalbench_config) == output
    assert all(path.is_file() for path in markers)
    assert exported_task.read_text(encoding="utf-8") == "preserved task\n"
    assert run.call_count == int(missing is not None)


@pytest.mark.parametrize("mode", ["completed", "timeout", "unscored", "verifier_error", "no_requests", "failed_run"])
def test_accuracy_accepts_scored_timeouts_and_rejects_incomplete_runs(tmp_path, monkeypatch, mode):
    def benchmark(config, *, result_dir):
        completed = mode == "completed"
        write_run(
            result_dir,
            completed=int(completed),
            failed=int(not completed),
            status="failed" if mode == "failed_run" else "completed",
        )
        task_dir = result_dir / "tasks" / accuracy.TASK_ID
        task_dir.mkdir(parents=True)
        task = {"session_id": "session", "outcome": "completed" if completed else "failed"}
        task["termination_reason"] = None if completed else "timeout"
        (task_dir / "result.json").write_text(json.dumps(task), encoding="utf-8")
        if mode != "no_requests":
            request = replace(fact(), session_id="session")
            (result_dir / "requests.jsonl").write_text(json.dumps(asdict(request)) + "\n", encoding="utf-8")
        correctness = {
            "task_ids": [accuracy.TASK_ID],
            "planned_trials": 1,
            "scored_trials": 0 if mode == "unscored" else 1,
            "trials": [
                {
                    "instance_id": accuracy.TASK_ID,
                    "available": mode not in {"unscored", "verifier_error"},
                    "rewards": {"reward": 0.0},
                    "exception": {"exception_type": "AgentTimeoutError"} if mode == "timeout" else None,
                }
            ],
        }
        (result_dir / "correctness.json").write_text(json.dumps(correctness), encoding="utf-8")
        return result_dir

    monkeypatch.setattr(accuracy, "run_benchmark", benchmark)
    case = load_case_file(CASE_PATH)
    if mode in {"completed", "timeout"}:
        accuracy.test_terminalbench_with_correctness(CASE_PATH, case, tmp_path)
    else:
        with pytest.raises(AssertionError):
            accuracy.test_terminalbench_with_correctness(CASE_PATH, case, tmp_path)


def test_terminalbench_accuracy_case_forwards_served_context_window_to_harbor(tmp_path):
    case = load_case_file(CASE_PATH)
    repo = Path(__file__).resolve().parents[2]
    config_path = repo / case.benchmark_params["config"]
    original = config_path.read_bytes()
    argv = benchmark_params_to_run_args(case.benchmark_params, tmp_path / "run", repo)
    args = _parser().parse_args(argv[4:])
    effective = _apply_cli_overrides(args, load_config(config_path))
    served_limit = case.deploy.serve_args["max-model-len"]
    assert served_limit == 65536
    assert effective.agent.context_window == served_limit
    assert config_path.read_bytes() == original

    preflight = AgentPreflightReport(
        runtime="jiuwenswarm",
        executable="/usr/bin/jiuwenswarm",
        versions={"harbor": "0.25.0", "workswarm": "0.2.8"},
        capabilities={"docker_bridge_gateway": "127.0.0.1"},
        installation={"harbor_executable": "/usr/bin/harbor", "runtime": str(tmp_path / "runtime")},
    )
    task = Task(accuracy.TASK_ID, "owner/repo", "abc", "solve", task_path=tmp_path / "task")
    context = RunContext(
        config=effective,
        output_dir=tmp_path,
        trace_path=tmp_path / "req.jsonl",
        tasks=(task,),
        preflight=preflight,
    )
    command = terminalbench._harbor_command(context, task, tmp_path / "trial", "http://127.0.0.1:9999", "sess-1")
    kwargs = [command[i + 1] for i, arg in enumerate(command[:-1]) if arg == "--agent-kwarg"]
    assert f"context_window={served_limit}" in kwargs
