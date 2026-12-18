# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Verify the synthetic task traverses real dataset/cache/workspace preparation."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from agentinfer.agentbench.benchkit.config import load_config
from agentinfer.agentbench.benchkit.dataset import load_tasks
from agentinfer.agentbench.benchkit.workspace import ensure_repo_cache, prepare_workspace
from tests.e2e.function.agentbench import conftest as smoke_fixtures, test_smoke_task as smoke_suite
from tests.e2e.function.agentbench.create_smoke_task import TASK_ID, create_smoke_task
from tests.e2e.helpers.case_loader import (
    E2EConfig,
    build_benchmark_argv,
    load_case_file,
    load_pytest_case,
    validate_benchmark_user,
)
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")
SMOKE_CASE = Path(__file__).resolve().parents[2] / "tests/e2e/function/agentbench/cases/qwen3_coder_agents_1x1.json"


@pytest.fixture
def enabled_smoke_case(tmp_path: Path) -> Path:
    """Keep smoke orchestration checks independent of temporary E2E skips."""
    payload = json.loads(SMOKE_CASE.read_text(encoding="utf-8"))
    payload["benchmark_params"] = payload["benchmark_params"][0]
    payload["benchmark_params"].pop("skip_reason", None)
    path = tmp_path / "enabled-smoke.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_local_task_needs_no_remote_repository_or_dependencies(tmp_path: Path) -> None:
    case = load_case_file(SMOKE_CASE, benchmark_index=0)
    original = replace(E2EConfig.from_case(case), result_root=tmp_path)
    config = create_smoke_task(original)
    assert "base_url" not in yaml.safe_load(config.bench_config.read_text(encoding="utf-8"))["backend"]
    shared_config = replace(config, port=18080)
    argv = build_benchmark_argv(shared_config, tmp_path / "run")
    assert argv[argv.index("--base-url") + 1] == shared_config.base_url
    bench = load_config(config.bench_config)
    assert bench.dataset.name == "smoke"
    tasks = load_tasks(bench.dataset.index_path, bench.dataset.selection_path, 1)
    assert len(tasks) == 1
    # An absent origin proves cache preparation cannot silently fetch GitHub.
    cache = ensure_repo_cache(tasks[0], bench.dataset.cache_dir)
    remotes = subprocess.check_output(["git", "remote"], cwd=cache, text=True)
    assert remotes.strip() == ""
    workspace = prepare_workspace(tasks[0], bench.dataset.cache_dir, tmp_path / "workspace")
    check = [sys.executable, "-B", "addition.py"]
    broken = subprocess.run(check, cwd=workspace, capture_output=True, text=True)
    assert broken.returncode != 0
    assert "AssertionError" in broken.stderr
    addition = workspace / "addition.py"
    addition.write_text(addition.read_text().replace("return a - b", "return a + b"))
    fixed = subprocess.run(check, cwd=workspace, capture_output=True, text=True)
    assert fixed.returncode == 0, fixed.stderr


def test_agent_matrix_shares_deployment_and_preserves_each_benchmark() -> None:
    """Each array entry retains its runtime while sharing the declared deployment."""
    payload = json.loads(SMOKE_CASE.read_text(encoding="utf-8"))
    cases = [load_case_file(SMOKE_CASE, benchmark_index=index) for index in range(len(payload["benchmark_params"]))]
    assert [(case.benchmark_params["agent-type"], case.benchmark_params["agent-profile"]) for case in cases] == [
        ("claude", "single"),
        ("claude", "plan-subagent"),
        ("dsh", "single"),
        ("dsh", "plan-subagent"),
        ("jiuwenswarm", "agent.code.normal"),
        ("jiuwenswarm", "team.code.normal"),
        ("zcode", "single"),
        ("zcode", "plan-subagent"),
    ]
    assert all(case.deploy == cases[0].deploy and case.mark == cases[0].mark for case in cases)
    assert cases[0].deploy.result_root == Path("test-results/function/agentbench")


def test_zcode_keeps_real_model_coverage_in_nightly() -> None:
    ready = json.loads(SMOKE_CASE.read_text(encoding="utf-8"))
    live_path = SMOKE_CASE.with_name("qwen3_coder_zcode_live_1x1.json")
    live = json.loads(live_path.read_text(encoding="utf-8"))
    zcode = [entry for entry in ready["benchmark_params"] if entry["agent-type"] == "zcode"]
    assert [entry["agent-profile"] for entry in zcode] == ["single", "plan-subagent"]
    assert all(entry["mock_model"] is True for entry in zcode)
    assert all("mock_model" not in entry for entry in ready["benchmark_params"] if entry["agent-type"] != "zcode")
    assert live["mark"]["ci"] == "nightly"
    assert [entry["agent-profile"] for entry in live["benchmark_params"]] == ["single", "plan-subagent"]
    assert all(entry["agent-type"] == "zcode" and "mock_model" not in entry for entry in live["benchmark_params"])
    assert all(entry["model"] == live["server_params"]["model"] for entry in live["benchmark_params"])


@pytest.mark.parametrize("index", [6, 7], ids=["single", "plan-subagent"])
def test_ready_zcode_starts_http_model_without_vllm(monkeypatch, index) -> None:
    def fail_if_started(self) -> None:
        pytest.fail("ready ZCode must not start vLLM")

    monkeypatch.setattr(smoke_fixtures.VllmServer, "start", fail_if_started)
    fixture = smoke_fixtures.agentbench_server.__wrapped__()
    bind = next(fixture)
    try:
        config = bind(E2EConfig.from_case(load_case_file(SMOKE_CASE, benchmark_index=index)))
        response = httpx.get(f"{config.base_url}/v1/models", trust_env=False)
        response.raise_for_status()
        assert response.json()["data"][0]["id"] == config.served_model_name
        assert config.wait_for_vllm_ready is False
    finally:
        fixture.close()
    with pytest.raises((httpx.ConnectError, httpx.ConnectTimeout)):
        httpx.get(f"{config.base_url}/v1/models", trust_env=False, timeout=1)


def test_scripted_zcode_returns_tools_and_preserves_smoke_assertions(tmp_path) -> None:
    fixture = smoke_fixtures.agentbench_server.__wrapped__()
    bind = next(fixture)
    body = {
        "stream": True,
        "vllm_xargs": {"agentic_context": json.dumps({"program_id": "root", "agent_role": "lead"})},
    }
    try:
        config = bind(E2EConfig.from_case(load_case_file(SMOKE_CASE, benchmark_index=6)))
        replies = []
        for _ in range(3):
            response = httpx.post(f"{config.base_url}/v1/chat/completions", json=body, trust_env=False)
            response.raise_for_status()
            assert "data: [DONE]" in response.text
            chunks = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
            assert any(chunk.get("usage", {}).get("total_tokens", 0) > 0 for chunk in chunks)
            replies.append(chunks[0]["choices"][0]["delta"]["tool_calls"][0]["function"])
        assert [reply["name"] for reply in replies] == ["Read", "Write", "Bash"]
        write = json.loads(replies[1]["arguments"])
        assert write["file_path"] == "addition.py"
        source = (SMOKE_CASE.parent.parent / "smoke_task/addition.py").read_text(encoding="utf-8")
        assert write["content"] == source.replace("return a - b", "return a + b")
        assert json.loads(replies[2]["arguments"])["command"] == "python3 -B addition.py"
        (tmp_path / "addition.py").write_text(write["content"], encoding="utf-8")
        subprocess.run([sys.executable, "-B", "addition.py"], cwd=tmp_path, check=True)
    finally:
        fixture.close()


def test_team_limits_reach_benchmark_and_are_validated_before_model_start(tmp_path: Path) -> None:
    """Honor JSON child limits and reject invalid limits before starting vLLM."""
    config = E2EConfig.from_case(load_case_file(SMOKE_CASE, benchmark_index=5))
    argv = build_benchmark_argv(config, tmp_path / "run")
    assert argv[argv.index("--max-subagents") + 1] == "1"
    assert argv[argv.index("--max-concurrent-subagents") + 1] == "1"
    assert smoke_suite.resolve_agent_type(config) == "jiuwenswarm"
    invalid = replace(
        config.case,
        benchmark_params={**config.case.benchmark_params, "max-concurrent-subagents": 4},
    )
    with pytest.raises(ValueError, match="max_concurrent_subagents must not exceed"):
        smoke_suite.resolve_agent_type(replace(config, case=invalid))


def test_single_benchmark_object_remains_supported(tmp_path: Path) -> None:
    """Existing performance/replay-style cases do not require an array index."""
    payload = json.loads(SMOKE_CASE.read_text(encoding="utf-8"))
    payload["benchmark_params"] = payload["benchmark_params"][0]
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_case_file(path) == load_case_file(path, benchmark_index=0)
    assert load_case_file(path).benchmark_params["agent-type"] == "claude"


@pytest.mark.parametrize("params", [[], [None], [{}, "invalid"], "invalid"])
def test_invalid_benchmark_array_is_rejected(tmp_path: Path, params) -> None:
    """Reject empty arrays and malformed entries before dispatching a benchmark."""
    payload = json.loads(SMOKE_CASE.read_text(encoding="utf-8"))
    payload["benchmark_params"] = params
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark_params must be"):
        load_case_file(path, benchmark_index=0)


@pytest.mark.parametrize("index", [None, -1, 999, True])
def test_benchmark_array_requires_valid_explicit_index(index) -> None:
    """Do not silently select an array entry or accept an out-of-range index."""
    with pytest.raises(ValueError, match="benchmark_index"):
        load_case_file(SMOKE_CASE, benchmark_index=index)


@pytest.mark.parametrize(
    ("benchmark_user_from_cli_only", "expected_user"),
    [(False, "json-user"), (True, None)],
    ids=["perf", "smoke"],
)
def test_pytest_user_override_respects_suite_policy(
    tmp_path: Path, benchmark_user_from_cli_only: bool, expected_user: str | None
) -> None:
    """Performance keeps its JSON user by default and smoke requires a CLI user."""
    payload = json.loads(SMOKE_CASE.read_text(encoding="utf-8"))
    payload["benchmark_params"] = payload["benchmark_params"][1]
    payload["benchmark_params"]["benchmark-run-as-user"] = "json-user"
    path = tmp_path / "case.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    options: dict[str, int | str | None] = {
        "--task-num": None,
        "--max-concurrency": None,
        "--benchmark-run-as-user": None,
    }
    config = load_pytest_case(
        SimpleNamespace(getoption=options.get), path, benchmark_user_from_cli_only=benchmark_user_from_cli_only
    )
    assert config.benchmark_run_as_user == expected_user
    assert config.task_num == config.max_concurrency == 1
    options.update({"--task-num": 2, "--max-concurrency": 2, "--benchmark-run-as-user": " bench-user "})
    config = load_pytest_case(
        SimpleNamespace(getoption=options.get), path, benchmark_user_from_cli_only=benchmark_user_from_cli_only
    )
    assert config.task_num == config.max_concurrency == 2
    assert config.benchmark_run_as_user == "bench-user"


@pytest.mark.parametrize("index,uid", [(0, 0), (4, 0), (5, 0), (1, 1000)])
def test_non_planning_or_non_root_smoke_does_not_require_user(index, uid) -> None:
    """Direct profiles keep root; an ordinary caller already satisfies planning policy."""
    config = E2EConfig.from_case(load_case_file(SMOKE_CASE, benchmark_index=index))
    validate_benchmark_user(config, effective_uid=uid)


@pytest.mark.parametrize("index", [1, 3, 7])
def test_root_plan_smoke_requires_explicit_benchmark_user(index) -> None:
    """Every planning agent requires the same explicit CLI user when pytest is root."""
    config = E2EConfig.from_case(load_case_file(SMOKE_CASE, benchmark_index=index))
    assert config.benchmark_run_as_user is None
    with pytest.raises(ValueError, match="requires --benchmark-run-as-user"):
        validate_benchmark_user(config, effective_uid=0)


@pytest.mark.parametrize(
    "user,expected", [("root", "ordinary user"), ("missing-user", "does not exist"), ("bench-user", None)]
)
def test_root_plan_smoke_validates_target_account(monkeypatch, user, expected) -> None:
    """Validate account existence and UID without depending on host OS accounts."""

    def getpwnam(name):
        if name == "missing-user":
            raise KeyError(name)
        return SimpleNamespace(pw_uid=0 if name == "root" else 1000)

    monkeypatch.setitem(sys.modules, "pwd", SimpleNamespace(getpwnam=getpwnam))
    config = replace(E2EConfig.from_case(load_case_file(SMOKE_CASE, benchmark_index=1)), benchmark_run_as_user=user)
    if expected:
        with pytest.raises(ValueError, match=expected):
            validate_benchmark_user(config, effective_uid=0)
    else:
        validate_benchmark_user(config, effective_uid=0)


def test_runtime_preflight_fails_before_fixture_or_model_start(monkeypatch, enabled_smoke_case: Path) -> None:
    """Missing runtime dependencies stop the smoke before expensive side effects."""

    async def preflight(agent_type: str, executable: Path) -> None:
        assert agent_type == "claude"
        assert executable == Path("claude")
        raise RuntimeError("socat is unavailable")

    def fail_if_started(config) -> None:
        pytest.fail("fixture preparation or model startup ran before preflight passed")

    monkeypatch.setattr(smoke_suite, "check_agent_preflight", preflight)
    monkeypatch.setattr(E2EConfig, "validate_prerequisites", lambda self: [])
    monkeypatch.setattr(smoke_suite.shutil, "which", lambda name: "/usr/bin/git")
    monkeypatch.setattr(smoke_suite, "create_smoke_task", fail_if_started)
    options = SimpleNamespace(getoption=lambda name: None)
    with pytest.raises(RuntimeError, match="socat is unavailable"):
        smoke_suite.test_agent_smoke(options, enabled_smoke_case, 0, fail_if_started)


@pytest.mark.parametrize("fixed", [False, True], ids=["broken", "fixed"])
def test_completed_runtime_requires_a_working_task_fix(
    monkeypatch, tmp_path: Path, fixed: bool, enabled_smoke_case: Path
) -> None:
    """A completed runtime cannot hide a broken task, such as an unusable sandbox."""
    run_dir = tmp_path / "run"
    workspace = run_dir / "workspaces" / TASK_ID
    workspace.mkdir(parents=True)
    task_dir = run_dir / "tasks" / TASK_ID
    task_dir.mkdir(parents=True)
    source = (SMOKE_CASE.parent.parent / "smoke_task" / "addition.py").read_text(encoding="utf-8")
    if fixed:
        source = source.replace("return a - b", "return a + b")
    (workspace / "addition.py").write_text(source, encoding="utf-8")

    async def preflight(agent_type: str, executable: Path) -> None:
        pass

    monkeypatch.setattr(smoke_suite, "check_agent_preflight", preflight)
    monkeypatch.setattr(E2EConfig, "validate_prerequisites", lambda self: [])
    monkeypatch.setattr(smoke_suite.shutil, "which", lambda name: "/usr/bin/git")
    monkeypatch.setattr(smoke_suite, "create_smoke_task", lambda config: config)
    monkeypatch.setattr(smoke_suite, "run_benchmark", lambda config, **kwargs: run_dir)
    monkeypatch.setattr(smoke_suite, "validate_completed_run", lambda path: {"tasks": {"completed": 1, "failed": 0}})
    monkeypatch.setattr(smoke_suite, "validate_agent_artifacts", lambda path: None)
    options = SimpleNamespace(getoption=lambda name: None)
    if fixed:
        smoke_suite.test_agent_smoke(options, enabled_smoke_case, 0, lambda config: config)
    else:
        with pytest.raises(RuntimeError, match="smoke task verification failed"):
            smoke_suite.test_agent_smoke(options, enabled_smoke_case, 0, lambda config: config)
        assert "AssertionError" in (task_dir / "smoke-check.log").read_text(encoding="utf-8")
