# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for SWE-bench container image preparation and task execution."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentinfer.agentbench.agents.contracts import AgentRunOutcome, TerminationReason
from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.swebench import runner
from agentinfer.agentbench.benchkit.swebench.container import ContainerTimeout, ExecResult
from agentinfer.agentbench.benchkit.swebench.images import PLATFORMS, SwebenchImagePlan, image_key
from agentinfer.agentbench.benchkit.swebench.patch import PatchResult
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

COMPLETE_EVENT = json.dumps({"type": "turn/end", "data": {"reason": {"kind": "completed"}}}) + "\n"
BASE_COMMIT = "a" * 40


def context(arch: str, *, output_dir: Path, tasks: tuple[Task, ...] = ()):
    return SimpleNamespace(
        config=SimpleNamespace(
            agent=SimpleNamespace(
                type="dsh",
                profile="single",
                context_window=1024,
                max_tokens=128,
                container=SimpleNamespace(
                    arch=arch,
                    network="host",
                    workdir="/testbed",
                    startup_timeout_seconds=30,
                    node_executable=Path("/opt/node"),
                    dsh_package=Path("/opt/dsh"),
                    registry=SimpleNamespace(mirrors=[], username_env=None, password_env=None),
                ),
            ),
            backend=SimpleNamespace(model="model"),
            experiment=SimpleNamespace(
                task_timeout_seconds=60,
                max_concurrency=2,
                cleanup_timeout_seconds=10,
            ),
        ),
        output_dir=output_dir,
        preflight=SimpleNamespace(capabilities={"arch": arch}),
        tasks=tuple(tasks),
    )


def plan(task: Task | None = None, *, arch: str = "arm64", available: bool = False) -> SwebenchImagePlan:
    task = task or Task("django__django-11066", "django/django", BASE_COMMIT, "problem")
    return SwebenchImagePlan(
        task=task,
        requested_arch=arch,
        arch=arch,
        platform=PLATFORMS[arch],
        image=image_key(task, arch),
        emulated=False,
        available=available,
        reason=None,
    )


def patch_result() -> PatchResult:
    return PatchResult(b"diff --git a/f.py b/f.py\n", ("f.py",), "sha")


def test_session_events_prefer_the_durable_root_log(tmp_path):
    session = tmp_path / "dsh-home-container" / "sessions" / "root"
    session.mkdir(parents=True)
    (session / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": "root-session", "delegationDepth": 0})
        + "\n"
        + json.dumps({"type": "turn/end", "data": {"reason": {"kind": "completed"}}})
        + "\n",
        encoding="utf-8",
    )

    events = runner._session_events(tmp_path, "")

    assert events[0]["id"] == "root-session"
    assert runner.is_turn_complete(events)


def test_pulled_plan_is_marked_available(monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: calls.append(args))

    resolved = runner._ensure_plans(context("arm64", output_dir=Path(".")), [plan()])

    assert resolved[0].available is True
    assert resolved[0].reason is None
    assert len(calls) == 1


def test_image_failure_marks_only_that_task_unavailable(monkeypatch):
    first = Task("django__django-11066", "django/django", BASE_COMMIT, "problem")
    second = Task("sympy__sympy-13372", "sympy/sympy", BASE_COMMIT, "problem")

    def ensure(image_plan, **_kwargs):
        if image_plan.task.instance_id == second.instance_id:
            raise RuntimeError("manifest unknown")

    monkeypatch.setattr(runner, "ensure_image", ensure)

    resolved = runner._ensure_plans(
        context("x86_64", output_dir=Path(".")),
        [plan(first, arch="x86_64"), plan(second, arch="x86_64")],
    )

    assert resolved[0].available is True
    assert resolved[1].available is False
    assert resolved[1].reason == "image preparation failed: manifest unknown"


def test_timeout_uses_failed_outcome_and_keeps_patch(tmp_path, monkeypatch):
    runtime = SimpleNamespace(name="fake", stopped=False)
    runtime.stop = lambda *, timeout: setattr(runtime, "stopped", timeout)
    runtime.inspect = lambda *, timeout: {"timeout": timeout}

    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner, "ContainerRuntime", SimpleNamespace(start=staticmethod(lambda *args, **kwargs: runtime))
    )
    monkeypatch.setattr(
        runner.dsh,
        "setup",
        lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"),
    )
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (SimpleNamespace(name="single", enforce_plan_mode=False), "prompt"),
    )

    def timeout(*args, **kwargs):
        raise ContainerTimeout("task timed out")

    monkeypatch.setattr(runner.dsh, "run", timeout)
    monkeypatch.setattr(runner.dsh, "read_lineage", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    captured = []

    def capture(*args, **kwargs):
        captured.append(kwargs)
        return patch_result()

    monkeypatch.setattr(runner.patch, "capture", capture)

    ctx = context("arm64", output_dir=tmp_path)
    image_plan = plan(available=True)

    result = runner._run_task(ctx, image_plan.task, image_plan, 0, "http://proxy")

    assert result.outcome == AgentRunOutcome.FAILED
    assert result.termination_reason == TerminationReason.TIMEOUT
    assert result.has_patch is True
    task_dir = tmp_path / "tasks" / "django__django-11066"
    assert (task_dir / "model.patch").read_bytes().startswith(b"diff --git")
    payload = json.loads((task_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["outcome"] == "failed"
    assert payload["termination_reason"] == "timeout"
    container = json.loads((task_dir / "container.json").read_text(encoding="utf-8"))
    assert container["timed_out"] is True
    assert container["exit_code"] is None
    assert container["base_commit"] == BASE_COMMIT
    status = json.loads((task_dir / "dsh-run-status.json").read_text(encoding="utf-8"))
    assert status["exit_code"] is None
    assert status["timed_out"] is True
    assert status["patch"] == "exported"
    assert status["termination_reason"] == "timeout"
    assert captured[0]["base"] == BASE_COMMIT
    assert captured[0]["workdir"] == "/testbed"
    assert captured[0]["deadline"] > 0
    assert 0 < container["inspect"]["timeout"] <= ctx.config.experiment.cleanup_timeout_seconds
    assert runtime.stopped == ctx.config.experiment.cleanup_timeout_seconds


def test_lineage_failure_classifies_plan_subagent(tmp_path, monkeypatch):
    runtime = SimpleNamespace(name="fake", inspect=lambda **kwargs: {}, stop=lambda **kwargs: None)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    monkeypatch.setattr(runner.dsh, "setup", lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"))
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (SimpleNamespace(name="plan-subagent", enforce_plan_mode=True), "prompt"),
    )
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: ExecResult(0, COMPLETE_EVENT, ""))
    monkeypatch.setattr(runner.uuid, "uuid4", lambda: "root")
    failure = {"reason": "plan_not_approved", "session_id": "root", "message": "plan was not approved"}
    monkeypatch.setattr(
        runner.dsh,
        "read_lineage",
        lambda *args, **kwargs: {
            "task_id": "root",
            "failure": failure,
            "sessions": [],
            "auto_plan_approvals": 0,
        },
    )
    monkeypatch.setattr(
        runner,
        "_session_snapshot",
        lambda *args, **kwargs: (runner._parse_events(COMPLETE_EVENT), {}),
    )
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "capture", lambda *args, **kwargs: patch_result())

    ctx = context("arm64", output_dir=tmp_path)
    image_plan = plan(available=True)

    result = runner._run_task(ctx, image_plan.task, image_plan, 0, "http://proxy")

    assert result.outcome == AgentRunOutcome.FAILED
    assert result.termination_reason == TerminationReason.PLAN_NOT_APPROVED
    status = json.loads((tmp_path / "tasks" / "django__django-11066" / "dsh-run-status.json").read_text())
    assert status["failure"] == failure
    assert status["termination_reason"] == "plan_not_approved"


def test_cancelled_worker_does_not_start_container(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    started = []
    monkeypatch.setattr(
        runner.ContainerRuntime,
        "start",
        staticmethod(lambda *args, **kwargs: started.append(args)),
    )
    stop_event = threading.Event()
    stop_event.set()

    ctx = context("arm64", output_dir=tmp_path)
    image_plan = plan(available=True)

    result = runner._run_task(
        ctx,
        image_plan.task,
        image_plan,
        0,
        "http://proxy",
        stop_event=stop_event,
        start_lock=threading.Lock(),
    )

    assert started == []
    assert result.outcome == AgentRunOutcome.FAILED
    assert result.termination_reason == TerminationReason.CANCELLED


def test_same_basename_output_dirs_have_distinct_run_ids(tmp_path):
    first = tmp_path / "experiment-a" / "result"
    second = tmp_path / "experiment-b" / "result"
    first.mkdir(parents=True)
    second.mkdir(parents=True)

    assert runner._run_id(first) != runner._run_id(second)


def test_second_image_failure_keeps_both_task_results(tmp_path, monkeypatch):
    first = Task("django__django-11066", "django/django", BASE_COMMIT, "problem")
    second = Task("sympy__sympy-13372", "sympy/sympy", BASE_COMMIT, "problem")
    plans = [plan(first, arch="x86_64"), plan(second, arch="x86_64")]
    monkeypatch.setattr(runner, "plan_images", lambda *_args, **_kwargs: plans)

    def ensure(image_plan, **_kwargs):
        if image_plan.task.instance_id == second.instance_id:
            raise RuntimeError("manifest unknown")

    monkeypatch.setattr(runner, "ensure_image", ensure)
    started = []

    class FakeRuntime:
        def __init__(self, name: str) -> None:
            self.name = name

        def inspect(self, **kwargs) -> dict:
            return {}

        def stop(self, **kwargs) -> None:
            pass

    def start(spec, *, name, run_id, timeout):
        started.append((spec, name, run_id))
        return FakeRuntime(name)

    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(start))
    monkeypatch.setattr(runner.dsh, "setup", lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"))
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (SimpleNamespace(name="single", enforce_plan_mode=False), "prompt"),
    )
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: ExecResult(0, COMPLETE_EVENT, ""))
    monkeypatch.setattr(runner.uuid, "uuid4", lambda: "task")
    monkeypatch.setattr(
        runner.dsh,
        "read_lineage",
        lambda *args, **kwargs: {"task_id": "task", "sessions": [], "auto_plan_approvals": 0},
    )
    monkeypatch.setattr(
        runner,
        "_session_snapshot",
        lambda *args, **kwargs: (runner._parse_events(COMPLETE_EVENT), {}),
    )
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "capture", lambda *args, **kwargs: patch_result())
    cleaned = []
    monkeypatch.setattr(runner, "cleanup_run", lambda run_id: cleaned.append(run_id))

    ctx = context("x86_64", output_dir=tmp_path, tasks=(first, second))
    results = []

    asyncio.run(runner.run_swebench_container_tasks(ctx, "http://proxy", results))

    assert len(started) == 1
    assert started[0][0].labels["agentbench.task"] == first.instance_id
    evidence = json.loads((tmp_path / "evidence" / "swebench-images.json").read_text(encoding="utf-8"))
    assert evidence["plans"][0]["available"] is True
    assert evidence["plans"][1]["available"] is False
    assert evidence["plans"][1]["reason"] == "image preparation failed: manifest unknown"
    assert len(results) == 2
    by_id = {result.instance_id: result for result in results}
    assert by_id[first.instance_id].outcome == AgentRunOutcome.COMPLETED
    assert by_id[second.instance_id].outcome == AgentRunOutcome.FAILED
    assert cleaned == [runner._run_id(ctx.output_dir)]


def test_session_snapshot_rejects_a_child_log_as_root(tmp_path):
    session = tmp_path / "dsh-home-container" / "sessions" / "child"
    session.mkdir(parents=True)
    (session / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": "child", "parentSession": "root"}) + "\n",
        encoding="utf-8",
    )
    stdout = json.dumps({"type": "session", "sessionId": "child"}) + "\n"

    with pytest.raises(ValueError):
        runner._session_snapshot(tmp_path, stdout)


def test_dsh_root_session_can_differ_from_the_task_id(tmp_path):
    root = "session-ff471f70-4c4b-450c-a7c0-fd1aff592c71"
    session = tmp_path / "dsh-home-container" / "sessions" / "--testbed--" / root
    session.mkdir(parents=True)
    (session / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": root, "delegationDepth": 0}) + "\n" + COMPLETE_EVENT,
        encoding="utf-8",
    )
    stdout = json.dumps({"type": "session", "sessionId": root}) + "\n" + COMPLETE_EVENT
    lineage = {
        "task_id": "00c43287-0c2d-4a76-a107-28e0220840b7",
        "sessions": [{"session_id": root, "agent_role": "lead"}],
        "auto_plan_approvals": 0,
    }

    events, headers = runner._session_snapshot(tmp_path, stdout)
    assert list(headers) == [root]
    assert runner.is_turn_complete(events)

    reason, failure = runner._classify_execution(
        ExecResult(0, stdout, ""),
        lineage,
        SimpleNamespace(enforce_plan_mode=False),
        tmp_path,
        session_id=lineage["task_id"],
    )
    assert reason is None
    assert failure is None


def test_plan_mode_without_lineage_is_a_harness_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner,
        "_session_snapshot",
        lambda *args, **kwargs: (runner._parse_events(COMPLETE_EVENT), {}),
    )

    reason, failure = runner._classify_execution(
        ExecResult(0, COMPLETE_EVENT, ""),
        None,
        SimpleNamespace(enforce_plan_mode=True),
        tmp_path,
    )

    assert reason is TerminationReason.HARNESS_ERROR
    assert failure is None


def test_single_mode_without_lineage_is_a_harness_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner,
        "_session_snapshot",
        lambda *args, **kwargs: (runner._parse_events(COMPLETE_EVENT), {}),
    )

    reason, failure = runner._classify_execution(
        ExecResult(0, COMPLETE_EVENT, ""),
        None,
        SimpleNamespace(enforce_plan_mode=False),
        tmp_path,
    )

    assert reason is TerminationReason.HARNESS_ERROR
    assert failure is None


@pytest.mark.parametrize(
    ("approvals", "expected"),
    [
        (None, TerminationReason.HARNESS_ERROR),
        ("1", TerminationReason.HARNESS_ERROR),
        (-1, TerminationReason.HARNESS_ERROR),
        (0, TerminationReason.PLAN_NOT_APPROVED),
    ],
)
def test_plan_mode_requires_a_valid_approval_count(tmp_path, monkeypatch, approvals, expected):
    monkeypatch.setattr(
        runner,
        "_session_snapshot",
        lambda *args, **kwargs: (runner._parse_events(COMPLETE_EVENT), {}),
    )
    lineage = {"task_id": "task", "sessions": []}
    if approvals is not None:
        lineage["auto_plan_approvals"] = approvals

    reason, failure = runner._classify_execution(
        ExecResult(0, COMPLETE_EVENT, ""),
        lineage,
        SimpleNamespace(enforce_plan_mode=True),
        tmp_path,
        session_id="task",
    )

    assert reason is expected
    assert failure is None


def test_expired_cleanup_deadline_is_a_cleanup_timeout(tmp_path):
    root = "session-root"
    session = tmp_path / "dsh-home-container" / "sessions" / root
    session.mkdir(parents=True)
    (session / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": root, "delegationDepth": 0}) + "\n",
        encoding="utf-8",
    )
    stdout = json.dumps({"type": "session", "sessionId": root}) + "\n" + COMPLETE_EVENT
    lineage = {
        "task_id": "task",
        "sessions": [{"session_id": root, "agent_role": "lead"}],
        "auto_plan_approvals": 0,
    }

    reason, failure = runner._classify_execution(
        ExecResult(0, stdout, ""),
        lineage,
        SimpleNamespace(enforce_plan_mode=False),
        tmp_path,
        deadline=time.monotonic() - 1,
        session_id="task",
    )

    assert reason is TerminationReason.CLEANUP_TIMEOUT
    assert failure is None


@pytest.mark.parametrize("plan_mode", [False, True])
def test_missing_lineage_fails_and_keeps_patch(tmp_path, monkeypatch, plan_mode):
    runtime = SimpleNamespace(name="fake", inspect=lambda **kwargs: {}, stop=lambda **kwargs: None)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    monkeypatch.setattr(runner.dsh, "setup", lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"))
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (
            SimpleNamespace(
                name="plan-subagent" if plan_mode else "single",
                enforce_plan_mode=plan_mode,
            ),
            "prompt",
        ),
    )
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: ExecResult(0, COMPLETE_EVENT, ""))
    monkeypatch.setattr(runner.dsh, "read_lineage", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner,
        "_session_snapshot",
        lambda *args, **kwargs: (runner._parse_events(COMPLETE_EVENT), {}),
    )
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "capture", lambda *args, **kwargs: patch_result())

    ctx = context("arm64", output_dir=tmp_path)
    image_plan = plan(available=True)

    result = runner._run_task(ctx, image_plan.task, image_plan, 0, "http://proxy")

    assert result.outcome == AgentRunOutcome.FAILED
    assert result.termination_reason == TerminationReason.HARNESS_ERROR
    assert result.has_patch is True
    status = json.loads((tmp_path / "tasks" / "django__django-11066" / "dsh-run-status.json").read_text())
    assert status["termination_reason"] == "harness_error"


def test_early_exit_137_is_not_a_deadline(tmp_path, monkeypatch):
    runtime = SimpleNamespace(name="fake", inspect=lambda **kwargs: {}, stop=lambda **kwargs: None)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    monkeypatch.setattr(runner.dsh, "setup", lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"))
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (SimpleNamespace(name="single", enforce_plan_mode=False), "prompt"),
    )
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: ExecResult(137, COMPLETE_EVENT, ""))
    monkeypatch.setattr(
        runner.dsh,
        "read_lineage",
        lambda *args, **kwargs: {"task_id": "task", "sessions": [], "auto_plan_approvals": 0},
    )
    monkeypatch.setattr(runner.uuid, "uuid4", lambda: "task")
    monkeypatch.setattr(
        runner,
        "_session_snapshot",
        lambda *args, **kwargs: (runner._parse_events(COMPLETE_EVENT), {}),
    )
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "capture", lambda *args, **kwargs: patch_result())

    ctx = context("arm64", output_dir=tmp_path)
    image_plan = plan(available=True)

    result = runner._run_task(ctx, image_plan.task, image_plan, 0, "http://proxy")

    assert result.termination_reason is not TerminationReason.TIMEOUT
    status = json.loads((tmp_path / "tasks" / "django__django-11066" / "dsh-run-status.json").read_text())
    assert status["timed_out"] is False
    assert status["exit_code"] == 137


def test_deadline_marker_marks_timeout_and_keeps_exit_code(tmp_path, monkeypatch):
    runtime = SimpleNamespace(name="fake", inspect=lambda **kwargs: {}, stop=lambda **kwargs: None)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    monkeypatch.setattr(runner.dsh, "setup", lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"))
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (SimpleNamespace(name="single", enforce_plan_mode=False), "prompt"),
    )
    monkeypatch.setattr(
        runner.dsh,
        "run",
        lambda *args, **kwargs: ExecResult(
            137,
            COMPLETE_EVENT,
            "timeout: sending signal KILL to command 'dsh'",
            deadline_triggered=True,
        ),
    )
    monkeypatch.setattr(runner.dsh, "read_lineage", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "capture", lambda *args, **kwargs: patch_result())

    ctx = context("arm64", output_dir=tmp_path)
    image_plan = plan(available=True)

    result = runner._run_task(ctx, image_plan.task, image_plan, 0, "http://proxy")

    assert result.termination_reason == TerminationReason.TIMEOUT
    status = json.loads((tmp_path / "tasks" / "django__django-11066" / "dsh-run-status.json").read_text())
    assert status["timed_out"] is True
    assert status["exit_code"] == 137


def test_cancelled_worker_skips_the_image_recheck(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: calls.append(kwargs))
    started = []
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: started.append(args)))
    stop_event = threading.Event()
    stop_event.set()

    result = runner._run_task(
        context("arm64", output_dir=tmp_path),
        plan(available=True).task,
        plan(available=True),
        0,
        "http://proxy",
        stop_event=stop_event,
        start_lock=threading.Lock(),
    )

    assert calls == []
    assert started == []
    assert result.termination_reason == TerminationReason.CANCELLED


def test_cancelled_image_preparation_skips_remaining_tasks(monkeypatch):
    stop_event = threading.Event()
    stop_event.set()
    calls = []

    def ensure(*args, **kwargs):
        calls.append(args)

    monkeypatch.setattr(runner, "ensure_image", ensure)

    resolved = runner._ensure_plans(
        context("arm64", output_dir=Path(".")),
        [plan(), plan()],
        stop_event,
    )

    assert calls == []
    assert all(not item.available for item in resolved)
    assert all("cancelled" in (item.reason or "") for item in resolved)


def test_container_deadline_wraps_dsh(tmp_path):
    captured = {}

    class FakeRuntime:
        name = "fake"

        def exec(self, command, **kwargs):
            captured["command"] = command
            return ExecResult(runner.dsh.TIMEOUT_EXIT_CODE, "", "")

    result = runner.dsh.run(
        FakeRuntime(),
        artifact_dir=tmp_path,
        profile=SimpleNamespace(name="single"),
        session_id="session",
        timeout=0.25,
        workdir="/testbed",
    )

    assert "timeout --verbose --signal=TERM --kill-after=" in captured["command"]
    assert " 0.250000s " in captured["command"]
    assert result.returncode == runner.dsh.TIMEOUT_EXIT_CODE


def test_early_exit_124_is_not_a_deadline(tmp_path, monkeypatch):
    runtime = SimpleNamespace(name="fake", inspect=lambda **kwargs: {}, stop=lambda **kwargs: None)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    monkeypatch.setattr(runner.dsh, "setup", lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"))
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (SimpleNamespace(name="single", enforce_plan_mode=False), "prompt"),
    )
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: ExecResult(124, COMPLETE_EVENT, ""))
    monkeypatch.setattr(
        runner.dsh,
        "read_lineage",
        lambda *args, **kwargs: {"task_id": "task", "sessions": [], "auto_plan_approvals": 0},
    )
    monkeypatch.setattr(runner.uuid, "uuid4", lambda: "task")
    monkeypatch.setattr(
        runner,
        "_session_snapshot",
        lambda *args, **kwargs: (runner._parse_events(COMPLETE_EVENT), {}),
    )
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "capture", lambda *args, **kwargs: patch_result())

    ctx = context("arm64", output_dir=tmp_path)
    image_plan = plan(available=True)

    result = runner._run_task(ctx, image_plan.task, image_plan, 0, "http://proxy")

    assert result.termination_reason is not TerminationReason.TIMEOUT
    status = json.loads((tmp_path / "tasks" / "django__django-11066" / "dsh-run-status.json").read_text())
    assert status["timed_out"] is False


def test_task_timeout_covers_setup(tmp_path, monkeypatch):
    runtime = SimpleNamespace(name="fake", inspect=lambda **kwargs: {}, stop=lambda **kwargs: None)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "validate_base", lambda *args, **kwargs: None)
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def setup(*args, **kwargs):
        clock[0] = kwargs["deadline"]
        return runner.dsh.DshSetup("v24", "0.2.1-rc.2")

    monkeypatch.setattr(runner.dsh, "setup", setup)
    started = []
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: started.append(args))

    ctx = context("arm64", output_dir=tmp_path)
    ctx.config.experiment.task_timeout_seconds = 5
    image_plan = plan(available=True)

    result = runner._run_task(ctx, image_plan.task, image_plan, 0, "http://proxy")

    assert clock[0] == 5
    assert result.termination_reason == TerminationReason.TIMEOUT
    assert started == []
    status = json.loads((tmp_path / "tasks" / "django__django-11066" / "dsh-run-status.json").read_text())
    assert status["timed_out"] is True


def test_setup_timeout_at_the_task_deadline_is_a_timeout(tmp_path, monkeypatch):
    runtime = SimpleNamespace(name="fake", inspect=lambda **kwargs: {}, stop=lambda **kwargs: None)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "validate_base", lambda *args, **kwargs: None)
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def setup(*args, **kwargs):
        clock[0] = kwargs["deadline"]
        raise ContainerTimeout("docker cp timed out")

    monkeypatch.setattr(runner.dsh, "setup", setup)

    ctx = context("arm64", output_dir=tmp_path)
    ctx.config.experiment.task_timeout_seconds = 5
    image_plan = plan(available=True)

    result = runner._run_task(ctx, image_plan.task, image_plan, 0, "http://proxy")

    assert result.termination_reason == TerminationReason.TIMEOUT
    status = json.loads((tmp_path / "tasks" / "django__django-11066" / "dsh-run-status.json").read_text())
    assert status["timed_out"] is True


@pytest.mark.parametrize(
    ("startup_limit", "expected_seconds", "reason"),
    [(30, 3, TerminationReason.TIMEOUT), (1, 1, TerminationReason.HARNESS_ERROR)],
)
def test_start_recomputes_budget_after_lock(tmp_path, monkeypatch, startup_limit, expected_seconds, reason):
    clock = [0.0]
    seen = []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)

    class DelayedLock:
        def acquire(self, *, timeout):
            seen.append(timeout)
            clock[0] += 2
            return True

        def release(self):
            pass

    def start(*args, timeout, **kwargs):
        seen.append(timeout)
        # Docker cleanup can finish after both deadlines, even when its own limit fired first.
        clock[0] += timeout + 3
        raise ContainerTimeout("docker run timed out")

    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(start))
    ctx = context("arm64", output_dir=tmp_path)
    ctx.config.experiment.task_timeout_seconds = 5
    ctx.config.agent.container.startup_timeout_seconds = startup_limit
    image = plan(available=True)
    result = runner._run_task(ctx, image.task, image, 0, "http://proxy", start_lock=DelayedLock())
    assert seen == [5, expected_seconds]
    assert result.termination_reason == reason


def test_image_inspect_timeout_counts_against_task(tmp_path, monkeypatch):
    import subprocess

    from agentinfer.agentbench.benchkit.swebench import images

    clock = [0.0]
    seen = []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def inspect(arguments, *, timeout):
        seen.append(timeout)
        clock[0] += timeout
        raise subprocess.TimeoutExpired(arguments, timeout)

    monkeypatch.setattr(images, "_run", inspect)
    ctx = context("arm64", output_dir=tmp_path)
    ctx.config.experiment.task_timeout_seconds = 1
    image = plan(available=True)
    result = runner._run_task(ctx, image.task, image, 0, "http://proxy")
    assert seen == [1]
    assert result.termination_reason == TerminationReason.TIMEOUT


def test_docker_rm_nonzero_reports_cleanup_failure(monkeypatch):
    from agentinfer.agentbench.benchkit.swebench import container

    def run(arguments, *, timeout):
        if arguments[1] == "ps":
            return SimpleNamespace(returncode=0, stdout=b"task-id", stderr=b"")
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"")

    monkeypatch.setattr(container, "_run", run)
    with pytest.raises(container.ContainerError, match="docker rm exited with 1"):
        container.ContainerRuntime("task-id").stop()
    assert container.cleanup_run("run") == ["docker rm exited with 1"]


def test_container_base_mismatch_stops_before_dsh(tmp_path, monkeypatch):
    def inspect_failed(**kwargs):
        raise ContainerTimeout("docker inspect timed out")

    runtime = SimpleNamespace(
        name="fake",
        inspect=inspect_failed,
        stop=lambda **kwargs: None,
        exec=lambda *args, **kwargs: ExecResult(0, "c" * 40, ""),
    )
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    started = []
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: started.append(args))
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)

    task = Task("django__django-11066", "django/django", "b" * 40, "problem")
    image_plan = plan(task, available=True)
    result = runner._run_task(
        context("arm64", output_dir=tmp_path),
        image_plan.task,
        image_plan,
        0,
        "http://proxy",
    )

    assert started == []
    assert result.outcome == AgentRunOutcome.FAILED
    assert result.termination_reason == TerminationReason.HARNESS_ERROR


def test_inspect_failure_keeps_a_completed_result(tmp_path, monkeypatch):
    def inspect_failed(**kwargs):
        raise ContainerTimeout("docker inspect timed out")

    runtime = SimpleNamespace(name="fake", inspect=inspect_failed, stop=lambda **kwargs: None)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    monkeypatch.setattr(runner.dsh, "setup", lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"))
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (SimpleNamespace(name="single", enforce_plan_mode=False), "prompt"),
    )
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: ExecResult(0, COMPLETE_EVENT, ""))
    monkeypatch.setattr(
        runner.dsh,
        "read_lineage",
        lambda *args, **kwargs: {"task_id": "task", "sessions": [], "auto_plan_approvals": 0},
    )
    monkeypatch.setattr(runner.uuid, "uuid4", lambda: "task")
    monkeypatch.setattr(
        runner,
        "_session_snapshot",
        lambda *args, **kwargs: (runner._parse_events(COMPLETE_EVENT), {}),
    )
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "capture", lambda *args, **kwargs: patch_result())

    image_plan = plan(available=True)
    result = runner._run_task(
        context("arm64", output_dir=tmp_path),
        image_plan.task,
        image_plan,
        0,
        "http://proxy",
    )

    assert result.outcome == AgentRunOutcome.COMPLETED
    assert result.has_patch is True
    status = json.loads((tmp_path / "tasks" / "django__django-11066" / "dsh-run-status.json").read_text())
    assert status["patch"] == "exported"
    assert "inspect_error" in status


def test_corrupted_transcript_keeps_the_exported_patch(tmp_path, monkeypatch):
    runtime = SimpleNamespace(name="fake", inspect=lambda **kwargs: {}, stop=lambda **kwargs: None)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(lambda *args, **kwargs: runtime))
    monkeypatch.setattr(runner.dsh, "setup", lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"))
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (SimpleNamespace(name="single", enforce_plan_mode=False), "prompt"),
    )
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: ExecResult(0, COMPLETE_EVENT, ""))
    monkeypatch.setattr(runner.dsh, "read_lineage", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "_session_snapshot", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("bad")))
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "capture", lambda *args, **kwargs: patch_result())

    image_plan = plan(available=True)
    result = runner._run_task(
        context("arm64", output_dir=tmp_path),
        image_plan.task,
        image_plan,
        0,
        "http://proxy",
    )

    patch_path = tmp_path / "tasks" / "django__django-11066" / "model.patch"
    assert result.outcome == AgentRunOutcome.FAILED
    assert result.termination_reason == TerminationReason.HARNESS_ERROR
    assert result.has_patch is True
    assert result.patch_bytes == patch_path.stat().st_size
    status = json.loads((tmp_path / "tasks" / "django__django-11066" / "dsh-run-status.json").read_text())
    assert status["patch"] == "exported"


def _mock_batch(tmp_path, monkeypatch, *, fail_stop=False):
    first = Task("django__django-11066", "django/django", BASE_COMMIT, "problem")
    second = Task("sympy__sympy-13372", "sympy/sympy", BASE_COMMIT, "problem")
    plans = [plan(first, available=True), plan(second, available=True)]
    monkeypatch.setattr(runner, "plan_images", lambda *_args, **_kwargs: plans)
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: None)

    class FakeRuntime:
        def __init__(self, name: str, fail_stop: bool) -> None:
            self.name = name
            self.fail_stop = fail_stop

        def inspect(self, **kwargs) -> dict:
            return {}

        def stop(self, **kwargs) -> None:
            if self.fail_stop:
                raise ContainerTimeout("docker rm timed out")

    def start(spec, *, name, run_id, timeout):
        return FakeRuntime(name, fail_stop and spec.labels["agentbench.task"] == first.instance_id)

    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(start))
    monkeypatch.setattr(runner.dsh, "setup", lambda *args, **kwargs: runner.dsh.DshSetup("v24", "0.2.1-rc.2"))
    monkeypatch.setattr(
        runner.dsh,
        "prepare_home",
        lambda *args, **kwargs: (SimpleNamespace(name="single", enforce_plan_mode=False), "prompt"),
    )
    monkeypatch.setattr(runner.dsh, "run", lambda *args, **kwargs: ExecResult(0, COMPLETE_EVENT, ""))
    monkeypatch.setattr(runner, "_classify_execution", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(runner.patch, "head", lambda *args, **kwargs: BASE_COMMIT)
    monkeypatch.setattr(runner.patch, "capture", lambda *args, **kwargs: patch_result())
    monkeypatch.setattr(runner, "cleanup_run", lambda run_id: [])

    return context("arm64", output_dir=tmp_path, tasks=(first, second))


def test_stop_timeout_keeps_result_and_other_task(tmp_path, monkeypatch):
    ctx = _mock_batch(tmp_path, monkeypatch, fail_stop=True)
    first = ctx.tasks[0]
    results = []
    asyncio.run(runner.run_swebench_container_tasks(ctx, "http://proxy", results))

    assert len(results) == 2
    assert all(item.outcome == AgentRunOutcome.COMPLETED for item in results)
    assert all(item.has_patch for item in results)
    evidence = json.loads((tmp_path / "evidence" / "swebench-cleanup.json").read_text())
    assert any(first.instance_id in error and "ContainerTimeout" in error for error in evidence["errors"])


def test_missing_result_fails_batch_after_other_worker_finishes(tmp_path, monkeypatch):
    from agentinfer.agentbench.benchkit import runner as benchmark
    from tests.agentbench.test_runner_lifecycle import _patch_successful_run, _run_config

    config = _run_config(tmp_path)
    config.agent.type = "dsh"
    config.agent.sandbox = "container"
    config.agent.container.arch = "arm64"
    run = config.experiment.result_dir
    ctx = _mock_batch(run, monkeypatch)
    first, second = ctx.tasks
    run_tasks = benchmark._run_tasks
    _patch_successful_run(monkeypatch)
    monkeypatch.setattr(benchmark, "_run_tasks", run_tasks)
    monkeypatch.setattr(benchmark, "load_tasks", lambda *_args, **_kwargs: ctx.tasks)
    write = runner.atomic_write_json

    def fail_first_result(path, payload):
        if path == run / "tasks" / first.instance_id / "result.json":
            raise OSError("injected write failure")
        write(path, payload)

    monkeypatch.setattr(runner, "atomic_write_json", fail_first_result)
    with pytest.raises(RuntimeError, match=first.instance_id):
        asyncio.run(benchmark.run_benchmark(config))

    assert json.loads((run / "manifest.json").read_text())["status"] == "failed"
    summary = json.loads((run / "summary.json").read_text())
    assert first.instance_id in summary["lifecycle"]["error"]
    assert summary["tasks"]["completed"] == 1
    assert (run / "tasks" / second.instance_id / "model.patch").read_bytes() == patch_result().data
    index = json.loads((run / "task_index.json").read_text())
    assert [item["instance_id"] for item in index["tasks"]] == [second.instance_id]
    evidence = json.loads((run / "evidence" / "swebench-cleanup.json").read_text())
    assert evidence["worker_errors"] == {first.instance_id: "OSError: injected write failure"}


def test_cancellation_records_late_worker_cleanup_errors(tmp_path, monkeypatch):
    ctx = _mock_batch(tmp_path, monkeypatch)
    started = threading.Event()
    swept = threading.Event()
    release = threading.Event()

    def worker(*args, cleanup_errors, **kwargs):
        started.set()
        assert release.wait(10)
        cleanup_errors.append("late removal error")
        raise OSError("worker interrupted")

    def sweep(run_id):
        swept.set()
        return ["sweep error"]

    monkeypatch.setattr(runner, "_run_task", worker)
    monkeypatch.setattr(runner, "cleanup_run", sweep)

    async def cancel():
        batch = asyncio.create_task(runner.run_swebench_container_tasks(ctx, "http://proxy", []))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            batch.cancel()
            assert await asyncio.to_thread(swept.wait, 10)
            batch.cancel()
            await asyncio.sleep(0)
            assert not batch.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await batch

    asyncio.run(cancel())
    evidence = json.loads((tmp_path / "evidence" / "swebench-cleanup.json").read_text())
    assert "late removal error" in evidence["errors"]
    assert "sweep error" in evidence["errors"]
    assert set(evidence["worker_errors"]) == {task.instance_id for task in ctx.tasks}


def test_cleanup_run_reports_an_empty_failed_docker_ps(monkeypatch):
    from agentinfer.agentbench.benchkit.swebench import container

    def failed(arguments, *, timeout):
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"")

    monkeypatch.setattr(container, "_run", failed)

    assert container.cleanup_run("run") == ["docker ps exited with 1"]
