# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for SWE-bench image preparation and container task execution."""

from __future__ import annotations

import asyncio
import itertools
import json
import subprocess
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agentinfer.agentbench.agents.contracts import AgentRunOutcome, AgentRunResult, TerminationReason
from agentinfer.agentbench.benchkit.container_resources import ContainerResources
from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.swebench import container, images, runner
from agentinfer.agentbench.benchkit.swebench.container import ContainerTimeout, ExecResult
from agentinfer.agentbench.benchkit.swebench.images import PLATFORMS, SwebenchImagePlan, image_key
from agentinfer.agentbench.benchkit.swebench.patch import PatchResult
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

BASE = "a" * 40
SESSION = "00000000-0000-0000-0000-000000000000"
COMPLETE = json.dumps({"type": "turn/end", "data": {"reason": {"kind": "completed"}}}) + "\n"
PATCH = PatchResult(b"diff --git a/f.py b/f.py\n", ("f.py",), "sha")
FIRST = Task("django__django-11066", "django/django", BASE, "problem")
SECOND = Task("sympy__sympy-13372", "sympy/sympy", BASE, "problem")


def context(arch: str, output_dir: Path, tasks: tuple[Task, ...] = ()) -> SimpleNamespace:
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
                    resources=None,
                    runtime_copy_mib_per_second=None,
                    node_executable=Path("/opt/node"),
                    dsh_package=Path("/opt/dsh"),
                    registry=SimpleNamespace(mirrors=[], username_env=None, password_env=None),
                ),
            ),
            backend=SimpleNamespace(model="model"),
            experiment=SimpleNamespace(task_timeout_seconds=60, max_concurrency=2, cleanup_timeout_seconds=10),
        ),
        output_dir=output_dir,
        preflight=SimpleNamespace(capabilities={"arch": arch}),
        tasks=tuple(tasks),
    )


def plan(task: Task = FIRST, *, arch: str = "arm64", available: bool = False) -> SwebenchImagePlan:
    return SwebenchImagePlan(task, arch, arch, PLATFORMS[arch], image_key(task, arch), False, available)


class Harness:
    """Run one container task with every Docker, DSH and Git step stubbed."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, plan_mode: bool = False) -> None:
        self.tmp_path = tmp_path
        self.started: list[tuple] = []
        self.captured: list[dict] = []
        self.stopped: list[float] = []
        self.ran = 0
        self.executed = ExecResult(0, COMPLETE, "")
        self.run_error: Exception | None = None
        self.inspect_error: Exception | None = None
        self.lineage: dict | None = {"task_id": SESSION, "sessions": [], "auto_plan_approvals": 0}
        self.snapshot: object = (runner._parse_events(COMPLETE), {})
        profile = SimpleNamespace(name="single", enforce_plan_mode=plan_mode)
        sequence = itertools.count()

        monkeypatch.setattr(runner, "ensure_image", lambda *_a, **_k: None)
        monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(self.start))
        monkeypatch.setattr(runner.uuid, "uuid4", lambda: uuid.UUID(int=next(sequence)))
        monkeypatch.setattr(runner.dsh, "setup", lambda *_a, **_k: runner.dsh.DshSetup("v24", runner.dsh.DSH_VERSION))
        monkeypatch.setattr(runner.dsh, "prepare_home", lambda *_a, **_k: (profile, "prompt"))
        monkeypatch.setattr(runner.dsh, "run", self.run)
        monkeypatch.setattr(runner.dsh, "copy_home", lambda *_a, **_k: None)
        monkeypatch.setattr(runner.dsh, "read_lineage", lambda *_a, **_k: self.lineage)
        monkeypatch.setattr(runner, "_session_snapshot", self.session_snapshot)
        monkeypatch.setattr(runner.patch, "head", lambda *_a, **_k: BASE)
        monkeypatch.setattr(runner.patch, "validate_base", lambda *_a, **_k: None)
        monkeypatch.setattr(runner.patch, "capture", self.capture)

    def start(self, spec, *, name: str, run_id: str, timeout: float) -> SimpleNamespace:
        self.started.append((spec, name, run_id))
        return SimpleNamespace(name=name, inspect=self.inspect, stop=self.stop)

    def inspect(self, *, timeout: float = 0.0, **_kwargs) -> dict:
        if self.inspect_error is not None:
            raise self.inspect_error
        return {"timeout": timeout}

    def stop(self, *, timeout: float, **_kwargs) -> None:
        self.stopped.append(timeout)

    def run(self, *_args, **_kwargs) -> ExecResult:
        self.ran += 1
        if self.run_error is not None:
            raise self.run_error
        return self.executed

    def capture(self, *_args, **kwargs) -> PatchResult:
        self.captured.append(kwargs)
        return PATCH

    def session_snapshot(self, *_args, **_kwargs):
        if isinstance(self.snapshot, Exception):
            raise self.snapshot
        return self.snapshot

    def run_task(self, ctx: SimpleNamespace | None = None, *, stop_event=None) -> tuple[AgentRunResult, dict]:
        image = plan(available=True)
        result = runner._run_task(
            ctx or context("arm64", self.tmp_path),
            image.task,
            image,
            0,
            "http://proxy",
            run_id="run",
            stop_event=stop_event or threading.Event(),
            start_lock=threading.Lock(),
            cleanup_errors=[],
        )
        folder = self.tmp_path / "tasks" / FIRST.instance_id
        names = {"result": "result.json", "status": "dsh-run-status.json", "container": "container.json"}
        return result, {k: json.loads((folder / v).read_text()) for k, v in names.items() if (folder / v).is_file()}


class Batch:
    """Run a container batch against an in-memory table of container owners."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        output_dir: Path,
        tasks: tuple[Task, ...],
        *,
        engine: dict[str, str] | None = None,
    ) -> None:
        self.context = context("arm64", output_dir, tasks)
        self.containers = engine if engine is not None else {}
        self.cleaned: list[str] = []
        self.stop_error: Exception | None = None
        self.task = Harness(monkeypatch, output_dir)

        def start(spec, *, name: str, run_id: str, timeout: float) -> SimpleNamespace:
            self.containers[name] = run_id

            def stop(**_kwargs) -> None:
                self.containers.pop(name, None)
                if self.stop_error is not None:
                    raise self.stop_error

            return SimpleNamespace(name=name, inspect=lambda **_kwargs: {}, stop=stop)

        monkeypatch.setattr(
            runner, "plan_images", lambda selected, **_k: [plan(item, available=True) for item in selected]
        )
        monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(start))
        monkeypatch.setattr(runner, "cleanup_run", self.cleanup)
        monkeypatch.setattr(runner, "_classify_execution", lambda *_a, **_k: (None, None))

    def cleanup(self, run_id: str) -> list[str]:
        self.cleaned.append(run_id)
        for name in [n for n, owner in self.containers.items() if owner == run_id]:
            self.containers.pop(name)
        return []

    def run(self) -> list[AgentRunResult]:
        results: list[AgentRunResult] = []
        asyncio.run(runner.run_swebench_container_tasks(self.context, "http://proxy", results))
        return results

    def evidence(self, name: str) -> dict:
        return json.loads((self.context.output_dir / "evidence" / name).read_text())


def test_image_preparation_resolves_each_task(tmp_path, monkeypatch):
    def ensure(image_plan, **_kwargs):
        if image_plan.task.instance_id == SECOND.instance_id:
            raise RuntimeError("manifest unknown")

    monkeypatch.setattr(runner, "ensure_image", ensure)
    resolved = runner._ensure_plans(
        context("x86_64", tmp_path), [plan(FIRST, arch="x86_64"), plan(SECOND, arch="x86_64")]
    )

    assert [(item.available, item.reason) for item in resolved] == [
        (True, None),
        (False, "image preparation failed: manifest unknown"),
    ]


def test_cancelled_image_preparation_skips_remaining_tasks(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: calls.append(args))
    stop_event = threading.Event()
    stop_event.set()

    resolved = runner._ensure_plans(context("arm64", tmp_path), [plan(), plan()], stop_event)

    assert calls == []
    assert all(not item.available and "cancelled" in item.reason for item in resolved)


def test_cancellation_waits_for_image_preparation_before_propagating(tmp_path, monkeypatch):
    batch = Batch(monkeypatch, tmp_path, tasks=(FIRST,))
    entered, release = threading.Event(), threading.Event()

    def ensure(*_args, **_kwargs):
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr(runner, "ensure_image", ensure)

    async def cancel() -> None:
        task = asyncio.create_task(runner.run_swebench_container_tasks(batch.context, "http://proxy", []))
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            task.cancel()
            await asyncio.sleep(0.1)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel())


def test_timeout_during_dsh_keeps_the_collected_patch(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    harness.run_error = ContainerTimeout("task timed out")

    result, files = harness.run_task()

    assert (result.outcome, result.termination_reason, result.has_patch) == (
        AgentRunOutcome.FAILED,
        TerminationReason.TIMEOUT,
        True,
    )
    assert (files["result"]["termination_reason"], files["status"]["timed_out"]) == ("timeout", True)
    assert (files["status"]["exit_code"], files["status"]["patch"]) == (None, "exported")
    assert files["container"]["base_commit"] == BASE
    assert harness.captured[0]["base"] == BASE
    assert harness.captured[0]["deadline"] > 0
    assert 0 < files["container"]["inspect"]["timeout"] <= 10
    assert harness.stopped == [10]


def test_task_forwards_container_resources_and_transfer_rate(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    limits = ContainerResources(
        cpus=0.5,
        memory_mib=512,
        cpuset_cpus="0,2",
        cpuset_mems="0",
        pids_limit=128,
        cgroup_parent="/bench",
    )
    ctx = context("arm64", tmp_path)
    ctx.config.agent.container.resources = limits
    ctx.config.agent.container.runtime_copy_mib_per_second = 8
    seen = {}

    def setup(*_args, **kwargs):
        seen.update(kwargs)
        return runner.dsh.DshSetup("v24", runner.dsh.DSH_VERSION)

    monkeypatch.setattr(runner.dsh, "setup", setup)

    harness.run_task(ctx)

    spec = harness.started[0][0]
    assert spec.resources == limits
    assert spec.resources.docker_args() == [
        "--cpu-period",
        "100000",
        "--cpu-quota",
        "50000",
        "--memory",
        "536870912",
        "--memory-swap",
        "536870912",
        "--cpuset-cpus",
        "0,2",
        "--cpuset-mems",
        "0",
        "--pids-limit",
        "128",
        "--cgroup-parent",
        "/bench",
    ]
    assert seen["copy_mib_per_second"] == 8


def test_exhausted_log_copy_keeps_the_exported_patch(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    harness.lineage = None
    clock, observed = [0.0], {}

    def copy_home(_runtime, artifact_dir, *, timeout):
        observed["timeout"] = timeout
        observed["patch"] = (Path(artifact_dir) / "model.patch").read_bytes()
        # The copy consumes the whole cleanup budget (10s in this context).
        clock[0] += 11

    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runner.dsh, "copy_home", copy_home)

    result, files = harness.run_task()

    assert observed["patch"] == PATCH.data
    assert observed["timeout"] > 0
    assert (result.outcome, result.termination_reason, result.has_patch) == (
        AgentRunOutcome.FAILED,
        TerminationReason.HARNESS_ERROR,
        True,
    )
    assert (files["status"]["patch"], files["status"]["patch_bytes"]) == ("exported", len(PATCH.data))
    assert (files["result"]["has_patch"], files["result"]["patch_bytes"]) == (True, len(PATCH.data))


@pytest.mark.parametrize("plan_mode", [False, True])
def test_missing_lineage_fails_the_task_and_keeps_the_patch(tmp_path, monkeypatch, plan_mode):
    harness = Harness(monkeypatch, tmp_path, plan_mode=plan_mode)
    harness.lineage = None

    result, files = harness.run_task()

    assert (result.outcome, result.termination_reason, result.has_patch) == (
        AgentRunOutcome.FAILED,
        TerminationReason.HARNESS_ERROR,
        True,
    )
    assert files["status"]["termination_reason"] == "harness_error"


def test_lineage_failure_reason_is_reported(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path, plan_mode=True)
    failure = {"reason": "plan_not_approved", "session_id": SESSION, "message": "plan was not approved"}
    harness.lineage = {"task_id": SESSION, "failure": failure, "sessions": [], "auto_plan_approvals": 0}

    result, files = harness.run_task()

    assert result.termination_reason == TerminationReason.PLAN_NOT_APPROVED
    assert files["status"]["failure"] == failure


@pytest.mark.parametrize(
    ("returncode", "marker", "timed_out"), [(124, False, False), (137, False, False), (137, True, True)]
)
def test_only_the_deadline_marker_proves_a_timeout(tmp_path, monkeypatch, returncode, marker, timed_out):
    harness = Harness(monkeypatch, tmp_path)
    harness.executed = ExecResult(returncode, COMPLETE, "", marker)

    result, files = harness.run_task()

    assert (result.termination_reason == TerminationReason.TIMEOUT) is timed_out
    assert (files["status"]["timed_out"], files["status"]["exit_code"]) == (timed_out, returncode)


def test_cancelled_worker_skips_image_check_and_container_start(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: calls.append(args))
    stop_event = threading.Event()
    stop_event.set()

    result = harness.run_task(stop_event=stop_event)[0]

    assert (calls, harness.started) == ([], [])
    assert result.termination_reason == TerminationReason.CANCELLED


def test_base_commit_mismatch_stops_before_dsh(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)

    def validate_base(*_args, **_kwargs) -> None:
        raise RuntimeError("image HEAD is not based on task base commit")

    monkeypatch.setattr(runner.patch, "validate_base", validate_base)

    result = harness.run_task()[0]

    assert harness.ran == 0
    assert (result.outcome, result.termination_reason) == (AgentRunOutcome.FAILED, TerminationReason.HARNESS_ERROR)


def test_inspect_failure_keeps_a_completed_result(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    harness.inspect_error = ContainerTimeout("docker inspect timed out")

    result, files = harness.run_task()

    assert (result.outcome, result.has_patch) == (AgentRunOutcome.COMPLETED, True)
    assert (files["status"]["patch"], "inspect_error" in files["status"]) == ("exported", True)


def test_unreadable_transcript_fails_the_task_but_keeps_the_patch(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    harness.snapshot = ValueError("bad transcript")

    result, files = harness.run_task()

    assert (result.outcome, result.termination_reason, result.patch_bytes) == (
        AgentRunOutcome.FAILED,
        TerminationReason.HARNESS_ERROR,
        len(PATCH.data),
    )
    assert files["status"]["patch"] == "exported"


@pytest.mark.parametrize("setup_fails", [False, True])
def test_setup_exhausting_the_task_deadline_is_a_timeout(tmp_path, monkeypatch, setup_fails):
    harness = Harness(monkeypatch, tmp_path)
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def setup(*_args, deadline: float, **_kwargs) -> runner.dsh.DshSetup:
        clock[0] = deadline
        if setup_fails:
            raise ContainerTimeout("docker cp timed out")
        return runner.dsh.DshSetup("v24", runner.dsh.DSH_VERSION)

    monkeypatch.setattr(runner.dsh, "setup", setup)
    ctx = context("arm64", tmp_path)
    ctx.config.experiment.task_timeout_seconds = 5

    result, files = harness.run_task(ctx)

    assert (clock[0], result.termination_reason, harness.ran) == (5, TerminationReason.TIMEOUT, 0)
    assert files["status"]["timed_out"] is True


@pytest.mark.parametrize(
    ("startup_limit", "expected", "reason"),
    [(30, 3, TerminationReason.TIMEOUT), (1, 1, TerminationReason.HARNESS_ERROR)],
)
def test_container_start_recomputes_the_budget_after_the_lock(tmp_path, monkeypatch, startup_limit, expected, reason):
    Harness(monkeypatch, tmp_path)
    clock, seen = [0.0], []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    class DelayedLock:
        def acquire(self, *, timeout: float) -> bool:
            seen.append(timeout)
            clock[0] += 2
            return True

        def release(self) -> None:
            pass

    def start(_spec, *, timeout: float, **_kwargs):
        seen.append(timeout)
        clock[0] += timeout + 3
        raise ContainerTimeout("docker run timed out")

    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(start))
    ctx = context("arm64", tmp_path)
    ctx.config.experiment.task_timeout_seconds = 5
    ctx.config.agent.container.startup_timeout_seconds = startup_limit

    result = runner._run_task(
        ctx,
        FIRST,
        plan(available=True),
        0,
        "http://proxy",
        run_id="run",
        stop_event=threading.Event(),
        start_lock=DelayedLock(),
        cleanup_errors=[],
    )

    assert (seen, result.termination_reason) == ([5, expected], reason)


def test_image_check_shares_the_task_deadline(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "ensure_image", images.ensure_image)
    clock, seen = [0.0], []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def inspect(arguments, *, timeout: float, **_kwargs):
        seen.append(timeout)
        clock[0] += timeout
        raise subprocess.TimeoutExpired(arguments, timeout)

    monkeypatch.setattr(images, "_run_cancellable", inspect)
    ctx = context("arm64", tmp_path)
    ctx.config.experiment.task_timeout_seconds = 1

    result = harness.run_task(ctx)[0]

    assert (seen, result.termination_reason) == ([1], TerminationReason.TIMEOUT)


def test_session_snapshot_rejects_a_child_log_as_root(tmp_path):
    session = tmp_path / "dsh-home-container" / "sessions" / "child"
    session.mkdir(parents=True)
    (session / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": "child", "parentSession": "root"}) + "\n"
    )
    with pytest.raises(ValueError):
        runner._session_snapshot(tmp_path, json.dumps({"type": "session", "sessionId": "child"}) + "\n")


def test_dsh_root_session_can_differ_from_the_task_id(tmp_path):
    root = "session-ff471f70-4c4b-450c-a7c0-fd1aff592c71"
    session = tmp_path / "dsh-home-container" / "sessions" / "--testbed--" / root
    session.mkdir(parents=True)
    (session / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": root, "delegationDepth": 0}) + "\n" + COMPLETE
    )
    stdout = json.dumps({"type": "session", "sessionId": root}) + "\n" + COMPLETE
    lineage = {
        "task_id": "00c43287-0c2d-4a76-a107-28e0220840b7",
        "sessions": [{"session_id": root, "agent_role": "lead"}],
        "auto_plan_approvals": 0,
    }

    events, headers = runner._session_snapshot(tmp_path, stdout)
    reason, failure = runner._classify_execution(
        ExecResult(0, stdout, ""),
        lineage,
        SimpleNamespace(enforce_plan_mode=False),
        tmp_path,
        session_id=lineage["task_id"],
    )

    assert list(headers) == [root]
    assert runner.is_turn_complete(events)
    assert (reason, failure) == (None, None)


def test_classification_writes_the_root_transcript(tmp_path):
    root, child = "session-root", "session-child"
    sessions = tmp_path / "dsh-home-container" / "sessions" / "--testbed--"
    root_dir = sessions / root
    root_dir.mkdir(parents=True)
    (root_dir / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": root, "delegationDepth": 0}) + "\n" + COMPLETE
    )
    child_dir = sessions / child
    child_dir.mkdir(parents=True)
    (child_dir / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": child, "parentSession": root})
        + "\n"
        + json.dumps({"type": "tool/call", "data": {"name": "child-only"}})
        + "\n"
    )
    stdout = json.dumps({"type": "session", "sessionId": root}) + "\n" + COMPLETE
    lineage = {
        "task_id": root,
        "sessions": [
            {"session_id": root, "agent_role": "lead"},
            {"session_id": child, "agent_role": "subagent", "parent_program_id": root},
        ],
        "auto_plan_approvals": 0,
    }

    reason, failure = runner._classify_execution(
        ExecResult(0, stdout, ""),
        lineage,
        SimpleNamespace(enforce_plan_mode=False),
        tmp_path,
        session_id=root,
    )

    assert (reason, failure) == (None, None)
    text = (tmp_path / "transcript.jsonl").read_text()
    assert root in text
    assert "child-only" not in text


def test_task_result_records_the_transcript_path_and_plan_approvals(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    harness.lineage = {"task_id": SESSION, "sessions": [], "auto_plan_approvals": 2}

    result, _files = harness.run_task()

    expected = tmp_path / "tasks" / FIRST.instance_id / "transcript.jsonl"
    assert result.transcript == str(expected)
    assert result.auto_plan_approvals == 2


@pytest.mark.parametrize(
    ("approvals", "expected"),
    [
        (None, TerminationReason.HARNESS_ERROR),
        ("1", TerminationReason.HARNESS_ERROR),
        (0, TerminationReason.PLAN_NOT_APPROVED),
    ],
)
def test_plan_mode_requires_a_valid_approval_count(tmp_path, monkeypatch, approvals, expected):
    Harness(monkeypatch, tmp_path, plan_mode=True)
    lineage = {"task_id": SESSION, "sessions": []}
    if approvals is not None:
        lineage["auto_plan_approvals"] = approvals

    reason, failure = runner._classify_execution(
        ExecResult(0, COMPLETE, ""),
        lineage,
        SimpleNamespace(enforce_plan_mode=True),
        tmp_path,
        session_id=SESSION,
    )

    assert (reason, failure) == (expected, None)


def test_image_failure_keeps_both_task_results_and_the_reason(tmp_path, monkeypatch):
    batch = Batch(monkeypatch, tmp_path, tasks=(FIRST, SECOND))

    def ensure(image_plan, **_kwargs):
        if image_plan.task.instance_id == SECOND.instance_id:
            raise RuntimeError("manifest unknown")

    monkeypatch.setattr(runner, "ensure_image", ensure)

    results = batch.run()

    assert [item.outcome for item in results] == [AgentRunOutcome.COMPLETED, AgentRunOutcome.FAILED]
    evidence = batch.evidence("swebench-images.json")
    assert [(item["available"], item["reason"]) for item in evidence["plans"]] == [
        (True, None),
        (False, "image preparation failed: manifest unknown"),
    ]
    assert batch.cleaned == [evidence["run_id"]]


def test_stop_timeout_keeps_the_result_and_other_tasks(tmp_path, monkeypatch):
    batch = Batch(monkeypatch, tmp_path, tasks=(FIRST, SECOND))
    batch.stop_error = ContainerTimeout("docker rm timed out")

    results = batch.run()

    assert [item.outcome for item in results] == [AgentRunOutcome.COMPLETED] * 2
    assert all(item.has_patch for item in results)
    errors = batch.evidence("swebench-cleanup.json")["errors"]
    assert all(any(task.instance_id in error for error in errors) for task in batch.context.tasks)


def test_cleanup_only_removes_containers_of_its_own_run(tmp_path, monkeypatch):
    """Two CI jobs can share one Docker engine and one visible result path."""
    engine: dict[str, str] = {}
    first = Batch(monkeypatch, tmp_path, tasks=(FIRST,), engine=engine)
    second = Batch(monkeypatch, tmp_path, tasks=(FIRST,), engine=engine)
    identifiers = iter(uuid.UUID(int=index) for index in range(100, 110))
    monkeypatch.setattr(runner.uuid, "uuid4", lambda: next(identifiers))

    first.run()
    first_run = first.evidence("swebench-images.json")["run_id"]

    second.run()
    second_run = second.evidence("swebench-images.json")["run_id"]

    assert first_run != second_run
    engine["second-job"] = second_run
    assert first.cleanup(first_run) == []
    assert engine["second-job"] == second_run


@pytest.mark.parametrize("fault", ["missing", "contradictory"])
def test_inconsistent_task_result_fails_the_run_and_keeps_other_results(tmp_path, monkeypatch, fault):
    from agentinfer.agentbench.benchkit import runner as benchmark
    from agentinfer.agentbench.benchkit.cli import main
    from tests.agentbench.test_runner_lifecycle import _patch_successful_run, _run_config

    config = _run_config(tmp_path)
    config.agent.type, config.agent.sandbox, config.agent.container.arch = "dsh", "container", "arm64"
    config.backend.endpoint = "/v1/chat/completions"
    run = config.experiment.result_dir
    batch = Batch(monkeypatch, run, tasks=(FIRST, SECOND))
    run_tasks = benchmark._run_tasks
    _patch_successful_run(monkeypatch)
    monkeypatch.setattr(benchmark, "_run_tasks", run_tasks)
    monkeypatch.setattr(benchmark, "load_tasks", lambda *_a, **_k: batch.context.tasks)
    write = runner.atomic_write_json

    def write_json(path, payload):
        if path == run / "tasks" / FIRST.instance_id / "result.json":
            if fault == "missing":
                raise OSError("injected write failure")
            payload = {**payload, "outcome": "failed", "termination_reason": "harness_error"}
        write(path, payload)

    monkeypatch.setattr(runner, "atomic_write_json", write_json)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")))

    with pytest.raises(RuntimeError, match=FIRST.instance_id):
        main(["run", "--config", str(config_path)])

    assert json.loads((run / "manifest.json").read_text())["status"] == "failed"
    assert FIRST.instance_id in json.loads((run / "summary.json").read_text())["lifecycle"]["error"]
    assert (run / "tasks" / SECOND.instance_id / "model.patch").read_bytes() == PATCH.data
    expected = [SECOND] if fault == "missing" else [FIRST, SECOND]
    index = json.loads((run / "task_index.json").read_text())
    assert [item["instance_id"] for item in index["tasks"]] == [item.instance_id for item in expected]
    assert list(batch.evidence("swebench-cleanup.json")["worker_errors"]) == [FIRST.instance_id]


def test_cancellation_records_late_worker_cleanup_errors(tmp_path, monkeypatch):
    batch = Batch(monkeypatch, tmp_path, tasks=(FIRST, SECOND))
    started, swept, release = threading.Event(), threading.Event(), threading.Event()

    def worker(*_args, cleanup_errors: list[str], **_kwargs):
        started.set()
        assert release.wait(10)
        cleanup_errors.append("late removal error")
        raise OSError("worker interrupted")

    monkeypatch.setattr(runner, "_run_task", worker)
    monkeypatch.setattr(runner, "cleanup_run", lambda run_id: (swept.set(), ["sweep error"])[1])

    async def cancel() -> None:
        task = asyncio.create_task(runner.run_swebench_container_tasks(batch.context, "http://proxy", []))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            task.cancel()
            assert await asyncio.to_thread(swept.wait, 10)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel())
    evidence = batch.evidence("swebench-cleanup.json")
    assert "late removal error" in evidence["errors"] and "sweep error" in evidence["errors"]
    assert set(evidence["worker_errors"]) == {task.instance_id for task in batch.context.tasks}


@pytest.mark.parametrize(
    ("ps_exit", "rm_exit", "expected"), [(1, None, ["docker ps exited with 1"]), (0, 1, ["docker rm exited with 1"])]
)
def test_cleanup_run_reports_a_failed_docker_command(monkeypatch, ps_exit, rm_exit, expected):
    exits = {"ps": ps_exit, "rm": rm_exit}

    def run(arguments, *, timeout):
        listed = arguments[1] == "ps"
        return SimpleNamespace(
            returncode=exits[arguments[1]], stdout=b"task-id" if listed and ps_exit == 0 else b"", stderr=b""
        )

    monkeypatch.setattr(container, "_run", run)

    assert container.cleanup_run("run") == expected
    if rm_exit is not None:
        with pytest.raises(container.ContainerError, match="docker rm exited with 1"):
            container.ContainerRuntime("task-id").stop()
