# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for SWE-bench container image preparation and task execution."""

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
from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.swebench import container, images, runner
from agentinfer.agentbench.benchkit.swebench.container import ContainerTimeout, ExecResult
from agentinfer.agentbench.benchkit.swebench.images import PLATFORMS, SwebenchImagePlan, image_key
from agentinfer.agentbench.benchkit.swebench.patch import PatchResult
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

BASE_COMMIT = "a" * 40
SESSION = "00000000-0000-0000-0000-000000000000"
COMPLETE_EVENT = json.dumps({"type": "turn/end", "data": {"reason": {"kind": "completed"}}}) + "\n"
PATCH = PatchResult(b"diff --git a/f.py b/f.py\n", ("f.py",), "sha")
FIRST = Task("django__django-11066", "django/django", BASE_COMMIT, "problem")
SECOND = Task("sympy__sympy-13372", "sympy/sympy", BASE_COMMIT, "problem")


def context(arch: str, *, output_dir: Path, tasks: tuple[Task, ...] = ()) -> SimpleNamespace:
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


def plan(task: Task = FIRST, *, arch: str = "arm64", available: bool = False) -> SwebenchImagePlan:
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


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class Harness:
    """Run one container task with every Docker, DSH and Git step replaced by a knob."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, plan_mode: bool = False) -> None:
        self.tmp_path = tmp_path
        self.started: list[tuple] = []
        self.captured: list[dict] = []
        self.stopped: list[float] = []
        self.ran = 0
        self.executed = ExecResult(0, COMPLETE_EVENT, "")
        self.run_error: Exception | None = None
        self.inspect_error: Exception | None = None
        self.stop_error: Exception | None = None
        self.lineage: dict | None = {"task_id": SESSION, "sessions": [], "auto_plan_approvals": 0}
        self.snapshot: object = (runner._parse_events(COMPLETE_EVENT), {})
        profile = SimpleNamespace(name="single", enforce_plan_mode=plan_mode)

        def setup(*_args, **_kwargs) -> runner.dsh.DshSetup:
            return runner.dsh.DshSetup("v24", runner.dsh.DSH_VERSION)

        monkeypatch.setattr(runner, "ensure_image", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(self.start))
        # The first task gets SESSION; later calls keep yielding distinct IDs,
        # so a batch run ID never collides with a task session or another batch.
        sequence = itertools.count()
        monkeypatch.setattr(runner.uuid, "uuid4", lambda: uuid.UUID(int=next(sequence)))
        monkeypatch.setattr(runner.dsh, "setup", setup)
        monkeypatch.setattr(runner.dsh, "prepare_home", lambda *_args, **_kwargs: (profile, "prompt"))
        monkeypatch.setattr(runner.dsh, "run", self.run)
        monkeypatch.setattr(runner.dsh, "copy_home", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(runner.dsh, "read_lineage", lambda *_args, **_kwargs: self.lineage)
        monkeypatch.setattr(runner, "_session_snapshot", self.session_snapshot)
        monkeypatch.setattr(runner.patch, "head", lambda *_args, **_kwargs: BASE_COMMIT)
        monkeypatch.setattr(runner.patch, "validate_base", lambda *_args, **_kwargs: None)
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
        if self.stop_error is not None:
            raise self.stop_error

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

    def run_task(self, ctx: SimpleNamespace | None = None, *, stop_event=None, start_lock=None):
        """Execute the first task; return its result and the three records it wrote."""

        image = plan(available=True)
        result = runner._run_task(
            ctx or context("arm64", output_dir=self.tmp_path),
            image.task,
            image,
            0,
            "http://proxy",
            run_id="run",
            stop_event=stop_event or threading.Event(),
            start_lock=start_lock or threading.Lock(),
            cleanup_errors=[],
        )
        return result, self.files()

    def files(self) -> dict[str, dict]:
        folder = self.tmp_path / "tasks" / FIRST.instance_id
        names = {"result": "result.json", "status": "dsh-run-status.json", "container": "container.json"}
        return {key: read(folder / name) for key, name in names.items() if (folder / name).is_file()}


class Batch:
    """A container batch whose Docker engine is an in-memory table of container owners."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, output_dir: Path, tasks: tuple[Task, ...]) -> None:
        self.context = context("arm64", output_dir=output_dir, tasks=tasks)
        self.containers: dict[str, str] = {}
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
            runner, "plan_images", lambda selected, **_kwargs: [plan(item, available=True) for item in selected]
        )
        monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(start))
        monkeypatch.setattr(runner, "cleanup_run", self.cleanup)
        monkeypatch.setattr(runner, "_classify_execution", lambda *_args, **_kwargs: (None, None))

    def cleanup(self, run_id: str) -> list[str]:
        """Emulate the label filter of the real sweep: only containers of this run go."""

        self.cleaned.append(run_id)
        for name in [name for name, owner in self.containers.items() if owner == run_id]:
            self.containers.pop(name)
        return []

    def run(self, tasks: tuple[Task, ...] | None = None) -> list[AgentRunResult]:
        results: list[AgentRunResult] = []
        ctx = self.context if tasks is None else context("arm64", output_dir=self.context.output_dir, tasks=tasks)
        asyncio.run(runner.run_swebench_container_tasks(ctx, "http://proxy", results))
        return results

    def evidence(self, name: str) -> dict:
        return read(self.context.output_dir / "evidence" / name)


def test_image_preparation_resolves_each_task(tmp_path, monkeypatch):
    def ensure(image_plan, **_kwargs):
        if image_plan.task.instance_id == SECOND.instance_id:
            raise RuntimeError("manifest unknown")

    monkeypatch.setattr(runner, "ensure_image", ensure)

    resolved = runner._ensure_plans(
        context("x86_64", output_dir=tmp_path), [plan(FIRST, arch="x86_64"), plan(SECOND, arch="x86_64")]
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

    resolved = runner._ensure_plans(context("arm64", output_dir=tmp_path), [plan(), plan()], stop_event)

    assert calls == []
    assert all(not item.available and "cancelled" in item.reason for item in resolved)


def test_timeout_during_dsh_keeps_the_collected_patch(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    harness.run_error = ContainerTimeout("task timed out")
    ctx = context("arm64", output_dir=tmp_path)

    result, files = harness.run_task(ctx)

    assert (result.outcome, result.termination_reason, result.has_patch) == (
        AgentRunOutcome.FAILED,
        TerminationReason.TIMEOUT,
        True,
    )
    assert files["result"]["termination_reason"] == "timeout"
    assert (files["status"]["timed_out"], files["status"]["exit_code"], files["status"]["patch"]) == (
        True,
        None,
        "exported",
    )
    assert files["container"]["timed_out"] is True
    assert files["container"]["base_commit"] == BASE_COMMIT
    assert harness.captured[0]["base"] == BASE_COMMIT
    assert harness.captured[0]["deadline"] > 0
    assert 0 < files["container"]["inspect"]["timeout"] <= ctx.config.experiment.cleanup_timeout_seconds
    assert harness.stopped == [ctx.config.experiment.cleanup_timeout_seconds]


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
    ("returncode", "deadline_triggered", "timed_out"), [(124, False, False), (137, False, False), (137, True, True)]
)
def test_only_the_deadline_marker_proves_a_timeout(tmp_path, monkeypatch, returncode, deadline_triggered, timed_out):
    harness = Harness(monkeypatch, tmp_path)
    harness.executed = ExecResult(returncode, COMPLETE_EVENT, "", deadline_triggered)

    result, files = harness.run_task()

    assert (result.termination_reason == TerminationReason.TIMEOUT) is timed_out
    assert (files["status"]["timed_out"], files["status"]["exit_code"]) == (timed_out, returncode)


def test_cancelled_worker_skips_the_image_check_and_container_start(tmp_path, monkeypatch):
    harness = Harness(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(runner, "ensure_image", lambda *args, **kwargs: calls.append(args))
    stop_event = threading.Event()
    stop_event.set()

    result = harness.run_task(stop_event=stop_event)[0]

    assert calls == []
    assert harness.started == []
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

    assert (result.outcome, result.termination_reason, result.has_patch) == (
        AgentRunOutcome.FAILED,
        TerminationReason.HARNESS_ERROR,
        True,
    )
    assert result.patch_bytes == len(PATCH.data)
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
    ctx = context("arm64", output_dir=tmp_path)
    ctx.config.experiment.task_timeout_seconds = 5

    result, files = harness.run_task(ctx)

    assert clock[0] == 5
    assert result.termination_reason == TerminationReason.TIMEOUT
    assert harness.ran == 0
    assert files["status"]["timed_out"] is True


@pytest.mark.parametrize(
    ("startup_limit", "expected_seconds", "reason"),
    [(30, 3, TerminationReason.TIMEOUT), (1, 1, TerminationReason.HARNESS_ERROR)],
)
def test_container_start_recomputes_the_budget_after_the_lock(
    tmp_path, monkeypatch, startup_limit, expected_seconds, reason
):
    harness = Harness(monkeypatch, tmp_path)
    clock = [0.0]
    seen = []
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
        # Docker teardown can outlast the startup limit it was given.
        clock[0] += timeout + 3
        raise ContainerTimeout("docker run timed out")

    monkeypatch.setattr(runner.ContainerRuntime, "start", staticmethod(start))
    ctx = context("arm64", output_dir=tmp_path)
    ctx.config.experiment.task_timeout_seconds = 5
    ctx.config.agent.container.startup_timeout_seconds = startup_limit

    result = harness.run_task(ctx, start_lock=DelayedLock())[0]

    assert seen == [5, expected_seconds]
    assert result.termination_reason == reason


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
    ctx = context("arm64", output_dir=tmp_path)
    ctx.config.experiment.task_timeout_seconds = 1

    result = harness.run_task(ctx)[0]

    assert seen == [1]
    assert result.termination_reason == TerminationReason.TIMEOUT


def test_session_snapshot_rejects_a_child_log_as_root(tmp_path):
    session = tmp_path / "dsh-home-container" / "sessions" / "child"
    session.mkdir(parents=True)
    (session / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": "child", "parentSession": "root"}) + "\n", encoding="utf-8"
    )
    stdout = json.dumps({"type": "session", "sessionId": "child"}) + "\n"

    with pytest.raises(ValueError):
        runner._session_snapshot(tmp_path, stdout)


def test_dsh_root_session_can_differ_from_the_task_id(tmp_path):
    root = "session-ff471f70-4c4b-450c-a7c0-fd1aff592c71"
    session = tmp_path / "dsh-home-container" / "sessions" / "--testbed--" / root
    session.mkdir(parents=True)
    (session / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": root, "delegationDepth": 0}) + "\n" + COMPLETE_EVENT, encoding="utf-8"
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
    assert (reason, failure) == (None, None)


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
    harness = Harness(monkeypatch, tmp_path, plan_mode=True)
    harness.lineage = {"task_id": SESSION, "sessions": []} | (
        {} if approvals is None else {"auto_plan_approvals": approvals}
    )

    reason, failure = runner._classify_execution(
        ExecResult(0, COMPLETE_EVENT, ""),
        harness.lineage,
        SimpleNamespace(enforce_plan_mode=True),
        tmp_path,
        session_id=SESSION,
    )

    assert (reason, failure) == (expected, None)


def test_expired_cleanup_deadline_is_a_cleanup_timeout(tmp_path):
    root = "session-root"
    session = tmp_path / "dsh-home-container" / "sessions" / root
    session.mkdir(parents=True)
    (session / "session.jsonl").write_text(
        json.dumps({"type": "session", "id": root, "delegationDepth": 0}) + "\n", encoding="utf-8"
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

    assert (reason, failure) == (TerminationReason.CLEANUP_TIMEOUT, None)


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
    """Two CI jobs can share one Docker engine and one result path on separate filesystems."""
    batch = Batch(monkeypatch, tmp_path, tasks=(FIRST, SECOND))
    entered, release = threading.Event(), threading.Event()
    outcome = {}

    def run(_runtime, *, artifact_dir: Path, **_kwargs) -> ExecResult:
        if artifact_dir.name == SECOND.instance_id:
            entered.set()
            assert release.wait(10)
        return ExecResult(0, COMPLETE_EVENT, "")

    def other_job() -> None:
        try:
            outcome["results"] = batch.run((SECOND,))
        except BaseException as exc:
            outcome["error"] = exc

    monkeypatch.setattr(runner.dsh, "run", run)
    worker = threading.Thread(target=other_job)
    worker.start()
    assert entered.wait(10)
    try:
        batch.run((FIRST,))
        # The first job's sweep labelled its own run ID; the other job's task is untouched.
        (waiting,) = batch.containers
        assert batch.containers[waiting] != batch.evidence("swebench-images.json")["run_id"]
    finally:
        release.set()
        worker.join(10)

    assert "error" not in outcome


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
    monkeypatch.setattr(benchmark, "load_tasks", lambda *_args, **_kwargs: batch.context.tasks)
    write = runner.atomic_write_json

    def write_json(path, payload):
        if path == run / "tasks" / FIRST.instance_id / "result.json":
            if fault == "missing":
                raise OSError("injected write failure")
            # Valid JSON with every identity field intact but another status.
            payload = {**payload, "outcome": "failed", "termination_reason": "harness_error"}
        write(path, payload)

    monkeypatch.setattr(runner, "atomic_write_json", write_json)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")), encoding="utf-8")

    # The error escapes the CLI instead of a successful exit with a contradictory summary.
    with pytest.raises(RuntimeError, match=FIRST.instance_id):
        main(["run", "--config", str(config_path)])

    assert read(run / "manifest.json")["status"] == "failed"
    assert FIRST.instance_id in read(run / "summary.json")["lifecycle"]["error"]
    assert (run / "tasks" / SECOND.instance_id / "model.patch").read_bytes() == PATCH.data
    expected = [SECOND] if fault == "missing" else [FIRST, SECOND]
    assert [item["instance_id"] for item in read(run / "task_index.json")["tasks"]] == [
        item.instance_id for item in expected
    ]
    assert list(batch.evidence("swebench-cleanup.json")["worker_errors"]) == [FIRST.instance_id]


def test_cancellation_records_late_worker_cleanup_errors(tmp_path, monkeypatch):
    batch = Batch(monkeypatch, tmp_path, tasks=(FIRST, SECOND))
    started, swept, release = threading.Event(), threading.Event(), threading.Event()

    def worker(*_args, cleanup_errors: list[str], **_kwargs):
        started.set()
        assert release.wait(10)
        cleanup_errors.append("late removal error")
        raise OSError("worker interrupted")

    def sweep(run_id: str) -> list[str]:
        swept.set()
        return ["sweep error"]

    monkeypatch.setattr(runner, "_run_task", worker)
    monkeypatch.setattr(runner, "cleanup_run", sweep)

    async def cancel() -> None:
        batch_task = asyncio.create_task(runner.run_swebench_container_tasks(batch.context, "http://proxy", []))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            batch_task.cancel()
            assert await asyncio.to_thread(swept.wait, 10)
            batch_task.cancel()
            await asyncio.sleep(0)
            # The proxy and run finalizer stay alive until the last worker has written.
            assert not batch_task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await batch_task

    asyncio.run(cancel())
    evidence = batch.evidence("swebench-cleanup.json")
    assert "late removal error" in evidence["errors"]
    assert "sweep error" in evidence["errors"]
    assert set(evidence["worker_errors"]) == {task.instance_id for task in batch.context.tasks}


@pytest.mark.parametrize(
    ("ps_exit", "rm_exit", "expected"), [(1, None, ["docker ps exited with 1"]), (0, 1, ["docker rm exited with 1"])]
)
def test_cleanup_run_reports_a_failed_docker_command(monkeypatch, ps_exit, rm_exit, expected):
    exits = {"ps": ps_exit, "rm": rm_exit}

    def run(arguments, *, timeout):
        listed = arguments[1] == "ps"
        listed_ok = listed and ps_exit == 0
        return SimpleNamespace(returncode=exits[arguments[1]], stdout=b"task-id" if listed_ok else b"", stderr=b"")

    monkeypatch.setattr(container, "_run", run)

    assert container.cleanup_run("run") == expected
    if rm_exit is not None:
        with pytest.raises(container.ContainerError, match="docker rm exited with 1"):
            container.ContainerRuntime("task-id").stop()
