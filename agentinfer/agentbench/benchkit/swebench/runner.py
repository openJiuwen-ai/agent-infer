# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run SWE-bench tasks inside disposable official instance containers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import json
import logging
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from ...agents.contracts import AgentRunOutcome, AgentRunResult, TerminationReason
from ...agents.dsh.runner import _write_events
from ...agents.dsh.transcript import (
    DshStuckDetector,
    DshTranscriptNormalizer,
    find_session_logs,
    is_turn_complete,
    load_session_log,
    session_is_root,
)
from ..common import atomic_write_json, utc_now
from ..dataset import Task
from . import dsh, patch
from .container import (
    CleanupTimeout,
    ContainerError,
    ContainerRuntime,
    ContainerSpec,
    ContainerTimeout,
    cleanup_run,
    container_name,
    remaining_timeout,
)
from .images import SwebenchImagePlan, ensure_image, host_arch, plan_images

logger = logging.getLogger(__name__)


def _node_arch(context) -> str:
    """Return the architecture of the Node binary injected into containers."""

    report = context.preflight
    if report is not None:
        arch = report.capabilities.get("arch")
        if arch in {"arm64", "x86_64"}:
            return arch
    container = context.config.agent.container
    return container.arch or host_arch()


def _ensure_plans(
    context,
    plans: list[SwebenchImagePlan],
    stop_event: threading.Event | None = None,
) -> list[SwebenchImagePlan]:
    """Prepare every image, downgrading one task's failure to unavailable."""

    container = context.config.agent.container
    node_arch = _node_arch(context)
    resolved = []
    for plan in plans:
        if stop_event is not None and stop_event.is_set():
            resolved.append(
                replace(
                    plan,
                    available=False,
                    reason="run cancelled during image preparation",
                )
            )
            continue
        if plan.arch != node_arch:
            resolved.append(
                replace(
                    plan,
                    available=False,
                    reason=(f"{plan.arch} image requires a {plan.arch} Node, but the container Node is {node_arch}"),
                )
            )
            continue
        try:
            ensure_image(
                plan,
                mirrors=list(container.registry.mirrors),
                username_env=container.registry.username_env,
                password_env=container.registry.password_env,
                stop_event=stop_event,
            )
        except Exception as exc:
            detail = " ".join(str(exc).split())[-300:] or type(exc).__name__
            logger.warning("image preparation failed for %s: %s", plan.task.instance_id, detail)
            resolved.append(replace(plan, available=False, reason=f"image preparation failed: {detail}"))
            continue
        resolved.append(replace(plan, available=True, reason=None))
    return resolved


def _parse_events(stdout: str) -> list[dict]:
    """Return the JSON event stream DSH writes to stdout."""

    events = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _stdout_root_session(stdout: str) -> str | None:
    roots = {
        event["sessionId"]
        for event in _parse_events(stdout)
        if event.get("type") == "session" and isinstance(event.get("sessionId"), str)
    }
    return roots.pop() if len(roots) == 1 else None


def _copied_home(artifact_dir: Path) -> Path | None:
    for candidate in (
        artifact_dir / "dsh-home-container" / "agentbench-dsh-home",
        artifact_dir / "dsh-home-container",
    ):
        if (candidate / "sessions").is_dir():
            return candidate
    return None


def _session_snapshot(
    artifact_dir: Path,
    stdout: str,
    *,
    allow_partial: bool = True,
    deadline: float | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    """Return the durable root transcript and every persisted session header.

    The container path mirrors the local DSH runner's identity checks: stdout
    must name exactly one root session, a durable log must exist for that root,
    and no child log may stand in for it. The root session ID is owned by DSH
    and is distinct from the task ID the runner assigns to the run.
    """

    root_id = _stdout_root_session(stdout)
    if root_id is None:
        raise ValueError("DSH stdout does not identify one root session")
    home = _copied_home(artifact_dir)
    if home is None:
        raise ValueError("DSH produced no durable session directory")
    logs = find_session_logs(home)
    if not logs:
        raise ValueError("DSH produced no durable root session log")
    headers: dict[str, dict] = {}
    root_events = None
    for path in logs:
        events = load_session_log(
            path,
            allow_partial=allow_partial,
            deadline=deadline,
        )
        if not events or events[0].get("type") != "session":
            raise ValueError(f"Missing DSH session header: {path}")
        session_id = events[0].get("id")
        if not isinstance(session_id, str):
            raise ValueError(f"Invalid DSH session identity: {path}")
        if session_id in headers:
            raise ValueError(f"Duplicate DSH session identity: {session_id}")
        headers[session_id] = events[0]
        if session_id == root_id:
            if not session_is_root(events):
                raise ValueError("DSH stdout root is a child session")
            root_events = events
    if root_events is None:
        raise ValueError(f"Missing root DSH log: {root_id}")
    return root_events, headers


def _explicit_reason(events: list[dict]) -> TerminationReason | None:
    for event in reversed(events):
        event_type = event.get("type")
        if event_type == "approval/asked":
            return TerminationReason.CONFIRMATION_HANG
        if event_type == "turn/end":
            data = event.get("data")
            reason = data.get("reason") if isinstance(data, dict) else None
            kind = reason.get("kind") if isinstance(reason, dict) else reason
            if kind == "max-tokens":
                return TerminationReason.MAX_TOKENS
            if kind == "blocked":
                return TerminationReason.CONFIRMATION_HANG
    return None


def _classify_exit(returncode: int, stderr: bytes, events: list[dict]) -> TerminationReason | None:
    """Match the local DSH runner's exit/timeout classification."""

    if b"unanswered user question" in stderr:
        return TerminationReason.CONFIRMATION_HANG
    if not events:
        return TerminationReason.HARNESS_ERROR
    if returncode == 0 and is_turn_complete(events):
        return None
    explicit = _explicit_reason(events)
    if explicit is not None:
        return explicit
    return DshStuckDetector().detect(DshTranscriptNormalizer().normalize(events)) or TerminationReason.INTERRUPTED


def _write_transcript(artifact_dir: Path, events: list[dict], deadline: float | None) -> None:
    """Persist the selected root session at the standard artifact path."""

    path = artifact_dir / "transcript.jsonl"
    temporary = path.with_suffix(".tmp")
    try:
        _write_events(temporary, events, float("inf") if deadline is None else deadline)
        temporary.replace(path)
    except (OSError, TimeoutError) as exc:
        # The transcript is an artifact convention; it never changes the task
        # classification once the patch is already on disk.
        logger.warning("unable to write %s: %s", path, exc)
        with contextlib.suppress(OSError):
            temporary.unlink()


def _record_transcript(artifact_dir: Path, executed, *, deadline: float | None) -> None:
    """Best-effort root transcript for paths that skip classification."""

    if executed is None:
        return
    try:
        events, _headers = _session_snapshot(
            artifact_dir,
            executed.stdout,
            allow_partial=True,
            deadline=deadline,
        )
    except (OSError, ValueError, TimeoutError):
        return
    _write_transcript(artifact_dir, events, deadline)


def _classify_execution(
    executed,
    lineage: dict | None,
    profile,
    artifact_dir: Path,
    *,
    deadline: float | None = None,
    session_id: str | None = None,
) -> tuple[TerminationReason | None, dict | None]:
    """Classify a finished DSH process, preferring its bridge lineage."""

    try:
        events, headers = _session_snapshot(
            artifact_dir,
            executed.stdout,
            allow_partial=executed.returncode != 0,
            deadline=deadline,
        )
    except TimeoutError:
        # The cleanup budget expired while decoding transcripts. The patch may
        # already be exported, so report a cleanup failure rather than a
        # generic harness failure.
        return TerminationReason.CLEANUP_TIMEOUT, None
    except (OSError, ValueError):
        # Missing or contradictory session evidence is a harness failure, not
        # a completed task. The exported patch is still retained.
        return TerminationReason.HARNESS_ERROR, None
    _write_transcript(artifact_dir, events, deadline)
    reason = _classify_exit(executed.returncode, executed.stderr.encode(), events)
    if lineage is None:
        # Both single and plan-subagent runs need the bridge lineage: without
        # it the task ID, session set and plan approval evidence cannot be
        # verified, so the run must not be counted as complete.
        return TerminationReason.HARNESS_ERROR, None
    rows = [row for row in lineage.get("sessions") or [] if isinstance(row, dict)]
    if set(headers) != {row.get("session_id") for row in rows}:
        return TerminationReason.HARNESS_ERROR, None
    if session_id is None or lineage.get("task_id") != session_id:
        return TerminationReason.HARNESS_ERROR, None
    for row in rows:
        row_id = row.get("session_id")
        if not isinstance(row_id, str):
            return TerminationReason.HARNESS_ERROR, None
        header = headers.get(row_id)
        if header is None or row.get("parent_program_id") != header.get("parentSession"):
            return TerminationReason.HARNESS_ERROR, None
        if (row.get("agent_role") == "lead") != session_is_root([header]):
            return TerminationReason.HARNESS_ERROR, None
    failure = lineage.get("failure")
    if isinstance(failure, dict) and isinstance(failure.get("reason"), str):
        try:
            return TerminationReason(failure["reason"]), failure
        except ValueError:
            return TerminationReason.HARNESS_ERROR, failure
    if lineage.get("unanswered_question"):
        return TerminationReason.CONFIRMATION_HANG, None
    if executed.returncode == 0 and profile.enforce_plan_mode:
        children = {
            item["session_id"]
            for item in lineage.get("sessions", [])
            if isinstance(item, dict) and item.get("agent_role") == "subagent" and "session_id" in item
        }
        outcomes = lineage.get("subagent_outcomes") or {}
        approvals = lineage.get("auto_plan_approvals")
        if type(approvals) is not int or approvals < 0:
            # A missing, boolean or malformed approval count cannot prove that
            # the plan was approved, so it is a harness failure.
            return TerminationReason.HARNESS_ERROR, None
        if not children or approvals == 0:
            reason = TerminationReason.PLAN_NOT_APPROVED
        elif set(outcomes) != children or any(value != "completed" for value in outcomes.values()):
            reason = TerminationReason.SUBAGENT_FAILED
    return reason, None


def _run_task(
    context,
    task: Task,
    plan: SwebenchImagePlan,
    task_position: int,
    api_base_url: str,
    *,
    run_id: str,
    stop_event: threading.Event,
    start_lock: threading.Lock,
    cleanup_errors: list[str],
):
    """Blocking single-task execution; called from a worker thread.

    ``run_id`` is the random ownership ID of the whole batch. It labels this
    task's container so a cleanup sweep can only reach containers of its own run.
    """

    from ..artifacts import build_task_result
    from ..metrics.request import derive_session_topology
    from ..runner import _exception_evidence, _failed_result, _task_path

    config = context.config
    output_dir = _task_path(context.output_dir / "tasks", task.instance_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    session_id = str(uuid.uuid4())
    started = time.monotonic()
    task_deadline = started + config.experiment.task_timeout_seconds
    started_at = utc_now().isoformat()
    result = _failed_result(
        task,
        session_id,
        config.agent.type,
        config.agent.profile,
        TerminationReason.HARNESS_ERROR,
        started_at,
    )
    error: dict[str, str] | None = None
    runtime: ContainerRuntime | None = None
    timed_out = False
    lineage: dict | None = None
    executed = None
    base_commit: str | None = None

    try:
        if not plan.available:
            raise RuntimeError(plan.reason or "SWE-bench image is unavailable")
        if stop_event.is_set():
            raise RuntimeError("run cancelled before image check")
        ensure_image(
            plan,
            mirrors=list(config.agent.container.registry.mirrors),
            username_env=config.agent.container.registry.username_env,
            password_env=config.agent.container.registry.password_env,
            deadline=task_deadline,
            stop_event=stop_event,
        )
        spec = ContainerSpec(
            image=plan.image,
            platform=plan.platform,
            network=config.agent.container.network,
            workdir=config.agent.container.workdir,
            resources=config.agent.container.resources,
            labels={"agentbench.task": task.instance_id, "agentbench.arch": plan.arch},
        )
        if not start_lock.acquire(timeout=remaining_timeout(task_deadline)):
            raise ContainerTimeout("task deadline expired waiting for the container start lock")
        try:
            if stop_event.is_set():
                raise RuntimeError("run cancelled before container start")
            remaining = remaining_timeout(task_deadline)
            startup_limit = config.agent.container.startup_timeout_seconds
            try:
                runtime = ContainerRuntime.start(
                    spec,
                    name=container_name(run_id, task.instance_id),
                    run_id=run_id,
                    timeout=min(remaining, startup_limit),
                )
            except ContainerTimeout as exc:
                # Docker client teardown can cross the other deadline. Classify
                # by the limit that was actually supplied to docker run.
                if startup_limit < remaining:
                    raise ContainerError(f"container startup timeout: {exc}") from exc
                timed_out = True
                raise
        finally:
            start_lock.release()
        if stop_event.is_set():
            raise RuntimeError("run cancelled after container start")
        base_commit = patch.head(
            runtime, workdir=config.agent.container.workdir, timeout=remaining_timeout(task_deadline, 30)
        )
        patch.validate_base(
            runtime,
            head=base_commit,
            expected=task.base_commit,
            workdir=config.agent.container.workdir,
            timeout=remaining_timeout(task_deadline, 30),
        )
        setup = dsh.setup(
            runtime,
            node_executable=config.agent.container.node_executable,
            dsh_package=config.agent.container.dsh_package,
            copy_mib_per_second=config.agent.container.runtime_copy_mib_per_second,
            deadline=task_deadline,
        )
        remaining_timeout(task_deadline)
        profile, _prompt = dsh.prepare_home(
            runtime,
            task=task,
            artifact_dir=output_dir,
            proxy_url=api_base_url,
            model=config.backend.model,
            profile_name=config.agent.profile,
            session_id=session_id,
            context_window=config.agent.context_window,
            max_tokens=config.agent.max_tokens,
            deadline=task_deadline,
        )
        remaining = remaining_timeout(task_deadline)
        cleanup_deadline: float | None = None
        try:
            try:
                executed = dsh.run(
                    runtime,
                    artifact_dir=output_dir,
                    profile=profile,
                    session_id=session_id,
                    timeout=remaining,
                    workdir=config.agent.container.workdir,
                )
            except ContainerTimeout:
                # The container is still alive here. Capture the work done so far
                # before the finally block removes it, matching the local DSH
                # runner's timeout behavior.
                timed_out = True
            # One cleanup deadline covers patch export, transcript copy and
            # decoding once the agent process has ended.
            cleanup_deadline = time.monotonic() + config.experiment.cleanup_timeout_seconds
            if executed is not None and dsh.deadline_triggered(executed):
                # The in-container supervisor reports the deadline explicitly;
                # exit code 137 alone is also produced by an early SIGKILL.
                timed_out = True
            # Export the patch before spending the same budget on transcripts:
            # a slow log copy must not discard work already written in the
            # container.
            collected = patch.capture(
                runtime,
                base=base_commit,
                workdir=config.agent.container.workdir,
                deadline=cleanup_deadline,
            )
            (output_dir / "model.patch").write_bytes(collected.data)
            atomic_write_json(
                output_dir / "patch.json",
                {
                    "bytes": collected.bytes,
                    "sha256": collected.sha256,
                    "files": list(collected.files),
                    "warnings": list(collected.warnings),
                },
            )
        finally:
            # Transcripts are evidence, never the task result: copy them with
            # whatever cleanup budget remains after the patch is safe on disk.
            copy_budget = (
                config.experiment.cleanup_timeout_seconds
                if cleanup_deadline is None
                else cleanup_deadline - time.monotonic()
            )
            dsh.copy_home(runtime, output_dir, timeout=copy_budget)
        lineage = dsh.read_lineage(output_dir)
        reason: TerminationReason | None
        if timed_out:
            reason = TerminationReason.TIMEOUT
            failure = None
            _record_transcript(output_dir, executed, deadline=cleanup_deadline)
        else:
            reason, failure = _classify_execution(
                executed,
                lineage,
                profile,
                output_dir,
                deadline=cleanup_deadline,
                session_id=session_id,
            )
        if reason is None:
            result = AgentRunResult(
                agent_type=config.agent.type,
                profile_name=config.agent.profile,
                outcome=AgentRunOutcome.COMPLETED,
                started_at=started_at,
                session_id=session_id,
                instance_id=task.instance_id,
                patch_bytes=collected.bytes,
                has_patch=not collected.empty,
            )
        else:
            result = AgentRunResult(
                agent_type=config.agent.type,
                profile_name=config.agent.profile,
                outcome=AgentRunOutcome.FAILED,
                termination_reason=reason,
                started_at=started_at,
                session_id=session_id,
                instance_id=task.instance_id,
                patch_bytes=collected.bytes,
                has_patch=not collected.empty,
            )
        status: dict[str, object] = {
            # Both generation receipts name the task session. Scoring compares
            # them with result.json so a receipt group restored from another run
            # of the same instance cannot vouch for this task's patch.
            "session_id": session_id,
            "exit_code": None if executed is None else executed.returncode,
            "timed_out": timed_out,
            "patch": "exported" if not collected.empty else "no_changes",
            "patch_bytes": collected.bytes,
            "patch_sha256": collected.sha256,
            "patch_warnings": list(collected.warnings),
            "termination_reason": None if reason is None else reason.value,
        }
        if failure is not None:
            status["failure"] = failure
        inspect = {}
        try:
            inspect_budget = cleanup_deadline - time.monotonic()
            if inspect_budget <= 0:
                raise CleanupTimeout("cleanup budget expired before docker inspect")
            inspect = runtime.inspect(timeout=min(60.0, inspect_budget))
        except Exception as exc:
            # Inspect is diagnostic evidence; it must not rewrite a task that
            # already produced a patch and a classification.
            status["inspect_error"] = _exception_evidence(exc)
        atomic_write_json(output_dir / "dsh-run-status.json", status)
        atomic_write_json(
            output_dir / "container.json",
            {
                "session_id": session_id,
                "run_id": run_id,
                "image": plan.image,
                "requested_arch": plan.requested_arch,
                "arch": plan.arch,
                "platform": plan.platform,
                "emulated": plan.emulated,
                "image_reason": plan.reason,
                "workdir": config.agent.container.workdir,
                "network": config.agent.container.network,
                "base_commit": base_commit,
                "task_base_commit": task.base_commit,
                "base_commit_verified": True,
                "dsh": asdict(setup),
                "exit_code": status["exit_code"],
                "timed_out": timed_out,
                "patch": {
                    "bytes": collected.bytes,
                    "sha256": collected.sha256,
                    "files": list(collected.files),
                    "warnings": list(collected.warnings),
                },
                "inspect": inspect,
            },
        )
    except Exception as exc:
        deadline_expired = (
            isinstance(exc, (ContainerTimeout, subprocess.TimeoutExpired)) and time.monotonic() >= task_deadline
        )
        error = _exception_evidence(exc)
        lineage = lineage or dsh.read_lineage(output_dir)
        failure = lineage.get("failure") if isinstance(lineage, dict) else None
        if timed_out or deadline_expired:
            timed_out = True
            reason = TerminationReason.TIMEOUT
        elif isinstance(exc, (CleanupTimeout, TimeoutError)):
            reason = TerminationReason.CLEANUP_TIMEOUT
        elif stop_event.is_set():
            reason = TerminationReason.CANCELLED
        elif isinstance(failure, dict) and isinstance(failure.get("reason"), str):
            try:
                reason = TerminationReason(failure["reason"])
            except ValueError:
                reason = TerminationReason.HARNESS_ERROR
        else:
            reason = TerminationReason.HARNESS_ERROR
        result = _failed_result(
            task,
            session_id,
            config.agent.type,
            config.agent.profile,
            reason,
            started_at,
        )
        patch_path = output_dir / "model.patch"
        patch_bytes = 0
        patch_sha256 = None
        if patch_path.is_file():
            patch_data = patch_path.read_bytes()
            patch_bytes = len(patch_data)
            patch_sha256 = hashlib.sha256(patch_data).hexdigest()
        has_patch = patch_bytes > 0
        result.has_patch = has_patch
        result.patch_bytes = patch_bytes
        status = {
            "exit_code": None if executed is None else executed.returncode,
            "timed_out": timed_out,
            "patch": (
                "exported"
                if has_patch
                else "not_collected"
                if isinstance(exc, (CleanupTimeout, TimeoutError))
                else "harness_error"
            ),
            "patch_bytes": patch_bytes,
            "patch_sha256": patch_sha256,
            "termination_reason": reason.value,
            "error": error,
        }
        if isinstance(failure, dict):
            status["failure"] = failure
        atomic_write_json(output_dir / "dsh-run-status.json", status)
    finally:
        if runtime is not None:
            try:
                # Always attempt removal, even if evidence collection exhausted its budget.
                runtime.stop(timeout=config.experiment.cleanup_timeout_seconds)
            except Exception as exc:
                # A failed container removal must not erase the task result or
                # escape into the batch gather.
                message = f"{task.instance_id}: {type(exc).__name__}: {exc}"
                cleanup_errors.append(message)
                logger.warning("container cleanup failed for %s: %s", task.instance_id, exc)
        result.duration_seconds = result.duration_seconds or time.monotonic() - started
        if not result.finished_at:
            result.finished_at = utc_now().isoformat()
        result.started_at = result.started_at or started_at
        transcript_path = output_dir / "transcript.jsonl"
        if result.transcript is None and transcript_path.is_file():
            result.transcript = str(transcript_path)
        approvals = lineage.get("auto_plan_approvals") if isinstance(lineage, dict) else None
        if type(approvals) is int and approvals >= 0:
            result.auto_plan_approvals = approvals
        atomic_write_json(
            output_dir / "result.json",
            build_task_result(
                result,
                derive_session_topology((), session_id),
                error,
                task_position=task_position,
            ).to_dict(),
        )
    return result


def _index_conflicts(results: list[AgentRunResult], output_dir: Path) -> dict[str, str]:
    """Find task result files whose status contradicts the worker result behind the summary.

    The run summary is built from the worker results and the task index from the
    ``result.json`` files. A file that is valid JSON but describes another
    outcome would make the summary and the index disagree.
    """

    conflicts = {}
    for result in results:
        path = output_dir / "tasks" / result.instance_id / "result.json"
        saved = json.loads(path.read_bytes())
        reason = result.termination_reason.value if result.termination_reason else None
        recorded = (
            saved.get("outcome"),
            saved.get("termination_reason"),
            saved.get("has_patch"),
            saved.get("patch_bytes"),
        )
        expected = (result.outcome.value, reason, result.has_patch, result.patch_bytes)
        if recorded != expected:
            conflicts[result.instance_id] = f"result.json records {recorded}, worker returned {expected}"
    return conflicts


async def run_swebench_container_tasks(context, api_base_url: str, results: list[AgentRunResult]) -> None:
    """Plan images, run each task in its own container, and retain results."""

    config = context.config
    # A random ownership ID per batch: two CI jobs can share one Docker engine
    # while using the same result directory path on separate filesystems, so a
    # path-derived ID would make one job's cleanup sweep remove the other's
    # containers.
    run_id = uuid.uuid4().hex
    stop_event = threading.Event()
    plans = await asyncio.to_thread(
        plan_images,
        context.tasks,
        arch=config.agent.container.arch,
    )
    ensure = asyncio.create_task(asyncio.to_thread(_ensure_plans, context, plans, stop_event))
    try:
        plans = await asyncio.shield(ensure)
    except asyncio.CancelledError:
        # Stop starting new pulls and terminate the Docker client that is
        # already waiting, then keep this coroutine alive until the thread has
        # released its temporary Docker config before propagating cancellation.
        stop_event.set()
        while not ensure.done():
            try:
                await asyncio.shield(ensure)
            except asyncio.CancelledError:
                pass
        if not ensure.cancelled():
            ensure.exception()
        raise
    atomic_write_json(
        context.output_dir / "evidence" / "swebench-images.json",
        {
            "run_id": run_id,
            "requested_arch": config.agent.container.arch,
            "plans": [
                {
                    "instance_id": plan.task.instance_id,
                    "image": plan.image,
                    "requested_arch": plan.requested_arch,
                    "arch": plan.arch,
                    "platform": plan.platform,
                    "emulated": plan.emulated,
                    "available": plan.available,
                    "reason": plan.reason,
                }
                for plan in plans
            ],
        },
    )
    start_lock = threading.Lock()
    cleanup_errors: list[str] = []
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=config.experiment.max_concurrency)
    futures: list[concurrent.futures.Future[AgentRunResult]] = []
    worker_errors: dict[str, str] = {}

    def finish_workers() -> None:
        # Interrupt active containers before joining their workers. The start
        # lock and stop flag prevent a new container appearing after the sweep.
        try:
            with start_lock:
                cleanup_errors.extend(cleanup_run(run_id) or [])
        except Exception as exc:
            cleanup_errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

        # A worker may still report a failed removal or write result.json while
        # the sweep runs. Only snapshot cleanup and results after all have exited.
        for position, task in enumerate(context.tasks):
            if position >= len(futures):
                worker_errors[task.instance_id] = "worker was not submitted"
                continue
            future = futures[position]
            if future.cancelled():
                worker_errors[task.instance_id] = "worker was cancelled"
                continue
            try:
                result = future.result()
                path = context.output_dir / "tasks" / task.instance_id / "result.json"
                saved = json.loads(path.read_bytes())
                if (
                    result.instance_id != task.instance_id
                    or saved.get("instance_id") != task.instance_id
                    or saved.get("session_id") != result.session_id
                    or saved.get("task_position") != position
                ):
                    raise ValueError("task result does not match the scheduled instance and session")
            except Exception as exc:
                worker_errors[task.instance_id] = f"{type(exc).__name__}: {exc}"
            else:
                results.append(result)
        for instance_id, conflict in _index_conflicts(results, context.output_dir).items():
            worker_errors[instance_id] = conflict
        for cleanup_error in cleanup_errors:
            logger.warning("container cleanup failed: %s", cleanup_error)
        atomic_write_json(
            context.output_dir / "evidence" / "swebench-cleanup.json",
            {"run_id": run_id, "errors": cleanup_errors, "worker_errors": worker_errors},
        )

    try:
        for position, (task, plan) in enumerate(zip(context.tasks, plans, strict=True)):
            futures.append(
                executor.submit(
                    _run_task,
                    context,
                    task,
                    plan,
                    position,
                    api_base_url,
                    run_id=run_id,
                    stop_event=stop_event,
                    start_lock=start_lock,
                    cleanup_errors=cleanup_errors,
                )
            )
        await asyncio.gather(*(asyncio.wrap_future(future) for future in futures), return_exceptions=True)
    finally:
        stop_event.set()
        # Cancellation can arrive during cleanup itself. Keep the proxy and
        # run finalizer alive until the last worker has finished writing.
        finishing = asyncio.create_task(asyncio.to_thread(finish_workers))
        cancelled = False
        while not finishing.done():
            try:
                await asyncio.shield(finishing)
            except asyncio.CancelledError:
                cancelled = True
        finishing.result()
        if cancelled:
            raise asyncio.CancelledError

    if worker_errors:
        details = "; ".join(f"{task_id}: {error}" for task_id, error in worker_errors.items())
        raise RuntimeError(f"Incomplete SWE-bench container run: {details}")
