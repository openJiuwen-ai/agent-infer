# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run SWE-bench tasks inside disposable official instance containers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import hashlib
import json
import logging
import threading
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from ...agents.contracts import AgentRunOutcome, AgentRunResult, TerminationReason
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
    ContainerRuntime,
    ContainerSpec,
    ContainerTimeout,
    cleanup_run,
    container_name,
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


def _run_id(output_dir: Path) -> str:
    """Return a stable ownership ID unique to one resolved result directory."""

    return hashlib.sha256(str(output_dir.resolve()).encode()).hexdigest()[:12]


def _ensure_plans(context, plans: list[SwebenchImagePlan]) -> list[SwebenchImagePlan]:
    """Prepare every image, downgrading one task's failure to unavailable."""

    container = context.config.agent.container
    node_arch = _node_arch(context)
    resolved = []
    for plan in plans:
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


def _session_events(artifact_dir: Path, stdout: str, *, allow_partial: bool = True) -> list[dict]:
    """Prefer the durable root session log copied from the container."""

    home = _copied_home(artifact_dir)
    if home is not None:
        try:
            logs = find_session_logs(home)
        except (OSError, ValueError):
            logs = []
        parsed = []
        for path in logs:
            try:
                parsed.append(load_session_log(path, allow_partial=allow_partial))
            except (OSError, ValueError):
                continue
        root_id = _stdout_root_session(stdout)
        for events in parsed:
            if root_id is not None and events and events[0].get("id") == root_id:
                return list(events)
        for events in parsed:
            if session_is_root(events):
                return list(events)
        if parsed:
            return list(parsed[0])
    return _parse_events(stdout)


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


def _classify_execution(
    executed,
    lineage: dict | None,
    profile,
    artifact_dir: Path,
) -> tuple[TerminationReason | None, dict | None]:
    """Classify a finished DSH process, preferring its bridge lineage."""

    events = _session_events(
        artifact_dir,
        executed.stdout,
        allow_partial=executed.returncode != 0,
    )
    reason = _classify_exit(executed.returncode, executed.stderr.encode(), events)
    if lineage is None:
        return reason, None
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
        if not children or lineage.get("auto_plan_approvals") == 0:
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
    run_id: str | None = None,
    stop_event: threading.Event | None = None,
    start_lock: threading.Lock | None = None,
):
    """Blocking single-task execution; called from a worker thread."""

    from ..artifacts import build_task_result
    from ..metrics.request import derive_session_topology
    from ..runner import _exception_evidence, _failed_result, _task_path

    config = context.config
    run_id = run_id or _run_id(context.output_dir)
    stop_event = stop_event or threading.Event()
    start_lock = start_lock or threading.Lock()
    output_dir = _task_path(context.output_dir / "tasks", task.instance_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    session_id = str(uuid.uuid4())
    started = time.monotonic()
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
        ensure_image(
            plan,
            mirrors=list(config.agent.container.registry.mirrors),
            username_env=config.agent.container.registry.username_env,
            password_env=config.agent.container.registry.password_env,
        )
        spec = ContainerSpec(
            image=plan.image,
            platform=plan.platform,
            network=config.agent.container.network,
            workdir=config.agent.container.workdir,
            labels={"agentbench.task": task.instance_id, "agentbench.arch": plan.arch},
        )
        with start_lock:
            if stop_event.is_set():
                raise RuntimeError("run cancelled before container start")
            runtime = ContainerRuntime.start(
                spec,
                name=container_name(run_id, task.instance_id),
                run_id=run_id,
                timeout=config.agent.container.startup_timeout_seconds,
            )
        if stop_event.is_set():
            raise RuntimeError("run cancelled after container start")
        base_commit = patch.head(runtime, workdir=config.agent.container.workdir)
        setup = dsh.setup(
            runtime,
            node_executable=config.agent.container.node_executable,
            dsh_package=config.agent.container.dsh_package,
        )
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
        )
        try:
            executed = dsh.run(
                runtime,
                artifact_dir=output_dir,
                profile=profile,
                session_id=session_id,
                timeout=config.experiment.task_timeout_seconds,
                workdir=config.agent.container.workdir,
            )
        except ContainerTimeout:
            # The container is still alive here. Capture the work done so far
            # before the finally block removes it, matching the local DSH
            # runner's timeout behavior.
            timed_out = True
        collected = patch.capture(runtime, base=base_commit, workdir=config.agent.container.workdir)
        (output_dir / "model.patch").write_bytes(collected.data)
        lineage = dsh.read_lineage(output_dir)
        if timed_out:
            reason = TerminationReason.TIMEOUT
            failure = None
        else:
            reason, failure = _classify_execution(executed, lineage, profile, output_dir)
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
        status = {
            "exit_code": None if timed_out or executed is None else executed.returncode,
            "timed_out": timed_out,
            "patch": "exported" if not collected.empty else "no_changes",
            "termination_reason": None if reason is None else reason.value,
        }
        if failure is not None:
            status["failure"] = failure
        atomic_write_json(output_dir / "dsh-run-status.json", status)
        atomic_write_json(
            output_dir / "container.json",
            {
                "image": plan.image,
                "requested_arch": plan.requested_arch,
                "arch": plan.arch,
                "platform": plan.platform,
                "emulated": plan.emulated,
                "image_reason": plan.reason,
                "workdir": config.agent.container.workdir,
                "network": config.agent.container.network,
                "base_commit": base_commit,
                "dsh": asdict(setup),
                "exit_code": status["exit_code"],
                "timed_out": timed_out,
                "patch": {
                    "bytes": collected.bytes,
                    "sha256": collected.sha256,
                    "files": list(collected.files),
                },
                "inspect": runtime.inspect(),
            },
        )
    except Exception as exc:
        error = _exception_evidence(exc)
        lineage = lineage or dsh.read_lineage(output_dir)
        failure = lineage.get("failure") if isinstance(lineage, dict) else None
        if timed_out:
            reason = TerminationReason.TIMEOUT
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
        status = {
            "patch": "harness_error",
            "termination_reason": reason.value,
            "error": error,
        }
        if isinstance(failure, dict):
            status["failure"] = failure
        atomic_write_json(output_dir / "dsh-run-status.json", status)
    finally:
        if runtime is not None:
            runtime.stop()
        result.duration_seconds = result.duration_seconds or time.monotonic() - started
        if not result.finished_at:
            result.finished_at = utc_now().isoformat()
        result.started_at = result.started_at or started_at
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


async def run_swebench_container_tasks(context, api_base_url: str, results: list[AgentRunResult]) -> None:
    """Plan images, run each task in its own container, and retain results."""

    config = context.config
    run_id = _run_id(context.output_dir)
    plans = await asyncio.to_thread(
        plan_images,
        context.tasks,
        arch=config.agent.container.arch,
        inspect=False,
    )
    plans = await asyncio.to_thread(_ensure_plans, context, plans)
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
    stop_event = threading.Event()
    start_lock = threading.Lock()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=config.experiment.max_concurrency)
    futures = [
        executor.submit(
            functools.partial(
                _run_task,
                context,
                task,
                plan,
                position,
                api_base_url,
                run_id=run_id,
                stop_event=stop_event,
                start_lock=start_lock,
            )
        )
        for position, (task, plan) in enumerate(zip(context.tasks, plans, strict=True))
    ]
    try:
        await asyncio.gather(*(asyncio.wrap_future(future) for future in futures))
    finally:
        stop_event.set()

        def cleanup() -> list[str]:
            with start_lock:
                return cleanup_run(run_id)

        with contextlib.suppress(Exception, asyncio.CancelledError):
            for cleanup_error in await asyncio.to_thread(cleanup):
                logger.warning("container cleanup failed: %s", cleanup_error)
        # Wait for worker threads so no result.json is written after finalization.
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await asyncio.to_thread(concurrent.futures.wait, futures)
        executor.shutdown(wait=False)
        for future in futures:
            if future.done() and not future.cancelled() and future.exception() is None:
                results.append(future.result())
