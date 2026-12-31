# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run Workspace-Bench cases in isolated directories on the Linux host."""

import asyncio
import json
import logging
import os
import shutil
import signal
import sys
import time
from filecmp import cmp
from pathlib import Path

from ...agents.contracts import AgentPreflightReport, AgentRunOutcome, AgentRunResult, TerminationReason
from ...agents.registry import get_runtime
from ..benchmark import Task, load_tasks
from ..common import atomic_write_json, utc_now
from ..config import AgentBenchConfig
from . import FILES_REVISION, REVISION, TASK_REVISION
from .worker import missing_deliverables

WORKER = "agentinfer.agentbench.benchkit.workspacebench.worker"
logger = logging.getLogger(__name__)


def preflight(config: AgentBenchConfig) -> AgentPreflightReport:
    from .office_runtime import prepare_office_python
    from .prepare import evaluation_path
    from .worker import probe

    agent = config.agent
    profiles = {"jiuwenswarm": {"agent.code.normal"}, "dsh": {"single", "plan-subagent"}}
    if sys.platform != "linux" or agent.profile not in profiles.get(agent.type, set()):
        raise ValueError("Workspace-Bench requires Linux and JiuwenSwarm agent.code.normal or DSH single/plan-subagent")
    executable = shutil.which(agent.executable)
    if executable is None:
        raise FileNotFoundError(f"{agent.type} executable not found: {agent.executable}")
    executable_path = Path(executable).absolute()
    evaluation = evaluation_path(config.benchmark.index_path.parent / "upstream")
    if not (evaluation / "src" / "agent_runner.py").is_file():
        raise FileNotFoundError(f"Workspace-Bench task runner missing from {evaluation}")
    office_python, packages = prepare_office_python(config.benchmark.workspacebench_python_packages)
    installation: dict[str, object] = {}
    capabilities: dict[str, object] = {}
    if agent.type == "dsh":
        report = asyncio.run(
            get_runtime(agent.type).preflight(
                executable_path,
                sandbox_command=(str(office_python / "bin/python"), str(office_python / "probe.py"), "."),
            )
        )
        if report is None or report.capabilities.get("sandbox") != "full":
            raise RuntimeError("Workspace-Bench requires the DSH workspace-write sandbox")
        versions = report.versions
        capabilities.update(report.capabilities)
        installation.update(report.installation)
    else:
        versions = probe(executable_path)
    return AgentPreflightReport(
        agent.type,
        str(executable_path),
        versions,
        {**capabilities, "profile": agent.profile, "execution_environment": "host"},
        {
            **installation,
            "evaluation_checkout": str(evaluation),
            "evaluation_revision": REVISION,
            "office_python": str(office_python),
            "office_python_packages": packages,
        },
    )


def select_tasks(config: AgentBenchConfig, result_dir: Path) -> tuple[Task, ...]:
    index = config.benchmark.index_path
    provenance = json.loads((index.parent / "manifest.json").read_text())
    for key, value in {
        "benchmark": "workspacebench",
        "evaluation_revision": REVISION,
        "task_revision": TASK_REVISION,
        "workspace_revision": FILES_REVISION,
    }.items():
        if provenance.get(key) != value:
            raise ValueError(f"Incompatible Workspace-Bench manifest: {key}")
    tasks = load_tasks(
        index,
        config.benchmark.selection_path,
        config.experiment.task_num,
        workspacebench=True,
        benchmark="workspacebench",
    )
    evidence = json.loads((result_dir / "evidence" / f"{config.agent.type}-runtime.json").read_text())
    planned = []
    for task in tasks:
        assert task.metadata_path and task.standard_path
        meta = json.loads(task.metadata_path.read_text())
        lang, number = meta["language"], int(meta["absolute_id"])
        if task.instance_id != f"wsb-{lang}-{number:04d}" or not task.standard_path.is_dir():
            raise ValueError(f"Inconsistent prepared Workspace-Bench case {task.instance_id}")
        planned.append(
            {
                "instance_id": task.instance_id,
                "language": lang,
                "metadata_path": str(task.metadata_path.resolve()),
                "absolute_id": number,
            }
        )
    atomic_write_json(
        result_dir / "workspacebench.json",
        {
            "source": provenance,
            "agent": config.agent.type,
            "profile": config.agent.profile,
            "execution_environment": "host",
            "evaluation_checkout": evidence["installation"]["evaluation_checkout"],
            "tasks": planned,
        },
    )
    return tuple(tasks)


def _spreadsheet_paths(task: Task, metadata: dict) -> list[str]:
    """Locate original task workbooks already present in the role workspace."""
    if not any(Path(name.strip()).suffix.lower() == ".docx" for name in metadata["output_files"]):
        return []
    assert task.metadata_path and task.standard_path
    task_dir = task.metadata_path.parent.resolve()
    standard = task.standard_path.resolve()
    originals: dict[str, list[Path]] = {}
    for item in metadata.get("data_manifest", []):
        source = (task_dir / item["stored_relpath"]).resolve()
        name = Path(item.get("filename") or source.name).name
        if Path(name).suffix.lower() == ".xlsx" and source.is_relative_to(task_dir) and source.is_file():
            originals.setdefault(name, []).append(source)
    if not originals:
        return []
    return sorted(
        path.relative_to(standard).as_posix()
        for path in standard.rglob("*")
        if path.name in originals
        and path.resolve().is_relative_to(standard)
        and path.is_file()
        and any(cmp(path, source, shallow=False) for source in originals[path.name])
    )


def _read_worker_report(path: Path, agent_type: str) -> tuple[TerminationReason | None, int]:
    execution = json.loads(path.read_text(encoding="utf-8"))
    status = execution["runnerStatus"]
    reason = None
    if status != "ok":
        try:
            reason = TerminationReason(execution.get("errorMessage"))
        except ValueError:
            reason = TerminationReason.TIMEOUT if status == "timeout" else TerminationReason.HARNESS_ERROR
    approvals = 0
    if agent_type == "dsh":
        try:
            approvals = int(execution["trace"]["raw"]["runner"]["autoPlanApprovals"])
        except (KeyError, TypeError, ValueError, OverflowError):
            # Failed tasks can have a partial trace. A successful task must have a complete report.
            if reason is None:
                raise
    return reason, approvals


async def run_case(config: AgentBenchConfig, task: Task, proxy: str, output: Path, session: str) -> AgentRunResult:
    assert task.metadata_path and task.standard_path
    meta = json.loads(task.metadata_path.read_text())
    atomic_write_json(output / "metadata.json", {**meta, "__metadata_path": "/inputs/metadata.json"})
    case = output / "official"
    case.mkdir()
    agent = config.agent
    run_dir = output.parents[1]
    manifest = json.loads((run_dir / "workspacebench.json").read_text())
    evidence = json.loads((run_dir / "evidence" / f"{agent.type}-runtime.json").read_text())
    # Send the instruction, output contract, and source workbooks visible in the task workspace.
    public = {key: meta[key] for key in ("task", "language", "file_system", "output_files")}
    public["id"] = str(meta["absolute_id"])
    payload = {
        "agent": {**agent.model_dump(mode="json"), "executable": evidence["executable"]},
        "task": public,
        "model": config.backend.model,
        "proxy": proxy,
        "session_id": session,
        "timeout": config.experiment.task_timeout_seconds,
        "cleanup_timeout": config.experiment.cleanup_timeout_seconds,
        "prompt_timeout": config.experiment.prompt_delivery_timeout_seconds,
        "sandbox_python": evidence["installation"]["office_python"],
        "office_python_packages": evidence["installation"]["office_python_packages"],
        "input_spreadsheets": await asyncio.to_thread(_spreadsheet_paths, task, meta),
    }
    command = [
        sys.executable,
        "-m",
        WORKER,
        manifest["evaluation_checkout"],
        str(case.resolve()),
        str(task.standard_path.resolve()),
    ]
    environment = {
        key: value
        for key, value in os.environ.items()
        if key in {"PATH", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "PYTHONPATH"}
    }
    if agent.type == "dsh":
        environment["PATH"] = os.pathsep.join([str(Path(payload["sandbox_python"]) / "bin"), os.environ["PATH"]])
    artifact = case / public["id"]
    started_at, started = utc_now().isoformat(), time.monotonic()
    timed_out = False
    with (output / "worker.log").open("wb") as log:
        proc = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.PIPE, stdout=log, stderr=log, env=environment, start_new_session=True
        )
        try:
            await asyncio.wait_for(
                proc.communicate(json.dumps(payload).encode()),
                config.experiment.task_timeout_seconds + config.experiment.cleanup_timeout_seconds,
            )
        except asyncio.TimeoutError:
            timed_out = True
        finally:
            if proc.returncode is None:
                await _stop_host_worker(proc, config.experiment.cleanup_timeout_seconds)
            workdir = artifact / "workdir"
            if workdir.is_dir() and not workdir.is_symlink():
                await asyncio.to_thread(shutil.rmtree, workdir)
        if proc.returncode and not timed_out:
            log.write(f"\nWorkspace-Bench worker exited {proc.returncode}\n".encode())
            logger.warning(
                "Workspace-Bench worker for %s exited %s. See %s", task.instance_id, proc.returncode, log.name
            )
    reason = None
    if timed_out:
        reason = TerminationReason.TIMEOUT
    elif proc.returncode:
        reason = TerminationReason.HARNESS_ERROR

    # A worker can write its report before timing out or failing during cleanup.
    report_path = artifact / "agent.json"
    approvals = 0
    if reason is None or report_path.is_file():
        try:
            report_reason, approvals = _read_worker_report(report_path, agent.type)
            reason = reason or report_reason
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            logger.warning("Cannot read Workspace-Bench worker report %s: %s", report_path, exc)
            reason = reason or TerminationReason.HARNESS_ERROR
    if reason is None and (missing := missing_deliverables(artifact / "output", meta["output_files"])):
        logger.warning(
            "Workspace-Bench task %s is missing valid deliverables: %s", task.instance_id, ", ".join(missing)
        )
        reason = TerminationReason.MISSING_DELIVERABLE
    return AgentRunResult(
        agent.type,
        agent.profile,
        outcome=AgentRunOutcome.FAILED if reason else AgentRunOutcome.COMPLETED,
        auto_plan_approvals=approvals,
        termination_reason=reason,
        instance_id=task.instance_id,
        session_id=session,
        started_at=started_at,
        finished_at=utc_now().isoformat(),
        duration_seconds=time.monotonic() - started,
    )


async def _stop_host_worker(process: asyncio.subprocess.Process, grace_seconds: float) -> None:
    """Interrupt the worker and reap descendants, including agent-owned process groups."""
    import psutil

    try:
        children = psutil.Process(process.pid).children(recursive=True)
        os.killpg(process.pid, signal.SIGINT)
    except (ProcessLookupError, psutil.NoSuchProcess):
        await process.wait()
        return
    try:
        await asyncio.wait_for(process.wait(), grace_seconds)
    except asyncio.TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()
    finally:
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
