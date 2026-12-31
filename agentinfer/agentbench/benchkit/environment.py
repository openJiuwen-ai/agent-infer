# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Task-owned workspace, agent budget and evidence lifecycle."""

from __future__ import annotations

import asyncio
import math
import re
import shutil
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..agents import AgentRunOutcome, AgentRunRequest, AgentRunResult, TerminationReason
from ..agents.instructions import profile_instruction
from .benchmark import Task
from .common import atomic_write_json
from .plugin import BenchmarkPlugin, EnvironmentSpec, OutputSpec, TaskInstruction

if TYPE_CHECKING:
    from .config import AgentBenchConfig
    from .workspace import WorkspaceProcessOwner


@dataclass(frozen=True)
class TaskPlan:
    task: Task
    spec: EnvironmentSpec
    output: OutputSpec
    instruction: TaskInstruction | None


def plan_task(plugin: BenchmarkPlugin, task: Task, config: AgentBenchConfig) -> TaskPlan:
    spec = plugin.get_environment(task, config)
    if spec.kind not in plugin.manifest.environments:
        raise ValueError(f"Undeclared task environment: {spec.kind}")
    output = plugin.get_output_spec(task)
    if config.agent.sandbox == "container":
        if (
            spec.kind != "swebench_container"
            or not spec.image
            or not re.fullmatch(r"[a-z0-9][a-zA-Z0-9.:_/@-]*", spec.image)
        ):
            raise ValueError("A trusted container image reference is required")
    elif spec.kind == "swebench_container":
        raise ValueError("Instance images require agent.sandbox=container")
    if plugin.standard:
        if spec.kind in {"git", "swebench_container"}:
            from .workspace import validate_repo_name

            repo, commit = task.metadata.get("repo"), task.metadata.get("base_commit")
            if not isinstance(repo, str) or not isinstance(commit, str) or not commit.isalnum():
                raise ValueError("Git tasks need metadata.repo and metadata.base_commit")
            task = replace(task, repo=validate_repo_name(repo), base_commit=commit)
        if (
            output.type == "patch"
            and spec.kind not in {"git", "swebench_container"}
            and not plugin.manifest.environment_adapter
        ):
            raise ValueError("Patch collection requires a Git workspace")
        if output.type == "trial" and not plugin.manifest.environment_adapter:
            raise ValueError("Trial collection requires a dedicated environment")
        instruction = plugin.build_instruction(task, output)
        if not instruction.text.strip():
            raise ValueError("Empty task instruction")
    else:
        # Preserve the existing agent profile or official callback's complete prompt.
        instruction = None
    return TaskPlan(task, spec, output, instruction)


def build_prompt(plan: TaskPlan, agent, session: str) -> str | None:
    if plan.instruction is None:
        return None
    text = plan.instruction.text
    if plan.instruction.verbatim:
        return text
    if plan.output.type == "files":
        text += "\nWrite the following files relative to the task workspace:\n"
        text += "\n".join(f"- {plan.output.directory}/{name}" for name in plan.output.required)
    elif plan.output.type == "patch":
        text += "\nEdit the checked-out repository directly. The harness collects the Git diff."
    text += "\nStay in the task workspace. Work autonomously and stop when finished."
    return text + profile_instruction(agent, session)


@dataclass
class TaskContext:
    config: AgentBenchConfig
    plan: TaskPlan
    workspace: Path
    output_dir: Path
    proxy: str
    session_id: str
    deadline: float
    dispatch: Callable[[AgentRunRequest], Awaitable[AgentRunResult]]
    calls: int = 0

    async def run_agent(self, prompt: str | None = None) -> AgentRunResult:
        """A callback may retry, but cannot replace the task identity, proxy or deadline."""
        agent, experiment = self.config.agent, self.config.experiment
        task = self.plan.task
        if self.plan.instruction is not None:
            task = replace(task, metadata={})
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError
        directory = self.output_dir if not self.calls else self.output_dir / f"retry-{self.calls}"
        directory.mkdir(parents=True, exist_ok=True)
        self.calls += 1
        request = AgentRunRequest(
            agent.type,
            task,
            agent.profile,
            agent.executable,
            self.config.backend.model,
            self.proxy,
            self.workspace,
            directory,
            self.session_id,
            math.ceil(remaining),
            experiment.patch_flush_seconds,
            experiment.prompt_delivery_timeout_seconds,
            agent.tmux_startup_seconds,
            agent.terminal_capture_interval_seconds,
            context_window=agent.context_window,
            max_tokens=agent.max_tokens,
            cleanup_timeout_seconds=experiment.cleanup_timeout_seconds,
            max_subagents=agent.max_subagents,
            max_concurrent_subagents=agent.max_concurrent_subagents,
            prompt_override=prompt if prompt is not None else build_prompt(self.plan, agent, self.session_id),
            collect_patch=self.plan.output.type == "patch",
        )
        return await self.dispatch(request)


def _copy_inputs(root: Path, source: Path | None, workspace: Path) -> None:
    if source is None:
        workspace.mkdir(parents=True)
        return
    if source.is_symlink():
        raise ValueError(f"Invalid task input symlink: {source}")
    source = source.resolve()
    if not source.is_dir() or source == root or not source.is_relative_to(root) or workspace.is_relative_to(source):
        raise ValueError(f"Invalid task input directory: {source}")
    for item in source.rglob("*"):
        if item.is_symlink() or not (item.is_dir() or item.is_file()):
            raise ValueError(f"Expected regular task input: {item}")
    shutil.copytree(source, workspace)


def _collect_files(context: TaskContext) -> list[str]:
    spec = context.plan.output
    missing = []
    for name in spec.required:
        source = context.workspace / spec.directory / name
        if (
            source.resolve() != source
            or not source.is_file()
            or not source.stat().st_size
            or source.stat().st_nlink != 1
        ):
            missing.append(name)
            continue
        target = context.output_dir / "output" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return missing


async def _file_operation(function, *args):
    # Cancellation must not leave a worker copying files into a removed workspace.
    worker = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        await asyncio.gather(worker, return_exceptions=True)
        raise


class Environment:
    """Local file and Git environments. Special runtimes may own the complete batch."""

    image_preparation = False
    delegated = False

    async def preflight(self, config, check_agent):
        return await check_agent(config.agent.type, config.agent.executable)

    async def prepare_resources(
        self, plans: tuple[TaskPlan, ...], cache: Path, owner: WorkspaceProcessOwner, ensure_cache
    ):
        seen = set()
        for plan in plans:
            key = (plan.task.repo, plan.task.base_commit)
            if plan.spec.kind == "git" and key not in seen:
                await asyncio.to_thread(ensure_cache, plan.task, cache, owner)
                seen.add(key)

    async def setup(self, context: TaskContext, cache, owner, prepare_workspace):
        if context.plan.spec.kind == "git":
            if context.plan.instruction is None:
                await asyncio.to_thread(prepare_workspace, context.plan.task, cache, context.workspace, owner)
            else:
                # Bound this task's Git subprocesses independently of sibling tasks.
                from .workspace import WorkspaceProcessOwner

                local = WorkspaceProcessOwner(context.deadline)
                worker = asyncio.create_task(
                    asyncio.to_thread(prepare_workspace, context.plan.task, cache, context.workspace, local)
                )
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    local.terminate_all()
                    await asyncio.gather(worker, return_exceptions=True)
                    raise
        elif context.plan.spec.kind == "file_workspace":
            root = context.config.benchmark.index_path.parent.resolve()
            await _file_operation(_copy_inputs, root, context.plan.spec.input_dir, context.workspace)
        else:
            raise ValueError(f"Unsupported workspace: {context.plan.spec.kind}")

    async def collect(self, context: TaskContext, result: AgentRunResult) -> list[str]:
        if context.plan.output.type == "files":
            return await _file_operation(_collect_files, context)
        return [] if (context.output_dir / "model.patch").is_file() else ["model.patch"]

    async def cleanup(self, context: TaskContext):
        if context.workspace.is_symlink():
            context.workspace.unlink()
        elif context.workspace.exists():
            await _file_operation(shutil.rmtree, context.workspace)


async def run_standard_task(
    plugin: BenchmarkPlugin,
    environment: Environment,
    context: TaskContext,
    cache,
    owner,
    prepare_workspace,
    with_correctness: bool,
) -> AgentRunResult:
    """Collect and optionally verify before releasing even a partially prepared environment."""
    from .plugin_evaluation import evaluate_inline

    async def execute():
        await environment.setup(context, cache, owner, prepare_workspace)
        result = await plugin.execute(context.plan.task, context)
        if result.session_id != context.session_id or result.instance_id != context.plan.task.instance_id:
            raise ValueError("Agent returned a different task or session")
        missing = await environment.collect(context, result)
        atomic_write_json(
            context.output_dir / "delivery.json",
            {
                "agent_outcome": result.outcome.value,
                "valid": not missing,
                "missing": missing,
                "attempts": context.calls,
            },
        )
        if missing and result.outcome == AgentRunOutcome.COMPLETED:
            result = replace(
                result, outcome=AgentRunOutcome.FAILED, termination_reason=TerminationReason.MISSING_DELIVERABLE
            )
        if with_correctness:
            await evaluate_inline(plugin, context, result)
        return result

    try:
        return await asyncio.wait_for(execute(), max(0, context.deadline - time.monotonic()))
    finally:
        await environment.cleanup(context)
