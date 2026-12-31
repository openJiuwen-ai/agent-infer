# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Map configured DSH profile names to benchmark prompts.

'get_profile' is the runtime entry point. This module owns DSH prompt policy;
it does not launch DSH or manage its state.
"""

from collections.abc import Callable
from dataclasses import dataclass

from ...benchkit.benchmark import IMPLEMENTATION_CONSTRAINTS, Task, task_context

REQUIRED_ENDPOINT = "/v1/chat/completions"


@dataclass(frozen=True)
class DshProfile:
    """Bundle one runnable DSH headless profile and its enforced policy.

    ``enforce_plan_mode`` configures the task-local AgentBench bridge plugin
    that forces DSH plan mode on and auto-approves the exit_plan_mode review
    (headless has no UI transport, so the review has no human answerer).
    """

    name: str
    build_prompt: Callable[[Task], str]
    permission_mode: str
    policy_patch: str
    enforce_plan_mode: bool = False
    supports_subagent_limits: bool = False


_PERMISSION_MODE = "workspace-write"

_DISABLED_ORCHESTRATION_POLICY = """\
- id: tool-subagent-fork
  disabled: true
- id: tool-subagent-control
  disabled: true
- id: tool-subagent-list-agents
  disabled: true
- id: tool-workflow
  disabled: true
- id: workflow-ptc
  disabled: true
- id: tool-goal
  disabled: true
- id: goal-round-driver
  disabled: true
- id: command-goal
  disabled: true
- id: goal
  disabled: true
- id: tool-jobs
  disabled: true
- id: jobs
  disabled: true
- id: tool-bash
  config:
    enableRunInBackground: false
- id: tool-pwsh
  config:
    enableRunInBackground: false
"""

_SINGLE_POLICY_PATCH = (
    """\
- id: tool-subagent
  disabled: true
"""
    + _DISABLED_ORCHESTRATION_POLICY
)

_PLAN_SUBAGENT_POLICY_PATCH = (
    _DISABLED_ORCHESTRATION_POLICY
    + """\
- id: tool-subagent
  config:
    provider: spawn
    toolName: subagent
    maxDepth: 1
"""
)


def _single_prompt(task: Task) -> str:
    """Build the direct-execution prompt without DSH orchestration tools."""

    return f"""You are an AI coding agent. Solve this SWE-bench task.

{task_context(task)}
Work directly in the provided repository to implement the fix.

{IMPLEMENTATION_CONSTRAINTS}- Do not create subagents, goals, workflows, or background jobs; work directly.
- Do not ask the user questions or request approval; continue autonomously.
- When you are done, provide the final result and stop.
"""


def _plan_subagent_prompt(task: Task) -> str:
    """Build the prompt for lead planning with a focused DSH subagent."""

    return f"""You are the lead of a coding team solving this SWE-bench task.

{task_context(task)}
You must first analyze the task and formulate an implementation plan before investigating or implementing the fix.
During that planning phase:
- Your first tool call must be `subagent`; do not use todo_write or inspect files before delegating.
- Use the `subagent` tool at least once to delegate focused repository exploration.
- Each subagent is read-only: ask it to inspect code, trace the root cause, or identify tests; do not ask it to edit files.
- Ask subagents to search first, read at most 200 lines at a time, and return concise findings within the exploration budget.
- Wait for every subagent report, synthesize the evidence, and finalize the implementation plan before editing.
- Call `exit_plan_mode` with your completed plan before implementation. If a subagent is still running, end your turn
  to await its completion notice rather than polling with shell commands.

After planning, write the final patch yourself. Do not delegate implementation.

{IMPLEMENTATION_CONSTRAINTS}- Do not ask the user questions or request approval; continue autonomously.
- After implementation and verification, end the turn with a text-only final response.
  Summarize the changes and report the actual test results, including any required tests that failed or were not run.
  Make zero tool calls in this final response.
  Do not run shell commands or create summary files to signal completion.
"""


SINGLE_PROFILE = DshProfile(
    "single",
    _single_prompt,
    _PERMISSION_MODE,
    _SINGLE_POLICY_PATCH,
)
PLAN_SUBAGENT_PROFILE = DshProfile(
    "plan-subagent",
    _plan_subagent_prompt,
    _PERMISSION_MODE,
    _PLAN_SUBAGENT_POLICY_PATCH,
    enforce_plan_mode=True,
)

_BUILTIN = {
    SINGLE_PROFILE.name: SINGLE_PROFILE,
    PLAN_SUBAGENT_PROFILE.name: PLAN_SUBAGENT_PROFILE,
}


def get_profile(profile_name: str) -> DshProfile:
    """Return the DSH profile selected by agent.profile."""

    try:
        return _BUILTIN[profile_name]
    except KeyError:
        raise ValueError(f"Unknown DSH agent profile: {profile_name!r}") from None
