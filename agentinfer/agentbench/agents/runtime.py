# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Declare the agent runtime contract shared by every benchmark agent runtime.

The harness dispatches profile lookup, preflight, endpoint requirement, and
execution through this interface. Concrete runtimes keep their own policy
fields (e.g. Claude's ``tool_policy``) on the concrete profile type; only shared
profile fields and capabilities are declared here.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..benchkit.benchmark import Task

if TYPE_CHECKING:
    from .contracts import AgentPreflightReport, AgentRunRequest, AgentRunResult


@runtime_checkable
class AgentProfile(Protocol):
    """Common read-side contract every runtime profile exposes to the harness."""

    name: str
    build_prompt: Callable[[Task], str]
    supports_subagent_limits: bool


@runtime_checkable
class AgentRuntime(Protocol):
    """Contract every benchmark agent runtime implements.

    The harness resolves a runtime by ``agent_type`` and delegates profile
    lookup, preflight, the required model endpoint, and task execution to it.
    Runtime-specific knobs (``tmux_startup_seconds`` etc.) live on the
    concrete runtime or its profile, not on this interface.
    """

    agent_type: str
    required_endpoint: str
    supports_api_key_env: bool
    usage_observer_class: type

    def get_profile(self, name: str) -> AgentProfile: ...

    async def preflight(
        self, executable: Path, *, sandbox_command: tuple[str, ...] = ()
    ) -> "AgentPreflightReport | None":
        """Check the runtime and run any requested sandbox probe or reject it."""
        ...

    async def run(self, request: "AgentRunRequest") -> "AgentRunResult": ...
