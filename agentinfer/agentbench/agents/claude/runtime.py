# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Claude Code agent runtime adapter for the benchmark harness."""

import shutil
import tempfile
from pathlib import Path

from ...benchkit.sandbox import task_cli_command
from ...request_proxy.observers import _AnthropicSSEUsageObserver
from ..preflight import check_executable_output
from ..runtime import AgentProfile
from .profiles import REQUIRED_ENDPOINT, get_profile
from .runner import run_claude


class ClaudeRuntime:
    """Agent runtime for Claude Code, dispatched through the registry."""

    agent_type = "claude"
    required_endpoint = REQUIRED_ENDPOINT
    supports_api_key_env = True
    usage_observer_class = _AnthropicSSEUsageObserver

    def get_profile(self, name: str) -> AgentProfile:
        return get_profile(name)

    async def preflight(self, executable: Path) -> None:
        await check_executable_output("tmux", ["-V"], label="tmux")
        await check_executable_output(str(executable), ["--version"], label="Agent")
        # bubblewrap is the Linux write-restricting sandbox backing Claude's
        # Bash sandbox; socat is its network-proxy component. The Bash sandbox
        # hard-fails at launch without either (failIfUnavailable).
        for tool in ("bwrap", "socat"):
            if shutil.which(tool) is None:
                raise RuntimeError(f"{tool} is required for Claude isolation but was not found on PATH")

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspaces/probe"
            state = Path(directory) / "tasks/probe/claude_state"
            workspace.mkdir(parents=True)
            state.mkdir(parents=True)
            # Exercise the same nested user/PID namespaces required by Claude's
            # native Bash sandbox. A CLI version probe alone cannot detect this.
            nested = task_cli_command(Path("bwrap"), workspace, state)
            await check_executable_output(
                nested[0],
                [
                    *nested[1:],
                    "--unshare-user",
                    "--unshare-pid",
                    "--ro-bind",
                    "/",
                    "/",
                    "--proc",
                    "/proc",
                    "--",
                    "/bin/true",
                ],
                label="Claude Bash sandbox (run as a non-root user with nested user namespaces enabled)",
            )
            command = task_cli_command(executable, workspace, state)
            await check_executable_output(command[0], [*command[1:], "--version"], label="Claude task sandbox")

    async def run(self, request):  # type: ignore[no-untyped-def]
        return await run_claude(request)
