# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run DSH inside a SWE-bench instance container.

The host DSH package and Node binary are copied into the container; the agent
then executes with ``/testbed`` as its workspace and the host Request Proxy as
its model endpoint.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from ...agents.dsh.bridge import AGENTBENCH_BRIDGE
from ...agents.dsh.instance import build_dsh_settings
from ...agents.dsh.profiles import DshProfile, get_profile
from ...agents.dsh.runtime import DSH_VERSION
from ..dataset import Task
from .container import ContainerRuntime, ContainerTimeout, ExecResult, remaining_timeout
from .transfer import stream_runtime

logger = logging.getLogger(__name__)

REMOTE_HOME = "/tmp/agentbench-dsh-home"
REMOTE_NODE_DIR = "/opt/agentbench-node/bin"
REMOTE_NODE = f"{REMOTE_NODE_DIR}/node"
REMOTE_PACKAGE = "/opt/agentbench-dsh"
REMOTE_BRIDGE = f"{REMOTE_HOME}/agentbench-bridge.mjs"
REMOTE_POLICY = f"{REMOTE_HOME}/agentbench.patch.yml"
REMOTE_LINEAGE = f"{REMOTE_HOME}/dsh-lineage.json"
REMOTE_PROMPT = f"{REMOTE_HOME}/prompt.txt"

_TITLE_PATCH = "- id: session-title-llm\n  disabled: true\n"

# GNU timeout exits 124 (or 137 after SIGKILL) when its deadline expires.
TIMEOUT_EXIT_CODE = 124
KILLED_EXIT_CODE = 137
# Extra time the in-container deadline needs to terminate DSH and its children.
KILL_GRACE_SECONDS = 10
_STDERR_BOUNDARY = "===agentbench-dsh-stderr==="


def _stop_dsh(runtime: ContainerRuntime) -> None:
    """Stop the process group created by GNU timeout after a host-side timeout.

    Fall back to matching the launched command if the group is unavailable.
    The bracketed pattern cannot match the cleanup shell's own command line.
    """

    for signal in ("TERM", "KILL"):
        try:
            runtime.exec(
                "pgid=$(cat /tmp/agentbench-dsh.pgid 2>/dev/null); "
                # dash's kill builtin rejects "--" before a negative process group ID.
                f'([ "$pgid" -gt 1 ] && kill -{signal} "-$pgid") 2>/dev/null || '
                f"pkill -{signal} -f '[d]sh --profile headless' || true",
                timeout=15,
            )
        except Exception as exc:  # the container may already be gone
            logger.warning("unable to stop DSH in %s: %s", runtime.name, exc)
            return
        time.sleep(1)


# The disposable container is the isolation boundary. DSH's confined bash
# backend requires bubblewrap or Landlock, which official images may not have,
# and headless mode has no approval channel for escalation. Running unconfined
# inside the container keeps shell tools usable without weakening host safety.
CONTAINER_PERMISSION_MODE = "danger-full-access"


@dataclass(frozen=True)
class DshSetup:
    node_version: str
    dsh_version: str


@dataclass(frozen=True)
class DshPackageLayout:
    """Directory to copy and the bin entry relative to it."""

    source: Path
    bin_relative: str


def resolve_package_layout(value: Path) -> DshPackageLayout:
    """Resolve what must be copied so hoisted DSH dependencies stay resolvable."""

    nested = value / "node_modules" / "@deepseek-ai" / "dsh"
    if (nested / "lib" / "bin.js").is_file():
        return DshPackageLayout(value, "node_modules/@deepseek-ai/dsh/lib/bin.js")
    if (value / "lib" / "bin.js").is_file():
        return DshPackageLayout(value, "lib/bin.js")
    raise ValueError(f"DSH package has no lib/bin.js: {value}")


def setup(
    runtime: ContainerRuntime,
    *,
    node_executable: Path,
    dsh_package: Path,
    copy_mib_per_second: int | None = None,
    deadline: float | None = None,
) -> DshSetup:
    """Copy Node and DSH into the container and verify both versions."""

    layout = resolve_package_layout(dsh_package)
    node = Path(node_executable).resolve()
    if not node.is_file():
        raise ValueError(f"Node executable is not a regular file: {node_executable}")
    targets = f"{REMOTE_NODE_DIR} {REMOTE_PACKAGE} {REMOTE_HOME} /usr/local/bin"
    npm_root = layout.bin_relative.startswith("node_modules/")
    if npm_root:
        targets += f" {REMOTE_PACKAGE}/node_modules"
    prepared = runtime.exec(f"mkdir -p {targets}", timeout=remaining_timeout(deadline, 30))
    if prepared.returncode != 0:
        raise RuntimeError(f"DSH setup failed: {prepared.stderr or prepared.stdout}")
    bin_path = f"{REMOTE_PACKAGE}/{layout.bin_relative}"
    # Never transfer the enclosing npm project's credentials or checkout.
    package = layout.source / "node_modules" if npm_root else layout.source
    destination = f"{REMOTE_PACKAGE}/node_modules" if npm_root else REMOTE_PACKAGE
    if copy_mib_per_second is not None:
        stream_runtime(
            runtime.name,
            [(node, REMOTE_NODE), (package, destination)],
            mib_per_second=copy_mib_per_second,
            deadline=deadline,
        )
    else:
        runtime.copy_in(node, REMOTE_NODE, timeout=remaining_timeout(deadline, 600))
        runtime.copy_dir_contents(package, destination, timeout=remaining_timeout(deadline, 600))
    linked = runtime.exec(
        f"chmod 755 {REMOTE_NODE} {bin_path} && "
        f"ln -sfn {REMOTE_NODE} /usr/local/bin/node && "
        f"ln -sfn {bin_path} /usr/local/bin/dsh && "
        "node --version && dsh --version",
        timeout=remaining_timeout(deadline, 60),
    )
    if linked.returncode != 0:
        raise RuntimeError(f"DSH setup failed: {linked.stderr or linked.stdout}")
    lines = [line.strip() for line in linked.stdout.splitlines() if line.strip()]
    node_version = next((line for line in lines if line.startswith("v")), "")
    dsh_version = ""
    for line in lines:
        if line == node_version:
            continue
        match = re.search(r"\d+\.\d+\.\d+(?:-[\w.]+)?", line)
        if match:
            dsh_version = match.group()
            break
    if not node_version or not dsh_version:
        raise RuntimeError(f"DSH setup produced no versions: {linked.stdout!r}")
    if dsh_version != DSH_VERSION:
        raise RuntimeError(f"DSH version mismatch: expected {DSH_VERSION}, found {dsh_version}")
    return DshSetup(node_version=node_version, dsh_version=dsh_version)


def prepare_home(
    runtime: ContainerRuntime,
    *,
    task: Task,
    artifact_dir: Path,
    proxy_url: str,
    model: str,
    profile_name: str,
    session_id: str,
    context_window: int,
    max_tokens: int,
    deadline: float | None = None,
) -> tuple[DshProfile, str]:
    """Write DSH settings, bridge, policy patch, and prompt into the container."""

    profile = get_profile(profile_name)
    settings = build_dsh_settings(
        proxy_url,
        model,
        context_window=context_window,
        max_tokens=max_tokens,
    )
    provider_patch = yaml.safe_dump(
        [{"id": name, "config": value} for name, value in settings.items()],
        allow_unicode=True,
        sort_keys=False,
    )
    bridge_patch = (
        "\n- insert:\n"
        "    - id: agentbench-bridge\n"
        f"      name: {REMOTE_BRIDGE}\n"
        "      config:\n"
        f"        enforcePlanMode: {str(profile.enforce_plan_mode).lower()}\n"
        f"        apiBaseURL: {json.dumps(proxy_url)}\n"
        f"        lineagePath: {json.dumps(REMOTE_LINEAGE)}\n"
    )
    policy = _TITLE_PATCH + profile.policy_patch + bridge_patch
    prompt = profile.build_prompt(task) + (
        "- The official test environment is preinstalled at /opt/miniconda3/envs/testbed; "
        "use its Python and the project's own test runner. Avoid installing packages; "
        "network access may be unavailable.\n"
    )

    home = artifact_dir / "dsh-home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "cordis.patch.yml").write_text(provider_patch, encoding="utf-8")
    (home / "agentbench.patch.yml").write_text(policy, encoding="utf-8")
    (home / "agentbench-bridge.mjs").write_text(AGENTBENCH_BRIDGE, encoding="utf-8")
    (artifact_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    (artifact_dir / "dsh-settings-snapshot.json").write_text(
        json.dumps(
            {
                "settings": settings,
                "session_id": session_id,
                "profile": profile.name,
                "permission_mode": CONTAINER_PERMISSION_MODE,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    for name in ("cordis.patch.yml", "agentbench.patch.yml", "agentbench-bridge.mjs"):
        runtime.copy_in(home / name, f"{REMOTE_HOME}/{name}", timeout=remaining_timeout(deadline, 600))
    runtime.copy_in(artifact_dir / "prompt.txt", REMOTE_PROMPT, timeout=remaining_timeout(deadline, 600))
    return profile, prompt


def read_lineage(artifact_dir: Path) -> dict | None:
    """Return the copied bridge lineage, if the container produced one."""

    for path in (
        artifact_dir / "dsh-home-container" / "agentbench-dsh-home" / "dsh-lineage.json",
        artifact_dir / "dsh-home-container" / "dsh-lineage.json",
    ):
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None
    return None


def run(
    runtime: ContainerRuntime,
    *,
    artifact_dir: Path,
    profile: DshProfile,
    session_id: str,
    timeout: float,
    workdir: str,
) -> ExecResult:
    """Execute DSH inside the container and retain its output."""

    environment = {
        "DSH_HOME": REMOTE_HOME,
        "DSH_PERMISSION_MODE": CONTAINER_PERMISSION_MODE,
        "AGENTBENCH_DSH_API_KEY": "agentbench",
        "AGENTBENCH_ROOT_SESSION_ID": session_id,
        "LC_ALL": "C",
        "NO_COLOR": "1",
        "TERM": "dumb",
        "PAGER": "cat",
        "GIT_PAGER": "cat",
    }
    # GNU timeout treats zero as disabled. Keep fractional budgets positive.
    seconds = max(0.000001, timeout)
    command = (
        f"export PATH={REMOTE_NODE_DIR}:/opt/miniconda3/envs/testbed/bin:/opt/conda/envs/testbed/bin:$PATH; "
        f"timeout --verbose --signal=TERM --kill-after={KILL_GRACE_SECONDS}s {seconds:.6f}s "
        # GNU timeout creates a new group. Record it inside the supervised shell before starting DSH.
        "sh -c 'read _ _ _ _ pgid _ < /proc/$$/stat; "
        'echo "$pgid" > /tmp/agentbench-dsh.pgid; '
        f"dsh --profile headless --patch {REMOTE_POLICY} --json < {REMOTE_PROMPT} "
        "2>/tmp/agentbench-dsh.stderr'; "
        # Return both streams in the same Docker call. Only the supervisor can
        # write before the boundary, even if a tool runs its own GNU timeout.
        f"rc=$?; printf '%s' '{_STDERR_BOUNDARY}' >&2; "
        'cat /tmp/agentbench-dsh.stderr >&2; exit "$rc"'
    )
    try:
        result = runtime.exec(
            command,
            timeout=timeout + KILL_GRACE_SECONDS + 30,
            environment=environment,
            workdir=workdir,
        )
    except ContainerTimeout:
        # The host-side client gave up before the in-container deadline. Stop
        # DSH and its children so the patch cannot advance while it is exported.
        _stop_dsh(runtime)
        raise
    outer, boundary, child_stderr = result.stderr.partition(_STDERR_BOUNDARY)
    result = ExecResult(
        result.returncode,
        result.stdout,
        child_stderr if boundary else result.stderr,
        deadline_triggered="timeout: sending signal" in outer,
    )
    (artifact_dir / "dsh.stdout.log").write_text(result.stdout, encoding="utf-8", errors="replace")
    (artifact_dir / "dsh.stderr.log").write_text(result.stderr, encoding="utf-8", errors="replace")
    return result


def deadline_triggered(result: ExecResult) -> bool:
    """Return whether the outer supervisor recorded a real deadline hit."""

    return result.deadline_triggered


def copy_home(runtime: ContainerRuntime, artifact_dir: Path, *, timeout: float) -> None:
    """Copy the DSH home after the process has stopped, within the cleanup budget."""

    if timeout <= 0:
        logger.warning("cleanup budget expired before copying DSH home from %s", runtime.name)
        return
    try:
        runtime.copy_out(
            REMOTE_HOME,
            artifact_dir / "dsh-home-container",
            timeout=timeout,
        )
    except Exception as exc:  # transcripts are evidence, never a task failure
        logger.warning("unable to copy DSH home from %s: %s", runtime.name, exc)
