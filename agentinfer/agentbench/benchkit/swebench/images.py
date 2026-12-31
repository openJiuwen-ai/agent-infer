# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Plan, fetch, and preflight official SWE-bench instance images.

The generation path runs the agent inside the official per-instance image.
Images are multi-arch; the requested architecture is explicit and the Node
binary copied into the container must match it.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ...agents.contracts import AgentPreflightReport
from ...agents.dsh.runtime import DSH_NODE_VERSION_RANGE, node_version_supported
from ..benchmark import Task
from .container import remaining_timeout

logger = logging.getLogger(__name__)

ARCHES = ("arm64", "x86_64")
PLATFORMS = {"arm64": "linux/arm64", "x86_64": "linux/amd64"}


def host_arch() -> str:
    """Return the Docker architecture name for this host."""

    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        return "arm64"
    if machine in {"x86_64", "amd64"}:
        return "x86_64"
    raise ValueError(f"unsupported host architecture: {platform.machine()!r}")


def image_key(task: Task | str, arch: str) -> str:
    """Return the official image name for one task and architecture."""

    if arch not in ARCHES:
        raise ValueError(f"unsupported SWE-bench image architecture: {arch!r}")
    instance_id = task.instance_id if isinstance(task, Task) else str(task)
    mangled = instance_id.lower().replace("__", "_1776_")
    return f"swebench/sweb.eval.{arch}.{mangled}:latest"


@dataclass(frozen=True)
class SwebenchImagePlan:
    """One resolved image choice for a task."""

    task: Task
    requested_arch: str
    arch: str
    platform: str
    image: str
    emulated: bool
    available: bool
    reason: str | None = None
    prompt_override: str | None = None


def _run(
    arguments: list[str],
    *,
    timeout: float = 30.0,
    environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        arguments,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=environment,
    )


def local_image(image: str, *, timeout: float = 30.0, stop_event: threading.Event | None = None) -> bool:
    """Return whether the Docker engine already has this image.

    The check reuses the pull's cancellable subprocess management, so a batch
    cancellation does not wait for a slow ``docker image inspect`` to return.
    """

    inspected = _run_cancellable(["docker", "image", "inspect", image], timeout=timeout, stop_event=stop_event)
    return inspected.returncode == 0


def plan_images(tasks: tuple[Task, ...] | list[Task], *, arch: str | None = None) -> list[SwebenchImagePlan]:
    """Resolve one image reference per task; pulls happen per task later."""

    requested = arch or host_arch()
    if requested not in ARCHES:
        raise ValueError(f"unsupported SWE-bench image architecture: {requested!r}")
    return [
        SwebenchImagePlan(
            task=task,
            requested_arch=requested,
            arch=requested,
            platform=PLATFORMS[requested],
            image=image_key(task, requested),
            emulated=requested != host_arch(),
            available=False,
            reason="image is not local; pull required",
        )
        for task in tasks
    ]


def _seed_docker_engine(config_dir: Path, *, deadline: float | None = None) -> None:
    """Keep the caller's active Docker engine when isolating registry login.

    A throwaway ``DOCKER_CONFIG`` would otherwise fall back to the default
    engine, so inspect, pull, tag, and container start could target different
    daemons. Copy the context metadata and the current context name, but not
    credentials.
    """

    source = Path(os.environ.get("DOCKER_CONFIG", str(Path.home() / ".docker")))
    target = Path(config_dir)
    contexts = source / "contexts"
    if contexts.is_dir():
        shutil.copytree(contexts, target / "contexts", dirs_exist_ok=True)
    seeded: dict = {}
    config_path = source / "config.json"
    if config_path.is_file():
        try:
            seeded = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            seeded = {}
    for key in ("auths", "credsStore", "credHelpers"):
        seeded.pop(key, None)
    current = _run(["docker", "context", "show"], timeout=remaining_timeout(deadline, 10)).stdout.strip()
    if current:
        seeded["currentContext"] = current
    target.mkdir(parents=True, exist_ok=True)
    (target / "config.json").write_text(json.dumps(seeded, indent=2) + "\n", encoding="utf-8")


def registry_login(
    username_env: str | None,
    password_env: str | None,
    *,
    registry: str = "docker.io",
    docker_config: Path | None = None,
    timeout: float = 60.0,
    stop_event: threading.Event | None = None,
) -> None:
    """Log in with credentials from the environment into a temporary Docker config."""

    if not username_env and not password_env:
        return
    if not username_env or not password_env:
        raise ValueError("container registry username_env and password_env must be set together")
    username = os.environ.get(username_env)
    password = os.environ.get(password_env)
    if not username or not password:
        raise ValueError(f"container registry credentials are unset: {username_env}/{password_env}")
    environment = dict(os.environ)
    if docker_config is not None:
        docker_config.mkdir(parents=True, exist_ok=True)
        environment["DOCKER_CONFIG"] = str(docker_config)
    if stop_event is not None and stop_event.is_set():
        raise RuntimeError(f"docker login to {registry} cancelled")
    deadline = time.monotonic() + timeout
    process = subprocess.Popen(
        ["docker", "login", "--username", username, "--password-stdin", registry],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
    )
    sent = False
    try:
        # Drain both pipes while waiting: polling without communicate() would
        # deadlock on a chatty client and leak pipe handles when killed.
        while True:
            try:
                stdout, stderr = process.communicate(
                    input=password if not sent else None,
                    timeout=max(0.0, min(0.5, deadline - time.monotonic())),
                )
                break
            except subprocess.TimeoutExpired:
                sent = True
                if stop_event is not None and stop_event.is_set():
                    process.terminate()
                    try:
                        process.communicate(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.communicate()
                    raise RuntimeError(f"docker login to {registry} cancelled") from None
                if time.monotonic() >= deadline:
                    process.kill()
                    process.communicate()
                    raise RuntimeError(f"docker login to {registry} timed out after {timeout}s") from None
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    if process.returncode != 0:
        detail = (stderr or stdout).strip()
        raise RuntimeError(f"docker login to {registry} failed: {detail[-300:]}")


def _run_cancellable(
    arguments: list[str],
    *,
    timeout: float,
    environment: dict[str, str] | None = None,
    stop_event: threading.Event | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one Docker client call and terminate it when the batch is cancelled."""

    deadline = time.monotonic() + timeout
    process = subprocess.Popen(
        arguments,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
    )
    while True:
        try:
            stdout, stderr = process.communicate(timeout=max(0.0, min(0.5, deadline - time.monotonic())))
            return subprocess.CompletedProcess(arguments, process.returncode, stdout, stderr)
        except subprocess.TimeoutExpired:
            if stop_event is not None and stop_event.is_set():
                process.terminate()
                try:
                    process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                raise RuntimeError(f"image pull cancelled: {' '.join(arguments)}") from None
            if time.monotonic() >= deadline:
                process.kill()
                process.communicate()
                raise


def ensure_image(
    plan: SwebenchImagePlan,
    *,
    mirrors: list[str] | None = None,
    username_env: str | None = None,
    password_env: str | None = None,
    timeout: float = 5400.0,
    deadline: float | None = None,
    stop_event: threading.Event | None = None,
) -> None:
    """Pull and tag one image if it is not already local.

    Credentials are used from a throwaway Docker config so a login never mutates
    the caller's persistent Docker configuration. A cancelled batch terminates
    the waiting Docker client before starting another mirror.
    """

    if local_image(plan.image, timeout=remaining_timeout(deadline, 30), stop_event=stop_event):
        return
    if stop_event is not None and stop_event.is_set():
        raise RuntimeError(f"image preparation cancelled: {plan.image}")
    with tempfile.TemporaryDirectory(prefix="agentbench-docker-") as config_dir:
        environment = None
        sources = [*mirrors, None] if mirrors else [None]
        errors = []
        for mirror in sources:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError(f"image preparation cancelled: {plan.image}")
            if mirror is None and (username_env or password_env) and environment is None:
                # Hub credentials are only needed for the Hub fallback. A
                # broken login must not decide whether configured mirrors work.
                try:
                    _seed_docker_engine(Path(config_dir), deadline=deadline)
                    registry_login(
                        username_env,
                        password_env,
                        docker_config=Path(config_dir),
                        timeout=remaining_timeout(deadline, 60),
                        stop_event=stop_event,
                    )
                except Exception as exc:
                    if stop_event is not None and stop_event.is_set():
                        raise RuntimeError(f"image preparation cancelled: {plan.image}") from exc
                    errors.append(f"{plan.image}: {type(exc).__name__}: {exc}")
                    break
                environment = {**os.environ, "DOCKER_CONFIG": config_dir}
                if stop_event is not None and stop_event.is_set():
                    # The login may have completed after cancellation arrived.
                    raise RuntimeError(f"image preparation cancelled: {plan.image}")
            reference = f"{mirror}/{plan.image}" if mirror else plan.image
            pull_timeout = remaining_timeout(deadline, timeout)
            logger.info("pulling %s (%s)", reference, plan.platform)
            try:
                result = _run_cancellable(
                    ["docker", "pull", "--platform", plan.platform, reference],
                    timeout=pull_timeout,
                    environment=environment,
                    stop_event=stop_event,
                )
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                if deadline is not None and time.monotonic() >= deadline:
                    raise
                errors.append(f"{reference}: {type(exc).__name__}: {exc}")
                if stop_event is not None and stop_event.is_set():
                    raise RuntimeError(f"image preparation cancelled: {plan.image}") from exc
                continue
            if result.returncode != 0:
                errors.append(f"{reference}: {(result.stderr or result.stdout).strip()[-300:]}")
                continue
            if reference != plan.image:
                tag = _run(
                    ["docker", "tag", reference, plan.image],
                    timeout=remaining_timeout(deadline, 30),
                    environment=environment,
                )
                if tag.returncode != 0:
                    errors.append(f"tag {plan.image}: {tag.stderr.strip()[-300:]}")
                    continue
            logger.info("pulled %s", plan.image)
            return
    raise RuntimeError("unable to pull " + plan.image + ": " + " | ".join(errors))


def check_container_preflight(config) -> AgentPreflightReport:
    """Validate Docker, agent runtime files, and architecture before generation."""

    docker = _run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=20)
    if docker.returncode != 0:
        raise RuntimeError(f"Docker preflight failed: {(docker.stderr or docker.stdout).strip()[-300:]}")
    container = config.agent.container
    node = Path(container.node_executable).resolve() if container.node_executable else None
    package = container.dsh_package
    if node is None or not node.is_file():
        raise ValueError(f"agent.container.node_executable is missing or not a file: {container.node_executable}")
    if package is None:
        raise ValueError("agent.container.dsh_package is required")
    from .dsh import resolve_package_layout

    layout = resolve_package_layout(Path(package))
    node_result = _run([str(node), "--version"], timeout=20)
    if node_result.returncode != 0:
        raise RuntimeError(f"Node preflight failed: {(node_result.stderr or node_result.stdout).strip()[-300:]}")
    node_version = node_result.stdout.strip()
    if not node_version_supported(node_version):
        raise ValueError(f"DSH requires Node.js {DSH_NODE_VERSION_RANGE}; found {node_version or 'nothing'} at {node}")
    arch_result = _run([str(node), "-p", "process.arch"], timeout=20)
    node_arch = arch_result.stdout.strip()
    if arch_result.returncode != 0 or node_arch not in {"x64", "arm64"}:
        detail = (arch_result.stderr or arch_result.stdout).strip()[-300:]
        raise ValueError(f"unable to determine Node architecture at {node}: {node_arch or detail}")
    node_target = "arm64" if node_arch == "arm64" else "x86_64"
    arch = container.arch or host_arch()
    if node_target != arch:
        raise ValueError(
            f"agent.container node architecture {node_target} does not match container.arch {arch}; "
            "set container.arch explicitly and provide a matching Node binary"
        )
    if container.network == "bridge":
        raise ValueError(
            "agent.container.network=bridge is not supported yet; use host networking so the container reaches "
            "the loopback Request Proxy"
        )
    return AgentPreflightReport(
        runtime="dsh",
        executable=str(layout.source / layout.bin_relative),
        versions={"node": node_result.stdout.strip(), "docker": docker.stdout.strip()},
        capabilities={
            "execution_environment": "docker-container",
            "arch": arch,
            "platform": PLATFORMS[arch],
            "network": container.network,
        },
        installation={
            "node_executable": str(node),
            "dsh_package": str(layout.source),
            "dsh_bin": layout.bin_relative,
            "docker_server": docker.stdout.strip(),
        },
    )
