# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Minimal Docker lifecycle used by the SWE-bench container runner.

The runner owns one disposable container per task: start it from the official
instance image, execute setup/agent commands inside ``/testbed``, copy artifacts
out, then remove it. No Docker Python SDK is required.
"""

from __future__ import annotations

import logging
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..container_resources import ContainerResources

logger = logging.getLogger(__name__)


class ContainerError(RuntimeError):
    """A Docker operation failed."""


class ContainerTimeout(ContainerError):
    """A Docker operation exceeded its timeout."""


class CleanupTimeout(ContainerError):
    """The post-run cleanup budget expired before evidence collection finished."""


def remaining_timeout(deadline: float | None, limit: float = float("inf")) -> float:
    """Cap each blocking setup operation by the task time left when it starts."""

    if deadline is None:
        return limit
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ContainerTimeout("task deadline expired while preparing the container")
    return min(limit, remaining)


@dataclass(frozen=True)
class ContainerSpec:
    image: str
    platform: str
    network: str = "host"
    workdir: str = "/testbed"
    labels: dict[str, str] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    resources: ContainerResources | None = None


@dataclass(frozen=True)
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    deadline_triggered: bool = False


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", value)
    return cleaned.strip("-") or "task"


def _run(arguments: list[str], *, timeout: float) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            arguments,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ContainerTimeout(f"Docker command timed out after {timeout}s: {' '.join(arguments[:4])}") from exc
    except OSError as exc:
        raise ContainerError(f"unable to run Docker: {exc}") from exc


class ContainerRuntime:
    """One running task container."""

    def __init__(self, name: str) -> None:
        self.name = name

    @classmethod
    def start(
        cls,
        spec: ContainerSpec,
        *,
        name: str,
        run_id: str,
        timeout: float = 120.0,
    ) -> ContainerRuntime:
        arguments = [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "--platform",
            spec.platform,
            "-w",
            spec.workdir,
            "--label",
            f"agentbench.run={run_id}",
            "--label",
            "agentbench.mode=swebench-container",
        ]
        for key, value in spec.labels.items():
            arguments += ["--label", f"{key}={value}"]
        if spec.network == "host":
            arguments += ["--network", spec.network]
        if spec.resources is not None:
            arguments += spec.resources.docker_args()
        for key, value in spec.environment.items():
            arguments += ["-e", f"{key}={value}"]
        arguments += ["--entrypoint", "sleep", spec.image, "infinity"]
        result = _run(arguments, timeout=timeout)
        if result.returncode != 0:
            raise ContainerError((result.stderr or result.stdout).decode(errors="replace").strip()[-500:])
        container_id = result.stdout.decode(errors="replace").strip()
        if spec.resources is not None:
            # Only sleep runs before verification. Clean up by ID on a missing or ignored limit.
            deadline = time.monotonic() + timeout
            created = cls(container_id)
            try:
                info = created.inspect(timeout=remaining_timeout(deadline, 10))
                host_config = info.get("HostConfig")
                if not isinstance(host_config, dict):
                    raise ContainerError(f"work container inspect returned no HostConfig: {name}")
                expected = spec.resources.host_config()
                mismatches = [key for key, value in expected.items() if host_config.get(key) != value]
                if mismatches:
                    raise ContainerError(f"work container limits not applied: {', '.join(mismatches)}")
            except Exception:
                try:
                    created.stop()
                except Exception as stop_exc:
                    logger.warning("unable to remove container %s after verification error: %s", name, stop_exc)
                raise
        logger.info("started container %s (%s)", name, container_id[:12])
        return cls(name)

    def exec(
        self,
        command: str,
        *,
        timeout: float,
        environment: dict[str, str] | None = None,
        workdir: str | None = None,
        user: str = "root",
    ) -> ExecResult:
        arguments = ["docker", "exec", "-u", user]
        if workdir:
            arguments += ["-w", workdir]
        for key, value in (environment or {}).items():
            arguments += ["-e", f"{key}={value}"]
        arguments += [self.name, "sh", "-lc", command]
        result = _run(arguments, timeout=timeout)
        return ExecResult(
            result.returncode,
            result.stdout.decode(errors="replace"),
            result.stderr.decode(errors="replace"),
        )

    def exec_bytes_bounded(
        self,
        command: str,
        *,
        timeout: float,
        max_bytes: int,
        workdir: str | None = None,
        user: str = "root",
    ) -> tuple[int, bytes, bytes, bool]:
        """Run a command while reading at most ``max_bytes`` of stdout."""

        arguments = ["docker", "exec", "-u", user]
        if workdir:
            arguments += ["-w", workdir]
        arguments += [self.name, "sh", "-lc", command]
        return _run_bounded(arguments, timeout=timeout, max_bytes=max_bytes)

    def copy_in(self, source: Path, destination: str, *, timeout: float = 600.0) -> None:
        result = _run(["docker", "cp", str(source), f"{self.name}:{destination}"], timeout=timeout)
        if result.returncode != 0:
            raise ContainerError((result.stderr or result.stdout).decode(errors="replace").strip()[-500:])

    def copy_dir_contents(self, source: Path, destination: str, *, timeout: float = 600.0) -> None:
        result = _run(["docker", "cp", f"{source}/.", f"{self.name}:{destination}"], timeout=timeout)
        if result.returncode != 0:
            raise ContainerError((result.stderr or result.stdout).decode(errors="replace").strip()[-500:])

    def copy_out(self, source: str, destination: Path, *, timeout: float = 600.0) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        result = _run(["docker", "cp", f"{self.name}:{source}", str(destination)], timeout=timeout)
        if result.returncode != 0:
            raise ContainerError((result.stderr or result.stdout).decode(errors="replace").strip()[-500:])

    def inspect(self, *, timeout: float = 60.0) -> dict:
        result = _run(["docker", "inspect", self.name], timeout=timeout)
        if result.returncode != 0:
            return {}
        import json

        try:
            rows = json.loads(result.stdout)
        except ValueError:
            return {}
        return rows[0] if isinstance(rows, list) and rows else {}

    def stop(self, *, timeout: float = 20.0) -> None:
        result = _run(["docker", "rm", "-f", self.name], timeout=timeout)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).decode(errors="replace").strip()
            raise ContainerError(detail[-500:] or f"docker rm exited with {result.returncode}")


def container_name(run_id: str, instance_id: str) -> str:
    """Build a unique, Docker-safe container name."""

    return f"ab-swe-{_safe_name(run_id)[:12]}-{_safe_name(instance_id)}"


def cleanup_run(run_id: str) -> list[str]:
    """Remove leftover containers for one run, returning error strings."""

    listed = _run(
        ["docker", "ps", "-aq", "--filter", f"label=agentbench.run={run_id}"],
        timeout=60,
    )
    if listed.returncode != 0:
        detail = (listed.stderr or listed.stdout).decode(errors="replace").strip()
        return [detail[-500:] or f"docker ps exited with {listed.returncode}"]
    names = [item for item in listed.stdout.decode(errors="replace").split() if item]
    if not names:
        return []
    removed = _run(["docker", "rm", "-f", *names], timeout=120)
    if removed.returncode != 0:
        detail = (removed.stderr or removed.stdout).decode(errors="replace").strip()
        return [detail[-500:] or f"docker rm exited with {removed.returncode}"]
    return []


def _run_bounded(
    arguments: list[str],
    *,
    timeout: float,
    max_bytes: int,
) -> tuple[int, bytes, bytes, bool]:
    """Run a process and stop reading as soon as stdout exceeds ``max_bytes``.

    The caller can then reject the result without ever holding an unbounded
    diff in memory.
    """

    try:
        process = subprocess.Popen(
            arguments,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise ContainerError(f"unable to run Docker: {exc}") from exc
    stdout = bytearray()
    stderr = bytearray()
    exceeded = threading.Event()
    lock = threading.Lock()

    def read(stream, buffer: bytearray, *, enforce_limit: bool) -> None:
        while True:
            # read1 returns what is available now. A full-size blocking read would
            # wait on a child that keeps the pipe open after crossing the limit.
            chunk = stream.read1(65536)
            if not chunk:
                return
            with lock:
                room = max_bytes - len(buffer)
                if room > 0:
                    buffer.extend(chunk[:room])
            if enforce_limit and len(chunk) > room:
                exceeded.set()
                process.kill()
                return

    assert process.stdout is not None
    assert process.stderr is not None
    stdout_reader = threading.Thread(
        target=read,
        args=(process.stdout, stdout),
        kwargs={"enforce_limit": True},
        daemon=True,
    )
    stderr_reader = threading.Thread(
        target=read,
        args=(process.stderr, stderr),
        kwargs={"enforce_limit": False},
        daemon=True,
    )
    stdout_reader.start()
    stderr_reader.start()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.wait()
        raise ContainerTimeout(f"Docker command timed out after {timeout}s: {' '.join(arguments[:4])}") from exc
    finally:
        stdout_reader.join(timeout=5)
        stderr_reader.join(timeout=5)
        if process.poll() is None:
            process.kill()
            process.wait()
    return process.returncode, bytes(stdout), bytes(stderr), exceeded.is_set()
