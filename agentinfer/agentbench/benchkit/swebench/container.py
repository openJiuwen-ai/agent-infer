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
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


class ContainerError(RuntimeError):
    """A Docker operation failed."""


class ContainerTimeout(ContainerError):
    """A Docker operation exceeded its timeout."""


class CleanupTimeout(ContainerError):
    """The post-run cleanup budget expired before evidence collection finished."""


@dataclass(frozen=True)
class ContainerSpec:
    image: str
    platform: str
    network: str = "host"
    workdir: str = "/testbed"
    labels: dict[str, str] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecResult:
    returncode: int
    stdout: str
    stderr: str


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
            arguments += ["--network", "host"]
        for key, value in spec.environment.items():
            arguments += ["-e", f"{key}={value}"]
        arguments += ["--entrypoint", "sleep", spec.image, "infinity"]
        result = _run(arguments, timeout=timeout)
        if result.returncode != 0:
            raise ContainerError((result.stderr or result.stdout).decode(errors="replace").strip()[-500:])
        container_id = result.stdout.decode(errors="replace").strip()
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

    def exec_bytes(
        self,
        command: str,
        *,
        timeout: float,
        workdir: str | None = None,
        user: str = "root",
    ) -> tuple[int, bytes, bytes]:
        arguments = ["docker", "exec", "-u", user]
        if workdir:
            arguments += ["-w", workdir]
        arguments += [self.name, "sh", "-lc", command]
        result = _run(arguments, timeout=timeout)
        return result.returncode, result.stdout, result.stderr

    def copy_in(self, source: Path, destination: str) -> None:
        result = _run(["docker", "cp", str(source), f"{self.name}:{destination}"], timeout=600)
        if result.returncode != 0:
            raise ContainerError((result.stderr or result.stdout).decode(errors="replace").strip()[-500:])

    def copy_dir_contents(self, source: Path, destination: str) -> None:
        result = _run(["docker", "cp", f"{source}/.", f"{self.name}:{destination}"], timeout=600)
        if result.returncode != 0:
            raise ContainerError((result.stderr or result.stdout).decode(errors="replace").strip()[-500:])

    def copy_out(self, source: str, destination: Path, *, timeout: float = 600.0) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        result = _run(["docker", "cp", f"{self.name}:{source}", str(destination)], timeout=timeout)
        if result.returncode != 0:
            raise ContainerError((result.stderr or result.stdout).decode(errors="replace").strip()[-500:])

    def inspect(self) -> dict:
        result = _run(["docker", "inspect", self.name], timeout=60)
        if result.returncode != 0:
            return {}
        import json

        try:
            rows = json.loads(result.stdout)
        except ValueError:
            return {}
        return rows[0] if isinstance(rows, list) and rows else {}

    def logs(self) -> str:
        result = _run(["docker", "logs", self.name], timeout=60)
        return (result.stdout + result.stderr).decode(errors="replace")

    def stop(self, *, timeout: float = 20.0) -> None:
        result = _run(["docker", "rm", "-f", self.name], timeout=timeout)
        if result.returncode != 0:
            logger.warning("container cleanup failed for %s: %s", self.name, result.stderr.decode(errors="replace"))


def container_name(run_id: str, instance_id: str) -> str:
    """Build a unique, Docker-safe container name."""

    return f"ab-swe-{_safe_name(run_id)[:12]}-{_safe_name(instance_id)}"


def cleanup_run(run_id: str) -> list[str]:
    """Remove leftover containers for one run, returning error strings."""

    listed = _run(
        ["docker", "ps", "-aq", "--filter", f"label=agentbench.run={run_id}"],
        timeout=60,
    )
    names = [item for item in listed.stdout.decode(errors="replace").split() if item]
    if not names:
        return []
    removed = _run(["docker", "rm", "-f", *names], timeout=120)
    if removed.returncode != 0:
        return [(removed.stderr or removed.stdout).decode(errors="replace").strip()[-500:]]
    return []
