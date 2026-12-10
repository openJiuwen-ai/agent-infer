# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Collect the model patch from a SWE-bench task container."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass

from .container import CleanupTimeout, ContainerRuntime, ContainerTimeout

MAX_PATCH_BYTES = 5_000_000
_COMMIT_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def _remaining(deadline: float | None, timeout: float) -> float:
    """Return the time left in the shared cleanup budget."""

    if deadline is None:
        return timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CleanupTimeout("cleanup budget expired before patch capture")
    return remaining


@dataclass(frozen=True)
class PatchResult:
    data: bytes
    files: tuple[str, ...]
    sha256: str

    @property
    def empty(self) -> bool:
        return not self.data

    @property
    def bytes(self) -> int:
        return len(self.data)


def head(
    runtime: ContainerRuntime,
    *,
    workdir: str = "/testbed",
    timeout: float = 30.0,
) -> str:
    """Return the workspace HEAD before the agent starts."""

    result = runtime.exec("git rev-parse HEAD", workdir=workdir, timeout=timeout)
    commit = result.stdout.strip()
    if result.returncode != 0 or not _COMMIT_RE.fullmatch(commit):
        raise RuntimeError(f"git rev-parse HEAD failed: {result.stderr or result.stdout}")
    return commit


def capture(
    runtime: ContainerRuntime,
    *,
    base: str | None = None,
    workdir: str = "/testbed",
    max_bytes: int = MAX_PATCH_BYTES,
    timeout: float = 120.0,
    deadline: float | None = None,
) -> PatchResult:
    """Return the model diff, including committed, new, and binary changes.

    ``base`` must be the workspace HEAD recorded before the agent starts. A
    committed fix is then still visible because the diff is taken against that
    commit instead of the task's final HEAD. When ``deadline`` is given, every
    Git step recomputes the remaining cleanup budget instead of receiving the
    same timeout three times.
    """

    if base is not None and not _COMMIT_RE.fullmatch(base):
        raise ValueError(f"invalid git base commit: {base!r}")
    try:
        staged = runtime.exec(
            "git add -A",
            workdir=workdir,
            timeout=_remaining(deadline, timeout),
        )
        if staged.returncode != 0:
            raise RuntimeError(f"git add failed: {staged.stderr or staged.stdout}")
        revision = base or "--cached"
        code, stdout, stderr = runtime.exec_bytes(
            f"git diff {revision} --binary --no-color --full-index",
            workdir=workdir,
            timeout=_remaining(deadline, timeout),
        )
        if code != 0:
            raise RuntimeError(f"git diff failed: {stderr.decode(errors='replace')}")
        if len(stdout) > max_bytes:
            raise RuntimeError(f"model patch is too large: {len(stdout)} bytes > {max_bytes}")
        names = runtime.exec(
            f"git diff {revision} --name-only",
            workdir=workdir,
            timeout=_remaining(deadline, timeout),
        )
    except ContainerTimeout as exc:
        raise CleanupTimeout("patch capture exceeded the cleanup budget") from exc
    files = tuple(line for line in names.stdout.splitlines() if line.strip())
    return PatchResult(
        data=stdout,
        files=files,
        sha256=hashlib.sha256(stdout).hexdigest(),
    )
