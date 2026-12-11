# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Collect the model patch from a SWE-bench task container."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass

from .container import CleanupTimeout, ContainerError, ContainerRuntime, ContainerTimeout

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
    warnings: tuple[str, ...] = ()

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


def validate_base(
    runtime: ContainerRuntime,
    *,
    head: str,
    expected: str,
    workdir: str = "/testbed",
    timeout: float = 30.0,
) -> None:
    """Verify that the image checkout belongs to the task's upstream base.

    Official SWE-bench images add one environment commit on top of the dataset
    base commit, so ``HEAD`` itself or its parent must match.
    """

    if not _COMMIT_RE.fullmatch(expected):
        raise ValueError(f"invalid task base commit: {expected!r}")
    if head == expected:
        return
    result = runtime.exec("git rev-parse HEAD^", workdir=workdir, timeout=timeout)
    parent = result.stdout.strip()
    if result.returncode == 0 and parent == expected:
        return
    raise RuntimeError(f"image HEAD {head} is not based on task base commit {expected}")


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
        code, stdout, stderr, exceeded = runtime.exec_bytes_bounded(
            f"git diff {revision} --binary --no-color --full-index",
            workdir=workdir,
            timeout=_remaining(deadline, timeout),
            max_bytes=max_bytes,
        )
        if exceeded:
            raise RuntimeError(f"model patch is too large: exceeds the {max_bytes} byte limit")
        if code != 0:
            raise RuntimeError(f"git diff failed: {stderr.decode(errors='replace')}")
        warnings = []
        files: tuple[str, ...] = ()
        try:
            names = runtime.exec(
                f"git diff {revision} --name-only",
                workdir=workdir,
                timeout=_remaining(deadline, timeout),
            )
            if names.returncode != 0:
                warnings.append(f"git diff --name-only failed: {names.stderr or names.stdout}")
            else:
                files = tuple(line for line in names.stdout.splitlines() if line.strip())
        except ContainerError as exc:
            warnings.append(f"git diff --name-only failed: {exc}")
    except ContainerTimeout as exc:
        raise CleanupTimeout("patch capture exceeded the cleanup budget") from exc
    return PatchResult(
        data=stdout,
        files=files,
        sha256=hashlib.sha256(stdout).hexdigest(),
        warnings=tuple(warnings),
    )
