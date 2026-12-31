# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Pace dependency transfer and run extraction inside the work container's cgroup."""

import os
import subprocess
import tarfile
import tempfile
import threading
import time
from io import BufferedIOBase
from pathlib import Path
from typing import IO

from .container import ContainerError, ContainerTimeout, remaining_timeout

_TRANSFER_MARGIN_SECONDS = 60.0


class _PacedWriter(BufferedIOBase):
    """Rate-limit archive bytes without accumulating credits during stalls."""

    def __init__(self, pipe: IO[bytes], mib_per_second: int, deadline: float):
        super().__init__()
        self.pipe = pipe
        self.rate = mib_per_second * 1024**2
        self.deadline = deadline
        self.ready = time.monotonic()

    def writable(self) -> bool:
        return True

    def write(self, data, /) -> int:
        delay = max(0.0, self.ready - time.monotonic())
        if delay >= remaining_timeout(self.deadline):
            raise ContainerTimeout("task deadline expired during dependency transfer")
        if delay:
            time.sleep(delay)
        self.ready = time.monotonic() + len(data) / self.rate
        return self.pipe.write(data)


def _source_bytes(sources: list[tuple[Path, str]]) -> int:
    """Return the payload size used to budget a paced transfer."""
    total = 0
    for path, _target in sources:
        resolved = path.resolve(strict=True)
        if resolved.is_dir():
            for root, _dirs, files in os.walk(resolved):
                for name in files:
                    total += (Path(root) / name).lstat().st_size
        else:
            total += resolved.stat().st_size
    return total


def _stderr_tail(stream: IO[bytes]) -> str:
    stream.seek(max(0, stream.tell() - 500))
    return stream.read().decode(errors="replace").strip()


def stream_runtime(name: str, sources: list[tuple[Path, str]], *, mib_per_second: int, deadline: float | None) -> None:
    """Stream only the selected Node binary and dependency tree, preserving internal symlinks."""
    budget = _source_bytes(sources) / (mib_per_second * 1024**2) + _TRANSFER_MARGIN_SECONDS
    timeout = remaining_timeout(deadline, budget)
    end = time.monotonic() + timeout
    command = ["docker", "exec", "-i", name, "tar", "-xf", "-", "--no-same-owner", "-C", "/"]
    with (
        tempfile.TemporaryFile() as err,
        subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err) as proc,
    ):
        # Bound blocked pipe writes as well as the final wait.
        watchdog = threading.Timer(timeout, proc.kill)
        watchdog.start()
        try:
            assert proc.stdin is not None
            with proc.stdin:
                writer = _PacedWriter(proc.stdin, mib_per_second, end)
                with tarfile.open(mode="w|", fileobj=writer, bufsize=128 * 1024) as archive:
                    for path, target in sources:
                        archive.add(path.resolve(strict=True), arcname=target)
            proc.wait(timeout=remaining_timeout(end))
        except (BrokenPipeError, subprocess.TimeoutExpired) as exc:
            detail = _stderr_tail(err)
            suffix = f": {detail}" if detail else ""
            if time.monotonic() >= end:
                raise ContainerTimeout(f"dependency transfer timed out after {timeout:.0f}s{suffix}") from exc
            raise ContainerError(f"dependency transfer interrupted{suffix}") from exc
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
        if proc.returncode:
            raise ContainerError(f"dependency extraction failed: {_stderr_tail(err)}")
