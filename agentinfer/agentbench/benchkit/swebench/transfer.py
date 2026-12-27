# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Pace dependency transfer and run extraction inside the work container's cgroup."""

import subprocess
import tarfile
import tempfile
import threading
import time
from io import BufferedIOBase
from pathlib import Path
from typing import IO

from .container import ContainerError, ContainerTimeout, remaining_timeout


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


def stream_runtime(name: str, sources: list[tuple[Path, str]], *, mib_per_second: int, deadline: float | None) -> None:
    """Stream only the selected Node binary and dependency tree, preserving internal symlinks."""
    timeout = remaining_timeout(deadline, 600)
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
                        archive.add(path.resolve(strict=True), arcname=target.lstrip("/"))
            proc.wait(timeout=remaining_timeout(end))
        except (BrokenPipeError, subprocess.TimeoutExpired) as exc:
            if time.monotonic() >= end:
                raise ContainerTimeout("dependency transfer timed out") from exc
            raise ContainerError("dependency transfer interrupted") from exc
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
        if proc.returncode:
            err.seek(max(0, err.tell() - 500))
            raise ContainerError(f"dependency extraction failed: {err.read().decode(errors='replace')}")
