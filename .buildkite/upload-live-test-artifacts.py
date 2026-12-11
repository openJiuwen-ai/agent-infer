# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Upload snapshots of changed test artifacts while a Buildkite job runs."""

from __future__ import annotations

import os
import signal
import stat
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterator
from pathlib import Path

SNAPSHOT_INTERVAL = 60
UPLOAD_TIMEOUT = 30
ARTIFACT_DIR = Path("test-results/live-artifacts")


def expand_braces(pattern: str) -> Iterator[str]:
    prefix, opening, rest = pattern.partition("{")
    choices, closing, suffix = rest.partition("}")
    if not (opening and closing):
        yield pattern
        return
    for choice in choices.split(","):
        yield from expand_braces(prefix + choice + suffix)


def snapshot(root: Path, patterns: list[str], uploaded: dict[Path, tuple[int, int]]) -> None:
    changed = {}
    for pattern in patterns:
        for path in root.glob(pattern):
            try:
                if path.resolve(strict=True) != path:
                    continue
                info = path.stat()
            except (OSError, RuntimeError):
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            relative = path.relative_to(root)
            fingerprint = (info.st_size, info.st_mtime_ns)
            if uploaded.get(relative) != fingerprint:
                changed[relative] = fingerprint
    if not changed:
        return

    (root / ARTIFACT_DIR).mkdir(parents=True, exist_ok=True)
    archive = ARTIFACT_DIR / f"snapshot-{time.time_ns()}.tar.gz"
    try:
        with tarfile.open(root / archive, "w:gz") as bundle:
            for path in sorted(changed):
                bundle.add(root / path, arcname=path.as_posix(), recursive=False, filter=regular_file)
        subprocess.run(
            ["buildkite-agent", "artifact", "upload", "--upload-skip-symlinks", str(archive)],
            cwd=root,
            check=True,
            timeout=UPLOAD_TIMEOUT,
        )
        uploaded.update(changed)
    finally:
        (root / archive).unlink(missing_ok=True)


def regular_file(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return member if member.isfile() else None


def stop_uploader(_signum, _frame) -> None:
    raise SystemExit(0)


def main() -> None:
    root = Path.cwd().resolve()
    patterns = [
        expanded
        for pattern in os.environ["AGENTINFER_CI_ARTIFACT_PATHS"].splitlines()
        for expanded in expand_braces(pattern)
        if expanded
    ]
    signal.signal(signal.SIGTERM, stop_uploader)
    uploaded: dict[Path, tuple[int, int]] = {}
    while True:
        time.sleep(SNAPSHOT_INTERVAL)
        try:
            snapshot(root, patterns, uploaded)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Live test artifact upload failed: {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
