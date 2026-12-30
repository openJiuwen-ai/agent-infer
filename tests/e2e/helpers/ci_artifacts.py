# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Upload completed cases through a worker that owns the Buildkite credential."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .ci_output import iter_artifact_files

QUEUE_ENV = "AGENTINFER_CI_ARTIFACT_QUEUE"
POLL_SECONDS = 0.2
UPLOAD_TIMEOUT = 60
# The final sweep includes shared logs and has no later opportunity to retry.
FINAL_UPLOAD_TIMEOUT = 180
MAX_UPLOAD_ARG_BYTES = 64 * 1024


@contextmanager
def upload_case_artifacts_on_exit(*roots: Path) -> Iterator[None]:
    try:
        yield
    finally:
        upload_completed_case(*roots)


def upload_completed_case(*roots: Path) -> None:
    """Send finalized case directories to the job uploader and wait for its response."""
    location = os.environ.get(QUEUE_ENV)
    if not location:
        return
    queue = Path(location)
    workspace = Path.cwd().resolve()
    try:
        scopes = [path.resolve().relative_to(workspace).as_posix() for path in roots if path.is_dir()]
        if not scopes:
            return
        request = queue / f"{uuid4().hex}.json"
        temporary = request.with_suffix(".tmp")
        temporary.write_text(json.dumps(scopes), encoding="utf-8")
        temporary.replace(request)
        finished = request.with_suffix(".done")
        deadline = time.monotonic() + UPLOAD_TIMEOUT + 5
        while not finished.exists():
            if time.monotonic() >= deadline:
                print(
                    "[artifacts] Case upload has not finished. Pending files will be checked at job exit.",
                    flush=True,
                )
                return
            time.sleep(POLL_SECONDS)
        finished.unlink()
    except (OSError, ValueError) as exc:
        print(f"[artifacts] Could not notify the case uploader ({type(exc).__name__}).", flush=True)


def _upload(
    workspace: Path, patterns: str, sent: dict[str, tuple[int, int]], scopes: tuple[Path, ...] | None = None
) -> None:
    files: dict[str, tuple[int, int]] = {}
    for path, info in iter_artifact_files(workspace, patterns):
        if scopes is not None and not any(path.is_relative_to(scope) for scope in scopes):
            continue
        relative = path.relative_to(workspace).as_posix()
        fingerprint = (info.st_size, info.st_mtime_ns)
        if "\n" not in relative and sent.get(relative) != fingerprint:
            files[relative] = fingerprint

    timeout = FINAL_UPLOAD_TIMEOUT if scopes is None else UPLOAD_TIMEOUT
    batch: list[str] = []
    batch_bytes = 0
    for relative in sorted(files):
        path_bytes = len(os.fsencode(relative)) + 1
        if batch and batch_bytes + path_bytes > MAX_UPLOAD_ARG_BYTES:
            _upload_batch(workspace, batch, timeout=timeout)
            sent.update((path, files[path]) for path in batch)
            batch = []
            batch_bytes = 0
        batch.append(relative)
        batch_bytes += path_bytes
    if batch:
        _upload_batch(workspace, batch, timeout=timeout)
        sent.update((path, files[path]) for path in batch)


def _upload_batch(workspace: Path, batch: list[str], *, timeout: int) -> None:
    subprocess.run(
        [
            "buildkite-agent",
            "artifact",
            "upload",
            "--literal",
            "--upload-skip-symlinks",
            "--delimiter",
            "\n",
            "\n".join(batch),
        ],
        cwd=workspace,
        check=True,
        timeout=timeout,
    )


def _case_scopes(workspace: Path, request: Path) -> tuple[Path, ...]:
    scopes = json.loads(request.read_bytes())
    if not isinstance(scopes, list) or not all(isinstance(path, str) for path in scopes):
        raise ValueError("Invalid artifact case request")
    resolved = tuple((workspace / path).resolve() for path in scopes)
    if not all(path != workspace and path.is_relative_to(workspace) for path in resolved):
        raise ValueError("Artifact case path must be inside the workspace")
    return resolved


def run_uploader(workspace: Path, queue: Path, patterns: str) -> None:
    workspace = workspace.resolve()
    sent: dict[str, tuple[int, int]] = {}
    while True:
        for request in sorted(queue.glob("*.json")):
            try:
                scopes = _case_scopes(workspace, request)
                if scopes:
                    print(f"--- Upload completed case artifacts for {scopes[0].name!r}", flush=True)
                    _upload(workspace, patterns, sent, scopes)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                print(
                    f"[artifacts] Case upload failed ({type(exc).__name__}). Pending files will be checked at job exit.",
                    flush=True,
                )
            request.unlink()
            request.with_suffix(".done").touch()
        if (queue / "finish").exists():
            _upload(workspace, patterns, sent)
            return
        time.sleep(POLL_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", nargs="+", type=Path, help="Request upload of completed case directories")
    args = parser.parse_args()
    if args.stage:
        upload_completed_case(*args.stage)
        return
    run_uploader(Path.cwd(), Path(os.environ[QUEUE_ENV]), os.environ["AGENTINFER_CI_ARTIFACT_PATHS"])


if __name__ == "__main__":
    main()
