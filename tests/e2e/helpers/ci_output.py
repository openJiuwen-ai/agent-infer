# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Print bounded excerpts from diagnostic logs without changing CI results."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

LOG_TAIL_BYTES = 8 * 1024
LOG_TAIL_LINES = 30


def print_log_tail(label: str, stream: BinaryIO) -> None:
    size = stream.seek(0, os.SEEK_END)
    stream.seek(max(0, size - LOG_TAIL_BYTES))
    lines = stream.read(LOG_TAIL_BYTES).decode("utf-8", errors="replace").splitlines()
    if lines:
        print(f"--- {label}", flush=True)
        print("\n".join(f"  | {line}" for line in lines[-LOG_TAIL_LINES:]), flush=True)


def _expand_braces(pattern: str) -> Iterator[str]:
    prefix, opening, rest = pattern.partition("{")
    choices, closing, suffix = rest.partition("}")
    if not (opening and closing):
        yield pattern
        return
    for choice in choices.split(","):
        yield from _expand_braces(prefix + choice + suffix)


def iter_artifact_files(root: Path, patterns: str) -> Iterator[tuple[Path, os.stat_result]]:
    for pattern in patterns.splitlines():
        for expanded in _expand_braces(pattern):
            if not expanded:
                continue
            for path in root.glob(expanded):
                try:
                    if path.resolve(strict=True) != path:
                        continue
                    info = path.stat()
                except (OSError, RuntimeError):
                    continue
                if stat.S_ISREG(info.st_mode):
                    yield path, info


def _log_group(path: Path) -> str | None:
    if "vllm-logs" in path.parts and path.suffix == ".log":
        return "vLLM"
    if path.name == "proxy.stderr.log":
        return "proxy stderr"
    if path.name.endswith(("-error.log", ".stderr.log", ".stderr")):
        return "worker or scoring stderr"
    return None


def print_failure_logs(root: Path, patterns: str) -> None:
    root = root.resolve()
    latest: dict[str, tuple[int, Path]] = {}
    for path, info in iter_artifact_files(root, patterns):
        group = _log_group(path)
        if group is None or not info.st_size:
            continue
        candidate = (info.st_mtime_ns, path)
        if group not in latest or candidate > latest[group]:
            latest[group] = candidate

    for group, (_, path) in sorted(latest.items()):
        try:
            with path.open("rb") as stream:
                print_log_tail(f"{group} | {path.relative_to(root)}", stream)
        except OSError:
            continue


if __name__ == "__main__":
    print_failure_logs(Path.cwd(), os.environ.get("AGENTINFER_CI_ARTIFACT_PATHS", ""))
