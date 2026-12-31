# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Shared workspace fixtures and patch checks for AgentBench integration tests."""

import shlex
import subprocess
import uuid
from pathlib import Path


def workspace_pair(root: Path) -> tuple[Path, Path]:
    first, second = (root / "workspaces" / task for task in ("task-a", "task-b"))
    first.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=first, check=True)
    (first / "README").write_text("task fixture\n")
    subprocess.run(["git", "add", "README"], cwd=first, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base"],
        cwd=first,
        check=True,
    )
    subprocess.run(["git", "clone", "--quiet", "--no-local", str(first), str(second)], check=True)
    for workspace in (first, second):
        (workspace / ".git/info/exclude").write_text("marker.txt\n")
        (workspace / "marker.txt").write_text(f"{uuid.uuid4().hex}\n")
        artifact_dir = root / "tasks" / workspace.name
        artifact_dir.mkdir(parents=True)
        (artifact_dir / "private-marker.txt").write_text(f"{uuid.uuid4().hex}\n")
    return first, second


def record_marker_command(workspace: Path, sibling: Path) -> str:
    """Write evidence only after the shell has checked both visibility and read permission."""
    sibling_artifact = workspace.parents[1] / "tasks" / sibling.name / "private-marker.txt"
    return (
        f'test "$(ls -1 ..)" = {shlex.quote(workspace.name)}'
        f" && test ! -r {shlex.quote(str(sibling / 'marker.txt'))}"
        f" && test ! -r {shlex.quote(str(sibling_artifact))}"
        " && cat marker.txt && cp marker.txt result.txt"
    )


def check_task_patch(workspace: Path, patch: Path, result_name: str) -> None:
    marker = (workspace / "marker.txt").read_text()
    assert (workspace / result_name).read_text() == marker
    content = patch.read_text()
    assert [line for line in content.splitlines() if line.startswith("diff --git ")] == [
        f"diff --git a/{result_name} b/{result_name}"
    ]
    assert f"+{marker}" in content
    subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=workspace, check=True)
