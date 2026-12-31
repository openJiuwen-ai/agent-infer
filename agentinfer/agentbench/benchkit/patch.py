# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Preserve the initial Git tree and export agent edits inside a separate filesystem."""

import os
from pathlib import Path

from .sandbox import system_sandbox
from .workspace import WorkspaceProcessOwner


def _git_command(
    workspace: Path, baseline: Path, *, writable_baseline: bool, plan_exclude: Path | None = None
) -> list[str]:
    workspace = workspace.resolve(strict=True)
    baseline = baseline.resolve(strict=True)
    command = system_sandbox(workspace, baseline)
    command.extend(["--ro-bind", str(workspace), "/workspace"])
    command.extend(["--bind" if writable_baseline else "--ro-bind", str(baseline), "/baseline"])
    if plan_exclude is not None:
        command.extend(["--ro-bind", str(plan_exclude.resolve(strict=True)), "/plan-exclude"])
    return [*command, "--remount-ro", "/", "--chdir", "/workspace", "--"]


def prepare_baseline(workspace: Path, baseline: Path, owner: WorkspaceProcessOwner) -> str:
    """Copy only the initial commit, with independent objects and fresh Git configuration."""
    command = _git_command(workspace, baseline, writable_baseline=True)
    result = owner.run(
        [
            *command,
            "sh",
            "-ec",
            """git clone -q --bare --no-local --depth=1 -- /workspace /baseline
if test -f /workspace/.git/info/exclude; then
    cat /workspace/.git/info/exclude >> /baseline/info/exclude
fi
exec git --git-dir=/baseline rev-parse HEAD""",
        ],
        cwd=Path("/"),
        env={"PATH": os.defpath, "HOME": "/tmp", "GIT_CONFIG_NOSYSTEM": "1"},
    )
    if result.returncode:
        raise RuntimeError(f"Task baseline capture failed: {result.stderr.decode(errors='replace')}")
    return result.stdout.decode("ascii").strip()


def export_task_patch(
    workspace: Path, baseline: Path, plan_exclude: Path | None, owner: WorkspaceProcessOwner
) -> bytes:
    """Use the immutable baseline with a private index; return Git's exact patch bytes."""
    command = _git_command(workspace, baseline, writable_baseline=False, plan_exclude=plan_exclude)
    result = owner.run(
        [
            *command,
            "sh",
            "-ec",
            "mkdir /tmp/objects && git read-tree HEAD"
            f" && git -c core.excludesFile={'/plan-exclude' if plan_exclude else '/dev/null'} add -N -A"
            " && exec git diff --no-ext-diff --no-textconv --binary HEAD",
        ],
        cwd=Path("/"),
        env={
            "PATH": os.defpath,
            "HOME": "/tmp",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_DIR": "/baseline",
            "GIT_WORK_TREE": "/workspace",
            "GIT_INDEX_FILE": "/tmp/index",
            "GIT_OBJECT_DIRECTORY": "/tmp/objects",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES": "/baseline/objects",
        },
    )
    if result.returncode:
        raise RuntimeError(f"Task patch export failed: {result.stderr.decode(errors='replace')}")
    return result.stdout
