# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Linux filesystem isolation for AgentBench task processes."""

import shutil
from collections.abc import Sequence
from pathlib import Path


def system_sandbox(*task_paths: Path) -> list[str]:
    """Start an empty Linux filesystem with read-only system tools and private namespaces."""
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("AgentBench workspace isolation requires bubblewrap (bwrap)")
    command = [
        bwrap,
        "--die-with-parent",
        "--unshare-all",
        "--cap-drop",
        "ALL",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    runtime_paths = [
        Path(p)
        for p in (
            "/usr",
            "/bin",
            "/sbin",
            "/lib",
            "/lib64",
            "/etc/ld.so.cache",
            "/etc/hosts",
            "/etc/resolv.conf",
            "/etc/nsswitch.conf",
            "/etc/passwd",
            "/etc/group",
            "/etc/alternatives",
            "/etc/ssl/certs",
        )
        if Path(p).exists()
    ]
    mount_runtime(command, runtime_paths, task_paths)
    return command


def mount_runtime(command: list[str], runtime_paths: Sequence[Path], task_paths: tuple[Path, ...]) -> None:
    task_paths = tuple(p.resolve() for p in task_paths)
    for path in dict.fromkeys(runtime_paths):
        source = path.resolve(strict=True)
        if not path.is_absolute() or any(p.is_relative_to(source) for p in task_paths):
            raise ValueError(f"Read-only runtime path must be separate from task data: {path}")
        command.extend(["--ro-bind", str(source), str(path)])


def task_cli_command(
    executable: Path,
    workspace: Path,
    state: Path,
    *,
    runtime_paths: Sequence[Path] = (),
    readonly: tuple[Path, ...] = (),
    writable: tuple[Path, ...] = (),
) -> list[str]:
    """Launch a CLI with its own checkout, private state and explicit runtime dependencies."""
    if state.is_symlink():
        raise ValueError(f"Agent state must be a task-owned directory: {state}")
    workspace = workspace.resolve(strict=True)
    state = state.resolve(strict=True)
    if state.is_relative_to(workspace) or workspace.is_relative_to(state):
        raise ValueError("Agent workspace and runtime state must be separate")
    for entry in (*readonly, *writable):
        if entry.is_symlink() or not entry.is_file() or entry.parent.resolve() != state.parent:
            raise ValueError(f"Expected a regular file in this task's artifact directory: {entry}")
    readonly = tuple(entry.resolve(strict=True) for entry in readonly)
    writable = tuple(entry.resolve(strict=True) for entry in writable)
    task_paths = (workspace, state, *readonly, *writable)
    command = system_sandbox(*task_paths)
    launcher = shutil.which(str(executable))
    if not launcher:
        raise FileNotFoundError(f"Agent executable not found: {executable}")
    path = Path(launcher).resolve(strict=True)
    # An npm installation outside the system runtime also needs its package
    # files and bundled dependencies, alongside the executable itself.
    package = next(
        (p for p in path.parents if p.parent.name.startswith("@") and p.parent.parent.name == "node_modules"), None
    )
    runtime_paths = [*runtime_paths, package or path]
    for entry in runtime_paths:
        source = entry.resolve(strict=True)
        if source.is_relative_to(workspace.parent) or source.is_relative_to(state.parent.parent):
            raise ValueError(f"Cannot expose task data as a runtime path: {entry}")
    mount_runtime(command, runtime_paths, task_paths)
    for entry in (workspace, state, *writable):
        command.extend(["--bind", str(entry), str(entry)])
    for entry in readonly:
        command.extend(["--ro-bind", str(entry), str(entry)])
    command.extend(
        [
            "--share-net",
            "--setenv",
            "HOME",
            str(state),
            "--setenv",
            "TMPDIR",
            "/tmp",
            "--remount-ro",
            "/",
            "--chdir",
            str(workspace),
            "--",
            str(path),
        ]
    )
    return command
