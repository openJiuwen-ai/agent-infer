# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Check task sandbox arguments without requiring Linux namespaces."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentinfer.agentbench.benchkit.patch import export_task_patch, prepare_baseline
from agentinfer.agentbench.benchkit.sandbox import mount_runtime, task_cli_command
from agentinfer.agentbench.benchkit.workspace import WorkspaceProcessOwner
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.fixture
def layout(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    tools = root / "tools"
    tools.mkdir()
    for name in ("bwrap", "cli"):
        (tools / name).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tools))
    workspace = root / "workspaces/first"
    state = root / "tasks/first/home"
    for path in (workspace, state, root / "tasks/second", root / "workspaces/second"):
        path.mkdir(parents=True)
    return tools, workspace, state


def test_task_cli_isolation_and_canonical_mount_order(layout):
    tools, workspace, state = layout
    alias = tools / "alias"
    alias.symlink_to(state.parent, target_is_directory=True)
    for name in ("config", "log"):
        (alias / name).touch()
    cmd = task_cli_command(Path("cli"), workspace, state, readonly=(alias / "config",), writable=(alias / "log",))
    assert cmd[:11] == [
        str(tools / "bwrap"),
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
    start = cmd.index("--bind") - 3
    assert all(cmd[i] == "--ro-bind" for i in range(11, start, 3))
    assert "/usr" in cmd[11:start]
    config, log = str(state.parent / "config"), str(state.parent / "log")
    assert cmd[start:] == [
        "--ro-bind",
        str(tools / "cli"),
        str(tools / "cli"),
        "--bind",
        str(workspace),
        str(workspace),
        "--bind",
        str(state),
        str(state),
        "--bind",
        log,
        log,
        "--ro-bind",
        config,
        config,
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
        str(tools / "cli"),
    ]
    with pytest.raises(ValueError):
        mount_runtime([], [state.parent], (alias / "config",))


@pytest.mark.parametrize("access", ["readonly", "writable"])
def test_task_cli_rejects_foreign_files_and_symlinks(layout, access):
    tools, workspace, state = layout
    alias = state.parent / "alias"
    alias.symlink_to(tools / "cli")
    for source in (alias, tools / "cli", state):
        with pytest.raises(ValueError, match="regular file"):
            task_cli_command(Path("cli"), workspace, state, **{access: (source,)})


def test_task_cli_rejects_overlaps_and_sibling_mounts(layout):
    tools, workspace, state = layout
    alias = tools / "home"
    alias.symlink_to(state, target_is_directory=True)
    for checkout, home in [(workspace, alias), (workspace, workspace.parent), (state.parent, state)]:
        with pytest.raises(ValueError):
            task_cli_command(Path("cli"), checkout, home)
    for runtime in (workspace.parent / "second", state.parent.parent / "second", state.parent, workspace.parent):
        with pytest.raises(ValueError):
            task_cli_command(Path("cli"), workspace, state, runtime_paths=[runtime])


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("bwrap"), reason="requires Linux and bubblewrap")
def test_export_uses_the_initial_tree_and_ignores_task_git_hooks(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    baseline = tmp_path / "baseline"
    baseline.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args], cwd=workspace, check=True
        )

    git("init", "-q")
    source = workspace / "calc.py"
    source.write_text("old\n")
    git("add", ".")
    git("commit", "-qm", "initial")
    owner = WorkspaceProcessOwner()
    prepare_baseline(workspace, baseline, owner)
    source.write_text("new\n")
    git("commit", "-qam", "agent edit")
    (workspace / "extra").write_text("untracked\n")
    hook = workspace / ".git/hooks/post-index-change"
    hook.write_text("#!/bin/sh\ntouch hook-ran\n")
    hook.chmod(0o755)
    patch = export_task_patch(workspace, baseline, None, owner)
    assert b"+new" in patch and b"+untracked" in patch
    assert not (workspace / "hook-ran").exists()
    subprocess.run(["git", "apply", "--reverse", "--check"], cwd=workspace, input=patch, check=True)
