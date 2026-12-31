# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Check task sandbox arguments without requiring Linux namespaces."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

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


def test_task_cli_mounts_only_the_launchers_scoped_npm_package(layout):
    tools, workspace, state = layout
    package = tools / "node_modules/@scope/pkg"
    launcher = package / "bin/cli.js"
    launcher.parent.mkdir(parents=True)
    launcher.touch(mode=0o755)
    (tools / "npm-cli").symlink_to(launcher)

    cmd = task_cli_command(Path("npm-cli"), workspace, state)
    mounts = [
        cmd[i : i + 3]
        for i, arg in enumerate(cmd)
        if arg in {"--ro-bind", "--bind"} and cmd[i + 1].startswith(str(tools))
    ]
    assert mounts == [["--ro-bind", str(package), str(package)]]
    assert cmd[-1] == str(launcher)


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


@pytest.mark.parametrize("exclude_plan", [False, True])
def test_sandboxed_git_capture_and_export(layout, exclude_plan):
    tools, workspace, state = layout
    baseline = state.parent / "baseline"
    baseline.mkdir()
    plan = state.parent / "plan"
    plan.write_text("/.zcode/plans/\n")
    owner = Mock(spec=WorkspaceProcessOwner)
    owner.run.side_effect = [
        subprocess.CompletedProcess([], 0, b"abc123\n"),
        subprocess.CompletedProcess([], 0, b"diff\xff\n"),
    ]

    assert prepare_baseline(workspace, baseline, owner) == "abc123"
    assert export_task_patch(workspace, baseline, plan if exclude_plan else None, owner) == b"diff\xff\n"

    capture, export = owner.run.call_args_list
    common_env = {"PATH": os.defpath, "HOME": "/tmp", "GIT_CONFIG_NOSYSTEM": "1"}
    assert capture.kwargs["env"] == common_env
    assert export.kwargs["env"] == {
        **common_env,
        "GIT_DIR": "/baseline",
        "GIT_WORK_TREE": "/workspace",
        "GIT_INDEX_FILE": "/tmp/index",
        "GIT_OBJECT_DIRECTORY": "/tmp/objects",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES": "/baseline/objects",
    }
    for call in (capture, export):
        cmd = call.args[0]
        assert cmd[0] == str(tools / "bwrap")
        assert "--unshare-all" in cmd and "--share-net" not in cmd
        assert call.kwargs["cwd"] == Path("/")
        mounts = [
            "--ro-bind",
            str(workspace),
            "/workspace",
            "--bind" if call is capture else "--ro-bind",
            str(baseline),
            "/baseline",
        ]
        if call is export and exclude_plan:
            mounts.extend(["--ro-bind", str(plan), "/plan-exclude"])
        assert cmd[cmd.index("/workspace") - 2 : -1] == [
            *mounts,
            "--remount-ro",
            "/",
            "--chdir",
            "/workspace",
            "--",
            "sh",
            "-ec",
        ]
    assert "git clone -q --bare --no-local --depth=1 -- /workspace /baseline" in capture.args[0][-1]
    script = export.args[0][-1]
    exclude = "/plan-exclude" if exclude_plan else "/dev/null"
    assert f"git -c core.excludesFile={exclude} add -N -A" in script
    assert script.endswith("git diff --no-ext-diff --no-textconv --binary HEAD")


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
