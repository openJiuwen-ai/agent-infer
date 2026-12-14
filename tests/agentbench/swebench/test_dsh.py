# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for DSH package injection, prompt delivery and deadline marking."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.swebench import dsh
from agentinfer.agentbench.benchkit.swebench.container import ContainerRuntime, ContainerTimeout, ExecResult
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


class FakeRuntime(ContainerRuntime):
    def __init__(self, result: ExecResult | None = None, outer: str = "", child: str = "") -> None:
        super().__init__("fake")
        self.environment = None
        self.command = ""
        self.copied: list[tuple[Path, str]] = []
        self.result = result or ExecResult(0, "", "")
        self.outer, self.child = outer, child

    def copy_in(self, source: Path, destination: str, **kwargs) -> None:
        self.copied.append((Path(source), destination))

    def copy_dir_contents(self, source: Path, destination: str, **kwargs) -> None:
        self.copied.append((Path(source), destination))

    def copy_out(self, source: str, destination: Path, **kwargs) -> None:
        pass

    def exec(self, command: str, *, timeout: float, environment=None, workdir=None, user: str = "root"):
        self.command, self.environment = command, environment
        if "node --version && dsh --version" in command:
            return ExecResult(0, f"v24.0.0\n{dsh.DSH_VERSION}\n", "")
        return ExecResult(self.result.returncode, self.result.stdout, self.outer + dsh._STDERR_BOUNDARY + self.child)


def test_setup_copies_only_the_needed_dsh_tree_and_versions(tmp_path):
    root = tmp_path / "npm"
    nested = root / "node_modules" / "@deepseek-ai" / "dsh"
    (nested / "lib").mkdir(parents=True)
    (nested / "lib" / "bin.js").touch()
    (root / ".npmrc").write_text("token=secret\n")
    (root / ".git").mkdir()
    node = tmp_path / "node"
    node.touch()
    runtime = FakeRuntime()

    setup = dsh.setup(runtime, node_executable=node, dsh_package=root)

    assert (root / "node_modules", "/opt/agentbench-dsh/node_modules") in runtime.copied
    assert all(".npmrc" not in str(source) and ".git" not in str(source) for source, _ in runtime.copied)
    assert setup.dsh_version == dsh.DSH_VERSION

    package = tmp_path / "pkg"
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "bin.js").touch()
    runtime = FakeRuntime()
    dsh.setup(runtime, node_executable=node, dsh_package=package)
    assert (package, "/opt/agentbench-dsh") in runtime.copied


def test_setup_rejects_an_exhausted_task_deadline(tmp_path):
    node, package = tmp_path / "node", tmp_path / "pkg"
    node.touch()
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "bin.js").touch()

    with pytest.raises(ContainerTimeout, match="task deadline expired"):
        dsh.setup(FakeRuntime(), node_executable=node, dsh_package=package, deadline=time.monotonic() - 1)


def test_run_uses_only_the_outer_deadline_marker(tmp_path):
    inner = FakeRuntime(ExecResult(124, "", ""), child="timeout: sending signal TERM to command 'dsh'")
    outer = FakeRuntime(ExecResult(137, "", ""), outer="timeout: sending signal TERM to command 'sh'")

    result = dsh.run(
        inner, artifact_dir=tmp_path, profile=SimpleNamespace(), session_id="s", timeout=60, workdir="/testbed"
    )
    assert result.deadline_triggered is False
    assert result.stderr == inner.child

    result = dsh.run(
        outer, artifact_dir=tmp_path, profile=SimpleNamespace(), session_id="s", timeout=60, workdir="/testbed"
    )
    assert result.deadline_triggered is True


def test_stop_dsh_signals_the_recorded_process_group_without_matching_itself(monkeypatch):
    class RecordingRuntime(FakeRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.commands: list[str] = []

        def exec(self, command, *, timeout, environment=None, workdir=None, user="root"):
            self.commands.append(command)
            return ExecResult(0, "", "")

    monkeypatch.setattr(dsh.time, "sleep", lambda _seconds: None)
    runtime = RecordingRuntime()

    dsh._stop_dsh(runtime)

    assert len(runtime.commands) == 2
    term, kill = runtime.commands
    assert "/tmp/agentbench-dsh.pgid" in term
    assert "kill -TERM -- " in term
    assert "kill -KILL -- " in kill
    assert "pkill -TERM -f '[d]sh -- profile headless'" in term
    assert "pkill -KILL -f '[d]sh -- profile headless'" in kill


def test_container_dsh_runs_unconfined_and_reads_the_prompt_from_stdin(tmp_path):
    runtime = FakeRuntime()
    task = Task("django__django-11066", "django/django", "base", "problem")

    profile, prompt = dsh.prepare_home(
        runtime,
        task=task,
        artifact_dir=tmp_path,
        proxy_url="http://127.0.0.1:1234",
        model="model",
        profile_name="single",
        session_id="session",
        context_window=1024,
        max_tokens=128,
    )
    dsh.run(runtime, artifact_dir=tmp_path, profile=profile, session_id="session", timeout=10, workdir="/testbed")

    snapshot = json.loads((tmp_path / "dsh-settings-snapshot.json").read_text())
    assert ("envs/testbed" in prompt, snapshot["permission_mode"]) == (True, dsh.CONTAINER_PERMISSION_MODE)
    assert runtime.environment["DSH_PERMISSION_MODE"] == "danger-full-access"
    assert "--json" in runtime.command and "prompt.txt" in runtime.command
    # The recorded process group and the injected Node binary must both come
    # before any conda toolchain inside the image.
    assert "/proc/$$/stat" in runtime.command and "/tmp/agentbench-dsh.pgid" in runtime.command
    assert runtime.command.index(f"{dsh.REMOTE_NODE_DIR}:") < runtime.command.index("/opt/miniconda3/envs/testbed/bin")
