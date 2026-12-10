# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for the DSH container permission mode and stdin prompt delivery."""

from __future__ import annotations

import json
from pathlib import Path

from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.swebench import dsh
from agentinfer.agentbench.benchkit.swebench.container import ContainerRuntime, ExecResult
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


class FakeRuntime(ContainerRuntime):
    def __init__(self) -> None:
        super().__init__("fake")
        self.environment: dict[str, str] | None = None
        self.command = ""

    def copy_in(self, source: Path, destination: str) -> None:
        pass

    def copy_out(self, source: str, destination: Path, *, timeout: float = 600.0) -> None:
        pass

    def exec(
        self,
        command: str,
        *,
        timeout: float,
        environment=None,
        workdir=None,
        user: str = "root",
    ) -> ExecResult:
        self.command = command
        self.environment = environment
        return ExecResult(0, "", "")


class SetupRuntime(FakeRuntime):
    def __init__(self) -> None:
        super().__init__()
        self.copied: list[tuple[Path, str]] = []

    def copy_dir_contents(self, source: Path, destination: str) -> None:
        self.copied.append((Path(source), destination))

    def exec(
        self,
        command: str,
        *,
        timeout: float,
        environment=None,
        workdir=None,
        user: str = "root",
    ) -> ExecResult:
        self.command = command
        if "node --version && dsh --version" in command:
            return ExecResult(0, f"v24.0.0\n{dsh.DSH_VERSION}\n", "")
        return ExecResult(0, "", "")


def test_setup_copies_only_the_npm_dependency_tree(tmp_path: Path):
    root = tmp_path / "npm"
    nested = root / "node_modules" / "@deepseek-ai" / "dsh"
    (nested / "lib").mkdir(parents=True)
    (nested / "lib" / "bin.js").write_text("", encoding="utf-8")
    (root / "node_modules" / "hoisted").mkdir()
    (root / ".npmrc").write_text("token=secret\n", encoding="utf-8")
    (root / ".git").mkdir()
    node = tmp_path / "node"
    node.write_text("", encoding="utf-8")
    runtime = SetupRuntime()

    setup = dsh.setup(runtime, node_executable=node, dsh_package=root)

    assert runtime.copied == [(root / "node_modules", "/opt/agentbench-dsh/node_modules")]
    assert all(".npmrc" not in str(source) for source, _destination in runtime.copied)
    assert setup.dsh_version == dsh.DSH_VERSION


def test_setup_copies_a_package_directory(tmp_path: Path):
    package = tmp_path / "pkg"
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "bin.js").write_text("", encoding="utf-8")
    node = tmp_path / "node"
    node.write_text("", encoding="utf-8")
    runtime = SetupRuntime()

    dsh.setup(runtime, node_executable=node, dsh_package=package)

    assert runtime.copied == [(package, "/opt/agentbench-dsh")]


def test_deadline_triggered_requires_timeout_evidence():
    assert dsh.deadline_triggered(ExecResult(124, "", "")) is True
    assert dsh.deadline_triggered(ExecResult(137, "", "")) is False
    assert dsh.deadline_triggered(ExecResult(137, "", "timeout: sending signal KILL to command 'dsh'")) is True


def test_container_dsh_runs_unconfined_and_reads_prompt_from_stdin(tmp_path: Path):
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
    assert "envs/testbed" in prompt
    snapshot = json.loads((tmp_path / "dsh-settings-snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["permission_mode"] == dsh.CONTAINER_PERMISSION_MODE

    dsh.run(runtime, artifact_dir=tmp_path, profile=profile, session_id="session", timeout=10, workdir="/testbed")

    assert runtime.environment is not None
    assert runtime.environment["DSH_PERMISSION_MODE"] == "danger-full-access"
    assert "--json" in runtime.command
    assert "prompt.txt" in runtime.command
    assert "envs/testbed/bin" in runtime.command
