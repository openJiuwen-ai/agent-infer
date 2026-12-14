# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Verify DSH runtime preflight requirements."""

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from agentinfer.agentbench.agents.dsh.runtime import DshRuntime, _probe_sandbox, _runtime_report
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def test_dsh_preflight_requires_zstandard(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_name: str) -> object:
        raise ImportError("missing")

    monkeypatch.setattr("agentinfer.agentbench.agents.dsh.runtime.importlib.import_module", missing)

    with pytest.raises(RuntimeError, match="DSH requires the Python package 'zstandard'"):
        asyncio.run(DshRuntime().preflight(Path("dsh")))


@pytest.mark.parametrize("command", [(), ("/office/bin/python", "/office/probe.py", ".")])
def test_dsh_preflight_functionally_probes_native_sandbox(monkeypatch: pytest.MonkeyPatch, command) -> None:
    path = Path("/resolved/dsh")
    check = AsyncMock(return_value=path)
    probe = Mock(return_value={"sandbox": "full"})
    outputs = iter(("0.2.1-rc.2", '{"node":"24.0.0","packages":{}}', "--json --session-id stdin", ""))

    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, next(outputs), "")

    monkeypatch.setattr("agentinfer.agentbench.agents.dsh.runtime._require_zstandard", lambda: None)
    monkeypatch.setattr("agentinfer.agentbench.agents.dsh.runtime.check_executable_output", check)
    monkeypatch.setattr("agentinfer.agentbench.agents.dsh.runtime._probe_sandbox", probe)
    monkeypatch.setattr(subprocess, "run", run)

    asyncio.run(DshRuntime().preflight(Path("dsh"), sandbox_command=command))

    check.assert_awaited_once_with("dsh", ["--help"], label="Agent", expected=("--profile", "--patch", "--dump-config"))
    probe.assert_called_once_with(path, command)


def test_sandbox_probe_uses_installed_dsh_package(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    executable = tmp_path / "dsh"
    executable.write_text("", encoding="utf-8")
    calls: list[tuple[list[str], dict]] = []

    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, b'{"sandbox":"full"}', b"")

    monkeypatch.setattr("agentinfer.agentbench.agents.dsh.runtime.subprocess.run", run)

    _probe_sandbox(executable.resolve())

    command, kwargs = calls[0]
    assert command == ["node", "--input-type=module", "-", str(executable.resolve())]
    assert b"await ctx.sandbox.confine" in kwargs["input"]
    assert b"workspace-write" in kwargs["input"]
    assert kwargs["timeout"] == 20


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is needed to execute the sandbox probe")
def test_sandbox_probe_runs_custom_command_without_mixing_stdout(tmp_path: Path) -> None:
    executable = tmp_path / "dsh"
    executable.touch()
    modules = tmp_path / "node_modules/@deepseek-ai"
    modules.mkdir(parents=True)
    (modules / "cordis.js").write_text(
        """exports.Context = class {
  async plugin() {}
  sandbox = { confine: async argv => ({ argv, enforcement: "full" }) };
  fiber = { dispose: async () => {} };
};
"""
    )
    (modules / "dsh-sandbox-local.js").write_text("exports.LocalSandboxProvider = {};")
    command = (sys.executable, "-c", "print('diagnostic')")
    report = _probe_sandbox(executable, command)
    assert report == {"sandbox": "full", "sandbox_command": list(command[:2])}
    with pytest.raises(RuntimeError, match="diagnostic"):
        _probe_sandbox(executable, (*command[:2], "print('diagnostic'); raise SystemExit(1)"))


def test_sandbox_probe_rejects_failed_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    executable = tmp_path / "dsh"
    executable.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "agentinfer.agentbench.agents.dsh.runtime.subprocess.run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 1, b"", b"sandbox unavailable"),
    )

    with pytest.raises(RuntimeError, match="sandbox unavailable"):
        _probe_sandbox(executable.resolve())


@pytest.mark.parametrize("version", ["0.2.0-rc.2", "0.2.1-rc.3", "not-a-version"])
def test_preflight_rejects_unsupported_version_before_loading_plugins(monkeypatch, tmp_path, version):
    executable = tmp_path / "dsh"
    executable.touch()
    monkeypatch.setattr(
        "agentinfer.agentbench.agents.dsh.runtime.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, version, ""),
    )
    with pytest.raises(RuntimeError, match="expected=0.2.1-rc.2"):
        _runtime_report(executable.resolve())
