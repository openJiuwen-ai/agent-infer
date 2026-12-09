# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for patch collection without a Docker daemon."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agentinfer.agentbench.benchkit.swebench import patch
from agentinfer.agentbench.benchkit.swebench.container import ContainerRuntime, ExecResult
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


class FakeRuntime:
    def __init__(self, data: bytes = b"", files: str = "a.py\n"):
        self.data = data
        self.files = files

    def exec(self, command: str, **kwargs) -> ExecResult:
        if "name-only" in command:
            return ExecResult(0, self.files, "")
        return ExecResult(0, "", "")

    def exec_bytes(self, command: str, **kwargs):
        return 0, self.data, b""


class LocalGitRuntime(ContainerRuntime):
    """Execute the patch commands against a temporary local repository."""

    def __init__(self) -> None:
        super().__init__("local-git")

    def exec(self, command: str, **kwargs) -> ExecResult:
        result = subprocess.run(
            command,
            shell=True,
            cwd=kwargs.get("workdir"),
            capture_output=True,
            text=True,
            check=False,
        )
        return ExecResult(result.returncode, result.stdout, result.stderr)

    def exec_bytes(self, command: str, **kwargs):
        result = subprocess.run(
            command,
            shell=True,
            cwd=kwargs.get("workdir"),
            capture_output=True,
            check=False,
        )
        return result.returncode, result.stdout, result.stderr


def _git(repo: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is required")
def test_capture_includes_committed_and_untracked_changes(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "agentbench@example.com")
    _git(repo, "config", "user.name", "AgentBench")
    (repo / "base.py").write_text("value = 1\n", encoding="utf-8")
    _git(repo, "add", "base.py")
    _git(repo, "commit", "-m", "base")
    runtime = LocalGitRuntime()

    base = patch.head(runtime, workdir=str(repo))
    (repo / "committed.py").write_text("fixed = True\n", encoding="utf-8")
    _git(repo, "add", "committed.py")
    _git(repo, "commit", "-m", "agent fix")
    (repo / "untracked.py").write_text("new = True\n", encoding="utf-8")

    result = patch.capture(runtime, base=base, workdir=str(repo))

    assert set(result.files) == {"committed.py", "untracked.py"}
    assert b"committed.py" in result.data
    assert b"untracked.py" in result.data


def test_capture_rejects_an_invalid_base():
    with pytest.raises(ValueError, match="invalid git base commit"):
        patch.capture(FakeRuntime(), base="HEAD; rm -rf /")


def test_capture_returns_patch_files_and_digest():
    result = patch.capture(FakeRuntime(b"diff --git a/a.py b/a.py\n", "a.py\n"))
    assert result.empty is False
    assert result.files == ("a.py",)
    assert result.bytes == len(result.data)
    assert len(result.sha256) == 64


def test_capture_marks_empty_patch():
    result = patch.capture(FakeRuntime(b"", ""))
    assert result.empty is True
    assert result.files == ()


def test_capture_rejects_oversized_patch():
    with pytest.raises(RuntimeError, match="too large"):
        patch.capture(FakeRuntime(b"x" * 10), max_bytes=5)
