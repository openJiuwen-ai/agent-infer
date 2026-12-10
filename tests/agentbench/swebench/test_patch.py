# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for patch collection without a Docker daemon."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import time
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

    def exec_bytes_bounded(self, command: str, **kwargs):
        limit = kwargs.get("max_bytes", len(self.data))
        return 0, self.data[:limit], b"", len(self.data) > limit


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

    def exec_bytes_bounded(self, command: str, **kwargs):
        code, stdout, stderr = self.exec_bytes(command, **kwargs)
        limit = kwargs.get("max_bytes", len(stdout))
        return code, stdout[:limit], stderr, len(stdout) > limit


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


def test_capture_rejects_an_expired_cleanup_deadline():
    with pytest.raises(patch.CleanupTimeout):
        patch.capture(FakeRuntime(), deadline=time.monotonic() - 1)


def test_capture_recomputes_the_cleanup_budget_before_each_git_step():
    seen = []

    class RecordingRuntime(FakeRuntime):
        def exec(self, command, **kwargs):
            seen.append(kwargs["timeout"])
            return super().exec(command, **kwargs)

        def exec_bytes_bounded(self, command, **kwargs):
            seen.append(kwargs["timeout"])
            return super().exec_bytes_bounded(command, **kwargs)

    patch.capture(RecordingRuntime(), deadline=time.monotonic() + 30)

    assert len(seen) == 3
    assert all(0 < value <= 30 for value in seen)


def test_capture_maps_a_docker_timeout_to_cleanup_timeout():
    class TimeoutRuntime(FakeRuntime):
        def exec(self, command, **kwargs):
            raise patch.ContainerTimeout("timed out")

    with pytest.raises(patch.CleanupTimeout):
        patch.capture(TimeoutRuntime(), deadline=time.monotonic() + 30)


def test_capture_keeps_the_diff_when_name_only_times_out():
    class NameTimeoutRuntime(FakeRuntime):
        def exec(self, command, **kwargs):
            if "name-only" in command:
                raise patch.ContainerTimeout("name-only timed out")
            return super().exec(command, **kwargs)

    result = patch.capture(NameTimeoutRuntime(b"diff --git a/f.py b/f.py\n"))

    assert result.data.startswith(b"diff --git")
    assert result.files == ()
    assert any("name-only" in warning for warning in result.warnings)


def test_capture_keeps_diff_if_budget_expires_before_file_list(monkeypatch):
    clock = [0.0]

    class ExpiringRuntime(FakeRuntime):
        def exec_bytes_bounded(self, command, **kwargs):
            clock[0] = 5
            return super().exec_bytes_bounded(command, **kwargs)

    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    data = b"diff --git a/f.py b/f.py\n"
    result = patch.capture(ExpiringRuntime(data), deadline=5)
    assert result.data == data
    assert result.sha256 == hashlib.sha256(data).hexdigest()
    assert result.files == ()
    assert "cleanup budget expired" in result.warnings[0]


def test_validate_base_accepts_head_or_its_parent():
    class Runtime:
        def __init__(self, parent: str) -> None:
            self.parent = parent

        def exec(self, command, **kwargs):
            return ExecResult(0, self.parent, "")

    head = "a" * 40
    expected = "b" * 40
    patch.validate_base(Runtime("c" * 40), head=head, expected=head)
    patch.validate_base(Runtime(expected), head=head, expected=expected)
    with pytest.raises(RuntimeError, match="not based on task base commit"):
        patch.validate_base(Runtime("c" * 40), head=head, expected=expected)


def test_run_bounded_stops_reading_after_the_limit():
    from agentinfer.agentbench.benchkit.swebench.container import _run_bounded

    code, stdout, stderr, truncated = _run_bounded(
        [sys.executable, "-c", "import sys; sys.stdout.write('x' * 200000)"],
        timeout=30,
        max_bytes=1024,
    )

    assert code != 0
    assert truncated is True
    assert len(stdout) <= 1024


def test_run_bounded_reports_overflow_while_the_child_holds_the_pipe():
    from agentinfer.agentbench.benchkit.swebench.container import _run_bounded

    code, stdout, _stderr, truncated = _run_bounded(
        [sys.executable, "-c", "import sys, time; sys.stdout.write('x' * 4097); sys.stdout.flush(); time.sleep(30)"],
        timeout=10,
        max_bytes=4096,
    )

    assert truncated is True
    assert len(stdout) <= 4096
