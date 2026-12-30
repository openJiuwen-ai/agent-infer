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
from agentinfer.agentbench.benchkit.swebench.container import ContainerRuntime, ExecResult, _run_bounded
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


class FakeRuntime(ContainerRuntime):
    def __init__(self, data: bytes = b"", files: str = "a.py\n", *, fail: str | None = None) -> None:
        super().__init__("fake")
        self.data, self.files, self.fail = data, files, fail

    def exec(self, command: str, **kwargs) -> ExecResult:
        if self.fail and self.fail in command:
            raise patch.ContainerTimeout("timed out")
        return ExecResult(0, self.files if "name-only" in command else "", "")

    def exec_bytes_bounded(self, command: str, **kwargs):
        limit = kwargs.get("max_bytes", len(self.data))
        return 0, self.data[:limit], b"", len(self.data) > limit


class LocalGitRuntime(FakeRuntime):
    """Execute the patch commands against a temporary local repository."""

    def exec(self, command: str, **kwargs) -> ExecResult:
        result = subprocess.run(command, shell=True, cwd=kwargs.get("workdir"), capture_output=True, text=True)
        return ExecResult(result.returncode, result.stdout, result.stderr)

    def exec_bytes_bounded(self, command: str, **kwargs):
        result = subprocess.run(command, shell=True, cwd=kwargs.get("workdir"), capture_output=True)
        limit = kwargs.get("max_bytes", len(result.stdout))
        return result.returncode, result.stdout[:limit], result.stderr, len(result.stdout) > limit


def _git(repo: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is required")
def test_capture_includes_committed_and_untracked_changes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "agentbench@example.com")
    _git(repo, "config", "user.name", "AgentBench")
    (repo / "base.py").write_text("value = 1\n")
    _git(repo, "add", "base.py")
    _git(repo, "commit", "-m", "base")
    runtime = LocalGitRuntime()

    base = patch.head(runtime, workdir=str(repo))
    (repo / "committed.py").write_text("fixed = True\n")
    _git(repo, "add", "committed.py")
    _git(repo, "commit", "-m", "agent fix")
    (repo / "untracked.py").write_text("new = True\n")

    result = patch.capture(runtime, base=base, workdir=str(repo))

    assert set(result.files) == {"committed.py", "untracked.py"}
    assert b"committed.py" in result.data and b"untracked.py" in result.data


@pytest.mark.parametrize("case", ["empty", "digest", "oversized", "invalid_base", "expired_deadline"])
def test_capture_outcomes(case):
    if case == "empty":
        result = patch.capture(FakeRuntime(b"", ""))
        assert (result.empty, result.files) == (True, ())
    elif case == "digest":
        data = b"diff --git a/a.py b/a.py\n"
        result = patch.capture(FakeRuntime(data, "a.py\n"))
        assert (result.files, result.bytes, result.sha256) == (("a.py",), len(data), hashlib.sha256(data).hexdigest())
    elif case == "oversized":
        with pytest.raises(RuntimeError, match="too large"):
            patch.capture(FakeRuntime(b"x" * 10), max_bytes=5)
    elif case == "invalid_base":
        with pytest.raises(ValueError, match="invalid git base commit"):
            patch.capture(FakeRuntime(), base="HEAD; rm -rf /")
    else:
        with pytest.raises(patch.CleanupTimeout):
            patch.capture(FakeRuntime(), deadline=time.monotonic() - 1)


def test_capture_keeps_the_diff_when_name_only_times_out():
    result = patch.capture(FakeRuntime(b"diff --git a/f.py b/f.py\n", fail="name-only"))

    assert result.data.startswith(b"diff --git")
    assert result.files == ()
    assert any("name-only" in warning for warning in result.warnings)


def test_validate_base_accepts_head_or_its_parent():
    class Runtime:
        def __init__(self, parent: str) -> None:
            self.parent = parent

        def exec(self, command: str, **kwargs):
            return ExecResult(0, self.parent, "")

    head, expected = "a" * 40, "b" * 40
    patch.validate_base(Runtime("c" * 40), head=head, expected=head)
    patch.validate_base(Runtime(expected), head=head, expected=expected)
    with pytest.raises(RuntimeError, match="not based on task base commit"):
        patch.validate_base(Runtime("c" * 40), head=head, expected=expected)


def test_run_bounded_stops_reading_as_soon_as_the_limit_is_crossed():
    # The child keeps the pipe open after writing one byte past the limit; a
    # blocking full-buffer read would wait for the timeout instead of reporting.
    code, stdout, _stderr, truncated = _run_bounded(
        [sys.executable, "-c", "import sys, time; sys.stdout.write('x' * 4097); sys.stdout.flush(); time.sleep(30)"],
        timeout=10,
        max_bytes=4096,
    )

    assert code != 0
    assert truncated is True
    assert len(stdout) <= 4096
