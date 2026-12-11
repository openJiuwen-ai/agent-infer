# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import runpy
import subprocess
import tarfile
from pathlib import Path

import pytest

from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def uploader():
    return runpy.run_path(str(REPO / ".buildkite/upload-live-test-artifacts.py"))


def test_live_artifacts_include_only_new_or_changed_allowed_files(tmp_path, monkeypatch, uploader):
    logs = tmp_path / "run"
    logs.mkdir()
    stdout = logs / "stdout.log"
    stdout.write_bytes(b"first line\n")
    (logs / "result.json").write_text("{}", encoding="utf-8")
    (logs / "unlisted.txt").write_text("not in the allowlist", encoding="utf-8")

    def uploaded_files(command, *, cwd, check, timeout):
        assert check
        assert command[:4] == ["buildkite-agent", "artifact", "upload", "--upload-skip-symlinks"]
        with tarfile.open(cwd / command[-1]) as archive:
            snapshots.append({member.name: archive.extractfile(member).read() for member in archive})

    snapshots = []
    monkeypatch.setattr(subprocess, "run", uploaded_files)
    patterns = list(uploader["expand_braces"]("run/**/*.{log,json}"))
    sent = {}
    uploader["snapshot"](tmp_path, patterns, sent)
    uploader["snapshot"](tmp_path, patterns, sent)
    stdout.write_bytes(b"first line\nsecond line\n")
    uploader["snapshot"](tmp_path, patterns, sent)

    assert snapshots == [
        {"run/result.json": b"{}", "run/stdout.log": b"first line\n"},
        {"run/stdout.log": b"first line\nsecond line\n"},
    ]
    assert not list((tmp_path / uploader["ARTIFACT_DIR"]).iterdir())


def test_failed_live_upload_keeps_snapshot_files_eligible_for_retry(tmp_path, monkeypatch, uploader):
    (tmp_path / "stdout.log").touch()
    attempted = []

    def upload(command, *, cwd, check, timeout):
        attempted.append(command[-1])
        if len(attempted) == 1:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", upload)
    sent = {}
    with pytest.raises(subprocess.CalledProcessError):
        uploader["snapshot"](tmp_path, ["*.log"], sent)
    uploader["snapshot"](tmp_path, ["*.log"], sent)
    uploader["snapshot"](tmp_path, ["*.log"], sent)

    assert set(sent) == {Path("stdout.log")}
    assert len(set(attempted)) == 2
    assert not list((tmp_path / uploader["ARTIFACT_DIR"]).iterdir())
