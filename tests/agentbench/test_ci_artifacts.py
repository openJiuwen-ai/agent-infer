# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Verify case artifacts are sent before the parent job exits."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.helpers import ci_artifacts
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

REPO = Path(__file__).resolve().parents[2]
_WORKER = """
import json
import os
from pathlib import Path

from tests.e2e.helpers import ci_artifacts

def upload(command, **kwargs):
    assert os.environ["BUILDKITE_AGENT_ACCESS_TOKEN"] == "test-token"
    assert command[0:5] == ["buildkite-agent", "artifact", "upload", "--literal", "--upload-skip-symlinks"]
    with Path("uploads.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(command[-1].splitlines()) + "\\n")

ci_artifacts.subprocess.run = upload
ci_artifacts.main()
"""


@pytest.mark.parametrize("finish_job", [False, True])
def test_completed_case_upload_precedes_job_exit(tmp_path, monkeypatch, finish_job):
    queue = tmp_path / "queue"
    queue.mkdir()
    first = tmp_path / "run/claude"
    first.mkdir(parents=True)
    (first / "summary.json").write_text("{}", encoding="utf-8")
    (first / "private.txt").touch()
    second = tmp_path / "run/dsh"
    second.mkdir()
    (second / "summary.json").write_text("{}", encoding="utf-8")
    (tmp_path / "run/pytest.log").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(ci_artifacts.QUEUE_ENV, str(queue))
    monkeypatch.delenv("BUILDKITE_AGENT_ACCESS_TOKEN", raising=False)
    env = dict(
        os.environ, BUILDKITE_AGENT_ACCESS_TOKEN="test-token", AGENTINFER_CI_ARTIFACT_PATHS="run/**/*.{json,log}"
    )
    env["PYTHONPATH"] = os.pathsep.join(value for value in (str(REPO), env.get("PYTHONPATH")) if value)
    with subprocess.Popen([sys.executable, "-c", _WORKER], cwd=tmp_path, env=env) as process:
        try:
            ci_artifacts.upload_completed_case(first)
            log = tmp_path / "uploads.jsonl"
            assert json.loads(log.read_text(encoding="utf-8")) == ["run/claude/summary.json"]
            assert process.poll() is None
            if finish_job:
                (queue / "finish").touch()
                assert process.wait(timeout=10) == 0
                assert [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] == [
                    ["run/claude/summary.json"],
                    ["run/dsh/summary.json", "run/pytest.log"],
                ]
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


def test_failed_case_upload_is_retried_at_job_exit(tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    queue.mkdir()
    (tmp_path / "scenario").mkdir()
    (tmp_path / "scenario/summary.json").write_text("{}", encoding="utf-8")
    (queue / "case.json").write_text('["scenario"]', encoding="utf-8")
    (queue / "finish").touch()
    uploads = []

    def upload(command, **kwargs):
        uploads.append((command[-1], kwargs["timeout"]))
        if len(uploads) == 1:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(ci_artifacts.subprocess, "run", upload)
    ci_artifacts.run_uploader(tmp_path, queue, "scenario/*.json")

    assert uploads == [("scenario/summary.json", 60), ("scenario/summary.json", 180)]
    assert (queue / "case.done").is_file()


def test_final_upload_timeout_still_fails_the_job(tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "finish").touch()
    (tmp_path / "vllm.log").touch()

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(ci_artifacts.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired) as exc:
        ci_artifacts.run_uploader(tmp_path, queue, "*.log")
    assert exc.value.timeout == 180
