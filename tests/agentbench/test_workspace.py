# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agentinfer.agentbench.benchkit.benchmark import Task
from agentinfer.agentbench.benchkit.workspace import (
    WorkspaceProcessOwner,
    _run_command,
    ensure_repo_cache,
    export_patch,
    prepare_workspace,
    validate_repo_name,
    verify_workspace,
    workspace_has_changes,
)
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.mark.parametrize(
    "repo",
    [
        "django/django",
        "psf/requests",
        "owner.name/repo-name",
        "owner_name/repo.name",
    ],
)
def test_validate_repo_name_accepts_safe_owner_repo(repo: str) -> None:
    assert validate_repo_name(repo) == repo


@pytest.mark.parametrize(
    "repo",
    [
        "owner",
        "owner/repo/extra",
        "owner/repo\nextra",
        "--upload-pack=x/repo",
        "owner/--repo",
        "/repo",
        "owner/",
    ],
)
def test_validate_repo_name_rejects_malformed_or_option_like_values(repo: str) -> None:
    with pytest.raises(ValueError, match="Invalid benchmark repository name"):
        validate_repo_name(repo)


def test_ensure_repo_cache_rejects_invalid_repo_before_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("git should not run for invalid repo names")

    monkeypatch.setattr("agentinfer.agentbench.benchkit.workspace.subprocess.run", fail_if_called)

    task = Task(instance_id="task-a", repo="owner/repo\nextra", base_commit="abc", problem_statement="p")
    with pytest.raises(ValueError, match="Invalid benchmark repository name"):
        ensure_repo_cache(task, tmp_path / "repo-cache")


def test_ensure_repo_cache_initializes_and_fetches_missing_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):  # noqa: ANN001, ANN003
        calls.append(list(args))
        returncode = int(args[:2] == ["cat-file", "-e"])
        return subprocess.CompletedProcess(args=args, returncode=returncode, stdout=b"", stderr=b"")

    monkeypatch.setattr("agentinfer.agentbench.benchkit.workspace._run_git", fake_run)
    task = Task(instance_id="task-a", repo="owner/repo", base_commit="abc123", problem_statement="p")

    cache = ensure_repo_cache(task, tmp_path / "repo-cache")

    assert cache == tmp_path / "repo-cache" / "owner__repo"
    assert ["init"] in calls
    assert any(args[-2:] == ["https://github.com/owner/repo.git", "abc123"] for args in calls)
    assert ["update-ref", "refs/agentinfer/base/abc123", "abc123"] in calls


def test_ensure_repo_cache_fetches_commit_missing_from_existing_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = tmp_path / "repo-cache" / "owner__repo"
    cache.mkdir(parents=True)
    (cache / ".git").mkdir()
    (cache / ".git" / "HEAD").touch()
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):  # noqa: ANN001, ANN003
        calls.append(list(args))
        returncode = 1 if args[:2] == ["cat-file", "-e"] else 0
        return subprocess.CompletedProcess(args=args, returncode=returncode, stdout=b"", stderr=b"")

    monkeypatch.setattr("agentinfer.agentbench.benchkit.workspace._run_git", fake_run)
    task = Task(instance_id="task-a", repo="owner/repo", base_commit="abc123", problem_statement="p")

    assert ensure_repo_cache(task, tmp_path / "repo-cache") == cache
    assert sum("fetch" in args for args in calls) == 1


@pytest.fixture
def repo_cache_fetch(tmp_path, monkeypatch):
    from agentinfer.agentbench.benchkit import workspace

    task = Task(instance_id="task-a", repo="owner/repo", base_commit="abc123", problem_statement="p")
    cache = tmp_path / "owner__repo"
    (cache / ".git").mkdir(parents=True)
    (cache / ".git" / "HEAD").touch()
    clock, sleeps = [100.0], []
    fetch = Mock()

    def sleep(delay):
        sleeps.append(delay)
        clock[0] += delay

    def git(args, **kwargs):
        if "fetch" in args:
            return fetch(args, **kwargs)
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(workspace, "_commit_available", lambda *_: False)
    monkeypatch.setattr(workspace, "_run_git", git)
    monkeypatch.setattr(workspace, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(workspace.random, "uniform", lambda *_: 2)
    monkeypatch.setenv("GITHUB_GIT_BASE_URL", "https://mirror.example/https://github.com/")
    return SimpleNamespace(
        module=workspace, task=task, root=tmp_path, cache=cache, fetch=fetch, clock=clock, sleeps=sleeps
    )


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("owned", [False, True])
def test_repo_cache_retries_network_failures_for_all_callers(repo_cache_fetch, monkeypatch, caplog, existing, owned):
    setup = repo_cache_fetch
    if not existing:
        (setup.cache / ".git" / "HEAD").unlink()
        (setup.cache / ".git").rmdir()
    failure = RuntimeError("Failed to connect to github.com port 443: Connection timed out")
    setup.fetch.side_effect = [failure, failure, None]
    commands = []

    def git(args, **kwargs):
        commands.append(args)
        if "fetch" in args:
            return setup.fetch(args, **kwargs)

    monkeypatch.setattr(setup.module, "_run_git", git)
    owner = WorkspaceProcessOwner(150.0) if owned else None
    assert ensure_repo_cache(setup.task, setup.root, owner) == setup.cache
    assert setup.fetch.call_count == 3 and sum(setup.sleeps) == 10
    assert all(call.kwargs["owner"] is owner for call in setup.fetch.call_args_list)
    assert commands.count(["init"]) == 1
    assert "attempt 2/4" in caplog.text
    assert all(call.kwargs["timeout"] == 60 for call in setup.fetch.call_args_list)
    assert [call.args[0][-2] for call in setup.fetch.call_args_list] == [
        "https://github.com/owner/repo.git",
        "https://github.com/owner/repo.git",
        "https://mirror.example/https://github.com/owner/repo.git",
    ]
    if owner is not None:
        assert owner.deadline == 150.0


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("Authentication failed"),
        RuntimeError("detected dubious ownership"),
        RuntimeError("remote error: not our ref commit"),
        RuntimeError("fatal: couldn't find remote ref refs/heads/status-429"),
        RuntimeError("The requested URL returned error: 403"),
        RuntimeError("The requested URL returned error: 401"),
        RuntimeError("Authentication failed while checking a rate limit"),
        RuntimeError("remote error: not our ref status 503"),
        ValueError("HTTP/2 stream error"),
    ],
)
def test_repo_cache_does_not_retry_permanent_errors(repo_cache_fetch, failure):
    setup = repo_cache_fetch
    setup.fetch.side_effect = failure
    with pytest.raises(type(failure)) as caught:
        ensure_repo_cache(setup.task, setup.root)
    assert caught.value is failure
    assert setup.fetch.call_count == 1 and setup.sleeps == []


def test_repo_cache_stops_after_four_network_failures(repo_cache_fetch):
    setup = repo_cache_fetch
    setup.fetch.side_effect = RuntimeError("HTTP/2 stream error")
    with pytest.raises(RuntimeError, match="HTTP/2 stream error"):
        ensure_repo_cache(setup.task, setup.root)
    assert setup.fetch.call_count == 4 and setup.sleeps == [5, 5, 5]


@pytest.mark.parametrize(
    ("message", "waits"),
    [
        ("fatal: unable to access repository: The requested URL returned error: 500", [5, 5]),
        ("fatal: unable to access repository: The requested URL returned error: 502", [5, 5]),
        ("fatal: unable to access repository: The requested URL returned error: 503", [5, 5]),
        ("fatal: unable to access repository: HTTP/1.1 504", [5, 5]),
        ("fatal: unable to access repository: The requested URL returned error: 408", [5, 5]),
        ("remote: You have exceeded a secondary rate limit. The requested URL returned error: 403", [22, 42]),
        ("remote: API RATE LIMIT exceeded. The requested URL returned error: 403", [22, 42]),
        ("remote: You have triggered an abuse detection mechanism. HTTP/2 403", [22, 42]),
    ],
)
def test_repo_cache_transient_http_errors_reach_the_mirror(repo_cache_fetch, message, waits):
    setup = repo_cache_fetch
    setup.fetch.side_effect = [RuntimeError(message), RuntimeError(message), None]
    assert ensure_repo_cache(setup.task, setup.root) == setup.cache
    assert [call.args[0][-2] for call in setup.fetch.call_args_list] == [
        "https://github.com/owner/repo.git",
        "https://github.com/owner/repo.git",
        "https://mirror.example/https://github.com/owner/repo.git",
    ]
    assert setup.sleeps == waits


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize(
    "message",
    [
        "remote: 429 Too Many Requests: GitHub request failed with status 429.\n"
        "fatal: unable to access repository: The requested URL returned error: 429",
        "fatal: unable to access repository: HTTP/1.1 429",
    ],
)
def test_repo_cache_rate_limits_retry_direct_then_mirror(repo_cache_fetch, owned, message, caplog):
    setup = repo_cache_fetch
    setup.fetch.side_effect = RuntimeError(message)
    owner = WorkspaceProcessOwner(1000) if owned else None
    with pytest.raises(RuntimeError, match="429"):
        ensure_repo_cache(setup.task, setup.root, owner)
    assert [call.args[0][-2] for call in setup.fetch.call_args_list] == [
        "https://github.com/owner/repo.git",
        "https://github.com/owner/repo.git",
        "https://mirror.example/https://github.com/owner/repo.git",
        "https://mirror.example/https://github.com/owner/repo.git",
    ]
    assert sum(setup.sleeps) == 22 + 42 + 82
    assert all(call.kwargs["timeout"] == 60 for call in setup.fetch.call_args_list)
    assert "attempt 4/4" in caplog.text and message in caplog.text


def test_repo_cache_recovers_when_first_mirror_fetch_is_rate_limited(repo_cache_fetch):
    setup = repo_cache_fetch
    setup.fetch.side_effect = [TimeoutError("timed out"), TimeoutError("timed out"), RuntimeError("HTTP 429"), None]
    assert ensure_repo_cache(setup.task, setup.root) == setup.cache
    assert setup.fetch.call_count == 4 and setup.sleeps == [5, 5, 22]


def test_repo_cache_rate_limit_backoff_must_fit_the_deadline(repo_cache_fetch):
    setup = repo_cache_fetch
    setup.fetch.side_effect = RuntimeError("HTTP 429")
    with pytest.raises(TimeoutError, match="exceed the workspace deadline"):
        ensure_repo_cache(setup.task, setup.root, WorkspaceProcessOwner(115))
    assert setup.fetch.call_count == 1 and setup.sleeps == []


@pytest.mark.parametrize("cancelled", [False, True])
def test_repo_cache_rate_limit_wait_stops_on_cancellation_or_deadline(repo_cache_fetch, monkeypatch, cancelled):
    setup = repo_cache_fetch
    owner = WorkspaceProcessOwner(150)
    setup.fetch.side_effect = RuntimeError("HTTP 429")

    def interrupt(delay):
        setup.sleeps.append(delay)
        if cancelled:
            owner.terminate_all()
        else:
            setup.clock[0] = 151

    monkeypatch.setattr(setup.module.time, "sleep", interrupt)
    with pytest.raises(TimeoutError, match="cancelled|reached the workspace deadline"):
        ensure_repo_cache(setup.task, setup.root, owner)
    assert setup.fetch.call_count == 1 and setup.sleeps == [1]


@pytest.mark.parametrize(
    "failure", [RuntimeError("curl 16 Error in the HTTP2 framing layer"), TimeoutError("timed out")]
)
def test_repo_cache_uses_only_two_direct_attempts_without_a_mirror(repo_cache_fetch, monkeypatch, failure):
    setup = repo_cache_fetch
    monkeypatch.delenv("GITHUB_GIT_BASE_URL")
    setup.fetch.side_effect = failure
    with pytest.raises(type(failure)):
        ensure_repo_cache(setup.task, setup.root)
    assert setup.fetch.call_count == 2 and setup.sleeps == [5]
    for call in setup.fetch.call_args_list:
        assert "http.version=HTTP/1.1" in call.args[0]
        assert "url.https://github.com/owner/repo.git.insteadOf=https://github.com/owner/repo.git" in call.args[0]


def test_shared_repo_cache_is_reused_and_task_workspaces_stay_independent(tmp_path, monkeypatch):
    from agentinfer.agentbench.benchkit import workspace

    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init"], cwd=source, check=True, capture_output=True)
    (source / "answer.txt").write_text("original\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-m", "base"],
        cwd=source,
        check=True,
        capture_output=True,
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    task = Task("task-a", "owner/repo", commit, "fix it")
    cache = source / "cache"
    fetched = []

    def local_fetch(task, target, owner):
        fetched.append(task.base_commit)
        subprocess.run(["git", "fetch", str(source), task.base_commit], cwd=target, check=True, capture_output=True)

    monkeypatch.setattr(workspace, "_fetch_repo_cache", local_fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(lambda _: ensure_repo_cache(task, cache), range(2)))
    assert paths[0] == paths[1] and fetched == [commit]
    assert (
        subprocess.check_output(
            ["git", "rev-parse", f"refs/agentinfer/base/{commit}"],
            cwd=paths[0],
            text=True,
        ).strip()
        == commit
    )
    first = prepare_workspace(task, cache, tmp_path / "first")
    (first / "answer.txt").write_text("changed by agent\n", encoding="utf-8")
    second = prepare_workspace(task, cache, tmp_path / "second")
    assert (second / "answer.txt").read_text(encoding="utf-8") == "original\n"
    assert workspace_has_changes(first) and not workspace_has_changes(second)


@pytest.mark.parametrize("cancelled", [False, True])
def test_repo_cache_retry_respects_deadline_and_cancellation(repo_cache_fetch, cancelled):
    setup = repo_cache_fetch
    owner = WorkspaceProcessOwner(150.0)

    def fail(*args, **kwargs):
        if cancelled:
            owner.terminate_all()
        else:
            setup.clock[0] = 149.0
        raise RuntimeError("Connection reset by peer")

    setup.fetch.side_effect = fail
    with pytest.raises(TimeoutError):
        ensure_repo_cache(setup.task, setup.root, owner)
    assert setup.fetch.call_count == 1 and setup.sleeps == []


def test_prepare_workspace_reuses_existing_destination_without_git(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("git should not run when workspace already exists")

    monkeypatch.setattr("agentinfer.agentbench.benchkit.workspace.subprocess.run", fail_if_called)

    destination = tmp_path / "workspace"
    destination.mkdir()
    task = Task(instance_id="task-a", repo="owner/repo", base_commit="abc", problem_statement="p")

    assert prepare_workspace(task, tmp_path / "repo-cache", destination) == destination


def test_prepare_workspace_clean_rebuilds_from_cached_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], Path, bytes | None]] = []

    def fake_run(args, **kwargs):  # noqa: ANN001, ANN003
        calls.append((list(args), Path(kwargs["cwd"]), kwargs.get("input")))
        stdout = b"archive-bytes" if args == ["git", "archive", "abc123"] else b""
        return subprocess.CompletedProcess(args=args, returncode=0, stdout=stdout, stderr=b"")

    monkeypatch.setattr("agentinfer.agentbench.benchkit.workspace.subprocess.run", fake_run)

    destination = tmp_path / "workspace"
    destination.mkdir()
    (destination / "stale.txt").write_text("old", encoding="utf-8")
    task = Task(instance_id="task-a", repo="owner/repo", base_commit="abc123", problem_statement="p")

    assert prepare_workspace(task, tmp_path / "repo-cache", destination, clean=True) == destination
    assert not (destination / "stale.txt").exists()

    command_args = [call[0] for call in calls]
    assert ["git", "archive", "abc123"] in command_args
    assert ["git", "add", "-A", "-f"] in command_args
    assert ["git", "commit", "-m", "base abc123"] in command_args
    tar_call = next(call for call in calls if call[0] == ["tar", "xf", "-"])
    assert tar_call[2] == b"archive-bytes"


@pytest.mark.parametrize(
    ("returncode", "stdout", "expected"),
    [
        (0, "1\n", True),
        (0, "0\n", False),
        (0, "2\n", False),
        (1, "", False),
    ],
)
def test_verify_workspace_requires_one_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
    expected: bool,
) -> None:
    def fake_run(args, **kwargs):  # noqa: ANN001, ANN003
        return subprocess.CompletedProcess(args=args, returncode=returncode, stdout=stdout, stderr="")

    monkeypatch.setattr("agentinfer.agentbench.benchkit.workspace.subprocess.run", fake_run)

    assert verify_workspace(tmp_path) is expected


def test_workspace_has_changes_is_read_only(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-m", "base"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    index_before = (tmp_path / ".git" / "index").read_bytes()

    assert workspace_has_changes(tmp_path) is False
    (tmp_path / "new.txt").write_text("new\n", encoding="utf-8")
    assert workspace_has_changes(tmp_path) is True
    assert (tmp_path / ".git" / "index").read_bytes() == index_before


def test_export_patch_includes_untracked_binary_without_changing_index(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-m", "base"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    tracked.write_text("changed\n", encoding="utf-8")
    (tmp_path / "new.bin").write_bytes(b"\x00\x01\x02")
    index_before = (tmp_path / ".git" / "index").read_bytes()

    patch = export_patch(tmp_path)

    assert "diff --git a/tracked.txt b/tracked.txt" in patch
    assert "diff --git a/new.bin b/new.bin" in patch
    assert "GIT binary patch" in patch
    assert (tmp_path / ".git" / "index").read_bytes() == index_before


def test_workspace_process_owner_stops_command_at_deadline(tmp_path: Path) -> None:
    marker = tmp_path / "late.txt"
    owner = WorkspaceProcessOwner(time.monotonic() + 0.1)

    with pytest.raises(TimeoutError, match="timed out"):
        owner.run(
            [
                sys.executable,
                "-c",
                f"import pathlib,time; time.sleep(1); pathlib.Path({str(marker)!r}).write_text('late')",
            ],
            cwd=tmp_path,
        )

    time.sleep(0.2)
    assert not marker.exists()


def test_run_command_failure_includes_command_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(args, **kwargs):  # noqa: ANN001, ANN003
        return subprocess.CompletedProcess(args=args, returncode=7, stdout=b"partial output", stderr=b"fatal: nope")

    monkeypatch.setattr("agentinfer.agentbench.benchkit.workspace.subprocess.run", fake_run)

    with pytest.raises(RuntimeError) as exc:
        _run_command(["git", "fetch"], cwd=tmp_path)

    message = str(exc.value)
    assert "git fetch" in message
    assert f"cwd: {tmp_path}" in message
    assert "exit code 7" in message
    assert "fatal: nope" in message


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_owner_kills_descendant_after_group_leader_exits(tmp_path):
    child_pid = tmp_path / "child.pid"
    script = (
        "import subprocess,sys; from pathlib import Path; "
        "p=subprocess.Popen([sys.executable,'-c','import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)']); "
        f"Path({str(child_pid)!r}).write_text(str(p.pid))"
    )
    owner = WorkspaceProcessOwner(time.monotonic() + 0.3)
    with pytest.raises(TimeoutError):
        owner.run([sys.executable, "-c", script], cwd=tmp_path)
    pid = int(child_pid.read_text())
    # The group leader is already reaped; an orphan zombie is awaiting init,
    # whereas a sleeping descendant would still own the capture pipe.
    status = Path(f"/proc/{pid}/stat")
    deadline = time.monotonic() + 1
    while status.exists() and status.read_text().split()[2] != "Z":
        assert time.monotonic() < deadline, "descendant survived process-group cleanup"
        time.sleep(0.01)
