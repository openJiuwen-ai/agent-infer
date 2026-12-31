# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.cpu, pytest.mark.ready]

_CHECKOUT_SCRIPT = Path(__file__).resolve().parents[2] / ".buildkite" / "agent-checkout" / "bin" / "git"
_REPO = "https://github.com/openJiuwen-ai/agent-infer.git"
_MIRROR = "https://mirror.example/https://github.com/"
_NETWORK_ERROR = "fatal: HTTP/2 stream 0 was not closed cleanly: INTERNAL_ERROR (err 2)\n"


@pytest.fixture(autouse=True)
def checkout_mirror(monkeypatch):
    monkeypatch.setenv("GITHUB_GIT_BASE_URL", _MIRROR)


def test_checkout_switches_routes_and_stops_at_four_network_attempts(tmp_path, monkeypatch, capsys):
    checkout = runpy.run_path(str(_CHECKOUT_SCRIPT))["_checkout_git"]
    state = tmp_path / "checkout-state"
    state.touch()
    calls = []

    def fail(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 128, stderr=_NETWORK_ERROR)

    monkeypatch.setattr(subprocess, "run", fail)
    args = ["clone", "-v", "--", _REPO, "."]
    for _ in range(5):
        assert checkout("git", args, _REPO, state) == 128

    assert [command[2] for command in calls] == [
        f"url.{_REPO}.insteadOf={_REPO}",
        f"url.{_REPO}.insteadOf={_REPO}",
        f"url.{_MIRROR}openJiuwen-ai/agent-infer.git.insteadOf={_REPO}",
        f"url.{_MIRROR}openJiuwen-ai/agent-infer.git.insteadOf={_REPO}",
    ]
    assert all("http.version=HTTP/1.1" in command for command in calls)
    assert all(command[-len(args) :] == args for command in calls)
    assert capsys.readouterr().err.count(_NETWORK_ERROR) == 4


def test_checkout_keeps_the_proxy_after_a_successful_clone(tmp_path, monkeypatch):
    checkout = runpy.run_path(str(_CHECKOUT_SCRIPT))["_checkout_git"]
    state = tmp_path / "checkout-state"
    state.write_text("2", encoding="ascii")

    def succeed(command, **kwargs):
        assert "http.version=HTTP/1.1" in command
        return subprocess.CompletedProcess(command, 0, stderr="")

    monkeypatch.setattr(subprocess, "run", succeed)
    assert checkout("git", ["clone", _REPO, "."], _REPO, state) == 0
    assert checkout("git", ["fetch", "origin", "refs/pull/108/head"], _REPO, state) == 0
    assert state.read_text(encoding="ascii") == "2"


def test_semantic_git_failure_does_not_consume_the_network_retry_budget(tmp_path, monkeypatch):
    checkout = runpy.run_path(str(_CHECKOUT_SCRIPT))["_checkout_git"]
    state = tmp_path / "checkout-state"
    state.touch()

    def missing_ref(command, **kwargs):
        return subprocess.CompletedProcess(command, 128, stderr="fatal: couldn't find remote ref refs/heads/missing")

    monkeypatch.setattr(subprocess, "run", missing_ref)
    assert checkout("git", ["fetch", "origin", "refs/heads/missing"], _REPO, state) == 128
    assert state.read_text(encoding="ascii") == "0"


def test_checkout_attempt_interrupted_by_agent_deadline_counts_toward_fallback(tmp_path, monkeypatch):
    checkout = runpy.run_path(str(_CHECKOUT_SCRIPT))["_checkout_git"]
    state = tmp_path / "checkout-state"
    state.touch()

    def interrupted(command, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        checkout("git", ["fetch", "origin", "HEAD"], _REPO, state)
    assert state.read_text(encoding="ascii") == "1"


@pytest.mark.parametrize("configured_mirror", [True, False])
def test_checkout_can_disable_proxy_fallback(tmp_path, monkeypatch, configured_mirror):
    if not configured_mirror:
        monkeypatch.delenv("GITHUB_GIT_BASE_URL")
    wrapper = runpy.run_path(str(_CHECKOUT_SCRIPT))
    state = tmp_path / "checkout-state"
    state.touch()
    calls = []

    def fail(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 128, stderr=_NETWORK_ERROR)

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(sys, "argv", ["git", "clone", _REPO, "."])
    monkeypatch.setenv("AGENTINFER_CHECKOUT_GIT", "git")
    monkeypatch.setenv("AGENTINFER_CHECKOUT_REPO", _REPO)
    monkeypatch.setenv("AGENTINFER_CHECKOUT_STATE", str(state))
    if configured_mirror:
        monkeypatch.setenv("AGENTINFER_CHECKOUT_PROXY_FALLBACK", "0")
    for _ in range(3):
        assert wrapper["main"]() == 128

    assert [command[2] for command in calls] == [f"url.{_REPO}.insteadOf={_REPO}"] * 2


@pytest.mark.parametrize(
    ("args", "origin", "managed"),
    [
        (["clone", "--", _REPO, "."], None, True),
        (["clone", "https://github.com/other/repo.git", "."], None, False),
        (["fetch", "origin", "HEAD"], _REPO, True),
        (["fetch", "origin", "HEAD"], "https://github.com/other/repo.git", False),
        (["fetch", "other", "HEAD"], None, False),
        (["ls-remote", _REPO], None, False),
    ],
)
def test_only_checkout_commands_for_the_canonical_repo_use_the_wrapper(args, origin, managed, monkeypatch):
    uses_checkout_remote = runpy.run_path(str(_CHECKOUT_SCRIPT))["_uses_checkout_remote"]

    def read_origin(command, **kwargs):
        assert origin is not None
        assert command == ["git", "config", "--local", "--get", "remote.origin.url"]
        return subprocess.CompletedProcess(command, 0, stdout=f"{origin}\n")

    monkeypatch.setattr(subprocess, "run", read_origin)
    assert uses_checkout_remote("git", args, _REPO) is managed


@pytest.mark.parametrize(
    ("message", "network_error"),
    [
        ("fatal: unable to access repository: TLS handshake timeout", True),
        ("fatal: unable to access repository: Network is unreachable", True),
        ("fatal: unable to access repository: OpenSSL SSL_connect: SSL_ERROR_SYSCALL", True),
        ("fatal: unable to access repository: SSL certificate problem: certificate has expired", False),
        ("fatal: unable to access repository: The requested URL returned error: 403", False),
    ],
)
def test_git_network_failure_classification(message, network_error):
    pattern = runpy.run_path(str(_CHECKOUT_SCRIPT))["_NETWORK_ERROR"]
    assert bool(pattern.search(message)) is network_error


@pytest.mark.skipif(os.name != "posix", reason="Buildkite agent hooks run on Linux")
def test_pre_checkout_reuses_state_within_one_job_and_isolates_other_jobs():
    scripts = _CHECKOUT_SCRIPT.parents[1]
    script = """
. "$1"
trap '. "$2"' EXIT
first=$AGENTINFER_CHECKOUT_STATE
printf '%s' 2 > "$first"
. "$1"
test "$AGENTINFER_CHECKOUT_STATE" = "$first"
test "$(cat "$first")" = 2
(
    unset AGENTINFER_CHECKOUT_STATE
    . "$1"
    trap '. "$2"' EXIT
    test "$AGENTINFER_CHECKOUT_STATE" != "$first"
    test ! -s "$AGENTINFER_CHECKOUT_STATE"
)
"""
    subprocess.run(
        ["sh", "-eu", "-c", script, "checkout-hooks", str(scripts / "pre-checkout"), str(scripts / "finish-checkout")],
        env={**os.environ, "AGENTINFER_CHECKOUT_GIT": "git", "AGENTINFER_CHECKOUT_STATE": ""},
        check=True,
    )


@pytest.mark.parametrize(
    "step",
    ["upload-ready-pipeline", "upload-nightly-pipeline", "upload-npu-ready-pipeline", "upload-npu-nightly-pipeline"],
)
def test_checkout_fetches_base_with_pr_head(monkeypatch, step):
    with_base = runpy.run_path(str(_CHECKOUT_SCRIPT))["_with_pr_base"]
    monkeypatch.setenv("BUILDKITE_STEP_KEY", step)
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "7")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "release/v1")
    monkeypatch.setenv("BUILDKITE_SOURCE", "webhook")
    monkeypatch.delenv("NIGHTLY", raising=False)
    args = ["fetch", "-v", "--prune", "--", "origin", "refs/pull/7/head", "a" * 40]
    expected = [*args, "refs/heads/release/v1"]
    assert with_base("git", args) == expected
    assert with_base("git", expected) == expected
    assert with_base("git", ["clone", _REPO]) == ["clone", _REPO]
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "bad:ref")
    assert with_base("git", args) == args
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "main")
    monkeypatch.setenv("NIGHTLY", "1")
    assert with_base("git", args) == args
    monkeypatch.delenv("NIGHTLY")
    monkeypatch.setenv("BUILDKITE_STEP_KEY", "upload-cpu-pipeline")
    assert with_base("git", args) == args
