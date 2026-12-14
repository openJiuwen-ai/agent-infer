# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import runpy
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.cpu, pytest.mark.ready]

_CHECKOUT_SCRIPT = Path(__file__).resolve().parents[2] / ".buildkite" / "agent-checkout" / "bin" / "git"
_REPO = "https://github.com/openJiuwen-ai/agent-infer.git"
_NETWORK_ERROR = "fatal: HTTP/2 stream 0 was not closed cleanly: INTERNAL_ERROR (err 2)\n"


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
        f"url.https://ghfast.top/{_REPO}.insteadOf={_REPO}",
        f"url.https://ghfast.top/{_REPO}.insteadOf={_REPO}",
    ]
    assert all("http.https://ghfast.top/.version=HTTP/1.1" in command for command in calls[2:])
    assert all(command[-len(args) :] == args for command in calls)
    assert capsys.readouterr().err.count(_NETWORK_ERROR) == 4


def test_checkout_keeps_the_proxy_after_a_successful_clone(tmp_path, monkeypatch):
    checkout = runpy.run_path(str(_CHECKOUT_SCRIPT))["_checkout_git"]
    state = tmp_path / "checkout-state"
    state.write_text("2", encoding="ascii")

    def succeed(command, **kwargs):
        assert "http.https://ghfast.top/.version=HTTP/1.1" in command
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
