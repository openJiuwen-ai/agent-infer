# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for SWE-bench image planning, preflight and package layout."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentinfer.agentbench.benchkit.benchmark import Task
from agentinfer.agentbench.benchkit.swebench import dsh, images
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def task(instance_id: str = "django__django-11066") -> Task:
    return Task(instance_id, "django/django", "base", "problem")


def test_plan_resolves_the_requested_arch_without_inspecting_docker(monkeypatch):
    monkeypatch.setattr(images, "host_arch", lambda: "arm64")
    monkeypatch.setattr(images, "local_image", lambda *a, **k: pytest.fail("planning must not inspect Docker"))

    plans = images.plan_images([task(), "pytest-dev__pytest-8399"], arch="arm64")

    assert [(plan.arch, plan.platform, plan.available, plan.reason) for plan in plans] == [
        ("arm64", "linux/arm64", False, "image is not local; pull required"),
        ("arm64", "linux/arm64", False, "image is not local; pull required"),
    ]
    assert plans[1].image == "swebench/sweb.eval.arm64.pytest-dev_1776_pytest-8399:latest"


def _preflight(tmp_path: Path, monkeypatch, *, node_arch="arm64", returncode=0, version="v24.0.0", network="host"):
    node, package = tmp_path / "node", tmp_path / "pkg"
    node.touch()
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "bin.js").touch()
    config = SimpleNamespace(
        agent=SimpleNamespace(
            container=SimpleNamespace(arch="arm64", network=network, node_executable=node, dsh_package=package)
        )
    )

    def run(arguments, *, timeout=30.0, environment=None):
        if arguments[:2] == ["docker", "info"]:
            return SimpleNamespace(returncode=0, stdout="27.0\n", stderr="")
        if arguments[0] == str(node) and arguments[1] == "--version":
            return SimpleNamespace(returncode=0, stdout=f"{version}\n", stderr="")
        return SimpleNamespace(returncode=returncode, stdout=f"{node_arch}\n", stderr="")

    monkeypatch.setattr(images, "_run", run)
    return config


def test_preflight_reports_the_shared_arch_and_rejects_mismatches(tmp_path, monkeypatch):
    (tmp_path / "ok").mkdir()
    report = images.check_container_preflight(_preflight(tmp_path / "ok", monkeypatch))
    assert (report.capabilities["arch"], report.capabilities["platform"]) == ("arm64", "linux/arm64")

    cases = [
        ({"node_arch": "x64"}, "does not match container.arch"),
        ({"version": "v20.20.2"}, "DSH requires Node.js"),
        ({"node_arch": "", "returncode": 1}, "unable to determine Node architecture"),
        ({"network": "bridge"}, "network=bridge"),
    ]
    for index, (change, message) in enumerate(cases):
        path = tmp_path / f"case-{index}"
        path.mkdir()
        with pytest.raises(ValueError, match=message):
            images.check_container_preflight(_preflight(path, monkeypatch, **change))


def test_ensure_image_shares_the_task_budget_across_sources(monkeypatch):
    plan = images.plan_images([task()], arch="arm64")[0]
    clock, calls = [0.0], []
    monkeypatch.setattr(images.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(images, "local_image", lambda image, **kwargs: False)

    def run(arguments, *, timeout, environment=None, **kwargs):
        calls.append((arguments[1], timeout))
        clock[0] += 1
        failed = "first/" in arguments[-1]
        return SimpleNamespace(returncode=int(failed), stdout="", stderr="")

    monkeypatch.setattr(images, "_run", run)
    monkeypatch.setattr(images, "_run_cancellable", run)
    monkeypatch.setattr(images, "registry_login", lambda *a, **k: pytest.fail("a mirror must not need Hub login"))
    images.ensure_image(plan, mirrors=["first", "second"], username_env="USER", password_env="PASSWORD", deadline=5)

    assert calls == [("pull", 5), ("pull", 4), ("tag", 3)]


def test_working_mirror_does_not_need_the_hub_login(monkeypatch):
    plan = images.plan_images([task()], arch="arm64")[0]
    calls = []
    monkeypatch.setattr(images, "local_image", lambda image, **kwargs: False)

    def run(arguments, *, timeout=30.0, environment=None, **kwargs):
        calls.append(arguments[1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def login(*_args, **_kwargs):
        raise RuntimeError("docker login failed")

    monkeypatch.setattr(images, "_run", run)
    monkeypatch.setattr(images, "_run_cancellable", run)
    monkeypatch.setattr(images, "registry_login", login)

    images.ensure_image(plan, mirrors=["mirror"], username_env="USER", password_env="PASSWORD")

    assert calls == ["pull", "tag"]


def test_hub_login_is_deferred_until_the_fallback(monkeypatch):
    plan = images.plan_images([task()], arch="arm64")[0]
    seen = []
    monkeypatch.setattr(images, "local_image", lambda image, **kwargs: False)

    def run(arguments, *, timeout=30.0, environment=None, **kwargs):
        seen.append((arguments[1], environment))
        failed = arguments[1] == "pull" and "mirror/" in arguments[-1]
        return SimpleNamespace(returncode=int(failed), stdout="", stderr="")

    monkeypatch.setattr(images, "_seed_docker_engine", lambda *a, **k: None)
    monkeypatch.setattr(images, "_run", run)
    monkeypatch.setattr(images, "_run_cancellable", run)
    monkeypatch.setattr(images, "registry_login", lambda *a, **k: seen.append(("login", None)))

    images.ensure_image(plan, mirrors=["mirror"], username_env="USER", password_env="PASSWORD")

    assert [call[0] for call in seen] == ["pull", "login", "pull"]
    assert [environment is not None for _call, environment in seen] == [False, False, True]


def test_registry_login_stops_when_the_batch_is_cancelled(monkeypatch):
    monkeypatch.setenv("REGISTRY_USER", "user")
    monkeypatch.setenv("REGISTRY_PASSWORD", "secret")

    def popen(*_args, **_kwargs):
        raise AssertionError("docker login must not start after cancellation")

    monkeypatch.setattr(images.subprocess, "Popen", popen)
    stop_event = threading.Event()
    stop_event.set()

    with pytest.raises(RuntimeError, match="cancelled"):
        images.registry_login("REGISTRY_USER", "REGISTRY_PASSWORD", stop_event=stop_event)


def test_cancel_after_a_successful_login_stops_before_the_hub_pull(monkeypatch):
    plan = images.plan_images([task()], arch="arm64")[0]
    stop_event = threading.Event()
    pulls = []
    monkeypatch.setattr(images, "local_image", lambda image, **kwargs: False)
    monkeypatch.setattr(images, "_seed_docker_engine", lambda *a, **k: None)

    def login(*_args, **_kwargs):
        # The login finished normally; cancellation arrived just after it.
        stop_event.set()

    def run(arguments, *, timeout=30.0, environment=None, **kwargs):
        pulls.append(arguments)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(images, "registry_login", login)
    monkeypatch.setattr(images, "_run", run)
    monkeypatch.setattr(images, "_run_cancellable", run)

    with pytest.raises(RuntimeError, match="cancelled"):
        images.ensure_image(plan, username_env="USER", password_env="PASSWORD", stop_event=stop_event)

    assert pulls == []


def test_cancel_during_login_stops_before_the_hub_pull(monkeypatch):
    plan = images.plan_images([task()], arch="arm64")[0]
    stop_event = threading.Event()
    logged_in = threading.Event()
    pulls, errors = [], []
    monkeypatch.setattr(images, "local_image", lambda image, **kwargs: False)
    monkeypatch.setattr(images, "_seed_docker_engine", lambda *a, **k: None)

    def login(*_args, **_kwargs):
        logged_in.set()
        assert stop_event.wait(10)
        raise RuntimeError("docker login cancelled")

    def run(arguments, *, timeout=30.0, environment=None, **kwargs):
        pulls.append(arguments)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(images, "registry_login", login)
    monkeypatch.setattr(images, "_run", run)
    monkeypatch.setattr(images, "_run_cancellable", run)

    def target():
        try:
            images.ensure_image(plan, username_env="USER", password_env="PASSWORD", stop_event=stop_event)
        except Exception as exc:
            errors.append(str(exc))

    worker = threading.Thread(target=target)
    worker.start()
    assert logged_in.wait(10)
    stop_event.set()
    worker.join(10)

    assert not worker.is_alive()
    assert pulls == []
    assert any("cancelled" in error for error in errors)


def test_image_check_accepts_the_batch_cancellation_signal(monkeypatch):
    stop_event = threading.Event()
    seen = []

    def inspect(arguments, **kwargs):
        seen.append(kwargs.get("stop_event"))
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(images, "_run_cancellable", inspect)
    with pytest.raises(RuntimeError, match="unable to pull"):
        images.ensure_image(images.plan_images([task()], arch="arm64")[0], stop_event=stop_event)

    assert seen[0] is stop_event


def test_package_layout_accepts_a_package_or_npm_root(tmp_path):
    package = tmp_path / "pkg"
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "bin.js").touch()
    assert dsh.resolve_package_layout(package) == dsh.DshPackageLayout(package, "lib/bin.js")

    root = tmp_path / "npm"
    nested = root / "node_modules" / "@deepseek-ai" / "dsh"
    (nested / "lib").mkdir(parents=True)
    (nested / "lib" / "bin.js").touch()
    assert dsh.resolve_package_layout(root) == dsh.DshPackageLayout(root, "node_modules/@deepseek-ai/dsh/lib/bin.js")

    with pytest.raises(ValueError, match="no lib/bin.js"):
        dsh.resolve_package_layout(tmp_path / "missing")
