# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for SWE-bench image planning and package resolution."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.swebench import images
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def task(instance_id: str = "django__django-11066") -> Task:
    return Task(instance_id, "django/django", "base", "problem")


def test_image_key_mangles_double_underscores():
    assert images.image_key(task(), "arm64") == "swebench/sweb.eval.arm64.django_1776_django-11066:latest"
    assert (
        images.image_key("pytest-dev__pytest-8399", "x86_64")
        == "swebench/sweb.eval.x86_64.pytest-dev_1776_pytest-8399:latest"
    )


def test_plan_prefers_the_requested_architecture(monkeypatch):
    monkeypatch.setattr(images, "host_arch", lambda: "arm64")
    present = {"swebench/sweb.eval.arm64.django_1776_django-11066:latest"}
    monkeypatch.setattr(images, "local_image", lambda image: image in present)
    monkeypatch.setattr(images, "remote_image", lambda image, timeout=30: False)
    plans = images.plan_images([task()], arch="arm64")
    assert [(plan.arch, plan.available, plan.emulated) for plan in plans] == [("arm64", True, False)]


def test_plan_keeps_requested_arch_when_arm64_is_missing(monkeypatch):
    monkeypatch.setattr(images, "host_arch", lambda: "arm64")
    present = {"swebench/sweb.eval.x86_64.django_1776_django-11066:latest"}
    monkeypatch.setattr(images, "local_image", lambda image: image in present)
    monkeypatch.setattr(images, "remote_image", lambda image, timeout=30: False)
    plans = images.plan_images([task()], arch="arm64")
    assert len(plans) == 1
    plan = plans[0]
    assert (plan.requested_arch, plan.arch, plan.emulated, plan.available) == ("arm64", "arm64", False, False)
    assert plan.reason == "image is neither local nor reachable"
    assert plan.platform == "linux/arm64"


def test_plan_without_inspection_keeps_requested_arch_even_if_x86_is_local(monkeypatch):
    monkeypatch.setattr(images, "host_arch", lambda: "arm64")
    present = {"swebench/sweb.eval.x86_64.django_1776_django-11066:latest"}
    monkeypatch.setattr(images, "local_image", lambda image: image in present)

    plans = images.plan_images([task()], arch="arm64", inspect=False)

    assert (plans[0].arch, plans[0].available) == ("arm64", False)
    assert plans[0].reason == "image is not local; pull required"


def test_plan_without_inspection_does_not_inspect_docker(monkeypatch):
    def fail(image):
        raise AssertionError("inspect must be resolved per task")

    monkeypatch.setattr(images, "local_image", fail)

    plans = images.plan_images([task()], arch="arm64", inspect=False)

    assert plans[0].available is False


def test_plan_reports_unavailable_image(monkeypatch):
    monkeypatch.setattr(images, "host_arch", lambda: "arm64")
    monkeypatch.setattr(images, "local_image", lambda image: False)
    monkeypatch.setattr(images, "remote_image", lambda image, timeout=30: False)
    plans = images.plan_images([task()], arch="arm64")
    assert plans[0].arch == "arm64"
    assert plans[0].available is False
    assert plans[0].reason == "image is neither local nor reachable"


def _preflight(
    tmp_path: Path,
    *,
    arch: str = "arm64",
    network: str = "host",
    monkeypatch,
    node_arch: str,
    node_arch_returncode: int = 0,
    node_version: str = "v24.0.0",
):
    node = tmp_path / "node"
    node.write_text("", encoding="utf-8")
    package = tmp_path / "pkg"
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "bin.js").write_text("", encoding="utf-8")
    config = SimpleNamespace(
        agent=SimpleNamespace(
            container=SimpleNamespace(
                arch=arch,
                network=network,
                node_executable=node,
                dsh_package=package,
            )
        )
    )

    def fake_run(arguments, *, timeout=30.0, environment=None):
        if arguments[:2] == ["docker", "info"]:
            return SimpleNamespace(returncode=0, stdout="27.0\n", stderr="")
        if arguments[0] == str(node) and arguments[1] == "--version":
            return SimpleNamespace(returncode=0, stdout=f"{node_version}\n", stderr="")
        if arguments[0] == str(node) and arguments[1] == "-p":
            return SimpleNamespace(returncode=node_arch_returncode, stdout=f"{node_arch}\n", stderr="")
        raise AssertionError(arguments)

    monkeypatch.setattr(images, "_run", fake_run)
    return config


def test_preflight_and_planning_use_the_same_explicit_arch(tmp_path: Path, monkeypatch):
    config = _preflight(tmp_path, monkeypatch=monkeypatch, node_arch="arm64")

    report = images.check_container_preflight(config)
    monkeypatch.setattr(images, "local_image", lambda image: True)
    plans = images.plan_images([task()], arch=report.capabilities["arch"], inspect=False)

    assert plans[0].arch == report.capabilities["arch"] == "arm64"
    assert plans[0].platform == report.capabilities["platform"] == "linux/arm64"
    assert plans[0].requested_arch == plans[0].arch


def test_preflight_rejects_node_arch_mismatch(tmp_path: Path, monkeypatch):
    config = _preflight(tmp_path, arch="arm64", monkeypatch=monkeypatch, node_arch="x64")

    with pytest.raises(ValueError, match="does not match container.arch"):
        images.check_container_preflight(config)


def test_preflight_rejects_an_unsupported_node_version(tmp_path: Path, monkeypatch):
    config = _preflight(tmp_path, monkeypatch=monkeypatch, node_arch="arm64", node_version="v20.20.2")

    with pytest.raises(ValueError, match="DSH requires Node.js"):
        images.check_container_preflight(config)


def test_preflight_rejects_an_unknown_node_arch(tmp_path: Path, monkeypatch):
    config = _preflight(tmp_path, monkeypatch=monkeypatch, node_arch="ppc64")

    with pytest.raises(ValueError, match="unable to determine Node architecture"):
        images.check_container_preflight(config)


def test_preflight_rejects_a_failed_node_arch_probe(tmp_path: Path, monkeypatch):
    config = _preflight(tmp_path, monkeypatch=monkeypatch, node_arch="", node_arch_returncode=1)

    with pytest.raises(ValueError, match="unable to determine Node architecture"):
        images.check_container_preflight(config)


def test_preflight_rejects_bridge_network(tmp_path: Path, monkeypatch):
    config = _preflight(tmp_path, network="bridge", monkeypatch=monkeypatch, node_arch="arm64")

    with pytest.raises(ValueError, match="network=bridge"):
        images.check_container_preflight(config)


def test_resolve_package_dir_accepts_package_or_npm_root(tmp_path: Path):
    from agentinfer.agentbench.benchkit.swebench import dsh

    package = tmp_path / "pkg"
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "bin.js").write_text("", encoding="utf-8")
    assert dsh.resolve_package_dir(package) == package

    root = tmp_path / "npm"
    nested = root / "node_modules" / "@deepseek-ai" / "dsh"
    (nested / "lib").mkdir(parents=True)
    (nested / "lib" / "bin.js").write_text("", encoding="utf-8")
    assert dsh.resolve_package_dir(root) == nested

    with pytest.raises(ValueError, match="no lib/bin.js"):
        dsh.resolve_package_dir(tmp_path / "missing")


def test_resolve_package_layout_keeps_hoisted_dependencies_resolvable(tmp_path: Path):
    from agentinfer.agentbench.benchkit.swebench import dsh

    root = tmp_path / "npm"
    nested = root / "node_modules" / "@deepseek-ai" / "dsh"
    (nested / "lib").mkdir(parents=True)
    (nested / "lib" / "bin.js").write_text("", encoding="utf-8")
    assert dsh.resolve_package_layout(root) == dsh.DshPackageLayout(
        source=root,
        bin_relative="node_modules/@deepseek-ai/dsh/lib/bin.js",
    )

    package = tmp_path / "pkg"
    (package / "lib").mkdir(parents=True)
    (package / "lib" / "bin.js").write_text("", encoding="utf-8")
    assert dsh.resolve_package_layout(package) == dsh.DshPackageLayout(
        source=package,
        bin_relative="lib/bin.js",
    )


def test_registry_login_requires_paired_environment():
    with pytest.raises(ValueError, match="must be set together"):
        images.registry_login("AGENTBENCH_DOCKER_USER", None)
    with pytest.raises(ValueError, match="must be set together"):
        images.registry_login(None, "AGENTBENCH_DOCKER_PASSWORD")


def test_ensure_image_pulls_with_throwaway_docker_config(monkeypatch):
    plan = images.SwebenchImagePlan(
        task=task(),
        requested_arch="arm64",
        arch="arm64",
        platform="linux/arm64",
        image="example/image:latest",
        emulated=False,
        available=False,
        reason=None,
    )
    captured = {}

    def fake_login(username_env, password_env, *, registry="docker.io", docker_config=None, timeout=60):
        assert docker_config is not None and docker_config.is_dir()
        captured["config"] = docker_config

    def fake_run(arguments, *, timeout=30.0, environment=None):
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_pull(arguments, *, timeout, environment=None, stop_event=None):
        captured.setdefault("environments", []).append(environment)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(images, "local_image", lambda image, **kwargs: False)
    monkeypatch.setattr(images, "registry_login", fake_login)
    monkeypatch.setattr(images, "_run", fake_run)
    monkeypatch.setattr(images, "_run_cancellable", fake_pull)

    images.ensure_image(plan, username_env="USER_ENV", password_env="PASSWORD_ENV")

    assert captured["config"] is not None
    assert captured["environments"]
    assert all(env["DOCKER_CONFIG"] == str(captured["config"]) for env in captured["environments"])


def test_image_steps_share_the_remaining_task_budget(monkeypatch):
    plan = images.plan_images([task()], arch="arm64", inspect=False)[0]
    clock = [0.0]
    calls = []

    def run(arguments, *, timeout, **kwargs):
        calls.append((arguments[1], timeout))
        clock[0] += 1
        failed = arguments[1] == "image" or "first/" in arguments[-1]
        return SimpleNamespace(returncode=int(failed), stdout="", stderr="")

    monkeypatch.setattr(images.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(images, "_run", run)
    monkeypatch.setattr(images, "_run_cancellable", run)
    images.ensure_image(plan, mirrors=["first", "second"], deadline=5)
    assert calls == [("image", 5), ("pull", 4), ("pull", 3), ("tag", 2)]
