# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for SWE-bench evaluation image-architecture selection."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agentinfer.agentbench.benchkit.cli import _inherit_evaluation_arch
from agentinfer.agentbench.benchkit.evaluation import runner as evaluation_runner
from agentinfer.agentbench.benchkit.evaluation.config import EvaluationConfig
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def test_evaluation_arch_defaults_to_host_machine(monkeypatch):
    monkeypatch.setattr(evaluation_runner.platform, "machine", lambda: "aarch64")
    assert evaluation_runner._resolve_arch(EvaluationConfig()) == "arm64"
    monkeypatch.setattr(evaluation_runner.platform, "machine", lambda: "x86_64")
    assert evaluation_runner._resolve_arch(EvaluationConfig()) == "x86_64"


def test_evaluation_arch_override_wins():
    assert evaluation_runner._resolve_arch(EvaluationConfig(arch="arm64")) == "arm64"
    assert evaluation_runner._resolve_arch(EvaluationConfig(arch="x86_64")) == "x86_64"


def test_container_generation_arch_is_inherited(monkeypatch):
    from agentinfer.agentbench.benchkit.swebench import images

    monkeypatch.setattr(images, "host_arch", lambda: "arm64")
    config = SimpleNamespace(
        agent=SimpleNamespace(sandbox="container", container=SimpleNamespace(arch=None)),
    )
    evaluation = EvaluationConfig()

    assert _inherit_evaluation_arch(evaluation, config) is evaluation
    assert evaluation.arch == "arm64"


def test_explicit_evaluation_arch_is_not_overridden():
    config = SimpleNamespace(
        agent=SimpleNamespace(sandbox="container", container=SimpleNamespace(arch="x86_64")),
    )
    evaluation = EvaluationConfig(arch="arm64")

    assert _inherit_evaluation_arch(evaluation, config).arch == "arm64"


def test_local_mode_keeps_evaluation_arch_unset():
    config = SimpleNamespace(agent=SimpleNamespace(sandbox="local", container=SimpleNamespace(arch="x86_64")))
    evaluation = EvaluationConfig()

    assert _inherit_evaluation_arch(evaluation, config).arch is None


def test_standalone_evaluate_inherits_the_generation_arch(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation_runner.platform, "machine", lambda: "aarch64")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "swebench-images.json").write_text(
        json.dumps({"plans": [{"instance_id": "astropy__astropy-12907", "arch": "x86_64"}]}),
        encoding="utf-8",
    )
    prepared = {
        "instance_ids": ["astropy__astropy-12907"],
        "generation": {"agent": {"sandbox": "container", "container": {"arch": None}}},
    }

    assert evaluation_runner._effective_arch(tmp_path, EvaluationConfig(), prepared) == "x86_64"


def test_standalone_evaluate_reads_the_graded_instance_arch(tmp_path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "swebench-images.json").write_text(
        json.dumps(
            {
                "plans": [
                    {"instance_id": "other__task-1", "arch": "x86_64", "available": False},
                    {"instance_id": "astropy__astropy-12907", "arch": "arm64", "available": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    prepared = {
        "instance_ids": ["astropy__astropy-12907"],
        "generation": {"agent": {"sandbox": "container", "container": {"arch": None}}},
    }

    assert evaluation_runner._effective_arch(tmp_path, EvaluationConfig(), prepared) == "arm64"


def test_standalone_evaluate_rejects_conflicting_arch_evidence(tmp_path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "swebench-images.json").write_text(
        json.dumps({"plans": [{"instance_id": "astropy__astropy-12907", "arch": "x86_64"}]}),
        encoding="utf-8",
    )
    task = tmp_path / "tasks" / "astropy__astropy-12907"
    task.mkdir(parents=True)
    (task / "container.json").write_text(json.dumps({"arch": "arm64"}), encoding="utf-8")
    prepared = {
        "instance_ids": ["astropy__astropy-12907"],
        "generation": {"agent": {"sandbox": "container", "container": {"arch": None}}},
    }

    with pytest.raises(ValueError, match="conflicts"):
        evaluation_runner._effective_arch(tmp_path, EvaluationConfig(), prepared)


def test_standalone_evaluate_requires_container_arch_evidence(tmp_path):
    prepared = {
        "instance_ids": ["astropy__astropy-12907"],
        "generation": {"agent": {"sandbox": "container", "container": {"arch": None}}},
    }

    with pytest.raises(ValueError, match="missing"):
        evaluation_runner._effective_arch(tmp_path, EvaluationConfig(), prepared)


def test_standalone_evaluate_uses_the_official_x86_64_default_for_local_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation_runner.platform, "machine", lambda: "aarch64")
    prepared = {"generation": {"agent": {"sandbox": "local", "container": {"arch": "x86_64"}}}}

    assert evaluation_runner._effective_arch(tmp_path, EvaluationConfig(), prepared) == "x86_64"
