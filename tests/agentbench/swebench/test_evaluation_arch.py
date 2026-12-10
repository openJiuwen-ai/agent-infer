# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for SWE-bench evaluation image-architecture selection."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from agentinfer.agentbench.benchkit import cli, runner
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


@pytest.mark.parametrize("command", ["run", "evaluate"])
def test_cli_rejects_conflicting_arch_before_freezing_predictions(tmp_path, monkeypatch, caplog, command):
    task = tmp_path / "tasks" / "astropy__astropy-12907"
    task.mkdir(parents=True)
    (task / "container.json").write_text(json.dumps({"arch": "arm64"}), encoding="utf-8")
    prepared = {
        "instance_ids": [task.name],
        "generation": {"agent": {"sandbox": "container", "container": {"arch": "x86_64"}}},
    }
    monkeypatch.setattr(evaluation_runner, "prepare_inputs", lambda run: prepared)
    monkeypatch.setattr(runner, "run_benchmark", AsyncMock(return_value=tmp_path))
    if command == "run":
        node = tmp_path / "node"
        node.touch()
        args = [
            "run",
            "--with-correctness",
            "--agent-type",
            "dsh",
            "--agent-sandbox",
            "container",
            "--endpoint",
            "/v1/chat/completions",
            "--container-arch",
            "x86_64",
            "--container-node-executable",
            str(node),
            "--container-dsh-package",
            str(tmp_path),
        ]
    else:
        args = ["evaluate", "--result-path", str(tmp_path)]

    assert cli.main(args) == 1
    assert "architecture evidence conflicts" in caplog.text
    assert not (tmp_path / "evaluations").exists()


def test_explicit_evaluation_arch_takes_precedence(tmp_path):
    prepared = {"generation": {"agent": {"sandbox": "container"}}, "instance_ids": ["task"]}
    assert evaluation_runner._effective_arch(tmp_path, EvaluationConfig(arch="arm64"), prepared) == "arm64"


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
