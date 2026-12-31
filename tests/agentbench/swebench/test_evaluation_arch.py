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


@pytest.mark.parametrize(
    ("machine", "explicit", "expected"),
    [("aarch64", None, "arm64"), ("x86_64", None, "x86_64"), ("aarch64", "x86_64", "x86_64")],
)
def test_explicit_arch_wins_over_the_host(monkeypatch, machine, explicit, expected):
    monkeypatch.setattr(evaluation_runner.platform, "machine", lambda: machine)
    assert evaluation_runner._resolve_arch(EvaluationConfig(arch=explicit)) == expected


@pytest.mark.parametrize(
    ("plans", "receipt", "expected"),
    [
        ([{"instance_id": "task", "arch": "x86_64"}], None, "x86_64"),
        ([], {"arch": "arm64"}, "arm64"),
        ([{"instance_id": "other", "arch": "x86_64"}], {"arch": "arm64"}, "arm64"),
    ],
)
def test_generation_arch_is_read_for_the_graded_instances(tmp_path, plans, receipt, expected):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "swebench-images.json").write_text(json.dumps({"plans": plans}))
    if receipt is not None:
        task = tmp_path / "tasks" / "task"
        task.mkdir(parents=True)
        (task / "container.json").write_text(json.dumps(receipt))
    prepared = {
        "instance_ids": ["task"],
        "generation": {"agent": {"sandbox": "container", "container": {"arch": None}}},
    }

    assert evaluation_runner._effective_arch(tmp_path, EvaluationConfig(), prepared) == expected


def test_conflicting_or_missing_container_arch_evidence_is_rejected(tmp_path):
    prepared = {
        "instance_ids": ["task"],
        "generation": {"agent": {"sandbox": "container", "container": {"arch": "x86_64"}}},
    }
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "swebench-images.json").write_text(json.dumps({"plans": [{"instance_id": "task", "arch": "arm64"}]}))
    with pytest.raises(ValueError, match="conflicts"):
        evaluation_runner._effective_arch(tmp_path, EvaluationConfig(), prepared)

    empty = tmp_path / "empty"
    empty.mkdir()
    missing = {
        "instance_ids": ["task"],
        "generation": {"agent": {"sandbox": "container", "container": {"arch": None}}},
    }
    with pytest.raises(ValueError, match="missing"):
        evaluation_runner._effective_arch(empty, EvaluationConfig(), missing)


def test_historical_local_runs_keep_the_official_x86_64_default(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation_runner.platform, "machine", lambda: "aarch64")
    prepared = {"generation": {"agent": {"sandbox": "local", "container": {"arch": "x86_64"}}}}

    assert evaluation_runner._effective_arch(tmp_path, EvaluationConfig(), prepared) == "x86_64"


@pytest.mark.parametrize("command", ["run", "evaluate"])
def test_cli_rejects_conflicting_arch_before_freezing_predictions(tmp_path, monkeypatch, caplog, command):
    task = tmp_path / "tasks" / "astropy__astropy-12907"
    task.mkdir(parents=True)
    (task / "container.json").write_text(json.dumps({"arch": "arm64"}))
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
        (tmp_path / "manifest.json").write_text(json.dumps({"config": {"benchmark": {"name": "swebench_verified"}}}))
        args = ["evaluate", "--result-path", str(tmp_path)]

    assert cli.main(args) == 1
    assert "architecture evidence conflicts" in caplog.text
    assert not (tmp_path / "evaluations").exists()
