# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit tests for SWE-bench container configuration validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentinfer.agentbench.benchkit.cli import _apply_cli_overrides, _parser
from agentinfer.agentbench.benchkit.config import AgentBenchConfig, load_config
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

CONFIG = Path(__file__).resolve().parents[3] / "agentinfer" / "agentbench" / "configs" / "swebench_vllm_dsh.yaml"


def payload(**container):
    return {
        "dataset": {"name": "swebench_verified"},
        "agent": {
            "type": "dsh",
            "sandbox": "container",
            "container": {
                "arch": "arm64",
                "node_executable": "/tmp/node",
                "dsh_package": "/tmp/dsh",
                **container,
            },
        },
        "backend": {"endpoint": "/v1/chat/completions"},
    }


def test_container_mode_allows_paths_supplied_later():
    config = AgentBenchConfig.model_validate(payload(node_executable=None, dsh_package=None))
    assert config.agent.sandbox == "container"
    assert config.agent.container.node_executable is None


def test_container_mode_rejects_non_dsh_runtime():
    raw = payload()
    raw["agent"]["type"] = "claude"
    raw["backend"]["endpoint"] = "/v1/messages"
    with pytest.raises(ValidationError, match="only supported for agent.type=dsh"):
        AgentBenchConfig.model_validate(raw)


def test_container_mode_is_limited_to_swebench():
    raw = payload()
    raw["dataset"]["name"] = "terminalbench"
    with pytest.raises(ValidationError, match="only supported for dataset.name=swebench_verified"):
        AgentBenchConfig.model_validate(raw)


def test_cli_container_flags_are_validated_together(tmp_path: Path):
    node = tmp_path / "node"
    dsh = tmp_path / "dsh"
    args = _parser().parse_args(
        [
            "run",
            "--config",
            str(CONFIG),
            "--agent-sandbox",
            "container",
            "--container-node-executable",
            str(node),
            "--container-dsh-package",
            str(dsh),
        ]
    )

    config = _apply_cli_overrides(args, load_config(CONFIG))

    assert config.agent.sandbox == "container"
    assert config.agent.container.node_executable == node
    assert config.agent.container.dsh_package == dsh


def test_default_remains_local():
    config = AgentBenchConfig.model_validate({"backend": {"endpoint": "/v1/messages"}})
    assert config.agent.sandbox == "local"
    assert config.agent.container.arch is None
