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

CONFIG = Path(__file__).resolve().parents[3] / "agentinfer" / "agentbench" / "configs" / "swebench_vllm.yaml"


def payload(**container: object) -> dict:
    return {
        "benchmark": {"name": "swebench_verified"},
        "agent": {
            "type": "dsh",
            "sandbox": "container",
            "container": {"arch": "arm64", "node_executable": "/tmp/node", "dsh_package": "/tmp/dsh", **container},
        },
        "backend": {"endpoint": "/v1/chat/completions"},
    }


def test_container_mode_allows_paths_supplied_later():
    config = AgentBenchConfig.model_validate(payload(node_executable=None, dsh_package=None))
    assert (config.agent.sandbox, config.agent.container.node_executable) == ("container", None)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"agent": {"type": "claude"}}, "only supported for agent.type=dsh"),
        ({"benchmark": {"name": "terminalbench"}}, "only supported for benchmark.name=swebench_verified"),
    ],
)
def test_container_mode_rejects_other_runtimes_and_benchmarks(change, message):
    raw = payload()
    for section, values in change.items():
        raw[section] = {**raw[section], **values}
    if raw["agent"]["type"] == "claude":
        raw["backend"]["endpoint"] = "/v1/messages"

    with pytest.raises(ValidationError, match=message):
        AgentBenchConfig.model_validate(raw)


def test_cli_container_flags_are_validated_and_merged_together(tmp_path):
    node, dsh = tmp_path / "node", tmp_path / "dsh"
    args = _parser().parse_args(
        [
            "run",
            "--config",
            str(CONFIG),
            "--agent-type",
            "dsh",
            "--agent-profile",
            "single",
            "--agent-executable",
            "dsh",
            "--agent-sandbox",
            "container",
            "--container-node-executable",
            str(node),
            "--container-dsh-package",
            str(dsh),
            "--container-mirror",
            "mirror",
        ]
    )

    config = _apply_cli_overrides(args, load_config(CONFIG))

    assert config.agent.sandbox == "container"
    assert (config.agent.container.node_executable, config.agent.container.dsh_package) == (node, dsh)
    assert config.agent.container.registry.mirrors == ["mirror"]


def test_default_remains_local():
    config = AgentBenchConfig.model_validate({"backend": {"endpoint": "/v1/messages"}})
    assert (config.agent.sandbox, config.agent.container.arch) == ("local", None)
