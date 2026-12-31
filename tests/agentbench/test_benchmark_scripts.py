# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Exercise the benchmark launchers without starting any services."""

import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.mark.parametrize("custom", [False, True], ids=["default", "custom"])
@pytest.mark.parametrize(
    ("script", "config_var", "runs"),
    [
        ("run-baseline-smoke.sh", "CONFIG", 1),
        ("run-router-e2e-compare.sh", "BASELINE_CONFIG", 2),
        ("run-scheduler-e2e-compare.sh", "CONFIG", 2),
    ],
)
def test_benchmark_config_args(tmp_path: Path, script: str, config_var: str, runs: int, custom: bool) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "activate").touch()

    def stub(name: str, body: str) -> None:
        executable = bin_dir / name
        executable.write_text(f"#!/bin/sh\n{body}\n")
        executable.chmod(0o755)

    for name in ("claude", "curl", "python"):
        stub(name, "exit 0")
    stub(
        "vllm",
        r"""[ "$4" = run ] || exit 0
printf '%s\0' "$@"
printf '\n'""",
    )
    # The scheduler checks that the candidate created its lifecycle socket.
    stub(
        "tmux",
        """[ "$1" != has-session ] || exit 1
case "$*" in
  *AGENTCACHE_VLLM_LIFECYCLE_SOCKET*)
    "$PYTHON_BIN" -c 'import socket, sys; socket.socket(socket.AF_UNIX).bind(sys.argv[1])' "$LIFECYCLE_SOCKET" ;;
esac""",
    )
    env = {
        "PATH": f"{bin_dir}:/bin:/usr/bin",
        "REPO": str(tmp_path),
        "VENV": str(tmp_path),
        "MODEL": "test",
        "LIFECYCLE_SOCKET": "test.sock",
        "PYTHON_BIN": sys.executable,
    }
    configs = tmp_path / "agentinfer/agentbench/configs"
    config = configs / ("custom config.yaml" if custom else "swebench_vllm.yaml")
    if custom:
        env[config_var] = str(config)
    result = subprocess.run(
        ["bash", str(Path(__file__).with_name(script))],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    commands = result.stdout.splitlines()
    assert len(commands) == runs, result.stderr
    for index, command in enumerate(commands):
        args = command.removesuffix("\0").split("\0")
        router_candidate = config_var == "BASELINE_CONFIG" and index == 1
        expected = configs / "swebench_agentinfer.yaml" if router_candidate else config
        assert args[args.index("--config") + 1] == str(expected)
        assert "" not in args
        if custom and runs == 1:
            assert "--agent-executable" not in args
        else:
            assert args[args.index("--agent-executable") + 1] == "claude"
        for option, value in [
            ("--agent-type", "claude"),
            ("--agent-profile", "plan-subagent"),
            ("--endpoint", "/v1/messages"),
        ]:
            if custom or router_candidate:
                assert option not in args
            else:
                assert args[args.index(option) + 1] == value
