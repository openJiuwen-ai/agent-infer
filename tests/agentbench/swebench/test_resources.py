# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Resource policies are validated before the first Docker command."""

import subprocess
import tarfile
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from agentinfer.agentbench.benchkit.config import AgentBenchConfig
from agentinfer.agentbench.benchkit.container_resources import ContainerResources
from agentinfer.agentbench.benchkit.swebench import container, transfer
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"cpus": True},
        {"cpus": -1},
        {"cpus": 0.001},
        {"cpus": float("nan")},
        {"memory_mib": 0},
        {"pids_limit": -1},
        {"cpuset_cpus": "2-1"},
        {"cpuset_mems": "0,1,"},
        {"cgroup_parent": "../bad"},
        {"cgroup_parent": "/"},
        {"memory_mb": 1234},
    ],
)
def test_invalid_limits(invalid):
    with pytest.raises(ValidationError):
        ContainerResources(**invalid)


def test_local_sandbox_rejects_unenforced_limits():
    with pytest.raises(ValidationError, match="resources requires"):
        AgentBenchConfig.model_validate({"agent": {"sandbox": "local", "container": {"resources": {"cpus": 1}}}})


def test_container_limits_and_no_implicit_defaults(monkeypatch):
    commands = []

    def invoke(args, *, timeout):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, b"cid\n", b"")

    monkeypatch.setattr(container, "_run", invoke)
    spec = container.ContainerSpec(image="test", platform="linux/arm64")
    container.ContainerRuntime.start(spec, name="task", run_id="run")
    assert "--cpu-quota" not in commands[0] and "--memory" not in commands[0]
    cfg = AgentBenchConfig.model_validate(
        {
            "agent": {
                "type": "dsh",
                "sandbox": "container",
                "container": {
                    "resources": {
                        "cpus": 0.5,
                        "memory_mib": 512,
                        "cpuset_cpus": "2,4-5",
                        "cpuset_mems": "0",
                        "pids_limit": 128,
                        "cgroup_parent": "/bench",
                    }
                },
            },
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    limits = cfg.agent.container.resources
    spec = container.ContainerSpec(image="test", platform="linux/arm64", network="none", resources=limits)
    host = {
        "CpuPeriod": 100000,
        "CpuQuota": 50000,
        "Memory": 536870912,
        "MemorySwap": 536870912,
        "CpusetCpus": "2,4-5",
        "CpusetMems": "0",
        "PidsLimit": 128,
        "CgroupParent": "/bench",
    }
    monkeypatch.setattr(container.ContainerRuntime, "inspect", lambda self, timeout: {"HostConfig": host})
    container.ContainerRuntime.start(spec, name="task", run_id="run")
    args = commands[-1]
    assert args[-2:] == ["test", "infinity"]
    for key, value in {
        "--cpu-period": "100000",
        "--cpu-quota": "50000",
        "--cpuset-cpus": "2,4-5",
        "--cpuset-mems": "0",
        "--memory": "536870912",
        "--memory-swap": "536870912",
        "--pids-limit": "128",
        "--cgroup-parent": "/bench",
        "--network": "none",
    }.items():
        assert args[args.index(key) + 1] == value
    host["CpuQuota"] = 0
    with pytest.raises(container.ContainerError, match="CpuQuota"):
        container.ContainerRuntime.start(spec, name="task", run_id="run")
    assert commands[-1] == ["docker", "rm", "-f", "cid"]


def test_paced_transfer_writes_a_readable_archive_inside_the_container(monkeypatch, tmp_path):
    node = tmp_path / "node"
    node.write_bytes(b"node binary")
    modules = tmp_path / "node_modules"
    modules.mkdir()
    (modules / "bin.js").write_bytes(b"x" * (160 * 1024))
    (tmp_path / ".npmrc").write_text("not part of the runtime")
    archive_path = tmp_path / "runtime.tar"
    proc = MagicMock(returncode=0)
    proc.__enter__.return_value = proc
    proc.poll.return_value = 0
    popen = MagicMock(return_value=proc)
    monkeypatch.setattr(transfer.subprocess, "Popen", popen)
    with archive_path.open("wb") as proc.stdin:
        transfer.stream_runtime(
            "worker", [(node, "/opt/node"), (modules, "/opt/node_modules")], mib_per_second=16, deadline=None
        )
    command = popen.call_args.args[0]
    assert command[:5] == ["docker", "exec", "-i", "worker", "tar"]
    assert "--no-same-owner" in command
    with tarfile.open(archive_path) as archive:
        assert archive.getnames() == ["opt/node", "opt/node_modules", "opt/node_modules/bin.js"]
        for name, path in [("opt/node", node), ("opt/node_modules/bin.js", modules / "bin.js")]:
            entry = archive.extractfile(name)
            assert entry is not None and entry.read() == path.read_bytes()
    proc.kill.assert_not_called()
