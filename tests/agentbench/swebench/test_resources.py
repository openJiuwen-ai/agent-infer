# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Resource policies are validated before the first Docker command."""

import io
import subprocess
import tarfile
import threading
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


def test_local_sandbox_rejects_a_transfer_rate():
    with pytest.raises(ValidationError, match="runtime_copy_mib_per_second requires"):
        AgentBenchConfig.model_validate(
            {"agent": {"sandbox": "local", "container": {"runtime_copy_mib_per_second": 8}}}
        )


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
    spec = container.ContainerSpec(image="test", platform="linux/arm64", network="host", resources=limits)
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
    inspect_timeouts = []

    def inspect(self, *, timeout=60.0):
        inspect_timeouts.append(timeout)
        return {"HostConfig": host}

    monkeypatch.setattr(container.ContainerRuntime, "inspect", inspect)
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
        "--network": "host",
    }.items():
        assert args[args.index(key) + 1] == value
    assert 0 < inspect_timeouts[0] <= 10
    host["CpuQuota"] = 0
    with pytest.raises(container.ContainerError, match="CpuQuota"):
        container.ContainerRuntime.start(spec, name="task", run_id="run")
    assert commands[-1] == ["docker", "rm", "-f", "cid"]


def test_limit_verification_distinguishes_missing_host_config(monkeypatch):
    commands = []

    def invoke(args, *, timeout):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, b"cid\n", b"")

    monkeypatch.setattr(container, "_run", invoke)
    monkeypatch.setattr(container.ContainerRuntime, "inspect", lambda self, *, timeout=60.0: {})
    limits = ContainerResources(cpus=0.5)
    spec = container.ContainerSpec(image="test", platform="linux/arm64", resources=limits)

    with pytest.raises(container.ContainerError, match="no HostConfig"):
        container.ContainerRuntime.start(spec, name="task", run_id="run")

    assert commands[-1] == ["docker", "rm", "-f", "cid"]


def test_limit_verification_keeps_the_mismatch_when_cleanup_fails(monkeypatch):
    commands = []

    def invoke(args, *, timeout):
        commands.append(args)
        if args[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(args, 1, b"", b"rm failed")
        return subprocess.CompletedProcess(args, 0, b"cid\n", b"")

    monkeypatch.setattr(container, "_run", invoke)
    monkeypatch.setattr(container.ContainerRuntime, "inspect", lambda self, *, timeout=60.0: {"HostConfig": {}})
    limits = ContainerResources(memory_mib=6)
    spec = container.ContainerSpec(image="test", platform="linux/arm64", resources=limits)

    with pytest.raises(container.ContainerError, match="limits not applied: Memory"):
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


def test_paced_transfer_watchdog_kills_a_blocked_write(monkeypatch, tmp_path):
    node = tmp_path / "node"
    node.write_bytes(b"node")
    killed = threading.Event()
    timer_state: dict[str, object] = {}

    class FakeStdin:
        def write(self, data):
            timer_state["killed_during_write"] = killed.wait(5)
            raise BrokenPipeError

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakeProc:
        returncode = None

        def __init__(self):
            self.stdin = FakeStdin()

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9
            killed.set()

        def wait(self, timeout=None):
            return self.returncode

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    proc = FakeProc()

    class FakeTimer:
        def __init__(self, interval, function):
            timer_state["interval"] = interval
            self.function = function

        def start(self):
            timer_state["started"] = True
            threading.Thread(target=self.function, daemon=True).start()

        def cancel(self):
            timer_state["cancelled"] = True

    monkeypatch.setattr(transfer.threading, "Timer", FakeTimer)
    monkeypatch.setattr(transfer.subprocess, "Popen", lambda *args, **kwargs: proc)

    with pytest.raises(container.ContainerError, match="dependency transfer interrupted"):
        transfer.stream_runtime("worker", [(node, "/opt/node")], mib_per_second=16, deadline=None)

    assert timer_state["started"] is True and timer_state["interval"] > 0
    assert timer_state["killed_during_write"] is True
    assert proc.returncode == -9


def test_dependency_extraction_failure_reports_stderr(monkeypatch, tmp_path):
    node = tmp_path / "node"
    node.write_bytes(b"node")

    class FakeProc:
        returncode = 2

        def __init__(self):
            self.stdin = io.BytesIO()

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            return self.returncode

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def popen(command, stdin=None, stdout=None, stderr=None, **kwargs):
        stderr.write(b"tar: not found\n")
        return FakeProc()

    monkeypatch.setattr(transfer.subprocess, "Popen", popen)

    with pytest.raises(container.ContainerError, match="dependency extraction failed: tar: not found"):
        transfer.stream_runtime("worker", [(node, "/opt/node")], mib_per_second=16, deadline=None)
