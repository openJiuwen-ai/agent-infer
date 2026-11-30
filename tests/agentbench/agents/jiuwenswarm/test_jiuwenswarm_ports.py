# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import stat
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import psutil
import pytest

from agentinfer.agentbench.agents.jiuwenswarm import instance as instance_mod
from agentinfer.agentbench.agents.jiuwenswarm.instance import JiuwenInstance, _reserve_ports
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def test_concurrent_instances_reserve_disjoint_ports_and_release_on_stop(tmp_path: Path) -> None:
    """Concurrent JiuwenInstance allocations must never receive overlapping ports."""

    seed_leases = _reserve_ports(6)
    p1, p2, p3, p4, p5, p6 = (lease.port for lease in seed_leases)
    for lease in seed_leases:
        lease.release()
    ports_seq = iter([p1, p2, p3, p1, p2, p4, p5, p6])
    real_socket = socket.socket

    class FakeTcpSocket:
        def __init__(self, family: int, kind: int, *args: Any, **kwargs: Any) -> None:
            if family == socket.AF_INET and kind == socket.SOCK_STREAM and not args and not kwargs:
                self._real: socket.socket | None = None
                self._port = next(ports_seq)
            else:
                self._real = real_socket(family, kind, *args, **kwargs)
                self._port = 0

        def bind(self, addr: Any) -> None:
            if self._real is not None:
                self._real.bind(addr)

        def getsockname(self) -> tuple[str, int]:
            return ("127.0.0.1", self._port)

        def close(self) -> None:
            if self._real is not None:
                self._real.close()

    with patch("agentinfer.agentbench.agents.jiuwenswarm.instance.socket.socket", FakeTcpSocket):
        a = JiuwenInstance(
            executable=tmp_path / "jiuwenswarm",
            artifact_dir=tmp_path / "a",
            workspace=tmp_path,
            session_id="s1",
            api_base_url="http://127.0.0.1:8000/v1",
            model="test-model",
            completion_timeout_seconds=60,
        )
        b = JiuwenInstance(
            executable=tmp_path / "jiuwenswarm",
            artifact_dir=tmp_path / "b",
            workspace=tmp_path,
            session_id="s2",
            api_base_url="http://127.0.0.1:8000/v1",
            model="test-model",
            completion_timeout_seconds=60,
        )
    try:
        ports_a = {a.web_port, a.agent_server_port, a.gateway_port}
        ports_b = {b.web_port, b.agent_server_port, b.gateway_port}
        assert ports_a == {p1, p2, p3}
        assert ports_b == {p4, p5, p6}
        assert ports_a.isdisjoint(ports_b)
    finally:
        asyncio.run(a.stop())
        asyncio.run(b.stop())

    instances = [
        JiuwenInstance(
            executable=tmp_path / "jiuwenswarm",
            artifact_dir=tmp_path / f"task-{i}",
            workspace=tmp_path,
            session_id=f"s-{i}",
            api_base_url="http://127.0.0.1:8000/v1",
            model="test-model",
            completion_timeout_seconds=60,
        )
        for i in range(100)
    ]
    try:
        all_ports = [p for inst in instances for p in (inst.web_port, inst.agent_server_port, inst.gateway_port)]
        assert len(all_ports) == 300
        assert len(set(all_ports)) == 300
    finally:
        for inst in instances:
            asyncio.run(inst.stop())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux abstract Unix socket reservation")
def test_cross_process_abstract_socket_claim_skips_occupied_port() -> None:
    """Ports claimed via Linux abstract socket by another process must be skipped."""

    seed_leases = _reserve_ports(2)
    busy_port, free_port = seed_leases[0].port, seed_leases[1].port
    for lease in seed_leases:
        lease.release()

    external_claim = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    external_claim.bind(f"\0agentinfer.jiuwenswarm.port.{busy_port}")
    real_socket = socket.socket
    ports_seq = iter([busy_port, free_port])

    class FakeTcpSocket:
        def __init__(self, family: int, kind: int, *args: Any, **kwargs: Any) -> None:
            if family == socket.AF_INET and kind == socket.SOCK_STREAM and not args and not kwargs:
                self._real: socket.socket | None = None
                self._port = next(ports_seq)
            else:
                self._real = real_socket(family, kind, *args, **kwargs)
                self._port = 0

        def bind(self, addr: Any) -> None:
            if self._real is not None:
                self._real.bind(addr)

        def getsockname(self) -> tuple[str, int]:
            return ("127.0.0.1", self._port)

        def close(self) -> None:
            if self._real is not None:
                self._real.close()

    try:
        with patch("agentinfer.agentbench.agents.jiuwenswarm.instance.socket.socket", FakeTcpSocket):
            leases = _reserve_ports(1)
        try:
            assert leases[0].port == free_port
        finally:
            leases[0].release()
    finally:
        external_claim.close()


def test_start_app_services_retries_with_fresh_ports_on_bind_collision(tmp_path: Path) -> None:
    """If jiuwenswarm-start exits with Errno 98, _start_app_services reallocates ports and retries."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    attempts_log = tmp_path / "attempts.jsonl"

    stub_lines = [
        f"#!{sys.executable}",
        "import json, os, sys, time",
        "from pathlib import Path",
        f"log_path = Path({str(attempts_log)!r})",
        "attempt = len(log_path.read_text().splitlines()) + 1 if log_path.exists() else 1",
        'ports = [int(os.environ["WEB_PORT"]), int(os.environ["AGENT_SERVER_PORT"]), int(os.environ["GATEWAY_PORT"])]',
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    fh.write(json.dumps({"attempt": attempt, "ports": ports}) + chr(10))',
        "if attempt == 1:",
        "    sys.stderr.write(f\"OSError: [Errno 98] error while attempting to bind on address ('127.0.0.1', {ports[2]}): address already in use\" + chr(10))",
        "    sys.stderr.flush()",
        "    sys.exit(1)",
        "time.sleep(30)",
    ]
    _write_executable(bin_dir / "jiuwenswarm-start", "\n".join(stub_lines) + "\n")

    inst = JiuwenInstance(
        executable=bin_dir / "jiuwenswarm",
        artifact_dir=artifact_dir,
        workspace=tmp_path,
        session_id="retry-session",
        api_base_url="http://127.0.0.1:8000/v1",
        model="test-model",
        completion_timeout_seconds=60,
    )
    first_ports = (inst.web_port, inst.agent_server_port, inst.gateway_port)

    async def fake_wait_ready() -> None:
        assert inst._process is not None
        for _ in range(50):
            if inst._process.returncode is not None:
                raise RuntimeError(f"jiuwenswarm-start exited during startup with code {inst._process.returncode}")
            if attempts_log.exists() and len(attempts_log.read_text().splitlines()) >= 2:
                return
            await asyncio.sleep(0.05)
        raise TimeoutError("stub did not reach attempt 2")

    async def run() -> None:
        with patch.object(inst, "_wait_ready", side_effect=fake_wait_ready):
            await inst._start_app_services()
        await inst.stop()

    asyncio.run(run())
    records = [json.loads(line) for line in attempts_log.read_text().splitlines()]
    assert len(records) == 2
    assert tuple(records[0]["ports"]) == first_ports
    assert set(records[0]["ports"]).isdisjoint(set(records[1]["ports"]))
    assert (inst.web_port, inst.agent_server_port, inst.gateway_port) == tuple(records[1]["ports"])


def test_jiuwenbox_server_retries_with_fresh_port_on_bind_collision(tmp_path: Path) -> None:
    """If jiuwenbox-server exits with address already in use, _start_jiuwenbox_server reallocates and retries."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    attempts_log = tmp_path / "box-attempts.jsonl"

    stub_lines = [
        f"#!{sys.executable}",
        "import json, sys, time",
        "from pathlib import Path",
        f"log_path = Path({str(attempts_log)!r})",
        "attempt = len(log_path.read_text().splitlines()) + 1 if log_path.exists() else 1",
        'listen_url = sys.argv[sys.argv.index("--listen") + 1]',
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    fh.write(json.dumps({"attempt": attempt, "url": listen_url}) + chr(10))',
        "if attempt == 1:",
        '    sys.stderr.write("OSError: [Errno 98] Address already in use" + chr(10))',
        "    sys.stderr.flush()",
        "    sys.exit(1)",
        "time.sleep(30)",
    ]
    _write_executable(bin_dir / "jiuwenbox-server", "\n".join(stub_lines) + "\n")

    inst = JiuwenInstance(
        executable=bin_dir / "jiuwenswarm",
        artifact_dir=artifact_dir,
        workspace=tmp_path,
        session_id="box-retry",
        api_base_url="http://127.0.0.1:8000/v1",
        model="test-model",
        completion_timeout_seconds=60,
    )

    def healthy_on_second_attempt(_url: str) -> bool:
        return attempts_log.exists() and len(attempts_log.read_text().splitlines()) >= 2

    async def run() -> None:
        with patch.object(instance_mod, "_jiuwenbox_healthy", side_effect=healthy_on_second_attempt):
            await inst._start_jiuwenbox_server()
        await inst.stop()

    asyncio.run(run())
    records = [json.loads(line) for line in attempts_log.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["url"] != records[1]["url"]
    assert inst.jiuwenbox_url == records[1]["url"]


def _pid_is_alive(pid: int) -> bool:
    try:
        return instance_mod._worker_alive(psutil.Process(pid))
    except psutil.NoSuchProcess:
        return False


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group reaping")
def test_start_app_services_reaps_process_group_children_before_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Orphaned child processes from a failed attempt must be reaped before retrying."""

    monkeypatch.setattr(instance_mod, "_GROUP_REAP_TIMEOUT_SECONDS", 0.2)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    attempts_log = tmp_path / "reap-attempts.jsonl"

    stub_lines = [
        f"#!{sys.executable}",
        "import json, os, subprocess, sys, time",
        "from pathlib import Path",
        "import psutil",
        f"log_path = Path({str(attempts_log)!r})",
        'existing = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()] if log_path.exists() else []',
        "attempt = len(existing) + 1",
        'ports = [int(os.environ["WEB_PORT"]), int(os.environ["AGENT_SERVER_PORT"]), int(os.environ["GATEWAY_PORT"])]',
        "if attempt == 1:",
        '    normal = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])',
        "    stubborn = subprocess.Popen(",
        "        [",
        "            sys.executable,",
        '            "-c",',
        "            \"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)\",",
        "        ],",
        "        stdout=subprocess.PIPE,",
        "        text=True,",
        "    )",
        "    assert stubborn.stdout is not None",
        "    stubborn.stdout.readline()",
        "    stubborn.stdout.close()",
        '    with log_path.open("a", encoding="utf-8") as fh:',
        '        fh.write(json.dumps({"attempt": 1, "ports": ports, "child_pids": [normal.pid, stubborn.pid]}) + chr(10))',
        "    sys.stderr.write(f\"OSError: [Errno 98] error while attempting to bind on address ('127.0.0.1', {ports[2]}): address already in use\" + chr(10))",
        "    sys.stderr.flush()",
        "    sys.exit(1)",
        "alive = []",
        'for pid in existing[0]["child_pids"]:',
        "    try:",
        "        proc = psutil.Process(pid)",
        "        alive.append(proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE)",
        "    except psutil.NoSuchProcess:",
        "        alive.append(False)",
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    fh.write(json.dumps({"attempt": 2, "ports": ports, "attempt1_children_alive": alive}) + chr(10))',
        "time.sleep(30)",
    ]
    _write_executable(bin_dir / "jiuwenswarm-start", "\n".join(stub_lines) + "\n")

    inst = JiuwenInstance(
        executable=bin_dir / "jiuwenswarm",
        artifact_dir=artifact_dir,
        workspace=tmp_path,
        session_id="reap-session",
        api_base_url="http://127.0.0.1:8000/v1",
        model="test-model",
        completion_timeout_seconds=60,
    )

    async def fake_wait_ready() -> None:
        assert inst._process is not None
        for _ in range(100):
            if inst._process.returncode is not None:
                raise RuntimeError(f"jiuwenswarm-start exited during startup with code {inst._process.returncode}")
            if attempts_log.exists() and len(attempts_log.read_text(encoding="utf-8").splitlines()) >= 2:
                return
            await asyncio.sleep(0.05)
        raise TimeoutError("stub did not reach attempt 2")

    async def run() -> None:
        try:
            with patch.object(inst, "_wait_ready", side_effect=fake_wait_ready):
                await inst._start_app_services()
        finally:
            await inst.stop()

    try:
        asyncio.run(run())
        records = [json.loads(line) for line in attempts_log.read_text(encoding="utf-8").splitlines()]
        assert len(records) == 2
        assert records[1]["attempt1_children_alive"] == [False, False]
        for pid in records[0]["child_pids"]:
            assert not _pid_is_alive(pid)
        assert set(records[0]["ports"]).isdisjoint(set(records[1]["ports"]))
    finally:
        if attempts_log.exists():
            first_line = attempts_log.read_text(encoding="utf-8").splitlines()
            if first_line:
                for pid in json.loads(first_line[0]).get("child_pids", []):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
