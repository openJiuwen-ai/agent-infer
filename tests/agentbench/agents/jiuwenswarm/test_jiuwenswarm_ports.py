# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from __future__ import annotations

import asyncio
import contextlib
import errno
import functools
import ipaddress
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import psutil
import pytest
import yaml

from agentinfer.agentbench.agents.jiuwenswarm import instance as instance_mod
from agentinfer.agentbench.agents.jiuwenswarm.instance import JiuwenInstance, _reserve_ports
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def test_concurrent_instances_reserve_disjoint_ports_and_release_on_stop(tmp_path: Path) -> None:
    """Concurrent JiuwenInstance allocations must never receive overlapping ports."""

    seed_leases = _reserve_ports(8, max_port=instance_mod._WORKSWARM_MAX_SERVICE_PORT)
    p1, p2, p3, p4, p5, p6, p7, p8 = (lease.port for lease in seed_leases)
    for lease in seed_leases:
        lease.release()
    ports_seq = iter([p1, p2, p3, p4, p1, p2, p5, p6, p7, p8])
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
        ports_a = {a.web_port, a.agent_server_port, a.gateway_port, a.frontend_port}
        ports_b = {b.web_port, b.agent_server_port, b.gateway_port, b.frontend_port}
        assert ports_a == {p1, p2, p3, p4}
        assert ports_b == {p5, p6, p7, p8}
        assert ports_a.isdisjoint(ports_b)
        assert a.environment["FRONTEND_PORT"] == str(a.frontend_port)
        assert a.environment["JIUWENSWARM_FRONTEND_PORT"] == str(a.frontend_port)
    finally:
        asyncio.run(a.stop())
        asyncio.run(b.stop())
    assert ports_a.isdisjoint(instance_mod._RESERVED_PORTS)
    assert ports_b.isdisjoint(instance_mod._RESERVED_PORTS)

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
        all_ports = [
            p
            for inst in instances
            for p in (inst.web_port, inst.agent_server_port, inst.gateway_port, inst.frontend_port)
        ]
        assert len(all_ports) == 400
        assert len(set(all_ports)) == 400
        assert all(p <= instance_mod._WORKSWARM_MAX_SERVICE_PORT for p in all_ports)
    finally:
        for inst in instances:
            asyncio.run(inst.stop())
    assert set(all_ports).isdisjoint(instance_mod._RESERVED_PORTS)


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
        (
            'ports = [int(os.environ["WEB_PORT"]), int(os.environ["AGENT_SERVER_PORT"]), '
            'int(os.environ["GATEWAY_PORT"]), int(os.environ["FRONTEND_PORT"])]'
        ),
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    row = {"attempt": attempt, "ports": ports, "jw_frontend": int(os.environ["JIUWENSWARM_FRONTEND_PORT"])}',
        "    fh.write(json.dumps(row) + chr(10))",
        "if attempt == 1:",
        "    msg = f\"OSError: [Errno 98] error while attempting to bind on address ('127.0.0.1', {ports[2]}): \"",
        '    sys.stderr.write(msg + "address already in use" + chr(10))',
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
    first_ports = (inst.web_port, inst.agent_server_port, inst.gateway_port, inst.frontend_port)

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
        try:
            with patch.object(inst, "_wait_ready", side_effect=fake_wait_ready):
                await inst._start_app_services()
        finally:
            await inst.stop()

    asyncio.run(run())
    records = [json.loads(line) for line in attempts_log.read_text().splitlines()]
    assert len(records) == 2
    assert tuple(records[0]["ports"]) == first_ports
    assert set(records[0]["ports"]).isdisjoint(set(records[1]["ports"]))
    assert (inst.web_port, inst.agent_server_port, inst.gateway_port, inst.frontend_port) == tuple(records[1]["ports"])
    assert records[0]["jw_frontend"] == records[0]["ports"][3]
    assert records[1]["jw_frontend"] == records[1]["ports"][3]
    assert records[0]["jw_frontend"] != records[1]["jw_frontend"]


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
        try:
            with (
                patch.object(
                    instance_mod,
                    "_owns_jiuwenbox_port",
                    side_effect=lambda _pid, _port: healthy_on_second_attempt(""),
                ),
                patch.object(instance_mod, "_jiuwenbox_healthy", side_effect=healthy_on_second_attempt),
            ):
                await inst._start_jiuwenbox_server()
        finally:
            await inst.stop()

    asyncio.run(run())
    records = [json.loads(line) for line in attempts_log.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["url"] != records[1]["url"]
    assert inst.jiuwenbox_url == records[1]["url"]
    assert "Address already in use" in (artifact_dir / "jiuwenbox-server.stderr.log").read_text(encoding="utf-8")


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
        'raw_lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []',
        "existing = [json.loads(line) for line in raw_lines]",
        "attempt = len(existing) + 1",
        (
            'ports = [int(os.environ["WEB_PORT"]), int(os.environ["AGENT_SERVER_PORT"]), '
            'int(os.environ["GATEWAY_PORT"]), int(os.environ["FRONTEND_PORT"])]'
        ),
        "if attempt == 1:",
        '    normal = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])',
        "    stubborn_cmd = (",
        '        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "',
        "        \"print('ready', flush=True); time.sleep(60)\"",
        "    )",
        "    stubborn = subprocess.Popen(",
        '        [sys.executable, "-c", stubborn_cmd],',
        "        stdout=subprocess.PIPE,",
        "        text=True,",
        "    )",
        "    assert stubborn.stdout is not None",
        "    stubborn.stdout.readline()",
        "    stubborn.stdout.close()",
        '    with log_path.open("a", encoding="utf-8") as fh:',
        '        row = {"attempt": 1, "ports": ports, "child_pids": [normal.pid, stubborn.pid]}',
        "        fh.write(json.dumps(row) + chr(10))",
        "    msg = f\"OSError: [Errno 98] error while attempting to bind on address ('127.0.0.1', {ports[2]}): \"",
        '    sys.stderr.write(msg + "address already in use" + chr(10))',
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


def _make_test_instance(bin_dir: Path, artifact_dir: Path, workspace: Path, session_id: str) -> JiuwenInstance:
    return JiuwenInstance(
        executable=bin_dir / "jiuwenswarm",
        artifact_dir=artifact_dir,
        workspace=workspace,
        session_id=session_id,
        api_base_url="http://127.0.0.1:8000/v1",
        model="test-model",
        completion_timeout_seconds=60,
    )


async def _wait_for_stub_attempts(inst: JiuwenInstance, attempts_log: Path, target: int) -> None:
    assert inst._process is not None
    for _ in range(50):
        if inst._process.returncode is not None:
            raise RuntimeError(f"jiuwenswarm-start exited during startup with code {inst._process.returncode}")
        if attempts_log.exists() and len(attempts_log.read_text(encoding="utf-8").splitlines()) >= target:
            return
        await asyncio.sleep(0.05)
    raise TimeoutError(f"stub did not reach attempt {target}")


async def _wait_for_stub_exit(inst: JiuwenInstance) -> None:
    assert inst._process is not None
    code = await inst._process.wait()
    raise RuntimeError(f"jiuwenswarm-start exited during startup with code {code}")


def _start_foreign_health_listener() -> tuple[int, Callable[[], None]]:
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(0.1)
    port = int(server.getsockname()[1])
    stop_event = threading.Event()
    response = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"

    def _serve() -> None:
        while not stop_event.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn, contextlib.suppress(OSError):
                conn.recv(1024)
                conn.sendall(response)

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()

    def _shutdown() -> None:
        stop_event.set()
        server.close()
        thread.join(timeout=2)

    return port, _shutdown


def _write_real_jiuwenbox_stub(bin_dir: Path, attempts_log: Path) -> None:
    stub_lines = [
        f"#!{sys.executable}",
        "import http.server, json, sys, time",
        "from pathlib import Path",
        "from urllib.parse import urlparse",
        f"log_path = Path({str(attempts_log)!r})",
        'listen_url = sys.argv[sys.argv.index("--listen") + 1]',
        "port = int(urlparse(listen_url).port)",
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    fh.write(json.dumps({"port": port, "url": listen_url}) + chr(10))',
        "class Handler(http.server.BaseHTTPRequestHandler):",
        "    def do_GET(self):",
        '        self.send_response(200 if self.path == "/health" else 404)',
        "        self.end_headers()",
        "    def log_message(self, *_args):",
        "        pass",
        "try:",
        '    server = http.server.HTTPServer(("127.0.0.1", port), Handler)',
        "except OSError as exc:",
        '    sys.stderr.write(f"OSError: {exc}" + chr(10))',
        "    sys.stderr.flush()",
        "    time.sleep(0.25)",
        "    sys.exit(3)",
        "server.serve_forever()",
    ]
    _write_executable(bin_dir / "jiuwenbox-server", "\n".join(stub_lines) + "\n")


def test_jiuwenbox_server_ignores_foreign_healthy_listener_and_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_start_jiuwenbox_server must verify listener ownership before accepting /health 200."""

    foreign_port, stop_foreign = _start_foreign_health_listener()
    bin_dir, artifact_dir = tmp_path / "bin", tmp_path / "artifacts"
    bin_dir.mkdir()
    artifact_dir.mkdir()
    attempts_log = tmp_path / "box-foreign-attempts.jsonl"
    _write_real_jiuwenbox_stub(bin_dir, attempts_log)
    inst = _make_test_instance(bin_dir, artifact_dir, tmp_path, "box-foreign-owner")
    real_reserve = instance_mod._reserve_ports
    calls = 0

    def reserve_foreign_first(count: int, *, exclude: Any = ()) -> list[instance_mod._PortLease]:
        nonlocal calls
        calls += 1
        return (
            [instance_mod._PortLease(port=foreign_port)]
            if calls == 1 and count == 1
            else real_reserve(count, exclude=exclude)
        )

    monkeypatch.setattr(instance_mod, "_reserve_ports", reserve_foreign_first)

    async def run() -> None:
        try:
            await inst._start_jiuwenbox_server()
            assert inst.jiuwenbox_port != foreign_port
        finally:
            await inst.stop()

    try:
        asyncio.run(run())
    finally:
        stop_foreign()

    records = [json.loads(line) for line in attempts_log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["port"] == foreign_port
    assert records[1]["port"] != foreign_port
    assert inst.jiuwenbox_url == records[1]["url"]
    assert (
        "address already in use" in (artifact_dir / "jiuwenbox-server.stderr.log").read_text(encoding="utf-8").lower()
    )


@pytest.mark.parametrize("always_busy", [False, True])
def test_start_app_services_retries_on_workswarm_port_group_exhausted(tmp_path: Path, always_busy: bool) -> None:
    """WorkSwarm pre-check port-group exhaustion must trigger port reallocation and retry."""

    bin_dir, artifact_dir = tmp_path / "bin", tmp_path / "artifacts"
    bin_dir.mkdir()
    artifact_dir.mkdir()
    attempts_log = tmp_path / "precheck-attempts.jsonl"
    stub_lines = [
        f"#!{sys.executable}",
        "import json, os, sys, time",
        "from pathlib import Path",
        f"log_path = Path({str(attempts_log)!r})",
        "attempt = len(log_path.read_text().splitlines()) + 1 if log_path.exists() else 1",
        (
            'ports = [int(os.environ["WEB_PORT"]), int(os.environ["AGENT_SERVER_PORT"]), '
            'int(os.environ["GATEWAY_PORT"]), int(os.environ["FRONTEND_PORT"])]'
        ),
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    row = {"attempt": attempt, "ports": ports, "jw_frontend": int(os.environ["JIUWENSWARM_FRONTEND_PORT"])}',
        "    fh.write(json.dumps(row) + chr(10))",
        f"if attempt == 1 or {always_busy}:",
        '    sys.stderr.write("No available port group within scan_range=10" + chr(10))',
        "    sys.stderr.flush()",
        "    sys.exit(1)",
        "time.sleep(30)",
    ]
    _write_executable(bin_dir / "jiuwenswarm-start", "\n".join(stub_lines) + "\n")
    inst = _make_test_instance(bin_dir, artifact_dir, tmp_path, "precheck-retry")

    async def run() -> None:
        if always_busy:
            with patch.object(inst, "_wait_ready", new=functools.partial(_wait_for_stub_exit, inst)):
                try:
                    with pytest.raises(RuntimeError, match="exited during startup"):
                        await inst._start_app_services()
                    assert inst._process is None
                finally:
                    await inst.stop()
            return
        wait_ready = functools.partial(_wait_for_stub_attempts, inst, attempts_log, 2)
        try:
            with patch.object(inst, "_wait_ready", new=wait_ready):
                await inst._start_app_services()
        finally:
            await inst.stop()

    asyncio.run(run())
    records = [json.loads(line) for line in attempts_log.read_text().splitlines()]
    if always_busy:
        assert len(records) == 3
        return
    assert len(records) == 2
    assert set(records[0]["ports"]).isdisjoint(set(records[1]["ports"]))
    assert records[0]["ports"][3] != records[1]["ports"][3]
    assert records[1]["jw_frontend"] == records[1]["ports"][3] == inst.frontend_port
    assert inst.environment["FRONTEND_PORT"] == str(inst.frontend_port)
    assert inst.environment["JIUWENSWARM_FRONTEND_PORT"] == str(inst.frontend_port)
    assert "No available port group within scan_range=10" in (
        artifact_dir / "jiuwenswarm-services.stderr.log"
    ).read_text(encoding="utf-8")


def test_start_app_services_does_not_retry_on_config_error(tmp_path: Path) -> None:
    """Ordinary configuration errors must fail immediately without retrying."""

    bin_dir, artifact_dir = tmp_path / "bin", tmp_path / "artifacts"
    bin_dir.mkdir()
    artifact_dir.mkdir()
    attempts_log = tmp_path / "config-error-attempts.jsonl"
    stub_lines = [
        f"#!{sys.executable}",
        "import json, sys",
        "from pathlib import Path",
        f"log_path = Path({str(attempts_log)!r})",
        "attempt = len(log_path.read_text().splitlines()) + 1 if log_path.exists() else 1",
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    fh.write(json.dumps({"attempt": attempt}) + chr(10))',
        'sys.stderr.write("ConfigurationError: invalid models.defaults in config.yaml" + chr(10))',
        "sys.stderr.flush()",
        "sys.exit(1)",
    ]
    _write_executable(bin_dir / "jiuwenswarm-start", "\n".join(stub_lines) + "\n")
    inst = _make_test_instance(bin_dir, artifact_dir, tmp_path, "config-error-no-retry")

    async def run() -> None:
        try:
            with (
                patch.object(inst, "_wait_ready", new=functools.partial(_wait_for_stub_exit, inst)),
                pytest.raises(RuntimeError, match="exited during startup with code 1"),
            ):
                await inst._start_app_services()
        finally:
            await inst.stop()

    asyncio.run(run())
    assert len(attempts_log.read_text().splitlines()) == 1


def test_start_app_services_preserves_attempt1_log_and_scopes_retry_check_to_current_attempt(tmp_path: Path) -> None:
    """Retry logs must be preserved across attempts without leaking attempt-1 markers into attempt-2."""

    bin_dir, artifact_dir = tmp_path / "bin", tmp_path / "artifacts"
    bin_dir.mkdir()
    artifact_dir.mkdir()
    attempts_log = tmp_path / "scoped-log-attempts.jsonl"
    stub_lines = [
        f"#!{sys.executable}",
        "import json, sys",
        "from pathlib import Path",
        f"log_path = Path({str(attempts_log)!r})",
        "attempt = len(log_path.read_text().splitlines()) + 1 if log_path.exists() else 1",
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    fh.write(json.dumps({"attempt": attempt}) + chr(10))',
        "if attempt == 1:",
        '    sys.stderr.write("OSError: [Errno 98] address already in use" + chr(10))',
        "else:",
        '    sys.stderr.write("ConfigurationError: missing api_base in config.yaml" + chr(10))',
        "sys.stderr.flush()",
        "sys.exit(1)",
    ]
    _write_executable(bin_dir / "jiuwenswarm-start", "\n".join(stub_lines) + "\n")
    inst = _make_test_instance(bin_dir, artifact_dir, tmp_path, "scoped-log-retry")

    async def run() -> None:
        try:
            with (
                patch.object(inst, "_wait_ready", new=functools.partial(_wait_for_stub_exit, inst)),
                pytest.raises(RuntimeError, match="exited during startup with code 1"),
            ):
                await inst._start_app_services()
        finally:
            await inst.stop()

    asyncio.run(run())
    assert len(attempts_log.read_text().splitlines()) == 2
    stderr_text = (artifact_dir / "jiuwenswarm-services.stderr.log").read_text(encoding="utf-8")
    assert "OSError: [Errno 98] address already in use" in stderr_text
    assert "ConfigurationError: missing api_base in config.yaml" in stderr_text


def _write_worker_stub_package(stub_pkg: Path) -> None:
    worker_pkg = stub_pkg / "jiuwenswarm" / "server" / "worker"
    worker_pkg.mkdir(parents=True)
    for pkg_dir in (stub_pkg / "jiuwenswarm", stub_pkg / "jiuwenswarm" / "server", worker_pkg):
        (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    worker_main = "\n".join(
        [
            "import os, signal, socket, sys",
            "from pathlib import Path",
            'endpoint = sys.argv[sys.argv.index("--socket") + 1]',
            "sock_path = Path(endpoint)",
            "sock_path.parent.mkdir(parents=True, exist_ok=True)",
            "sock_path.unlink(missing_ok=True)",
            "srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)",
            "srv.bind(endpoint)",
            "srv.listen(5)",
            "srv.settimeout(0.2)",
            'runtime_dir = Path(os.environ["AGENTBENCH_JIUWEN_RUNTIME_DIR"])',
            '(runtime_dir / f"extension-{os.getpid()}.ready").touch()',
            'print(f"READY {os.getpid()}", flush=True)',
            "running = True",
            "def _stop(_sig, _frame):",
            "    global running",
            "    running = False",
            "signal.signal(signal.SIGTERM, _stop)",
            "while running:",
            "    try:",
            "        conn, _ = srv.accept()",
            "        conn.close()",
            "    except TimeoutError:",
            "        pass",
            "    except OSError:",
            "        break",
            "srv.close()",
        ]
    )
    (worker_pkg / "main.py").write_text(worker_main + "\n", encoding="utf-8")


def _write_init_and_box_stubs(bin_dir: Path) -> None:
    minimal_config = yaml.safe_dump(
        {
            "models": {"defaults": [{"model_client_config": {}}]},
            "react": {"model_name": "", "subagents": {"browser_agent": {"enabled": True}}},
            "setup_guide": {"enabled": True},
            "auto_recap": {"enabled": True},
            "updater": {"enabled": True},
            "permissions": {},
            "modes": {"code": {"memory": {"enabled": True}, "rails": [], "tools": []}},
            "hooks": {"disable_all_hooks": False},
        }
    )
    init_stub = "\n".join(
        [
            f"#!{sys.executable}",
            "import os",
            "from pathlib import Path",
            'cfg = Path(os.environ["JIUWENSWARM_HOME"]) / ".jiuwenswarm" / "config" / "config.yaml"',
            "cfg.parent.mkdir(parents=True, exist_ok=True)",
            f"cfg.write_text({minimal_config!r}, encoding='utf-8')",
        ]
    )
    _write_executable(bin_dir / "jiuwenswarm-init", init_stub + "\n")
    box_stub = "\n".join(
        [
            f"#!{sys.executable}",
            "import http.server, sys",
            "from urllib.parse import urlparse",
            'listen_url = sys.argv[sys.argv.index("--listen") + 1]',
            "port = int(urlparse(listen_url).port)",
            "class Handler(http.server.BaseHTTPRequestHandler):",
            "    def do_GET(self):",
            '        self.send_response(200 if self.path == "/health" else 404)',
            "        self.end_headers()",
            "    def log_message(self, format, *args):",
            "        pass",
            'http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()',
        ]
    )
    _write_executable(bin_dir / "jiuwenbox-server", box_stub + "\n")


_WORKER_RETRY_START_BODY = """
import json, os, socket, subprocess, sys, time
from pathlib import Path

log_path = Path(__LOG_PATH__)
raw_lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
existing = [json.loads(line) for line in raw_lines]
attempt = len(existing) + 1
endpoint = os.environ["JIUWENSWARM_RUNTIME_SOCKET"]

def _socket_alive(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(path)
        return True
    except OSError:
        return False
    finally:
        sock.close()

def _spawn_worker():
    proc = subprocess.Popen(
        [sys.executable, "-m", "jiuwenswarm.server.worker.main", "--socket", endpoint],
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    proc.stdout.close()
    assert line.startswith("READY "), f"unexpected worker banner: {line!r}"
    return proc.pid

if __FAIL_FIRST__ and attempt == 1:
    worker_pid = _spawn_worker()
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"attempt": 1, "worker_pid": worker_pid, "reused_worker": False}) + chr(10))
    sys.stderr.write("OSError: [Errno 98] address already in use" + chr(10))
    sys.stderr.flush()
    sys.exit(1)

reused = _socket_alive(endpoint)
worker_pid = existing[0]["worker_pid"] if (reused and existing) else _spawn_worker()
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"attempt": attempt, "worker_pid": worker_pid, "reused_worker": reused}) + chr(10))

listener_code = (
    "import socket, sys, time; "
    "s = socket.create_server(('127.0.0.1', int(sys.argv[1]))); "
    "print('LISTENING', flush=True); time.sleep(60)"
)
roles = (
    ("GATEWAY_PORT", "jiuwenswarm.gateway.app_gateway"),
    ("AGENT_SERVER_PORT", "jiuwenswarm.server.app_agentserver"),
)
children = []
for port_env, role in roles:
    proc = subprocess.Popen(
        [sys.executable, "-c", listener_code, os.environ[port_env], role],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    proc.stdout.readline()
    proc.stdout.close()
    children.append(proc)
time.sleep(60)
"""


def _write_worker_retry_start_stub(bin_dir: Path, attempts_log: Path, *, fail_first: bool = True) -> None:
    body = _WORKER_RETRY_START_BODY.replace("__LOG_PATH__", repr(str(attempts_log))).replace(
        "__FAIL_FIRST__", repr(fail_first)
    )
    _write_executable(bin_dir / "jiuwenswarm-start", f"#!{sys.executable}\n{body}")


def _cleanup_recorded_worker_pids(attempts_log: Path) -> None:
    if not attempts_log.exists():
        return
    for line in attempts_log.read_text(encoding="utf-8").splitlines():
        pid = json.loads(line).get("worker_pid")
        if isinstance(pid, int):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux abstract socket and POSIX session isolation")
def test_start_stops_detached_resident_worker_before_retry_and_changes_worker_pid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detached attempt-1 resident workers must be stopped before retry so attempt 2 starts fresh."""

    monkeypatch.setattr(instance_mod, "_STARTUP_TIMEOUT_SECONDS", 10.0)
    monkeypatch.setattr(instance_mod, "_GROUP_REAP_TIMEOUT_SECONDS", 0.2)
    bin_dir, artifact_dir, workspace = tmp_path / "bin", tmp_path / "artifacts", tmp_path / "workspace"
    for directory in (bin_dir, artifact_dir, workspace):
        directory.mkdir()
    attempts_log, stub_pkg = tmp_path / "worker-retry-attempts.jsonl", tmp_path / "stub_pkg"
    _write_worker_stub_package(stub_pkg)
    _write_init_and_box_stubs(bin_dir)
    _write_worker_retry_start_stub(bin_dir, attempts_log)
    inst = _make_test_instance(bin_dir, artifact_dir, workspace, "worker-retry-session")
    prev_pypath = inst.environment.get("PYTHONPATH", "")
    inst.environment["PYTHONPATH"] = f"{stub_pkg}{os.pathsep}{prev_pypath}" if prev_pypath else str(stub_pkg)

    async def run() -> int:
        try:
            await inst.start()
            assert inst._runtime_worker is not None
            return inst._runtime_worker[0].pid
        finally:
            await inst.stop()

    try:
        started_worker_pid = asyncio.run(run())
        records = [json.loads(line) for line in attempts_log.read_text(encoding="utf-8").splitlines()]
        assert len(records) == 2
        assert not records[0]["reused_worker"]
        assert not records[1]["reused_worker"]
        assert records[0]["worker_pid"] != records[1]["worker_pid"]
        assert started_worker_pid == records[1]["worker_pid"]
        assert not _pid_is_alive(records[0]["worker_pid"])
        assert not _pid_is_alive(records[1]["worker_pid"])
    finally:
        _cleanup_recorded_worker_pids(attempts_log)


def _write_orphan_spawning_collision_stub(path: Path, child_pid_path: Path, *, stderr_line: str) -> None:
    stub_lines = [
        f"#!{sys.executable}",
        "import subprocess, sys",
        "from pathlib import Path",
        'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])',
        f'Path({str(child_pid_path)!r}).write_text(str(child.pid), encoding="utf-8")',
        f"sys.stderr.write({stderr_line!r} + chr(10))",
        "sys.stderr.flush()",
        "sys.exit(1)",
    ]
    _write_executable(path, "\n".join(stub_lines) + "\n")


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group reaping")
@pytest.mark.parametrize("target", ["app", "jiuwenbox"])
def test_start_cancellation_during_retry_reap_cleans_children_and_leases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """Cancelling start() while a retry reaps a process group must still terminate children and release leases."""

    monkeypatch.setattr(instance_mod, "_GROUP_REAP_TIMEOUT_SECONDS", 0.2)
    bin_dir, artifact_dir, workspace = tmp_path / "bin", tmp_path / "artifacts", tmp_path / "workspace"
    for directory in (bin_dir, artifact_dir, workspace):
        directory.mkdir()
    _write_init_and_box_stubs(bin_dir)
    child_pid_path = tmp_path / f"{target}-child.pid"
    if target == "app":
        _write_orphan_spawning_collision_stub(
            bin_dir / "jiuwenswarm-start",
            child_pid_path,
            stderr_line="OSError: [Errno 98] address already in use",
        )
    else:
        _write_orphan_spawning_collision_stub(
            bin_dir / "jiuwenbox-server",
            child_pid_path,
            stderr_line="OSError: [Errno 98] Address already in use",
        )

    inst = _make_test_instance(bin_dir, artifact_dir, workspace, f"cancel-reap-{target}")
    real_reap = instance_mod._reap_process_group

    async def exercise() -> None:
        reap_entered = asyncio.Event()
        reap_calls = 0

        async def intercept_reap(pgid: int, timeout: float | None = None) -> None:
            nonlocal reap_calls
            reap_calls += 1
            if reap_calls == 1:
                reap_entered.set()
                await asyncio.sleep(30)
            await real_reap(pgid, timeout=timeout)

        monkeypatch.setattr(instance_mod, "_reap_process_group", intercept_reap)
        task = asyncio.create_task(inst.start())
        await asyncio.wait_for(reap_entered.wait(), timeout=10.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert reap_calls >= 2

    try:
        asyncio.run(exercise())
        child_pid = int(child_pid_path.read_text(encoding="utf-8").strip())
        assert not _pid_is_alive(child_pid)
        assert inst._process is None
        assert inst._jiuwenbox_process is None
        assert inst._service_port_leases == []
        assert inst._jiuwenbox_port_lease is None
    finally:
        if child_pid_path.exists():
            with contextlib.suppress(ProcessLookupError, ValueError):
                os.kill(int(child_pid_path.read_text(encoding="utf-8").strip()), signal.SIGKILL)


def test_owns_jiuwenbox_port_requires_ipv4_loopback_or_wildcard(monkeypatch: pytest.MonkeyPatch) -> None:
    """_owns_jiuwenbox_port must query tcp4 and accept only 127.0.0.1 or the IPv4 wildcard LISTEN socket."""

    seen_kinds: list[str] = []

    def _run_with(connections: list[SimpleNamespace]) -> bool:
        class FakeProcess:
            def __init__(self, _pid: int) -> None:
                pass

            def children(self, *, recursive: bool = True) -> list[FakeProcess]:
                assert recursive
                return []

            def net_connections(self, *, kind: str = "inet") -> list[SimpleNamespace]:
                seen_kinds.append(kind)
                return connections

        monkeypatch.setattr(instance_mod.psutil, "Process", FakeProcess)
        return instance_mod._owns_jiuwenbox_port(12345, 21004)

    def _conn(ip: str, port: int, status: str = psutil.CONN_LISTEN) -> SimpleNamespace:
        return SimpleNamespace(status=status, laddr=SimpleNamespace(ip=ip, port=port))

    assert _run_with([_conn("127.0.0.1", 21004)]) is True
    assert _run_with([_conn(str(ipaddress.IPv4Address(0)), 21004)]) is True
    assert _run_with([_conn("::1", 21004)]) is False
    assert _run_with([_conn("127.0.0.2", 21004)]) is False
    assert _run_with([_conn("127.0.0.1", 21004, status=psutil.CONN_ESTABLISHED)]) is False
    assert seen_kinds == ["tcp4"] * 5


def test_refresh_runtime_ports_updates_frontend_port_and_env(tmp_path: Path) -> None:
    """_refresh_runtime_ports must also follow published FRONTEND_PORT updates."""

    inst = _make_test_instance(tmp_path / "bin", tmp_path / "artifacts", tmp_path, "refresh-frontend")
    try:
        env_path = inst.data_dir / "config" / ".env"
        env_path.parent.mkdir(parents=True)
        env_path.write_text(
            "WEB_PORT=22001\nAGENT_SERVER_PORT=22002\nGATEWAY_PORT=22003\nFRONTEND_PORT=22004\n",
            encoding="utf-8",
        )
        inst._refresh_runtime_ports()
        assert inst.frontend_port == 22004
        assert inst.environment["FRONTEND_PORT"] == "22004"
        assert inst.environment["JIUWENSWARM_FRONTEND_PORT"] == "22004"
    finally:
        asyncio.run(inst.stop())


def test_reserve_ports_caps_workswarm_service_ports_and_falls_back_when_ephemeral_high() -> None:
    """_reserve_ports(max_port=55535) must switch to bounded random probes when ephemeral ports exceed max_port."""

    real_socket = socket.socket

    class HighEphemeralSocket:
        def __init__(self, family: int, kind: int, *args: Any, **kwargs: Any) -> None:
            self._is_tcp = family == socket.AF_INET and kind == socket.SOCK_STREAM and not args and not kwargs
            self._real = real_socket(family, kind, *args, **kwargs)
            self._high_ephemeral = False

        def bind(self, addr: Any) -> None:
            if self._is_tcp and isinstance(addr, tuple) and len(addr) == 2 and addr[1] == 0:
                self._high_ephemeral = True
                return
            self._real.bind(addr)

        def getsockname(self) -> tuple[str, int]:
            if self._high_ephemeral:
                return ("127.0.0.1", 59079)
            host, port = self._real.getsockname()
            return (str(host), int(port))

        def close(self) -> None:
            self._real.close()

    with patch("agentinfer.agentbench.agents.jiuwenswarm.instance.socket.socket", HighEphemeralSocket):
        leases = _reserve_ports(4, max_port=instance_mod._WORKSWARM_MAX_SERVICE_PORT)
    ports = [lease.port for lease in leases]
    try:
        assert len(set(ports)) == 4
        assert all(
            instance_mod._FALLBACK_PROBE_MIN_PORT <= port <= instance_mod._WORKSWARM_MAX_SERVICE_PORT for port in ports
        )
    finally:
        for lease in leases:
            lease.release()
    assert set(ports).isdisjoint(instance_mod._RESERVED_PORTS)


def test_start_app_services_retries_on_workswarm_high_port_scan_overflow(tmp_path: Path) -> None:
    """Real WorkSwarm 0.2.8 high-port scan OverflowError + service port conflict must trigger group retry."""

    bin_dir, artifact_dir = tmp_path / "bin", tmp_path / "artifacts"
    bin_dir.mkdir()
    artifact_dir.mkdir()
    attempts_log = tmp_path / "overflow-attempts.jsonl"
    stub_lines = [
        f"#!{sys.executable}",
        "import json, os, sys, time",
        "from pathlib import Path",
        f"log_path = Path({str(attempts_log)!r})",
        "attempt = len(log_path.read_text().splitlines()) + 1 if log_path.exists() else 1",
        (
            'ports = [int(os.environ["WEB_PORT"]), int(os.environ["AGENT_SERVER_PORT"]), '
            'int(os.environ["GATEWAY_PORT"]), int(os.environ["FRONTEND_PORT"])]'
        ),
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    fh.write(json.dumps({"attempt": attempt, "ports": ports}) + chr(10))',
        "if attempt == 1:",
        "    sys.stdout.write(\"[start_services] Checking ports for instance 'default'...\" + chr(10))",
        '    sys.stdout.write("  \\u2717 frontend: 59079 - already in use" + chr(10))',
        "    sys.stdout.flush()",
        '    sys.stderr.write("Traceback (most recent call last):" + chr(10))',
        '    sys.stderr.write("OverflowError: bind(): port must be 0-65535." + chr(10))',
        "    sys.stderr.flush()",
        "    sys.exit(1)",
        "time.sleep(30)",
    ]
    _write_executable(bin_dir / "jiuwenswarm-start", "\n".join(stub_lines) + "\n")
    inst = _make_test_instance(bin_dir, artifact_dir, tmp_path, "overflow-retry")

    async def run() -> None:
        wait_ready = functools.partial(_wait_for_stub_attempts, inst, attempts_log, 2)
        try:
            with patch.object(inst, "_wait_ready", new=wait_ready):
                await inst._start_app_services()
        finally:
            await inst.stop()

    asyncio.run(run())
    records = [json.loads(line) for line in attempts_log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert set(records[0]["ports"]).isdisjoint(set(records[1]["ports"]))
    assert all(port <= instance_mod._WORKSWARM_MAX_SERVICE_PORT for port in records[1]["ports"])
    assert (inst.web_port, inst.agent_server_port, inst.gateway_port, inst.frontend_port) == tuple(records[1]["ports"])


def test_is_address_in_use_log_distinguishes_scan_overflow_from_unrelated_errors(tmp_path: Path) -> None:
    """Joint scan-overflow detection must not falsely retry standalone OverflowError or post-fallback config errors."""

    stderr_log = tmp_path / "stderr.log"
    stdout_log = tmp_path / "stdout.log"

    stdout_log.write_text("", encoding="utf-8")
    stderr_log.write_text("OverflowError: bind(): port must be 0-65535.\n", encoding="utf-8")
    assert instance_mod._is_address_in_use_log(stderr_log, stdout_log) is False

    stdout_log.write_text("  \u2717 web: 39777 - already in use\n", encoding="utf-8")
    stderr_log.write_text("ConfigurationError: invalid model settings\n", encoding="utf-8")
    assert instance_mod._is_address_in_use_log(stderr_log, stdout_log) is False

    stdout_log.write_text("  \u2717 frontend: 59079 - already in use\n", encoding="utf-8")
    stderr_log.write_text("OverflowError: bind(): port must be 0-65535.\n", encoding="utf-8")
    assert instance_mod._is_address_in_use_log(stderr_log, stdout_log) is True

    stdout_log.write_text("[start_services] ERROR: Port conflicts detected, cannot start instance.\n", encoding="utf-8")
    stderr_log.write_text("", encoding="utf-8")
    assert instance_mod._is_address_in_use_log(stderr_log, stdout_log) is True


def test_start_app_services_retry_excludes_both_leased_and_env_fallback_ports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After .env fallback refreshes ports, a retry must exclude both the fallback ports and original leases."""

    bin_dir, artifact_dir = tmp_path / "bin", tmp_path / "artifacts"
    bin_dir.mkdir()
    artifact_dir.mkdir()
    attempts_log = tmp_path / "fallback-exclude-attempts.jsonl"
    env_file = artifact_dir / "jiuwenswarm-instance" / "data" / "config" / ".env"
    fallback_ports = (40101, 40102, 40103, 40104)
    stub_lines = [
        f"#!{sys.executable}",
        "import json, os, sys, time",
        "from pathlib import Path",
        f"log_path = Path({str(attempts_log)!r})",
        "attempt = len(log_path.read_text().splitlines()) + 1 if log_path.exists() else 1",
        (
            'ports = [int(os.environ["WEB_PORT"]), int(os.environ["AGENT_SERVER_PORT"]), '
            'int(os.environ["GATEWAY_PORT"]), int(os.environ["FRONTEND_PORT"])]'
        ),
        'with log_path.open("a", encoding="utf-8") as fh:',
        '    fh.write(json.dumps({"attempt": attempt, "ports": ports}) + chr(10))',
        "if attempt == 1:",
        f"    env_path = Path({str(env_file)!r})",
        "    env_path.parent.mkdir(parents=True, exist_ok=True)",
        (
            '    env_path.write_text("WEB_PORT=40101\\nAGENT_SERVER_PORT=40102\\n'
            'GATEWAY_PORT=40103\\nFRONTEND_PORT=40104\\n", encoding="utf-8")'
        ),
        '    sys.stderr.write("OSError: [Errno 98] address already in use" + chr(10))',
        "    sys.stderr.flush()",
        "    sys.exit(1)",
        "time.sleep(30)",
    ]
    _write_executable(bin_dir / "jiuwenswarm-start", "\n".join(stub_lines) + "\n")
    inst = _make_test_instance(bin_dir, artifact_dir, tmp_path, "fallback-exclude")
    original_ports = {inst.web_port, inst.agent_server_port, inst.gateway_port, inst.frontend_port}
    observed_excludes: list[set[int]] = []
    real_reserve = instance_mod._reserve_ports

    def spy_reserve(
        count: int,
        *,
        exclude: Any = (),
        max_port: int | None = None,
    ) -> list[instance_mod._PortLease]:
        observed_excludes.append(set(exclude))
        return real_reserve(count, exclude=exclude, max_port=max_port)

    monkeypatch.setattr(instance_mod, "_reserve_ports", spy_reserve)

    async def wait_ready() -> None:
        assert inst._process is not None
        for _ in range(50):
            inst._refresh_runtime_ports()
            if inst._process.returncode is not None:
                raise RuntimeError(f"jiuwenswarm-start exited during startup with code {inst._process.returncode}")
            if attempts_log.exists() and len(attempts_log.read_text(encoding="utf-8").splitlines()) >= 2:
                return
            await asyncio.sleep(0.05)
        raise TimeoutError("stub did not reach attempt 2")

    async def run() -> None:
        try:
            with patch.object(inst, "_wait_ready", side_effect=wait_ready):
                await inst._start_app_services()
        finally:
            await inst.stop()

    asyncio.run(run())
    assert len(observed_excludes) == 1
    assert original_ports.issubset(observed_excludes[0])
    assert set(fallback_ports).issubset(observed_excludes[0])


def _setup_live_worker_instance(tmp_path: Path, session_id: str) -> tuple[JiuwenInstance, Path]:
    bin_dir, artifact_dir, workspace = tmp_path / "bin", tmp_path / "artifacts", tmp_path / "workspace"
    for directory in (bin_dir, artifact_dir, workspace):
        directory.mkdir()
    attempts_log, stub_pkg = tmp_path / "live-worker.jsonl", tmp_path / "stub_pkg"
    _write_worker_stub_package(stub_pkg)
    _write_init_and_box_stubs(bin_dir)
    _write_worker_retry_start_stub(bin_dir, attempts_log, fail_first=False)
    inst = _make_test_instance(bin_dir, artifact_dir, workspace, session_id)
    prev_pypath = inst.environment.get("PYTHONPATH", "")
    inst.environment["PYTHONPATH"] = f"{stub_pkg}{os.pathsep}{prev_pypath}" if prev_pypath else str(stub_pkg)
    return inst, attempts_log


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux abstract socket and POSIX session isolation")
@pytest.mark.parametrize("cancel_point", ["app_process", "worker_shutdown", "jiuwenbox"])
def test_stop_cancellation_preserves_unfinished_resources_until_second_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel_point: str,
) -> None:
    """Cancelling stop() mid-cleanup must retain unsettled state/leases so a second stop() finishes reaping."""

    monkeypatch.setattr(instance_mod, "_STARTUP_TIMEOUT_SECONDS", 10.0)
    monkeypatch.setattr(instance_mod, "_GROUP_REAP_TIMEOUT_SECONDS", 0.2)
    inst, attempts_log = _setup_live_worker_instance(tmp_path, f"cancel-stop-{cancel_point}")
    real_terminate = instance_mod._terminate_process
    real_request_shutdown = inst._request_worker_shutdown

    async def exercise() -> tuple[int, set[int], int]:
        await inst.start()
        assert inst._runtime_worker is not None
        worker_pid = inst._runtime_worker[0].pid
        service_ports = {inst.web_port, inst.agent_server_port, inst.gateway_port, inst.frontend_port}
        box_port = inst.jiuwenbox_port
        entered = asyncio.Event()
        target_proc = inst._process if cancel_point == "app_process" else inst._jiuwenbox_process

        async def intercept_terminate(
            process: asyncio.subprocess.Process,
            *,
            terminate_group_on_exit: bool = False,
        ) -> None:
            if process is target_proc and not entered.is_set():
                entered.set()
                await asyncio.sleep(30)
            await real_terminate(process, terminate_group_on_exit=terminate_group_on_exit)

        async def intercept_worker_shutdown(interpreter: str, log: Any) -> None:
            if not entered.is_set():
                entered.set()
                await asyncio.sleep(30)
            await real_request_shutdown(interpreter, log)

        if cancel_point in ("app_process", "jiuwenbox"):
            monkeypatch.setattr(instance_mod, "_terminate_process", intercept_terminate)
        else:
            monkeypatch.setattr(inst, "_request_worker_shutdown", intercept_worker_shutdown)

        stop_task = asyncio.create_task(inst.stop())
        await asyncio.wait_for(entered.wait(), timeout=10.0)
        stop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop_task

        if cancel_point in ("app_process", "worker_shutdown"):
            assert inst._runtime_dir is not None
            assert inst._worker_cleanup_pending is True
            assert inst._gateway_claim is not None
            assert len(inst._service_port_leases) == 4
            assert service_ports.issubset(instance_mod._RESERVED_PORTS)
            assert _pid_is_alive(worker_pid)
            if cancel_point == "app_process":
                assert inst._process is not None
            else:
                assert inst._runtime_worker is not None
        else:
            assert inst._jiuwenbox_process is not None
            assert inst._jiuwenbox_port_lease is not None
            assert box_port in instance_mod._RESERVED_PORTS

        monkeypatch.setattr(instance_mod, "_terminate_process", real_terminate)
        monkeypatch.setattr(inst, "_request_worker_shutdown", real_request_shutdown)
        await inst.stop()
        return worker_pid, service_ports, box_port

    try:
        worker_pid, service_ports, box_port = asyncio.run(exercise())
        assert not _pid_is_alive(worker_pid)
        assert inst._process is None
        assert inst._runtime_worker is None
        assert inst._worker_cleanup_pending is False
        assert inst._runtime_dir is None
        assert inst._gateway_claim is None
        assert inst._service_port_leases == []
        assert inst._jiuwenbox_process is None
        assert inst._jiuwenbox_port_lease is None
        assert service_ports.isdisjoint(instance_mod._RESERVED_PORTS)
        assert box_port not in instance_mod._RESERVED_PORTS
    finally:
        _cleanup_recorded_worker_pids(attempts_log)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux abstract socket and POSIX session isolation")
def test_concurrent_stop_calls_are_serialized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Overlapping stop() calls must serialize so worker shutdown and lease release run cleanly once."""

    monkeypatch.setattr(instance_mod, "_STARTUP_TIMEOUT_SECONDS", 10.0)
    monkeypatch.setattr(instance_mod, "_GROUP_REAP_TIMEOUT_SECONDS", 0.2)
    inst, attempts_log = _setup_live_worker_instance(tmp_path, "concurrent-stop")
    real_terminate = instance_mod._terminate_process
    real_stop_worker = inst._stop_runtime_worker
    worker_stop_calls = 0

    async def exercise() -> int:
        await inst.start()
        assert inst._runtime_worker is not None
        worker_pid = inst._runtime_worker[0].pid
        entered = asyncio.Event()
        release = asyncio.Event()
        app_process = inst._process

        async def slow_terminate(
            process: asyncio.subprocess.Process,
            *,
            terminate_group_on_exit: bool = False,
        ) -> None:
            if process is app_process and not entered.is_set():
                entered.set()
                await release.wait()
            await real_terminate(process, terminate_group_on_exit=terminate_group_on_exit)

        async def count_worker_stop() -> None:
            nonlocal worker_stop_calls
            worker_stop_calls += 1
            await real_stop_worker()

        monkeypatch.setattr(instance_mod, "_terminate_process", slow_terminate)
        monkeypatch.setattr(inst, "_stop_runtime_worker", count_worker_stop)

        first = asyncio.create_task(inst.stop())
        await asyncio.wait_for(entered.wait(), timeout=10.0)
        second = asyncio.create_task(inst.stop())
        await asyncio.sleep(0.05)
        assert not second.done()
        release.set()
        await asyncio.gather(first, second)
        return worker_pid

    try:
        worker_pid = asyncio.run(exercise())
        assert worker_stop_calls == 1
        assert not _pid_is_alive(worker_pid)
        assert inst._runtime_dir is None
        assert inst._service_port_leases == []
        assert inst._jiuwenbox_port_lease is None
    finally:
        _cleanup_recorded_worker_pids(attempts_log)


def test_500_tasks_250_concurrent_port_reservation_and_cleanup(tmp_path: Path) -> None:
    """500 tasks at 250 concurrency must hold 1,250 disjoint ports with zero collisions and zero leaks."""

    baseline_reserved = set(instance_mod._RESERVED_PORTS)
    baseline_claims = instance_mod._ACTIVE_PORT_CLAIMS

    async def run_stress() -> tuple[int, int, int]:
        semaphore = asyncio.Semaphore(250)
        active_ports: set[int] = set()
        active_tasks = 0
        peak_tasks = 0
        peak_ports = 0
        completed = 0

        async def run_task(task_idx: int) -> None:
            nonlocal active_tasks, peak_tasks, peak_ports, completed
            async with semaphore:
                inst = _make_test_instance(tmp_path / "bin", tmp_path / f"art-{task_idx}", tmp_path, f"t-{task_idx}")
                owned_ports: set[int] = set()
                try:
                    inst._jiuwenbox_port_lease = _reserve_ports(1)[0]
                    inst.jiuwenbox_port = inst._jiuwenbox_port_lease.port
                    service_ports = {inst.web_port, inst.agent_server_port, inst.gateway_port, inst.frontend_port}
                    assert all(port <= instance_mod._WORKSWARM_MAX_SERVICE_PORT for port in service_ports)
                    owned_ports = {*service_ports, inst.jiuwenbox_port}
                    assert len(owned_ports) == 5
                    assert owned_ports.isdisjoint(active_ports)
                    active_ports.update(owned_ports)
                    active_tasks += 1
                    peak_tasks = max(peak_tasks, active_tasks)
                    peak_ports = max(peak_ports, len(active_ports))
                    await asyncio.sleep(0)
                    if task_idx % 10 == 0:
                        active_ports.difference_update(service_ports)
                        fresh = _reserve_ports(
                            4,
                            exclude=service_ports,
                            max_port=instance_mod._WORKSWARM_MAX_SERVICE_PORT,
                        )
                        inst._apply_service_ports(fresh)
                        new_service_ports = {
                            inst.web_port,
                            inst.agent_server_port,
                            inst.gateway_port,
                            inst.frontend_port,
                        }
                        assert new_service_ports.isdisjoint(service_ports)
                        assert all(port <= instance_mod._WORKSWARM_MAX_SERVICE_PORT for port in new_service_ports)
                        assert new_service_ports.isdisjoint(active_ports)
                        active_ports.update(new_service_ports)
                        owned_ports = {*new_service_ports, inst.jiuwenbox_port}
                        await asyncio.sleep(0)
                finally:
                    active_ports.difference_update(owned_ports)
                    active_tasks -= 1
                    await inst.stop()
                completed += 1

        await asyncio.gather(*(run_task(idx) for idx in range(500)))
        return completed, peak_tasks, peak_ports

    completed, peak_tasks, peak_ports = asyncio.run(run_stress())
    assert completed == 500
    assert peak_tasks == 250
    assert peak_ports == 1250
    assert instance_mod._RESERVED_PORTS == baseline_reserved
    assert instance_mod._ACTIVE_PORT_CLAIMS == baseline_claims


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux port reservations")
def test_exhausted_socket_budget_holds_port_until_release(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(instance_mod, "_abstract_claim_budget", lambda: 0)
    lease, spare = _reserve_ports(2)
    spare.release()
    # Both processes try the same first candidate without retaining abstract sockets.
    code = """
import socket
import sys
from agentinfer.agentbench.agents.jiuwenswarm import instance as m

candidates = iter(map(int, sys.argv[1:]))
class Probe(socket.socket):
    def bind(self, addr):
        if self.family == socket.AF_INET:
            addr = ("127.0.0.1", next(candidates))
        super().bind(addr)

socket.socket = Probe
m._abstract_claim_budget = lambda: 0
lease = m._reserve_ports(1)[0]
print(lease.port)
lease.release()
"""

    def child_port() -> int:
        return int(subprocess.check_output([sys.executable, "-c", code, str(lease.port), str(spare.port)], timeout=10))

    try:
        assert child_port() == spare.port
    finally:
        lease.release()
    assert child_port() == lease.port


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux port reservations")
@pytest.mark.parametrize("failure", [errno.EMFILE, errno.ENFILE])
def test_claim_failure_rolls_back_batch(monkeypatch: pytest.MonkeyPatch, failure: int) -> None:
    reserved = set(instance_mod._RESERVED_PORTS)
    baseline = instance_mod._ACTIVE_PORT_CLAIMS
    original = socket.socket
    claims = 0

    def create(family: int, kind: int) -> socket.socket:
        nonlocal claims
        if family == socket.AF_UNIX:
            claims += 1
            if claims == 2:
                raise OSError(failure, "descriptor limit")
        return original(family, kind)

    monkeypatch.setattr(socket, "socket", create)
    with pytest.raises(OSError) as exc:
        _reserve_ports(2)
    assert exc.value.errno == failure
    assert instance_mod._RESERVED_PORTS == reserved
    assert instance_mod._ACTIVE_PORT_CLAIMS == baseline


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
@pytest.mark.parametrize("deny", [True, False])
def test_stop_failure_preserves_leases_for_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deny: bool) -> None:
    def signal_group(pid: int, sig: int) -> None:
        if deny:
            raise PermissionError

    async def run() -> None:
        inst = _make_test_instance(tmp_path / "bin", tmp_path / "art", tmp_path, "retry")
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(30)", start_new_session=True
        )
        inst._process = proc
        try:
            with monkeypatch.context() as ctx:
                ctx.setattr(instance_mod, "_STOP_TIMEOUT_SECONDS", 0.05)
                ctx.setattr(os, "killpg", signal_group)
                with pytest.raises(PermissionError if deny else asyncio.TimeoutError):
                    await inst.stop()
                assert inst._process is proc and inst.web_port in instance_mod._RESERVED_PORTS
        finally:
            await inst.stop()
        assert proc.returncode is not None and inst.web_port not in instance_mod._RESERVED_PORTS

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize(
    "message, expected",
    [
        ("KeyError: 'errno 98'", False),
        ("KeyError: 'EADDRINUSE'", False),
        ("listen EADDRINUSE", True),
        ("WSAEADDRINUSE", True),
        ("[Errno 98]", True),
    ],
)
def test_retry_requires_bind_diagnostic(tmp_path, message, expected):
    log = tmp_path / "bind.log"
    log.write_text(message)
    assert instance_mod._is_address_in_use_log(log) is expected


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux port leases")
def test_lock_fallback_keeps_claim_until_service_settles(tmp_path, monkeypatch):
    def unavailable(_port):
        raise PermissionError("unavailable test lock")

    monkeypatch.setattr(instance_mod, "_lock_port", unavailable)
    monkeypatch.setattr(instance_mod, "_abstract_claim_budget", lambda: 0)
    inst = _make_test_instance(tmp_path / "bin", tmp_path / "art", tmp_path, "retain")
    old = inst.web_port
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        inst.web_port = bound.getsockname()[1]
        inst._adopt_runtime_ports()
        assert old not in instance_mod._RESERVED_PORTS
        assert all(lease._claim is not None for lease in inst._service_port_leases)
        inst._worker_cleanup_pending = True
        inst.__del__()
        assert inst.web_port in instance_mod._RESERVED_PORTS
        inst._worker_cleanup_pending = False
        inst._release_settled_resources()
        assert inst.web_port not in instance_mod._RESERVED_PORTS


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux record locks")
def test_shared_descriptor_and_budget(monkeypatch):
    import resource

    monkeypatch.setattr(resource, "getrlimit", lambda _: (64, 64))
    assert instance_mod._abstract_claim_budget() == 16
    leases = _reserve_ports(2)
    try:
        fd = instance_mod._PORT_LOCK_FD
        assert fd is not None
        leases[0].release()
        assert instance_mod._PORT_LOCK_FD == fd
        assert stat.S_ISREG(os.fstat(fd).st_mode)
    finally:
        for lease in leases:
            lease.release()
    assert instance_mod._PORT_LOCK_FD is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux record locks")
@pytest.mark.parametrize("kind", ["fifo", "hardlink", "owner"])
def test_invalid_lock_cannot_be_retained(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "lock"
    if kind == "fifo":
        os.mkfifo(path)
    else:
        path.touch()
        if kind == "hardlink":
            os.link(path, tmp_path / "other")
    uid = os.geteuid() + int(kind == "owner")
    fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    assert instance_mod._PORT_LOCK_FD is None
    with patch.object(os, "open", return_value=fd), patch.object(os, "geteuid", return_value=uid):
        with pytest.raises(PermissionError, match="Invalid JiuwenSwarm"):
            instance_mod._lock_port(10000)
    assert instance_mod._PORT_LOCK_FD is None
    with pytest.raises(OSError) as exc:
        os.fstat(fd)
    assert exc.value.errno == errno.EBADF


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux port reservations")
@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_lock_path_open_error_falls_back_to_retained_socket_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Directory (EISDIR) or symlink (ELOOP) at lock path degrades to retained socket claims."""

    bad_path = tmp_path / "lock-path"
    if kind == "directory":
        bad_path.mkdir()
    else:
        target = tmp_path / "real-target"
        target.touch()
        bad_path.symlink_to(target)

    real_open = os.open

    def redirect_open(path: str | bytes | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        if isinstance(path, str) and path.startswith("/tmp/agentinfer-jiuwenswarm-"):
            return real_open(str(bad_path), flags, mode)
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", redirect_open)
    monkeypatch.setattr(instance_mod, "_abstract_claim_budget", lambda: 0)
    assert instance_mod._PORT_LOCK_FD is None
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ok, claim = instance_mod._claim_port_reservation(port, retain=False)
    try:
        assert ok is True
        assert claim is not None
        assert instance_mod._PORT_LOCK_FD is None
        assert instance_mod._claim_port_reservation(port, retain=False) == (False, None)
    finally:
        if claim is not None:
            claim.close()


def test_wait_ready_adopts_published_fallback_ports_and_releases_abandoned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_wait_ready() adopts published fallback leases and releases abandoned base ports."""

    inst = _make_test_instance(tmp_path / "bin", tmp_path / "art", tmp_path, "wait-ready-adopt")
    original_ports = {lease.port for lease in inst._service_port_leases}
    fallback_leases = _reserve_ports(4)
    fallback_ports = [lease.port for lease in fallback_leases]
    for lease in fallback_leases:
        lease.release()

    env_file = inst.data_dir / "config" / ".env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text(
        f"WEB_PORT={fallback_ports[0]}\n"
        f"AGENT_SERVER_PORT={fallback_ports[1]}\n"
        f"GATEWAY_PORT={fallback_ports[2]}\n"
        f"FRONTEND_PORT={fallback_ports[3]}\n",
        encoding="utf-8",
    )
    inst._process = SimpleNamespace(pid=os.getpid(), returncode=None)  # type: ignore[assignment]
    monkeypatch.setattr(instance_mod, "_port_open", lambda _port: True)
    monkeypatch.setattr(instance_mod, "_owns_runtime_ports", lambda _pid, _gw, _as: True)
    monkeypatch.setattr(instance_mod, "_claim_gateway", lambda _port: SimpleNamespace(close=lambda: None))
    try:
        asyncio.run(asyncio.wait_for(inst._wait_ready(), 5))
        adopted = {lease.port for lease in inst._service_port_leases}
        assert adopted == set(fallback_ports)
        assert original_ports.isdisjoint(instance_mod._RESERVED_PORTS)
    finally:
        inst._process = None
        inst._release_settled_resources()


def test_adopt_runtime_ports_rolls_back_on_conflict_and_rejects_duplicates(tmp_path: Path) -> None:
    """_adopt_runtime_ports() rolls back partial leases on conflict and rejects duplicate ports."""

    inst = _make_test_instance(tmp_path / "bin", tmp_path / "art", tmp_path, "adopt-rollback")
    original_ports = [lease.port for lease in inst._service_port_leases]
    target_leases = _reserve_ports(4)
    target_ports = [lease.port for lease in target_leases]
    # Release all except target_ports[2], which stays held to force a mid-batch conflict.
    for idx in (0, 1, 3):
        target_leases[idx].release()
    held_conflict = target_leases[2]
    try:
        expected_reserved = set(instance_mod._RESERVED_PORTS)
        inst.web_port, inst.agent_server_port, inst.gateway_port, inst.frontend_port = target_ports
        with pytest.raises(RuntimeError, match="already in use"):
            inst._adopt_runtime_ports()
        assert [lease.port for lease in inst._service_port_leases] == original_ports
        assert instance_mod._RESERVED_PORTS == expected_reserved

        inst.web_port = target_ports[0]
        inst.agent_server_port = target_ports[0]
        inst.gateway_port = target_ports[1]
        inst.frontend_port = target_ports[3]
        with pytest.raises(RuntimeError, match="Invalid WorkSwarm fallback ports"):
            inst._adopt_runtime_ports()
        assert [lease.port for lease in inst._service_port_leases] == original_ports
        assert instance_mod._RESERVED_PORTS == expected_reserved
    finally:
        held_conflict.release()
        inst._release_settled_resources()
