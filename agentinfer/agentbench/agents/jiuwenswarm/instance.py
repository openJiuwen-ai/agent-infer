# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Task-local JiuwenSwarm runtime management for AgentBench.

Each JiuwenInstance prepares an isolated home and configuration, starts the
Gateway and AgentServer, and manages their readiness, interruption, and
shutdown for one benchmark task.
"""

import asyncio
import errno
import ipaddress
import json
import logging
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import sys
import threading
import uuid
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, cast

import psutil
import yaml

logger = logging.getLogger(__name__)

_STARTUP_TIMEOUT_SECONDS = 120.0
_STOP_TIMEOUT_SECONDS = 10.0
_SANDBOX_PYTHON = "/agentbench-office"
_GROUP_REAP_TIMEOUT_SECONDS = 1.0
_PORT_BIND_MAX_ATTEMPTS = 3
# WorkSwarm 0.2.8 fallback scans up to scan_range=10 port groups at base + offset * 1000.
# Keep auto-allocated base ports at or below 55535 so all 10 scan offsets stay <= 65535.
_WORKSWARM_MAX_SERVICE_PORT = 55535
_FALLBACK_PROBE_MIN_PORT = 20000
_PORT_RESERVATION_LOCK = threading.Lock()
_RESERVED_PORTS: set[int] = set()
_ACTIVE_PORT_CLAIMS = 0
_PORT_LOCK_FD: int | None = None
_ADDRESS_IN_USE_MARKERS = (
    "address already in use",
    "[errno 98]",
    "[winerror 10048]",
    "wsaeaddrinuse",
    "listen eaddrinuse",
    "bind eaddrinuse",
    "no available port group",
    "port conflicts detected",
)
_PORT_ALREADY_IN_USE_RE = re.compile(r"\bports?\b[^\n]*\balready in use\b")
_SERVICE_PORT_IN_USE_RE = re.compile(r"\b(?:web|agent_server|gateway|frontend)\s*:\s*\d{1,5}\s*-\s*already in use\b")
_IPV4_LOOPBACK_OR_WILDCARD = ("127.0.0.1", str(ipaddress.IPv4Address(0)))


@dataclass
class _PortLease:
    port: int
    _claim: socket.socket | None = None
    _released: bool = False

    def release(self) -> None:
        global _ACTIVE_PORT_CLAIMS
        with _PORT_RESERVATION_LOCK:
            if self._released:
                return
            if sys.platform.startswith("linux"):
                _unlock_port(self.port)
            self._released = True
            _RESERVED_PORTS.discard(self.port)
            claim = self._claim
            self._claim = None
            if claim is not None:
                _ACTIVE_PORT_CLAIMS = max(0, _ACTIVE_PORT_CLAIMS - 1)
        if claim is not None:
            try:
                claim.close()
            except OSError:
                pass


class JiuwenInstance:
    """Prepare, start, interrupt, and stop one task-local Jiuwen instance."""

    def __init__(
        self,
        *,
        executable: Path,
        artifact_dir: Path,
        workspace: Path,
        session_id: str,
        api_base_url: str,
        model: str,
        completion_timeout_seconds: int,
        profile_name: str = "agent.code.normal",
        max_subagents: int = 1,
        max_concurrent_subagents: int = 1,
        sandbox_python: Path | None = None,
    ) -> None:
        self.executable = executable
        self.artifact_dir = artifact_dir
        self.workspace = workspace
        self.session_id = session_id
        self.api_base_url = api_base_url.rstrip("/")
        self.model = model
        self.completion_timeout_seconds = completion_timeout_seconds
        self.profile_name = profile_name
        self.max_subagents = max_subagents
        self.max_concurrent_subagents = max_concurrent_subagents
        self.sandbox_python = sandbox_python
        self.root = artifact_dir / "jiuwenswarm-instance"
        self.home_dir = self.root / "home"
        self.data_dir = self.root / "data"
        self.sandbox_tmp_dir = self.root / "sandbox-tmp"
        self.config_path = self.data_dir / "config" / "config.yaml"
        self._service_port_leases: list[_PortLease] = _reserve_ports(4, max_port=_WORKSWARM_MAX_SERVICE_PORT)
        self._jiuwenbox_port_lease: _PortLease | None = None
        self.web_port, self.agent_server_port, self.gateway_port, self.frontend_port = (
            lease.port for lease in self._service_port_leases
        )
        self.gateway_url = f"ws://127.0.0.1:{self.gateway_port}/tui"
        # jiuwenbox-server owns the per-task SysOperation SANDBOX backend.
        # Its listen port is allocated immediately before spawn to keep the
        # unavoidable bind gap out of Jiuwen initialization/configuration.
        self.jiuwenbox_port = 0
        self.jiuwenbox_url = ""
        self.jiuwenbox_policy_path = self.artifact_dir / "jiuwenbox-policy.yaml"
        self.environment = self._environment()
        self._init_process: asyncio.subprocess.Process | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._gateway_claim: socket.socket | None = None
        self._jiuwenbox_process: asyncio.subprocess.Process | None = None
        self._stdout: BinaryIO | None = None
        self._stderr: BinaryIO | None = None
        self._jiuwenbox_stdout: BinaryIO | None = None
        self._jiuwenbox_stderr: BinaryIO | None = None
        self._port_env_signatures: dict[Path, tuple[int, int] | None] = {}
        self._runtime_dir: TemporaryDirectory | None = None
        self._runtime_worker: tuple[psutil.Process, str] | None = None
        self._worker_cleanup_pending = False
        self._stop_lock: asyncio.Lock | None = None

    async def start(self) -> None:
        """Initialize, configure, start, and wait for the task-local Jiuwen services."""

        try:
            # WorkSwarm's worker IPC requires a Unix socket path shorter than 100 bytes.
            self._runtime_dir = TemporaryDirectory(prefix="ab-jw-", dir="/tmp")
            self.environment["AGENTBENCH_JIUWEN_RUNTIME_DIR"] = self._runtime_dir.name
            worker_dir = self.artifact_dir / "jiuwenswarm-worker"
            worker_dir.mkdir()
            short_dir = Path(self._runtime_dir.name) / "run"
            short_dir.symlink_to(worker_dir, target_is_directory=True)
            self.environment["JIUWENSWARM_RUNTIME_SOCKET"] = str(short_dir / "worker.sock")
            self._worker_cleanup_pending = True
            self.home_dir.mkdir(parents=True, exist_ok=False)
            self.sandbox_tmp_dir.mkdir()
            self.sandbox_tmp_dir.chmod(0o1777)
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            await self._initialize()
            generated = self.home_dir / ".jiuwenswarm" / "config" / "config.yaml"
            if not generated.exists():
                generated = self.config_path
            if not generated.exists():
                raise RuntimeError("jiuwenswarm-init did not create config.yaml")
            if generated != self.config_path:
                await asyncio.to_thread(shutil.copyfile, generated, self.config_path)
            # Jiuwen creates the per-project sandbox through SysOperation.
            # Run one external jiuwenbox-server with AgentBench's task
            # policy as its base so every SysOperation-created sandbox
            # inherits network=host and the exact writable host paths.
            await asyncio.to_thread(self._write_jiuwenbox_policy)
            await self._start_jiuwenbox_server()
            if self.sandbox_python is not None:
                await self._check_sandbox_python()
            await asyncio.to_thread(self._configure)

            await self._start_app_services()
            await self._wait_worker_extension()
        except BaseException:
            try:
                await self.stop()
            except Exception:
                logger.warning("Failed to clean up a JiuwenSwarm startup for %s", self.session_id, exc_info=True)
            raise

    async def _initialize(self) -> None:
        """Run jiuwenswarm-init noninteractively and capture its output."""

        init_executable = _companion_executable(self.executable, "jiuwenswarm-init")
        self._init_process = await asyncio.create_subprocess_exec(
            init_executable,
            cwd=self.workspace,
            env=self.environment,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=os.name != "nt",
        )
        process = self._init_process
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                _STARTUP_TIMEOUT_SECONDS,
            )
        except BaseException:
            await _terminate_process(process, terminate_group_on_exit=True)
            self._init_process = None
            raise
        self._init_process = None
        await asyncio.gather(
            asyncio.to_thread(
                (self.artifact_dir / "jiuwenswarm-init.stdout.log").write_bytes,
                stdout,
            ),
            asyncio.to_thread(
                (self.artifact_dir / "jiuwenswarm-init.stderr.log").write_bytes,
                stderr,
            ),
        )
        if process.returncode != 0:
            raise RuntimeError(f"jiuwenswarm-init exited with code {process.returncode}")

    async def interrupt(self, timeout_seconds: float = 10.0) -> bool:
        """Send a bounded explicit cancellation request for this task session."""

        if self._gateway_claim is None:
            return False
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        for _ in range(3):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            if await self._interrupt_once(remaining):
                return True
            await asyncio.sleep(min(0.5, max(remaining, 0)))
        return False

    async def _interrupt_once(self, timeout_seconds: float) -> bool:
        try:
            import websockets

            async with websockets.connect(
                self.gateway_url,
                close_timeout=2,
                max_size=8 * 2**20,
                ping_interval=20,
                ping_timeout=60,
            ) as websocket:
                ack = json.loads(await asyncio.wait_for(websocket.recv(), 3))
                if ack.get("type") != "event" or ack.get("event") != "connection.ack":
                    return False
                request_id = f"agentbench-interrupt-{uuid.uuid4().hex[:8]}"
                await websocket.send(
                    json.dumps(
                        {
                            "type": "req",
                            "id": request_id,
                            "method": "chat.interrupt",
                            "is_stream": False,
                            "params": {
                                "session_id": self.session_id,
                                "intent": "cancel",
                                "mode": self.profile_name,
                            },
                        }
                    )
                )
                deadline = asyncio.get_running_loop().time() + timeout_seconds
                while asyncio.get_running_loop().time() < deadline:
                    remaining = deadline - asyncio.get_running_loop().time()
                    frame = json.loads(await asyncio.wait_for(websocket.recv(), remaining))
                    if frame.get("type") == "res" and frame.get("id") == request_id:
                        return bool(frame.get("ok")) and bool(frame.get("payload", {}).get("accepted"))
                    if frame.get("event") == "chat.interrupt_result":
                        return bool(frame.get("payload", {}).get("success"))
        except Exception:
            return False
        return False

    def __del__(self) -> None:
        try:
            if hasattr(self, "_worker_cleanup_pending"):
                self._release_settled_resources()
            else:
                self._release_port_leases()
        except Exception:
            pass

    def _service_port_env(self) -> dict[str, str]:
        return {
            "WEB_PORT": str(self.web_port),
            "AGENT_SERVER_PORT": str(self.agent_server_port),
            "GATEWAY_PORT": str(self.gateway_port),
            "FRONTEND_PORT": str(self.frontend_port),
            "JIUWENSWARM_WEB_PORT": str(self.web_port),
            "JIUWENSWARM_AGENT_SERVER_PORT": str(self.agent_server_port),
            "JIUWENSWARM_GATEWAY_PORT": str(self.gateway_port),
            "JIUWENSWARM_FRONTEND_PORT": str(self.frontend_port),
        }

    def _apply_service_ports(self, leases: list[_PortLease]) -> None:
        old_leases = self._service_port_leases
        self._service_port_leases = leases
        self.web_port, self.agent_server_port, self.gateway_port, self.frontend_port = (lease.port for lease in leases)
        self.gateway_url = f"ws://127.0.0.1:{self.gateway_port}/tui"
        self.environment.update(self._service_port_env())
        for lease in old_leases:
            lease.release()

    def _release_service_port_leases(self) -> None:
        leases = getattr(self, "_service_port_leases", None)
        if leases:
            self._service_port_leases = []
            for lease in leases:
                lease.release()

    def _release_jiuwenbox_port_lease(self) -> None:
        box_lease = getattr(self, "_jiuwenbox_port_lease", None)
        if box_lease is not None:
            self._jiuwenbox_port_lease = None
            box_lease.release()

    def _release_port_leases(self) -> None:
        self._release_service_port_leases()
        self._release_jiuwenbox_port_lease()

    def _release_settled_resources(self) -> None:
        if (
            self._init_process is None
            and self._process is None
            and self._runtime_worker is None
            and not self._worker_cleanup_pending
        ):
            self._close_log_handles("_stdout", "_stderr")
            if self._runtime_dir is not None:
                self._runtime_dir.cleanup()
                self._runtime_dir = None
            if self._gateway_claim is not None:
                self._gateway_claim.close()
                self._gateway_claim = None
            self._release_service_port_leases()
        if self._jiuwenbox_process is None:
            self._close_log_handles("_jiuwenbox_stdout", "_jiuwenbox_stderr")
            self._release_jiuwenbox_port_lease()

    async def stop(self) -> None:
        """Terminate owned Jiuwen processes and close their log streams."""

        if self._stop_lock is None:
            self._stop_lock = asyncio.Lock()
        async with self._stop_lock:
            try:
                await self._stop_services()
            finally:
                self._release_settled_resources()

    async def _stop_services(self) -> None:
        try:
            init_process = self._init_process
            if init_process is not None:
                await _terminate_process(init_process, terminate_group_on_exit=True)
                self._init_process = None
            process = self._process
            if process is not None:
                await _terminate_process(process, terminate_group_on_exit=True)
                self._process = None
            if self._worker_cleanup_pending or self._runtime_worker is not None or self._runtime_dir is not None:
                await self._stop_runtime_worker()
        finally:
            jiuwenbox_process = self._jiuwenbox_process
            if jiuwenbox_process is not None:
                await _terminate_process(jiuwenbox_process, terminate_group_on_exit=True)
                self._jiuwenbox_process = None

    async def _stop_runtime_worker(self) -> None:
        """The 0.2.8 worker outlives Front; stop it through the upstream IPC helper."""
        endpoint = self.environment.get("JIUWENSWARM_RUNTIME_SOCKET")
        if endpoint is None:
            self._runtime_worker = None
            self._worker_cleanup_pending = False
            return
        worker = self._runtime_worker
        if worker is None or not await asyncio.to_thread(_worker_alive, worker[0]):
            worker = await asyncio.to_thread(_find_runtime_worker, psutil.process_iter(), endpoint)
        if worker is None:
            self._runtime_worker = None
            Path(endpoint).unlink(missing_ok=True)
            self._worker_cleanup_pending = False
            return

        self._runtime_worker = worker
        owned_process, interpreter = worker
        try:
            with (self.artifact_dir / "jiuwenswarm-worker-stop.log").open("ab") as log:
                try:
                    await self._request_worker_shutdown(interpreter, log)
                except (OSError, RuntimeError) as exc:
                    log.write(f"Worker shutdown helper failed: {exc}\n".encode())
        except OSError:
            logger.warning("Cannot write the JiuwenSwarm worker shutdown log", exc_info=True)
        if await asyncio.to_thread(_worker_alive, owned_process):
            logger.warning("Stopping the owned WorkSwarm worker (PID %s) directly", owned_process.pid)
            await asyncio.to_thread(_stop_owned_worker, owned_process)
        # Clear worker identity and IPC socket only after the worker is confirmed stopped.
        self._runtime_worker = None
        Path(endpoint).unlink(missing_ok=True)
        self._worker_cleanup_pending = False

    async def _request_worker_shutdown(self, interpreter: str, log: BinaryIO) -> None:
        process = await asyncio.create_subprocess_exec(
            interpreter,
            "-I",
            "-c",
            "from jiuwenswarm.debug_launcher import _stop_resident_worker; "
            "raise SystemExit(0 if _stop_resident_worker(timeout=5) else 1)",
            cwd=self.artifact_dir,
            env=self.environment,
            stdout=log,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=os.name != "nt",
        )
        try:
            await asyncio.wait_for(process.wait(), _STOP_TIMEOUT_SECONDS + 5)
        except asyncio.TimeoutError as exc:
            await _terminate_process(process, terminate_group_on_exit=True)
            raise RuntimeError("Worker shutdown helper timed out") from exc
        except asyncio.CancelledError:
            await _terminate_process(process, terminate_group_on_exit=True)
            raise
        if process.returncode:
            raise RuntimeError(f"Worker shutdown helper exited with code {process.returncode}")

    async def _wait_jiuwenbox_ready(self) -> int | None:
        """Wait for this jiuwenbox-server process tree to own the port and answer /health."""

        process = self._jiuwenbox_process
        if process is None:
            raise RuntimeError("jiuwenbox-server process was not started")
        deadline = asyncio.get_running_loop().time() + _STARTUP_TIMEOUT_SECONDS
        while asyncio.get_running_loop().time() < deadline:
            if process.returncode is not None:
                return process.returncode
            if await asyncio.to_thread(_owns_jiuwenbox_port, process.pid, self.jiuwenbox_port) and (
                await asyncio.to_thread(_jiuwenbox_healthy, self.jiuwenbox_url)
            ):
                return None
            await asyncio.sleep(0.2)
        raise TimeoutError(
            f"jiuwenbox-server startup timed out on port {self.jiuwenbox_port}: "
            "check process inspection permissions and /health"
        )

    def _close_log_handles(self, *handle_names: str) -> None:
        for handle_name in handle_names:
            handle = getattr(self, handle_name)
            if handle is not None:
                handle.close()
                setattr(self, handle_name, None)

    async def _start_jiuwenbox_server(self) -> None:
        """Launch a task-local jiuwenbox-server bound to a reserved port, retrying on bind collisions."""

        executable = _companion_executable(self.executable, "jiuwenbox-server")
        if shutil.which(executable) is None:
            raise RuntimeError(f"jiuwenbox-server is required for isolation but is not executable: {executable}")
        stderr_path = self.artifact_dir / "jiuwenbox-server.stderr.log"
        stdout_path = self.artifact_dir / "jiuwenbox-server.stdout.log"
        excluded_ports: set[int] = set()
        for attempt in range(1, _PORT_BIND_MAX_ATTEMPTS + 1):
            new_lease = _reserve_ports(1, exclude=excluded_ports)[0]
            if self._jiuwenbox_port_lease is not None:
                self._jiuwenbox_port_lease.release()
            self._jiuwenbox_port_lease = new_lease
            self.jiuwenbox_port = new_lease.port
            self.jiuwenbox_url = f"http://127.0.0.1:{self.jiuwenbox_port}"
            self._jiuwenbox_stdout, self._jiuwenbox_stderr, stdout_offset, stderr_offset = _open_attempt_logs(
                stdout_path, stderr_path, "jiuwenbox-server", attempt
            )
            env = {**self.environment, "JIUWENBOX_POLICY_PATH": str(self.jiuwenbox_policy_path)}
            self._jiuwenbox_process = await asyncio.create_subprocess_exec(
                executable,
                "--listen",
                self.jiuwenbox_url,
                "--save-logs",
                str(self.artifact_dir / "jiuwenbox-audit"),
                cwd=self.artifact_dir,
                env=env,
                stdout=self._jiuwenbox_stdout,
                stderr=self._jiuwenbox_stderr,
                start_new_session=os.name != "nt",
            )
            exited_code = await self._wait_jiuwenbox_ready()
            if exited_code is None:
                return
            process = self._jiuwenbox_process
            if process is not None:
                await _terminate_process(process, terminate_group_on_exit=True)
                self._jiuwenbox_process = None
            self._close_log_handles("_jiuwenbox_stdout", "_jiuwenbox_stderr")
            if attempt < _PORT_BIND_MAX_ATTEMPTS and _is_address_in_use_log(
                (stderr_path, stderr_offset), (stdout_path, stdout_offset)
            ):
                logger.warning(
                    "jiuwenbox-server hit address-in-use on port %s (attempt %s/%s); reallocating",
                    self.jiuwenbox_port,
                    attempt,
                    _PORT_BIND_MAX_ATTEMPTS,
                )
                excluded_ports.add(self.jiuwenbox_port)
                continue
            raise RuntimeError(f"jiuwenbox-server exited during startup with code {exited_code}")

    async def _start_app_services(self) -> None:
        """Start Jiuwen Gateway/AgentServer and retry with fresh ports on bind collisions."""

        env_paths = (
            self.data_dir / "config" / ".env",
            self.home_dir / ".jiuwenswarm" / "config" / ".env",
        )
        start_executable = _companion_executable(self.executable, "jiuwenswarm-start")
        stdout_path = self.artifact_dir / "jiuwenswarm-services.stdout.log"
        stderr_path = self.artifact_dir / "jiuwenswarm-services.stderr.log"
        excluded_ports: set[int] = set()

        for attempt in range(1, _PORT_BIND_MAX_ATTEMPTS + 1):
            self._port_env_signatures = {path: _file_signature(path) for path in env_paths}
            self._stdout, self._stderr, stdout_offset, stderr_offset = _open_attempt_logs(
                stdout_path, stderr_path, "jiuwenswarm-start", attempt
            )
            self._worker_cleanup_pending = True
            self._process = await asyncio.create_subprocess_exec(
                start_executable,
                "app",
                cwd=self.workspace,
                env=self.environment,
                stdout=self._stdout,
                stderr=self._stderr,
                start_new_session=os.name != "nt",
            )
            try:
                await self._wait_ready()
                return
            except RuntimeError:
                process = self._process
                if process is not None:
                    await _terminate_process(process, terminate_group_on_exit=True)
                    self._process = None
                await self._stop_runtime_worker()
                self._close_log_handles("_stdout", "_stderr")
                if attempt < _PORT_BIND_MAX_ATTEMPTS and _is_address_in_use_log(
                    (stderr_path, stderr_offset),
                    (stdout_path, stdout_offset),
                ):
                    collided = (self.web_port, self.agent_server_port, self.gateway_port, self.frontend_port)
                    logger.warning(
                        "jiuwenswarm-start hit address-in-use on ports %s (attempt %s/%s); reallocating",
                        collided,
                        attempt,
                        _PORT_BIND_MAX_ATTEMPTS,
                    )
                    excluded_ports.update(collided)
                    excluded_ports.update(lease.port for lease in self._service_port_leases)
                    self._apply_service_ports(
                        _reserve_ports(4, exclude=excluded_ports, max_port=_WORKSWARM_MAX_SERVICE_PORT)
                    )
                    continue
                raise

    async def _check_sandbox_python(self) -> None:
        """Run the task Python probe through the same sandbox shell as the agent."""
        import httpx

        async with httpx.AsyncClient(base_url=self.jiuwenbox_url, timeout=30, trust_env=False) as client:
            created = await client.post("/api/v1/sandboxes", json={"policy_mode": "append"})
            created.raise_for_status()
            sandbox = f"/api/v1/sandboxes/{created.json()['id']}"
            try:
                result = await client.post(
                    f"{sandbox}/exec",
                    json={
                        "command": ["/bin/bash", "-c", f"python {_SANDBOX_PYTHON}/probe.py && pip --version"],
                        "timeout_seconds": 20,
                    },
                )
                result.raise_for_status()
                report = result.json()
                if report["exit_code"] != 0:
                    raise RuntimeError(f"Workspace-Bench sandbox Python check failed: {report['stderr'].strip()}")
            finally:
                await client.delete(sandbox)

    async def _wait_ready(self) -> None:
        """Wait for Gateway and AgentServer while following published fallback ports."""

        assert self._process is not None
        deadline = asyncio.get_running_loop().time() + _STARTUP_TIMEOUT_SECONDS
        while asyncio.get_running_loop().time() < deadline:
            self._refresh_runtime_ports()
            if self._process.returncode is not None:
                raise RuntimeError(f"jiuwenswarm-start exited during startup with code {self._process.returncode}")
            ports_ready = await asyncio.gather(
                *(asyncio.to_thread(_port_open, port) for port in (self.gateway_port, self.agent_server_port))
            )
            if all(ports_ready) and await asyncio.to_thread(
                _owns_runtime_ports, self._process.pid, self.gateway_port, self.agent_server_port
            ):
                self._gateway_claim = _claim_gateway(self.gateway_port)
                if self._gateway_claim is not None:
                    self._adopt_runtime_ports()
                    return
            await asyncio.sleep(0.2)
        raise TimeoutError(
            f"Jiuwen Gateway/AgentServer startup timed out on ports {self.gateway_port}/{self.agent_server_port}: "
            "check listener ownership and process inspection permissions"
        )

    async def _wait_worker_extension(self) -> None:
        """Require an extension readiness marker from the worker serving this task."""
        assert self._process is not None and self._runtime_dir is not None
        deadline = asyncio.get_running_loop().time() + _STARTUP_TIMEOUT_SECONDS
        directory = Path(self._runtime_dir.name)
        endpoint = self.environment["JIUWENSWARM_RUNTIME_SOCKET"]
        while asyncio.get_running_loop().time() < deadline:
            if self._process.returncode is not None:
                raise RuntimeError("jiuwenswarm-start exited before the AgentBench worker extension was ready")
            children = await asyncio.to_thread(_service_children, self._process.pid)
            worker = await asyncio.to_thread(_find_runtime_worker, children, endpoint)
            if worker is not None and (directory / f"extension-{worker[0].pid}.ready").is_file():
                self._runtime_worker = worker
                return
            await asyncio.sleep(0.2)
        raise RuntimeError("AgentBench extension did not initialize in the task's WorkSwarm worker")

    def _adopt_runtime_ports(self) -> None:
        """Exchange old leases only after confirming ownership of the running services."""
        ports = (self.web_port, self.agent_server_port, self.gateway_port, self.frontend_port)
        old = {lease.port: lease for lease in self._service_port_leases}
        if tuple(old) == ports:
            return
        if len(set(ports)) != 4 or any(not 0 < port <= 65535 for port in ports):
            raise RuntimeError("Invalid WorkSwarm fallback ports")
        added: dict[int, _PortLease] = {}
        try:
            with _PORT_RESERVATION_LOCK:
                for port in ports:
                    if port not in old:
                        lease = _claim_lease(port, retain=True)
                        if lease is None:
                            raise RuntimeError(f"Fallback port {port} already in use")
                        added[port] = lease
        except BaseException:
            for lease in added.values():
                lease.release()
            raise
        self._service_port_leases = [old[port] if port in old else added[port] for port in ports]
        for port, lease in old.items():
            if port not in ports:
                lease.release()

    def _refresh_runtime_ports(self) -> None:
        """Follow Jiuwen's published fallback ports if startup resolved a conflict."""

        for path in (
            self.data_dir / "config" / ".env",
            self.home_dir / ".jiuwenswarm" / "config" / ".env",
        ):
            if not path.exists():
                continue
            signature = _file_signature(path)
            if signature == self._port_env_signatures.get(path):
                continue
            values = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                key, separator, value = line.partition("=")
                if separator:
                    values[key.strip()] = value.strip().strip("\"'")
            try:
                self.web_port = int(values.get("WEB_PORT", self.web_port))
                self.agent_server_port = int(values.get("AGENT_SERVER_PORT", self.agent_server_port))
                self.gateway_port = int(values.get("GATEWAY_PORT", self.gateway_port))
                self.frontend_port = int(values.get("FRONTEND_PORT", self.frontend_port))
            except ValueError:
                continue
            self.gateway_url = f"ws://127.0.0.1:{self.gateway_port}/tui"
            self.environment.update(self._service_port_env())
            self._port_env_signatures[path] = signature
            return

    def _environment(self) -> dict[str, str]:
        """Build the isolated child-process environment for this benchmark task."""

        values = {
            "HOME": str(self.home_dir),
            "JIUWENSWARM_HOME": str(self.home_dir),
            "JIUWENSWARM_DATA_DIR": str(self.data_dir),
            "AGENTBENCH_ROOT_SESSION_ID": self.session_id,
            "AGENTBENCH_PROFILE": self.profile_name,
            "AGENTBENCH_MAX_SUBAGENTS": str(self.max_subagents),
            "AGENTBENCH_MAX_CONCURRENT_SUBAGENTS": str(self.max_concurrent_subagents),
            "AGENTBENCH_LIMITS_LOG": str(self.artifact_dir / "jiuwenswarm-agent-limits.jsonl"),
            **self._service_port_env(),
        }
        return {**os.environ, **values}

    def _write_jiuwenbox_policy(self) -> None:
        """Write the base policy inherited by Jiuwen-created sandboxes."""

        self.jiuwenbox_policy_path.write_text(
            yaml.safe_dump(
                _jiuwenbox_policy(
                    self.workspace,
                    self.home_dir,
                    self.data_dir,
                    self.sandbox_tmp_dir,
                    sandbox_python=self.sandbox_python,
                ),
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    def _configure(self) -> None:
        """Configure Jiuwen's model client, extensions, permissions, and task isolation."""

        raw_data = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        data = _require_mapping(raw_data, "config")
        models = _require_mapping(data.get("models"), "models")
        defaults = _require_list(models.get("defaults"), "models.defaults")
        if not defaults:
            raise RuntimeError("Jiuwen config models.defaults must contain a model")
        default_model = _require_mapping(defaults[0], "models.defaults[0]")
        model_config = _require_mapping(
            default_model.get("model_client_config"),
            "models.defaults[0].model_client_config",
        )
        model_config.update(
            {
                "api_base": f"{self.api_base_url}/v1",
                "api_key": "agentbench",
                "model_name": self.model,
                "client_provider": "AgentBenchAffinity",
                "max_retries": 1,
                "timeout": 1800,  # Total HTTP/socket-read deadline; >= both stream timeouts.
                "stream_first_chunk_timeout": 1500,  # Max wait for the first parsed stream chunk.
                "stream_idle_timeout": 1200,  # Max gap between subsequent parsed stream chunks.
            }
        )
        react = _require_mapping(data.get("react"), "react")
        react["model_name"] = self.model
        react["completion_timeout"] = self.completion_timeout_seconds
        react["enable_read_image_multimodal"] = False
        data["kv_cache_affinity_config"] = {
            "enable_kv_cache_affinity": False,
        }
        react["subagent_runtime"] = {"enabled": True}
        extensions = _require_mapping(data.setdefault("extensions", {}), "extensions")
        # Jiuwen scans immediate child dirs of extension_dirs for extension.py.
        # Keep in sync with test_extension_py_is_reserved_for_jiuwenswarm.
        extensions["extension_dirs"] = str(Path(__file__).resolve().parents[1])
        _require_mapping(data.get("setup_guide"), "setup_guide")["enabled"] = False
        _require_mapping(data.get("auto_recap"), "auto_recap")["enabled"] = False
        data["auto_memory_enabled"] = False
        _require_mapping(data.get("updater"), "updater")["enabled"] = False
        data["permissions"] = {"enabled": False}
        modes = _require_mapping(data.get("modes"), "modes")
        code_mode = _require_mapping(modes.get("code"), "modes.code")
        _require_mapping(code_mode.get("memory"), "modes.code.memory")["enabled"] = False
        code_mode["rails"] = []
        code_mode["tools"] = []
        if self.sandbox_python is not None:
            # Workspace-Bench uses core task tools directly in its JiuwenBox sandbox.
            data["progressive_tool_enabled"] = False
            data["progressive_tool_optimize"] = False
        subagents = _require_mapping(react.get("subagents"), "react.subagents")
        browser_agent = _require_mapping(subagents.get("browser_agent"), "react.subagents.browser_agent")
        browser_agent["enabled"] = False
        subagents["cua_agent"] = {"enabled": False}
        subagents["statusline-setup"] = {"enabled": False}
        data["rsi"] = {"enabled": False}
        _require_mapping(react.setdefault("evolution", {}), "react.evolution")["skill_evolution"] = False
        _require_mapping(data.setdefault("experimental", {}), "experimental")["team_organization_ui_enabled"] = False
        team_modes = _require_mapping(modes.get("team", {}), "modes.team")
        if self.profile_name == "team.code.normal" and not team_modes:
            raise RuntimeError("Jiuwen config modes.team must contain a team for team.code.normal")
        for name, value in team_modes.items():
            team = _require_mapping(value, f"modes.team.{name}")
            team.update(
                spawn_mode="inprocess",
                teammate_mode="build_mode",
                dispatch_mode="autonomous",
                enable_swarmflow=False,
                enable_task_verification=False,
                evolution_enabled=False,
                enable_hitt=False,
                external_cli_agents=[],
                external_transport=None,
                worktree={"enabled": False},
                memory={"enabled": False},
            )
            team["agents"] = {
                role: {
                    "model": {
                        "model_client_config": dict(model_config),
                        "model_request_config": {"model": self.model},
                    },
                    "enable_subagent_runtime": True,
                    "enable_read_image_multimodal": False,
                    "completion_timeout": self.completion_timeout_seconds,
                    "sys_operation": {
                        "id": f"agentbench-{self.session_id}",
                        "mode": "sandbox",
                        "gateway_config": {
                            "isolation": {"container_scope": "custom", "custom_id": self.session_id},
                            "launcher_config": {
                                "launcher_type": "pre_deploy",
                                "base_url": self.jiuwenbox_url,
                                "sandbox_type": "jiuwenbox",
                                "extra_params": {"fallback_on_failure": False},
                            },
                        },
                    },
                }
                for role in ("leader", "teammate")
            }
        _require_mapping(data.get("hooks"), "hooks")["disable_all_hooks"] = True
        # SysOperation SANDBOX mode: route bash/write_file/edit_file/... IO
        # through jiuwenbox (bubblewrap + Landlock + seccomp). The top-level
        # sandbox key is read independently of permissions.enabled=False.
        data["sandbox"] = {
            "enabled": True,
            "url": self.jiuwenbox_url,
            "type": "jiuwenbox",
            "startup_mode": "external",
        }
        self.config_path.write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )


def _require_mapping(value: object, path: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise RuntimeError(f"Jiuwen config {path} must be an object")
    return cast(dict[str, object], value)


def _require_list(value: object, path: str) -> list[object]:
    if not isinstance(value, list):
        raise RuntimeError(f"Jiuwen config {path} must be a list")
    return cast(list[object], value)


def _companion_executable(executable: Path, name: str) -> str:
    """Resolve a companion Jiuwen executable beside the configured CLI or on PATH."""

    if executable.parent != Path("."):
        candidate = executable.with_name(name)
        if candidate.exists():
            return str(candidate)
    return shutil.which(name) or name


def _abstract_claim_budget() -> int:
    """Cap retained abstract-socket port claims to preserve process FD headroom."""

    import resource

    soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit == resource.RLIM_INFINITY or soft_limit < 0:
        return sys.maxsize
    return max(0, soft_limit // 4)


def _lock_port(port: int) -> bool:
    """Lock one byte per port, even after the per-process socket budget is spent.

    POSIX record locks are process-wide. Closing *any* descriptor for the file
    releases all of them, so share one fd under _PORT_RESERVATION_LOCK.
    """
    import fcntl

    global _PORT_LOCK_FD
    if _PORT_LOCK_FD is None:
        uid = os.geteuid()
        path = f"/tmp/agentinfer-jiuwenswarm-{uid}.ports"
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        except OSError as exc:
            raise PermissionError(f"JiuwenSwarm port lock file unavailable: {path}") from exc
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != uid or info.st_nlink != 1:
            os.close(fd)
            raise PermissionError("Invalid JiuwenSwarm port lock file")
        _PORT_LOCK_FD = fd
    try:
        fcntl.lockf(_PORT_LOCK_FD, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, port)
    except OSError as exc:
        if not _RESERVED_PORTS:
            os.close(_PORT_LOCK_FD)
            _PORT_LOCK_FD = None
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            return False
        raise
    return True


def _unlock_port(port: int) -> None:
    import fcntl

    global _PORT_LOCK_FD
    if _PORT_LOCK_FD is None:
        return
    fcntl.lockf(_PORT_LOCK_FD, fcntl.LOCK_UN, 1, port)
    if len(_RESERVED_PORTS) == 1:
        os.close(_PORT_LOCK_FD)
        _PORT_LOCK_FD = None


def _claim_port_reservation(port: int, *, retain: bool = True) -> tuple[bool, socket.socket | None]:
    """Respect existing abstract claims and hold a record lock for every Linux lease."""

    if not sys.platform.startswith("linux"):
        return True, None
    claim = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        claim.bind(f"\0agentinfer.jiuwenswarm.port.{port}")
        try:
            locked = _lock_port(port)
        except OSError as exc:
            if not isinstance(exc, PermissionError):
                raise
            # Without a shared lock, never drop the abstract claim to save descriptors.
            if not _RESERVED_PORTS:
                logger.warning("JiuwenSwarm port lock unavailable under /tmp; retaining socket claims: %s", exc)
            return True, claim
    except OSError as exc:
        claim.close()
        if exc.errno == errno.EADDRINUSE:
            return False, None
        raise
    if not locked or not retain:
        claim.close()
        return locked, None
    return True, claim


def _claim_lease(port: int, *, retain: bool) -> _PortLease | None:
    """Caller holds _PORT_RESERVATION_LOCK."""
    global _ACTIVE_PORT_CLAIMS
    if port in _RESERVED_PORTS:
        return None
    claimed, claim_socket = _claim_port_reservation(port, retain=retain)
    if not claimed:
        return None
    _RESERVED_PORTS.add(port)
    if claim_socket is not None:
        _ACTIVE_PORT_CLAIMS += 1
    return _PortLease(port=port, _claim=claim_socket)


def _reserve_ports(
    count: int,
    *,
    exclude: Collection[int] = (),
    max_port: int | None = None,
) -> list[_PortLease]:
    """Allocate and reserve `count` loopback TCP ports across concurrent tasks and processes."""

    if count <= 0:
        return []
    excluded = set(exclude)
    max_probes = max(64, count * 64)
    ephemeral_probes = max(16, count * 8)
    claim_budget = _abstract_claim_budget() if sys.platform.startswith("linux") else 0
    leases: list[_PortLease] = []
    probe_sockets: list[socket.socket] = []
    try:
        with _PORT_RESERVATION_LOCK:
            use_bounded_random = False
            ephemeral_rejects = 0
            for _ in range(max_probes):
                if len(leases) >= count:
                    break
                if use_bounded_random and max_port is not None:
                    candidate = _FALLBACK_PROBE_MIN_PORT + secrets.randbelow(max_port - _FALLBACK_PROBE_MIN_PORT + 1)
                    if candidate in _RESERVED_PORTS or candidate in excluded:
                        continue
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    try:
                        sock.bind(("127.0.0.1", candidate))
                    except OSError:
                        sock.close()
                        continue
                    probe_sockets.append(sock)
                else:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    probe_sockets.append(sock)
                    sock.bind(("127.0.0.1", 0))
                port = int(sock.getsockname()[1])
                if max_port is not None and port > max_port:
                    ephemeral_rejects += 1
                    if ephemeral_rejects >= ephemeral_probes and max_port >= _FALLBACK_PROBE_MIN_PORT:
                        use_bounded_random = True
                    continue
                if port in _RESERVED_PORTS or port in excluded:
                    continue
                lease = _claim_lease(port, retain=_ACTIVE_PORT_CLAIMS < claim_budget)
                if lease is not None:
                    leases.append(lease)
        if len(leases) < count:
            raise RuntimeError(f"Unable to reserve {count} unique loopback ports after {max_probes} probes")
        return leases
    except BaseException:
        for lease in leases:
            lease.release()
        raise
    finally:
        for sock in probe_sockets:
            try:
                sock.close()
            except OSError:
                pass


def _allocate_ports(count: int) -> tuple[int, ...]:
    leases = _reserve_ports(count)
    try:
        return tuple(lease.port for lease in leases)
    finally:
        for lease in leases:
            lease.release()


def _open_attempt_logs(
    stdout_path: Path,
    stderr_path: Path,
    label: str,
    attempt: int,
) -> tuple[BinaryIO, BinaryIO, int, int]:
    """Open append-only service logs and return starting byte offsets for this attempt."""

    stdout_handle = stdout_path.open("ab")
    stderr_handle: BinaryIO | None = None
    try:
        stderr_handle = stderr_path.open("ab")
        if attempt > 1:
            marker = f"\n--- {label} retry attempt {attempt}/{_PORT_BIND_MAX_ATTEMPTS} ---\n".encode()
            stdout_handle.write(marker)
            stderr_handle.write(marker)
            stdout_handle.flush()
            stderr_handle.flush()
        return stdout_handle, stderr_handle, stdout_path.stat().st_size, stderr_path.stat().st_size
    except BaseException:
        stdout_handle.close()
        if stderr_handle is not None:
            stderr_handle.close()
        raise


def _is_address_in_use_log(*log_entries: Path | tuple[Path, int]) -> bool:
    chunks: list[str] = []
    for entry in log_entries:
        if isinstance(entry, tuple):
            log_path, start_offset = entry
        else:
            log_path, start_offset = entry, 0
        try:
            with log_path.open("rb") as fh:
                if start_offset > 0:
                    fh.seek(start_offset)
                content = fh.read().decode("utf-8", errors="ignore").lower()
        except OSError:
            continue
        if any(marker in content for marker in _ADDRESS_IN_USE_MARKERS) or _PORT_ALREADY_IN_USE_RE.search(content):
            return True
        chunks.append(content)
    combined = "\n".join(chunks)
    return bool(
        _SERVICE_PORT_IN_USE_RE.search(combined) and "overflowerror" in combined and "port must be 0-65535" in combined
    )


def _owns_jiuwenbox_port(launcher_pid: int, port: int) -> bool:
    """Confirm the IPv4 loopback listener on `port` belongs to this JiuwenBox process tree."""

    try:
        root = psutil.Process(launcher_pid)
        candidates = [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False
    for proc in candidates:
        try:
            if any(
                conn.status == psutil.CONN_LISTEN
                and conn.laddr.ip in _IPV4_LOOPBACK_OR_WILDCARD
                and conn.laddr.port == port
                for conn in proc.net_connections(kind="tcp4")
            ):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _service_children(launcher_pid: int) -> list[psutil.Process]:
    try:
        return psutil.Process(launcher_pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []


def _find_runtime_worker(processes: Iterable[psutil.Process], endpoint: str) -> tuple[psutil.Process, str] | None:
    for child in processes:
        try:
            command = child.cmdline()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if command[1:5] == ["-m", "jiuwenswarm.server.worker.main", "--socket", endpoint]:
            return child, command[0]
    return None


def _worker_alive(process: psutil.Process) -> bool:
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _stop_owned_worker(process: psutil.Process) -> None:
    try:
        process.kill()
        process.wait(timeout=_STOP_TIMEOUT_SECONDS)
    except psutil.NoSuchProcess:
        pass
    except psutil.TimeoutExpired:
        # An orphaned worker can be dead while its parent has not reaped it.
        if _worker_alive(process):
            raise


def _owns_runtime_ports(launcher_pid: int, gateway_port: int, agent_server_port: int) -> bool:
    """Match the two loopback listeners to this launcher's WorkSwarm service children."""
    expected = {
        "jiuwenswarm.gateway.app_gateway": gateway_port,
        "jiuwenswarm.server.app_agentserver": agent_server_port,
    }
    for child in _service_children(launcher_pid):
        try:
            for arg in child.cmdline():
                if arg in expected and any(
                    conn.status == psutil.CONN_LISTEN
                    and conn.laddr.ip in ("127.0.0.1", "0.0.0.0")
                    and conn.laddr.port == expected[arg]
                    for conn in child.net_connections(kind="tcp4")
                ):
                    del expected[arg]
            if not expected:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def _claim_gateway(port: int) -> socket.socket | None:
    # A Linux abstract socket reserves the final port number across benchmark processes.
    # The kernel releases the name on close or process exit; no lock file needs cleanup.
    claim = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        claim.bind(f"\0agentinfer.jiuwenswarm.gateway.{port}")
    except OSError as exc:
        claim.close()
        if exc.errno == errno.EADDRINUSE:
            return None
        raise
    return claim


def _file_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


async def _reap_process_group(pgid: int, timeout: float | None = None) -> None:
    """Terminate any surviving processes in a POSIX process group after the leader exits."""

    if os.name == "nt" or pgid <= 0:
        return
    wait_timeout = _GROUP_REAP_TIMEOUT_SECONDS if timeout is None else timeout
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_timeout
    while loop.time() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    kill_deadline = loop.time() + min(wait_timeout, 0.5)
    while loop.time() < kill_deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.05)


async def _terminate_process(
    process: asyncio.subprocess.Process,
    *,
    terminate_group_on_exit: bool = False,
) -> None:
    """Terminate the process group, escalating to a kill after the stop timeout."""

    if process.returncode is not None:
        if terminate_group_on_exit:
            await _reap_process_group(process.pid)
        return
    if os.name == "nt":
        process.terminate()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(process.wait(), _STOP_TIMEOUT_SECONDS)
        if terminate_group_on_exit:
            await _reap_process_group(process.pid)
        return
    except asyncio.TimeoutError:
        pass
    if os.name == "nt":
        process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await asyncio.wait_for(process.wait(), _STOP_TIMEOUT_SECONDS)
    if terminate_group_on_exit:
        await _reap_process_group(process.pid)


def _jiuwenbox_healthy(base_url: str) -> bool:
    """Return True when the jiuwenbox-server answers /health."""

    import urllib.request

    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _jiuwenbox_policy(
    workspace: Path,
    home_dir: Path,
    data_dir: Path,
    sandbox_tmp_dir: Path,
    *,
    sandbox_python: Path | None = None,
) -> dict[str, object]:
    """Build the server base policy: runtime RO and four task-owned RW mounts."""

    runtime_ro = [
        ("/bin", "/bin"),
        ("/sbin", "/sbin"),
        ("/usr", "/usr"),
        ("/lib", "/lib"),
        ("/lib64", "/lib64"),
        ("/etc/resolv.conf", "/etc/resolv.conf"),
        ("/etc/hosts", "/etc/hosts"),
        ("/etc/nsswitch.conf", "/etc/nsswitch.conf"),
        ("/etc/host.conf", "/etc/host.conf"),
        ("/etc/ssl/certs", "/etc/ssl/certs"),
        ("/etc/pki", "/etc/pki"),
        ("/opt", "/opt"),
    ]
    if sandbox_python is not None:
        runtime_ro.append((str(sandbox_python), _SANDBOX_PYTHON))
    policy: dict[str, object] = {
        "version": 1,
        "name": "agentbench-task-isolation",
        "network": {"mode": "host"},
        "filesystem_policy": {
            "read_only": ["/", "/bin", "/sbin", "/usr", "/lib", "/lib64", "/etc", "/opt"],
            "read_write": ["/tmp", str(workspace), str(home_dir), str(data_dir)],
            "bind_mounts": [
                *(
                    {"host_path": host, "sandbox_path": sandbox, "mode": "ro"}
                    for host, sandbox in runtime_ro
                    if Path(host).exists()
                ),
                {
                    "host_path": str(sandbox_tmp_dir),
                    "sandbox_path": "/tmp",
                    "mode": "rw",
                },
                {"host_path": str(workspace), "sandbox_path": str(workspace), "mode": "rw"},
                {"host_path": str(home_dir), "sandbox_path": str(home_dir), "mode": "rw"},
                {"host_path": str(data_dir), "sandbox_path": str(data_dir), "mode": "rw"},
            ],
            "device": [
                {"host_path": "/dev/urandom", "sandbox_path": "/dev/urandom"},
                {"host_path": "/dev/null", "sandbox_path": "/dev/null"},
            ],
        },
    }
    if sandbox_python is not None:
        policy["environment"] = {
            "PATH": f"{_SANDBOX_PYTHON}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        }
    return policy
