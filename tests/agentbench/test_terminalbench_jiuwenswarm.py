# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Verify the JiuwenSwarm container boundary and request identity."""

import asyncio
import base64
import hashlib
import importlib
import importlib.util
import json
import platform
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from agentinfer.agentbench.agents.contracts import AgentPreflightReport
from agentinfer.agentbench.agents.jiuwenswarm import terminalbench_entry
from agentinfer.agentbench.agents.jiuwenswarm.terminalbench_entry import HarborJiuwenInstance
from agentinfer.agentbench.benchkit import jiuwenswarm_runtime, terminalbench
from agentinfer.agentbench.benchkit.config import AgentBenchConfig
from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.runner import RunContext
from tests.helpers.marks import test_marks

from .agents.jiuwenswarm.test_instance import _write_minimal_config

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    root.mkdir()
    archive = root / "runtime.tar.gz"
    archive.write_bytes(b"fake runtime for command construction")
    manifest = {
        "workswarm": "0.2.8",
        "openjiuwen": "0.1.20",
        "python": "3.12",
        "platform": "Linux",
        "machine": platform.machine(),
        "sha256": jiuwenswarm_runtime.archive_digest(archive),
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv(jiuwenswarm_runtime.RUNTIME_ENV, str(root))
    return root


def test_runtime_integrity_is_checked(runtime):
    (runtime / "runtime.tar.gz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        jiuwenswarm_runtime.validate_runtime(Path("sh"))


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="runtime repair requires the same Python 3.12 ABI")
def test_runtime_repairs_only_a_verified_distribution(tmp_path, monkeypatch):
    source = tmp_path / "installed"
    metadata = source / "demo-1.0.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text("Name: demo\nVersion: 1.0\n")
    payload = source / "demo.py"
    payload.write_text("content = True\n")
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload.read_bytes()).digest()).decode().rstrip("=")
    (metadata / "RECORD").write_text(f"demo.py,sha256={digest},\ndemo-1.0.dist-info/METADATA,,\n")
    distribution = next(jiuwenswarm_runtime.metadata.distributions(path=[str(source)]))
    monkeypatch.setattr(jiuwenswarm_runtime.metadata, "distribution", lambda _name: distribution)
    site = tmp_path / "runtime/python/lib/python3.12/site-packages"
    assert jiuwenswarm_runtime.repair_from_installed("demo==1.0", site)
    assert not jiuwenswarm_runtime.corrupt_distributions(site)

    payload.write_text("damaged\n")
    assert jiuwenswarm_runtime.corrupt_distributions(source) == ["demo==1.0"]
    assert not jiuwenswarm_runtime.repair_from_installed("demo==1.0", site)
    assert (site / "demo.py").read_text() == "content = True\n"


def test_build_runtime_bundles_managed_python_and_source(tmp_path, monkeypatch):
    managed = tmp_path / "managed"
    interpreter = managed / "bin/python3"
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    (managed / "lib/python3.12/site-packages").mkdir(parents=True)
    launcher = managed / "bin/jiuwenswarm"
    launcher.write_text("#!/original/python3\npass\n")
    monkeypatch.setattr(jiuwenswarm_runtime.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        jiuwenswarm_runtime.metadata,
        "version",
        {"workswarm": jiuwenswarm_runtime.WORKSWARM_VERSION, "openjiuwen": jiuwenswarm_runtime.OPENJIUWEN_VERSION}.get,
    )
    monkeypatch.setattr(jiuwenswarm_runtime.shutil, "which", lambda _name: "/fake/uv")
    temporary_directory = jiuwenswarm_runtime.tempfile.TemporaryDirectory
    monkeypatch.setattr(
        jiuwenswarm_runtime.tempfile,
        "TemporaryDirectory",
        lambda *, prefix, dir: temporary_directory(prefix=prefix, dir=tmp_path),
    )
    local_site, system_site = tmp_path / "local-site", tmp_path / "system-site"
    for site, name, version in ((local_site, "Example_Pkg", "2.0"), (system_site, "example-pkg", "1.0")):
        info = site / f"example_pkg-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
    distributions = jiuwenswarm_runtime.metadata.distributions
    monkeypatch.setattr(
        jiuwenswarm_runtime.metadata,
        "distributions",
        lambda *, path=None: distributions(path=path if path is not None else [str(local_site), str(system_site)]),
    )

    def uv(command, **_options):
        args = command[1:3]
        if args == ["python", "find"]:
            stdout = str(interpreter)
        elif args == ["pip", "freeze"]:
            stdout = "workswarm==0.2.8\n"
        else:
            assert args in (["python", "install"], ["pip", "install"])
            if args == ["pip", "install"]:
                constraints = Path(command[command.index("--constraint") + 1])
                assert constraints.read_text(encoding="utf-8").splitlines() == ["example-pkg==2.0"]
            stdout = ""
        return subprocess.CompletedProcess(command, 0, stdout)

    monkeypatch.setattr(jiuwenswarm_runtime.subprocess, "run", uv)
    output = tmp_path / "bundle"
    jiuwenswarm_runtime.build_runtime(output)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["sha256"] == jiuwenswarm_runtime.archive_digest(output / "runtime.tar.gz")
    with tarfile.open(output / "runtime.tar.gz") as archive:
        assert archive.getmember(
            "python/lib/python3.12/site-packages/agentinfer/agentbench/agents/jiuwenswarm/terminalbench_entry.py"
        ).isfile()
        entry = archive.extractfile("python/bin/jiuwenswarm")
        assert entry is not None
        assert entry.readline().decode().strip() == f"#!{jiuwenswarm_runtime.REMOTE_RUNTIME}/python/bin/python3"


def test_preflight_records_selected_runtime(runtime, monkeypatch):
    from agentinfer.agentbench.benchkit.terminalbench_images import native_platform

    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.terminalbench_images.docker_platform",
        lambda: native_platform("Linux", platform.machine()),
    )
    monkeypatch.setattr(terminalbench, "_docker_gateway", lambda: "gateway.example.test")
    monkeypatch.setattr(terminalbench, "_executable_version", lambda *_: (Path("/usr/bin/harbor"), "0.25.0"))
    config = AgentBenchConfig.model_validate(
        {
            "dataset": {"name": "terminalbench"},
            "agent": {"type": "jiuwenswarm", "profile": "agent.code.normal", "executable": "sh"},
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    report = terminalbench.check_terminalbench_preflight(config)
    assert report.installation["runtime"] == str(runtime)
    assert report.versions["workswarm"] == "0.2.8"
    assert report.installation["isolation"] == "harbor-docker"
    assert report.capabilities["container_setup_verified"] is False


def test_container_configuration_does_not_change_swe_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTBENCH_HARBOR_CONTAINER", "1")
    monkeypatch.setenv("HTTPS_PROXY", "")
    original_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: str(path) == "/.dockerenv" or original_exists(path))
    instance = HarborJiuwenInstance(
        executable=Path("jiuwenswarm"),
        artifact_dir=tmp_path / "logs",
        workspace=tmp_path,
        session_id="root",
        api_base_url="http://proxy",
        model="model",
        completion_timeout_seconds=60,
    )
    _write_minimal_config(instance)
    assert "HTTPS_PROXY" not in instance.environment
    instance._configure()
    config = yaml.safe_load(instance.config_path.read_text())
    assert config["sandbox"] == {"enabled": False, "type": "", "url": ""}
    assert config["models"]["defaults"][0]["model_client_config"]["client_provider"] == "AgentBenchAffinity"
    monkeypatch.delenv("AGENTBENCH_HARBOR_CONTAINER")
    with pytest.raises(RuntimeError, match="only run inside"):
        HarborJiuwenInstance(
            executable=Path("jiuwenswarm"),
            artifact_dir=tmp_path,
            workspace=tmp_path,
            session_id="root",
            api_base_url="http://proxy",
            model="model",
            completion_timeout_seconds=60,
        )


def _kwarg_pairs(command: list[str]) -> list[str]:
    return [command[i + 1] for i, arg in enumerate(command[:-1]) if arg == "--agent-kwarg"]


@pytest.mark.parametrize(("configured_window", "expected_window"), [(65536, 65536), (None, 262144)])
def test_harbor_command_forwards_jiuwenswarm_context_window(
    runtime: Path, tmp_path: Path, configured_window: int | None, expected_window: int
) -> None:
    agent_cfg: dict[str, Any] = {"type": "jiuwenswarm", "profile": "agent.code.normal", "executable": "jiuwenswarm"}
    if configured_window is not None:
        agent_cfg["context_window"] = configured_window
    config = AgentBenchConfig.model_validate(
        {"dataset": {"name": "terminalbench"}, "agent": agent_cfg, "backend": {"endpoint": "/v1/chat/completions"}}
    )
    preflight = AgentPreflightReport(
        runtime="jiuwenswarm",
        executable="/usr/bin/jiuwenswarm",
        versions={"harbor": "0.25.0", "workswarm": "0.2.8"},
        capabilities={"docker_bridge_gateway": "127.0.0.1"},
        installation={"harbor_executable": "/usr/bin/harbor", "runtime": str(runtime)},
    )
    task = Task("tb-task", "owner/repo", "abc", "solve", task_path=tmp_path / "task")
    context = RunContext(
        config=config,
        output_dir=tmp_path,
        trace_path=tmp_path / "req.jsonl",
        tasks=(task,),
        preflight=preflight,
    )
    command = terminalbench._harbor_command(context, task, tmp_path / "trial", "http://127.0.0.1:9999", "sess-1")
    assert f"context_window={expected_window}" in _kwarg_pairs(command)


def test_harbor_instance_and_entry_forward_context_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTBENCH_HARBOR_CONTAINER", "1")
    original_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: str(path) == "/.dockerenv" or original_exists(path))
    explicit = HarborJiuwenInstance(
        executable=Path("jiuwenswarm"),
        artifact_dir=tmp_path / "explicit",
        workspace=tmp_path,
        session_id="root",
        api_base_url="http://proxy",
        model="model",
        completion_timeout_seconds=60,
        context_window=65536,
    )
    _write_minimal_config(explicit)
    explicit._configure()
    cfg = yaml.safe_load(explicit.config_path.read_text(encoding="utf-8"))
    assert cfg["react"]["context_engine_config"]["context_window_tokens"] == 65536
    assert cfg["sandbox"] == {"enabled": False, "type": "", "url": ""}

    default_inst = HarborJiuwenInstance(
        executable=Path("jiuwenswarm"),
        artifact_dir=tmp_path / "default",
        workspace=tmp_path,
        session_id="root",
        api_base_url="http://proxy",
        model="model",
        completion_timeout_seconds=60,
    )
    _write_minimal_config(default_inst)
    default_inst._configure()
    default_cfg = yaml.safe_load(default_inst.config_path.read_text(encoding="utf-8"))
    assert "context_engine_config" not in default_cfg["react"]


class _FakeHarborInstance:
    gateway_url = "ws://127.0.0.1:21003/tui"
    environment: dict[str, str] = {}
    captured: dict[str, Any] = {}

    def __init__(self, **kwargs: Any) -> None:
        self.__class__.captured = dict(kwargs)
        self.executable = kwargs["executable"]
        self.profile_name = kwargs["profile_name"]
        self.session_id = kwargs["session_id"]
        self.workspace = kwargs["workspace"]

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None


@pytest.mark.parametrize("payload_window", [65536, None])
def test_terminalbench_entry_run_passes_context_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload_window: int | None
) -> None:
    async def fake_exec(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(returncode=0)

    async def fake_comm(*_args: Any, **_kwargs: Any) -> tuple[bytes, bytes, bool, None]:
        return b"", b"", False, None

    _FakeHarborInstance.captured = {}
    monkeypatch.setattr(terminalbench_entry, "HarborJiuwenInstance", _FakeHarborInstance)
    monkeypatch.setattr(terminalbench_entry.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(terminalbench_entry, "_communicate_with_timeout", fake_comm)

    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("solve task", encoding="utf-8")
    payload: dict[str, Any] = {
        "executable": "jiuwenswarm",
        "logs": str(tmp_path / "logs"),
        "prompt": str(prompt_file),
        "model": "model",
        "proxy_url": "http://proxy",
        "session_id": "sess-1",
        "profile": "agent.code.normal",
        "timeout_seconds": 60,
        "prompt_delivery_timeout_seconds": 10,
        "max_subagents": 1,
        "max_concurrent_subagents": 1,
    }
    if payload_window is not None:
        payload["context_window"] = payload_window
    asyncio.run(terminalbench_entry.run(payload))
    assert _FakeHarborInstance.captured["context_window"] == payload_window


def _load_harbor_jiuwenswarm(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    if importlib.util.find_spec("harbor") is not None:
        return importlib.import_module("agentinfer.agentbench.benchkit.harbor_jiuwenswarm")

    class StubAgentOptions(BaseModel):
        pass

    class StubBaseAgent:
        options_model: type[BaseModel]

        def __init__(self, logs_dir: Path, model_name: str | None = None, **_kw: Any) -> None:
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name
            self.options = self.options_model(**{k: v for k, v in _kw.items() if k != "skip_model_parsing"})

    stubs = {
        "harbor": ModuleType("harbor"),
        "harbor.agents": ModuleType("harbor.agents"),
        "harbor.agents.base": ModuleType("harbor.agents.base"),
        "harbor.agents.options": ModuleType("harbor.agents.options"),
        "harbor.environments": ModuleType("harbor.environments"),
        "harbor.environments.base": ModuleType("harbor.environments.base"),
        "harbor.models": ModuleType("harbor.models"),
        "harbor.models.agent": ModuleType("harbor.models.agent"),
        "harbor.models.agent.context": ModuleType("harbor.models.agent.context"),
    }
    stubs["harbor.agents.base"].BaseAgent = StubBaseAgent  # type: ignore[attr-defined]
    stubs["harbor.agents.options"].AgentOptions = StubAgentOptions  # type: ignore[attr-defined]
    stubs["harbor.environments.base"].BaseEnvironment = object  # type: ignore[attr-defined]
    stubs["harbor.models.agent.context"].AgentContext = object  # type: ignore[attr-defined]
    for mod_name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.delitem(sys.modules, "agentinfer.agentbench.benchkit.harbor_jiuwenswarm", raising=False)
    return importlib.import_module("agentinfer.agentbench.benchkit.harbor_jiuwenswarm")


def test_harbor_jiuwenswarm_adapter_deploys_instance_and_validates_context_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_harbor_jiuwenswarm(monkeypatch)
    (tmp_path / "runtime.tar.gz").write_bytes(b"archive")
    base_kwargs: dict[str, Any] = {
        "logs_dir": tmp_path,
        "model_name": "model",
        "skip_model_parsing": True,
        "proxy_url": "http://proxy",
        "task_session_id": "trial-1",
        "host_runtime": str(tmp_path),
    }

    for invalid in (0, -64, True, False):
        with pytest.raises(ValidationError):
            mod.JiuwenHarborOptions(
                proxy_url="http://proxy",
                task_session_id="trial-1",
                host_runtime=str(tmp_path),
                context_window=invalid,
            )

    uploaded: dict[str, bytes] = {}
    trace: list[str] = []

    class FakeEnv:
        async def exec(self, cmd: str, **_kwargs: Any) -> Any:
            trace.append(cmd)
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        async def upload_file(self, src: Path, dst: str) -> None:
            trace.append(dst)
            uploaded[dst] = Path(src).read_bytes()

    env = FakeEnv()
    agent_64k = mod.JiuwenHarborAgent(**base_kwargs, context_window=65536)
    asyncio.run(agent_64k.setup(env))
    asyncio.run(agent_64k.run("fix bug", env, SimpleNamespace(metadata={})))
    tar_idx = next(i for i, item in enumerate(trace) if item.startswith("tar -xzf"))
    inst_dest = next(dest for dest in uploaded if dest.endswith("/instance.py"))
    assert trace.index(inst_dest) > tar_idx
    assert json.loads(uploaded[f"{mod.REMOTE_LOGS}/config.json"])["context_window"] == 65536

    uploaded.clear()
    agent_default = mod.JiuwenHarborAgent(**base_kwargs)
    asyncio.run(agent_default.run("fix bug", env, SimpleNamespace(metadata={})))
    assert "context_window" not in json.loads(uploaded[f"{mod.REMOTE_LOGS}/config.json"])


def test_harbor_setup_extracts_the_runtime_then_deploys_launch_code_then_import_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_harbor_jiuwenswarm(monkeypatch)
    (tmp_path / "runtime.tar.gz").write_bytes(b"archive")
    uploaded: dict[str, bytes] = {}
    trace: list[str] = []

    class FakeEnv:
        async def exec(self, cmd: str, **_kwargs: Any) -> Any:
            trace.append(cmd)
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        async def upload_file(self, src: Path, dst: str) -> None:
            trace.append(dst)
            uploaded[dst] = Path(src).read_bytes()

    agent = mod.JiuwenHarborAgent(
        logs_dir=tmp_path,
        model_name="model",
        skip_model_parsing=True,
        proxy_url="http://proxy",
        task_session_id="trial-1",
        host_runtime=str(tmp_path),
        context_window=65536,
    )
    asyncio.run(agent.setup(FakeEnv()))

    tar_idx = next(i for i, item in enumerate(trace) if item.startswith("tar -xzf"))
    import_check_idx = next(i for i, item in enumerate(trace) if mod.RUNTIME_IMPORT_CHECK in item)
    for name in ("instance.py", "runner.py", "terminalbench_entry.py"):
        dest = next(path for path in uploaded if path.endswith(f"/{name}"))
        assert tar_idx < trace.index(dest) < import_check_idx
    inst_dest = next(path for path in uploaded if path.endswith("/instance.py"))
    assert b"context_window_tokens" in uploaded[inst_dest]
