# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import asyncio
import json
from unittest.mock import ANY, AsyncMock, Mock
from urllib.parse import urlsplit

import httpx
import pytest

from agentinfer.agentbench.benchkit import runner, terminalbench, terminalbench_images
from agentinfer.agentbench.benchkit.config import AgentBenchConfig
from agentinfer.agentbench.request_proxy import lifecycle
from agentinfer.scheduling.headers import CLAUDE_SESSION_HEADER, DSH_SESSION_HEADER
from agentinfer.scheduling.identity import AgentIdentity, encode_agent_identity
from tests.helpers.marks import test_marks

from .helpers.mock_benchmark import FakeModelServer, ThreadRequestProxyProcess

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.mark.parametrize("version", ["0.9.9", "0.25.1", "0.25.0-rc.1"])
def test_preflight_rejects_unsupported_harbor_before_docker(tmp_path, monkeypatch, version):
    harbor = tmp_path / "harbor"
    harbor.write_text(f"#!/bin/sh\necho 'version {version}'\n")
    harbor.chmod(0o755)
    monkeypatch.setenv("HARBOR_EXECUTABLE", str(harbor))

    def unexpected_docker_check():
        pytest.fail("Unsupported Harbor must be rejected before probing Docker")

    monkeypatch.setattr(terminalbench, "_docker_gateway", unexpected_docker_check)
    with pytest.raises(ValueError, match=r"Terminal-Bench requires Harbor 0\.25\.0") as error:
        terminalbench.check_terminalbench_preflight(AgentBenchConfig())
    assert version in str(error.value)


@pytest.mark.parametrize(
    ("version", "supported"), [("v22.18.9", False), ("v22.19.0", True), ("v23.0.0", False), ("v24.0.0", True)]
)
def test_dsh_host_preflight_uses_supported_node_versions(tmp_path, monkeypatch, version, supported):
    package = tmp_path / "dsh"
    executable = package / "lib" / "bin.js"
    executable.parent.mkdir(parents=True)
    executable.touch(mode=0o755)
    (package / "package.json").write_text('{"version":"0.2.1-rc.2"}')
    node = tmp_path / "node"
    node.write_text(f"#!/bin/sh\necho '{version}'\n")
    node.chmod(0o755)
    monkeypatch.setenv("DSH_NODE_EXECUTABLE", str(node))

    if supported:
        assert terminalbench.validate_dsh_executable(executable) == (package, node)
    else:
        with pytest.raises(ValueError, match="DSH requires Node.js"):
            terminalbench.validate_dsh_executable(executable)


@pytest.fixture
def proxy_process(monkeypatch):
    monkeypatch.setattr(lifecycle, "RequestProxyProcess", ThreadRequestProxyProcess)


def test_gateway_logs_failed_proxy_connection(monkeypatch, caplog):
    connect = AsyncMock(side_effect=ConnectionRefusedError("connection refused"))
    monkeypatch.setattr(asyncio, "open_connection", connect)
    writer = Mock()
    asyncio.run(terminalbench._forward_model_request(Mock(), writer, "proxy.example.test", 8001, "trial-42"))
    writer.close.assert_called_once()
    assert "trial-42" in caplog.text
    assert "proxy.example.test:8001" in caplog.text


@pytest.mark.parametrize("agent_type", ["claude", "dsh", "jiuwenswarm"])
def test_gateway_attributes_multiple_requests(tmp_path, proxy_process, agent_type):
    with FakeModelServer(tmp_path / "backend") as backend:

        async def exercise():
            config = AgentBenchConfig()
            endpoint = "/v1/chat/completions"
            proxy = lifecycle.create_request_proxy_lifecycle(
                config.request_proxy, backend.base_url, "gateway-test", tmp_path, endpoint
            )
            handle = await proxy.start()
            connections = 0
            try:
                await proxy.wait_ready(10)
                upstream = urlsplit(handle.base_url)

                async def forward(reader, writer):
                    nonlocal connections
                    connections += 1
                    await terminalbench._forward_model_request(
                        reader, writer, upstream.hostname, upstream.port, "trial", agent_type
                    )

                gateway = await asyncio.start_server(forward, "127.0.0.1", 0)
                async with gateway, httpx.AsyncClient(trust_env=False) as client:
                    url = f"http://127.0.0.1:{gateway.sockets[0].getsockname()[1]}{endpoint}"
                    for i in range(2):
                        header = DSH_SESSION_HEADER if agent_type == "dsh" else CLAUDE_SESSION_HEADER
                        body = {"model": "fake-model", "messages": [{"role": "user", "content": str(i)}]}
                        if agent_type == "jiuwenswarm":
                            body["vllm_xargs"] = {
                                "agentic_context": encode_agent_identity(
                                    AgentIdentity(program_id=f"actor-{i}", task_id="trial", agent_id=f"actor-{i}")
                                )
                            }
                        response = await client.post(url, headers={header: "native"}, json=body)
                        assert response.status_code == 200
            finally:
                await proxy.close()
            return connections

        assert asyncio.run(exercise()) == (1 if agent_type == "jiuwenswarm" else 2)
    facts = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert [fact["session_id"] for fact in facts] == ["trial", "trial"]
    if agent_type == "jiuwenswarm":
        assert [fact["actor_id"] for fact in facts] == ["actor-0", "actor-1"]


@pytest.fixture
def prepared_export(tmp_path, monkeypatch):
    harbor = tmp_path / "harbor"
    harbor.write_text("""#!/usr/bin/env python3
import json
import pathlib
import sys
import time

args = sys.argv[1:]
if args == ['--version']:
    print('version 0.25.0')
elif args[:2] == ['datasets', 'download']:
    assert args[2] == 'terminal-bench/terminal-bench@4.1.0'
    root = pathlib.Path(args[args.index('--output-dir') + 1])
    for name in ('a', 'b', 'c'):
        task = root / name
        task.mkdir(parents=True)
        (task / 'task.toml').write_text("[metadata]\\nname = 'meta'\\n[task]\\nname = 'terminal-bench/" + name + "'\\n")
        (task / 'instruction.md').write_text('Write a file.')
else:
    target = pathlib.Path(args[args.index('--path') + 1])
    marker = target / 'fault'
    mode = marker.read_text() if marker.exists() else ''
    if mode == 'cancel':
        (target / 'started').touch()
        time.sleep(60)
    if mode == 'fail':
        raise SystemExit(17)
    job = args[args.index('--job-name') + 1]
    out = pathlib.Path(args[args.index('--jobs-dir') + 1]) / job / 'trial'
    out.mkdir(parents=True)
    rewards = None if '--disable-verification' in args else {'rewards': {'reward': 0}}
    (out / 'result.json').write_text(json.dumps({
        'task_name': job, 'verifier_result': rewards,
        'exception_info': {'exception_type': 'CancelledError'} if mode == 'cancel-scored' else None,
    }))
    if mode == 'cancel-scored':
        (target / 'started').touch()
        time.sleep(60)
""")
    harbor.chmod(0o755)
    monkeypatch.setenv("HARBOR_EXECUTABLE", str(harbor))
    return harbor, terminalbench.prepare_terminalbench(tmp_path / "dataset", harbor_executable=str(harbor))


@pytest.mark.parametrize("mode", ["unscored", "success", "fail", "cancel", "cancel-scored", "write-fails"])
def test_run_preserves_correctness_and_closes_task_gateway(
    tmp_path, monkeypatch, capsys, proxy_process, prepared_export, mode
):
    harbor, prepared = prepared_export
    assert prepared.rows == 3
    config = AgentBenchConfig()
    config.dataset.name = "terminalbench"
    config.dataset.index_path = prepared.index_path
    config.dataset.selection_path = prepared.selection_path
    config.agent.executable = harbor
    config.experiment.result_dir = tmp_path / "run"
    paths = tmp_path / "dataset/tasks"
    if mode in {"fail", "cancel", "cancel-scored"}:
        (paths / "b/fault").write_text(mode)
    monkeypatch.setattr(terminalbench, "_docker_gateway", lambda: "127.0.0.1")
    monkeypatch.setattr(terminalbench, "validate_claude_executable", lambda *_: None)
    monkeypatch.setattr(terminalbench_images, "docker_platform", lambda: "linux/amd64")
    monkeypatch.setattr(terminalbench_images, "prepare_task_images", lambda *_, **_kwargs: None)
    listeners = []
    start_server = asyncio.start_server

    async def record_listener(*args, **kwargs):
        listener = await start_server(*args, **kwargs)
        listeners.append(listener)
        return listener

    monkeypatch.setattr(asyncio, "start_server", record_listener)
    if mode == "write-fails":
        write = terminalbench.atomic_write_json

        def fail_command(path, value):
            if path.parent.name == "terminal-bench__b" and path.name == "harbor-command.json":
                raise OSError("cannot record command")
            write(path, value)

        monkeypatch.setattr(terminalbench, "atomic_write_json", fail_command)

    async def exercise():
        options = {} if mode == "unscored" else {"with_correctness": True}
        batch = asyncio.create_task(runner.run_benchmark(config, **options))
        if mode in {"cancel", "cancel-scored"}:

            async def wait_for_harbor():
                while not (paths / "b/started").exists():
                    if batch.done():
                        await batch
                    await asyncio.sleep(0.02)

            await asyncio.wait_for(wait_for_harbor(), 10)
            batch.cancel()
        await batch

    with FakeModelServer(tmp_path / "backend") as backend:
        config.backend.base_url = backend.base_url
        expected_error = {
            "cancel": asyncio.CancelledError,
            "cancel-scored": asyncio.CancelledError,
            "fail": RuntimeError,
            "write-fails": OSError,
        }.get(mode)
        if expected_error:
            with pytest.raises(expected_error):
                asyncio.run(exercise())
        else:
            asyncio.run(exercise())

    assert listeners and not any(listener.is_serving() for listener in listeners)
    output = config.experiment.result_dir
    summary = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["config"]["with_correctness"] == (mode != "unscored")
    directory = output / "tasks/terminal-bench__a"
    command = json.loads((directory / "harbor-command.json").read_text())
    assert ("--disable-verification" in command) == (mode == "unscored")
    if mode == "unscored":
        assert summary["tasks"]["completed"] == 3
        assert summary["correctness"]["available"] is False
        assert summary["correctness"]["reason"] == "skipped"
        assert not (output / "correctness.json").exists()
        assert not (directory / "verifier.json").exists()
        return
    result = json.loads((output / "correctness.json").read_text())
    assert result["planned_trials"] == 3
    assert result["scored_trials"] == {"cancel": 1, "success": 3}.get(mode, 2)
    assert result["trials"][0]["rewards"] == {"reward": 0}
    assert summary["correctness"]["available"] == (mode == "success")
    assert summary["correctness"]["metadata"]["scored_trials"] == result["scored_trials"]
    assert "running=a" in capsys.readouterr().err
    if expected_error:
        index = json.loads((output / "task_index.json").read_text())
        assert index["tasks"][1]["outcome"] == "failed"
        assert result["trials"][1]["available"] == (mode == "cancel-scored")
    if mode in {"cancel", "cancel-scored"}:
        assert result["trials"][2]["exception"] == {"exception_type": "NotRun"}
    if mode == "cancel-scored":
        assert result["trials"][1]["rewards"] == {"reward": 0}
        assert result["trials"][1]["exception"]["exception_type"] == "CancelledError"


@pytest.mark.parametrize("agent_type", ["claude", "dsh", "jiuwenswarm"])
def test_harbor_host_environment_only_contains_local_credentials(monkeypatch, agent_type):
    monkeypatch.setenv("DOCKER_CONTEXT", "benchmark")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-host-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test-host-token")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "test-oauth-token")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-cloud-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-dsh-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    env = terminalbench._harbor_env(agent_type)
    assert env["DOCKER_CONTEXT"] == "benchmark"
    assert env.get("ANTHROPIC_API_KEY") == ("agentbench" if agent_type == "claude" else None)
    assert env["PYTHON_DOTENV_DISABLED"] == "1"
    assert (
        not {
            "ANTHROPIC_AUTH_TOKEN",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "CLAUDE_CODE_USE_BEDROCK",
            "AWS_ACCESS_KEY_ID",
            "DEEPSEEK_API_KEY",
            "OPENAI_API_KEY",
        }
        & env.keys()
    )


def test_early_stop_removes_only_its_remaining_compose_resources(tmp_path, monkeypatch):
    project = "demo__trial__env"
    markers = tmp_path / "harbor-projects"
    markers.mkdir()
    (markers / project).touch()
    resources = {"container": ["owned-container"], "network": ["owned-network"], "volume": []}
    removed = []
    removal_in_progress = True

    def docker(args):
        nonlocal removal_in_progress
        kind, op, *options = args
        if op == "ls":
            assert f"label=com.docker.compose.project={project}" in options
            return "\n".join(resources[kind])
        assert op == "rm"
        assert ("--force" in options) == (kind == "container")
        assert ("--volumes" in options) == (kind == "container")
        assert options[-1] == resources[kind][0]
        if kind == "container" and removal_in_progress:
            removal_in_progress = False
            raise RuntimeError("removal of container owned-container is already in progress")
        removed.append(options[-1])
        resources[kind].clear()
        return ""

    monkeypatch.setattr(terminalbench_images, "_docker_output", docker)
    terminalbench._cleanup_harbor_projects(markers)
    terminalbench._cleanup_harbor_projects(markers)
    assert removed == ["owned-container", "owned-network"]
    assert json.loads((tmp_path / "harbor-cleanup.json").read_text())[project]["network"] == ["owned-network"]


def test_correctness_coverage_uses_planned_sample_when_interrupted(tmp_path):
    from agentinfer.agentbench.benchkit.dataset import Task
    from agentinfer.agentbench.benchkit.measurement import Admission, TaskMeasurement

    tasks = tuple(Task(key, "owner/repo", "abc", "task") for key in "ABC")
    measurement = TaskMeasurement(3)
    measurement.admissions["A"] = Admission(1, True, "start", "end")
    terminalbench.atomic_write_json(tmp_path / "tasks/A/verifier.json", {"available": True, "rewards": {"reward": 1}})
    ctx = runner.RunContext(AgentBenchConfig(), tmp_path, tmp_path / "requests.jsonl", tasks, measurement=measurement)
    terminalbench.write_terminalbench_correctness(ctx)
    result = json.loads((tmp_path / "correctness.json").read_text())
    assert (result["planned_trials"], result["admitted_trials"], result["scored_trials"]) == (3, 1, 1)
    assert result["evaluation_coverage"] == pytest.approx(1 / 3)
    assert result["task_ids"] == ["A"]


def test_second_cancel_joins_harbor_teardown(tmp_path, monkeypatch):
    from agentinfer.agentbench.benchkit.dataset import Task
    from agentinfer.agentbench.benchkit.measurement import TaskMeasurement

    async def exercise():
        tasks = tuple(Task(key, "owner/repo", "abc", "task") for key in "AB")
        window = TaskMeasurement(1)
        ctx = runner.RunContext(
            AgentBenchConfig(),
            tmp_path,
            tmp_path / "requests.jsonl",
            tasks,
            preflight=Mock(capabilities={"docker_bridge_gateway": "127.0.0.1"}),
            measurement=window,
        )
        spawned, terminated, exit_process = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def wait():
            spawned.set()
            await exit_process.wait()

        process = Mock(wait=wait, terminate=terminated.set)
        cleanup = Mock()
        wait_for = AsyncMock(wraps=asyncio.wait_for)
        monkeypatch.setattr(asyncio, "wait_for", wait_for)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
        monkeypatch.setattr(terminalbench, "_harbor_command", lambda *_: ["harbor"])
        monkeypatch.setattr(terminalbench, "_cleanup_harbor_projects", cleanup)

        async def execute(task, position):
            if position == 0:
                await spawned.wait()
            else:
                await terminalbench._run_harbor(ctx, task, tmp_path, "http://127.0.0.1:8080", "refill")

        batch = asyncio.create_task(window.run(tasks, 2, execute))
        await asyncio.wait_for(terminated.wait(), 3)
        batch.cancel()
        await asyncio.sleep(0)
        batch.cancel()
        await asyncio.sleep(0)
        assert not batch.done()
        exit_process.set()
        with pytest.raises(asyncio.CancelledError):
            await batch
        wait_for.assert_any_await(ANY, 60)
        env = asyncio.create_subprocess_exec.call_args.kwargs["env"]
        assert env["AGENTBENCH_HARBOR_PROJECTS_DIR"] == str((tmp_path / "harbor-projects").resolve())
        cleanup.assert_called_once_with(tmp_path / "harbor-projects")

    asyncio.run(exercise())
