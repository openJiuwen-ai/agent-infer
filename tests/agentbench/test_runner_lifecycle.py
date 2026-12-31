# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import asyncio
import json
import logging
import runpy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agentinfer.agentbench.agents.contracts import AgentRunOutcome, AgentRunResult
from agentinfer.agentbench.benchkit.config import AgentBenchConfig
from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.runner import RunContext, _run_single_task, check_preflight
from agentinfer.agentbench.request_proxy import RequestProxyCloseResult
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def _context(tmp_path: Path, *, router: bool = False) -> RunContext:
    config = AgentBenchConfig.model_validate(
        {
            "experiment": {"result_dir": str(tmp_path)},
            "dataset": {"cache_dir": str(tmp_path / "cache")},
            "backend": {
                "base_url": "http://router:8400" if router else "http://vllm:8000",
            },
        }
    )
    return RunContext(config, tmp_path, tmp_path / "requests.jsonl", ())


def _task() -> Task:
    return Task("instance", "owner/repo", "abc", "fix it")


def _agent_result(session_id: str) -> AgentRunResult:
    return AgentRunResult(
        outcome=AgentRunOutcome.COMPLETED,
        termination_reason=None,
        session_id=session_id,
        instance_id="instance",
        agent_type="claude",
        profile_name="single",
        duration_seconds=1,
    )


class _Progress:
    def __init__(self, **kwargs) -> None:
        self.options = kwargs
        self.updates = []
        self.postfixes = []
        self.closed = False

    def update(self, value: int) -> None:
        self.updates.append(value)

    def set_postfix(self, **values: str) -> None:
        self.postfixes.append(values)

    def close(self) -> None:
        self.closed = True


def test_router_backend_skips_control_protocol_and_serializes_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.prepare_workspace", lambda *_args: None)
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.run_agent",
        lambda request: asyncio.sleep(0, result=_agent_result(request.session_id)),
    )

    context = _context(tmp_path, router=True)
    # A live trace may end midway through a UTF-8 character.
    context.trace_path.write_bytes(b'{"error":"\xe4')
    result = asyncio.run(_run_single_task(context, _task(), "http://proxy", tmp_path / "cache", 0))
    assert result.outcome == AgentRunOutcome.COMPLETED
    payload = (tmp_path / "tasks" / "instance" / "result.json").read_text(encoding="utf-8")
    assert "registration" not in payload
    assert "cleanup" not in payload


def _run_config(tmp_path: Path) -> AgentBenchConfig:
    return AgentBenchConfig.model_validate(
        {
            "experiment": {"result_dir": str(tmp_path / "run")},
            "dataset": {"cache_dir": str(tmp_path / "cache")},
            "backend": {"base_url": "http://router:8400", "metrics_url": "http://vllm:8000/metrics"},
        }
    )


def _patch_successful_run(monkeypatch: pytest.MonkeyPatch, *, flush_trace=None) -> None:
    from agentinfer.agentbench.benchkit.metrics.schema import EvidenceCapture

    async def vllm(_url):
        return EvidenceCapture("vllm", None, False, "unavailable", {})

    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.check_preflight", lambda _config, **_kwargs: asyncio.sleep(0)
    )
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.load_tasks", lambda *_args, **_kwargs: [])
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.capture_vllm_metrics", vllm)
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.create_request_proxy_lifecycle",
        lambda *_args, **_kwargs: SimpleNamespace(
            start=lambda: asyncio.sleep(0, result=SimpleNamespace(base_url="http://proxy")),
            wait_ready=lambda _timeout: asyncio.sleep(0),
            flush_trace=flush_trace or (lambda: asyncio.sleep(0)),
            close=lambda: asyncio.sleep(0, result=None),
        ),
    )

    async def run_tasks(context, *_args):
        context.trace_path.write_text("", encoding="utf-8")

    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner._run_tasks", run_tasks)
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.collect_environment",
        lambda: EvidenceCapture("environment", None, False, "unavailable", {}),
    )
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.collect_source_control",
        lambda _source_path: EvidenceCapture("source_control", None, False, "unavailable", {}),
    )
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.load_correctness_artifact",
        lambda path: EvidenceCapture("correctness", path, False, "missing", {}),
    )


def _manifest(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "run" / "manifest.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("limit", [None, 1])
def test_terminalbench_image_preparation_is_outside_metrics_timing_and_run_timeout(tmp_path, monkeypatch, limit):
    from agentinfer.agentbench.benchkit import runner, terminalbench_images
    from agentinfer.agentbench.benchkit.metrics.schema import EvidenceCapture

    _patch_successful_run(monkeypatch)
    config = _run_config(tmp_path)
    config.dataset.name = "terminalbench"
    config.experiment.run_timeout_seconds = 10
    config.experiment.measure_first_tasks = limit
    selected = (_task(),)
    monkeypatch.setattr(runner, "load_tasks", lambda *_args, **_kwargs: selected)
    clock = [1000.0]
    events = []
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])

    def images(tasks, report, *, with_correctness):
        assert tasks == selected
        assert with_correctness is False
        assert report == tmp_path / "run/evidence/terminalbench-images.json"
        events.append("images")
        clock[0] += 100  # Longer than the run timeout, but outside its budget.

    async def metrics(_url):
        events.append("metrics")
        return EvidenceCapture("vllm", None, False, "unavailable", {})

    async def tasks(context, *_args):
        events.append("tasks")
        context.trace_path.write_text("")
        if limit is None:
            clock[0] += 5
            return

        async def execute(_task, _position):
            clock[0] += 2

        clock[0] += 1  # Startup counts in wall time, outside the measured task.
        await context.measurement.run(context.tasks, 1, execute)
        snapshot = json.loads((context.output_dir / "summary.json").read_text())
        assert snapshot["run_wall_time_seconds"] == 3
        clock[0] += 2  # Cleanup counts only in the final summary.

    monkeypatch.setattr(terminalbench_images, "prepare_task_images", images)
    monkeypatch.setattr(runner, "capture_vllm_metrics", metrics)
    monkeypatch.setattr(runner, "_run_tasks", tasks)
    asyncio.run(runner.run_benchmark(config))

    assert events == ["images", "metrics", "tasks", "metrics"]
    summary = json.loads((tmp_path / "run/summary.json").read_text())
    timing = json.loads((tmp_path / "run/evidence/terminalbench-timing.json").read_text())
    assert summary["run_wall_time_seconds"] == 5
    assert timing["image_preparation_seconds"] == 100
    assert timing["invocation_wall_time_seconds"] == 105
    assert _manifest(tmp_path)["status"] == "completed"


def test_terminalbench_image_failure_finalizes_without_starting_model_collection(tmp_path, monkeypatch):
    from agentinfer.agentbench.benchkit import runner, terminalbench_images

    _patch_successful_run(monkeypatch)
    config = _run_config(tmp_path)
    config.dataset.name = "terminalbench"

    def images(*_args, **_kwargs):
        raise RuntimeError("image download failed")

    monkeypatch.setattr(terminalbench_images, "prepare_task_images", images)
    monkeypatch.setattr(runner, "capture_vllm_metrics", lambda *_: pytest.fail("Metrics sampled before images ready"))
    monkeypatch.setattr(runner, "create_request_proxy_lifecycle", lambda *_a, **_kw: pytest.fail("Proxy started"))
    with pytest.raises(RuntimeError, match="image download failed"):
        asyncio.run(runner.run_benchmark(config))
    manifest = _manifest(tmp_path)
    assert manifest["status"] == "failed"
    assert any(row["source"] == "terminalbench_images" and not row["available"] for row in manifest["evidence"])
    assert (tmp_path / "run/evidence/terminalbench-timing.json").is_file()


def test_swebench_does_not_prepare_terminalbench_images(tmp_path, monkeypatch):
    from agentinfer.agentbench.benchkit import runner, terminalbench_images

    _patch_successful_run(monkeypatch)
    monkeypatch.setattr(terminalbench_images, "prepare_task_images", lambda *_: pytest.fail("SWE prepared images"))
    asyncio.run(runner.run_benchmark(_run_config(tmp_path)))
    assert not (tmp_path / "run/evidence/terminalbench-timing.json").exists()


def test_run_writes_session_agent_csvs_as_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentinfer.agentbench.benchkit.runner import run_benchmark

    _patch_successful_run(monkeypatch)
    asyncio.run(run_benchmark(_run_config(tmp_path)))

    run_dir = tmp_path / "run"
    assert (run_dir / "sessions.csv").exists()
    assert (run_dir / "agents.csv").exists()
    assert (run_dir / "distribution_samples.csv").exists()
    manifest = _manifest(tmp_path)
    assert manifest["status"] == "completed"
    assert any(row["source"] == "sessions" and row["available"] for row in manifest["evidence"])
    assert any(row["source"] == "agents" and row["available"] for row in manifest["evidence"])
    assert any(row["source"] == "distribution_samples" and row["available"] for row in manifest["evidence"])


def test_session_analysis_failure_is_nonfatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentinfer.agentbench.benchkit.runner import run_benchmark

    _patch_successful_run(monkeypatch)
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.write_analysis_artifacts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("analysis exploded")),
    )

    asyncio.run(run_benchmark(_run_config(tmp_path)))

    manifest = _manifest(tmp_path)
    summary = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert any(
        row["source"] == "session_agent_analysis" and "analysis exploded" in row["reason"]
        for row in manifest["evidence"]
    )
    assert any("analysis exploded" in reason for reason in summary["source_health"]["reasons"])


def test_collector_failure_finalizes_manifest_and_reports_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentinfer.agentbench.benchkit.runner import run_benchmark

    _patch_successful_run(monkeypatch)
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.collect_environment",
        lambda: (_ for _ in ()).throw(RuntimeError("collector exploded")),
    )

    with pytest.raises(RuntimeError, match="collector exploded"):
        asyncio.run(run_benchmark(_run_config(tmp_path)))

    manifest = _manifest(tmp_path)
    assert manifest["status"] == "failed"
    assert any("collector exploded" in (row["reason"] or "") for row in manifest["evidence"])


def test_request_fact_parser_failure_preserves_original_run_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentinfer.agentbench.benchkit.runner import run_benchmark

    _patch_successful_run(monkeypatch)

    async def fail_run(*_args):
        raise ValueError("original run failure")

    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner._run_tasks", fail_run)
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.load_request_facts",
        lambda _path: (_ for _ in ()).throw(RuntimeError("facts exploded")),
    )

    with pytest.raises(ValueError, match="original run failure") as caught:
        asyncio.run(run_benchmark(_run_config(tmp_path)))

    assert any("facts exploded" in note for note in caught.value.__notes__)
    assert _manifest(tmp_path)["status"] == "failed"


def test_summary_artifact_write_failure_still_finalizes_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentinfer.agentbench.benchkit.runner import run_benchmark

    _patch_successful_run(monkeypatch)
    from agentinfer.agentbench.benchkit.artifacts import finalizer

    real_write = finalizer.atomic_write_json

    def fail_summary(path, value):
        if path.name == "summary.json":
            raise OSError("summary write exploded")
        real_write(path, value)

    monkeypatch.setattr(finalizer, "atomic_write_json", fail_summary)

    with pytest.raises(RuntimeError, match="summary write exploded"):
        asyncio.run(run_benchmark(_run_config(tmp_path)))
    manifest = _manifest(tmp_path)
    assert manifest["status"] == "failed"
    assert any("summary write exploded" in (row["reason"] or "") for row in manifest["evidence"])


def test_preflight_requires_tmux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentinfer.agentbench.agents.preflight.shutil.which", lambda _name: None)

    with pytest.raises(RuntimeError, match="tmux executable is not available: tmux"):
        asyncio.run(check_preflight(_run_config(tmp_path)))


def test_preflight_requires_agent_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agentinfer.agentbench.agents.preflight.shutil.which",
        lambda name: "/usr/bin/tmux" if name == "tmux" else None,
    )
    monkeypatch.setattr(
        "agentinfer.agentbench.agents.preflight.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0),
    )

    with pytest.raises(RuntimeError, match="Agent executable is not available: claude"):
        asyncio.run(check_preflight(_run_config(tmp_path)))


def test_preflight_rejects_broken_agent_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agentinfer.agentbench.agents.preflight.shutil.which",
        lambda name: f"/usr/bin/{name}",
    )
    results = iter(
        (
            SimpleNamespace(returncode=0),
            SimpleNamespace(returncode=1, stderr=b"unknown option --version", stdout=b""),
        )
    )
    monkeypatch.setattr(
        "agentinfer.agentbench.agents.preflight.subprocess.run",
        lambda *_args, **_kwargs: next(results),
    )

    with pytest.raises(
        RuntimeError,
        match="Agent executable preflight check failed: claude --version\nunknown option --version",
    ):
        asyncio.run(check_preflight(_run_config(tmp_path)))


def test_jiuwenswarm_preflight_does_not_require_tmux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = AgentBenchConfig.model_validate(
        {
            **_run_config(tmp_path).model_dump(mode="python"),
            "agent": {
                "type": "jiuwenswarm",
                "profile": "code.normal",
                "executable": "jiuwenswarm",
            },
            "backend": {
                **_run_config(tmp_path).backend.model_dump(mode="python"),
                "endpoint": "/v1/chat/completions",
            },
        }
    )
    calls = []
    urls = []

    def which(name: str):
        assert name != "tmux"
        return f"/usr/bin/{name}"

    def run(command, **_kwargs):
        calls.append(command)
        output = (
            b"usage: jiuwenswarm {chat}\n"
            if command[-1] == "--help" and "chat" not in command
            else b"--jsonl --mode --session --cwd --project-dir --gateway-url --timeout\n"
        )
        return SimpleNamespace(returncode=0, stdout=output, stderr=b"")

    class Response:
        status_code = 200

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, url):
            urls.append(url)
            return Response()

    monkeypatch.setattr("agentinfer.agentbench.agents.preflight.shutil.which", which)
    monkeypatch.setattr("agentinfer.agentbench.agents.preflight.subprocess.run", run)
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.httpx.AsyncClient", lambda **_kwargs: Client())

    asyncio.run(check_preflight(config))

    assert calls == [
        ["/usr/bin/jiuwenswarm", "--help"],
        ["/usr/bin/jiuwenswarm", "chat", "--help"],
    ]
    assert urls == ["http://router:8400/v1/models"]


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (None, "is unset or empty"),
        ("  ", "is unset or empty"),
        ("fixture\ninvalid", "contains invalid header characters"),
    ],
)
def test_backend_preflight_reports_invalid_key_without_exposing_it(tmp_path, monkeypatch, value, message):
    config = _run_config(tmp_path)
    env_name = "AGENTBENCH_TEST_BACKEND_KEY"
    config.backend.api_key_env = env_name
    if value is None:
        monkeypatch.delenv(env_name, raising=False)
    else:
        monkeypatch.setenv(env_name, value)

    with pytest.raises(RuntimeError, match=f"{env_name!r} {message}") as caught:
        asyncio.run(check_preflight(config))
    assert "fixture" not in str(caught.value)


def test_run_uses_configured_key_for_preflight_and_proxy(tmp_path, monkeypatch):
    from agentinfer.agentbench.benchkit import runner

    _patch_successful_run(monkeypatch)
    config = _run_config(tmp_path)
    env_name = "AGENTBENCH_TEST_BACKEND_KEY"
    api_key = "configured-upstream-key"
    config.backend.api_key_env = env_name
    monkeypatch.setenv(env_name, api_key)
    monkeypatch.setattr(runner, "check_preflight", check_preflight)
    monkeypatch.setattr(runner, "check_agent_preflight", lambda *_args: asyncio.sleep(0))
    seen = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        runner.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(respond), **kwargs),
    )
    create_proxy = runner.create_request_proxy_lifecycle

    def proxy(*args, upstream_api_key):
        seen.append(upstream_api_key)
        return create_proxy(*args)

    monkeypatch.setattr(runner, "create_request_proxy_lifecycle", proxy)

    output = asyncio.run(runner.run_benchmark(config))

    assert seen == [f"Bearer {api_key}", api_key]
    for name in ("manifest.json", "summary.json", "requests.jsonl"):
        assert api_key not in (output / name).read_text()


@pytest.mark.parametrize("failure", ["timeout", "connection", "status"])
def test_backend_preflight_preserves_failure_details(tmp_path, monkeypatch, failure):
    from agentinfer.agentbench.benchkit import runner

    async def ready(*args):
        return None

    def respond(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("", request=request)
        if failure == "connection":
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(503)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(runner, "check_agent_preflight", ready)
    monkeypatch.setattr(
        runner.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(respond), **kwargs),
    )
    config = _run_config(tmp_path)
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(runner.run_benchmark(config))

    manifest = json.loads((config.experiment.result_dir / "manifest.json").read_text())
    capture = next(item for item in manifest["evidence"] if item["source"] == "claude_runtime")
    assert manifest["status"] == "failed"
    assert capture["reason"] == str(caught.value)
    assert "GET http://router:8400/v1/models" in capture["reason"]
    assert {"timeout": "ReadTimeout", "connection": "ConnectError", "status": "HTTP 503"}[failure] in capture["reason"]
    if failure == "timeout":
        assert "timeout=10s" in capture["reason"]


def test_preflight_failure_skips_remote_finalizers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentinfer.agentbench.benchkit import runner

    async def fail(_config, **_kwargs):
        raise RuntimeError("preflight failed")

    async def forbidden(_url):
        raise AssertionError("remote finalizer must not run")

    monkeypatch.setattr(runner, "check_preflight", fail)
    monkeypatch.setattr(runner, "capture_vllm_metrics", forbidden)

    config = _run_config(tmp_path)
    with pytest.raises(RuntimeError, match="preflight failed"):
        asyncio.run(runner.run_benchmark(config))
    manifest = json.loads((config.experiment.result_dir / "manifest.json").read_text())
    capture = next(item for item in manifest["evidence"] if item["source"] == "claude_runtime")
    assert capture["reason"] == "preflight failed"
    assert not capture["available"]


def test_run_timeout_covers_setup_and_still_finalizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentinfer.agentbench.benchkit.runner import run_benchmark

    _patch_successful_run(monkeypatch)

    async def blocked_preflight(_config, **_kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.check_preflight", blocked_preflight)
    config = _run_config(tmp_path)
    config.experiment.run_timeout_seconds = 1

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(run_benchmark(config))

    assert _manifest(tmp_path)["status"] == "failed"


def test_run_timeout_includes_cancelled_task_in_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentinfer.agentbench.benchkit import runner

    run_tasks = runner._run_tasks
    _patch_successful_run(monkeypatch)
    monkeypatch.setattr(runner, "_run_tasks", run_tasks)
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.load_tasks", lambda *_args, **_kwargs: [_task()])
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.ensure_repo_cache", lambda *_args: None)
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.prepare_workspace", lambda *_args: None)

    async def blocked_agent(_request):
        await asyncio.Event().wait()

    monkeypatch.setattr(runner, "run_agent", blocked_agent)
    config = _run_config(tmp_path)
    config.experiment.run_timeout_seconds = 1

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(runner.run_benchmark(config))

    summary = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
    result = json.loads((tmp_path / "run" / "tasks" / "instance" / "result.json").read_text(encoding="utf-8"))
    assert summary["tasks"]["failed"] == 1
    assert result["termination_reason"] == "cancelled"


def test_run_tasks_reports_progress_and_closes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentinfer.agentbench.benchkit import runner

    task = _task()
    context = _context(tmp_path, router=False)
    context = RunContext(context.config, context.output_dir, context.trace_path, (task,))
    progress = _Progress(total=0)
    monkeypatch.setattr(runner, "tqdm", lambda **_kwargs: progress)
    monkeypatch.setattr(runner, "ensure_repo_cache", lambda *_args: None)
    monkeypatch.setattr(runner, "_run_single_task", lambda *_args: asyncio.sleep(0))

    asyncio.run(runner._run_tasks(context, "http://proxy", []))

    assert progress.updates == [1]
    assert progress.postfixes == [{"last": "instance"}]
    assert progress.closed is True


def test_run_tasks_closes_progress_after_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentinfer.agentbench.benchkit import runner

    task = _task()
    context = _context(tmp_path, router=False)
    context = RunContext(context.config, context.output_dir, context.trace_path, (task,))
    progress = _Progress(total=0)
    monkeypatch.setattr(runner, "tqdm", lambda **_kwargs: progress)
    monkeypatch.setattr(runner, "ensure_repo_cache", lambda *_args: None)

    async def fail(*_args):
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "_run_single_task", fail)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(runner._run_tasks(context, "http://proxy", []))

    assert progress.updates == [1]
    assert progress.closed is True


def test_repository_and_workspace_preparation_use_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentinfer.agentbench.benchkit import runner

    task = _task()
    context = _context(tmp_path, router=False)
    context = RunContext(context.config, context.output_dir, context.trace_path, (task,))
    calls = []

    async def to_thread(function, *args):
        calls.append(function)
        return function(*args)

    monkeypatch.setattr(runner.asyncio, "to_thread", to_thread)
    monkeypatch.setattr(runner, "ensure_repo_cache", lambda *_args: None)
    monkeypatch.setattr(runner, "prepare_workspace", lambda *_args: None)
    monkeypatch.setattr(
        runner,
        "run_agent",
        lambda request: asyncio.sleep(0, result=_agent_result(request.session_id)),
    )
    results = []

    asyncio.run(runner._run_tasks(context, "http://proxy", results))

    assert calls == [runner.ensure_repo_cache, runner.prepare_workspace]
    assert len(results) == 1


def test_run_artifacts_index_raw_evidence_without_embedding_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentinfer.agentbench.benchkit import runner
    from agentinfer.agentbench.benchkit.metrics.schema import EvidenceCapture

    _patch_successful_run(monkeypatch)
    samples = iter(("prometheus-start-payload", "prometheus-end-payload"))
    metrics_urls = []
    proxy_args = []

    async def vllm(url):
        metrics_urls.append(url)
        return EvidenceCapture("vllm", None, True, None, {"text": next(samples)})

    monkeypatch.setattr(runner, "capture_vllm_metrics", vllm)
    monkeypatch.setattr(
        runner,
        "create_request_proxy_lifecycle",
        lambda *args, **_kwargs: (
            proxy_args.append(args)
            or SimpleNamespace(
                start=lambda: asyncio.sleep(0, result=SimpleNamespace(base_url="http://proxy")),
                wait_ready=lambda _timeout: asyncio.sleep(0),
                close=lambda: asyncio.sleep(0, result=None),
            )
        ),
    )
    monkeypatch.setattr(
        runner,
        "collect_environment",
        lambda: EvidenceCapture("environment", None, True, None, {"hostname": "raw-host"}),
    )
    monkeypatch.setattr(
        runner,
        "collect_source_control",
        lambda _path: EvidenceCapture("source_control", None, True, None, {"commit": "raw-commit"}),
    )

    config = _run_config(tmp_path)
    asyncio.run(runner.run_benchmark(config, cli_metadata={"entrypoint": "test"}))

    run_dir = tmp_path / "run"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    serialized = json.dumps({"manifest": manifest, "summary": summary})

    assert (run_dir / "evidence" / "vllm_metrics_start.prom").read_text() == "prometheus-start-payload"
    assert (run_dir / "evidence" / "vllm_metrics_end.prom").read_text() == "prometheus-end-payload"
    assert json.loads((run_dir / "evidence" / "environment.json").read_text()) == {"hostname": "raw-host"}
    assert json.loads((run_dir / "evidence" / "source_control.json").read_text()) == {"commit": "raw-commit"}
    assert "prometheus-start-payload" not in serialized
    assert "prometheus-end-payload" not in serialized
    assert "raw-host" not in serialized
    assert "raw-commit" not in serialized
    assert all(row["metadata"] == {} for row in manifest["evidence"])
    assert all(row["metadata"] == {} for rows in summary["source_health"]["sources"].values() for row in rows)
    assert summary["cli"] == {"entrypoint": "test"}
    assert summary["router"] == {
        "applicable": False,
        "events": {},
        "prediction": {},
    }
    assert metrics_urls == ["http://vllm:8000/metrics", "http://vllm:8000/metrics"]
    assert proxy_args[0][1] == "http://router:8400"


def test_non_graceful_proxy_close_fails_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_successful_run(monkeypatch)
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.create_request_proxy_lifecycle",
        lambda *_args, **_kwargs: SimpleNamespace(
            start=lambda: asyncio.sleep(0, result=SimpleNamespace(base_url="http://proxy")),
            wait_ready=lambda _timeout: asyncio.sleep(0),
            close=lambda: asyncio.sleep(
                0,
                result=RequestProxyCloseResult(None, None, False, "forced termination"),
            ),
        ),
    )

    from agentinfer.agentbench.benchkit.runner import run_benchmark

    with pytest.raises(RuntimeError, match="forced termination"):
        asyncio.run(run_benchmark(_run_config(tmp_path)))

    assert _manifest(tmp_path)["status"] == "failed"


@pytest.mark.parametrize("dataset", ["swebench_verified", "terminalbench"])
def test_measured_run_keeps_refilling_and_excludes_filler_facts(tmp_path, monkeypatch, dataset):
    from dataclasses import asdict, replace

    from agentinfer.agentbench.agents.contracts import TerminationReason
    from agentinfer.agentbench.benchkit import runner, terminalbench, terminalbench_images
    from agentinfer.agentbench.benchkit.common import utc_now
    from agentinfer.agentbench.benchkit.compare import load_summary
    from agentinfer.agentbench.request_proxy import RequestFact

    config = _run_config(tmp_path)
    config.dataset.name = dataset
    config.experiment.max_concurrency = 2
    config.experiment.measure_first_tasks = 2
    real_run_tasks = runner._run_tasks
    _patch_successful_run(monkeypatch)
    monkeypatch.setattr(runner, "_run_tasks", real_run_tasks)
    monkeypatch.setattr(
        runner, "load_tasks", lambda *_args, **_kwargs: [replace(_task(), instance_id=name) for name in "ABCDE"]
    )
    monkeypatch.setattr(runner, "ensure_repo_cache", lambda *_: None)
    monkeypatch.setattr(runner, "prepare_workspace", lambda *_: None)
    monkeypatch.setattr(terminalbench_images, "prepare_task_images", lambda *_, **__: None)
    from agentinfer.agentbench.benchkit.collectors.correctness import load_correctness_artifact

    monkeypatch.setattr(runner, "load_correctness_artifact", load_correctness_artifact)
    output = config.experiment.result_dir
    filler_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    sample_sessions = {}

    async def execute(task, session):
        sample_sessions[task.instance_id] = session
        now = utc_now().isoformat()
        tokens = 3 if task.instance_id in ("A", "B") else 100
        fact = RequestFact(
            "1",
            output.name,
            task.instance_id,
            session,
            "actor",
            "main",
            now,
            now,
            "success",
            200,
            0.5,
            0.1,
            tokens,
            tokens,
            None,
            None,
            "model",
            None,
        )
        with (output / "requests.jsonl").open("a") as stream:
            print(json.dumps(asdict(fact)), file=stream)
            if task.instance_id == "A":
                # Already on disk at snapshot time, but timestamped beyond the cutoff.
                future = replace(fact, request_id="future", finished_at="2099-01-01T00:00:00+00:00")
                print(json.dumps(asdict(future)), file=stream)
        if task.instance_id == "A":
            await asyncio.wait_for(filler_started.wait(), timeout=5)
        elif task.instance_id == "D":
            filler_started.set()
            try:
                await asyncio.Future()
            finally:
                await release_cleanup.wait()
                late_fact = replace(
                    fact, request_id="late", session_id=sample_sessions["A"], finished_at=utc_now().isoformat()
                )
                with (output / "requests.jsonl").open("a") as stream:
                    print(json.dumps(asdict(late_fact)), file=stream)
        return task.instance_id == "B"

    async def agent(request):
        timed_out = await execute(request.task, request.session_id)
        return replace(
            _agent_result(request.session_id),
            instance_id=request.task.instance_id,
            outcome=AgentRunOutcome.FAILED if timed_out else AgentRunOutcome.COMPLETED,
            termination_reason=TerminationReason.TIMEOUT if timed_out else None,
        )

    async def harbor(_context, task, _directory, _url, session):
        timed_out = await execute(task, session)
        return 0, {
            "exception_info": {"exception_type": "AgentTimeoutError"} if timed_out else None,
            "verifier_result": {"rewards": {"reward": 1}},
        }

    monkeypatch.setattr(runner, "run_agent", agent)
    monkeypatch.setattr(terminalbench, "_run_harbor", harbor)

    async def read_during_cleanup():
        running = asyncio.create_task(runner.run_benchmark(config, with_correctness=dataset == "terminalbench"))

        async def wait_for_summary():
            while not (output / "summary.json").exists():
                if running.done():
                    await running
                    pytest.fail("run finished before publishing a cutoff summary")
                await asyncio.sleep(0.005)

        try:
            await asyncio.wait_for(wait_for_summary(), 5)
            assert not running.done()
            assert _manifest(tmp_path)["status"] == "running"
            early = json.loads((output / "summary.json").read_text())
            assert early["lifecycle"]["status"] == "finalizing"
        finally:
            release_cleanup.set()
            await running
        return early

    early = asyncio.run(read_during_cleanup())
    summary = load_summary(output)
    for key in (
        "tasks",
        "requests",
        "measurement",
        "vllm",
        "request_throughput_per_second",
        "input_token_throughput_per_second",
        "output_token_throughput_per_second",
    ):
        assert early[key] == summary[key]
    assert summary["lifecycle"]["status"] == "completed"
    assert (summary["tasks"]["completed"], summary["tasks"]["failed"]) == (1, 1)
    assert summary["requests"]["requests"] == 2
    assert (summary["requests"]["input_tokens"], summary["requests"]["output_tokens"]) == (6, 6)
    window = summary["measurement"]
    assert summary["input_token_throughput_per_second"] == pytest.approx(6 / window["duration_seconds"])
    assert summary["vllm"]["reason"] == "instance_metrics_include_unmeasured_tasks"
    index = json.loads((output / "task_index.json").read_text())["tasks"]
    assert [(r["instance_id"], r["start_order"], r["measured"]) for r in index] == [
        ("A", 1, True),
        ("B", 2, True),
        ("C", 3, False),
        ("D", 4, False),
    ]
    assert window["started_at"] == index[0]["admitted_at"]
    assert window["cutoff_at"] == index[0]["ended_at"] < index[3]["ended_at"]
    assert index[1]["termination_reason"] == "timeout"
    assert index[3]["termination_reason"] == "cancelled"
    assert len((output / "requests.jsonl").read_text().splitlines()) == 6
    if dataset == "terminalbench":
        correctness = json.loads((output / "correctness.json").read_text())
        assert correctness["task_ids"] == ["A", "B"]
        assert summary["correctness"]["metadata"]["planned_trials"] == 2

    skill = Path(__file__).resolve().parents[2] / "skills/agentbench-investigate-regression"
    load_run = runpy.run_path(str(skill / "analyze_benchmark_regression.py"))["load_run"]
    run = load_run(output)
    for key in ("sessions", "task_index", "task_results"):
        assert set(run[key]) == {"A", "B"}
    summary_path = output / "summary.json"
    saved = json.loads(summary_path.read_text())
    for field, value in (("first_tasks", 3), ("duration_seconds", None)):
        invalid = {**saved, "measurement": {**saved["measurement"], field: value}}
        summary_path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="Incomplete measurement window"):
            load_run(output)


def test_cutoff_includes_refill_warnings_once(tmp_path, monkeypatch):
    from dataclasses import replace

    from agentinfer.agentbench.benchkit import runner

    _patch_successful_run(monkeypatch)
    config = _run_config(tmp_path)
    config.experiment.measure_first_tasks = 1
    tasks = [_task(), replace(_task(), instance_id="extra")]
    monkeypatch.setattr(runner, "load_tasks", lambda *args, **kwargs: tasks)
    path = config.experiment.result_dir / "summary.json"
    warning = "Refill extra: RuntimeError: startup failed"

    async def run_tasks(context, _url, results, _owner):
        context.trace_path.touch()
        refill = asyncio.Event()

        async def execute(_task, position):
            if position:
                refill.set()
                raise RuntimeError("startup failed")
            await refill.wait()
            results.append(_agent_result("session"))

        await context.measurement.run(context.tasks, 2, execute)
        early = json.loads(path.read_text())
        assert early["lifecycle"]["status"] == "finalizing"
        assert early["source_health"]["reasons"].count(warning) == 1

    monkeypatch.setattr(runner, "_run_tasks", run_tasks)
    asyncio.run(runner.run_benchmark(config))
    final = json.loads(path.read_text())
    assert final["lifecycle"]["status"] == "completed"
    assert final["source_health"]["reasons"].count(warning) == 1
    assert sum(item["reason"] == warning for item in _manifest(tmp_path)["evidence"]) == 1


@pytest.mark.parametrize("flush_error", [False, True])
def test_cutoff_without_refills_and_trace_flush_failure(tmp_path, monkeypatch, flush_error):
    from unittest.mock import AsyncMock

    from agentinfer.agentbench.benchkit import runner
    from agentinfer.agentbench.benchkit.metrics.schema import EvidenceCapture

    flush = AsyncMock(side_effect=RuntimeError("trace flush failed") if flush_error else None)
    _patch_successful_run(monkeypatch, flush_trace=flush)
    config = _run_config(tmp_path)
    config.experiment.measure_first_tasks = 1
    monkeypatch.setattr(runner, "load_tasks", lambda *_args, **_kwargs: [_task()])
    snapshots = AsyncMock(return_value=EvidenceCapture("vllm", None, False, "test_end_capture", {}))
    monkeypatch.setattr(runner, "capture_vllm_metrics", snapshots)

    async def run_tasks(context, _url, results, _owner):
        context.trace_path.touch()

        async def execute(_task, _position):
            results.append(_agent_result("session"))

        await context.measurement.run(context.tasks, 1, execute)

    monkeypatch.setattr(runner, "_run_tasks", run_tasks)
    asyncio.run(runner.run_benchmark(config))
    flush.assert_awaited_once()
    assert snapshots.await_count == 2
    summary = json.loads((config.experiment.result_dir / "summary.json").read_text())
    assert summary["tasks"]["completed"] == 1
    assert summary["lifecycle"]["status"] == "completed"
    assert any("trace flush failed" in reason for reason in summary["source_health"]["reasons"]) == flush_error
    assert "test_end_capture" in summary["vllm"]["reason"]


def test_measure_first_rejects_insufficient_candidates_before_dispatch(tmp_path, monkeypatch):
    from agentinfer.agentbench.benchkit import runner

    _patch_successful_run(monkeypatch)
    config = _run_config(tmp_path)
    config.experiment.measure_first_tasks = 1
    with pytest.raises(ValueError, match="exceeds the 0 selected tasks"):
        asyncio.run(runner.run_benchmark(config))
    assert _manifest(tmp_path)["status"] == "failed"


@pytest.mark.parametrize("limit, candidates, concurrency", [(1, 3, 3), (3, 3, 2)])
def test_measurement_allows_more_slots_than_samples_or_an_exhausted_pool(limit, candidates, concurrency):
    from dataclasses import replace

    from agentinfer.agentbench.benchkit.measurement import TaskMeasurement

    window = TaskMeasurement(limit)
    tasks = [replace(_task(), instance_id=str(index)) for index in range(candidates)]
    batch_started = asyncio.Event()

    async def execute(_task, position):
        if position == concurrency - 1:
            batch_started.set()
        await batch_started.wait()
        if position >= limit:
            await asyncio.Future()

    asyncio.run(asyncio.wait_for(window.run(tasks, concurrency, execute), 5))
    assert len(window.admissions) == candidates
    assert sum(entry.measured for entry in window.admissions.values()) == limit
    assert window.duration_seconds > 0


def test_measurement_drains_active_tasks_after_external_timeout():
    from dataclasses import replace

    from agentinfer.agentbench.benchkit.measurement import TaskMeasurement

    window = TaskMeasurement(2)
    tasks = [replace(_task(), instance_id=str(index)) for index in range(4)]
    cleaned = []

    async def execute(task, _position):
        try:
            await asyncio.Future()
        finally:
            cleaned.append(task.instance_id)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(asyncio.wait_for(window.run(tasks, 2, execute), 0.02))
    assert sorted(cleaned) == ["0", "1"]
    assert window.cutoff_at is None and window.duration_seconds is None


def test_cutoff_can_terminate_workspace_when_default_executor_is_full():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    from agentinfer.agentbench.benchkit.measurement import TaskMeasurement

    async def exercise():
        loop = asyncio.get_running_loop()
        setup_started = asyncio.Event()
        stop = threading.Event()
        terminated = []

        def prepare():
            loop.call_soon_threadsafe(setup_started.set)
            terminated.append(stop.wait(timeout=3))

        async def execute(_task, position):
            if position == 0:
                await setup_started.wait()
            else:
                await asyncio.to_thread(prepare)

        tasks = [_task(), replace(_task(), instance_id="refill")]
        with ThreadPoolExecutor(max_workers=1) as workers:
            loop.set_default_executor(workers)
            await TaskMeasurement(1).run(tasks, 2, execute, stop.set)
        assert terminated == [True]

    asyncio.run(exercise())


def test_measurement_duration_starts_at_first_admission(monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock

    from agentinfer.agentbench.benchkit import measurement

    window = measurement.TaskMeasurement(2)
    clock = Mock(side_effect=[100.0, 102.5])
    monkeypatch.setattr(measurement, "time", SimpleNamespace(monotonic=clock))
    tasks = [_task(), replace(_task(), instance_id="second")]
    asyncio.run(window.run(tasks, 1, lambda *_: asyncio.sleep(0)))
    assert window.started_at == window.admissions[tasks[0].instance_id].admitted_at
    assert window.cutoff_at == window.admissions["second"].ended_at
    assert window.duration_seconds == 2.5


@pytest.mark.parametrize("teardown", [False, True])
def test_refill_exception_preserves_the_measured_window(teardown, caplog):
    from dataclasses import replace

    from agentinfer.agentbench.benchkit.measurement import TaskMeasurement

    async def run():
        refill = asyncio.Event()
        window = TaskMeasurement(1)

        async def execute(task, position):
            if position == 0:
                await refill.wait()
                return
            refill.set()
            if teardown:
                try:
                    await asyncio.Future()
                finally:
                    raise RuntimeError("cleanup failed")
            raise RuntimeError("startup failed")

        await window.run([_task(), replace(_task(), instance_id="extra")], 2, execute)
        assert window.cutoff_at and window.admissions["extra"].ended_at
        message = "cleanup failed" if teardown else "startup failed"
        assert window.warnings == [f"Refill extra: RuntimeError: {message}"]
        assert (
            caplog.record_tuples.count(
                ("agentinfer.agentbench.benchkit.measurement", logging.WARNING, window.warnings[0])
            )
            == 1
        )

    asyncio.run(run())


def test_measured_exception_leaves_throughput_unavailable(tmp_path, monkeypatch):
    from agentinfer.agentbench.benchkit import runner

    _patch_successful_run(monkeypatch)
    config = _run_config(tmp_path)
    config.experiment.measure_first_tasks = 1
    monkeypatch.setattr(runner, "load_tasks", lambda *_args, **_kwargs: [_task()])

    async def run_tasks(context, *_args):
        context.trace_path.touch()

        async def execute(*_args):
            raise RuntimeError("measured startup failed")

        await context.measurement.run(context.tasks, 1, execute)

    monkeypatch.setattr(runner, "_run_tasks", run_tasks)
    with pytest.raises(RuntimeError, match="measured startup failed"):
        asyncio.run(runner.run_benchmark(config))
    summary = json.loads((config.experiment.result_dir / "summary.json").read_text())
    assert summary["lifecycle"]["status"] == "failed"
    assert summary["measurement"]["cutoff_at"] is None
    assert any("window did not close" in reason for reason in summary["source_health"]["reasons"])
    for metric in ("request", "input_token", "output_token"):
        assert summary[f"{metric}_throughput_per_second"] is None
