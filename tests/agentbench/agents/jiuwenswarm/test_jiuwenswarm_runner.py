# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import asyncio
import json
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from agentinfer.agentbench.agents.contracts import AgentRunOutcome, AgentRunRequest, TerminationReason
from agentinfer.agentbench.agents.jiuwenswarm.runner import _JsonlStatusTracker
from agentinfer.agentbench.benchkit.benchmark import Task
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def _event(event: str, payload: dict) -> bytes:
    return (json.dumps({"type": "event", "event": event, "payload": payload}) + "\n").encode()


def _classify_jsonl(stdout: bytes, return_code: int) -> TerminationReason | None:
    tracker = _JsonlStatusTracker()
    tracker.feed(stdout)
    tracker.finish()
    return tracker.classify(return_code)


def test_terminal_jsonl_with_zero_exit_completes() -> None:
    stdout = _event("chat.delta", {"content": "x"}) + _event(
        "chat.final",
        {"event_type": "chat.final", "content": "done"},
    )

    assert _classify_jsonl(stdout, 0) is None
    # Terminal JSONL status takes precedence over non-zero exit code.
    # If CLI sent chat.final, the task completed even if the process was killed afterward.
    assert _classify_jsonl(stdout, 1) is None


def test_control_chat_final_is_not_terminal() -> None:
    stdout = _event("chat.final", {"event_type": "chat.llm_usage"})

    assert _classify_jsonl(stdout, 0) is TerminationReason.INTERRUPTED


def test_team_waits_for_round_end_after_leader_and_member_replies():
    tracker = _JsonlStatusTracker(is_team=True)
    tracker.feed(_event("chat.final", {"event_type": "chat.final", "content": "leader reply"}))
    tracker.feed(_event("chat.final", {"event_type": "team.runtime_ready"}))
    assert tracker.classify(0) is TerminationReason.INTERRUPTED
    tracker.feed(_event("chat.final", {"event_type": "chat.final", "content": "member reply"}))
    assert tracker.classify(0) is TerminationReason.INTERRUPTED
    tracker.feed(_event("chat.processing_status", {"is_processing": False, "is_complete": True}))
    assert tracker.classify(0) is None


@pytest.mark.parametrize(
    "event,payload,reason",
    [
        ("chat.final", {"event_type": "team.error"}, TerminationReason.INTERRUPTED),
        ("chat.error", {"error": "failure"}, TerminationReason.INTERRUPTED),
        (
            "chat.ask_user_question",
            {"source": "confirm_interrupt", "role": "leader"},
            TerminationReason.CONFIRMATION_HANG,
        ),
        ("plan.approval_required", {}, TerminationReason.CONFIRMATION_HANG),
    ],
)
def test_team_errors_are_not_overridden_by_round_end(event, payload, reason):
    tracker = _JsonlStatusTracker(is_team=True)
    tracker.feed(_event(event, payload))
    tracker.feed(_event("chat.processing_status", {"is_processing": False}))
    assert tracker.classify(0) is reason


def test_interactive_and_malformed_jsonl_fail_closed() -> None:
    assert (
        _classify_jsonl(_event("chat.ask_user_question", {"questions": []}), 0) is TerminationReason.CONFIRMATION_HANG
    )
    assert _classify_jsonl(b"not-json\n", 0) is TerminationReason.HARNESS_ERROR


def _request(tmp_path: Path) -> AgentRunRequest:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return AgentRunRequest(
        agent_type="jiuwenswarm",
        task=Task("instance", "owner/repo", "abc", "fix"),
        profile_name="code.normal",
        executable=Path("jiuwenswarm"),
        model="model",
        api_base_url="http://proxy",
        workspace=workspace,
        artifact_dir=tmp_path / "artifacts",
        session_id="root-session",
        timeout_seconds=10,
        patch_flush_seconds=0,
        prompt_delivery_timeout_seconds=2,
        tmux_startup_seconds=0,
        terminal_capture_interval_seconds=1,
    )


@pytest.mark.parametrize("cancelled", [False, True])
def test_startup_reason_survives_worker_cleanup_error(tmp_path, monkeypatch, caplog, cancelled, request):
    from agentinfer.agentbench.agents.jiuwenswarm import runner

    started = asyncio.Event()

    async def fail_initialize(self):
        request.addfinalizer(self._release_port_leases)
        started.set()
        if cancelled:
            await asyncio.Event().wait()
        raise asyncio.TimeoutError

    async def fail_cleanup(self):
        raise RuntimeError("worker cleanup failed")

    monkeypatch.setattr(runner.JiuwenInstance, "_initialize", fail_initialize)
    monkeypatch.setattr(runner.JiuwenInstance, "_stop_runtime_worker", fail_cleanup)
    monkeypatch.setattr(runner, "export_patch", lambda _: "")

    async def scenario():
        run = asyncio.create_task(runner.run_jiuwenswarm(_request(tmp_path)))
        await started.wait()
        if cancelled:
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        else:
            result = await run
            assert result.termination_reason is TerminationReason.AGENT_STARTUP_TIMEOUT

    asyncio.run(scenario())
    assert "Failed to clean up a JiuwenSwarm startup" in caplog.text


@pytest.mark.parametrize(
    "patch", ["diff --git a/a b/a\n+中文\n", "", None], ids=["changed", "no_changes", "export_error"]
)
@pytest.mark.parametrize("profile_name", ["agent.code.normal", "team.code.normal"])
def test_runner_passes_prompt_on_stdin_and_exports_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patch: str | None,
    profile_name: str,
) -> None:
    from agentinfer.agentbench.agents.jiuwenswarm import runner

    state = {}

    class Instance:
        gateway_url = "ws://127.0.0.1:21003/tui"
        environment = {"ENV": "value"}

        def __init__(self, **kwargs):
            state["instance_kwargs"] = kwargs
            self.workspace = kwargs["workspace"]

        async def start(self):
            state["started"] = True
            (self.workspace / ".gitignore").write_bytes(b"# JiuwenSwarm runtime file operation logs\n.agent_history/\n")
            (self.workspace / ".agent_history").mkdir()
            (self.workspace / "prompt_attachment").mkdir()
            (self.workspace / "prompt_attachment" / "README.md").write_text("runtime", encoding="utf-8")

        async def stop(self):
            state["stopped"] = True

        async def interrupt(self):
            raise AssertionError("normal completion must not interrupt")

    class Process:
        returncode = 0

    async def create_process(*command, **kwargs):
        state["command"] = command
        state["process_kwargs"] = kwargs
        return Process()

    async def communicate(_process, prompt: bytes, _deadline: float, _prompt_timeout: float, **kwargs):
        assert kwargs["is_team"] is (profile_name == "team.code.normal")
        state["prompt"] = prompt
        return (
            _event("chat.final", {"event_type": "chat.final", "content": "done"}),
            b"diagnostic",
            False,
            None,
        )

    monkeypatch.setattr(runner, "JiuwenInstance", Instance)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runner, "_communicate_with_timeout", communicate)

    def export_clean_patch(workspace: Path) -> str:
        # Runtime artifacts are no longer cleaned by the runner.
        # Workspace isolation is enforced at the benchmark architecture level.
        assert (workspace / ".gitignore").exists()
        assert (workspace / ".agent_history").exists()
        assert (workspace / "prompt_attachment").exists()
        if patch is None:
            raise OSError("patch export failed")
        return patch

    monkeypatch.setattr(runner, "export_patch", export_clean_patch)

    request = replace(_request(tmp_path), profile_name=profile_name, max_subagents=8, max_concurrent_subagents=4)
    result = runner.asyncio.run(runner.run_jiuwenswarm(request))
    assert state["command"][state["command"].index("--mode") + 1] == profile_name
    assert state["instance_kwargs"]["max_subagents"] == 8
    assert state["instance_kwargs"]["max_concurrent_subagents"] == 4

    patch_path = request.artifact_dir / "model.patch"
    if patch is None:
        assert result.outcome is AgentRunOutcome.FAILED
        assert result.termination_reason is TerminationReason.HARNESS_ERROR
        assert not patch_path.exists()
        assert "OSError: patch export failed" in (tmp_path / "artifacts/jiuwenswarm-patch-error.log").read_text()
    else:
        assert result.outcome is AgentRunOutcome.COMPLETED
        assert result.termination_reason is None
        assert patch_path.read_bytes() == patch.encode("utf-8")
        assert result.patch_bytes == len(patch.encode("utf-8"))
    assert result.tmux_session is None
    assert result.has_patch is bool(patch)
    assert state["started"] is state["stopped"] is True
    assert state["instance_kwargs"]["completion_timeout_seconds"] == 10
    assert state["prompt"].decode().startswith("You are an AI coding agent.")
    assert "--trusted-dir" not in state["command"]
    assert state["command"][-2:] == ("--timeout", "10")


def test_workspacebench_passes_sandbox_and_prompt_without_exporting_patch(tmp_path, monkeypatch):
    from agentinfer.agentbench.agents.jiuwenswarm import runner

    request = replace(
        _request(tmp_path), prompt_override="生成月报", sandbox_python=tmp_path / "office", collect_patch=False
    )
    instance = Mock(start=AsyncMock(), stop=AsyncMock(), gateway_url="ws://localhost/tui", environment={})
    constructor = Mock(return_value=instance)
    communicate = AsyncMock(return_value=(b"", b"", False, None))
    export_patch = Mock()
    monkeypatch.setattr(runner, "JiuwenInstance", constructor)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", AsyncMock())
    monkeypatch.setattr(runner, "_communicate_with_timeout", communicate)
    monkeypatch.setattr(runner, "export_patch", export_patch)

    result = asyncio.run(runner.run_jiuwenswarm(request))

    assert result.outcome is AgentRunOutcome.COMPLETED
    constructor.assert_called_once()
    assert constructor.call_args.kwargs["sandbox_python"] == request.sandbox_python
    assert communicate.await_args.args[1].decode() == request.prompt_override
    instance.stop.assert_awaited_once()
    export_patch.assert_not_called()


def test_runner_timeout_interrupts_before_instance_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentinfer.agentbench.agents.jiuwenswarm import runner

    calls = []
    stdout = _event("chat.delta", {"content": "partial output"})
    stderr = b"runtime diagnostic\n"
    patch = "diff --git a/a b/a\n"

    class Instance:
        gateway_url = "ws://127.0.0.1:21003/tui"
        environment = {}

        def __init__(self, **_kwargs):
            pass

        async def start(self):
            calls.append("start")

        async def interrupt(self):
            calls.append("interrupt")
            return True

        async def stop(self):
            calls.append("stop")

    class Process:
        returncode = None
        pid = 123

    async def create_process(*_args, **_kwargs):
        return Process()

    async def communicate(_process, _prompt: bytes, _deadline: float, _prompt_timeout: float, **kwargs):
        calls.append("kill")
        return stdout, stderr, True, None

    monkeypatch.setattr(runner, "JiuwenInstance", Instance)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runner, "_communicate_with_timeout", communicate)
    monkeypatch.setattr(runner, "export_patch", lambda _workspace: patch)

    request = _request(tmp_path)
    result = runner.asyncio.run(runner.run_jiuwenswarm(request))

    assert result.outcome is AgentRunOutcome.FAILED
    assert result.termination_reason is TerminationReason.TIMEOUT
    assert calls == ["start", "kill", "interrupt", "stop"]
    assert result.transcript is not None
    assert Path(result.transcript).read_bytes() == stdout
    assert (request.artifact_dir / "jiuwenswarm.stderr.log").read_bytes() == stderr
    assert result.has_patch
    assert (request.artifact_dir / "model.patch").read_text(encoding="utf-8") == patch


def test_runner_cancellation_preserves_runtime_workspace_before_reraising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentinfer.agentbench.agents.jiuwenswarm import runner

    calls = []

    class Instance:
        gateway_url = "ws://127.0.0.1:21003/tui"
        environment = {}

        def __init__(self, **kwargs):
            self.workspace = kwargs["workspace"]

        async def start(self):
            calls.append("start")
            (self.workspace / ".gitignore").write_bytes(b"# JiuwenSwarm runtime file operation logs\n.agent_history/\n")
            (self.workspace / ".agent_history").mkdir()
            (self.workspace / "prompt_attachment").mkdir()

        async def interrupt(self):
            calls.append("interrupt")
            return True

        async def stop(self):
            calls.append("stop")

    class Process:
        returncode = 0

    async def create_process(*_args, **_kwargs):
        return Process()

    async def communicate(_process, _prompt: bytes, _deadline: float, _prompt_timeout: float, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(runner, "JiuwenInstance", Instance)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runner, "_communicate_with_timeout", communicate)
    monkeypatch.setattr(
        runner,
        "export_patch",
        lambda _workspace: pytest.fail("cancelled tasks must not export a patch"),
    )

    request = _request(tmp_path)
    with pytest.raises(asyncio.CancelledError):
        runner.asyncio.run(runner.run_jiuwenswarm(request))

    assert calls == ["start", "interrupt", "stop"]
    # Runtime artifacts are preserved even on cancellation.
    assert (request.workspace / ".gitignore").exists()
    assert (request.workspace / ".agent_history").exists()
    assert (request.workspace / "prompt_attachment").exists()


@pytest.mark.parametrize(
    ("deadline_seconds", "prompt_delivery_timeout_seconds"),
    [(1, 0.01), (0.01, 1)],
)
def test_prompt_delivery_is_bounded_by_prompt_and_task_timeouts(
    deadline_seconds: float,
    prompt_delivery_timeout_seconds: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentinfer.agentbench.agents.jiuwenswarm import runner

    class Stdin:
        closed = False

        def write(self, _prompt: bytes) -> None:
            pass

        async def drain(self) -> None:
            await asyncio.Event().wait()

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            pass

    class Process:
        def __init__(self) -> None:
            self.stdin = Stdin()
            self.stdout = asyncio.StreamReader()
            self.stderr = asyncio.StreamReader()
            self.returncode = None
            self.pid = 123
            self.killed = False

        def kill(self) -> None:
            self.killed = True
            self.returncode = 1
            self.stdout.feed_eof()
            self.stderr.feed_eof()

        async def wait(self) -> int:
            if self.returncode is None:
                await asyncio.Event().wait()
            return self.returncode

    async def run():
        process = Process()

        def killpg(_pid: int, _signal: int) -> None:
            process.kill()

        # Windows has no os.killpg; the production kill path uses process.kill()
        # there (runner._kill_cli_process_group), so inject the attribute so the
        # POSIX killpg simulation still applies to the fake process.
        monkeypatch.setattr(runner.os, "killpg", killpg, raising=False)
        result = await runner._communicate_with_timeout(
            process,
            b"prompt",
            deadline=time.monotonic() + deadline_seconds,
            prompt_delivery_timeout_seconds=prompt_delivery_timeout_seconds,
        )
        return process, result

    process, (stdout, stderr, timed_out, reason) = asyncio.run(run())

    assert process.stdin.closed is True
    assert process.killed is True
    assert stdout == stderr == b""
    assert timed_out is True
    assert reason is TerminationReason.INTERRUPTED


def test_kill_cli_process_group_is_idempotent_when_process_exits_before_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentinfer.agentbench.agents.jiuwenswarm import runner

    class Process:
        returncode = None
        pid = 123

        def kill(self) -> None:
            raise ProcessLookupError

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def run() -> None:
        process = Process()

        def killpg(_pid: int, _signal: int) -> None:
            process.returncode = 0
            raise ProcessLookupError

        monkeypatch.setattr(runner.os, "name", "posix")
        monkeypatch.setattr(runner.os, "killpg", killpg, raising=False)
        monkeypatch.setattr(runner.signal, "SIGKILL", 9, raising=False)
        await runner._kill_cli_process_group(process)
        assert process.returncode == 0

    asyncio.run(run())


def test_communicate_timeout_cleanup_survives_process_exit_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentinfer.agentbench.agents.jiuwenswarm import runner

    class Stdin:
        closed = False

        def write(self, _prompt: bytes) -> None:
            pass

        async def drain(self) -> None:
            await asyncio.Event().wait()

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            pass

    async def run():
        class Process:
            def __init__(self) -> None:
                self.stdin = Stdin()
                self.stdout = asyncio.StreamReader()
                self.stderr = asyncio.StreamReader()
                self.returncode = None
                self.pid = 123

            def kill(self) -> None:
                raise ProcessLookupError

            async def wait(self) -> int:
                if self.returncode is None:
                    await asyncio.Event().wait()
                return self.returncode

        process = Process()

        def killpg(_pid: int, _signal: int) -> None:
            process.returncode = 0
            process.stdout.feed_eof()
            process.stderr.feed_eof()
            raise ProcessLookupError

        monkeypatch.setattr(runner.os, "name", "posix")
        monkeypatch.setattr(runner.os, "killpg", killpg, raising=False)
        monkeypatch.setattr(runner.signal, "SIGKILL", 9, raising=False)
        return await runner._communicate_with_timeout(
            process,
            b"prompt",
            deadline=time.monotonic() + 0.01,
            prompt_delivery_timeout_seconds=1,
        )

    stdout, stderr, timed_out, reason = asyncio.run(run())

    assert timed_out is True
    assert reason is TerminationReason.INTERRUPTED
    assert stdout == stderr == b""


@pytest.mark.parametrize(
    ("trailing_output", "expected_reason"),
    [
        (_event("chat.final", {"event_type": "chat.final"}), None),
        (_event("chat.ask_user_question", {"questions": []}), TerminationReason.CONFIRMATION_HANG),
        (_event("chat.error", {"message": "failed"}), TerminationReason.INTERRUPTED),
        (b"not-json\n", TerminationReason.HARNESS_ERROR),
    ],
)
def test_jsonl_status_tracker_classifies_complete_stream(
    trailing_output: bytes,
    expected_reason: TerminationReason | None,
) -> None:
    """Verify that status tracker correctly classifies streams without truncation."""
    from agentinfer.agentbench.agents.jiuwenswarm.runner import _read_jsonl_and_track_status

    output = _event("chat.delta", {"content": "abcdefgh"}) + trailing_output

    async def run():
        stream = asyncio.StreamReader()
        stream.feed_data(output)
        stream.feed_eof()
        return await _read_jsonl_and_track_status(stream)

    captured, tracker = asyncio.run(run())

    assert captured == output
    assert tracker.classify(0) is expected_reason


def test_jsonl_status_tracker_handles_lines_split_across_chunks() -> None:
    output = _event("chat.final", {"event_type": "chat.final"})
    tracker = _JsonlStatusTracker()

    tracker.feed(output[:3])
    tracker.feed(output[3:-2])
    tracker.feed(output[-2:])
    tracker.finish()

    assert tracker.classify(0) is None


@pytest.mark.parametrize("failure", [PermissionError, RuntimeError])
def test_port_reservation_failure_is_per_task(tmp_path, monkeypatch, failure):
    from agentinfer.agentbench.agents.jiuwenswarm import instance, runner

    def unavailable(*args, **kwargs):
        raise failure("port reservation failed")

    monkeypatch.setattr(instance, "_reserve_ports", unavailable)
    result = asyncio.run(runner.run_jiuwenswarm(_request(tmp_path)))
    assert result.termination_reason is TerminationReason.AGENT_STARTUP_FAILED
