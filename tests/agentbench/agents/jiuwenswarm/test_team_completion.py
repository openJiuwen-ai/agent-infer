# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agentinfer.agentbench.agents.jiuwenswarm.team_completion import guard_team_completion
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

_IDLE = {"event_type": "chat.processing_status", "member_count": 2, "is_processing": False, "is_complete": True}
_GRACE = {"event_type": "chat.processing_status", "request_id": "req", "is_processing": False, "is_complete": True}


def _round():
    return SimpleNamespace(completion_state={}, request_id="req", defer_terminal_release=False)


def _spawn(name, role="teammate"):
    return {"event_type": "team.member", "event": {"type": "team.member.spawned", "role": role, "member_id": name}}


def _message(name, protocol="plain"):
    return {
        "event_type": "team.message",
        "event": {"type": "team.message.p2p", "protocol": protocol, "to_member": name},
    }


def _status(name, status):
    return {
        "event_type": "team.member",
        "event": {"type": "team.member.status_changed", "member_id": name, "new_status": status},
    }


def test_first_dispatch_is_per_member_and_per_round():
    async def scenario():
        original = AsyncMock(return_value=True)
        broadcast = guard_team_completion(original)
        manager = SimpleNamespace(_active_rounds={"a": _round(), "b": _round()})

        async def send(event):
            return await broadcast(manager, "a", event, channel_id="tui")

        for name in ("one", "two"):
            await send(_spawn(name))
            await send(_message(name))
            await send(_status(name, "ready"))
        await send(_status("one", "busy"))
        await send(_status("one", "ready"))
        original.reset_mock()
        assert not await send(_GRACE)
        assert not await send(_IDLE)
        original.assert_not_awaited()
        assert await broadcast(manager, "b", _IDLE)
        await send(_status("two", "busy"))
        assert not await send(_IDLE)
        await send(_status("two", "ready"))
        assert await send(_IDLE)
        original.assert_awaited_with(manager, "a", _IDLE, channel_id="tui")

        await send(_spawn("next"))
        await send(_message("next"))
        assert not await send(_GRACE)
        manager._active_rounds["a"] = _round()
        assert await send(_GRACE)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "events",
    [
        [_spawn("unused")],
        [_spawn("human", "human_agent"), _message("human")],
        [_spawn("worker"), _message("worker", "json")],
        [_spawn("worker"), _status("worker", "busy"), _message("worker"), _status("worker", "ready")],
        [_spawn("worker"), _message("worker"), _status("worker", "idle")],
        [_spawn("worker"), _message("worker"), _status("worker", "removed")],
        [_spawn("worker"), _message("worker"), _status("worker", "stopped")],
        [_spawn("worker"), _message("worker"), _status("worker", "error")],
        [_spawn("worker"), _message("worker"), {"event_type": "chat.error"}],
    ],
)
def test_no_wait_for_unused_spawns_control_messages_or_failure(events):
    async def scenario():
        manager = SimpleNamespace(_active_rounds={"root": _round()})
        broadcast = guard_team_completion(AsyncMock(return_value=True))
        for event in [*events, _GRACE, _IDLE]:
            assert await broadcast(manager, "root", event)

    asyncio.run(scenario())


def test_explicit_completion_and_nonterminal_events_still_reach_waiters():
    async def scenario():
        manager = SimpleNamespace(_active_rounds={"root": _round()})
        broadcast = guard_team_completion(AsyncMock(return_value=True))
        for event in [
            _spawn("worker"),
            _message("worker"),
            dict(_IDLE, is_processing=True),
            dict(_IDLE, task_count=None),
        ]:
            assert await broadcast(manager, "root", event)

    asyncio.run(scenario())


@pytest.mark.parametrize("next_event", ["missing", "busy", "new_round", "explicit", "another_busy", "deferred"])
def test_startup_fallback_stays_with_the_waiting_round(monkeypatch, next_event):
    monkeypatch.setattr("agentinfer.agentbench.agents.jiuwenswarm.team_completion._STARTUP_GRACE_SECONDS", 0)

    async def scenario():
        original = AsyncMock(return_value=True)
        broadcast = guard_team_completion(original)
        current = _round()
        manager = SimpleNamespace(_active_rounds={"root": current})
        for event in [_spawn("worker"), _message("worker"), _status("worker", "ready")]:
            await broadcast(manager, "root", event)
        assert not await broadcast(manager, "root", _GRACE, channel_id="tui")
        timer = current.completion_state["_agentbench_dispatch"].fallback
        assert not await broadcast(manager, "root", _IDLE)
        if next_event == "busy":
            await broadcast(manager, "root", _status("worker", "busy"))
        elif next_event == "new_round":
            manager._active_rounds["root"] = _round()
        elif next_event == "explicit":
            assert await broadcast(manager, "root", dict(_IDLE, task_count=None))
        elif next_event == "deferred":
            current.defer_terminal_release = True
        elif next_event == "another_busy":
            for event in [_spawn("other"), _message("other"), _status("other", "busy")]:
                await broadcast(manager, "root", event)
        original.reset_mock()
        await asyncio.gather(timer, return_exceptions=True)
        if next_event == "missing":
            original.assert_awaited_once_with(manager, "root", _GRACE, channel_id="tui")
        else:
            original.assert_not_awaited()
        if next_event == "another_busy":
            assert not await broadcast(manager, "root", _IDLE)
            await broadcast(manager, "root", _status("other", "ready"))
            assert await broadcast(manager, "root", _IDLE)
        elif next_event == "deferred":
            current.defer_terminal_release = False
            assert await broadcast(manager, "root", _IDLE)

    asyncio.run(scenario())


@pytest.mark.parametrize("terminal", [_GRACE, _IDLE], ids=["leader", "idle"])
@pytest.mark.parametrize(
    "activity",
    [
        {"active_team_members": {"leader": True}},
        {"active_team_members": {"other": True}},
        {"open_leader_tool_calls": {"call-1": True}},
        {"open_team_tasks": {"task-1": True}},
    ],
    ids=["leader-busy", "teammate-busy-again", "leader-tool", "open-task"],
)
def test_startup_timeout_rechecks_live_round_before_replay(monkeypatch, terminal, activity):
    """Expiring the stalled worker must not finish a round with other work."""
    monkeypatch.setattr("agentinfer.agentbench.agents.jiuwenswarm.team_completion._STARTUP_GRACE_SECONDS", 0)

    async def scenario():
        original = AsyncMock(return_value=True)
        broadcast = guard_team_completion(original)
        current = _round()
        manager = SimpleNamespace(_active_rounds={"root": current})
        for event in [_spawn("worker"), _message("worker"), _status("worker", "ready")]:
            await broadcast(manager, "root", event)
        assert not await broadcast(manager, "root", terminal)
        current.completion_state.update(activity)
        original.reset_mock()
        await current.completion_state["_agentbench_dispatch"].fallback
        original.assert_not_awaited()

        # A fresh terminal after work settles must not wait another 30 seconds.
        for key in activity:
            current.completion_state[key] = {}
        assert await broadcast(manager, "root", _IDLE)
        original.assert_awaited_once_with(manager, "root", _IDLE)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "activity",
    [
        [_status("leader", "busy"), _status("leader", "ready")],
        [{"event_type": "chat.tool_call"}, {"event_type": "chat.tool_result"}],
        [
            {"event_type": "team.task", "event": {"type": f"team.task.{action}", "task_id": "t"}}
            for action in ("created", "completed")
        ],
    ],
    ids=["leader", "tool", "task"],
)
def test_resumed_work_replaces_stale_grace_with_fresh_idle(monkeypatch, activity):
    """A quiet round must not replay a signal from before intervening work."""
    monkeypatch.setattr("agentinfer.agentbench.agents.jiuwenswarm.team_completion._STARTUP_GRACE_SECONDS", 0)

    async def scenario():
        original = AsyncMock(return_value=True)
        broadcast = guard_team_completion(original)
        current = _round()
        manager = SimpleNamespace(_active_rounds={"root": current})
        for event in [_spawn("worker"), _message("worker"), _GRACE, *activity]:
            await broadcast(manager, "root", event)
        assert not await broadcast(manager, "root", _IDLE, channel_id="tui")
        original.reset_mock()
        await current.completion_state["_agentbench_dispatch"].fallback
        original.assert_awaited_once_with(manager, "root", _IDLE, channel_id="tui")

    asyncio.run(scenario())


def test_idle_only_fallback_needs_no_leader_reply(monkeypatch):
    """A lone idle marker can be the last frame when the worker never starts."""
    monkeypatch.setattr("agentinfer.agentbench.agents.jiuwenswarm.team_completion._STARTUP_GRACE_SECONDS", 0)

    async def scenario():
        original = AsyncMock(return_value=True)
        broadcast = guard_team_completion(original)
        current = _round()
        current.completion_state.update(leader_final_seen=False, active_team_members={"worker": True})
        manager = SimpleNamespace(_active_rounds={"root": current})
        for event in [_spawn("worker"), _message("worker"), _status("worker", "starting")]:
            await broadcast(manager, "root", event)
        assert not await broadcast(manager, "root", _IDLE, channel_id="tui")
        original.reset_mock()
        await current.completion_state["_agentbench_dispatch"].fallback
        original.assert_awaited_once_with(manager, "root", _IDLE, channel_id="tui")

    asyncio.run(scenario())


def test_late_first_dispatch_gets_its_own_startup_window(monkeypatch):
    """A later assignment gets 30 seconds without extending the first worker's wait."""

    async def scenario():
        loop = asyncio.get_running_loop()
        now = loop.time()
        monkeypatch.setattr(loop, "time", lambda: now)
        original = AsyncMock(return_value=True)
        broadcast = guard_team_completion(original)
        current = _round()
        manager = SimpleNamespace(_active_rounds={"root": current})
        for event in [_spawn("one"), _message("one")]:
            await broadcast(manager, "root", event)
        assert not await broadcast(manager, "root", _GRACE)
        dispatch = current.completion_state["_agentbench_dispatch"]
        timer = dispatch.fallback
        await asyncio.sleep(0)  # Let the timer register its first wakeup.
        now += 29
        for event in [_message("one"), _spawn("two"), _message("two")]:
            await broadcast(manager, "root", event)
        assert not await broadcast(manager, "root", _IDLE)
        original.reset_mock()
        now += 2
        checkpoint = loop.create_future()
        loop.call_at(now, checkpoint.set_result, None)
        await checkpoint  # Run callbacks due at t=30 before checking t=31.
        assert dispatch.pending == {"two"}
        original.assert_not_awaited()

        now += 28
        await timer
        original.assert_awaited_once_with(manager, "root", _GRACE)

    asyncio.run(scenario())
