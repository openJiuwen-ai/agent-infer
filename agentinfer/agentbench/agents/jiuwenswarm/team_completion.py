# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Keep WorkSwarm 0.2.8 team rounds open during a teammate's first dispatch."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial, wraps
from typing import Any

logger = logging.getLogger(__name__)
_STARTUP_GRACE_SECONDS = 30.0


@dataclass
class _FirstDispatch:
    # A spawn alone does not imply work. A plain P2P can reach the mailbox
    # before the startup transition to ready, which precedes the first busy.
    unstarted: set[str] = field(default_factory=set)
    pending: set[str] = field(default_factory=set)
    deadlines: dict[str, float] = field(default_factory=dict)
    fallback: asyncio.Task[None] | None = None
    replay: Callable[[], Awaitable[bool]] | None = None

    def observe(self, event: dict[str, Any]) -> None:
        """Track first assignments and invalidate a saved terminal as soon as work resumes."""
        kind = event.get("event_type")
        if kind in {"chat.error", "team.error", "team.completed"}:
            self.pending.clear()
            self.unstarted.clear()
            return
        # WorkSwarm updates its activity maps only after awaiting waiter delivery.
        # Invalidate the old frame before that await, even if the work finishes quickly.
        if kind == "chat.tool_call":
            self.replay = None
            return
        detail = event.get("event")
        if not isinstance(detail, dict):
            return
        action = detail.get("type")
        if kind == "team.task" and action == "team.task.created":
            self.replay = None
            return
        if kind == "team.message" and action == "team.message.p2p":
            target = detail.get("to_member")
            if detail.get("protocol") == "plain" and isinstance(target, str) and target in self.unstarted:
                self.pending.add(target)
            return
        member = detail.get("member_id")
        if kind != "team.member" or not isinstance(member, str) or not member:
            return
        status = detail.get("new_status") if action == "team.member.status_changed" else None
        if action == "team.member.spawned" and detail.get("role") == "teammate":
            self.unstarted.add(member)
        elif status in {"busy", "working"}:
            self.replay = None
            self.unstarted.discard(member)
        elif status == "idle" or (status == "ready" and member not in self.unstarted):
            self.unstarted.discard(member)
            self.pending.discard(member)
        elif action in {"team.member.shutdown", "team.member.removed"} or status in {
            "removed",
            "error",
            "stopped",
            "shutdown_requested",
            "shut_down",
            "dormant",
        }:
            self.unstarted.discard(member)
            self.pending.discard(member)

    def blocks_completion(self, event: dict[str, Any], request_id: str) -> bool:
        """Hold only inferred terminal frames while first assignments are outstanding."""
        if not self.pending or event.get("event_type") != "chat.processing_status":
            return False
        if event.get("is_processing") is not False or event.get("is_complete") is not True:
            return False
        # 0.2.8's grace timer sends request_id and team.idle sends member_count.
        # Explicit team.completed includes task_count even when its value is None.
        return "task_count" not in event and (event.get("request_id") == request_id or "member_count" in event)

    def update_deadlines(self) -> None:
        """Start one window per waiting member, preserving it across duplicate signals."""
        deadline = asyncio.get_running_loop().time() + _STARTUP_GRACE_SECONDS
        self.deadlines = {name: self.deadlines.get(name, deadline) for name in self.pending & self.unstarted}

    def reset_fallback(self) -> None:
        """Forget a finished or cancelled timer without discarding active assignments."""
        self.fallback = None
        self.replay = None
        self.deadlines.clear()

    async def release_if_stalled(self, manager: Any, session_id: str, current: Any) -> None:
        """Expire only overdue startups and replay a still-valid terminal for this SDK round."""
        loop = asyncio.get_running_loop()
        expired: set[str] = set()
        while self.deadlines:
            await asyncio.sleep(min(self.deadlines.values()) - loop.time())
            if manager._active_rounds.get(session_id) is not current:
                self.reset_fallback()
                return
            if current.defer_terminal_release:
                # The SDK owns release, but elapsed startup time still counts.
                self.replay = None
            now = loop.time()
            stalled = {name for name, deadline in self.deadlines.items() if deadline <= now}
            if not stalled:
                continue
            logger.warning("First dispatch missing busy for %s: %s", session_id, sorted(stalled))
            expired.update(stalled)
            self.pending.difference_update(stalled)
            for name in stalled:
                del self.deadlines[name]

        replay = self.replay
        self.reset_fallback()
        if self.pending or replay is None:
            return
        # A stalled member may still be marked starting. All other activity
        # invalidates the terminal. A team.idle frame needs no leader final.
        state = current.completion_state
        active = set(state.get("active_team_members") or ()) - (expired & self.unstarted)
        if active or state.get("open_leader_tool_calls") or state.get("open_team_tasks"):
            return
        try:
            await replay()
        except Exception:
            logger.exception("Failed to replay deferred team completion for %s", session_id)


def guard_team_completion(broadcast):
    """Filter premature grace and idle terminals before WorkSwarm releases the CLI waiter."""

    @wraps(broadcast)
    async def guarded(self, session_id, event, **kwargs):
        current = getattr(self, "_active_rounds", {}).get(session_id)
        state = getattr(current, "completion_state", None)
        if isinstance(state, dict) and not getattr(current, "defer_terminal_release", True) and isinstance(event, dict):
            if "_agentbench_dispatch" not in state:
                state["_agentbench_dispatch"] = _FirstDispatch()
            dispatch = state["_agentbench_dispatch"]
            dispatch.observe(event)
            blocked = dispatch.blocks_completion(event, current.request_id)
            if dispatch.fallback is not None or blocked:
                dispatch.update_deadlines()
            if dispatch.fallback is not None and (not dispatch.deadlines or "task_count" in event):
                dispatch.fallback.cancel()
                dispatch.reset_fallback()
            if blocked:
                if dispatch.deadlines and dispatch.replay is None:
                    dispatch.replay = partial(broadcast, self, session_id, event, **kwargs)
                if dispatch.deadlines and dispatch.fallback is None:
                    dispatch.fallback = asyncio.create_task(dispatch.release_if_stalled(self, session_id, current))

                # Do not wait here. The same stream must deliver the member's next status.
                logger.info("Deferring team completion for %s pending %s", session_id, sorted(dispatch.pending))
                return False
        return await broadcast(self, session_id, event, **kwargs)

    return guarded
