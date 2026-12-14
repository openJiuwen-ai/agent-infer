# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Keep WorkSwarm 0.2.8 team rounds open during a teammate's first dispatch."""

import logging
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class _FirstDispatch:
    # A spawn alone does not imply work. A plain P2P can reach the mailbox
    # before the startup transition to ready, which precedes the first busy.
    unstarted: set[str] = field(default_factory=set)
    pending: set[str] = field(default_factory=set)

    def observe(self, event: dict[str, Any]) -> None:
        kind = event.get("event_type")
        if kind in {"chat.error", "team.error", "team.completed"}:
            self.pending.clear()
            self.unstarted.clear()
            return
        detail = event.get("event")
        if not isinstance(detail, dict):
            return
        action = detail.get("type")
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
            self.unstarted.discard(member)
        elif status in {"ready", "idle"} and member not in self.unstarted:
            self.pending.discard(member)
        elif action == "team.member.shutdown" or status in {
            "error",
            "stopped",
            "shutdown_requested",
            "shut_down",
            "dormant",
        }:
            self.unstarted.discard(member)
            self.pending.discard(member)

    def blocks_completion(self, event: dict[str, Any], request_id: str) -> bool:
        if not self.pending or event.get("event_type") != "chat.processing_status":
            return False
        if event.get("is_processing") is not False or event.get("is_complete") is not True:
            return False
        # 0.2.8's grace timer sends request_id and team.idle sends member_count.
        # Explicit team.completed includes task_count even when its value is None.
        return "task_count" not in event and (event.get("request_id") == request_id or "member_count" in event)


def guard_team_completion(broadcast):
    """Filter premature grace and idle terminals before WorkSwarm releases the CLI waiter."""

    @wraps(broadcast)
    async def guarded(self, session_id, event, **kwargs):
        current = self._active_rounds.get(session_id)
        if current is not None and not current.defer_terminal_release:
            state = current.completion_state
            if "_agentbench_dispatch" not in state:
                state["_agentbench_dispatch"] = _FirstDispatch()
            dispatch = state["_agentbench_dispatch"]
            dispatch.observe(event)
            if dispatch.blocks_completion(event, current.request_id):
                # Do not wait here. The same stream must deliver the member's next status.
                logger.info("Deferring team completion for %s pending %s", session_id, sorted(dispatch.pending))
                return False
        return await broadcast(self, session_id, event, **kwargs)

    return guarded
