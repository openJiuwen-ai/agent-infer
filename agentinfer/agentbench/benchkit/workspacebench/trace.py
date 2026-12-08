# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Project native tool evidence onto Workspace-Bench's executionTrace format."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _rows(path: Path, *, allow_truncated_tail: bool = False):
    if path.is_file():
        with path.open("rb") as stream:
            for line in stream:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        if not allow_truncated_tail or line.endswith(b"\n"):
                            raise
                        logger.warning("Workspace-Bench trace ended with a partial record: %s", path)


def _arguments(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {"arguments": value}
    return value if isinstance(value, dict) else {"arguments": value}


def jiuwen_trace(path: Path, session_id: str | None = None, *, allow_truncated_tail: bool = False) -> dict:
    events = []
    calls = {}
    last_text = ""
    for frame in _rows(path, allow_truncated_tail=allow_truncated_tail):
        event, payload = frame["event"], frame["payload"]
        if event == "chat.delta":
            content = payload.get("content")
            if isinstance(content, str) and content:
                events.append(
                    {"type": "text", "role": "assistant", "content": content, "timestamp": payload.get("timestamp")}
                )
                last_text += content
        elif event == "chat.final" and payload.get("event_type") == "chat.final":
            if (session_id is None or payload.get("session_id") == session_id) and isinstance(
                payload.get("content"), str
            ):
                last_text = payload["content"]
                if not events or events[-1].get("content") != last_text:
                    events.append(
                        {
                            "type": "text",
                            "role": "assistant",
                            "content": last_text,
                            "timestamp": payload.get("timestamp"),
                        }
                    )
        elif event in ("chat.tool_call", "chat.tool_update", "chat.tool_result"):
            detail = payload.get("tool_call") or payload
            key = (payload.get("execution_id"), detail.get("tool_call_id"))
            if not key[1]:
                continue
            if key not in calls:
                calls[key] = {
                    "type": "tool",
                    "tool": detail.get("name") or payload.get("tool_name"),
                    "input": {},
                    "output": {},
                    "timestamp": payload.get("timestamp"),
                }
                events.append(calls[key])
            if detail.get("arguments"):
                calls[key]["input"] = _arguments(detail["arguments"])
            if event == "chat.tool_result":
                calls[key]["output"] = {k: payload[k] for k in ("result", "rendered_result", "success") if k in payload}
    return {"executionTrace": events, "lastText": last_text}


def dsh_trace(artifact_dir: Path) -> dict:
    """Project validated DSH v4 lead and child transcripts into one chronological trace."""
    from ...agents.dsh.transcript import session_is_root

    events = []
    last_text = ""
    for path in sorted((artifact_dir / "dsh-sessions").glob("session-*.jsonl")):
        frames = _rows(path)
        header: dict = next(frames, {})
        root = session_is_root([header])
        calls: dict[str, dict] = {}
        for frame in frames:
            kind, data = frame["type"], frame.get("data", {})
            message = data.get("message", {})
            time = frame.get("time", 0)
            if kind == "assistant/message":
                content = "".join(block["text"] for block in message["content"] if block["type"] == "text")
                if content:
                    events.append(
                        {
                            "type": "text",
                            "role": "assistant",
                            "content": content,
                            "timestamp": time,
                            "sessionId": header["id"],
                        }
                    )
                    if root:
                        last_text = content
            elif kind == "tool/call":
                call = {
                    "type": "tool",
                    "tool": data["name"],
                    "callID": data["callId"],
                    "sessionId": header["id"],
                    "input": _arguments(data["arguments"]),
                    "output": None,
                    "timestamp": time,
                    "status": "started",
                }
                calls[data["callId"]] = call
                events.append(call)
            elif kind == "tool/result" and (finished := calls.get(message.get("toolCallId", ""))) is not None:
                finished["output"] = {"content": message.get("content"), "success": not message.get("isError")}
                finished["status"] = "failed" if message.get("isError") else "completed"
    events.sort(key=lambda event: event["timestamp"])
    return {"executionTrace": events, "lastText": last_text}
