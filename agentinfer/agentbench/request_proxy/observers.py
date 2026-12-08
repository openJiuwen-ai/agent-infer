# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""SSE usage observers for endpoint-specific streaming protocols.

Each observer parses server-sent events for its API style (Anthropic or
OpenAI-compatible) and extracts token-usage fields. Observer classes are
referenced from the agent runtime registry so that adding a new runtime
automatically wires the correct usage observer.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass
class FirstOutputTiming:
    """Record both TTFT definitions on the same clock for one request."""

    started_clock: float
    clock: Callable[[], float]
    ttft_content_seconds: float | None = None
    ttft_seconds: float | None = None

    def observe(self, legacy: bool, any_output: bool) -> None:
        first_legacy = legacy and self.ttft_content_seconds is None
        first_any = any_output and self.ttft_seconds is None
        if first_legacy or first_any:
            elapsed = self.clock() - self.started_clock
            if first_legacy:
                self.ttft_content_seconds = elapsed
            if first_any:
                self.ttft_seconds = elapsed


def _has_text(fields: dict, *keys: str) -> bool:
    return any(isinstance(fields.get(key), str) and fields[key] != "" for key in keys)


def openai_has_output(payload: dict, *, completion: bool = False) -> bool:
    """Identify generated text, reasoning, or tool data in an OpenAI stream event."""
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        if completion:
            if _has_text(choice, "text"):
                return True
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        if _has_text(delta, "content", "reasoning", "reasoning_content"):
            return True
        calls = delta.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict) and _has_text(function, "name", "arguments"):
                    return True
    return False


def anthropic_has_output(payload: dict) -> bool:
    """Identify generated content in an Anthropic block start or delta."""
    if payload.get("type") == "content_block_delta":
        delta = payload.get("delta")
        return isinstance(delta, dict) and _has_text(delta, "text", "thinking", "partial_json")
    block = payload.get("content_block")
    if payload.get("type") != "content_block_start" or not isinstance(block, dict):
        return False
    if block.get("type") == "tool_use":
        return _has_text(block, "name") or (isinstance(block.get("input"), dict) and bool(block["input"]))
    return _has_text(block, "text", "thinking")


def _normalize_usage(usage: Mapping[str, object]) -> dict[str, int]:
    """Normalise vendor-specific usage-key names into canonical counters."""
    aliases = {
        "input_tokens": ("input_tokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "completion_tokens"),
        "cache_creation_input_tokens": ("cache_creation_input_tokens",),
        "cache_read_input_tokens": ("cache_read_input_tokens", "cached_tokens"),
    }
    normalized: dict[str, int] = {}
    for target, names in aliases.items():
        value = next((usage.get(name) for name in names if isinstance(usage.get(name), int)), None)
        if isinstance(value, int):
            normalized[target] = value
    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict) and isinstance(prompt_details.get("cached_tokens"), int):
        normalized["cache_read_input_tokens"] = prompt_details["cached_tokens"]
    return normalized


class _AnthropicSSEUsageObserver:
    """Parse Anthropic SSE stream events and collect ``usage`` fields."""

    def __init__(self) -> None:
        self._buffer = b""
        self.usage: dict[str, int] = {}
        self.completed = False
        self.has_any_output = False

    def observe(self, chunk: bytes) -> bool:
        self._buffer += chunk
        observed_event = False
        while True:
            lf_boundary = self._buffer.find(b"\n\n")
            crlf_boundary = self._buffer.find(b"\r\n\r\n")
            boundaries = [(index, size) for index, size in ((lf_boundary, 2), (crlf_boundary, 4)) if index >= 0]
            if not boundaries:
                break
            index, size = min(boundaries)
            event, self._buffer = self._buffer[:index], self._buffer[index + size :]
            data_lines = [line[5:].lstrip() for line in event.splitlines() if line.startswith(b"data:")]
            if not data_lines:
                continue
            try:
                payload = json.loads(b"\n".join(data_lines))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            self.has_any_output = self.has_any_output or anthropic_has_output(payload)
            if payload.get("type") == "content_block_delta":
                observed_event = True
            if payload.get("type") == "message_stop":
                self.completed = True
            usage = payload.get("usage")
            if not isinstance(usage, dict):
                message = payload.get("message")
                usage = message.get("usage") if isinstance(message, dict) else None
            if isinstance(usage, dict):
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                ):
                    value = usage.get(key)
                    if isinstance(value, int):
                        self.usage[key] = value
        return observed_event


class _OpenAISSEUsageObserver:
    """Parse OpenAI-compatible SSE stream events and collect ``usage`` fields."""

    def __init__(self) -> None:
        self._buffer = b""
        self.usage: dict[str, int] = {}
        self.completed = False
        self.has_any_output = False

    def observe(self, chunk: bytes) -> bool:
        self._buffer += chunk
        observed_content = False
        while True:
            lf_boundary = self._buffer.find(b"\n\n")
            crlf_boundary = self._buffer.find(b"\r\n\r\n")
            boundaries = [(index, size) for index, size in ((lf_boundary, 2), (crlf_boundary, 4)) if index >= 0]
            if not boundaries:
                break
            index, size = min(boundaries)
            event, self._buffer = self._buffer[:index], self._buffer[index + size :]
            data_lines = [line[5:].lstrip() for line in event.splitlines() if line.startswith(b"data:")]
            if data_lines == [b"[DONE]"]:
                self.completed = True
                continue
            if not data_lines:
                continue
            try:
                payload = json.loads(b"\n".join(data_lines))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            self.has_any_output = self.has_any_output or openai_has_output(payload)
            choices = payload.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    delta = choice.get("delta") if isinstance(choice, dict) else None
                    if isinstance(delta, dict) and delta.get("content"):
                        observed_content = True
                        break
            usage = payload.get("usage")
            if isinstance(usage, dict):
                self.usage.update(_normalize_usage(usage))
        return observed_content
