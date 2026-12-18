# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from agentinfer.agentbench.benchkit.metrics.request import request_tpot
from agentinfer.agentbench.replay.config import ReplayBenchConfig
from agentinfer.agentbench.replay.prompt import SyntheticPrompt
from agentinfer.agentbench.replay.transport import ReplayTransport
from agentinfer.agentbench.request_proxy.request_trace import RequestTraceWriter, load_request_facts
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def test_replay_transport_disables_keepalive_reuse(tmp_path: Path) -> None:
    config = ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1},
            "backend": {"base_url": "http://backend", "endpoint": "/v1/messages"},
            "replay": {"trace_path": "source.jsonl"},
        }
    )

    with patch("agentinfer.agentbench.replay.transport.httpx.AsyncClient", wraps=httpx.AsyncClient) as client:
        transport = ReplayTransport(config, "run", RequestTraceWriter(tmp_path / "requests.jsonl"))

    limits = client.call_args.kwargs["limits"]
    assert limits.max_connections is None
    assert limits.max_keepalive_connections == 0
    asyncio.run(transport.close())


@pytest.mark.parametrize(
    ("events", "expected_text", "expected_content_ttft"),
    [
        ([(0.15, {"content": "hello"})], "hello", 0.15),
        ([(0.15, {"tool_calls": [{"function": {"name": "search"}}]})], "", None),
        ([(0.15, {"reasoning": "thinking"})], "", None),
        ([(0.15, {"reasoning": "thinking"}), (0.40, {"content": "hello"})], "hello", 0.40),
        ([(0.15, {"reasoning_content": "thinking"}), (0.40, {"content": "hello"})], "thinkinghello", 0.15),
    ],
)
def test_chat_transport_streams_content_usage_and_plan_identity(
    tmp_path, monkeypatch, events, expected_text, expected_content_ttft
) -> None:
    now = 0.0
    monkeypatch.setattr("agentinfer.agentbench.replay.transport.time", SimpleNamespace(monotonic=lambda: now))

    class TimedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal now
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            for timestamp, delta in events:
                now = timestamp
                yield f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode()
            now = 1.0
            yield b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}\n\ndata: [DONE]\n\n'

    async def send() -> tuple[object, dict[str, object]]:
        config = ReplayBenchConfig.model_validate(
            {
                "experiment": {"task_num": 1},
                "backend": {
                    "base_url": "http://backend",
                    "endpoint": "/v1/chat/completions",
                    "chat_template_kwargs": {"enable_thinking": False, "clear_thinking": True},
                },
                "replay": {
                    "trace_path": "source.jsonl",
                    "workflow_profile_id": "coding_assistant",
                    "profile_version": "pythia-min-adaptive-v1",
                    "profile_role_source": "request_purpose",
                },
            }
        )
        trace = tmp_path / "requests.jsonl"
        writer = RequestTraceWriter(trace)
        await writer.start()
        transport = ReplayTransport(config, "run", writer)
        await transport.client.aclose()
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, stream=TimedStream(), headers={"content-type": "text/event-stream"})

        transport.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        task = SimpleNamespace(runtime_session_id="session")
        node = SimpleNamespace(
            runtime_request_id="request",
            actor_id="lead",
            actor_role="lead",
            prompt_kind="lead_main",
            source_request_purpose="engineer",
            parent_actor_id=None,
            planned_output_tokens=3,
            planned_input_tokens=12,
            backend_sampling_seed=7,
        )
        result = await transport.send(
            task,
            node,
            SyntheticPrompt("system", (), ({"role": "user", "content": "message"},)),
        )
        await transport.close()
        await writer.close()
        return result, captured

    result, body = asyncio.run(send())
    facts = load_request_facts(tmp_path / "requests.jsonl")

    assert result.success
    assert result.assistant_content == expected_text
    assert facts[0].ttft_seconds == 0.15
    assert facts[0].ttft_content_seconds == expected_content_ttft
    assert request_tpot(facts[0]) == (pytest.approx(0.425), None)
    assert body["min_tokens"] == body["max_tokens"] == 3
    assert body["seed"] == 7
    assert body["chat_template_kwargs"] == {"enable_thinking": False, "clear_thinking": True}
    assert "tools" not in body
    identity = json.loads(body["vllm_xargs"]["agentic_context"])
    assert identity["spawn_reason"] == "engineer"
    assert identity["workflow_profile_id"] == "coding_assistant"
    assert identity["profile_version"] == "pythia-min-adaptive-v1"
    assert facts[0].request_id == "request"
    assert facts[0].request_purpose == "engineer"
    assert facts[0].input_tokens == 12
    assert facts[0].output_tokens == 3


def test_messages_transport_keeps_title_prompt_tool_free_and_bridges_sampling(tmp_path: Path) -> None:
    async def build() -> dict[str, object]:
        config = ReplayBenchConfig.model_validate(
            {
                "experiment": {"task_num": 1},
                "backend": {"base_url": "http://backend", "endpoint": "/v1/messages"},
                "replay": {"trace_path": "source.jsonl"},
            }
        )
        transport = ReplayTransport(config, "run", RequestTraceWriter(tmp_path / "requests.jsonl"))
        task = SimpleNamespace(runtime_session_id="session")
        node = SimpleNamespace(
            runtime_request_id="title",
            actor_id="lead",
            actor_role="lead",
            prompt_kind="lead_title",
            parent_actor_id=None,
            planned_output_tokens=4,
            backend_sampling_seed=9,
        )
        body = transport._body(
            task,
            node,
            SyntheticPrompt("title system", (), ({"role": "user", "content": "title input"},)),
        )
        await transport.close()
        return body

    body = asyncio.run(build())

    assert body["tools"] == []
    sampling = body["metadata"]["_agentinfer_replay_sampling"]
    assert sampling == {"seed": 9, "min_tokens": 4, "ignore_eos": True}


@pytest.mark.parametrize("actual,success", [(5, True), (6, False), (4, False), (None, False)])
def test_inferact_synthetic_checks_wire_usage_and_preserves_both_stream_fields(tmp_path, actual, success):
    """Even HTTP 200 must fail strict calibration on missing or different backend usage."""

    async def send():
        config = ReplayBenchConfig.model_validate(
            {
                "experiment": {"task_num": 1},
                "replay": {
                    "trace_path": "source.json",
                    "trace_type": "inferact_codex_swebenchpro",
                    "interval_mode": "lognormal",
                    "interval_lognormal": {"p50_seconds": 1, "p95_seconds": 2, "p99_seconds": 3},
                    "prompt_calibration_tolerance_tokens": 0,
                },
            }
        )
        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        assert config.replay.prompt_calibration_tolerance_tokens == 0
        await writer.start()
        transport = ReplayTransport(config, "run", writer)
        await transport.client.aclose()

        def handler(request):
            data = {"choices": [{"delta": {"content": "answer", "reasoning_content": "thinking"}}]}
            if actual is not None:
                data["usage"] = {"prompt_tokens": actual, "completion_tokens": 2}
            return httpx.Response(200, text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n")

        transport.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        node = SimpleNamespace(
            runtime_request_id="request",
            actor_id="lead",
            actor_role="lead",
            parent_actor_id=None,
            prompt_kind="lead_main",
            source_request_purpose=None,
            planned_input_tokens=5,
            planned_output_tokens=2,
            backend_sampling_seed=1,
        )
        try:
            return await transport.send(
                SimpleNamespace(runtime_session_id="session"),
                node,
                SyntheticPrompt("", (), ({"role": "user", "content": "hello"},)),
            )
        finally:
            await transport.close()
            await writer.close()

    result = asyncio.run(send())
    assert result.success == success
    assert result.assistant_content == "answer"
    assert result.assistant_reasoning_content == "thinking"
    assert result.input_tokens == actual
    facts = load_request_facts(tmp_path / "requests.jsonl")
    assert facts[0].status == ("success" if success else "error")
    assert facts[0].input_tokens == actual
    if not success:
        assert "input verification failed" in result.error


def test_exact_token_validation_rejects_successful_response_with_wrong_usage(tmp_path: Path) -> None:
    async def send() -> tuple[object, object]:
        config = ReplayBenchConfig.model_validate(
            {
                "experiment": {"task_num": 1},
                "backend": {"base_url": "http://backend", "endpoint": "/v1/chat/completions"},
                "replay": {
                    "trace_type": "tracelab",
                    "trace_path": "rounds.jsonl",
                    "prompt_calibration_tolerance_tokens": 0,
                },
            }
        )
        trace = tmp_path / "tracelab-requests.jsonl"
        writer = RequestTraceWriter(trace)
        await writer.start()
        transport = ReplayTransport(config, "run", writer)
        await transport.client.aclose()

        def handler(request: httpx.Request) -> httpx.Response:
            stream = (
                'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":3}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=stream, headers={"content-type": "text/event-stream"})

        transport.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        node = SimpleNamespace(
            runtime_request_id="tracelab-request",
            actor_id="lead",
            actor_role="lead",
            prompt_kind="lead_main",
            source_request_purpose=None,
            parent_actor_id=None,
            planned_input_tokens=12,
            planned_output_tokens=3,
            backend_sampling_seed=7,
            response_validation="exact_tokens",
        )
        result = await transport.send(
            SimpleNamespace(runtime_session_id="tracelab-session"),
            node,
            SyntheticPrompt("", (), ({"role": "user", "content": "message"},)),
        )
        await transport.close()
        await writer.close()
        return result, load_request_facts(trace)[0]

    result, fact = asyncio.run(send())

    assert result.success is False
    assert "input expected=12 observed=11" in str(result.error)
    assert fact.status == "error"
    assert fact.input_tokens == 11


@pytest.mark.parametrize("trace_type", ["agentinfer", "tracelab"])
@pytest.mark.parametrize("output_ids", [None, [90], [90, 91]])
def test_token_continuations_require_actual_output_ids(tmp_path: Path, trace_type: str, output_ids: list[int] | None):
    """AgentX's optional output IDs must not weaken continuation validation."""

    async def send():
        config = ReplayBenchConfig.model_validate(
            {
                "experiment": {"task_num": 1},
                "backend": {"base_url": "http://backend"},
                "replay": {"trace_type": trace_type, "prompt_transport": "completion_token_ids"},
            }
        )
        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        await writer.start()
        transport = ReplayTransport(config, "run", writer)
        await transport.client.aclose()

        def respond(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/v1/completions"
            assert json.loads(request.content)["return_token_ids"] is True
            choice = {"text": ""}
            if output_ids is not None:
                choice["token_ids"] = output_ids
            event = {"choices": [choice], "usage": {"prompt_tokens": 12, "completion_tokens": 2}}
            return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

        transport.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        node = SimpleNamespace(
            runtime_request_id="request",
            actor_id="lead",
            actor_role="lead",
            prompt_kind="lead_main",
            source_request_purpose=None,
            parent_actor_id=None,
            planned_input_tokens=12,
            planned_output_tokens=2,
            backend_sampling_seed=7,
        )
        try:
            return await transport.send(
                SimpleNamespace(runtime_session_id="session"),
                node,
                SyntheticPrompt("", (), (), token_ids=tuple(range(12))),
            )
        finally:
            await transport.close()
            await writer.close()

    result = asyncio.run(send())
    assert result.success is (output_ids == [90, 91])
    (fact,) = load_request_facts(tmp_path / "requests.jsonl")
    assert (fact.ttft_seconds is not None) == bool(output_ids)
    assert fact.ttft_content_seconds == fact.ttft_seconds
    if result.success:
        assert result.assistant_token_ids == (90, 91)
    else:
        assert "output token_ids missing or incomplete" in result.error
