# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import asyncio
import gzip
import json
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from agentinfer.agentbench.benchkit.metrics.request import request_tpot
from agentinfer.agentbench.request_proxy.request_trace import RequestTraceWriter, load_request_facts
from agentinfer.agentbench.request_proxy.server import (
    RequestProxyLaunchConfig,
    RequestProxyServer,
    _request_fact_identity,
    _serve_request_proxy,
    build_request_proxy,
)
from agentinfer.scheduling.headers import CLAUDE_AGENT_HEADER, CLAUDE_SESSION_HEADER
from agentinfer.scheduling.identity import AgentIdentity, encode_agent_identity
from tests.agentbench.helpers.mock_benchmark import ThreadRequestProxyProcess
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def _runner_fakes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    serve: Callable[[], Awaitable[None]],
    *,
    proxy_error: Exception | None = None,
    writer_error: Exception | None = None,
):
    instances = {}

    class FakeWriter:
        def __init__(self, path):
            instances["writer"] = self
            self.path = path
            self.start = AsyncMock()
            self.close = AsyncMock(side_effect=writer_error)

    class FakeProxy:
        def __init__(self, *_args, **_kwargs):
            instances["proxy"] = self
            self.app = object()
            self.close = AsyncMock(side_effect=proxy_error)

    class FakeUvicornServer:
        def __init__(self, _config):
            pass

        async def serve(self):
            await run_serve()

    run_serve = serve

    monkeypatch.setattr("agentinfer.agentbench.request_proxy.server.RequestTraceWriter", FakeWriter)
    monkeypatch.setattr("agentinfer.agentbench.request_proxy.server.RequestProxyServer", FakeProxy)
    monkeypatch.setattr("agentinfer.agentbench.request_proxy.server.uvicorn.Config", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("agentinfer.agentbench.request_proxy.server.uvicorn.Server", FakeUvicornServer)
    config = RequestProxyLaunchConfig(
        "127.0.0.1",
        8123,
        "http://upstream",
        "run",
        tmp_path / "trace.jsonl",
        10,
        2,
        "token",
        tmp_path / "out",
        tmp_path / "err",
        "/v1/messages",
    )
    return config, instances


def _body_with_identity(identity: AgentIdentity, *, agent_hint: dict[str, str] | None = None) -> bytes:
    payload: dict[str, object] = {
        "messages": [],
        "vllm_xargs": {"agentic_context": encode_agent_identity(identity)},
    }
    if agent_hint is not None:
        payload["agent_hint"] = agent_hint
    return json.dumps(payload, separators=(",", ":")).encode()


def test_upstream_client_disables_keepalive_reuse(tmp_path: Path):
    writer = RequestTraceWriter(tmp_path / "requests.jsonl")

    with patch("agentinfer.agentbench.request_proxy.server.httpx.AsyncClient", wraps=httpx.AsyncClient) as client:
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")

    limits = client.call_args.kwargs["limits"]
    assert limits.max_connections == 100
    assert limits.max_keepalive_connections == 0
    asyncio.run(server.client.aclose())


@pytest.mark.parametrize("threaded", [False, True], ids=["server", "thread"])
def test_proxy_entrypoints_use_the_shared_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threaded: bool):
    async def run():
        config, _ = _runner_fakes(tmp_path, monkeypatch, AsyncMock())
        config = replace(config, record_routing_headers=True, upstream_api_key="configured-key")
        with patch(
            "agentinfer.agentbench.request_proxy.server.build_request_proxy", wraps=build_request_proxy
        ) as build:
            if threaded:
                process = ThreadRequestProxyProcess(config.stdout_path, config.stderr_path)
                await process.start(config)
                assert (await process.wait(5)).return_code == 0
            else:
                await _serve_request_proxy(config)
        build.assert_called_once()
        assert build.call_args.args[0] == config

    asyncio.run(run())


def test_server_runner_closes_proxy_and_writer_when_uvicorn_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def serve():
        raise RuntimeError("serve failed")

    config, instances = _runner_fakes(
        tmp_path,
        monkeypatch,
        serve,
        proxy_error=RuntimeError("proxy cleanup failed"),
    )

    with pytest.raises(RuntimeError, match="serve failed"):
        asyncio.run(_serve_request_proxy(config))
    instances["writer"].start.assert_awaited_once()
    instances["proxy"].close.assert_awaited_once()
    instances["writer"].close.assert_awaited_once()


def test_server_runner_reports_cleanup_failure_after_normal_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def serve():
        return None

    config, instances = _runner_fakes(
        tmp_path,
        monkeypatch,
        serve,
        proxy_error=RuntimeError("proxy cleanup failed"),
        writer_error=RuntimeError("writer cleanup failed"),
    )

    with pytest.raises(
        RuntimeError,
        match="request proxy cleanup failed: proxy cleanup failed; writer cleanup failed",
    ):
        asyncio.run(_serve_request_proxy(config))
    instances["proxy"].close.assert_awaited_once()
    instances["writer"].close.assert_awaited_once()


@pytest.mark.parametrize("api_key", [None, "configured-upstream-key"])
def test_nonstream_preserves_protocol_and_selects_upstream_authentication(tmp_path: Path, api_key: str | None):
    async def run():
        seen = {}
        raw_response = b'{"content": [ ] , "usage":{"input_tokens":4,"output_tokens":2}}'

        def upstream(request: httpx.Request):
            seen["body"] = request.content
            seen["headers"] = dict(request.headers)
            return httpx.Response(
                202, content=raw_response, headers={"content-type": "application/json", "x-upstream": "yes"}
            )

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer(
            "http://router", "run", writer, 10, "token", "/v1/messages", upstream_api_key=api_key
        )
        server.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        await writer.start()
        body = b'{"model":"m","messages":[{"role":"user","content":"hello"}]}'
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            response = await client.post(
                "/v1/messages",
                content=body,
                headers={
                    CLAUDE_SESSION_HEADER: "s1",
                    CLAUDE_AGENT_HEADER: "a1",
                    "authorization": "Bearer secret",
                    "x-api-key": "api-secret",
                    "anthropic-version": "2023-06-01",
                    "anthropic-beta": "feature",
                    "content-type": "application/json",
                    "x-unrelated": "drop",
                },
            )
        first, second = await asyncio.gather(server.close(), server.close())
        assert first == second
        assert response.status_code == 202
        assert response.content == raw_response
        assert response.headers["x-upstream"] == "yes"
        assert seen["body"] == body
        assert seen["headers"][CLAUDE_SESSION_HEADER.lower()] == "s1"
        assert seen["headers"][CLAUDE_AGENT_HEADER.lower()] == "a1"
        if api_key is None:
            assert seen["headers"]["authorization"] == "Bearer secret"
            assert seen["headers"]["x-api-key"] == "api-secret"
        else:
            assert seen["headers"]["authorization"] == f"Bearer {api_key}"
            assert "x-api-key" not in seen["headers"]
        assert seen["headers"]["anthropic-version"] == "2023-06-01"
        assert seen["headers"]["anthropic-beta"] == "feature"
        assert "x-unrelated" not in seen["headers"]
        trace = (tmp_path / "requests.jsonl").read_text()
        assert "configured-upstream-key" not in trace
        row = json.loads(trace)
        assert row["ttft_seconds"] is None and row["ttft_content_seconds"] is None
        assert (row["actor_id"], row["actor_role"], row["input_tokens"], row["status_code"]) == (
            "a1",
            "subagent",
            4,
            202,
        )

    asyncio.run(run())


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_trace_records_only_requested_routing_headers(tmp_path: Path, enabled: bool, streaming: bool):
    async def run():
        path = tmp_path / "requests.jsonl"
        writer = RequestTraceWriter(path)
        server = RequestProxyServer(
            "http://router", "run", writer, 10, "token", "/v1/messages", record_routing_headers=enabled
        )
        routing = {
            "x-vsr-replay-id": "replay-1",
            "x-vsr-config-version": "7",
            "x-vsr-selected-model": "selected",
        }

        class ChunkStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: {}\n\n"

        def upstream(request: httpx.Request):
            headers = {"Set-Cookie": "private", "X-Vsr-Secret": "private"}
            if request.headers.get(CLAUDE_SESSION_HEADER) == "routed":
                headers.update({name.title(): value for name, value in routing.items()})
            if streaming:
                headers["Content-Type"] = "text/event-stream"
                return httpx.Response(200, headers=headers, stream=ChunkStream())
            return httpx.Response(200, headers=headers, json={})

        await server.client.aclose()
        server.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        await writer.start()
        with patch.object(writer, "submit", wraps=writer.submit) as submit:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app), base_url="http://proxy"
            ) as client:
                for session in ("routed", "direct"):
                    response = await client.post("/v1/messages", json={}, headers={CLAUDE_SESSION_HEADER: session})
                    assert response.headers["set-cookie"] == "private"
        await server.close()
        trace = path.read_text()
        assert "private" not in trace
        routed, direct = map(json.loads, trace.splitlines())
        assert ("response_headers" in routed) is enabled
        assert "response_headers" not in direct
        first, second = load_request_facts(path)
        assert [call.args[0] for call in submit.call_args_list] == [first, second]
        assert first.response_headers == (routing if enabled else None)
        assert second.response_headers is None

    asyncio.run(run())


@pytest.mark.parametrize("enabled", [False, True])
def test_build_request_proxy_forwards_launch_config(tmp_path: Path, enabled: bool):
    async def run() -> None:
        path = tmp_path / "requests.jsonl"
        writer = RequestTraceWriter(path)
        seen: dict[str, str] = {}

        def upstream(request: httpx.Request):
            seen["authorization"] = request.headers["authorization"]
            return httpx.Response(200, headers={"X-Vsr-Selected-Model": "selected"}, json={})

        config = RequestProxyLaunchConfig(
            "127.0.0.1",
            8123,
            "http://router",
            "run",
            path,
            10,
            2,
            "token",
            tmp_path / "out",
            tmp_path / "err",
            "/v1/messages",
            upstream_api_key="configured-key",
            record_routing_headers=enabled,
        )
        proxy = build_request_proxy(config, writer)
        proxy.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        await writer.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client:
            await client.post("/v1/messages", json={})
        await proxy.close()
        row = json.loads(path.read_text())
        assert seen["authorization"] == "Bearer configured-key"
        assert ("response_headers" in row) is enabled

    asyncio.run(run())


@pytest.mark.parametrize(
    ("error", "expected"),
    [(httpx.ReadError("body exploded"), "ReadError: body exploded"), (asyncio.CancelledError(), "request cancelled")],
    ids=["read-error", "cancelled"],
)
def test_buffered_failure_records_routing_headers(tmp_path: Path, error: BaseException, expected: str):
    async def run() -> None:
        path = tmp_path / "requests.jsonl"
        writer = RequestTraceWriter(path)
        server = RequestProxyServer(
            "http://router", "run", writer, 10, "token", "/v1/messages", record_routing_headers=True
        )

        class FailingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"partial body"
                raise error

        def upstream(_request: httpx.Request):
            return httpx.Response(
                200,
                headers={"content-type": "application/json", "x-vsr-selected-model": "selected"},
                stream=FailingStream(),
            )

        await server.client.aclose()
        server.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        await writer.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            with pytest.raises(type(error)):
                await client.post("/v1/messages", json={})
        await server.close()
        row = json.loads(path.read_text())
        assert row["response_headers"] == {"x-vsr-selected-model": "selected"}
        assert row["error"] == expected

    asyncio.run(run())


def test_openai_endpoint_forwards_original_body_and_records_root_identity(tmp_path: Path):
    async def run():
        seen = {}

        def upstream(request: httpx.Request):
            seen["url"] = str(request.url)
            seen["body"] = request.content
            return httpx.Response(
                200,
                json={"usage": {"prompt_tokens": 8, "completion_tokens": 3}},
            )

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer(
            "http://router",
            "run",
            writer,
            10,
            "token",
            endpoint="/v1/chat/completions",
        )
        server.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        await writer.start()
        body = _body_with_identity(
            AgentIdentity(
                program_id="root-1",
                task_id="root-1",
                session_id="root-1",
                agent_id="lead",
                blocks_parent=False,
                expected_resume=True,
                agent_role="lead",
            ),
            agent_hint={"session_id": "root-1", "parent_session_id": "root-1"},
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app),
            base_url="http://proxy",
        ) as client:
            response = await client.post("/v1/chat/completions", content=body)
        await server.close()

        assert response.status_code == 200
        assert seen == {"url": "http://router/v1/chat/completions", "body": body}
        row = json.loads((tmp_path / "requests.jsonl").read_text())
        assert (row["session_id"], row["actor_id"], row["actor_role"]) == ("root-1", "lead", "lead")
        assert (row["input_tokens"], row["output_tokens"]) == (8, 3)

    asyncio.run(run())


def test_openai_stream_records_child_identity_ttft_and_usage(tmp_path: Path):
    async def run():
        chunks = [
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2,'
            b'"prompt_tokens_details":{"cached_tokens":4}}}\n\n',
            b"data: [DONE]\n\n",
        ]

        class ChunkStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                for chunk in chunks:
                    yield chunk

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer(
            "http://router",
            "run",
            writer,
            10,
            "token",
            endpoint="/v1/chat/completions",
        )
        server.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=ChunkStream(),
                )
            )
        )
        await writer.start()
        body = _body_with_identity(
            AgentIdentity(
                program_id="child-1",
                task_id="root-1",
                session_id="child-1",
                agent_id="child-1",
                parent_program_id="root-1",
                blocks_parent=True,
                expected_resume=False,
                agent_role="subagent",
            ),
            agent_hint={"session_id": "child-1", "parent_session_id": "root-1"},
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app),
            base_url="http://proxy",
        ) as client:
            response = await client.post("/v1/chat/completions", content=body)
        await server.close()

        assert response.content == b"".join(chunks)
        row = json.loads((tmp_path / "requests.jsonl").read_text())
        assert (row["session_id"], row["actor_id"], row["actor_role"]) == (
            "root-1",
            "child-1",
            "subagent",
        )
        assert (row["input_tokens"], row["output_tokens"], row["cached_tokens"]) == (7, 2, 4)
        assert row["ttft_seconds"] is not None

    asyncio.run(run())


def test_request_fact_identity_prefers_canonical_nested_identity() -> None:
    body = _body_with_identity(
        AgentIdentity(
            program_id="grandchild-1",
            task_id="root-1",
            session_id="grandchild-1",
            agent_id="grandchild-1",
            parent_program_id="child-1",
            blocks_parent=True,
            expected_resume=False,
            agent_role="subagent",
        ),
        agent_hint={"session_id": "misleading-root", "parent_session_id": "misleading-root"},
    )

    identity = _request_fact_identity({}, body)

    assert (identity.session_id, identity.actor_id, identity.actor_role) == (
        "root-1",
        "grandchild-1",
        "subagent",
    )


def test_request_fact_identity_preserves_claude_header_semantics() -> None:
    identity = _request_fact_identity(
        {
            CLAUDE_SESSION_HEADER: "root-1",
            CLAUDE_AGENT_HEADER: "child-1",
        },
        b"{}",
    )

    assert (identity.session_id, identity.actor_id, identity.actor_role) == (
        "root-1",
        "child-1",
        "subagent",
    )


def test_request_fact_identity_preserves_claude_resolved_role() -> None:
    # Claude headers already resolve to a concrete lead role; the proxy must
    # return it as-is without stateful reclassification.
    identity = _request_fact_identity(
        {"X-Claude-Code-Session-Id": "claude-root"},
        b"{}",
    )

    assert (identity.session_id, identity.actor_id, identity.actor_role) == (
        "claude-root",
        "lead",
        "lead",
    )


def test_request_fact_identity_uses_dsh_session_fallback() -> None:
    identity = _request_fact_identity(
        {"X-DeepSeek-Harness-Session-Id": "dsh-child-session"},
        b"{}",
    )

    assert (identity.session_id, identity.actor_id, identity.actor_role) == (
        "dsh-child-session",
        "lead",
        "lead",
    )


def test_malformed_canonical_identity_falls_back_to_header_identity() -> None:
    body = b'{"messages":[],"vllm_xargs":{"agentic_context":"not-json"}}'

    identity = _request_fact_identity({CLAUDE_SESSION_HEADER: "header-root"}, body)

    assert (identity.session_id, identity.actor_id, identity.actor_role) == (
        "header-root",
        "lead",
        "lead",
    )


def test_nonstream_compressed_response_preserves_raw_body_and_observes_usage(tmp_path: Path):
    async def run():
        raw_response = gzip.compress(b'{"content":[],"usage":{"input_tokens":4}}')

        class RawStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield raw_response

        def upstream(_request: httpx.Request):
            return httpx.Response(
                200,
                headers={"content-type": "application/json", "content-encoding": "gzip"},
                stream=RawStream(),
            )

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")
        server.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        await writer.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            async with client.stream("POST", "/v1/messages", content=b"{}") as response:
                received = b"".join([chunk async for chunk in response.aiter_raw()])
                assert response.headers["content-encoding"] == "gzip"
        await server.close()

        assert received == raw_response
        row = json.loads((tmp_path / "requests.jsonl").read_text())
        assert row["input_tokens"] == 4

    asyncio.run(run())


def test_invalid_compressed_payload_remains_transparent(tmp_path: Path):
    async def run():
        raw_response = b"not-gzip"

        class RawStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield raw_response

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")
        server.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    headers={"content-type": "application/json", "content-encoding": "gzip"},
                    stream=RawStream(),
                )
            )
        )
        await writer.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            async with client.stream("POST", "/v1/messages", content=b"{}") as response:
                received = b"".join([chunk async for chunk in response.aiter_raw()])
        await server.close()

        assert received == raw_response
        row = json.loads((tmp_path / "requests.jsonl").read_text())
        assert row["input_tokens"] is None

    asyncio.run(run())


@pytest.mark.parametrize(
    ("endpoint", "events", "expected_ttft", "expected_content"),
    [
        (
            "/v1/chat/completions",
            [
                (0.10, {"role": "assistant", "content": ""}),
                (0.18, {"tool_calls": [{"id": "call-1", "type": "function"}]}),
                (0.24, {"tool_calls": [{"function": {"name": "search"}}]}),
                (0.31, {"tool_calls": [{"function": {"arguments": '{"query":"abc"}'}}]}),
            ],
            0.24,
            None,
        ),
        ("/v1/chat/completions", [(0.15, {"reasoning_content": "thinking"}), (0.40, {"content": "text"})], 0.15, 0.40),
        ("/v1/chat/completions", [(0.15, {"reasoning": "thinking"}), (0.40, {"content": "text"})], 0.15, 0.40),
        ("/v1/chat/completions", [(0.15, {"reasoning": "thinking"})], 0.15, None),
        ("/v1/chat/completions", [(0.10, {"reasoning": ""}), (0.30, {"content": "text"})], 0.30, 0.30),
        ("/v1/chat/completions", [(0.25, {"content": "text"})], 0.25, 0.25),
        ("/v1/chat/completions", [(0.20, {"tool_calls": [{"function": {"arguments": "{"}}]})], 0.20, None),
        (
            "/v1/messages",
            [
                (0.18, {"type": "content_block_start", "content_block": {"type": "tool_use", "input": {}, "id": "x"}}),
                (0.24, {"type": "content_block_start", "content_block": {"type": "tool_use", "name": "search"}}),
                (0.31, {"type": "content_block_delta", "delta": {"partial_json": "{"}}),
            ],
            0.24,
            0.31,
        ),
        (
            "/v1/messages",
            [
                (0.10, {"type": "content_block_delta", "delta": {"text": ""}}),
                (0.15, {"type": "content_block_delta", "delta": {"type": "signature_delta", "signature": "abc"}}),
                (0.20, {"type": "content_block_delta", "delta": {"partial_json": ""}}),
                (0.30, {"type": "content_block_delta", "delta": {"thinking": "reason"}}),
            ],
            0.30,
            0.10,
        ),
    ],
)
def test_first_output_and_content_timing(tmp_path, monkeypatch, endpoint, events, expected_ttft, expected_content):
    now = 0.0
    monkeypatch.setattr("agentinfer.agentbench.request_proxy.server.time", SimpleNamespace(monotonic=lambda: now))

    class TimedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal now
            if endpoint == "/v1/messages":
                now = 0.02
                yield (
                    b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":1}}}\n\n'
                    b'event: ping\ndata: {"type":"ping"}\n\n'
                    b"data: not-json\n\n"
                )
            for timestamp, event in events:
                if endpoint == "/v1/chat/completions":
                    event = {"choices": [{"delta": event}]}
                frame = f"data: {json.dumps(event)}\n\n".encode()
                now = timestamp - 0.01
                yield frame[:-1]
                now = timestamp
                yield frame[-1:]
            now = 1.10
            if endpoint == "/v1/chat/completions":
                yield b'data: {"usage":{"prompt_tokens":123,"completion_tokens":11,"completion_tokens_details":{"reasoning_tokens":3}}}\n\n'
            else:
                yield b'data: {"type":"message_delta","usage":{"output_tokens":11}}\n\n'
            now = 1.20

    async def run():
        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://router", "run", writer, 10, "token", endpoint)
        await server.client.aclose()
        server.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=TimedStream())
            )
        )
        await writer.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            await client.post(endpoint, json={"messages": [{"role": "tool", "content": "previous search result"}]})
        await server.close()

    asyncio.run(run())
    (fact,) = load_request_facts(tmp_path / "requests.jsonl")
    assert fact.schema_version == "1" and fact.output_tokens == 11
    assert fact.ttft_seconds == pytest.approx(expected_ttft)
    assert fact.ttft_content_seconds == expected_content
    assert request_tpot(fact)[0] == pytest.approx((1.20 - expected_ttft) / 10)
    if expected_content is None:
        assert request_tpot(fact, content=True) == (None, "missing_ttft_content")
    else:
        assert request_tpot(fact, content=True)[0] == pytest.approx((1.20 - expected_content) / 10)


def test_usage_null_does_not_change_upstream_response(tmp_path: Path):
    async def run():
        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")
        server.client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _request: httpx.Response(200, json={"usage": None}))
        )
        await writer.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            response = await client.post("/v1/messages", content=b"{}")
        await server.close()

        assert response.status_code == 200
        assert response.json() == {"usage": None}
        row = json.loads((tmp_path / "requests.jsonl").read_text())
        assert row["input_tokens"] is None

    asyncio.run(run())


def test_streaming_bytes_headers_status_and_sse_usage_are_preserved(tmp_path: Path):
    async def run():
        chunks = [
            b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":7,',
            b'"cache_creation_input_tokens":2,"cache_read_input_tokens":3}}}\r\n\r\n',
            b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"x"}}\n\n',
            b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":5}}\n\n',
        ]

        class ChunkStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                for chunk in chunks:
                    yield chunk

        def stream(_request: httpx.Request):
            return httpx.Response(
                206, headers={"content-type": "Text/Event-Stream", "x-stream": "yes"}, stream=ChunkStream()
            )

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")
        server.client = httpx.AsyncClient(transport=httpx.MockTransport(stream))
        await writer.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            response = await client.post("/v1/messages", content=b"{}", headers={CLAUDE_SESSION_HEADER: "s1"})
        await server.close()
        assert response.status_code == 206
        assert response.headers["x-stream"] == "yes"
        assert response.content == b"".join(chunks)
        row = json.loads((tmp_path / "requests.jsonl").read_text())
        assert (
            row["input_tokens"],
            row["output_tokens"],
            row["cache_creation_tokens"],
            row["cached_tokens"],
        ) == (7, 5, 2, 3)
        assert row["ttft_seconds"] is not None
        assert row["ttft_content_seconds"] == row["ttft_seconds"]

    asyncio.run(run())


def test_compressed_sse_preserves_raw_bytes_and_observes_metrics(tmp_path: Path):
    async def run():
        decoded = (
            b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":7}}}\n\n'
            b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"text":"x"}}\n\n'
            b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":5}}\n\n'
        )
        encoded = gzip.compress(decoded)

        class RawStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield encoded[:17]
                yield encoded[17:]

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")
        server.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
                    stream=RawStream(),
                )
            )
        )
        await writer.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            async with client.stream("POST", "/v1/messages", content=b"{}") as response:
                received = b"".join([chunk async for chunk in response.aiter_raw()])
        await server.close()

        assert received == encoded
        row = json.loads((tmp_path / "requests.jsonl").read_text())
        assert (row["input_tokens"], row["output_tokens"]) == (7, 5)
        assert row["ttft_seconds"] is not None

    asyncio.run(run())


def test_response_start_disconnect_releases_stream(tmp_path: Path):
    class FakeRequest:
        headers = {}

        async def body(self):
            return b"{}"

    async def run():
        upstream_closed = False

        class RawStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"type":"content_block_delta"}\n\n'

            async def aclose(self):
                nonlocal upstream_closed
                upstream_closed = True

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")
        server.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=RawStream())
            )
        )
        await writer.start()
        response = await server.handle_model_request(FakeRequest())

        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                raise ConnectionError("client disconnected")

        with pytest.raises(ConnectionError, match="client disconnected"):
            await response({"type": "http", "method": "POST", "path": "/v1/messages"}, receive, send)

        assert upstream_closed is True
        assert server._active_requests == 0
        await server.close()

    asyncio.run(run())


def test_trace_writer_failure_does_not_change_upstream_response(tmp_path: Path):
    async def run():
        writer = RequestTraceWriter(tmp_path)
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")
        server.client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _request: httpx.Response(200, content=b"ok"))
        )
        await writer.start()
        await writer.drain()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            response = await client.post("/v1/messages", content=b"{}")
        health = await server.close()

        assert response.status_code == 200
        assert response.content == b"ok"
        assert health.writer_error is not None

    asyncio.run(run())


def test_cancelled_upstream_send_releases_admission(tmp_path: Path):
    class FakeRequest:
        headers = {}

        async def body(self):
            return b"{}"

    async def run():
        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")
        await writer.start()
        server.client.send = AsyncMock(side_effect=asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            await server.handle_model_request(FakeRequest())

        assert server._active_requests == 0
        await server.close()

    asyncio.run(run())


def test_upstream_send_failure_records_request_fact(tmp_path: Path):
    async def run():
        def fail(_request: httpx.Request):
            raise httpx.ConnectError("connect failed")

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://router", "run", writer, 10, "token", "/v1/messages")
        server.client = httpx.AsyncClient(transport=httpx.MockTransport(fail))
        await writer.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://proxy") as client:
            with pytest.raises(httpx.ConnectError):
                await client.post("/v1/messages", content=b"{}")
        await server.close()
        row = json.loads((tmp_path / "requests.jsonl").read_text())
        assert row["status"] == "error"
        assert row["status_code"] is None
        assert row["error"] == "ConnectError: connect failed"

    asyncio.run(run())


def test_authenticated_shutdown_waits_for_inflight_and_stops_admission(tmp_path: Path):
    async def run():
        gate = asyncio.Event()

        class BlockedStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                await gate.wait()
                yield b"data: done\n\n"

        def stream(_request: httpx.Request):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=BlockedStream())

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer(
            "http://router", "run", writer, 10, "token", "/v1/messages", shutdown_timeout_seconds=1
        )
        server.client = httpx.AsyncClient(transport=httpx.MockTransport(stream))
        await writer.start()
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
            request_task = asyncio.create_task(client.post("/v1/messages", content=b"{}"))
            while server._active_requests != 1:
                await asyncio.sleep(0)
            assert (await client.post("/shutdown", headers={"authorization": "Bearer wrong"})).status_code == 403
            shutdown_task = asyncio.create_task(client.post("/shutdown", headers={"authorization": "Bearer token"}))
            while server.accepting:
                await asyncio.sleep(0)
            assert (await client.post("/v1/messages", content=b"{}")).status_code == 503
            assert not shutdown_task.done()
            gate.set()
            await request_task
            shutdown = await shutdown_task
            assert shutdown.status_code == 200
            assert shutdown.json()["pending"] == 0

    asyncio.run(run())


def test_stream_read_failure_records_error_and_releases_shutdown(tmp_path: Path):
    async def run():
        stream_entered = asyncio.Event()
        fail_stream = asyncio.Event()

        class FailingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                stream_entered.set()
                yield b'data: {"type":"content_block_delta","delta":{"text":"partial"}}\n\n'
                await fail_stream.wait()
                raise httpx.ReadError("stream exploded")
                yield b""  # pragma: no cover

        def stream(_request: httpx.Request):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=FailingStream())

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer(
            "http://router", "run", writer, 10, "token", "/v1/messages", shutdown_timeout_seconds=1
        )
        server.client = httpx.AsyncClient(transport=httpx.MockTransport(stream))
        await writer.start()
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
            request_task = asyncio.create_task(client.post("/v1/messages", content=b"{}"))
            await stream_entered.wait()
            shutdown_task = asyncio.create_task(client.post("/shutdown", headers={"authorization": "Bearer token"}))
            while server.accepting:
                await asyncio.sleep(0)
            assert not shutdown_task.done()
            fail_stream.set()
            with pytest.raises(httpx.ReadError, match="stream exploded"):
                await request_task
            shutdown = await shutdown_task

        assert shutdown.status_code == 200
        assert shutdown.json()["pending"] == 0
        assert server._active_requests == 0
        row = json.loads((tmp_path / "requests.jsonl").read_text(encoding="utf-8"))
        assert row["status"] == "error"
        assert row["status_code"] == 200
        assert row["error"] == "ReadError: stream exploded"
        assert row["ttft_seconds"] is not None

    asyncio.run(run())


@pytest.mark.parametrize(
    "endpoint,terminal",
    [
        ("/v1/chat/completions", b"data: [DONE]\n\n"),
        ("/v1/messages", b'data: {"type":"message_stop"}\n\n'),
    ],
)
@pytest.mark.parametrize("complete", [False, True])
def test_sdk_closing_after_terminal_event_is_success(tmp_path, endpoint, terminal, complete):
    class FakeRequest:
        headers = {}

        async def body(self):
            return b"{}"

    async def scenario():
        class CancelledStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'
                if complete:
                    # Exercise a terminal marker split across transport chunks.
                    yield terminal[:8]
                    yield terminal[8:]
                raise asyncio.CancelledError

        writer = RequestTraceWriter(tmp_path / "requests.jsonl")
        server = RequestProxyServer("http://backend", "run", writer, 10, "token", endpoint)
        server.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=CancelledStream())
            )
        )
        await writer.start()
        response = await server.handle_model_request(FakeRequest())
        try:
            with pytest.raises(asyncio.CancelledError):
                async for _ in response.body_iterator:
                    pass
        finally:
            await response._finalize()
            await server.close()
        row = json.loads((tmp_path / "requests.jsonl").read_text())
        assert row["status"] == ("success" if complete else "error")
        assert row["error"] == (None if complete else "request cancelled")
        assert server._active_requests == 0

    asyncio.run(scenario())
