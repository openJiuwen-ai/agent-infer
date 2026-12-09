# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Exercise Claude's native Read and Bash tools through the task runner."""

import asyncio
import json
import os
import shutil
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from agentinfer.agentbench.agents.claude.runner import run_claude
from agentinfer.agentbench.agents.contracts import AgentRunOutcome, AgentRunRequest
from agentinfer.agentbench.benchkit.dataset import Task
from tests.agentbench.helpers import check_task_patch, record_marker_command, workspace_pair
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready", timeout=240)


class _Model(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.split("?")[0] == "/v1/messages/count_tokens":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"input_tokens":10}')
            return
        results = {}
        for message in body["messages"]:
            for block in message["content"] if isinstance(message["content"], list) else []:
                if block.get("type") == "tool_result":
                    results[block["tool_use_id"]] = block
        tools = self.server.actions if body.get("tools") else []
        stage = len(results)
        self.server.results.update(results)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def emit(event, **data):
            self.wfile.write(f"event: {event}\ndata: {json.dumps(dict(type=event, **data))}\n\n".encode())

        emit(
            "message_start",
            message={
                "id": uuid.uuid4().hex,
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 20, "output_tokens": 0},
            },
        )
        if stage < len(tools):
            name, args = tools[stage]
            emit(
                "content_block_start",
                index=0,
                content_block={"type": "tool_use", "id": f"call{stage}", "name": name, "input": {}},
            )
            emit("content_block_delta", index=0, delta={"type": "input_json_delta", "partial_json": json.dumps(args)})
            stop = "tool_use"
        else:
            emit("content_block_start", index=0, content_block={"type": "text", "text": ""})
            emit("content_block_delta", index=0, delta={"type": "text_delta", "text": "Done."})
            stop = "end_turn"
        emit("content_block_stop", index=0)
        emit("message_delta", delta={"stop_reason": stop}, usage={"output_tokens": 5})
        emit("message_stop")


@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: -1)() == 0,
    reason="Claude's nested Bash sandbox runs as the unprivileged benchmark user",
)
def test_claude_serial_tasks_isolate_reads_and_patches(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test-token")

    launcher = os.getenv("CLAUDE_TEST_EXECUTABLE") or shutil.which("claude")
    if not launcher:
        pytest.skip("Claude CLI is not installed")
    first, second = workspace_pair(tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), _Model) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for workspace, sibling in ((first, second), (second, first)):
                server.actions = [
                    ("Read", {"file_path": str(workspace / "marker.txt")}),
                    ("Read", {"file_path": str(sibling / "marker.txt")}),
                    (
                        "Bash",
                        {
                            "command": record_marker_command(workspace, sibling),
                            "description": "List task workspaces and record the current marker",
                        },
                    ),
                ]
                server.results = {}
                request = AgentRunRequest(
                    agent_type="claude",
                    task=Task(workspace.name, "local/tiny", "HEAD", "Record the current task marker."),
                    profile_name="single",
                    executable=Path(launcher),
                    model="claude-sonnet-4-5",
                    api_base_url=f"http://127.0.0.1:{server.server_port}",
                    workspace=workspace,
                    artifact_dir=tmp_path / "tasks" / workspace.name,
                    session_id=str(uuid.uuid4()),
                    timeout_seconds=90,
                    patch_flush_seconds=0,
                    prompt_delivery_timeout_seconds=25,
                    tmux_startup_seconds=1,
                    terminal_capture_interval_seconds=5,
                )
                result = asyncio.run(run_claude(request))
                assert result.outcome == AgentRunOutcome.COMPLETED, (result, request.artifact_dir)
                marker = (workspace / "marker.txt").read_text().strip()
                assert marker in json.dumps(server.results["call0"]["content"])
                assert server.results["call1"]["is_error"]
                assert (sibling / "marker.txt").read_text().strip() not in json.dumps(server.results)
                shell = json.dumps(server.results["call2"]["content"])
                assert marker in shell
                check_task_patch(workspace, request.artifact_dir / "model.patch", "result.txt")
        finally:
            server.shutdown()
            thread.join()
