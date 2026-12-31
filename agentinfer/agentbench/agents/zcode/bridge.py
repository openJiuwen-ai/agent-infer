# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Own task identity and synchronous ZCode hook policy before tools execute."""

import asyncio
import json
import re
import secrets
import socket
from contextlib import asynccontextmanager, contextmanager
from fnmatch import fnmatchcase
from pathlib import Path

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse

from ..contracts import AgentRunRequest, TerminationReason
from .hook import session_plan
from .profiles import EXPLORE_TOOL_ROUNDS, explore_name, get_profile
from .stream import with_heartbeats

READ_TOOLS = {"Read", "Glob", "Grep"}
AGENT_TOOLS = {"Agent", "Task"}
MAX_GLOB_ALTERNATIVES = 64


def wire_session(session_id: str) -> str:
    return session_id.removeprefix("sess_").removeprefix("subagent_agent_")


def _glob_in_workspace(directory: Path, pattern: Path, workspace: Path) -> bool:
    """Check literal paths and simple brace alternatives without walking the checkout."""
    paths = [directory]
    seen_wildcard = False
    for part in pattern.parts:
        # In particular, '**' can match zero directories before a parent reference.
        if part.startswith("~") or (part == ".." and seen_wildcard):
            return False
        names = [part]
        if "{" in part or "}" in part:
            match = re.fullmatch(r"([^{}]*)\{(\w[\w.-]*(?:,\w[\w.-]*)+)\}([^{}]*)", part)
            if not match:
                return False
            prefix, alternatives, suffix = match.groups()
            choices = alternatives.split(",")
            # Bound the product of alternatives supplied to the synchronous hook.
            if len(paths) * len(choices) > MAX_GLOB_ALTERNATIVES:
                return False
            names = [prefix + choice + suffix for choice in choices]
        if "[" in part and any(fnmatchcase("..", name) for name in names):
            return False
        seen_wildcard |= any(char in part for char in "*?[")
        paths = [path / name for path in paths for name in names]
    return all(path.resolve().is_relative_to(workspace) for path in paths)


class ZCodeBridge:
    def __init__(self, request: AgentRunRequest):
        self.request = request
        self.token = secrets.token_urlsafe(32)
        self.plan_exclude = request.artifact_dir / "zcode-plan-exclude"
        self.planning = get_profile(request.profile_name).planning
        self.sessions: dict[str, dict] = {}
        self.pending: set[str] = set()
        self.delegations: dict[str, str] = {}
        self.peak_concurrent_subagents = 0
        self.reports = 0
        self.child_tool_rounds: dict[str, int] = {}
        self.approved = False
        self.failure: TerminationReason | None = None

    def register(self, session_id: str) -> dict:
        key = wire_session(session_id)
        if key not in self.sessions:
            child = session_id.startswith("sess_subagent_")
            row = {
                "task_id": self.request.session_id,
                "session_id": session_id,
                "agent_id": key if child else "lead",
                "program_id": f"{self.request.session_id}:{key if child else 'lead'}",
                "agent_role": "subagent" if child else "lead",
                "blocks_parent": child,
                "expected_resume": not child,
            }
            if child:
                row["parent_program_id"] = f"{self.request.session_id}:lead"
            self.sessions[key] = row
        return self.sessions[key]

    def observe_hook(self, event: dict) -> dict:
        row = self.register(event["sessionId"])
        child = row["agent_role"] == "subagent"
        kind = event["hookEventName"]
        name = event.get("toolName")
        args = event.get("toolInput", {})
        response: dict[str, object] = {}
        if self.planning and (plan := session_plan(event)):
            # The exporter uses its own ignore file outside the writable checkout.
            with self.plan_exclude.open("a") as handle:
                handle.write(f"{plan}\n")
        if kind == "PreToolUse":
            name = event["toolName"]
            repeated = not child and name in AGENT_TOOLS and event["toolCallId"] in self.pending
            reason = None if repeated else self.denial(child, name, args, cwd=event.get("cwd"))
            if reason:
                response = {"decision": "block", "reason": reason}
            else:
                if name in AGENT_TOOLS:
                    self.pending.add(event["toolCallId"])
                    self.delegations[event["toolCallId"]] = "running"
                    self.peak_concurrent_subagents = max(self.peak_concurrent_subagents, len(self.pending))
                # Headless's immediate deny broker races PermissionRequest hooks.
                # PreToolUse applies this checked approval before that race starts.
                response = {"hookSpecificOutput": {"hookEventName": kind, "permissionDecision": "allow"}}
        elif kind == "PostToolUse":
            if name in AGENT_TOOLS and event["toolCallId"] in self.pending:
                self.pending.remove(event["toolCallId"])
                if event["toolResponse"]["status"] == "completed":
                    self.delegations[event["toolCallId"]] = "completed"
                    self.reports += 1
                else:
                    self.delegations[event["toolCallId"]] = "failed"
                    self.failure = TerminationReason.SUBAGENT_FAILED
            elif name == "ExitPlanMode":
                self.approved = True
        elif kind == "PostToolUseFailure" and name in AGENT_TOOLS:
            if event["toolCallId"] in self.pending:
                self.pending.remove(event["toolCallId"])
                self.delegations[event["toolCallId"]] = "failed"
                self.failure = TerminationReason.SUBAGENT_FAILED
        elif kind == "Stop" and not child and self.planning and not self.approved and not self.failure:
            if event["stopHookActive"]:
                self.failure = TerminationReason.PLAN_NOT_APPROVED
            else:
                response = {
                    "decision": "block",
                    "reason": "Complete Explore delegation and ExitPlanMode before implementing and finishing.",
                }
        with (self.request.artifact_dir / "zcode-hooks.jsonl").open("a") as handle:
            handle.write(json.dumps({"event": event, "response": response}) + "\n")
        self.save()
        return response

    def file_denial(self, name: str, args: dict, cwd: str | None) -> str | None:
        workspace = self.request.workspace.resolve()
        target = args.get("path") if name in {"Glob", "Grep"} else args.get("file_path")
        if target is None and name in {"Glob", "Grep"}:
            target = "."
        if not isinstance(target, str) or not target.strip() or target.startswith("~"):
            return "Provide a path inside this task's workspace."
        try:
            directory = workspace if cwd is None else Path(cwd)
            if not directory.is_absolute() or not directory.resolve().is_relative_to(workspace):
                return "Tool working directory must be inside this task's workspace."
            resolved = (directory / target).resolve()
            if name == "Glob" and resolved.is_relative_to(workspace):
                pattern = Path(args.get("pattern", ""))
                if not _glob_in_workspace(resolved, pattern, workspace):
                    return "Use a glob pattern inside this task's workspace."
        except (OSError, RuntimeError, TypeError, ValueError):
            return "Cannot resolve this path inside the task workspace."
        if not resolved.is_relative_to(workspace):
            return "File tools are restricted to this task's workspace."
        return None

    def denial(self, child: bool, name: str, args: dict, *, cwd: str | None = None) -> str | None:
        if name in READ_TOOLS | {"Edit", "Write"}:
            reason = self.file_denial(name, args, cwd)
            if reason:
                return reason
        if child:
            return None if name in READ_TOOLS else "Explore is read-only; use only Read, Glob and Grep."
        if name == "AskUserQuestion" or args.get("run_in_background"):
            return "Interactive questions and background work are disabled in AgentBench."
        if name in AGENT_TOOLS:
            if not self.planning or self.approved or self.failure:
                return "Exploration is disabled outside the planning phase or after a subagent failure."
            if len(self.delegations) >= self.request.max_subagents:
                return "The total subagent budget is exhausted; use the existing reports to submit your plan."
            if len(self.pending) >= self.request.max_concurrent_subagents:
                return "All subagent slots are occupied; wait for the running explorations to finish."
            if args.get("subagent_type") != explore_name(self.request.session_id):
                return f"Use subagent_type={explore_name(self.request.session_id)} for read-only exploration."
        if self.planning and not self.approved:
            if not self.reports and not self.pending and name not in AGENT_TOOLS:
                return "Delegate read-only exploration using Agent before other tools."
            if name == "ExitPlanMode":
                if self.failure or not self.reports or self.pending or not args.get("plan", "").strip():
                    return "Wait for all Explore reports and submit a nonempty plan."
            elif name not in AGENT_TOOLS:
                return "Use the Explore report to submit ExitPlanMode before implementation."
        return None

    def model_tools(self, tools: list[dict], *, child: bool) -> list[dict]:
        """Advertise the same phase policy that the synchronous hook enforces."""
        if child:
            return [tool for tool in tools if tool["function"]["name"] in READ_TOOLS]
        if not self.planning:
            return tools
        if self.approved:
            return [tool for tool in tools if tool["function"]["name"] not in AGENT_TOOLS | {"ExitPlanMode"}]
        allowed = set()
        if not self.failure:
            if (
                len(self.delegations) < self.request.max_subagents
                and len(self.pending) < self.request.max_concurrent_subagents
            ):
                allowed.update(AGENT_TOOLS)
            if self.reports and not self.pending:
                allowed.add("ExitPlanMode")
        selected = [tool for tool in tools if tool["function"]["name"] in allowed]
        for tool in selected:
            function = tool["function"]
            if function["name"] not in AGENT_TOOLS:
                continue
            name = explore_name(self.request.session_id)
            remaining = self.request.max_subagents - len(self.delegations)
            slots = self.request.max_concurrent_subagents - len(self.pending)
            function["description"] = (
                f"Delegate read-only exploration to {name}. {remaining} launches remain, {slots} slots are available. "
                "Wait for every report before ExitPlanMode; further exploration is optional."
            )
            parameters = function["parameters"]
            parameters["properties"]["subagent_type"]["enum"] = [name]
            parameters["required"] = sorted(set(parameters.get("required", [])) | {"subagent_type"})
        return selected

    def save(self) -> None:
        (self.request.artifact_dir / "zcode-lineage.json").write_text(
            json.dumps(
                {
                    "task_id": self.request.session_id,
                    "sessions": list(self.sessions.values()),
                    "auto_plan_approvals": int(self.approved),
                    "exploration_reports": self.reports,
                    "pending": sorted(self.pending),
                    "max_subagents": self.request.max_subagents,
                    "max_concurrent_subagents": self.request.max_concurrent_subagents,
                    "started_subagents": len(self.delegations),
                    "peak_concurrent_subagents": self.peak_concurrent_subagents,
                    "delegations": self.delegations,
                    "failure": self.failure,
                    "child_tool_rounds": self.child_tool_rounds,
                },
                indent=2,
            )
            + "\n"
        )

    @asynccontextmanager
    async def serve(self):
        async def authenticate(request: Request) -> None:
            supplied = request.headers.get("authorization", "").encode()
            if not secrets.compare_digest(supplied, f"Bearer {self.token}".encode()):
                raise HTTPException(status_code=401, detail="Invalid task credential")

        app = FastAPI(dependencies=[Depends(authenticate)])
        async with httpx.AsyncClient(timeout=self.request.timeout_seconds, trust_env=False) as client:

            @app.post("/hook")
            async def hook(request: Request):
                return self.observe_hook(await request.json())

            @app.post("/v1/chat/completions")
            async def completion(request: Request):
                payload = await request.json()
                key = request.headers["x-session-id"]
                if key not in self.sessions:
                    # Only synchronous, depth-one Explore delegation is admitted by the hook.
                    if request.headers["x-zcode-session-type"] != "subagent" or not self.pending:
                        raise ValueError("ZCode model request has no registered session")
                    self.register(f"sess_subagent_agent_{key}")
                payload.setdefault("vllm_xargs", {})["agentic_context"] = json.dumps(self.sessions[key])
                if "tools" in payload:
                    child = self.sessions[key]["agent_role"] == "subagent"
                    payload["tools"] = self.model_tools(payload["tools"], child=child)
                    if child and payload["tools"]:
                        rounds = self.child_tool_rounds.get(key, 0)
                        if rounds >= EXPLORE_TOOL_ROUNDS:
                            payload.pop("tools")
                            payload["tool_choice"] = "none"
                        else:
                            self.child_tool_rounds[key] = rounds + 1
                    elif self.planning and not self.approved:
                        if not payload["tools"]:
                            payload.pop("tools")
                            payload["tool_choice"] = "none"
                        elif self.reports and len(payload["tools"]) > 1:
                            payload["tool_choice"] = "auto"
                        elif not self.reports and self.request.max_concurrent_subagents > 1:
                            # vLLM named choice constrains output to one call's arguments.
                            payload["tool_choice"] = "required"
                            payload["parallel_tool_calls"] = True
                        else:
                            payload["tool_choice"] = {
                                "type": "function",
                                "function": {"name": payload["tools"][0]["function"]["name"]},
                            }
                self.save()
                upstream = await client.send(
                    client.build_request(
                        "POST",
                        f"{self.request.api_base_url.rstrip('/')}/v1/chat/completions",
                        json=payload,
                        headers={"authorization": "Bearer agentbench"},
                    ),
                    stream=True,
                )

                async def stream():
                    try:
                        chunks = upstream.aiter_bytes()
                        if upstream.status_code == 200 and "text/event-stream" in upstream.headers.get(
                            "content-type", ""
                        ):
                            chunks = with_heartbeats(chunks)
                        async for chunk in chunks:
                            yield chunk
                    finally:
                        await chunks.aclose()
                        await upstream.aclose()

                return StreamingResponse(
                    stream(),
                    status_code=upstream.status_code,
                    media_type=upstream.headers.get("content-type"),
                    background=BackgroundTask(upstream.aclose),
                )

            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                server = uvicorn.Server(
                    uvicorn.Config(app, log_level="error", lifespan="off", timeout_graceful_shutdown=1)
                )
                server.capture_signals = _no_signals
                task = asyncio.create_task(server.serve(sockets=[listener]))
                try:
                    while not server.started:
                        if task.done():
                            await task
                        await asyncio.sleep(0.01)
                    yield f"http://127.0.0.1:{listener.getsockname()[1]}"
                finally:
                    server.should_exit = True
                    await task
                    self.save()


@contextmanager
def _no_signals():
    """Leave signal ownership with the benchmark process."""
    yield
