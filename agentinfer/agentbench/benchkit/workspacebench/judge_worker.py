# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run the pinned judge through a task-local Unix socket and validate its replies."""

import asyncio
import json
import shutil
import sys
from functools import partial
from pathlib import Path

RELAY_SOCKET = Path("/judge-relay.sock")
RELAY_PORT = 8765


def _checked_reply(run, parse, rubric_count, **kwargs):
    reply = run(**kwargs)
    trace = reply.get("trace")
    if not isinstance(trace, dict):
        trace = {}
    raw = parse(trace.get("lastText"))
    rows = raw.get("rubrics") if isinstance(raw, dict) else None
    if (
        reply.get("status") == "ok"
        and isinstance(rows, list)
        and len(rows) == rubric_count
        and all(
            isinstance(row, dict) and type(row.get("index")) is int and type(row.get("passed")) is bool for row in rows
        )
        and {row["index"] for row in rows} == set(range(rubric_count))
    ):
        return reply
    return {
        **reply,
        "status": "error",
        "errorMessage": reply.get("errorMessage") or "Invalid Workspace-Bench judge rubric reply",
        "trace": {**trace, "lastText": ""},
    }


def _judge() -> None:
    sys.path.insert(0, "/opt/workspacebench/evaluation/src")
    import agent_as_a_judge

    evidence = Path("/evidence")
    meta = json.loads((evidence / "metadata.json").read_text())
    case = Path("/tmp/judge") / str(int(meta["absolute_id"]))
    case.mkdir(parents=True)
    for name in ("metadata.json", "agent.json", "output"):
        (case / name).symlink_to(evidence / name)

    # Validate before the pinned runner coerces non-boolean values to False.
    adapter = agent_as_a_judge._claudecode
    run = adapter.run
    adapter.run = partial(_checked_reply, run, agent_as_a_judge._json_first_object, len(meta["rubrics"]))
    try:
        result = agent_as_a_judge.evaluate_task(str(case), eval_yaml_path="/evaluation.yaml")
    finally:
        adapter.run = run
    if not result.get("success") or not result.get("rubricsPath"):
        raise RuntimeError(result.get("error") or "official judge produced no rubric file")
    for key in ("rubricsPath", "depGraphPath"):
        if path := result.get(key):
            shutil.copyfile(path, Path("/scores") / Path(path).name)


async def _copy(source: asyncio.StreamReader, target: asyncio.StreamWriter) -> None:
    while data := await source.read(65536):
        target.write(data)
        await target.drain()
    target.write_eof()


async def _relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        upstream_reader, upstream_writer = await asyncio.open_unix_connection(RELAY_SOCKET)
        try:
            await asyncio.gather(_copy(reader, upstream_writer), _copy(upstream_reader, writer))
        finally:
            upstream_writer.close()
    except OSError:
        pass
    finally:
        writer.close()


async def _main() -> None:
    async with await asyncio.start_server(_relay, "127.0.0.1", RELAY_PORT):
        await asyncio.to_thread(_judge)


if __name__ == "__main__":
    asyncio.run(_main())
