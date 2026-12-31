# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Forward a ZCode synchronous hook to its task-local policy owner."""

import json
import os
import re
import sys
import urllib.request
from pathlib import Path


def session_plan(event: dict) -> str | None:
    session = event["sessionId"]
    if event["hookEventName"] != "SessionStart" or session.startswith("sess_subagent_"):
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session):
        raise ValueError("Invalid ZCode plan session ID")
    return f"/.zcode/plans/plan-{session}.md"


def main() -> None:
    payload = sys.stdin.buffer.read()
    request = urllib.request.Request(
        sys.argv[1],
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['AGENTBENCH_ZCODE_BRIDGE_TOKEN']}",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as response:
        if len(sys.argv) > 2 and (plan := session_plan(json.loads(payload))):
            # Preserve the checkout's own ignore rule inside the task namespace.
            with (Path(sys.argv[2]) / ".git/info/exclude").open("a") as handle:
                handle.write(f"\n{plan}\n")
        sys.stdout.buffer.write(response.read())


if __name__ == "__main__":
    main()
