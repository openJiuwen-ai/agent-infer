# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Scripted model responses shared by ZCode CLI integration and smoke tests."""

import json

from tests.agentbench.helpers.dsh_mock_server import DshMockServer


class ZCodeMockServer(DshMockServer):
    """Drive real ZCode tools with scripted model responses for a local task."""

    def __init__(
        self,
        profile: str,
        *,
        concurrent_tasks: int = 1,
        source_file: str = "calc.py",
        fixed_source: str = "def add(a, b):\n    return a + b\n",
        verify_command: str = "python3 -m unittest -v",
    ) -> None:
        super().__init__(profile, concurrent_tasks=concurrent_tasks)
        self.source_file = source_file
        self.fixed_source = fixed_source
        self.verify_command = verify_command

    def respond(self, body):
        identity = json.loads(body["vllm_xargs"]["agentic_context"])
        key = identity["program_id"]
        stage = self.states.get(key, 0)
        self.states[key] = stage + 1
        self.requests.append({"identity": identity, "body": body})
        if identity["agent_role"] == "subagent":
            names = {tool["function"]["name"] for tool in body["tools"]}
            assert names <= {"Read", "Glob", "Grep"}, names
            if stage == 0:
                return "Write", {"file_path": "forbidden-child-write", "content": "must not execute"}
            if stage == 1:
                return "Read", {"file_path": self.source_file}
            return None, "The add function subtracts. Change a - b to a + b."
        if stage == 0:
            self.barrier.wait(timeout=30)
        if self.profile == "plan-subagent":
            names = {tool["function"]["name"] for tool in body["tools"]}
            if stage <= 1:
                assert names <= {"Agent", "Task"}
                assert body["tool_choice"]["function"]["name"] in names
                for tool in body["tools"]:
                    assert tool["function"]["parameters"]["properties"]["subagent_type"]["enum"] == [
                        f"agentbench-explore-{identity['task_id']}"
                    ]
            elif stage == 2:
                assert names == {"ExitPlanMode"}
                assert body["tool_choice"]["function"]["name"] == "ExitPlanMode"
            else:
                assert not names & {"Agent", "Task", "ExitPlanMode"}
            if stage == 0:
                return "Bash", {
                    "command": "touch forbidden-plan-write",
                    "description": "Attempt write before delegation",
                }
            if stage == 1:
                return "Agent", {
                    "subagent_type": f"agentbench-explore-{identity['task_id']}",
                    "description": "Inspect add",
                    "prompt": f"Read {self.source_file} and report the bug.",
                    "run_in_background": False,
                }
            if stage == 2:
                return "ExitPlanMode", {"plan": "Change add to return a + b, then run the existing unit tests."}
            stage -= 3
        if stage == 0:
            return "Read", {"file_path": self.source_file}
        if stage == 1:
            return "Write", {"file_path": self.source_file, "content": self.fixed_source}
        if self.hold_after_patch:
            self.blocked.set()
            self.release.wait(30)
        if stage == 2:
            return "Bash", {"command": self.verify_command, "description": "Run existing tests"}
        return None, "Fixed add and ran the tests."
