# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Verify DSH profile lookup and prompt content."""

import pytest

from agentinfer.agentbench.agents.dsh.profiles import REQUIRED_ENDPOINT, get_profile
from agentinfer.agentbench.benchkit.benchmark import Task
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def _task() -> Task:
    return Task(
        "astropy__astropy-7166",
        "astropy/astropy",
        "abc123",
        "Fix the bug",
        fail_to_pass=("test_a",),
        pass_to_pass=("test_b",),
    )


def test_required_endpoint_is_openai_chat_completions() -> None:
    assert REQUIRED_ENDPOINT == "/v1/chat/completions"


def test_single_prompt_forbids_orchestration_and_questions() -> None:
    prompt = get_profile("single").build_prompt(_task())

    assert "Do not create subagents" in prompt
    assert "Do not ask the user questions" in prompt
    assert "astropy__astropy-7166" in prompt
    assert "FAIL_TO_PASS test cases" in prompt
    assert "test_a" in prompt
    assert "PASS_TO_PASS test cases" in prompt
    assert "test_b" in prompt


def test_single_profile_enforces_one_agent_tool_policy() -> None:
    profile = get_profile("single")

    assert profile.permission_mode == "workspace-write"
    for plugin in (
        "tool-subagent",
        "tool-subagent-fork",
        "tool-subagent-control",
        "tool-subagent-list-agents",
        "tool-workflow",
        "workflow-ptc",
        "tool-goal",
        "goal-round-driver",
        "command-goal",
        "goal",
        "tool-jobs",
        "jobs",
    ):
        assert f"- id: {plugin}\n  disabled: true" in profile.policy_patch
    assert "enableRunInBackground: false" in profile.policy_patch


def test_plan_subagent_profile_requires_read_only_exploration() -> None:
    profile = get_profile("plan-subagent")
    prompt = profile.build_prompt(_task())

    assert profile.enforce_plan_mode is True
    assert profile.permission_mode == "workspace-write"
    assert "first analyze the task" in prompt
    assert "planning phase" in prompt
    assert "`subagent` tool at least once" in prompt
    assert "Each subagent is read-only" in prompt
    assert "Do not delegate implementation" in prompt
    assert "Do not ask the user questions" in prompt
    assert "maxDepth: 1" in profile.policy_patch
    assert "persona:" not in profile.policy_patch
    assert "toolFilter:" not in profile.policy_patch


def test_plan_subagent_profile_requires_text_only_completion() -> None:
    prompt = " ".join(get_profile("plan-subagent").build_prompt(_task()).split())

    assert "end the turn with a text-only final response" in prompt
    assert "report the actual test results, including any required tests that failed or were not run" in prompt
    assert "Make zero tool calls in this final response" in prompt
    assert "Do not run shell commands or create summary files to signal completion" in prompt


def test_unknown_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="profile"):
        get_profile("unknown")
