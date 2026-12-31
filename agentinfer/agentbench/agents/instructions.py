# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Profile policy appended to composable benchmark instructions only."""


def profile_instruction(agent, session: str) -> str:
    if agent.profile == "plan-subagent":
        if agent.type == "zcode":
            from .zcode.profiles import explore_name

            return f"\nFirst call Agent with subagent_type={explore_name(session)} for read-only exploration. Wait for the report, then call ExitPlanMode before editing."
        elif agent.type == "dsh":
            return "\nFirst call subagent for read-only exploration. Wait for the report, then call exit_plan_mode before editing."
        else:
            return (
                "\nCall EnterPlanMode, delegate read-only exploration to Explore and call ExitPlanMode before editing."
            )
    if agent.profile == "team.code.normal":
        return "\nBuild a team, delegate a focused task and wait for the team before finishing."
    else:
        return "\nWork directly without subagents or mode changes."
