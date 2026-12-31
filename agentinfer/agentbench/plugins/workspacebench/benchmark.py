# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Use the pinned office Runner and Judge with their original isolation and retry rules."""

import asyncio
import json

from agentinfer.agentbench.benchkit.environment import Environment
from agentinfer.agentbench.benchkit.plugin import BenchmarkPlugin, EnvironmentSpec, OutputSpec


class Office(Environment):
    async def preflight(self, config, check_agent):
        from agentinfer.agentbench.benchkit.workspacebench.runner import preflight

        return await asyncio.to_thread(preflight, config)


class WorkspaceBench(BenchmarkPlugin):
    standard = False

    def prepare(self, config):
        from agentinfer.agentbench.benchkit.workspacebench.prepare import prepare

        return prepare(config.output_dir)

    def select_tasks(self, config, output_dir, loader):
        from agentinfer.agentbench.benchkit.workspacebench.runner import select_tasks

        return select_tasks(config, output_dir)

    def environment(self, config):
        return Office()

    def get_environment(self, task, config):
        return EnvironmentSpec("file_workspace", task.standard_path)

    def get_output_spec(self, task):
        metadata = json.loads(task.metadata_path.read_text(encoding="utf-8"))
        return OutputSpec("files", required=tuple(metadata["output_files"]))

    async def execute(self, task, context):
        from agentinfer.agentbench.benchkit.workspacebench.runner import run_case

        return await run_case(context.config, task, context.proxy, context.output_dir, context.session_id)

    def evaluation_config(self, path):
        from agentinfer.agentbench.benchkit.workspacebench.evaluation import load_judge_config

        return load_judge_config(path)

    def evaluate_run(self, run_dir, config, output_dir):
        from agentinfer.agentbench.benchkit.workspacebench.evaluation import evaluate

        return evaluate(run_dir, config, output_dir)
