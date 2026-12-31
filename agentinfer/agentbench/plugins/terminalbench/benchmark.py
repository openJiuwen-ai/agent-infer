# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Harbor owns setup, Agent callbacks, inline verification and cleanup."""

import asyncio

from agentinfer.agentbench.benchkit.environment import Environment
from agentinfer.agentbench.benchkit.plugin import BenchmarkPlugin


class Harbor(Environment):
    image_preparation = True
    delegated = True

    async def preflight(self, config, check_agent):
        from agentinfer.agentbench.benchkit.terminalbench import check_terminalbench_preflight

        return await asyncio.to_thread(check_terminalbench_preflight, config)

    async def prepare_images(self, context, report):
        from agentinfer.agentbench.benchkit.terminalbench_images import prepare_task_images

        await asyncio.to_thread(prepare_task_images, context.tasks, report, with_correctness=context.with_correctness)

    async def run_batch(self, context, proxy, results):
        from agentinfer.agentbench.benchkit.terminalbench import run_terminalbench_tasks

        await run_terminalbench_tasks(context, proxy, results)


class TerminalBench(BenchmarkPlugin):
    standard = False
    supports_image_prepare = True

    def environment(self, config):
        return Harbor()

    def prepare(self, config):
        from agentinfer.agentbench.benchkit.terminalbench import prepare_terminalbench

        return prepare_terminalbench(config.output_dir, with_images=config.with_images, task_nums=config.task_nums)

    def aggregate(self, context):
        from agentinfer.agentbench.benchkit.terminalbench import write_terminalbench_correctness

        write_terminalbench_correctness(context)
