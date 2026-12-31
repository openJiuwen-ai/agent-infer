# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Reuse the DSH container lifecycle for SWE-compatible tasks with a trusted image."""

import asyncio
from dataclasses import replace

from ..environment import Environment, build_prompt


class InstanceContainer(Environment):
    delegated = True

    async def preflight(self, config, check_agent):
        from .images import check_container_preflight

        return await asyncio.to_thread(check_container_preflight, config)

    async def run_batch(self, context, proxy, results):
        from .images import plan_images
        from .runner import run_swebench_container_tasks

        tasks = tuple(plan.task for plan in context.plans)
        images = plan_images(tasks, arch=context.config.agent.container.arch)
        plans = []
        for image, plan in zip(images, context.plans, strict=True):
            # This runner supports DSH only. Neither DSH profile requires a session-specific prompt.
            prompt = build_prompt(plan, context.config.agent, "")
            plans.append(replace(image, image=plan.spec.image, prompt_override=prompt))
        await run_swebench_container_tasks(context, proxy, results, plans=plans)
