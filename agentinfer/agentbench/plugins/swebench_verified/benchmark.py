# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""SWE-bench Verified keeps the Git and official DSH container paths."""

from agentinfer.agentbench.benchkit.plugin import BenchmarkPlugin, EnvironmentSpec


class Swebench(BenchmarkPlugin):
    standard = False

    def prepare(self, config):
        from agentinfer.agentbench.benchkit.swebench import prepare_swebench

        return prepare_swebench(config.output_dir)

    def get_environment(self, task, config):
        if config.agent.sandbox == "container":
            from agentinfer.agentbench.benchkit.swebench.images import host_arch, image_key

            return EnvironmentSpec(
                "swebench_container", image=image_key(task, config.agent.container.arch or host_arch())
            )
        return EnvironmentSpec("git")

    def evaluation_config(self, path):
        from agentinfer.agentbench.benchkit.evaluation.config import load_evaluation_config

        return load_evaluation_config(path)

    def evaluate_run(self, run_dir, config, output_dir):
        from agentinfer.agentbench.benchkit.evaluation.runner import evaluate

        return evaluate(run_dir, config, output_dir)
