# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Compatibility with locally supplied smoke indexes."""

from agentinfer.agentbench.benchkit.plugin import BenchmarkPlugin


class Smoke(BenchmarkPlugin):
    standard = False
