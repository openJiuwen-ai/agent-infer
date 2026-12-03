# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Stable vLLM import path for the MORI connector entry point."""

from agentinfer.agentcache.mori.engine.connector import MoriCPUOffloadConnector

__all__ = ["MoriCPUOffloadConnector"]
