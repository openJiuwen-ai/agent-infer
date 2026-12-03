# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Stable vLLM import path for the MORI admission api entry point."""

from agentinfer.agentcache.mori.serving.admission_api import MoriSchedulingMiddleware

__all__ = ["MoriSchedulingMiddleware"]
