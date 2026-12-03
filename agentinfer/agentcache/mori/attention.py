# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Stable vLLM import path for the MORI attention entry point."""

from agentinfer.agentcache.mori.engine.attention import MORIFlashAttentionPrefillWorker

__all__ = ["MORIFlashAttentionPrefillWorker"]
