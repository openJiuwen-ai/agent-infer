# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentCache project

"""vLLM runtime integration for the AgentCache component."""

from importlib import import_module
from typing import TYPE_CHECKING

from agentinfer.agentcache.core.api_adapter import AgentCacheIdentityMiddleware, AgentCacheLifecycleMiddleware

if TYPE_CHECKING:
    from agentinfer.agentcache.core.scheduler import AgentCacheAsyncSchedulerBridge, AgentCacheSyncSchedulerBridge

__all__ = [
    "AgentCacheAsyncSchedulerBridge",
    "AgentCacheIdentityMiddleware",
    "AgentCacheLifecycleMiddleware",
    "AgentCacheSyncSchedulerBridge",
]


def __getattr__(name: str):
    # The HTTP adapters can run without the optional vLLM engine.
    if name in ("AgentCacheAsyncSchedulerBridge", "AgentCacheSyncSchedulerBridge"):
        return getattr(import_module(".scheduler", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
