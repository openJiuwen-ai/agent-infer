# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Select the MORI Program scheduler, request scheduler and two-tier cache for vLLM."""

from __future__ import annotations

import math
from argparse import Namespace
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

_MORI_BRIDGE = "agentinfer.agentcache.mori.runtime.bridge"
_MORI_CONNECTOR = "agentinfer.agentcache.mori.engine.connector"
ASYNC_SCHEDULER_CLS = f"{_MORI_BRIDGE}.MoriAsyncSchedulerBridge"
SYNC_SCHEDULER_CLS = f"{_MORI_BRIDGE}.MoriSyncSchedulerBridge"
MIDDLEWARE = "agentinfer.agentcache.mori.serving.admission_api.MoriSchedulingMiddleware"


class MoriServeError(Exception):
    """MORI configuration or engine setup error for the caller to report."""


@contextmanager
def embedded_runtime():
    from agentinfer.agentcache.mori.engine.vllm_compat import (
        MoriVllmABIError,
        mori_text_detokenizer,
        require_mori_engine_abi,
    )
    from agentinfer.agentcache.mori.serving.api import mori_parsed_request_body

    try:
        require_mori_engine_abi()
    except MoriVllmABIError as exc:
        raise MoriServeError(str(exc)) from exc
    with mori_parsed_request_body(), mori_text_detokenizer():
        yield


def _configure_kv(namespace: Namespace) -> None:
    namespace.enable_prefix_caching = True
    namespace.enable_prompt_tokens_details = True

    transfer = getattr(namespace, "kv_transfer_config", None)
    if (
        transfer is None
        or transfer.kv_connector not in ("SimpleCPUOffloadConnector", "MoriCPUOffloadConnector")
        or transfer.kv_role != "kv_both"
        or transfer.kv_connector_extra_config.get("kv_offload_backend", "cpu") != "cpu"
    ):
        raise MoriServeError("MORI requires a RAM CPU offload --kv-transfer-config with kv_role=kv_both")
    namespace.kv_transfer_config = replace(
        transfer, kv_connector="MoriCPUOffloadConnector", kv_connector_module_path=_MORI_CONNECTOR
    )


def configure_embedded(namespace: Namespace, agentcache: Any) -> dict[str, Any]:
    """Apply MORI's vLLM options and return its normalized AgentCache settings."""
    if not isinstance(agentcache, dict) or not isinstance(agentcache.get("mori", {}), dict):
        raise MoriServeError("agentcache and agentcache.mori must be JSON objects")
    if agentcache.get("strategy", "mori") != "mori" or "progress_ttl" in agentcache:
        raise MoriServeError("agentcache config conflicts with --agentinfer-strategy mori")
    settings = agentcache.get("mori", {})
    supported = {
        "interval_seconds",
        "scheduler_interval",
        "joint_flashinfer_sampling",
        "sglang_unseeded_chat",
        "sglang_text_chat",
        "max_prefill_tokens",
    }
    if unknown := set(settings) - supported:
        raise MoriServeError(f"Unknown agentcache.mori settings: {sorted(unknown)}")
    for key in ("joint_flashinfer_sampling", "sglang_unseeded_chat", "sglang_text_chat"):
        if key in settings and type(settings[key]) is not bool:
            raise MoriServeError(f"agentcache.mori.{key} must be a boolean")
    interval = settings.get("interval_seconds", settings.get("scheduler_interval", 5))
    if type(interval) not in (float, int) or not math.isfinite(interval) or interval <= 0:
        raise MoriServeError("agentcache.mori.interval_seconds must be positive and finite")
    _configure_kv(namespace)
    # vLLM exposes this parsed Namespace to its API workers as app.state.args.
    namespace.agentinfer_mori_chat_mode = next(
        (key for key in ("sglang_unseeded_chat", "sglang_text_chat") if settings.get(key)), None
    )
    if "joint_flashinfer_sampling" in settings or settings.get("sglang_unseeded_chat"):
        agentcache = {**agentcache, "mori_joint_flashinfer_sampling": settings.get("joint_flashinfer_sampling", True)}
    if "max_prefill_tokens" in settings:
        agentcache = {**agentcache, "mori_max_prefill_tokens": settings["max_prefill_tokens"]}
    # vLLM installs --middleware entries in order; the last wraps the response wire.
    if MIDDLEWARE in (getattr(namespace, "middleware", None) or ()):
        namespace.middleware = [name for name in namespace.middleware if name != MIDDLEWARE]
    # The Program scheduler consumes only the scheduling interval.
    return {
        **agentcache,
        "strategy": "mori",
        "mori": {"interval_seconds": interval},
    }
