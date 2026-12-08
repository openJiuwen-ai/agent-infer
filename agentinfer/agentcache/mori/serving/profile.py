# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Select the MORI Program scheduler, request scheduler and two-tier cache for vLLM."""

from __future__ import annotations

import math
from argparse import Namespace
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from agentinfer.scheduling.mori.config import parse_mori_program_config

_MORI_BRIDGE = "agentinfer.agentcache.mori.runtime.bridge"
_MORI_CONNECTOR = "MoriCPUOffloadConnector"
_MORI_CONNECTOR_MODULE = "agentinfer.agentcache.mori.engine.connector"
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


def _configure_kv(namespace: Namespace, explicit_dests: set[str]) -> None:
    required_flags = ("enable_prefix_caching", "enable_prompt_tokens_details")
    for flag in required_flags:
        if flag in explicit_dests and getattr(namespace, flag) is not True:
            option = flag.replace("_", "-")
            raise MoriServeError(f"MORI requires --{option}; remove --no-{option}")
    if native_offload := next(
        (dest for dest in ("kv_offloading_size", "kv_offloading_backend") if dest in explicit_dests), None
    ):
        raise MoriServeError(
            f"MORI cannot be combined with --{native_offload.replace('_', '-')}; "
            "configure host offload with --kv-transfer-config kv_connector_extra_config instead"
        )

    required_transfer = {
        "kv_connector": _MORI_CONNECTOR,
        "kv_role": "kv_both",
        "kv_connector_module_path": _MORI_CONNECTOR_MODULE,
    }
    transfer = getattr(namespace, "kv_transfer_config", None)
    if transfer is None:
        from vllm.config import KVTransferConfig

        transfer = KVTransferConfig(
            kv_connector=_MORI_CONNECTOR, kv_role="kv_both", kv_connector_module_path=_MORI_CONNECTOR_MODULE
        )
    else:
        defaults = {}
        for key, required in required_transfer.items():
            value = getattr(transfer, key)
            if value is None:
                defaults[key] = required
            elif value != required:
                raise MoriServeError(f"MORI requires --kv-transfer-config {key}={required}; got {value!r}")
        extras = transfer.kv_connector_extra_config
        if extras.get("kv_offload_backend", "cpu") != "cpu":
            raise MoriServeError("MORI requires --kv-transfer-config kv_connector_extra_config.kv_offload_backend=cpu")
        if extras.get("lazy_offload", False) is not False:
            raise MoriServeError("MORI requires --kv-transfer-config kv_connector_extra_config.lazy_offload=false")
        if defaults:
            transfer = replace(transfer, **defaults)

    for flag in required_flags:
        if flag not in explicit_dests:
            setattr(namespace, flag, True)
    namespace.kv_transfer_config = transfer


def _interval_seconds(settings: dict[str, Any]) -> float:
    values = []
    for key in ("interval_seconds", "scheduler_interval"):
        if key not in settings:
            continue
        value = settings[key]
        try:
            finite_positive = type(value) in (int, float) and math.isfinite(value) and value > 0
        except OverflowError:
            finite_positive = False
        if not finite_positive:
            raise MoriServeError(f"agentcache.mori.{key} must be positive and finite")
        values.append(value)
    if len(values) == 2 and values[0] != values[1]:
        raise MoriServeError("agentcache.mori.interval_seconds and scheduler_interval must agree when both are set")
    return values[0] if values else 5


def configure_embedded(namespace: Namespace, agentcache: Any, explicit_dests: set[str]) -> dict[str, Any]:
    """Apply MORI's vLLM options and return its normalized AgentCache settings."""
    if not isinstance(agentcache, dict) or not isinstance(agentcache.get("mori", {}), dict):
        raise MoriServeError("agentcache and agentcache.mori must be JSON objects")
    if agentcache.get("strategy", "mori") != "mori" or "progress_ttl" in agentcache:
        raise MoriServeError("agentcache config conflicts with --agentinfer-strategy mori")
    settings = agentcache.get("mori", {})
    supported = {
        "interval_seconds",
        "scheduler_interval",
        "policy",
        "aging_threshold_s",
        "joint_flashinfer_sampling",
        "sglang_unseeded_chat",
        "sglang_text_chat",
        "max_prefill_tokens",
    }
    if unknown := set(settings) - supported:
        raise MoriServeError(f"Unknown agentcache.mori settings: {sorted(unknown)}")
    for key in ("sglang_unseeded_chat", "sglang_text_chat"):
        if key in settings and type(settings[key]) is not bool:
            raise MoriServeError(f"agentcache.mori.{key} must be a boolean")
    program_options = {
        "interval_seconds": _interval_seconds(settings),
        "policy": settings.get("policy", "safe"),
        "aging_threshold_s": settings.get("aging_threshold_s"),
    }
    try:
        parse_mori_program_config(program_options)
    except ValueError as exc:
        raise MoriServeError(str(exc)) from exc
    agentcache = dict(agentcache)
    for key, kind in (("joint_flashinfer_sampling", bool), ("max_prefill_tokens", int)):
        runtime_key = f"mori_{key}"
        values = [config[name] for config, name in ((settings, key), (agentcache, runtime_key)) if name in config]
        if any(type(value) is not kind or (kind is int and value <= 0) for value in values):
            expected = "a boolean" if kind is bool else "a positive integer"
            raise MoriServeError(f"agentcache.mori.{key} must be {expected}")
        if len(values) == 2 and values[0] != values[1]:
            raise MoriServeError(f"agentcache.mori.{key} and agentcache.{runtime_key} disagree")
        if values:
            agentcache[runtime_key] = values[0]
    if settings.get("sglang_unseeded_chat"):
        agentcache.setdefault("mori_joint_flashinfer_sampling", True)

    # vLLM installs --middleware entries in order; the last wraps the response wire.
    middlewares: list[str] | tuple[str, ...] = getattr(namespace, "middleware", None) or ()
    if MIDDLEWARE in middlewares and (middlewares[-1] != MIDDLEWARE or middlewares.count(MIDDLEWARE) != 1):
        raise MoriServeError("MORI middleware must appear exactly once and last; omit it for automatic installation")
    _configure_kv(namespace, explicit_dests)
    # vLLM exposes this parsed Namespace to its API workers as app.state.args.
    namespace.agentinfer_mori_chat_mode = next(
        (key for key in ("sglang_unseeded_chat", "sglang_text_chat") if settings.get(key)), None
    )
    # Forward the validated Program policy settings to EngineCore.
    return {
        **agentcache,
        "strategy": "mori",
        "mori": program_options,
    }
