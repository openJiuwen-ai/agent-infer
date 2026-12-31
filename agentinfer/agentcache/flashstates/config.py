# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Validate the opt-in settings before spawning the engine and workers."""

import math
from dataclasses import dataclass

from .cost import PrefillCostModel

WORKER_CLS = "agentinfer.agentcache.flashstates.worker.FlashStatesWorker"
ASYNC_CLS = "agentinfer.agentcache.flashstates.scheduler.FlashStatesAsyncScheduler"
SYNC_CLS = "agentinfer.agentcache.flashstates.scheduler.FlashStatesScheduler"


def require_supported_version() -> None:
    # The cache manager APIs changed after 0.31. Reject other versions before
    # vLLM starts workers, and also on direct scheduler construction.
    import vllm

    if vllm.__version__.split("+")[0] != "0.31.0":
        raise ValueError(f"FlashStates requires vLLM 0.31.0, found {vllm.__version__}")


@dataclass(frozen=True)
class FlashSettings:
    mode: str
    cost: PrefillCostModel | None

    @classmethod
    def from_agentcache(cls, options: dict, strategy: str | None = None) -> "FlashSettings":
        settings = cls.parse(options["flashstates"])
        selected = strategy or options.get("strategy")
        if settings.mode != "off" and (selected == "mori" or "mori" in options):
            raise ValueError("FlashStates and MORI are mutually exclusive. Use progress_ttl without MORI settings.")
        return settings

    @classmethod
    def parse(cls, options: object) -> "FlashSettings":
        if not isinstance(options, dict):
            raise ValueError("agentcache.flashstates must be a JSON object")
        unknown = options.keys() - {"mode", "prefill_cost_coefficients"}
        if unknown:
            raise ValueError(f"Unknown agentcache.flashstates options: {sorted(unknown)}")
        mode = options.get("mode", "off")
        if mode not in ("off", "frontier_gds"):
            raise ValueError("flashstates.mode must be off or frontier_gds")
        coeffs = options.get("prefill_cost_coefficients")
        if mode == "off":
            if coeffs is not None:
                raise ValueError("prefill_cost_coefficients require flashstates.mode=frontier_gds")
            return cls(mode, None)
        if not isinstance(coeffs, (list, tuple)) or len(coeffs) != 2:
            raise ValueError("frontier_gds requires prefill_cost_coefficients [d, e]")
        if not all(type(x) in (float, int) and math.isfinite(x) for x in coeffs) or coeffs[0] <= 0 or coeffs[1] < 0:
            raise ValueError("prefill_cost_coefficients require finite d > 0 and e >= 0")
        return cls(mode, PrefillCostModel(*coeffs))
