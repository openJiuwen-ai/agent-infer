# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Configuration for ThunderAgent MORI Program scheduling."""

import math
from dataclasses import dataclass
from typing import Literal

# Keep the original import paths for callers constructing layouts directly.
from agentinfer.scheduling.mori.layout import (
    BUFFER_PER_PROGRAM as BUFFER_PER_PROGRAM,
    MoriHybridKVLayout as MoriHybridKVLayout,
)


@dataclass(frozen=True)
class MoriConfig:
    interval_seconds: float = 5.0
    policy: Literal["mori", "safe"] = "mori"
    aging_threshold_s: float | None = None
    kv_layout: MoriHybridKVLayout | None = None

    @property
    def relief_enabled(self) -> bool:
        return self.policy == "safe"

    def __post_init__(self) -> None:
        if self.policy not in ("safe", "mori"):
            raise ValueError("agentcache.mori.policy must be 'safe' or 'mori'")
        if self.relief_enabled and type(self.interval_seconds) not in (int, float):
            raise ValueError("agentcache.mori.interval_seconds must be numeric")
        age = self.aging_threshold_s
        if self.kv_layout is not None and age is not None:
            raise ValueError("Hybrid MORI requires aging_threshold_s=None")
        if age is not None and not self.relief_enabled:
            raise ValueError("agentcache.mori.aging_threshold_s requires policy='safe'")
        if not math.isfinite(self.interval_seconds) or self.interval_seconds <= 0:
            raise ValueError("MORI schedule interval must be finite and positive")
        if age is not None and (type(age) not in (int, float) or not math.isfinite(age) or age < 0):
            raise ValueError("agentcache.mori.aging_threshold_s must be null or finite and non-negative")


def parse_mori_program_config(options: object) -> MoriConfig:
    """Validate Program policy options and apply the serving profile defaults."""
    if not isinstance(options, dict):
        raise ValueError("agentcache.mori must be a JSON object")
    if unknown := options.keys() - {"interval_seconds", "policy", "aging_threshold_s"}:
        raise ValueError(f"Unknown MORI Program settings: {sorted(unknown)}")
    policy = options.get("policy", "safe")
    interval = options.get("interval_seconds", MoriConfig().interval_seconds)
    if type(interval) not in (float, int):
        raise ValueError("agentcache.mori.interval_seconds must be numeric")
    try:
        return MoriConfig(float(interval), policy, options.get("aging_threshold_s"))
    except OverflowError as exc:
        raise ValueError("MORI scheduling settings must be finite") from exc
