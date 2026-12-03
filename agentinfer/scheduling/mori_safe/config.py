# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Configure safe MORI scheduling within the MORI serve profile."""

import math
from dataclasses import dataclass

from agentinfer.scheduling.mori.config import MoriConfig


@dataclass(frozen=True)
class MoriSafeConfig(MoriConfig):
    aging_threshold_s: float | None = None

    def __post_init__(self) -> None:
        if type(self.interval_seconds) not in (int, float):
            raise ValueError("agentcache.mori.interval_seconds must be numeric")
        super().__post_init__()
        age = self.aging_threshold_s
        if age is not None and (type(age) not in (int, float) or not math.isfinite(age) or age < 0):
            raise ValueError("agentcache.mori.aging_threshold_s must be null or finite and non-negative")


def parse_mori_program_config(options: object) -> MoriConfig:
    """Validate the normalized Program policy options shared by the CLI and EngineCore."""
    if not isinstance(options, dict):
        raise ValueError("agentcache.mori must be a JSON object")
    if unknown := options.keys() - {"interval_seconds", "policy", "aging_threshold_s"}:
        raise ValueError(f"Unknown MORI Program settings: {sorted(unknown)}")

    policy = options.get("policy", "safe")
    interval = options.get("interval_seconds", MoriConfig().interval_seconds)
    age = options.get("aging_threshold_s")
    if policy not in ("safe", "mori"):
        raise ValueError("agentcache.mori.policy must be 'safe' or 'mori'")
    if type(interval) not in (float, int):
        raise ValueError("agentcache.mori.interval_seconds must be numeric")
    try:
        if policy == "safe":
            return MoriSafeConfig(float(interval), aging_threshold_s=age)
        if age is not None:
            raise ValueError("agentcache.mori.aging_threshold_s requires policy='safe'")
        return MoriConfig(float(interval))
    except OverflowError as exc:
        raise ValueError("MORI scheduling settings must be finite") from exc
