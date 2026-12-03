# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Opt-in safety exceptions for the MORI Program policy."""

from dataclasses import dataclass

from agentinfer.scheduling.mori.config import MoriConfig


@dataclass(frozen=True)
class MoriSafeConfig(MoriConfig):
    aging_threshold_s: None = None
    prefer_backed_hbm_eviction: bool = False

    def __post_init__(self) -> None:
        if type(self.interval_seconds) not in (int, float):
            raise ValueError("mori_safe.interval_seconds must be numeric")
        super().__post_init__()
        if self.aging_threshold_s is not None:
            raise ValueError("mori_safe relief requires aging_threshold_s=null")
        if self.prefer_backed_hbm_eviction is not False:
            raise ValueError("mori_safe relief requires prefer_backed_hbm_eviction=false")
