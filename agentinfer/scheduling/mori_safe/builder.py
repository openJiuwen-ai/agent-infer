# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Construct the MORI safety overlay without changing base policy defaults."""

from agentinfer.scheduling.factors import StrategyFactors
from agentinfer.scheduling.mori.builder import MoriComponents
from agentinfer.scheduling.mori_safe.config import MoriSafeConfig
from agentinfer.scheduling.mori_safe.factors import MoriSafeGlobalFactors
from agentinfer.scheduling.mori_safe.strategy import MoriSafeStrategy


def build_mori_safe_strategy(config: MoriSafeConfig | None = None) -> MoriComponents:
    return MoriComponents(MoriSafeStrategy(config or MoriSafeConfig()), StrategyFactors(MoriSafeGlobalFactors()))
