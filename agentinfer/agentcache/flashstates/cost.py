# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
# Adapted from FutureMLS-Lab/vllm@3cfd432 (FlashStates) for vLLM 0.31.0.
"""The prefill cost that GreedyDual-Size eviction saves by keeping a unit."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PrefillCostModel:
    """Seconds to prefill positions ``[a, b)``: ``per_token`` seconds per token
    plus ``per_token_per_100k`` seconds per token per 100,000 tokens of
    position, the attention term that grows with context.

    GreedyDual-Size ranks units by ``stamp + gain / size`` with ``stamp``
    itself a past score, so scaling both coefficients by a constant does not
    change the eviction order; only their ratio matters.
    """

    per_token: float
    per_token_per_100k: float

    def seconds(self, a: int, b: int) -> float:
        if b <= a:
            return 0.0
        return (b - a) * self.per_token + self.per_token_per_100k * (b * b - a * a) / 2e5
