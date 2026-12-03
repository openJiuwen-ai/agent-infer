# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Safety state maintained separately from MORI's sticky scoring inputs."""

from dataclasses import dataclass, field

from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.mori.factors import MoriGlobalFactors


@dataclass
class MoriSafeGlobalFactors(MoriGlobalFactors):
    queued_since: dict[ProgramRef, float] = field(default_factory=dict)
    first_step_tokens: dict[ProgramRef, int] = field(default_factory=dict)
    drain_holder: ProgramRef | None = None
    holder_dispatched: bool = False
    atomic_rejections: int = 0
