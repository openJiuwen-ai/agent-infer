# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""MORI token estimates, timing history, and ordered placement indexes."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.factors import StrategyFactors
from agentinfer.scheduling.mori.sections import SectionSet


@dataclass
class MoriProgramFactors:
    steps: int = 0
    context_chars: int = 0
    tokens: int = 0
    prefix_group: str = ""
    sampled_prefix: bool = False
    acting_since: float | None = None
    reasoning_since: float | None = None
    acting_history: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    reasoning_history: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    future_credit: int | None = None
    retained_tokens: int = 0
    # Native request ID to prompt length until the first native output.
    prefill_pending: dict[str, int] = field(default_factory=dict)
    # Keep block-table lookup IDs until the attempt finishes or is cancelled.
    native_requests: set[str] = field(default_factory=set)

    def acting_ratio(self, now: float) -> float:
        """Compare the current think time with the previous reasoning duration."""
        acting = max(0.0, now - self.acting_since) if self.acting_since is not None else 0.0
        reasoning = self.reasoning_history[-1] if self.reasoning_history else 0.0
        return acting / (acting + reasoning) if acting + reasoning > 0 else 0.0

    def idleness(self, now: float) -> float:
        """Port ThunderAgent Program.idleness and the Router's missing-history default."""
        acting = sum(self.acting_history)
        reasoning = sum(self.reasoning_history)
        if self.acting_since is not None:
            acting += max(0.0, now - self.acting_since)
        if self.reasoning_since is not None:
            reasoning += max(0.0, now - self.reasoning_since)
        duration = acting + reasoning
        return acting / duration if duration > 0 else 1.0

    def start_reasoning(self, now: float) -> None:
        if self.acting_since is not None:
            self.acting_history.append(max(0.0, now - self.acting_since))
        self.acting_since = None

    def finish_reasoning(self, now: float) -> None:
        if self.reasoning_since is not None:
            self.reasoning_history.append(max(0.0, now - self.reasoning_since))
        self.reasoning_since = None
        self.acting_since = now


@dataclass
class MoriGlobalFactors:
    char_to_token_ratio: float = 5.0
    ratio_initialized: bool = False
    prefix_lengths: dict[str, int] = field(default_factory=dict)
    # Shared credit and first-step floors use tokens for Dense and HBM slots for Hybrid.
    shared_tokens: int = 0
    active: dict[ProgramRef, None] = field(default_factory=dict)
    warm: dict[ProgramRef, int] = field(default_factory=dict)
    waiting: dict[ProgramRef, None] = field(default_factory=dict)
    queued_since: dict[ProgramRef, float] = field(default_factory=dict)
    first_step_tokens: dict[ProgramRef, int] = field(default_factory=dict)
    drain_holder: ProgramRef | None = None
    holder_dispatched: bool = False
    drain_marks: dict[ProgramRef, ProgramRef] = field(default_factory=dict)  # blocker -> holder
    atomic_rejections: int = 0
    # The last argument is True for ACTING. Full selects checkpoint slots for
    # ACTING and native block tables otherwise. Empty observations are authoritative.
    full_attachments: Callable[[ProgramRef, set[str], bool], SectionSet] | None = None
    # Logical Host (node, group) pairs first, then physical sparse GPU slots.
    retained_sections: Callable[[ProgramRef, bool], tuple[SectionSet, SectionSet]] | None = None


MoriFactors = StrategyFactors[MoriGlobalFactors, MoriProgramFactors]
