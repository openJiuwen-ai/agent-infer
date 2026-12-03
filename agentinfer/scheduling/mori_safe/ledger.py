# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Budget projections for exceptional MORI placement plans."""

from collections import Counter
from dataclasses import dataclass

from agentinfer.scheduling.domain import ProgramStatus
from agentinfer.scheduling.mori.ledger import SHARED_PREFIX_ACTIVE_WINDOW_SECONDS, MoriLedger


@dataclass(frozen=True)
class MoriSafeLedger(MoriLedger):
    def eligible_shared(self, ref, now):
        p = self.factors.for_program(ref)
        return self.snapshot.program(ref).status is ProgramStatus.REASONING or (
            p.acting_since is not None and now - p.acting_since < SHARED_PREFIX_ACTIVE_WINDOW_SECONDS
        )

    def release_prefixes(self, victims: tuple, now: float):
        """Account for shared prefix credits that disappear with victims."""
        state = self.factors.global_factors
        groups = Counter(
            self.factors.for_program(ref).prefix_group for ref in state.active if self.eligible_shared(ref, now)
        )
        credit = 0
        for ref in victims:
            p = self.factors.for_program(ref)
            credit += self.required(ref)
            if self.eligible_shared(ref, now):
                if groups[p.prefix_group] > 1:
                    credit -= state.prefix_lengths.get(p.prefix_group, 0)
                groups[p.prefix_group] -= 1
            yield credit

    def safety_required(self, ref):
        return max(self.required(ref), self.factors.global_factors.first_step_tokens.get(ref, 0))
