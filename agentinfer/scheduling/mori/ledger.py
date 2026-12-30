# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""MORI budget derived from Program estimates and effective host capacities."""

from collections.abc import Iterator
from dataclasses import dataclass

from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.mori.factors import MoriFactors
from agentinfer.scheduling.mori.safe.reservations import protected_backfill_room
from agentinfer.scheduling.snapshot import SchedulingSnapshot

BUFFER_PER_PROGRAM = 100
SHARED_PREFIX_ACTIVE_WINDOW_SECONDS = 300.0


@dataclass(frozen=True)
class MoriLedger:
    snapshot: SchedulingSnapshot
    factors: MoriFactors

    @property
    def hbm_room(self) -> int | float:
        """Port ThunderAgent BackendState.remaining_capacity for the local rank."""
        capacity = self.snapshot.total_kv_tokens
        if capacity is None:
            return float("inf")
        state = self.factors.global_factors
        active_tokens = sum(self.factors.for_program(ref).tokens for ref in state.active)
        return capacity - active_tokens - len(state.active) * BUFFER_PER_PROGRAM + state.shared_tokens

    @property
    def dram_room(self) -> int:
        """Port ThunderAgent BackendState.cpu_remaining_capacity."""
        capacity = self.snapshot.total_dram_kv_tokens
        return capacity - sum(self.factors.global_factors.warm.values()) if capacity else 0

    @property
    def future_release(self) -> int:
        return sum(self.factors.for_program(ref).future_credit or 0 for ref in self.factors.global_factors.active)

    def required(self, ref: ProgramRef) -> int:
        return self.factors.for_program(ref).tokens + BUFFER_PER_PROGRAM

    def is_reasoning(self, ref: ProgramRef) -> bool:
        return self.snapshot.program(ref).status is ProgramStatus.REASONING

    def _shared_group(self, ref: ProgramRef, now: float) -> str | None:
        program = self.factors.for_program(ref)
        if self.snapshot.program(ref).status is ProgramStatus.REASONING or (
            program.acting_since is not None and now - program.acting_since < SHARED_PREFIX_ACTIVE_WINDOW_SECONDS
        ):
            return program.prefix_group
        return None

    def _shared_groups(self, now: float) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ref in self.factors.global_factors.active:
            group = self._shared_group(ref, now)
            if group is not None:
                counts[group] = counts.get(group, 0) + 1
        return counts

    def update_shared_prefix(self, now: float) -> None:
        """Port ThunderAgent shared_prefix_tokens using a Runtime clock sample."""
        state = self.factors.global_factors
        counts = self._shared_groups(now)
        state.shared_tokens = sum((count - 1) * state.prefix_lengths.get(group, 0) for group, count in counts.items())

    def release_prefixes(self, victims: tuple[ProgramRef, ...], now: float) -> Iterator[int]:
        """Account for shared prefix credits that disappear with victims."""
        state = self.factors.global_factors
        groups = self._shared_groups(now)
        credit = 0
        for ref in victims:
            credit += self.required(ref)
            group = self._shared_group(ref, now)
            if group is not None:
                if groups[group] > 1:
                    credit -= state.prefix_lengths.get(group, 0)
                groups[group] -= 1
            yield credit

    def safety_required(self, ref: ProgramRef) -> int:
        return max(self.required(ref), self.factors.global_factors.first_step_tokens.get(ref, 0))

    def backfill_room(self, holder: ProgramRef, *, room: int | float | None = None) -> int:
        state = self.factors.global_factors
        room = self.hbm_room if room is None else room
        need = self.safety_required(holder)
        if state.holder_dispatched and state.drain_holder == holder:
            # Active Programs already contribute their ordinary charge.
            return max(0, int(room) - (need - self.required(holder)))
        # Physical sharing of unfinished requests can make the net release
        # order-dependent. In that case use only present, unpledged room.
        releases = ()
        if state.shared_tokens == 0:
            releases = tuple(
                self.required(ref) for ref in state.active if self.factors.for_program(ref).future_credit is not None
            )
        return protected_backfill_room(int(room), need, releases)
