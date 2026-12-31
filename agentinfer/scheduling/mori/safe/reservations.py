# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Choose age reservations and protect the capacity needed to fulfill them."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentinfer.scheduling.domain import ProgramStatus

if TYPE_CHECKING:
    from agentinfer.scheduling.domain import ProgramRef
    from agentinfer.scheduling.mori.ledger import MoriLedger


def age_holder(ledger: MoriLedger, threshold: float | None) -> ProgramRef | None:
    """Keep or select the first eligible Program at the aging threshold."""
    capacity = ledger.snapshot.total_kv_tokens
    if threshold is None or capacity is None:
        return None
    state = ledger.factors.global_factors
    if (holder := state.drain_holder) is not None:
        program = ledger.snapshot.program(holder)
        if program is not None and program.status is ProgramStatus.REASONING:
            if state.holder_dispatched and holder in state.active:
                return holder
            if holder in state.warm or holder in state.waiting:
                if ledger.safety_required(holder) <= capacity:
                    return holder
        state.drain_holder = None
        state.holder_dispatched = False
    now = ledger.snapshot.observed_at_monotonic_s
    for ref, since in state.queued_since.items():
        if now - since < threshold:
            continue
        program = ledger.snapshot.program(ref)
        if (
            program is not None
            and program.status is ProgramStatus.REASONING
            and ref not in state.active
            and ledger.safety_required(ref) <= capacity
        ):
            state.drain_holder = ref
            return ref
    return None


def protected_backfill_room(
    room: int, holder: int, releases: tuple[int, ...], *, usable_hbm_blocks: int | None = None
) -> int:
    """Return exclusive slack, which a backfill's footprint must be strictly below.

    If the holder is blocked, any subset of marked requests could release first.
    Preserve the first feasible release boundary in every order. The subset-sum
    bitset retains only sums below the deficit. Larger sums can only increase
    slack and do not need storage.
    """
    if room <= 0 or (usable_hbm_blocks is not None and holder > usable_hbm_blocks):
        return 0
    deficit = holder - room
    if deficit <= 0:
        return -deficit
    releases = tuple(value for value in releases if value > 0)
    total = sum(releases)
    if total <= deficit:
        return 0
    if total - min(releases) < deficit:
        return min(room, total - deficit)
    reachable = 1
    mask = (1 << deficit) - 1
    best = total - deficit
    for value in releases:
        if value >= deficit:
            best = min(best, value - deficit)
        else:
            eligible = reachable >> (deficit - value)
            if eligible:
                best = min(best, (eligible & -eligible).bit_length() - 1)
            reachable |= (reachable << value) & mask
        if best == 0:
            break
    return min(room, best)
