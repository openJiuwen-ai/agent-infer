# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Plan atomically applied Program placements under KV pressure."""

from collections.abc import Sequence

from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.mori.ledger import MoriLedger
from agentinfer.scheduling.mori.sections import EMPTY_SECTIONS
from agentinfer.scheduling.transitions import ProgramPlacement, TransitionController, TransitionKind, TransitionRequest


def displacement_plan(
    ledger: MoriLedger, victims: tuple[ProgramRef, ...], target: ProgramRef
) -> list[TransitionRequest]:
    """Find the host or inactive placement for each victim in order."""
    state = ledger.factors.global_factors
    now = ledger.snapshot.observed_at_monotonic_s
    hybrid = ledger.kv_layout is not None
    dram = 0 if hybrid else ledger.dram_room
    warm = [ref for ref in state.warm if ref != target]

    def priority(ref: ProgramRef) -> tuple[bool, float]:
        return ledger.is_reasoning(ref), -ledger.factors.for_program(ref).idleness(now)

    plan: list[TransitionRequest] = []
    index = 0
    retained, private = EMPTY_SECTIONS, 0
    if hybrid:
        occupied = ledger.host_footprint(warm) if target in state.warm else ledger.warm_footprint()
        suffixes = [occupied]
        capacity = ledger.snapshot.total_dram_kv_tokens or 0
    else:
        warm.sort(key=priority)
    for victim in victims:
        if hybrid:
            slots, extra = ledger.host_section(victim)
            added = retained.union(slots)
            warm_slots, warm_private = suffixes[index]
            size = 0
            room = (
                capacity - (added.size + warm_slots.size - added.overlap(warm_slots)) - private - extra - warm_private
            )
        else:
            size = ledger.program_dram_blocks(victim)
            room = dram
        probe = index
        if hybrid and room < size and warm and len(suffixes) == 1:
            # Most placements fit without reclaiming warm commitments.
            warm.sort(key=priority)
            suffixes = [(EMPTY_SECTIONS, 0)]
            for ref in reversed(warm):
                warm_members, warm_extra = ledger.host_section(ref)
                suffix, unverified = suffixes[-1]
                suffixes.append((suffix.union(warm_members), unverified + warm_extra))
            suffixes.reverse()
        while room < size and probe < len(warm):
            candidate = warm[probe]
            # Preserve ready warm requests unless their own reclaim can
            # immediately be followed by a distinct safe admission.
            if ledger.is_reasoning(candidate):
                break
            probe += 1
            if hybrid:
                warm_slots, warm_private = suffixes[probe]
                room = (
                    capacity
                    - (added.size + warm_slots.size - added.overlap(warm_slots))
                    - private
                    - extra
                    - warm_private
                )
            else:
                room += ledger.warm_dram_blocks(candidate)
        if room >= size:
            plan.extend(
                TransitionRequest(
                    TransitionKind.PAUSE, ref, "mori_safe_reclaim_warm", placement=ProgramPlacement.INACTIVE
                )
                for ref in warm[index:probe]
            )
            if hybrid:
                retained = added
                private += extra
            index = probe
            dram = room - size
            placement = ProgramPlacement.ASYNC
        else:
            placement = ProgramPlacement.INACTIVE
        plan.append(TransitionRequest(TransitionKind.PAUSE, victim, "mori_safe_displace", placement=placement))
    return plan


def _acting_candidates(ledger: MoriLedger, force: bool) -> tuple[ProgramRef, ...]:
    now = ledger.snapshot.observed_at_monotonic_s
    force = force and ledger.kv_layout is None
    room = ledger.dram_room
    candidates = []
    for ref in ledger.factors.global_factors.active:
        program = ledger.factors.for_program(ref)
        if not ledger.is_idle(ref) or (program.future_credit is not None and not force):
            continue
        ratio = program.acting_ratio(now)
        if force or (
            program.acting_since is not None
            and ratio >= 0.5
            and room >= 0
            and (ledger.kv_layout is not None or room < ledger.program_dram_blocks(ref))
        ):
            candidates.append((ref, ratio))
    return tuple(ref for ref, _ in sorted(candidates, key=lambda row: -row[1]))


def pressure_relief_plan(
    ledger: MoriLedger,
    ordered: Sequence[tuple[ProgramRef, str]],
    *,
    force: bool,
    holder: ProgramRef | None = None,
) -> list[TransitionRequest] | None:
    """Find the first eligible resume and the smallest prefix of victims it needs."""
    room = ledger.hbm_room
    now = ledger.snapshot.observed_at_monotonic_s
    candidates = _acting_candidates(ledger, force)
    hybrid = ledger.kv_layout is not None
    footprints = ledger.displacement_footprints(candidates) if hybrid else ()
    credits = (row[0] for row in footprints) if hybrid else ledger.release_prefixes(candidates, now)
    budgets = []
    for index, credit in enumerate(credits):
        projected = room + credit
        if holder is not None:
            holder_need = ledger.admission_delta(holder, *footprints[index][1:]) if hybrid else None
            projected = ledger.backfill_room(holder, room=projected, holder_need=holder_need) - 1
        budgets.append(projected)
    if not budgets:
        return None
    largest_budget = max(budgets)
    for ref, _ in ordered:
        if ref == holder or (hybrid and ledger.admission_blocks(ref) > largest_budget):
            continue
        for end, budget in enumerate(budgets, 1):
            if hybrid:
                _, slots, demand = footprints[end - 1]
                need = ledger.admission_delta(ref, slots, demand)
            else:
                need = ledger.admission_blocks(ref, displaced=candidates[:end])
            if budget >= need:
                plan = displacement_plan(ledger, candidates[:end], ref)
                reason = "mori_safe_protected_backfill" if holder is not None else "mori_safe_pressure_resume"
                plan.append(
                    TransitionRequest(
                        TransitionKind.RESUME, ref, reason, ledger.snapshot.backend_id, ProgramPlacement.INTERACTIVE
                    )
                )
                return plan
    return None


def apply_placement_plan(
    ledger: MoriLedger, transitions: TransitionController, requests: Sequence[TransitionRequest]
) -> bool:
    if not transitions.apply_atomic(tuple(requests)):
        ledger.factors.global_factors.atomic_rejections += 1
        return False
    ledger.update_shared_prefix(ledger.snapshot.observed_at_monotonic_s)
    return True
