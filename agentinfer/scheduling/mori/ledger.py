# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""MORI budget derived from Program estimates and effective host capacities."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property

from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.mori.factors import MoriFactors
from agentinfer.scheduling.mori.layout import BUFFER_PER_PROGRAM, MoriHybridKVLayout
from agentinfer.scheduling.mori.safe.reservations import protected_backfill_room
from agentinfer.scheduling.mori.sections import EMPTY_SECTIONS, SectionSet
from agentinfer.scheduling.snapshot import SchedulingSnapshot

SHARED_PREFIX_ACTIVE_WINDOW_SECONDS = 300.0


@dataclass(frozen=True)
class MoriLedger:
    snapshot: SchedulingSnapshot
    factors: MoriFactors
    kv_layout: MoriHybridKVLayout | None = None

    @property
    def hbm_room(self) -> int | float:
        """Remaining HBM capacity in Dense tokens or Hybrid physical slots."""
        capacity = self.snapshot.total_kv_tokens
        if capacity is None:
            return float("inf")
        state = self.factors.global_factors
        if self.kv_layout is not None:
            slots, private, demand = self._active_footprint()
            return capacity - slots.size - private - self._transient_reserve(demand)
        active_tokens = sum(self.factors.for_program(ref).tokens for ref in state.active)
        return capacity - active_tokens - len(state.active) * BUFFER_PER_PROGRAM + state.shared_tokens

    @property
    def dram_room(self) -> int:
        """Remaining Host capacity in Dense tokens or Hybrid slots."""
        capacity = self.snapshot.total_dram_kv_tokens
        if self.kv_layout is not None:
            if not capacity:
                return 0
            sections, private = self.warm_footprint()
            return capacity - sections.size - private
        return capacity - sum(self.factors.global_factors.warm.values()) if capacity else 0

    @property
    def future_release(self) -> int:
        active = self.factors.global_factors.active
        if self.kv_layout is None:
            return sum(self.factors.for_program(ref).future_credit or 0 for ref in active)
        marked = {ref for ref in active if self.factors.for_program(ref).future_credit is not None}
        if not marked:
            return 0
        # Only the final boundary matters here. Recompute sharing and prefill caps
        # once for the survivors without materializing all intermediate unions.
        before = self._hbm_cost(*self._active_footprint())
        survivors = self._footprint(ref for ref in active if ref not in marked)
        return before - self._hbm_cost(*survivors)

    def required(self, ref: ProgramRef) -> int:
        """Gross per-Program charge before sharing, first-step floors and pooled prefill."""
        buffer = BUFFER_PER_PROGRAM
        if self.kv_layout is not None:
            buffer = 0 if self.is_idle(ref) else self.kv_layout.buffer_blocks
        return self.program_hbm_blocks(ref) + buffer

    def program_hbm_blocks(self, ref: ProgramRef) -> int:
        if self.kv_layout is None:
            return self.factors.for_program(ref).tokens
        full, sparse = self._attachments(ref)
        return self._hybrid_hbm_blocks(ref, full, sparse, self.is_idle(ref))

    def _hybrid_hbm_blocks(self, ref: ProgramRef, full: SectionSet, sparse: SectionSet, idle: bool) -> int:
        if idle:
            if self.factors.global_factors.full_attachments is not None:
                return full.size + sparse.size
            return self.kv_layout.dram_resident_blocks(self.factors.for_program(ref).tokens)
        # Budget the next forward from observed progress, independently of sampling limits.
        tokens = self.factors.for_program(ref).tokens
        estimate = self.kv_layout.hbm_working_set_blocks(tokens, steady_swa=True)
        predicted_full = self.kv_layout.forward_pages(tokens + 1) * self.kv_layout.full_groups
        return estimate + max(0, full.size - predicted_full) + sparse.size

    @cached_property
    def _section_cache(self) -> dict[ProgramRef, tuple[SectionSet, SectionSet]]:
        return {}

    def _sections(self, ref: ProgramRef) -> tuple[SectionSet, SectionSet] | None:
        provider = self.factors.global_factors.retained_sections
        if provider is None:
            return None
        facts = self._section_cache.get(ref)
        if facts is None:
            facts = self._section_cache[ref] = provider(ref, self.is_idle(ref))
        return facts

    def host_section(self, ref: ProgramRef) -> tuple[SectionSet, int]:
        # Only an absent provider triggers a length estimate. An empty set costs zero.
        if (facts := self._sections(ref)) is not None:
            return facts[0], 0
        return EMPTY_SECTIONS, self.kv_layout.dram_resident_blocks(self.factors.for_program(ref).retained_tokens)

    def host_footprint(self, refs: Iterable[ProgramRef]) -> tuple[SectionSet, int]:
        sections, unverified = EMPTY_SECTIONS, 0
        for ref in refs:
            slots, private = self.host_section(ref)
            sections = sections.union(slots)
            unverified += private
        return sections, unverified

    def host_commitment(self, refs: Iterable[ProgramRef]) -> int:
        sections, unverified = self.host_footprint(refs)
        return sections.size + unverified

    @cached_property
    def _warm_footprint_cache(self) -> list[tuple[tuple[ProgramRef, ...], tuple[SectionSet, int]]]:
        return []

    def warm_footprint(self) -> tuple[SectionSet, int]:
        """Reuse the Host commitment until warm membership or observed facts change."""
        warm = tuple(self.factors.global_factors.warm)
        cache = self._warm_footprint_cache
        if cache and cache[0][0] == warm:
            return cache[0][1]
        footprint = self.host_footprint(warm)
        cache[:] = [(warm, footprint)]
        return footprint

    def program_dram_blocks(self, ref: ProgramRef) -> int:
        program = self.factors.for_program(ref)
        if self.kv_layout is None:
            return program.tokens
        warm = self.factors.global_factors.warm
        if ref in warm:
            return 0
        slots, private = self.host_section(ref)
        resident, _ = self.warm_footprint()
        return private + slots.size - slots.overlap(resident)

    def warm_dram_blocks(self, ref: ProgramRef) -> int:
        tokens = self.factors.global_factors.warm[ref]
        if self.kv_layout is None:
            return tokens
        warm = self.factors.global_factors.warm
        slots, private = self.host_section(ref)
        resident, _ = self.host_footprint(item for item in warm if item != ref)
        return private + slots.size - slots.overlap(resident)

    def _prefix_credit(self, group: str) -> int:
        return self.factors.global_factors.prefix_lengths.get(group, 0)

    def is_reasoning(self, ref: ProgramRef) -> bool:
        return self.snapshot.program(ref).status is ProgramStatus.REASONING

    def is_idle(self, ref: ProgramRef) -> bool:
        view = self.snapshot.program(ref)
        return view is not None and view.status is ProgramStatus.ACTING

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
        if self.kv_layout is not None:
            self._section_cache.clear()
            self._attachment_cache.clear()
            self._footprint_cache.clear()
            self._ref_footprints.clear()
            self._warm_footprint_cache.clear()
        self.factors.global_factors.shared_tokens = self._shared_credit(now)

    def _shared_credit(self, now: float) -> int:
        if self.kv_layout is not None:
            return self._physical_sharing()
        return sum((count - 1) * self._prefix_credit(group) for group, count in self._shared_groups(now).items())

    @cached_property
    def _attachment_cache(self) -> dict[ProgramRef, tuple[SectionSet, SectionSet]]:
        return {}

    def _attachments(self, ref: ProgramRef) -> tuple[SectionSet, SectionSet]:
        attachments = self._attachment_cache.get(ref)
        if attachments is None:
            provider = self.factors.global_factors.full_attachments
            full = (
                provider(ref, self.factors.for_program(ref).native_requests, self.is_idle(ref))
                if provider is not None
                else EMPTY_SECTIONS
            )
            facts = self._sections(ref)
            attachments = self._attachment_cache[ref] = (full, facts[1] if facts is not None else EMPTY_SECTIONS)
        return attachments

    def _physical_sharing(self) -> int:
        slots, _, _ = self._active_footprint()
        active = self.factors.global_factors.active
        return sum(self._ref_footprint(ref)[0].size for ref in active) - slots.size

    def _prefill_demand(self, ref: ProgramRef) -> tuple[int, ...]:
        layout = self.kv_layout
        if layout is None or not layout.swa_transient_blocks:
            return ()
        pending = self.factors.for_program(ref).prefill_pending
        if not pending:
            return ()
        bounds = layout.swa_steady_blocks or layout.swa_window_blocks
        pages = tuple(layout.forward_pages(tokens) for tokens in pending.values())
        step = layout.swa_prefill_step_pages or layout.swa_inflight_pages or layout.swa_transient_blocks
        return tuple(sum(min(step, max(0, extent - steady)) for extent in pages) for steady in bounds)

    def _transient_reserve(self, demand: tuple[int, ...]) -> int:
        if not demand:
            return 0
        layout = self.kv_layout
        cap = layout.swa_inflight_pages or layout.swa_transient_blocks
        return min(layout.swa_transient_blocks, sum(min(cap, pages) for pages in demand))

    @cached_property
    def _ref_footprints(self) -> dict[ProgramRef, tuple[SectionSet, int, tuple[int, ...]]]:
        return {}

    def _ref_footprint(self, ref: ProgramRef) -> tuple[SectionSet, int, tuple[int, ...]]:
        footprint = self._ref_footprints.get(ref)
        if footprint is None:
            full, sparse = self._attachments(ref)
            slots = full.union(sparse)
            idle = self.is_idle(ref)
            required = self._hybrid_hbm_blocks(ref, full, sparse, idle) + (0 if idle else self.kv_layout.buffer_blocks)
            # The private charge includes estimates without page IDs and the growth buffer.
            footprint = self._ref_footprints[ref] = (slots, required - slots.size, self._prefill_demand(ref))
        return footprint

    @staticmethod
    def _add_demand(demand: tuple[int, ...], extra: tuple[int, ...]) -> tuple[int, ...]:
        if not demand or not extra:
            return demand or extra
        return tuple(a + b for a, b in zip(demand, extra, strict=True))

    def _footprint(self, refs: Iterable[ProgramRef]) -> tuple[SectionSet, int, tuple[int, ...]]:
        slots, private = EMPTY_SECTIONS, 0
        demand: tuple[int, ...] = ()
        for ref in refs:
            members, exclusive, extra = self._ref_footprint(ref)
            slots = slots.union(members)
            private += exclusive
            demand = self._add_demand(demand, extra)
        return slots, private, demand

    @cached_property
    def _footprint_cache(self) -> list[tuple[tuple[ProgramRef, ...], tuple[SectionSet, int, tuple[int, ...]]]]:
        return []

    def _active_footprint(self) -> tuple[SectionSet, int, tuple[int, ...]]:
        active = tuple(self.factors.global_factors.active)
        cache = self._footprint_cache
        if cache and cache[0][0] == active:
            return cache[0][1]
        footprint = self._footprint(active)
        cache[:] = [(active, footprint)]
        return footprint

    def _hbm_cost(self, slots: SectionSet, private: int, demand: tuple[int, ...]) -> int:
        return slots.size + private + self._transient_reserve(demand)

    def displacement_footprints(self, victims: tuple[ProgramRef, ...]) -> list[tuple[int, SectionSet, tuple[int, ...]]]:
        """Return net released slots and remaining membership at each victim boundary."""
        active_slots, active_private, active_demand = self._active_footprint()
        before = active_slots.size + active_private + self._transient_reserve(active_demand)
        active = self.factors.global_factors.active
        removed = set(victims)
        slots, private, demand = self._footprint(ref for ref in active if ref not in removed)
        suffixes = []
        for ref in reversed(victims):
            reserve = self._transient_reserve(demand)
            suffixes.append((before - slots.size - private - reserve, slots, demand))
            members, exclusive, extra = self._ref_footprint(ref)
            slots = slots.union(members)
            private += exclusive
            demand = self._add_demand(demand, extra)
        suffixes.reverse()
        return suffixes

    def release_prefixes(self, victims: tuple[ProgramRef, ...], now: float) -> Iterator[int]:
        """Account for shared prefix credits that disappear with victims."""
        if self.kv_layout is not None:
            for released, _, _ in self.displacement_footprints(victims):
                yield released
            return
        groups = self._shared_groups(now)
        credit = 0
        for ref in victims:
            credit += self.required(ref)
            group = self._shared_group(ref, now)
            if group is not None:
                if groups[group] > 1:
                    credit -= self._prefix_credit(group)
                groups[group] -= 1
            yield credit

    def safety_required(self, ref: ProgramRef) -> int:
        return max(self.required(ref), self.factors.global_factors.first_step_tokens.get(ref, 0))

    def admission_blocks(self, ref: ProgramRef, *, displaced: tuple[ProgramRef, ...] = ()) -> int:
        if self.kv_layout is None or ref in self.factors.global_factors.active and ref not in displaced:
            return self.safety_required(ref)
        if displaced:
            _, slots, demand = self.displacement_footprints(displaced)[-1]
        else:
            slots, _, demand = self._active_footprint()
        return self.admission_delta(ref, slots, demand)

    def admission_delta(self, ref: ProgramRef, slots: SectionSet, demand: tuple[int, ...]) -> int:
        """Net additional HBM slots relative to this resident set and its prefill demand."""
        members, private, extra = self._ref_footprint(ref)
        need = max(members.size + private, self.factors.global_factors.first_step_tokens.get(ref, 0))
        if extra:
            need += self._transient_reserve(self._add_demand(demand, extra)) - self._transient_reserve(demand)
        return need - slots.overlap(members) if members.size else need

    def backfill_room(
        self, holder: ProgramRef, *, room: int | float | None = None, holder_need: int | None = None
    ) -> int:
        state = self.factors.global_factors
        room = self.hbm_room if room is None else room
        need = self.safety_required(holder)
        if state.holder_dispatched and state.drain_holder == holder:
            # Active Programs already contribute their ordinary charge.
            return max(0, int(room) - (need - self.required(holder)))
        # Physical sharing of unfinished requests can make the net release
        # order-dependent. In that case use only present, unpledged room.
        releases = ()
        if (self.kv_layout is None and state.shared_tokens == 0) or (
            self.kv_layout is not None
            and not self._physical_sharing()
            and not self._transient_reserve(self._active_footprint()[2])
        ):
            releases = tuple(
                self.required(ref) for ref in state.active if self.factors.for_program(ref).future_credit is not None
            )
        if self.kv_layout is not None and room == float("inf"):
            return 0
        if holder_need is None:
            holder_need = self.safety_required(holder) if self.kv_layout is None else self.admission_blocks(holder)
        return protected_backfill_room(
            int(room),
            holder_need,
            releases,
            usable_hbm_blocks=self.snapshot.total_kv_tokens if self.kv_layout is not None else None,
        )
