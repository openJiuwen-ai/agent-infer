# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""ThunderAgent MORI Program rules for one embedded capacity domain."""

from agentinfer.scheduling.admission_outcome import AdmissionDisposition, AdmissionOutcome
from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.events import SchedulingEvent
from agentinfer.scheduling.mori.config import MoriConfig
from agentinfer.scheduling.mori.factors import MoriFactors, MoriGlobalFactors, MoriProgramFactors
from agentinfer.scheduling.mori.ledger import MoriLedger
from agentinfer.scheduling.mori.safe.relief import apply_placement_plan, displacement_plan, pressure_relief_plan
from agentinfer.scheduling.mori.safe.reservations import age_holder
from agentinfer.scheduling.snapshot import SchedulingSnapshot
from agentinfer.scheduling.strategy import SchedulingStrategy
from agentinfer.scheduling.transitions import ProgramPlacement, TransitionController, TransitionKind, TransitionRequest


class MoriStrategy(SchedulingStrategy[MoriGlobalFactors, MoriProgramFactors]):
    """Place Programs using ThunderAgent arrival, usage, and periodic rules."""

    observes_request_arrivals = True
    host_driven_checks = True
    resolve_marked_pause = True

    def __init__(self, config: MoriConfig) -> None:
        self.config = config

    def ledger(self, snapshot: SchedulingSnapshot, factors: MoriFactors) -> MoriLedger:
        return MoriLedger(snapshot, factors, self.config.kv_layout)

    def on_request_arrived(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Port ThunderAgent update_program_before_request bookkeeping to an API arrival event."""
        ref = event.program
        program = factors.for_program(ref)
        if program is None:
            program = MoriProgramFactors(prefix_group=str(event.field("prefix_group") or ""))
            factors.set_program_factors(ref, program)
        program.steps += 1
        context_chars = event.field("context_chars")
        program.context_chars = int(context_chars or 0)
        if self.config.kv_layout is not None:
            prompt = int(event.field("prompt_tokens"))
            if event.previous_status is ProgramStatus.REASONING:
                prompt = max(prompt, program.tokens)
            program.tokens = prompt
            if (native_id := event.field("mori_native_request_id")) is not None:
                program.prefill_pending[native_id] = int(event.field("prompt_tokens"))
                program.native_requests.add(native_id)
        elif context_chars is None:
            program.tokens = max(0, int(event.field("prompt_tokens")))
        else:
            program.tokens = int(program.context_chars / factors.global_factors.char_to_token_ratio)
        now = event.occurred_at_monotonic_s
        preparation_ns = event.field("frontend_preparation_ns")
        since = program.acting_since
        if program.steps == 1:
            # The first ADD of a reused name has no earlier boundary in this generation.
            since = None if ref.generation else 0.0
        if preparation_ns is None:
            # Hosts without ingress timing start the latest arrival's reasoning at dispatch.
            program.reasoning_since = None
        elif since is not None:
            ingress = now - int(preparation_ns) / 1e9
            if since <= ingress <= now:
                now = ingress
                program.reasoning_since = ingress
        program.start_reasoning(now)
        state = factors.global_factors
        if self.config.relief_enabled and (ref not in state.active or self.config.kv_layout is not None):
            state.queued_since.setdefault(ref, event.occurred_at_monotonic_s)
            previous = state.first_step_tokens.get(ref, 0)
            state.first_step_tokens[ref] = max(previous, event.field("mori_safe_first_step_tokens") or 0)

    def on_request_progress(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Port ThunderAgent update_program_tokens_streaming to the shared event stream."""
        program = factors.for_program(event.program)
        if program is not None:
            program.tokens += int(event.field("delta"))

    def on_request_finished(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Port ThunderAgent usage accounting, including its first cached sample per Program."""
        self._record_request_usage(factors, event)
        if self.config.relief_enabled and event.current_status is ProgramStatus.ACTING:
            self._clear_ready(factors.global_factors, event.program)

    def _record_request_usage(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        program = factors.for_program(event.program)
        if program is None:
            return
        if event.current_status is ProgramStatus.ACTING:
            program.finish_reasoning(event.occurred_at_monotonic_s)
        total = event.field("reported_total_tokens")
        if total is None:
            return
        if self.config.kv_layout is None or event.current_status is ProgramStatus.ACTING:
            program.tokens = int(total)
        if self.config.kv_layout is not None:
            program.retained_tokens = int(total)
        prompt = int(event.field("prompt_tokens"))
        state = factors.global_factors
        if prompt > 0 and program.context_chars > 0:
            sample = program.context_chars / prompt
            state.char_to_token_ratio = (
                0.2 * sample + 0.8 * state.char_to_token_ratio if state.ratio_initialized else sample
            )
            state.ratio_initialized = True
        if program.prefix_group and not program.sampled_prefix:
            program.sampled_prefix = True
            cached = int(event.field("cached_prefix_tokens"))
            if cached > state.prefix_lengths.get(program.prefix_group, 0):
                state.prefix_lengths[program.prefix_group] = cached

    def on_program_admitted(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Mirror ThunderAgent _promote_to_running after the shared Runtime commits admission."""
        ref = event.program
        program = factors.for_program(ref)
        state = factors.global_factors
        if ref not in state.active:
            state.active[ref] = None
            state.warm.pop(ref, None)
            state.waiting.pop(ref, None)
        if program.reasoning_since is None:
            program.reasoning_since = event.occurred_at_monotonic_s
        if self.config.relief_enabled:
            if state.drain_holder == ref:
                state.holder_dispatched = True
            else:
                self._clear_ready(state, ref)

    on_program_resumed = on_program_admitted

    def on_program_paused(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Mirror ThunderAgent warm and waiting queue changes on a committed transition."""
        ref = event.program
        program = factors.for_program(ref)
        state = factors.global_factors
        state.active.pop(ref, None)
        state.warm.pop(ref, None)
        state.waiting.pop(ref, None)
        program.future_credit = None
        state.drain_marks.pop(ref, None)
        if event.field("placement") == ProgramPlacement.ASYNC.value:
            state.warm[ref] = program.tokens if self.config.kv_layout is None else program.retained_tokens
        else:
            state.waiting[ref] = None

    def on_program_released(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Drop the MORI indexes when the shared Runtime releases a Program."""
        state = factors.global_factors
        state.active.pop(event.program, None)
        state.warm.pop(event.program, None)
        state.waiting.pop(event.program, None)
        factors.remove_program_factors(event.program)
        state.drain_marks.pop(event.program, None)
        if self.config.relief_enabled:
            self._clear_ready(state, event.program)

    def on_program_status_changed(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        if self.config.relief_enabled and event.current_status is ProgramStatus.ACTING:
            self._clear_ready(factors.global_factors, event.program)

    def native_first_step(self, factors: MoriFactors, ref: ProgramRef) -> None:
        state = factors.global_factors
        if state.drain_holder == ref and state.holder_dispatched:
            self._clear_ready(state, ref)

    @staticmethod
    def _clear_ready(state: MoriGlobalFactors, ref: ProgramRef) -> None:
        state.queued_since.pop(ref, None)
        state.first_step_tokens.pop(ref, None)
        if state.drain_holder == ref:
            state.drain_holder = None
            state.holder_dispatched = False

    def _current_holder(self, ledger: MoriLedger, transitions: TransitionController) -> ProgramRef | None:
        holder = age_holder(ledger, self.config.aging_threshold_s)
        self._clear_obsolete_drain_marks(ledger, transitions)
        return holder

    def _clear_obsolete_drain_marks(self, ledger: MoriLedger, transitions: TransitionController) -> None:
        state = ledger.factors.global_factors
        for ref, owner in tuple(state.drain_marks.items()):
            if owner != state.drain_holder or state.holder_dispatched:
                self._clear_pause_mark(ledger, transitions, ref)

    def _clear_pause_mark(self, ledger: MoriLedger, transitions: TransitionController, ref: ProgramRef) -> None:
        self._apply(transitions, TransitionKind.CLEAR_PAUSE_MARK, ref, "mori_complete_mark")
        ledger.factors.for_program(ref).future_credit = None
        ledger.factors.global_factors.drain_marks.pop(ref, None)

    def _can_fit_first_step(self, ledger: MoriLedger, ref: ProgramRef) -> bool:
        capacity = ledger.snapshot.total_kv_tokens
        return self.config.aging_threshold_s is None or capacity is None or ledger.safety_required(ref) <= capacity

    def handle_admission(
        self,
        snapshot: SchedulingSnapshot,
        factors: MoriFactors,
        transitions: TransitionController,
        candidate: ProgramRef,
    ) -> AdmissionOutcome:
        """Port ThunderAgent arrival promotion and new-Program selection to one rank.

        The Runtime owns queue and admission state, so this hook requests typed
        transitions at the original decision points.
        """
        ledger = self.ledger(snapshot, factors)
        state = factors.global_factors
        if (
            not self.config.relief_enabled
            or candidate in state.active
            or snapshot.total_kv_tokens is None
            or not snapshot.backend_healthy
        ):
            return self._admit_arrival(ledger, transitions, candidate)
        if holder := self._current_holder(ledger, transitions):
            self._queue(ledger, transitions, candidate)
            self._drain(ledger, transitions, holder)
            outcome = AdmissionOutcome(AdmissionDisposition.QUEUED, "mori_queued", ledger.required(candidate))
        else:
            outcome = self._admit_arrival(ledger, transitions, candidate)
            if outcome.disposition is AdmissionDisposition.QUEUED:
                self._emergency(ledger, transitions)
        if candidate in state.active and outcome.disposition is AdmissionDisposition.QUEUED:
            return AdmissionOutcome(
                AdmissionDisposition.ADMITTED, "mori_safe_pressure_resume", ledger.required(candidate)
            )
        return outcome

    def _admit_arrival(
        self, ledger: MoriLedger, transitions: TransitionController, candidate: ProgramRef
    ) -> AdmissionOutcome:
        snapshot = ledger.snapshot
        factors = ledger.factors
        state = factors.global_factors
        program = factors.for_program(candidate)
        required = ledger.required(candidate)
        need = required if ledger.kv_layout is None else ledger.admission_blocks(candidate)
        if candidate in state.active:
            if ledger.kv_layout is not None and ledger.hbm_room < need - required:
                placement = (
                    ProgramPlacement.ASYNC
                    if ledger.dram_room >= ledger.program_dram_blocks(candidate)
                    else ProgramPlacement.INACTIVE
                )
                result = transitions.apply(
                    TransitionRequest(TransitionKind.PAUSE, candidate, "mori_reentry_capacity", placement=placement)
                )
                if result.applied:
                    return self._queue(ledger, transitions, candidate)
            if program.reasoning_since is None:
                program.reasoning_since = snapshot.observed_at_monotonic_s
            return AdmissionOutcome(AdmissionDisposition.ADMITTED, "mori_active", required)
        if not self._can_fit_first_step(ledger, candidate):
            return self._queue(ledger, transitions, candidate)
        if candidate in state.warm and snapshot.total_kv_tokens is not None and ledger.hbm_room >= need:
            self._resume(ledger, transitions, candidate, "mori_warm_arrival")
            return AdmissionOutcome(AdmissionDisposition.ADMITTED, "mori_warm_arrival", required)
        if (
            candidate not in state.warm
            and candidate not in state.waiting
            and snapshot.backend_healthy
            and snapshot.total_kv_tokens is not None
            and ledger.hbm_room >= need
            and not any(
                ref != candidate
                and ledger.is_reasoning(ref)
                and (ref in state.warm or factors.for_program(ref).steps > 1)
                and self._can_fit_first_step(ledger, ref)
                and (ledger.required(ref) if ledger.kv_layout is None else ledger.admission_blocks(ref))
                <= ledger.hbm_room
                for ref in (*state.warm, *state.waiting)
            )
        ):
            self._apply(transitions, TransitionKind.ADMIT, candidate, "mori_new", snapshot.backend_id)
            return AdmissionOutcome(AdmissionDisposition.ADMITTED, "mori_new", required)
        return self._queue(ledger, transitions, candidate)

    def _queue(self, ledger, transitions, candidate):
        # Parked time ends ACTING, then the actual promotion starts REASONING.
        state = ledger.factors.global_factors
        program = ledger.factors.for_program(candidate)
        program.reasoning_since = None
        if candidate not in state.warm:
            state.waiting.setdefault(candidate, None)
        self._apply(transitions, TransitionKind.QUEUE, candidate, "mori_queued")
        return AdmissionOutcome(AdmissionDisposition.QUEUED, "mori_queued", ledger.required(candidate))

    def schedule_resume(self, snapshot, strategy_factors, transitions) -> None:
        """Resume runs inside the ordered MORI tick."""

    def repair_capacity(self, snapshot, strategy_factors, transitions) -> None:
        """Capacity repair runs inside the ordered MORI tick."""

    def handle_request_completion(self, snapshot, strategy_factors, transitions, completed) -> None:
        """Port ThunderAgent _clear_mark_and_pause and _place_off_gpu to Runtime transitions."""
        ledger = self.ledger(snapshot, strategy_factors)
        if not self.config.relief_enabled or snapshot.total_kv_tokens is None or not snapshot.backend_healthy:
            self._complete_marked(ledger, transitions, completed)
            return

        if ledger.kv_layout is not None:
            ledger.update_shared_prefix(snapshot.observed_at_monotonic_s)
        holder = self._current_holder(ledger, transitions)
        state = strategy_factors.global_factors
        if holder is not None and state.drain_marks.get(completed) == holder and not ledger.is_reasoning(completed):
            if not apply_placement_plan(ledger, transitions, displacement_plan(ledger, (completed,), holder)):
                # The finished request cannot supply deferred credit after
                # the cache refuses its placement. Reassess ordinary overflow.
                self._complete_marked(ledger, transitions, completed)
                ledger.update_shared_prefix(snapshot.observed_at_monotonic_s)
                self._repair_hbm(ledger, transitions, snapshot.observed_at_monotonic_s)
                return
        else:
            self._complete_marked(ledger, transitions, completed)
        if holder:
            self._drain(ledger, transitions, holder)
        else:
            if ledger.kv_layout is not None:
                now = snapshot.observed_at_monotonic_s
                self._displace_idle(ledger, transitions, now)
                self._admit_parked(ledger, transitions, now)
            self._emergency(ledger, transitions)

    def _complete_marked(self, ledger: MoriLedger, transitions: TransitionController, completed: ProgramRef) -> None:
        program = ledger.factors.for_program(completed)
        if program.future_credit is None or not ledger.is_idle(completed):
            return
        self._clear_pause_mark(ledger, transitions, completed)
        if ledger.dram_room >= ledger.program_dram_blocks(completed):
            self._pause(transitions, completed, ProgramPlacement.ASYNC, "mori_complete_warm")
        else:
            room = ledger.hbm_room
            freed = room + (
                ledger.required(completed)
                if ledger.kv_layout is None
                else next(ledger.release_prefixes((completed,), ledger.snapshot.observed_at_monotonic_s))
            )
            if room < 0 or any(room < need <= freed for need in self._parked_demand(ledger)):
                self._pause(transitions, completed, ProgramPlacement.INACTIVE, "mori_complete_waiting")

    def handle_scheduled_check(self, snapshot, strategy_factors, transitions) -> None:
        """Port ThunderAgent _scheduled_check with one rank and local capacity observations."""
        if snapshot.total_kv_tokens is None:
            return
        ledger = self.ledger(snapshot, strategy_factors)
        now = snapshot.observed_at_monotonic_s
        self._refresh_ledger(ledger, now)
        if not self.config.relief_enabled or not snapshot.backend_healthy:
            self._run_tick(ledger, transitions, now)
            return
        if holder := self._current_holder(ledger, transitions):
            self._drain(ledger, transitions, holder)
            return
        ready = self._parked_order(ledger, now)
        state = strategy_factors.global_factors
        placements = (tuple(state.active), tuple(state.warm)) if ledger.kv_layout is not None and ready else None
        self._run_tick(ledger, transitions, now)
        if ready and not any(ref in state.active for ref, _ in ready):
            # Legacy MORI retains its start-of-tick shared credit throughout
            # a tick. Revalidate after a legacy pause before a safety plan.
            if placements is None or placements != (tuple(state.active), tuple(state.warm)):
                ledger.update_shared_prefix(now)
            self._emergency(ledger, transitions, after_tick=True)

    def _refresh_ledger(self, ledger, now):
        ledger.update_shared_prefix(now)
        if ledger.kv_layout is not None:
            return
        strategy_factors = ledger.factors
        state = strategy_factors.global_factors
        for ref in (*state.warm, *state.waiting):
            program = strategy_factors.for_program(ref)
            if ledger.is_reasoning(ref) and program.reasoning_since is None and program.context_chars > 0:
                program.tokens = int(program.context_chars / state.char_to_token_ratio)

    def _run_tick(self, ledger, transitions, now):
        self._displace_idle(ledger, transitions, now)
        self._admit_parked(ledger, transitions, now)
        self._repair_hbm(ledger, transitions, now)
        self._repair_dram(ledger, transitions, now)

    def _displace_idle(self, ledger: MoriLedger, transitions: TransitionController, now: float) -> None:
        """Port ThunderAgent _step_idle_displacement, including its DRAM prerequisite and quota."""
        demand = self._parked_demand(ledger)
        if not demand:
            return
        need = max(demand)
        candidates = []
        for ref in ledger.factors.global_factors.active:
            program = ledger.factors.for_program(ref)
            if not ledger.is_idle(ref) or program.acting_since is None or program.future_credit is not None:
                continue
            score = program.acting_ratio(now)
            if score >= 0.5:
                candidates.append((ref, score))
        quota = max(1, len(candidates) // 2)
        for ref, _ in sorted(candidates, key=lambda candidate: -candidate[1]):
            if quota == 0 or ledger.hbm_room >= need:
                break
            if ledger.dram_room >= ledger.program_dram_blocks(ref):
                self._pause(transitions, ref, ProgramPlacement.ASYNC, "mori_idle_displacement")
                quota -= 1

    def _admit_parked(self, ledger: MoriLedger, transitions: TransitionController, now: float) -> None:
        """Port the two ordered ThunderAgent WARM and WAITING admission phases."""
        for ref, reason in self._parked_order(ledger, now):
            need = ledger.required(ref) if ledger.kv_layout is None else ledger.admission_blocks(ref)
            if ledger.hbm_room >= need:
                self._resume(ledger, transitions, ref, reason)

    def _parked_order(self, ledger, now):
        state = ledger.factors.global_factors
        warm = sorted(
            (ref for ref in state.warm if ledger.is_reasoning(ref) and self._can_fit_first_step(ledger, ref)),
            key=lambda ref: ledger.factors.for_program(ref).idleness(now),
        )
        returning: list[ProgramRef] = []
        new: list[ProgramRef] = []
        for ref in state.waiting:
            if ledger.is_reasoning(ref) and self._can_fit_first_step(ledger, ref):
                (new if ledger.factors.for_program(ref).steps <= 1 else returning).append(ref)
        returning.sort(key=lambda ref: ledger.factors.for_program(ref).idleness(now))
        returners = [(ref, "mori_admit_warm") for ref in warm] + [(ref, "mori_admit_waiting") for ref in returning]
        new.sort(key=ledger.required if ledger.kv_layout is None else ledger.admission_blocks)
        return returners + [(ref, "mori_admit_waiting") for ref in new]

    def _repair_hbm(self, ledger: MoriLedger, transitions: TransitionController, now: float) -> None:
        """Port ThunderAgent GPU overflow and victim selection with deferred HBM credit."""
        state = ledger.factors.global_factors
        while ledger.hbm_room + ledger.future_release < 0:
            candidates = [
                ref
                for ref in state.active
                if (
                    ledger.is_idle(ref)
                    and (ledger.kv_layout is None or ledger.factors.for_program(ref).acting_ratio(now) >= 0.5)
                )
                or (ledger.is_reasoning(ref) and ledger.factors.for_program(ref).future_credit is None)
            ]
            if not candidates:
                break
            ref = min(
                candidates,
                key=lambda ref: (ledger.is_reasoning(ref), -ledger.factors.for_program(ref).idleness(now)),
            )
            program = ledger.factors.for_program(ref)
            if ledger.is_reasoning(ref):
                self._apply(transitions, TransitionKind.MARK_FOR_PAUSE, ref, "mori_hbm_deferred")
                program.future_credit = program.tokens if ledger.kv_layout is None else ledger.required(ref)
                continue
            placement = (
                ProgramPlacement.ASYNC
                if ledger.dram_room >= ledger.program_dram_blocks(ref)
                else ProgramPlacement.INACTIVE
            )
            self._pause(transitions, ref, placement, "mori_hbm_overflow")

    def _repair_dram(self, ledger: MoriLedger, transitions: TransitionController, now: float) -> None:
        """Port ThunderAgent CPU overflow by updating the already parked Program's placement."""
        state = ledger.factors.global_factors
        while ledger.dram_room < 0 and state.warm:
            ref = min(
                state.warm,
                key=lambda ref: (ledger.is_reasoning(ref), -ledger.factors.for_program(ref).idleness(now)),
            )
            self._pause(transitions, ref, ProgramPlacement.INACTIVE, "mori_dram_overflow")

    def _parked_demand(self, ledger: MoriLedger) -> list[int]:
        state = ledger.factors.global_factors
        need = ledger.required if ledger.kv_layout is None else ledger.admission_blocks
        return [
            need(ref)
            for ref in (*state.warm, *state.waiting)
            if ledger.is_reasoning(ref) and self._can_fit_first_step(ledger, ref)
        ]

    def _emergency(self, ledger: MoriLedger, transitions: TransitionController, *, after_tick: bool = False) -> None:
        now = ledger.snapshot.observed_at_monotonic_s
        ready = self._parked_order(ledger, now)
        if not ready:
            return
        empty = all(ledger.is_idle(ref) for ref in ledger.factors.global_factors.active)
        need_fn = ledger.required if ledger.kv_layout is None else ledger.admission_blocks
        if any(need_fn(ref) <= ledger.hbm_room for ref, _ in ready):
            if ledger.kv_layout is not None or (empty and after_tick):
                self._admit_parked(ledger, transitions, now)
            return
        plan = pressure_relief_plan(ledger, ready, force=empty)
        if plan is not None:
            apply_placement_plan(ledger, transitions, plan)

    def _drain(self, ledger: MoriLedger, transitions: TransitionController, holder: ProgramRef) -> None:
        state = ledger.factors.global_factors
        now = ledger.snapshot.observed_at_monotonic_s
        ordered = self._parked_order(ledger, now)
        if state.holder_dispatched:
            # The allocator owns the reservation until its first compute
            # commit. Other Programs can still use headroom charged after it.
            for ref, reason in ordered:
                if ledger.safety_required(ref) < ledger.backfill_room(holder):
                    self._resume(ledger, transitions, ref, reason)
            return

        need = ledger.safety_required(holder)
        if need <= ledger.hbm_room:
            self._resume(ledger, transitions, holder, "mori_safe_drain_holder")
            self._clear_obsolete_drain_marks(ledger, transitions)
            return
        plan = pressure_relief_plan(ledger, [(holder, "")], force=True)
        if plan is not None:
            if apply_placement_plan(ledger, transitions, plan):
                self._clear_obsolete_drain_marks(ledger, transitions)
            return
        for ref in state.active:
            if ledger.hbm_room + ledger.future_release >= need:
                break
            program = ledger.factors.for_program(ref)
            if ledger.is_reasoning(ref) and program.future_credit is None:
                result = transitions.apply(TransitionRequest(TransitionKind.MARK_FOR_PAUSE, ref, "mori_safe_drain"))
                if result.applied:
                    program.future_credit = ledger.required(ref)
                    state.drain_marks[ref] = holder
        for ref, _ in ordered:
            if ref != holder and ledger.safety_required(ref) < ledger.backfill_room(holder):
                self._resume(ledger, transitions, ref, "mori_safe_protected_backfill")
        # Preserve the holder's release boundary when filling unpledged space.
        remaining = [(ref, reason) for ref, reason in ordered if ref not in state.active]
        plan = pressure_relief_plan(ledger, remaining, force=True, holder=holder)
        if plan is not None:
            apply_placement_plan(ledger, transitions, plan)

    def _resume(self, ledger, transitions, ref, reason) -> None:
        """Emit the local equivalent of a ThunderAgent INTERACTIVE mark."""
        self._apply(
            transitions, TransitionKind.RESUME, ref, reason, ledger.snapshot.backend_id, ProgramPlacement.INTERACTIVE
        )

    def _pause(self, transitions, ref, placement, reason) -> None:
        """Carry ThunderAgent ASYNC or INACTIVE placement on the shared pause transition."""
        self._apply(transitions, TransitionKind.PAUSE, ref, reason, placement=placement)

    @staticmethod
    def _apply(transitions, kind, ref, reason, backend_id=None, placement=None) -> None:
        result = transitions.apply(TransitionRequest(kind, ref, reason, backend_id, placement))
        if not result.applied:
            raise RuntimeError(f"MORI transition {kind.value} rejected for {ref}: {result.reason}")
