# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""MORI dispatch with atomic pressure relief."""

from agentinfer.scheduling.admission_outcome import AdmissionDisposition, AdmissionOutcome
from agentinfer.scheduling.domain import ProgramStatus
from agentinfer.scheduling.mori.strategy import MoriStrategy
from agentinfer.scheduling.mori_safe.config import MoriSafeConfig
from agentinfer.scheduling.mori_safe.ledger import MoriSafeLedger
from agentinfer.scheduling.transitions import ProgramPlacement, TransitionKind, TransitionRequest


class MoriSafeStrategy(MoriStrategy):
    config: MoriSafeConfig

    def on_request_arrived(self, factors, event):
        super().on_request_arrived(factors, event)
        state = factors.global_factors
        if event.program not in state.active:
            state.queued_since.setdefault(event.program, event.occurred_at_monotonic_s)
            previous = state.first_step_tokens.get(event.program, 0)
            state.first_step_tokens[event.program] = max(previous, event.field("mori_safe_first_step_tokens") or 0)

    @staticmethod
    def _remove_ready(state, ref):
        state.queued_since.pop(ref, None)
        state.first_step_tokens.pop(ref, None)

    def on_program_admitted(self, factors, event):
        super().on_program_admitted(factors, event)
        self._remove_ready(factors.global_factors, event.program)

    on_program_resumed = on_program_admitted

    def on_program_released(self, factors, event):
        super().on_program_released(factors, event)
        self._remove_ready(factors.global_factors, event.program)

    def on_program_status_changed(self, factors, event):
        if event.current_status is ProgramStatus.ACTING:
            self._remove_ready(factors.global_factors, event.program)

    def on_request_finished(self, factors, event):
        super().on_request_finished(factors, event)
        if event.current_status is ProgramStatus.ACTING:
            self._remove_ready(factors.global_factors, event.program)

    def _resume_request(self, ledger, ref, reason):
        return TransitionRequest(
            TransitionKind.RESUME, ref, reason, ledger.snapshot.backend_id, ProgramPlacement.INTERACTIVE
        )

    def _apply_plan(self, ledger, transitions, requests):
        if not transitions.apply_atomic(tuple(requests)):
            ledger.factors.global_factors.atomic_rejections += 1
            return False
        ledger.update_shared_prefix(ledger.snapshot.observed_at_monotonic_s)
        return True

    def _displacement_plan(self, ledger, victims, target):
        """Compute a complete placement plan with the fewest low-value evictions in order."""
        state = ledger.factors.global_factors
        now = ledger.snapshot.observed_at_monotonic_s
        dram = ledger.dram_room
        warm = sorted(
            (ref for ref in state.warm if ref != target),
            key=lambda ref: (self._reasoning(ledger, ref), -ledger.factors.for_program(ref).idleness(now)),
        )
        plan = []
        index = 0
        for victim in victims:
            size = ledger.factors.for_program(victim).tokens
            probe = index
            room = dram
            while room < size and probe < len(warm):
                candidate = warm[probe]
                # Preserve ready warm requests unless their own reclaim can
                # immediately be followed by a distinct safe admission.
                if self._reasoning(ledger, candidate):
                    break
                room += state.warm[candidate]
                probe += 1
            if room >= size:
                plan.extend(
                    TransitionRequest(
                        TransitionKind.PAUSE, ref, "mori_safe_reclaim_warm", placement=ProgramPlacement.INACTIVE
                    )
                    for ref in warm[index:probe]
                )
                index = probe
                dram = room - size
                placement = ProgramPlacement.ASYNC
            else:
                placement = ProgramPlacement.INACTIVE
            plan.append(TransitionRequest(TransitionKind.PAUSE, victim, "mori_safe_displace", placement=placement))
        return plan

    def _acting_candidates(self, ledger, force):
        now = ledger.snapshot.observed_at_monotonic_s
        candidates = []
        for ref in ledger.factors.global_factors.active:
            p = ledger.factors.for_program(ref)
            if self._reasoning(ledger, ref) or (p.future_credit is not None and not force):
                continue
            elapsed = max(0.0, now - p.acting_since) if p.acting_since is not None else 0
            reasoning = p.reasoning_history[-1] if p.reasoning_history else 0
            ratio = elapsed / (elapsed + reasoning) if elapsed + reasoning > 0 else 0
            if force or (p.acting_since is not None and ratio >= 0.5 and 0 <= ledger.dram_room < p.tokens):
                candidates.append((ref, ratio))
        return tuple(ref for ref, _ in sorted(candidates, key=lambda row: -row[1]))

    def _relieve(self, ledger, transitions, ordered, *, force):
        room = ledger.hbm_room
        now = ledger.snapshot.observed_at_monotonic_s
        candidates = self._acting_candidates(ledger, force)
        budgets = [room + credit for credit in ledger.release_prefixes(candidates, now)]

        for ref, _ in ordered:
            need = ledger.safety_required(ref)
            for end, budget in enumerate(budgets, 1):
                if budget >= need:
                    plan = self._displacement_plan(ledger, candidates[:end], ref)
                    plan.append(self._resume_request(ledger, ref, "mori_safe_pressure_resume"))
                    return self._apply_plan(ledger, transitions, plan)
        return None

    def _emergency(self, ledger, transitions, *, after_tick=False):
        state = ledger.factors.global_factors
        now = ledger.snapshot.observed_at_monotonic_s
        ready = self._parked_order(ledger, now)
        if not ready:
            return
        empty = not any(self._reasoning(ledger, ref) for ref in state.active)
        if any(ledger.required(ref) <= ledger.hbm_room for ref, _ in ready):
            if empty and after_tick:
                self._admit_parked(ledger, transitions, now)
            return
        self._relieve(ledger, transitions, ready, force=empty)

    def handle_scheduled_check(self, snapshot, factors, transitions):
        if snapshot.total_kv_tokens is None:
            return
        ledger = MoriSafeLedger(snapshot, factors)
        now = snapshot.observed_at_monotonic_s
        self._refresh_ledger(ledger, now)
        if not snapshot.backend_healthy:
            self._run_tick(ledger, transitions, now)
            return
        ready = self._parked_order(ledger, now)
        self._run_tick(ledger, transitions, now)
        if not any(ref in factors.global_factors.active for ref, _ in ready):
            # Legacy MORI retains its start-of-tick shared credit throughout
            # a tick. Revalidate after a legacy pause before a safety plan.
            if ready:
                ledger.update_shared_prefix(now)
                self._emergency(ledger, transitions, after_tick=True)

    def handle_admission(self, snapshot, factors, transitions, candidate):
        state = factors.global_factors
        if candidate in state.active or snapshot.total_kv_tokens is None or not snapshot.backend_healthy:
            return super().handle_admission(snapshot, factors, transitions, candidate)
        ledger = MoriSafeLedger(snapshot, factors)
        outcome = super().handle_admission(snapshot, factors, transitions, candidate)
        if outcome.disposition is AdmissionDisposition.QUEUED:
            self._emergency(ledger, transitions)
        if candidate in state.active and outcome.disposition is AdmissionDisposition.QUEUED:
            return AdmissionOutcome(
                AdmissionDisposition.ADMITTED, "mori_safe_pressure_resume", ledger.required(candidate)
            )
        return outcome

    def handle_request_completion(self, snapshot, factors, transitions, completed):
        super().handle_request_completion(snapshot, factors, transitions, completed)
        if snapshot.total_kv_tokens is not None and snapshot.backend_healthy:
            self._emergency(MoriSafeLedger(snapshot, factors), transitions)
