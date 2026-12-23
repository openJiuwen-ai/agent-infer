# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Opt-in vLLM 0.35 hooks for the single-engine, single-node AgentX benchmark.

Call install from the benchmark's import loader after each target module loads.
All timestamps are host monotonic nanoseconds. Only transitions, first attempts
and successful admissions are logged, even for repeatedly blocked requests.
"""

from time import monotonic_ns as now

TARGETS = {
    "vllm.v1.core.sched.scheduler",
    "vllm.v1.core.kv_cache_manager",
    "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler",
    "vllm.v1.worker.gpu_worker",
    "agentinfer.agentcache.saria.saria_worker",
    "agentinfer.agentcache.saria.saria_vllm",
}


class Admission:
    def __init__(self):
        self.reason = "queue"
        self.start = now()
        self.attempts = self.lookups = self.allocations = self.failures = 0
        self.local_ns = self.external_ns = self.alloc_ns = 0
        self.blocker = None
        self.pending_write = False


waiting: dict[str, Admission] = {}
denied: dict[str, str] = {}
remaining: dict[str, int] = {}


def transition(emit, rid, reason, blocker=None):
    state = waiting[rid]
    if (state.reason, state.blocker) == (reason, blocker):
        return
    t = now()
    emit("wait_span", rid, reason=state.reason, blocker=state.blocker, start_ns=state.start, end_ns=t)
    state.reason, state.start, state.blocker = reason, t, blocker


def install(module, wrap, emit):
    def enqueue(original, self, request, *args, **kw):
        result = original(self, request, *args, **kw)
        rid = request.request_id
        waiting[rid] = Admission()
        emit("scheduler_enqueue", rid, tokens=request.num_prompt_tokens, preemptions=request.num_preemptions)
        return result

    def attempt(original, self, request):
        rid = request.request_id
        state = waiting.get(rid)
        if state and not state.attempts:
            emit("schedule_attempt", rid, step=self.current_step, running=len(self.running))
        if state:
            state.attempts += 1
        return original(self, request)

    def local(original, self, request, *args, **kw):
        rid = request.request_id
        state = waiting.get(rid)
        t = now()
        result = original(self, request, *args, **kw)
        if state:
            state.local_ns += now() - t
            state.lookups += 1
            if state.lookups == 1:
                emit("hbm_lookup", rid, start_ns=t, tokens=result[1])
        return result

    def maximal(original, self, *args, **kw):
        result = original(self, *args, **kw)
        if result is None:
            ctx = args[1] if len(args) > 1 else kw["req_context"]
            if ctx.req_id in waiting:
                waiting[ctx.req_id].pending_write = True
        return result

    def external(original, self, request, num_computed_tokens, *args, **kw):
        rid = request.request_id
        state = waiting.get(rid)
        t = now()
        result = original(self, request, num_computed_tokens, *args, **kw)
        if state:
            state.external_ns += now() - t
            reason = None
            if result[0] is None:
                if self._req_status[rid].transfer_jobs:
                    reason = "prior_transfer"
                elif state.pending_write:
                    reason = "kv_writing"
                else:
                    reason = "shared_load"
                denied[rid] = reason
            state.pending_write = False
            if state.lookups == 1 or (reason and state.reason != reason):
                emit("external_lookup", rid, start_ns=t, local=num_computed_tokens, tokens=result[0], pending=reason)
        return result

    def allocate(original, self, request, *args, **kw):
        rid = request.request_id
        state = waiting.get(rid)
        if state is None:
            return original(self, request, *args, **kw)
        state.allocations += 1
        free = self.block_pool.get_num_free_blocks()
        t = now()
        result = original(self, request, *args, **kw)
        state.alloc_ns += now() - t
        if result is None:
            denied[rid] = "hbm"
            state.failures += 1
        if result is not None or state.failures == 1:
            emit(
                "allocate",
                rid,
                start_ns=t,
                ok=result is not None,
                free=free,
                reserved=kw.get("reserved_blocks", 0),
                full_fit=kw.get("full_sequence_must_fit"),
                external=kw.get("num_external_computed_tokens", 0),
                failures=state.failures,
                attempts=state.allocations,
            )
        if result is not None and kw.get("delay_cache_blocks"):
            transition(emit, rid, "alloc_to_plan")
        return result

    def plan(original, self, keys, req_context):
        rid = req_context.req_id
        if rid in waiting:
            transition(emit, rid, "prepare_load")
        result = original(self, keys, req_context)
        if rid in waiting:
            transition(emit, rid, "remote")
        return result

    def scheduled(original, self, *args, **kw):
        denied.clear()
        result = original(self, *args, **kw)
        if not waiting:
            return result
        for req in result.scheduled_new_reqs:
            rid = req.req_id
            if rid in waiting:
                transition(emit, rid, "running")
                state = waiting.pop(rid)
                emit(
                    "prefill_scheduled",
                    rid,
                    step=self.current_step,
                    tokens=result.num_scheduled_tokens[rid],
                    computed=req.num_computed_tokens,
                    attempts=state.attempts,
                    lookups=state.lookups,
                    local_ns=state.local_ns,
                    external_ns=state.external_ns,
                    alloc_ns=state.alloc_ns,
                    alloc_failures=state.failures,
                )
        head = next((k for k, reason in denied.items() if reason == "hbm"), None)
        for rid, state in waiting.items():
            if state.reason in ("alloc_to_plan", "remote", "ready"):
                continue
            if rid in denied:
                transition(emit, rid, denied[rid])
            elif head:
                transition(emit, rid, "behind_hbm", head)
            elif result.total_num_scheduled_tokens >= min(
                self.max_num_scheduled_tokens, self.scheduler_config.max_num_batched_tokens
            ):
                transition(emit, rid, "token_budget")
            elif len(self.running) >= self.max_num_active_reqs:
                transition(emit, rid, "batch_limit")
            elif result.preempted_req_ids:
                transition(emit, rid, "preemption_step")
            else:
                transition(emit, rid, "other_queue")
        return result

    def ready(original, self, kv_connector_output):
        result = original(self, kv_connector_output)
        for rid in kv_connector_output.finished_recving or ():
            if rid in waiting:
                transition(emit, rid, "ready")
                emit("external_ready", rid, failed=rid in self.failed_recving_kv_req_ids)
        return result

    def unblock(original, self, request):
        result = original(self, request)
        rid = request.request_id
        if rid in waiting:
            transition(emit, rid, "unblocked")
            emit("scheduler_unblock", rid, step=self.current_step)
        return result

    def output(original, self, request, *args, **kw):
        tokens, stopped = original(self, request, *args, **kw)
        if tokens and request.num_output_tokens == len(tokens):
            emit("engine_first_token", request.request_id)
        if stopped:
            emit("engine_done", request.request_id, output=request.num_output_tokens)
        return tokens, stopped

    def execute(original, self, scheduler_output, *args, **kw):
        for req in scheduler_output.scheduled_new_reqs:
            remaining[req.req_id] = len(req.prefill_token_ids) - req.num_computed_tokens
        if not remaining:
            return original(self, scheduler_output, *args, **kw)
        chunks = []
        for rid, count in scheduler_output.num_scheduled_tokens.items():
            if rid in remaining:
                remaining[rid] -= count
                chunks.append((rid, count, remaining[rid]))
                if remaining[rid] <= 0:
                    remaining.pop(rid)
        t = now()
        result = original(self, scheduler_output, *args, **kw)
        end = now()
        for rid, count, left in chunks:
            emit("prefill_execute", rid, rank=self.rank, start_ns=t, end_ns=end, tokens=count, left=left)
        return result

    def fence(original, self, job_ids):
        t = now()
        result = original(self, job_ids)
        emit("worker_fence", rank=self.device.index, jobs=sorted(job_ids), start_ns=t)
        return result

    def track(original, self, req_id, *args, **kw):
        job = original(self, req_id, *args, **kw)
        status = self._job_statuses[job]
        emit(
            "store_tracked",
            req_id,
            job=job,
            blocks=len(status.keys),
            fenced=len(status.fenced_block_ids or ()),
            deferred=len(status.deferred_fence_block_ids or ()),
        )
        return job

    def ack(original, self, connector_output):
        meta = connector_output.kv_connector_worker_meta
        jobs = getattr(meta, "completed_jobs", None)
        result = original(self, connector_output)
        if jobs:
            for job in jobs:
                if job not in self._job_statuses:
                    emit("job_ack", job=job)
        return result

    name = module.__name__
    if name.endswith(".sched.scheduler"):
        cls = module.Scheduler
        for method, hook in [
            ("add_request", enqueue),
            ("_preempt_request", enqueue),
            ("schedule", scheduled),
            ("_handle_blocked_waiting_request", attempt),
            ("_get_local_prefix_cache_hit", local),
            ("_update_from_kv_xfer_finished", ready),
            ("_update_waiting_for_remote_kv", unblock),
            ("_update_request_with_output", output),
        ]:
            wrap(cls, method, hook)
    elif name.endswith(".kv_cache_manager"):
        wrap(module.KVCacheManager, "allocate_slots", allocate)
    elif name.endswith(".offloading.scheduler"):
        cls = module.OffloadingConnectorScheduler
        wrap(cls, "_maximal_prefix_lookup", maximal)
        wrap(cls, "get_num_new_matched_tokens", external)
        wrap(cls, "_track_store_job", track)
        wrap(cls, "_update_connector_output", ack)
    elif name.endswith(".gpu_worker"):
        wrap(module.Worker, "execute_model", execute)
    elif name.endswith(".saria_worker"):
        wrap(module.SariaWorker, "wait", fence)
    elif name.endswith(".saria_vllm"):
        wrap(module.SariaManager, "prepare_load", plan)
