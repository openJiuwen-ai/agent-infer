# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""The profiler should preserve scheduler results and aggregate consecutive waits."""

from types import SimpleNamespace

import pytest

from benchmarks.saria import phase2_hooks as hooks
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.fixture
def capture(monkeypatch):
    for name in ("waiting", "denied", "remaining"):
        monkeypatch.setattr(hooks, name, {})
    captures = []
    methods = {}

    def emit(name, rid=None, **fields):
        captures.append((name, rid, fields))

    def wrap(owner, name, fn):
        methods[name] = fn

    for module, owner in (
        ("vllm.v1.core.sched.scheduler", "Scheduler"),
        ("vllm.v1.core.kv_cache_manager", "KVCacheManager"),
        ("vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler", "OffloadingConnectorScheduler"),
        ("agentinfer.agentcache.saria.saria_vllm", "SariaManager"),
    ):
        hooks.install(SimpleNamespace(__name__=module, **{owner: object()}), wrap, emit)
    return captures, methods


def scheduler():
    return SimpleNamespace(
        running=[],
        max_num_active_reqs=16,
        max_num_scheduled_tokens=1024,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 0),
        current_step=0,
    )


def batch(tokens=0):
    return SimpleNamespace(scheduled_new_reqs=[], total_num_scheduled_tokens=tokens, preempted_req_ids=None)


def test_admission_distinguishes_hbm_head_and_followers(capture):
    events, methods = capture
    sched = scheduler()
    front = SimpleNamespace(request_id="a", num_prompt_tokens=512, num_preemptions=0)
    tail = SimpleNamespace(request_id="b", num_prompt_tokens=512, num_preemptions=0)
    for req in (front, tail):
        methods["add_request"](lambda *_: None, sched, req)
    result = batch()

    def fail(s):
        assert methods["allocate_slots"](lambda *_: None, s, front) is None
        return result

    for _ in range(10):
        assert methods["schedule"](fail, sched) is result
    assert hooks.waiting["a"].failures == 10
    assert hooks.waiting["a"].reason == "hbm"
    assert hooks.waiting["b"].blocker == "a"
    assert hooks.waiting["b"].reason == "behind_hbm"
    assert sum(name == "allocate" for name, *_ in events) == 1
    methods["schedule"](lambda _: batch(1024), sched)
    assert [e[2]["reason"] for e in events if e[0] == "wait_span"] == ["queue", "queue", "hbm", "behind_hbm"]
    assert all(x.reason == "token_budget" for x in hooks.waiting.values())


@pytest.mark.parametrize("reason", ["shared_load", "kv_writing", "prior_transfer"])
def test_deferred_cache_decisions_are_distinct(capture, reason):
    _, methods = capture
    sched = scheduler()
    req = SimpleNamespace(request_id="r", num_prompt_tokens=8, num_preemptions=0)
    sched._req_status = {"r": SimpleNamespace(transfer_jobs={1} if reason == "prior_transfer" else set())}
    methods["add_request"](lambda *_: None, sched, req)

    def lookup(s, *_):
        if reason == "kv_writing":
            methods["_maximal_prefix_lookup"](lambda *_: None, s, [], SimpleNamespace(req_id="r"))
        return None, False

    def step(s):
        assert methods["get_num_new_matched_tokens"](lookup, s, req, 0) == (None, False)
        return batch()

    methods["schedule"](step, sched)
    assert hooks.waiting["r"].reason == reason


def test_remote_ready_precedes_unblock_and_prefill(capture):
    events, methods = capture
    sched = scheduler()
    req = SimpleNamespace(
        request_id="r", req_id="r", num_prompt_tokens=1025, num_preemptions=0, num_computed_tokens=1024
    )
    methods["add_request"](lambda *_: None, sched, req)
    methods["allocate_slots"](lambda *_, **kw: object(), sched, req, delay_cache_blocks=True)
    methods["prepare_load"](lambda *_: object(), sched, [], req)
    assert hooks.waiting["r"].reason == "remote"
    sched.failed_recving_kv_req_ids = set()
    methods["_update_from_kv_xfer_finished"](lambda *_: None, sched, SimpleNamespace(finished_recving={"r"}))
    methods["schedule"](lambda _: batch(1024), sched)
    assert hooks.waiting["r"].reason == "ready"
    methods["_update_waiting_for_remote_kv"](lambda *_: None, sched, req)
    output = batch(1)
    output.num_scheduled_tokens = {"r": 1}
    output.scheduled_new_reqs = [req]
    assert methods["schedule"](lambda _: output, sched) is output
    assert not hooks.waiting
    spans = [x for name, _, x in events if name == "wait_span"]
    assert [x["reason"] for x in spans] == ["queue", "alloc_to_plan", "prepare_load", "remote", "ready", "unblocked"]
    assert all(a["end_ns"] == b["start_ns"] for a, b in zip(spans[:-1], spans[1:], strict=True))
