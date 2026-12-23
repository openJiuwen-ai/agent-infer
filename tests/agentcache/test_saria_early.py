# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Separate DRAM publication and final storage completion for a TP group."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm", minversion="0.35.0")

from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingWorkerMetadata
from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger, TransferResult

from agentinfer.agentcache.saria.early_connector import CopyMetadata, EarlyDramConnector
from agentinfer.agentcache.saria.saria_vllm import HOST, Policy, SariaManager
from agentinfer.agentcache.saria.saria_worker import Join, SariaWorker
from tests.agentcache.test_saria import load_config
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")
TRIGGER = StoreTrigger.ON_COMPUTE


def test_early_only_changes_connector():
    config = load_config("fd_dram_early")
    assert KVConnectorFactory.get_connector_class(KVTransferConfig(**config)) is EarlyDramConnector
    config.pop("kv_connector_module_path")
    config["kv_connector"] = "OffloadingConnector"
    assert config == load_config("fd_dram")


def pending_store():
    mgr = SariaManager(1, 3, Policy(eviction_threshold=1))
    owner = ReqContext("owner")
    assert mgr.prepare_store([b"a"], owner, trigger=TRIGGER).store_spec.slots == [0]
    return mgr, owner


@pytest.mark.parametrize("read_first", [False, True])
@pytest.mark.parametrize("success", [False, True])
def test_slot_pinned_until_last_reader_and_writer(read_first, success):
    mgr, owner = pending_store()
    readers = [ReqContext(str(i)) for i in range(2)]
    assert mgr.lookup(b"a", readers[0]) == LookupResult.HIT_PENDING
    mgr.publish_dram([b"a"], owner, 1)
    for ctx in readers:
        assert mgr.lookup(b"a", ctx) == LookupResult.HIT
        assert mgr.get_load_source(b"a", ctx) == HOST
        assert mgr.prepare_load([b"a"], ctx).slots == [0]
    assert not mgr.disk and b"a" in mgr.writing
    assert mgr._allocate(b"other", False, []) is None
    mgr.complete_load([b"a"], readers[0])
    if read_first:
        mgr.complete_load([b"a"], readers[1])
    assert not mgr.idle
    mgr.complete_store([b"a"], owner, trigger=TRIGGER, success=success)
    assert (b"a" in mgr.disk) == success
    assert not mgr.writing
    assert mgr.get_load_source(b"a", readers[0]) == HOST
    if not read_first:
        assert mgr._allocate(b"other", False, []) is None
        mgr.complete_load([b"a"], readers[1])
    assert list(mgr.idle) == [b"a"]
    assert mgr._allocate(b"other", False, []) == 0


def connector(mgr, ctx):
    conn = object.__new__(EarlyDramConnector)
    conn._copy_masks = {}
    conn.connector_scheduler = SimpleNamespace(
        _job_statuses={17: SimpleNamespace(req_id=ctx.req_id, is_store=True, keys=(b"a",))},
        _req_status={ctx.req_id: SimpleNamespace(req_context=ctx)},
        config=SimpleNamespace(num_workers=2),
        manager=mgr,
        _manager_locked=nullcontext,
    )
    return conn


def test_distinct_ranks_across_steps_and_partial_copy_failure():
    mgr, ctx = pending_store()
    conn = connector(mgr, ctx)
    for _ in range(2):
        conn._publish_copies(CopyMetadata(copies={17: 1}))
        assert mgr.lookup(b"a", ctx) == LookupResult.HIT_PENDING
    mgr.complete_store([b"a"], ctx, trigger=TRIGGER, success=False)
    assert mgr.lookup(b"a", ctx) == LookupResult.MISS
    assert mgr.free == [0]


def test_duplicate_rank_ack_and_reset_dont_expose_stale_data():
    mgr, ctx = pending_store()
    conn = connector(mgr, ctx)
    conn._publish_copies(CopyMetadata(copies={17: 2}))
    assert not mgr.host[b"a"].ready
    conn._publish_copies(CopyMetadata(copies={17: 1}))
    assert mgr.host[b"a"].ready and not mgr.idle
    conn.scheduler.reset_cache = mgr.reset_cache
    conn.reset_cache()
    assert not conn._copy_masks
    conn.scheduler._job_statuses.clear()
    assert mgr.prepare_store([b"a"], ctx, trigger=TRIGGER).keys_to_retry == [b"a"]
    mgr.on_reset_flushed()
    mgr.prepare_store([b"a"], ctx, trigger=TRIGGER)
    conn._publish_copies(CopyMetadata(copies={17: 3}))
    assert not mgr.host[b"a"].ready and not conn._copy_masks


def test_native_completion_and_early_publication_in_one_step():
    mgr, ctx = pending_store()
    conn = connector(mgr, ctx)

    def final(output):
        assert mgr.host[b"a"].ready and not mgr.idle
        assert output.kv_connector_worker_meta.completed_jobs == {17: 2}
        mgr.complete_store([b"a"], ctx, trigger=TRIGGER)
        del conn.scheduler._job_statuses[17]

    conn.scheduler._update_connector_output = final
    both = CopyMetadata(copies={17: 1}, completed_jobs={17: 1}).aggregate(
        CopyMetadata(copies={17: 2}, completed_jobs={17: 1})
    )
    conn.update_connector_output(SimpleNamespace(kv_connector_worker_meta=both))
    assert not conn._copy_masks and b"a" in mgr.idle and b"a" in mgr.disk


def test_worker_metadata_survives_aggregation_with_unrelated_completions():
    mgr, ctx = pending_store()
    conn = connector(mgr, ctx)
    owner = conn.connector_worker = SimpleNamespace(
        worker=SimpleNamespace(copied={17}),
        spec=SimpleNamespace(config=SimpleNamespace(parallel=SimpleNamespace(rank=1))),
        build_connector_worker_meta=lambda: None,
    )
    one = conn.build_connector_worker_meta()
    assert one.copies == {17: 2} and not one.completed_jobs
    assert conn.build_connector_worker_meta() is None
    owner.build_connector_worker_meta = lambda: OffloadingWorkerMetadata(completed_jobs={12: 1}, failed_jobs={12})
    other = conn.build_connector_worker_meta()
    combined = other.aggregate(one)
    assert combined.copies == {17: 2} and combined.completed_jobs == {12: 1} and combined.failed_jobs == {12}


@pytest.mark.parametrize("load,success", [(False, False), (True, True), (False, True)])
def test_only_successful_copies_notify(load, success):
    w = SimpleNamespace(jobs={7: Join("ex", load, {"host", "disk"})}, device="test", copied=set(), done=[])
    SariaWorker._finish(w, "host", TransferResult(7, success))
    assert w.copied == ({7} if not load and success else set())
    assert not w.done and w.jobs[7].pending == {"disk"}
