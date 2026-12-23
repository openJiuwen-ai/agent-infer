# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Test independent HBM reuse and DRAM pin lifetimes without CUDA."""

import mmap
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vllm", minversion="0.35.0")

from vllm.v1.kv_offload.base import DevicePointers, LookupResult, ReqContext, StoreTrigger, TransferResult

from agentinfer.agentcache.saria.dram_writer import DramPages
from agentinfer.agentcache.saria.gds_worker import PriorityGDSWorker, WriteGate
from agentinfer.agentcache.saria.saria_vllm import Plan, Policy, SariaManager
from agentinfer.agentcache.saria.saria_worker import Join, SariaWorker
from tests.agentcache.test_saria import load_config, make_spec
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def test_config_only_changes_write_source():
    new = load_config("fd_dram")
    assert new["kv_connector_extra_config"]["gds_scheduler"].pop("write_from_dram") is True
    assert new == load_config("fd_phase2")
    assert make_spec("fd_dram").write_from_dram
    assert not make_spec("fd_phase2").write_from_dram


def handler():
    # Two slots, with non-contiguous rows as in the TP segmented mmap.
    data = np.ndarray((2, 4, 4096), dtype=np.int8, buffer=mmap.mmap(-1, 32768))
    for i, layer in enumerate(data):
        layer[::2] = np.array([i + 1, i + 3], dtype=np.int8)[:, None]
    refs = [SimpleNamespace(tensor_idx=i, page_size_bytes=4096) for i in (1, 0)]
    tensors = [SimpleNamespace(numpy=lambda a=a: a[::2]) for a in data]
    return SimpleNamespace(blocks_per_chunk=1, layer_refs_per_group=[refs], cpu_tensors=tensors)


def test_strided_host_file_order_and_zero_copy(tmp_path, monkeypatch):
    h = handler()
    pages = DramPages(h)
    # Host-only CI may use a tmpfs without O_DIRECT.
    monkeypatch.setattr(os, "O_DIRECT", 0)
    h.cpu_tensors[0].numpy()[1].fill(9)
    pages.write(str(tmp_path / "one"), 1)
    assert (tmp_path / "one").read_bytes() == bytes([4]) * 4096 + bytes([9]) * 4096


@pytest.mark.parametrize("fault", ["short", "exception"])
def test_failed_direct_write_is_never_published(tmp_path, monkeypatch, fault):
    pages = DramPages(handler())
    monkeypatch.setattr(os, "O_DIRECT", 0)

    def fail(*args):
        if fault == "short":
            return 512
        raise OSError("disk full")

    monkeypatch.setattr(os, "pwrite", fail)
    with pytest.raises(OSError):
        pages.write(str(tmp_path / "one"), 0)
    assert not list(tmp_path.iterdir())


def test_slot_pinned_until_global_completion_and_retry():
    mgr = SariaManager(1, 4, Policy(eviction_threshold=1))
    a, b = ReqContext("a"), ReqContext("b")
    trigger = StoreTrigger.ON_COMPUTE
    assert mgr.prepare_store([b"a"], a, trigger=trigger).store_spec.slots == [0]
    assert mgr.lookup(b"a", b) == LookupResult.HIT_PENDING
    assert mgr.prepare_store([b"b"], b, trigger=trigger).store_spec.slots == []
    assert not mgr.idle and not mgr.free
    mgr.complete_store([b"a"], a, trigger=trigger, success=False)
    assert mgr.lookup(b"a", b) == LookupResult.MISS
    assert mgr.prepare_store([b"a"], a, trigger=trigger).store_spec.slots == [0]
    mgr.complete_store([b"a"], a, trigger=trigger)
    assert mgr.lookup(b"a", b) == LookupResult.HIT
    assert b"a" in mgr.idle


@pytest.fixture
def staged(tmp_path):
    h = handler()
    ready = []

    def poll():
        batch = ready[:]
        ready.clear()
        return batch

    h.get_finished = poll
    cpu = SimpleNamespace(_store_handler=h, submit_store=lambda *a: True, shutdown=lambda: None)
    gds = object.__new__(PriorityGDSWorker)
    gds._writers = ThreadPoolExecutor(2)
    gds._pool = ThreadPoolExecutor(1)
    gds.gate = WriteGate(2, 1)
    gds._transfers = {}
    gds._file_mapper = SimpleNamespace(get_file_name=lambda key: str(tmp_path / key))
    gds.profile = None
    gds.shutdown_backend = lambda: None
    worker = SariaWorker(cpu, gds, Policy(), "test", write_from_dram=True)
    ptr = DevicePointers(np.arange(2, dtype=np.uint64), np.full(2, 4096, dtype=np.uint64), (2,), (1,), (0,))
    worker.submit_store(7, ptr, Plan("req", [0, 1], [1, 0], [1], ["file"]))
    assert worker.jobs[7].needs_gpu and not gds._transfers
    yield worker, ready
    if 7 in worker.jobs and "host" in worker.jobs[7].pending:
        ready.append(TransferResult(7, False))
    worker.shutdown()


def test_staged_fence_and_shutdown_drain(staged):
    worker, ready = staged
    release = threading.Event()
    written = []

    def delayed(path, slot):
        assert release.wait(3)
        written.append(slot)

    worker.pages.write = delayed
    ready.append(TransferResult(7, True, 16384))
    try:
        worker.wait({7})
        assert not worker.jobs[7].needs_gpu
        assert not worker.get_finished()
        assert worker.jobs[7].pending == {"disk"}
    finally:
        release.set()
    worker.shutdown()
    assert written == [0]
    assert len(worker.done) == 1 and worker.done[0].success


@pytest.mark.parametrize("failure", ["copy", "resolve", "write"])
def test_failure_reports_once(staged, failure):
    worker, ready = staged
    attempts = []

    def write(*args):
        attempts.append(True)
        raise OSError("I/O failure")

    worker.pages.write = write
    if failure == "resolve":
        worker.gds._file_mapper.get_file_name = lambda k: 1 / 0
    ready.append(TransferResult(7, failure != "copy"))
    worker.shutdown()
    assert len(worker.done) == 1 and not worker.done[0].success
    assert bool(attempts) == (failure == "write")
    assert not worker.jobs and not worker.gds._transfers


def test_no_early_release_for_other_transfers():
    assert Join("read", True, {"disk"}).needs_gpu
    assert Join("fallback", False, {"disk"}).needs_gpu
