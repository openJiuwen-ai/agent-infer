# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Test independent HBM reuse and DRAM pin lifetimes without CUDA."""

import mmap
import os
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vllm", minversion="0.35.0")

import torch
from vllm.v1.kv_offload.base import DevicePointers, LookupResult, ReqContext, StoreTrigger, TransferResult
from vllm.v1.kv_offload.fs.gds.worker import GDSOffloadingWorker

from agentinfer.agentcache.saria.dram_writer import DramPages
from agentinfer.agentcache.saria.gds_worker import PriorityGDSWorker
from agentinfer.agentcache.saria.saria_vllm import Plan, Policy, SariaManager
from agentinfer.agentcache.saria.saria_worker import Join, SariaWorker
from tests.agentcache.test_saria import load_config, make_spec, stub_gds_probe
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


def two_blocks():
    return DevicePointers(np.arange(2, dtype=np.uint64), np.full(2, 4096, dtype=np.uint64), (2,), (1,), (0,))


def worker_from_spec(spec, monkeypatch):
    stub_gds_probe(monkeypatch)
    store = handler()
    store.get_finished = lambda: []
    cpu = SimpleNamespace(_store_handler=store, submit_store=lambda *args: True, shutdown=lambda: None)
    monkeypatch.setattr(spec.cpu, "get_worker", lambda kv: cpu)
    monkeypatch.setattr(torch, "Event", lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None))
    kv = SimpleNamespace(tensors=[SimpleNamespace(tensor=SimpleNamespace(device=torch.device("cuda:0")))])
    worker = spec.get_worker(kv)
    assert spec.get_worker(kv) is worker
    worker.gds._file_mapper = SimpleNamespace(get_file_name=str)
    return worker


@pytest.mark.parametrize("name", ["fd", "fd_phase2", "fd_dram", "fd_dram_early"])
def test_worker_selection_and_shutdown(name, monkeypatch):
    worker = worker_from_spec(make_spec(name), monkeypatch)
    try:
        assert (worker.pages is not None) == (name in ("fd_dram", "fd_dram_early"))
        assert worker.gds._pool._max_workers == 32
        if name == "fd":
            assert type(worker.gds) is GDSOffloadingWorker
            with pytest.raises(ValueError, match="split GDS"):
                SariaWorker(worker.cpu, worker.gds, Policy(), worker.device, write_from_dram=True)
        else:
            assert isinstance(worker.gds, PriorityGDSWorker)
            assert worker.gds._writers is not worker.gds._pool
            assert worker.gds._writers._max_workers == 32
            assert worker.gds.gate.during_reads == 2
            assert worker.reads is worker.gds.gate
    finally:
        worker.shutdown()
    if name != "fd":
        for pool in (worker.gds._writers, worker.gds._urgent, worker.urgent_pool):
            with pytest.raises(RuntimeError, match="shutdown"):
                pool.submit(lambda: None)


@pytest.mark.parametrize("name", ["fd", "fd_phase2"])
def test_pacing_tracks_each_file_once_in_shared_and_split_pools(name, monkeypatch):
    worker = worker_from_spec(make_spec(name, gds_max_io_threads=1), monkeypatch)
    tracker = worker.reads
    release = threading.Event()
    worker.gds.read_block = lambda *_: release.wait(10)
    try:
        assert worker.submit_load(1, Plan("read", disk_indices=[0, 1], files=[b"a", b"b"]), two_blocks())
        assert tracker.reads == 2 and not tracker.idle.is_set()
    finally:
        release.set()
        worker.shutdown()
    assert tracker.idle.is_set() and tracker.reads == 0
    assert len(worker.done) == 1 and worker.done[0].success


@pytest.mark.parametrize("size", [8192, 8191])
def test_existing_dram_file_is_checked_and_never_rewritten(tmp_path, monkeypatch, size):
    pages = DramPages(handler())
    assert pages.size_bytes == 8192
    path = tmp_path / "existing"
    contents = b"x" * size
    path.write_bytes(contents)
    monkeypatch.setattr(os, "pwrite", lambda *args: pytest.fail("unexpected rewrite"))
    if size == pages.size_bytes:
        pages.write(str(path), 0)
    else:
        with pytest.raises(OSError, match="Unexpected existing KV file size"):
            pages.write(str(path), 0)
    assert path.read_bytes() == contents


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
def dram_worker(tmp_path, monkeypatch):
    worker = worker_from_spec(make_spec("fd_dram"), monkeypatch)
    ready = []

    def poll():
        batch = ready[:]
        ready.clear()
        return batch

    worker.cpu._store_handler.get_finished = poll
    worker.gds._file_mapper.get_file_name = lambda key: str(tmp_path / key)
    yield worker, ready, two_blocks()
    if 7 in worker.jobs and "host" in worker.jobs[7].pending:
        ready.append(TransferResult(7, False))
    worker.shutdown()


@pytest.fixture
def staged(dram_worker):
    worker, ready, ptr = dram_worker
    worker.submit_store(7, ptr, Plan("req", [0, 1], [1, 0], [1], ["file"]))
    assert worker.jobs[7].needs_gpu and not worker.gds._transfers
    return worker, ready


def test_missing_slot_falls_back_for_whole_batch_and_retains_gpu(dram_worker):
    worker, ready, ptr = dram_worker
    release = threading.Event()
    written = []

    def write(path, ops):
        assert release.wait(10)
        written.append(ops[0].device_ptr)

    worker.gds.write_block = write
    try:
        worker.submit_store(7, ptr, Plan("req", [0], [1], [0, 1], ["a", "b"]))
        ready.append(TransferResult(7, True))
        assert not worker.get_finished()
        assert worker.jobs[7].staged is None
        assert worker.jobs[7].pending == {"disk"} and worker.jobs[7].needs_gpu
    finally:
        release.set()
    worker.wait({7})
    (result,) = worker.get_finished()
    assert result.success and sorted(written) == [0, 1]


@pytest.mark.parametrize("name", ["fd", "fd_phase2"])
def test_expedited_load_bypasses_busy_host_and_disk_queues(name, monkeypatch):
    spec = make_spec(name, sync_load_budget_bytes=8192, gds_max_io_threads=1)
    worker = worker_from_spec(spec, monkeypatch)
    stream = SimpleNamespace(wait_event=lambda event: None)
    monkeypatch.setattr(torch.cuda, "Event", torch.Event)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    release = threading.Event()
    regular_host = threading.Event()
    regular_disk = threading.Event()

    def block(signal):
        signal.set()
        assert release.wait(15)

    def copy_handler(job):
        def transfer(job_id, ptrs, slots):
            assert job_id == job
            if job == 1:
                block(regular_host)
            return True

        return SimpleNamespace(
            transfer_async=transfer, wait=lambda ids: None, get_finished=lambda: [TransferResult(job, True, 4096)]
        )

    worker.cpu._load_handler = copy_handler(1)
    worker.cpu._expedited_load_handler = copy_handler(2)
    worker.gds.read_block = lambda path, ops: block(regular_disk) if path == "first" else None
    ptr = two_blocks()
    try:
        assert worker.submit_load(1, Plan("a", [0], [0], [1], ["first"]), ptr)
        assert regular_host.wait(3) and regular_disk.wait(3)
        assert worker.submit_load(2, Plan("b", [0], [1], [1], ["second"]), ptr, expedited=True)
        worker.loads[2].result(3)
        worker.gds._transfers[2].completions[0].result(3)
        (result,) = worker.get_finished()
        assert result.job_id == 2 and result.success and result.transfer_size == 8192
        assert 1 in worker.jobs and not worker.reads.idle.is_set()
    finally:
        release.set()
        worker.shutdown()
    assert worker.reads.idle.is_set()
    assert len(worker.done) == 1 and worker.done[0].success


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
