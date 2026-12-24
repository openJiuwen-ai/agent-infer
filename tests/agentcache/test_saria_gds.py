# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Exercise the actual GDS dispatcher without a GPU or a cuFile driver."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm", minversion="0.35.0")

from agentinfer.agentcache.saria.gds_worker import PriorityGDSWorker, WriteGate
from tests.agentcache.test_saria import stub_gds_probe
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.fixture
def worker(monkeypatch):
    stub_gds_probe(monkeypatch)
    gds = PriorityGDSWorker(
        file_mapper=SimpleNamespace(get_file_name=str),
        blocks_per_file=1,
        device=None,
        kv_caches=None,
        root_dir="",
        extra_config={"gds_max_io_threads": 1, "gds_scheduler": {"write_threads": 3, "writes_during_reads": 1}},
    )
    gds.profile = []
    gds.read_block = gds.write_block = lambda *_: None
    yield gds
    gds.shutdown_dispatch()


def dispatch(worker, store, count=1, ready=lambda: None):
    return worker.submit_io([(str(i), []) for i in range(count)], store, SimpleNamespace(synchronize=ready))


def test_phase2_only_changes_dispatch():
    configs = Path(__file__).resolve().parents[2] / "benchmarks/saria/configs"
    phase2 = json.loads((configs / "fd_phase2.json").read_text())
    options = phase2["kv_connector_extra_config"].pop("gds_scheduler")
    assert options == {"write_threads": 32, "writes_during_reads": 2}
    assert phase2 == json.loads((configs / "fd.json").read_text())


@pytest.mark.parametrize("threads,limit", [(0, 1), (2, 0), (1, 2), (2, True), (2, 0.5)])
def test_invalid_limit(threads, limit):
    with pytest.raises(ValueError):
        WriteGate(threads, limit)


def test_reads_bypass_saturated_writers(worker):
    barrier = threading.Barrier(4, timeout=5)
    release = threading.Event()

    def write(*_):
        barrier.wait()
        assert release.wait(5)

    worker.write_block = write
    try:
        writes = dispatch(worker, True, 3)
        barrier.wait()
        dispatch(worker, False)[0].result(3)
        assert not any(f.done() for f in writes)
    finally:
        release.set()
    for f in writes:
        f.result(3)


def test_writer_hands_off_credit_while_read_is_still_pending(worker, monkeypatch):
    read_release = threading.Event()
    writing = threading.Event()
    waiting = threading.Event()
    first_release = threading.Event()
    condition = worker.gate.condition
    wait = condition.wait

    def signal_wait(*args, **kwargs):
        waiting.set()
        return wait(*args, **kwargs)

    def write(*_):
        writing.set()
        assert first_release.wait(10)

    monkeypatch.setattr(condition, "wait", signal_wait)
    worker.write_block = write
    try:
        (read,) = dispatch(worker, False, ready=lambda: read_release.wait(10))
        (first,) = dispatch(worker, True)
        assert writing.wait(3)
        (second,) = dispatch(worker, True)
        assert waiting.wait(3) and not second.done()
        first_release.set()
        first.result(3)
        second.result(3)
        assert not read.done()
    finally:
        first_release.set()
        read_release.set()


def test_pending_read_throttles_without_starvation_and_restores_writers(worker):
    ready = threading.Event()
    last_read = threading.Event()
    reads = dispatch(worker, False, 2, lambda: ready.wait(5))
    worker.read_block = lambda path, ops: last_read.wait(5) if path == "1" else None
    ready.set()
    reads[0].result(3)
    # One writer makes progress even while a read is outstanding.
    for future in dispatch(worker, True, 6):
        future.result(3)
    assert all(row[-1] == (1, 1) for row in worker.profile[2:])
    entered = threading.Event()
    release = threading.Event()
    barrier = threading.Barrier(4, timeout=5)

    def write(*_):
        entered.set()
        barrier.wait()
        assert release.wait(5)

    worker.write_block = write
    try:
        writes = dispatch(worker, True, 3)
        assert entered.wait(3)
        assert not barrier.broken and worker.gate.active == 1
        last_read.set()
        barrier.wait()
        assert worker.gate.active == 3
    finally:
        last_read.set()
        release.set()
    for f in writes:
        f.result(3)


@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("cuda", [False, True])
def test_io_failure_releases_credit(worker, store, cuda):
    def fail(*_):
        raise OSError("injected error")

    worker.write_block = worker.read_block = fail
    f = dispatch(worker, store, ready=fail if cuda else lambda: None)[0]
    with pytest.raises(OSError, match="injected"):
        f.result(3)
    worker.shutdown_dispatch()
    assert worker.gate.active == worker.gate.reads == 0
    assert worker.gate.idle.is_set()


def test_partial_submit_failure_keeps_prior_fence(worker, monkeypatch):
    release = threading.Event()
    worker.read_block = lambda *_: release.wait(5)
    original = worker._pool.submit

    def reject_second(fn, store, event, path, *args):
        if path == "1":
            raise RuntimeError("rejected")
        return original(fn, store, event, path, *args)

    monkeypatch.setattr(worker._pool, "submit", reject_second)
    try:
        a, b = dispatch(worker, False, 2)
        with pytest.raises(RuntimeError, match="rejected"):
            b.result(3)
        assert not a.done() and worker.gate.reads == 1
        assert not worker.gate.idle.is_set()
    finally:
        release.set()
    worker.shutdown_dispatch()
    assert worker.gate.reads == 0


def test_cancelled_queued_read_does_not_hold_gate(worker):
    release = threading.Event()
    try:
        a, b = dispatch(worker, False, 2, lambda: release.wait(5))
        assert b.cancel()
        assert worker.gate.reads == 1
    finally:
        release.set()
    a.result(3)
    worker.shutdown_dispatch()
    assert not worker.gate.reads
    assert worker.gate.idle.is_set()
