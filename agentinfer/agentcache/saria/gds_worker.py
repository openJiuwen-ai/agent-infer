# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Read-priority dispatch for vLLM 0.35 synchronous, per-file cuFile I/O."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from vllm.platforms import current_platform
from vllm.v1.kv_offload.fs.gds.worker import GDSOffloadingWorker
from vllm.v1.kv_offload.fs.worker import _Transfer

from .dram_writer import DramPages, HostBlock
from .saria_vllm import validate_write_limits


class ReadTracker:
    """Count pending files once for both DRAM pacing and write admission."""

    def __init__(self):
        self.condition = threading.Condition()
        self.reads = 0
        self.idle = threading.Event()
        self.idle.set()

    def add_reads(self, count: int) -> None:
        with self.condition:
            self.reads += count
            if self.reads:
                self.idle.clear()

    def read_done(self, future: Future) -> None:
        with self.condition:
            self.reads -= 1
            if not self.reads:
                self.idle.set()
                self.condition.notify_all()


class WriteGate(ReadTracker):
    """FIFO admission after CUDA readiness. Never hold the lock during I/O."""

    def __init__(self, writers: int, during_reads: int):
        validate_write_limits(writers, during_reads)
        super().__init__()
        self.writers = writers
        self.during_reads = during_reads
        self.active = 0
        self.ticket = self.serving = 0

    def enter(self) -> tuple[int, int]:
        with self.condition:
            ticket = self.ticket
            self.ticket += 1
            while ticket != self.serving or self.active >= (self.during_reads if self.reads else self.writers):
                self.condition.wait()
            self.serving += 1
            self.active += 1
            # A later ticket may have woken first and gone back to sleep.
            if self.serving < self.ticket and self.active < (self.during_reads if self.reads else self.writers):
                self.condition.notify_all()
            return self.active, self.reads

    def leave(self) -> None:
        with self.condition:
            self.active -= 1
            if self.ticket != self.serving:
                self.condition.notify_all()


class PriorityGDSWorker(GDSOffloadingWorker):
    """Reuse native GDS probes, file operations, read pool and transfer fences."""

    def __init__(self, *, device, extra_config, **kwargs):
        options = extra_config.get("gds_scheduler")
        # Sync-only mode keeps the native shared pool for ordinary reads and writes.
        self.gate = WriteGate(options["write_threads"], options["writes_during_reads"]) if options else ReadTracker()
        self._writers = None
        self._urgent = None
        self._expedited = False
        self.profile = None
        super().__init__(device=device, extra_config=extra_config, **kwargs)
        if isinstance(self.gate, WriteGate):
            self._writers = ThreadPoolExecutor(
                max_workers=self.gate.writers,
                thread_name_prefix="saria-gds-write",
                initializer=current_platform.set_device,
                initargs=(device,),
            )
        # ThreadPoolExecutor starts no threads until its first submission.
        self._urgent = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="saria-gds-sync",
            initializer=current_platform.set_device,
            initargs=(device,),
        )

    def submit_load(self, job_id, src_spec, device_ptrs, expedited=False):
        # vLLM's single dispatch thread calls submit_io inline. Pool workers
        # never use this flag, and the normal pool is never swapped out.
        self._expedited = expedited
        try:
            return super().submit_load(job_id, src_spec, device_ptrs, expedited=expedited)
        finally:
            self._expedited = False

    def _run_file(self, store, event, path, ops, row):
        clock = time.monotonic_ns
        if row is not None:
            row.append(clock())
        if event is not None:  # DRAM stores are submitted only after D2H completion.
            event.synchronize()
        if row is not None:
            row.append(clock())
        gate = self.gate if store and isinstance(self.gate, WriteGate) else None
        state = gate.enter() if gate else None
        try:
            if row is not None:
                row.append(clock())
            if store and ops and isinstance(ops[0], HostBlock):
                (block,) = ops
                block.pages.write(path, block.slot)
            else:
                (self.write_block if store else self.read_block)(path, ops)
        finally:
            if row is not None:
                row.extend((clock(), sum(op.size_bytes for op in ops), state))
            if gate:
                gate.leave()

    def submit_io(self, file_ops, is_store, ready_event):
        # Reserve the whole batch first, including reads still in the queue.
        # A failed initializer/cancelled Future must also release its reservation.
        pool = self._pool
        if is_store and self._writers is not None:
            pool = self._writers
        elif not is_store and self._expedited:
            pool = self._urgent
        if not is_store:
            self.gate.add_reads(len(file_ops))
        futures = []
        for path, ops in file_ops:
            row = None
            if self.profile is not None:
                row = [time.monotonic_ns()]
                self.profile.append(row)
            try:
                future = pool.submit(self._run_file, is_store, ready_event, path, ops, row)
            except Exception as exc:
                # Retain all earlier Futures so vLLM cannot recycle their GPU blocks.
                future = Future()
                future.set_exception(exc)
            if not is_store:
                future.add_done_callback(self.gate.read_done)
            futures.append(future)
        return futures

    def submit_host_store(self, job_id: int, keys, slots: list[int], pages: DramPages) -> bool:
        # Build the entire batch before enqueuing. submit_io preserves all
        # futures on a partial failure, so no slot can be recycled prematurely.
        ops = [
            (self._file_mapper.get_file_name(key), [HostBlock(pages, slot)])
            for key, slot in zip(keys, slots, strict=True)
        ]
        start = time.perf_counter()
        futures = self.submit_io(ops, True, None)
        self._transfers[job_id] = _Transfer(job_id, futures, len(ops) * pages.size_bytes, start)
        return True

    def shutdown_dispatch(self):
        # Also called by the base constructor when its direct-path probe fails.
        try:
            super().shutdown_dispatch()
        finally:
            if self._writers is not None:
                self._writers.shutdown(wait=True)
            if self._urgent is not None:
                self._urgent.shutdown(wait=True)
