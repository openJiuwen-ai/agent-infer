# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Rank-local transfer fan-out/join for vLLM 0.35.0."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import torch
from vllm.v1.kv_offload.base import DevicePointers, OffloadingWorker, TransferResult
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import CPUOffloadingWorker
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.worker import ThreadPoolFSWorker

from .dram_writer import DramPages
from .gds_worker import PriorityGDSWorker, ReadTracker, WriteGate
from .saria_vllm import Plan, Policy, trace

log = logging.getLogger(__name__)


def select(ptrs: DevicePointers, indices: list[int]) -> DevicePointers:
    """Select the same ordered block subset in each layer."""
    (n,) = ptrs.group_block_counts

    def take(array):
        return array.reshape(-1, n)[:, indices].copy(order="C").reshape(-1)

    return DevicePointers(
        take(ptrs.ptrs),
        take(ptrs.sizes),
        (len(indices),),
        ptrs.group_data_ref_counts,
        (0,),
    )


@dataclass
class Join:
    req: str
    load: bool
    pending: set[str]
    start: float = field(default_factory=time.monotonic)
    success: bool = True
    size: int = 0
    io_rows: list | None = None
    # Only keys and DRAM slots survive the source fence, never GPU pointers.
    staged: tuple[list, list[int]] | None = None

    @property
    def needs_gpu(self) -> bool:
        return self.staged is None or "host" in self.pending


class SariaWorker(OffloadingWorker):
    """Dispatch a plan to native workers and report one result after both finish."""

    def __init__(
        self,
        cpu: CPUOffloadingWorker,
        gds: ThreadPoolFSWorker,
        policy: Policy,
        device: torch.device,
        *,
        write_from_dram: bool = False,
    ):
        self.cpu, self.gds, self.policy, self.device = cpu, gds, policy, device
        if write_from_dram and not (isinstance(gds, PriorityGDSWorker) and isinstance(gds.gate, WriteGate)):
            raise ValueError("DRAM writes require the split GDS worker")
        self.pages = DramPages(cpu._store_handler) if write_from_dram else None
        self.jobs: dict[int, Join] = {}
        self.loads: dict[int, Future[TransferResult]] = {}
        self.done: list[TransferResult] = []
        # Enabled and drained by EarlyDramConnector. This never completes a
        # transfer or shortens vLLM's reset / shutdown fences.
        self.copied: set[int] | None = None
        self.profile_io = isinstance(gds, PriorityGDSWorker) and bool(os.getenv("SARIA_TRACE_DIR"))
        trace(
            "worker_ready",
            pid=os.getpid(),
            device=str(device),
            backend=type(gds).__name__,
            source=__file__,
            write_from_dram=write_from_dram,
        )
        # Each native handler has a single owner. The main thread owns stores
        # and GDS dispatch. Sync H2D uses vLLM's independent handler and stream
        # so it cannot queue behind the regular handler's pacing sleeps.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="saria-h2d")
        self.urgent_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="saria-h2d-sync")
        self.reads = gds.gate if isinstance(gds, PriorityGDSWorker) else ReadTracker()

    def _copy_host(
        self, job_id: int, plan: Plan, ptrs: DevicePointers, ready: torch.cuda.Event, expedited: bool
    ) -> TransferResult:
        handler = self.cpu._expedited_load_handler if expedited else self.cpu._load_handler
        policy = self.policy
        start = time.monotonic()
        total = paced = batches = 0
        with (
            torch.cuda.device(self.device),
            torch.cuda.stream(torch.cuda.Stream(device=self.device)),
        ):
            # Attach the original stream dependency to this dispatch thread.
            torch.cuda.current_stream().wait_event(ready)
            i = 0
            while i < len(plan.slots):
                limit = not expedited and policy.pace and not self.reads.idle.is_set()
                end = min(len(plan.slots), i + policy.batch_blocks) if limit else len(plan.slots)
                batch = select(ptrs, plan.host_indices[i:end])
                spec = CPULoadStoreSpec(plan.slots[i:end])
                t0 = time.monotonic()
                if not handler.transfer_async(job_id, batch, spec):
                    raise RuntimeError("DRAM submission failed")
                handler.wait({job_id})
                (result,) = handler.get_finished()
                if not result.success or result.job_id != job_id:
                    raise RuntimeError("DRAM transfer failed")
                nbytes = int(result.transfer_size)
                total += nbytes
                batches += 1
                if limit:
                    paced += 1
                    # Credits are shared across all requests in this rank's queue.
                    delay = t0 + nbytes / policy.paced_bytes_per_s - time.monotonic()
                    if delay > 0:
                        self.reads.idle.wait(delay)
                i = end
        elapsed = time.monotonic() - start
        trace(
            "host_read",
            req=plan.req,
            job=job_id,
            device=str(self.device),
            nbytes=total,
            batches=batches,
            paced=paced,
            seconds=elapsed,
        )
        return TransferResult(job_id, True, total, elapsed)

    def _begin(self, job_id: int, plan: Plan, ptrs: DevicePointers, load: bool, *, expedited: bool = False) -> bool:
        channels = set()
        if plan.slots:
            channels.add("host")
        if plan.files:
            channels.add("disk")
        if not channels or job_id in self.jobs:
            raise RuntimeError("Invalid transfer job")
        job = self.jobs[job_id] = Join(plan.req, load, channels)
        if self.pages is not None and not load and plan.files:
            slots = dict(zip(plan.host_indices, plan.slots, strict=True))
            if all(i in slots for i in plan.disk_indices):
                job.staged = (plan.files, [slots[i] for i in plan.disk_indices])
            else:
                # All slots can be pinned. Preserve FD admission and the full
                # source fence in this exceptional case, without extra buffers.
                trace("gds_store_fallback", job=job_id, req=plan.req, device=str(self.device), files=len(plan.files))
        if plan.files and job.staged is None:
            spec = FSLoadStoreSpec(plan.files)
            disk = select(ptrs, plan.disk_indices)
            if self.profile_io:
                # Submission has a single owner. Pool threads retain only their own row.
                self.gds.profile = self.jobs[job_id].io_rows = []
            if load:
                accepted = self.gds.submit_load(job_id, spec, disk, expedited=expedited)
                if accepted and not isinstance(self.gds, PriorityGDSWorker):
                    # Only the native shared pool needs external tracking.
                    futures = self.gds._transfers[job_id].completions
                    self.reads.add_reads(len(futures))
                    for future in futures:
                        future.add_done_callback(self.reads.read_done)
            else:
                accepted = self.gds.submit_store(job_id, disk, spec)
            if self.profile_io:
                self.gds.profile = None
            if not accepted:
                self._finish("disk", TransferResult(job_id, False))
        if plan.slots:
            if load:
                ready = torch.cuda.Event()
                ready.record()
                trace("host_submit", req=plan.req, job=job_id, device=str(self.device), expedited=expedited)
                pool = self.urgent_pool if expedited else self.pool
                self.loads[job_id] = pool.submit(self._copy_host, job_id, plan, ptrs, ready, expedited)
            else:
                host = select(ptrs, plan.host_indices)
                if not self.cpu.submit_store(job_id, host, CPULoadStoreSpec(plan.slots)):
                    self._finish("host", TransferResult(job_id, False))
        return True

    def submit_load(self, job_id: int, src_spec: Plan, device_ptrs: DevicePointers, expedited: bool = False) -> bool:
        return self._begin(job_id, src_spec, device_ptrs, True, expedited=expedited)

    def submit_store(self, job_id: int, device_ptrs: DevicePointers, dst_spec: Plan) -> bool:
        return self._begin(job_id, dst_spec, device_ptrs, False)

    def _finish(self, channel: str, result: TransferResult) -> None:
        job = self.jobs[result.job_id]
        job.pending.remove(channel)
        job.success &= result.success
        job.size += int(result.transfer_size or 0)
        trace(
            "channel_done",
            req=job.req,
            job=result.job_id,
            device=str(self.device),
            channel=channel,
            load=job.load,
            success=bool(result.success),
            nbytes=int(result.transfer_size or 0),
            seconds=result.transfer_time,
        )
        if channel == "host" and not job.load and result.success and self.copied is not None:
            self.copied.add(result.job_id)
        if channel == "host" and job.staged is not None:
            # A failed copy must never publish stale slot contents.
            accepted = False
            if result.success:
                keys, slots = job.staged
                if self.profile_io:
                    self.gds.profile = job.io_rows = []
                try:
                    accepted = self.gds.submit_host_store(result.job_id, keys, slots, self.pages)
                except Exception:
                    log.exception("DRAM write submission failed for job %d", result.job_id)
                finally:
                    self.gds.profile = None
            if not accepted:
                self._finish("disk", TransferResult(result.job_id, False))
            return
        if channel == "disk" and job.io_rows is not None:
            # One write per batch, only after native completion of every file.
            trace("file_batch", req=job.req, job=result.job_id, rank=self.device.index, load=job.load, rows=job.io_rows)
        if not job.pending:
            self.done.append(TransferResult(result.job_id, job.success, job.size, time.monotonic() - job.start))
            del self.jobs[result.job_id]

    def _poll(self) -> None:
        for res in self.gds.get_finished():
            self._finish("disk", res)
        for res in self.cpu._store_handler.get_finished():
            self._finish("host", res)
        for job_id, future in list(self.loads.items()):
            if future.done():
                del self.loads[job_id]
                try:
                    result = future.result()
                except Exception:
                    log.exception("Host reload failed for job %d", job_id)
                    result = TransferResult(job_id, False)
                self._finish("host", result)

    def get_finished(self) -> list[TransferResult]:
        self._poll()
        result, self.done = self.done, []
        return result

    def wait(self, job_ids: set[int]) -> None:
        # vLLM 0.35 calls wait before overwriting GPU blocks or consuming
        # synchronous loads. Only get_finished commits stores on the scheduler.
        def pending():
            return any(j in self.jobs and self.jobs[j].needs_gpu for j in job_ids)

        while pending():
            self._poll()
            if pending():
                time.sleep(0.0001)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=True)
        self.urgent_pool.shutdown(wait=True)
        try:
            # A copy may complete here and enqueue the final SSD write.
            while self.jobs:
                self._poll()
                if self.jobs:
                    time.sleep(0.0001)
        finally:
            try:
                self.gds.shutdown()
            finally:
                self.pages = None
                self.cpu.shutdown()
