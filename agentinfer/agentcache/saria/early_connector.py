# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Publish readable DRAM independently of the final vLLM 0.35 store ack."""

from __future__ import annotations

from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingWorkerMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector


@dataclass
class CopyMetadata(OffloadingWorkerMetadata):
    """One bit per TP rank. Repeated reports never count as a different rank."""

    copies: dict[int, int] = field(default_factory=dict)

    def aggregate(self, other):
        native = super().aggregate(other)
        copies = dict(self.copies)
        if isinstance(other, CopyMetadata):
            for job, mask in other.copies.items():
                copies[job] = copies.get(job, 0) | mask
        return CopyMetadata(**vars(native), copies=copies)


class EarlyDramConnector(OffloadingConnector):
    """Use vLLM's existing worker-metadata channel for both acknowledgements."""

    def __init__(self, vllm_config, role, kv_cache_config) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._copy_masks: dict[int, int] = {}

    def register_kv_caches(self, kv_caches):
        from .saria_worker import SariaWorker

        super().register_kv_caches(kv_caches)
        worker = self.connector_worker.worker
        if not isinstance(worker, SariaWorker) or worker.pages is None:
            raise ValueError("EarlyDramConnector requires SariaSpec and write_from_dram")
        worker.copied = set()

    def build_connector_worker_meta(self):
        native = super().build_connector_worker_meta()
        owner = self.connector_worker
        if owner is None or owner.worker is None:
            return native
        worker = owner.worker
        if not worker.copied and native is None:
            return None
        # Every rank returns the derived type, including ranks reporting only
        # native completions. Otherwise the first rank could drop copy masks.
        bit = 1 << owner.spec.config.parallel.rank
        copies = dict.fromkeys(worker.copied, bit)
        worker.copied.clear()
        return CopyMetadata(**vars(native or OffloadingWorkerMetadata()), copies=copies)

    def _publish_copies(self, meta: CopyMetadata) -> None:
        scheduler = self.scheduler
        all_ranks = (1 << scheduler.config.num_workers) - 1
        for job_id, bits in meta.copies.items():
            job = scheduler._job_statuses.get(job_id)
            if job is None:  # late message from a previous reset
                continue
            if not job.is_store or not bits or bits & ~all_ranks:
                raise RuntimeError("Invalid DRAM copy acknowledgement")
            prior = self._copy_masks.get(job_id, 0)
            mask = self._copy_masks[job_id] = prior | bits
            if prior != all_ranks and mask == all_ranks:
                ctx = scheduler._req_status[job.req_id].req_context
                scheduler.manager.publish_dram(job.keys, ctx, job_id)

    def update_connector_output(self, connector_output):
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, CopyMetadata):
            return super().update_connector_output(connector_output)
        scheduler = self.scheduler
        # Match the native scheduler's locking and completion order, including
        # the case where copies and final writes finish in the same step.
        with scheduler._manager_locked():
            self._publish_copies(meta)
            scheduler._update_connector_output(connector_output)
            for job in meta.completed_jobs:
                if job not in scheduler._job_statuses:
                    self._copy_masks.pop(job, None)

    def reset_cache(self):
        result = super().reset_cache()
        self._copy_masks.clear()
        return result
