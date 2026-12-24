# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""SARIA-style, single-node full-attention offload for vLLM 0.35.0.

The scheduler owns the logical index. Workers see only rank-local pointers.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    LoadStoreSpec,
    Locality,
    LookupResult,
    Medium,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource

HOST, DISK = CacheHitSource.HOST, CacheHitSource.DISK


def validate_write_limits(writers: object, during_reads: object) -> None:
    if type(writers) is not int or type(during_reads) is not int or not 1 <= during_reads <= writers:
        raise ValueError("Require 1 <= writes_during_reads <= write_threads")


def trace(event: str, **data: object) -> None:
    root = os.getenv("SARIA_TRACE_DIR")
    if root:
        with (Path(root) / f"saria-{os.getpid()}.jsonl").open("a") as f:
            f.write(json.dumps(dict(event=event, t_ns=time.monotonic_ns(), **data)) + "\n")


@dataclass
class Plan(LoadStoreSpec):
    """Indices refer to the ordered blocks in a vLLM transfer, shared by all TP ranks."""

    req: str
    host_indices: list[int] = field(default_factory=list)
    slots: list[int] = field(default_factory=list)
    disk_indices: list[int] = field(default_factory=list)
    files: list[OffloadKey] = field(default_factory=list)


@dataclass(slots=True)
class History:
    evictions: int = 0
    reuses: int = 0
    last_use: float = -math.inf


@dataclass(slots=True)
class Slot:
    index: int
    ready: bool = False
    readers: int = 0
    # A readable slot stays out of the eviction LRU until the store and
    # all concurrent readers have finished.
    writer: int | None = None


@dataclass
class RequestState:
    generation: int = 0
    sources: dict[OffloadKey, CacheHitSource] = field(default_factory=dict)
    seen: set[OffloadKey] = field(default_factory=set)
    host_writes: set[OffloadKey] = field(default_factory=set)
    disk_writes: set[OffloadKey] = field(default_factory=set)
    target: int = 0
    proposed: int = 0


@dataclass(frozen=True)
class Policy:
    """Set eviction_threshold to one for full duplication (FD)."""

    eviction_threshold: int = 2
    reuse_threshold: int = 8
    dram_share: float = 0.4
    protect_s: float = 60.0
    history_limit: int = 500_000
    # Illustrative, decimal GB/s per rank. Calibrate for the target machine.
    ingress_gbps: float = 12.0
    disk_gbps: float = 1.0
    dram_gbps: float = 12.0
    batch_blocks: int = 4
    pace: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.pace, bool):
            raise ValueError("pace must be a boolean")
        if not all(
            isinstance(x, int) and not isinstance(x, bool) and x > 0
            for x in (
                self.eviction_threshold,
                self.reuse_threshold,
                self.history_limit,
                self.batch_blocks,
            )
        ):
            raise ValueError("Counts must be positive integers")
        if not (0 <= self.dram_share <= 1 and 0 <= self.protect_s < math.inf):
            raise ValueError("Invalid DRAM share or protection interval")
        if not (0 < self.disk_gbps < self.ingress_gbps < math.inf and 0 < self.dram_gbps < math.inf):
            raise ValueError("Require 0 < disk < ingress and dram > 0 (GB/s)")

    @property
    def paced_bytes_per_s(self) -> float:
        return min(self.dram_gbps, self.ingress_gbps - self.disk_gbps) * 1e9


class SariaManager(OffloadingManager):
    """Manage DRAM slots, SSD admission and delayed promotion in the scheduler."""

    def __init__(self, capacity: int, disk_limit: int, policy: Policy):
        if capacity < 1 or disk_limit < 1 or policy.history_limit <= capacity:
            raise ValueError("Need positive tier capacities and history_limit > DRAM blocks")
        self.capacity, self.disk_limit, self.policy = capacity, disk_limit, policy
        # Retain reservations across cache resets (old files may still exist).
        self.reserved: set[OffloadKey] = set()
        self.generation = 0
        self.reset_cache()
        self.on_reset_flushed()
        trace("capacity", dram=capacity, ssd=disk_limit)

    def reset_cache(self) -> None:
        # vLLM discards outstanding callbacks on reset. A late DMA can still
        # target its old slot until all workers report the flush fence.
        self.generation += 1
        self.resetting = True
        self.free = list(reversed(range(self.capacity)))
        self.host: dict[OffloadKey, Slot] = {}
        self.idle: OrderedDict[OffloadKey, None] = OrderedDict()  # ready entries with zero readers
        self.disk: set[OffloadKey] = set()
        self.writing: set[OffloadKey] = set()
        self.hist: OrderedDict[OffloadKey, History] = OrderedDict()

    def on_reset_flushed(self) -> None:
        self.resetting = False

    def _state(self, ctx: ReqContext) -> RequestState:
        state = ctx.get_state(RequestState)
        if state is None or state.generation != self.generation:
            state = RequestState(self.generation)
            ctx.set_state(state)
        return state

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        self._state(req_context)
        # Re-offer loaded pages after prefill for optional HBM -> DRAM promotion.
        return RequestOffloadingContext(OffloadPolicy.REQUEST_LEVEL)

    def _observe(self, key: OffloadKey, state: RequestState, reuse: bool) -> History:
        history = self.hist.get(key)
        if history is None:
            if len(self.hist) >= self.policy.history_limit:
                # Resident entries carry protection timestamps. Forget only ghosts.
                for old in self.hist:
                    if old not in self.host:
                        del self.hist[old]
                        break
            history = self.hist[key] = History()
        self.hist.move_to_end(key)
        if key not in state.seen:
            state.seen.add(key)
            if reuse:
                history.reuses += 1
                history.last_use = time.monotonic()
                if key in self.idle:
                    self.idle.move_to_end(key)
        return history

    def _source(self, key: OffloadKey, ctx: ReqContext) -> CacheHitSource | None:
        allow = ctx.load_tier_filter.allows
        slot = self.host.get(key)
        if slot and slot.ready and allow(Medium.CPU, Locality.LOCAL):
            return HOST
        if key in self.disk and allow(Medium.STORAGE, Locality.LOCAL):
            return DISK
        return None

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        # Lookup may be speculative. vLLM 0.35 holds the manager's step
        # region through prepare_load, before prepare_store can evict a hit.
        if self._source(key, req_context):
            return LookupResult.HIT
        allow = req_context.load_tier_filter.allows
        if (key in self.host and allow(Medium.CPU, Locality.LOCAL)) or (
            key in self.writing and allow(Medium.STORAGE, Locality.LOCAL)
        ):
            return LookupResult.HIT_PENDING
        return LookupResult.MISS

    def get_load_source(self, key: OffloadKey, req_context: ReqContext) -> CacheHitSource:
        state = self._state(req_context)
        return state.sources.get(key) or self._source(key, req_context) or CacheHitSource.EXTERNAL_UNSPECIFIED

    def prepare_load(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> Plan:
        # Resolve the whole plan before pinning anything. A violated scheduler
        # invariant must not strand readers on an earlier block in the batch.
        sources = []
        for key in keys:
            source = self._source(key, req_context)
            if source is None:
                raise RuntimeError("Load offered a key without a committed source")
            sources.append((key, source))
        state = self._state(req_context)
        plan = Plan(req_context.req_id)
        early: dict[int, int] = {}
        for i, (key, source) in enumerate(sources):
            state.sources[key] = source
            self._observe(key, state, True)
            if source == HOST:
                slot = self.host[key]
                if slot.writer is not None:
                    early[slot.writer] = early.get(slot.writer, 0) + 1
                slot.readers += 1
                self.idle.pop(key, None)
                plan.host_indices.append(i)
                plan.slots.append(slot.index)
            else:
                plan.disk_indices.append(i)
                plan.files.append(key)
        host_hits = sum(src == HOST for src in state.sources.values())
        state.target = max(0, math.floor(self.policy.dram_share * len(state.sources)) - host_hits)
        trace(
            "load_plan",
            req=plan.req,
            host=len(plan.slots),
            disk=len(plan.files),
            target=state.target,
            early_jobs=early,
        )
        return plan

    def complete_load(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        state = self._state(req_context)
        for key in keys:
            if state.sources[key] == HOST:
                slot = self.host[key]
                slot.readers -= 1
                if not slot.readers and slot.writer is None:
                    self.idle[key] = None

    def _promotion_victims(self) -> Iterator[OffloadKey]:
        # Take one lazy snapshot when promotion first needs an eviction. During
        # prepare_store no slots become idle, but ordinary stores can remove a
        # candidate and observations can move it into the protection window.
        cutoff = time.monotonic() - self.policy.protect_s
        for key in tuple(self.idle):
            if key in self.idle and self.hist[key].last_use <= cutoff:
                yield key

    def _allocate(
        self, key: OffloadKey, evicted: list[OffloadKey], victims: Iterator[OffloadKey] | None = None
    ) -> int | None:
        if self.free:
            idx = self.free.pop()
        else:
            victim = next(victims if victims is not None else iter(self.idle), None)
            if victim is None:
                return None
            del self.idle[victim]
            self.hist[victim].evictions += 1
            idx = self.host.pop(victim).index
            evicted.append(victim)
        self.host[key] = Slot(idx)
        return idx

    def prepare_store(
        self, keys: Iterable[OffloadKey], req_context: ReqContext, *, trigger: StoreTrigger
    ) -> PrepareStoreOutput:
        if trigger != StoreTrigger.ON_COMPUTE:
            raise ValueError("Only on_compute is supported")
        keys = list(keys)
        state = self._state(req_context)
        plan = Plan(req_context.req_id)
        out = PrepareStoreOutput([], plan, [])
        if self.resetting:
            out.keys_to_retry = keys
            return out
        # Do not promote on a partial or merely scheduled prefill. vLLM reoffers
        # the suffix at the next step, including the final finished-request step.
        computed = (req_context.num_computed_tokens or 0) - (req_context.num_in_flight_tokens or 0)
        if state.target > state.proposed and computed < (req_context.num_prompt_tokens or 0):
            out.keys_to_retry = keys
            return out
        promoted = filtered = no_slot = no_disk = protected = 0
        # Share one forward scan across all promotions. With protection off,
        # promotions follow the live LRU just like ordinary admissions.
        victims = self._promotion_victims() if self.policy.protect_s else None
        for key in keys:
            if key in state.host_writes or key in state.disk_writes:
                continue
            src = state.sources.get(key)
            history = self._observe(key, state, src is not None or key in self.host or key in self.disk)
            pos = len(out.keys_to_store)
            want_copy = src == DISK and state.proposed < state.target
            if key not in self.host and (want_copy or (src is None and key not in self.disk)):
                slot_id = self._allocate(key, out.evicted_keys, victims if want_copy else None)
                if slot_id is not None:
                    plan.host_indices.append(pos)
                    state.host_writes.add(key)
                    plan.slots.append(slot_id)
                    if want_copy:
                        state.proposed += 1
                        promoted += 1
                elif want_copy:
                    protected += 1
                else:
                    no_slot += 1
            # SARIA prewrite variant: use the *next* eviction and distinct
            # observed request hits. Both destinations can read the same HBM.
            if key not in self.disk and key not in self.writing:
                if (
                    history.evictions + 1 >= self.policy.eviction_threshold
                    or history.reuses >= self.policy.reuse_threshold
                ):
                    if key in self.reserved or len(self.reserved) < self.disk_limit:
                        self.reserved.add(key)
                        self.writing.add(key)
                        plan.disk_indices.append(pos)
                        state.disk_writes.add(key)
                        plan.files.append(key)
                    else:
                        no_disk += 1
                else:
                    filtered += 1
            if (plan.host_indices and plan.host_indices[-1] == pos) or (
                plan.disk_indices and plan.disk_indices[-1] == pos
            ):
                out.keys_to_store.append(key)
        trace(
            "store_plan",
            req=plan.req,
            host=len(plan.slots),
            disk=len(plan.files),
            promoted=promoted,
            filtered=filtered,
            evicted=len(out.evicted_keys),
            protected=protected,
            no_slot=no_slot,
            no_disk=no_disk,
            computed=computed,
            prompt=req_context.num_prompt_tokens,
        )
        return out

    def publish_dram(self, keys: Iterable[OffloadKey], req_context: ReqContext, job_id: int) -> None:
        """All TP copies succeeded. Keep the writer pin until the final ack."""
        state = self._state(req_context)
        count = 0
        for key in keys:
            if key in state.host_writes:
                slot = self.host[key]
                slot.writer = job_id
                slot.ready = True
                count += 1
        trace("dram_ready", req=req_context.req_id, job=job_id, host=count)

    def complete_store(
        self, keys: Iterable[OffloadKey], req_context: ReqContext, *, trigger: StoreTrigger, success: bool = True
    ) -> None:
        # A disk failure cannot invalidate a successful all-rank DRAM copy.
        # Only publish SSD after the final, successful all-rank acknowledgement.
        state = self._state(req_context)
        host_count = disk_count = 0
        for key in keys:
            if key in state.host_writes:
                state.host_writes.remove(key)
                host_count += 1
                slot = self.host[key]
                if success or slot.ready:
                    slot.ready = True
                    slot.writer = None
                    if not slot.readers:
                        self.idle[key] = None
                else:
                    self.free.append(self.host.pop(key).index)
            if key in state.disk_writes:
                state.disk_writes.remove(key)
                disk_count += 1
                self.writing.remove(key)
                if success:
                    self.disk.add(key)
        trace(
            "store_complete",
            req=req_context.req_id,
            host=host_count,
            disk=disk_count,
            success=success,
        )


class _HostSpec(CPUOffloadingSpec):
    def _uses_shared_region(self) -> bool:
        # vLLM's segmented mmap needs memfd_create. On Python builds without
        # it, use the native rank-private tensor path for our nonreplicated KV.
        return hasattr(os, "memfd_create") and super()._uses_shared_region()


class SariaSpec(OffloadingSpec):
    """Loaded by OffloadingConnector via spec_module_path."""

    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        p = config.parallel
        if (
            len(config.groups) != 1
            or config.groups[0].sliding_window_size_in_chunks is not None
            or self.blocks_per_chunk != 1
            or config.replicated_layout
            or config.canonical_layout
            or p.world_size != p.local_world_size
            or p.world_size != p.tp_size
            or p.data_parallel_size != 1
            or self.extra_config.get("async_init")
            or self.extra_config.get("fs_backend") != "gds"
        ):
            raise ValueError("Need single-node TP, full attention, one block per file, synchronous init, GDS")
        self.policy = Policy(**self.extra_config.get("saria", {}))
        self.write_from_dram = False
        if "gds_scheduler" in self.extra_config:
            options = self.extra_config["gds_scheduler"]
            if not isinstance(options, dict):
                raise ValueError("gds_scheduler must be a dictionary")
            validate_write_limits(options.get("write_threads"), options.get("writes_during_reads"))
            self.write_from_dram = options.get("write_from_dram", False)
            if type(self.write_from_dram) is not bool:
                raise ValueError("write_from_dram must be a boolean")
        self.cpu, self.fs = _HostSpec(config), FSOffloadingSpec(config)
        self.manager: SariaManager | None = None
        self.worker: OffloadingWorker | None = None

    def get_manager(self) -> SariaManager:
        if self.manager is None:
            block_bytes = self.config.worker_kv_bytes_per_block * self.config.parallel.world_size
            disk_limit = int(self.extra_config["ssd_bytes_to_use"]) // block_bytes
            self.manager = SariaManager(self.cpu.num_chunks, disk_limit, self.policy)
        return self.manager

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        from .saria_worker import SariaWorker

        if self.worker is None:
            # Native FS in vLLM 0.35 accepts expedited=True but ignores it.
            if "gds_scheduler" in self.extra_config or int(self.extra_config.get("sync_load_budget_bytes", 0)) > 0:
                from .gds_worker import PriorityGDSWorker

                gds = PriorityGDSWorker(
                    file_mapper=self.fs.file_mapper,
                    blocks_per_file=self.fs.blocks_per_chunk,
                    device=kv_caches.tensors[0].tensor.device,
                    kv_caches=kv_caches,
                    root_dir=self.fs.root_dir,
                    extra_config=self.extra_config,
                )
            else:
                gds = self.fs.get_worker(kv_caches)
            self.worker = SariaWorker(
                self.cpu.get_worker(kv_caches),
                gds,
                self.policy,
                kv_caches.tensors[0].tensor.device,
                write_from_dram=self.write_from_dram,
            )
        return self.worker
